// Thin double-precision binding against STRUMPACK 7.2's public HSS API.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>
#include "HSS/HSSMatrix.hpp"
#include "HSS/HSSMatrixMPI.hpp"
#include "dense/BLACSGrid.hpp"
#include "dense/DistributedMatrix.hpp"
#include "structured/ClusterTree.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
namespace sp = strumpack;
using Dense = sp::DenseMatrix<double>;
using Dist = sp::DistributedMatrix<double>;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Python/PETSc callbacks must run on the MPI main thread. Factor/solve may
// still use the user's OpenMP setting after this guard restores it.
struct OneThread {
#ifdef _OPENMP
  int old = omp_get_max_threads();
  OneThread() { omp_set_num_threads(1); }
  ~OneThread() { omp_set_num_threads(old); }
#endif
};

static Array to_array(const Dense& a) {
  Array x({py::ssize_t(a.rows()), py::ssize_t(a.cols())});
  auto v = x.mutable_unchecked<2>();
  for (std::size_t j=0; j<a.cols(); j++)
    for (std::size_t i=0; i<a.rows(); i++) v(i,j)=a(i,j);
  return x;
}
static void fill(Dense& a, const Array& x) {
  auto v=x.unchecked<2>();
  if (v.shape(0)!=py::ssize_t(a.rows()) || v.shape(1)!=py::ssize_t(a.cols()))
    throw std::runtime_error("HSS callback returned the wrong shape");
  for (std::size_t j=0; j<a.cols(); j++)
    for (std::size_t i=0; i<a.rows(); i++) a(i,j)=v(i,j);
}
static void fill(Dist& a, const Array& x) {
  // A dummy matrix on an uninvolved rank has no local entries. Its callback
  // still participates in the full-communicator Schur computation.
  if (!a.active()) return;
  auto v=x.unchecked<2>();
  if (v.shape(0)!=a.rows() || v.shape(1)!=a.cols())
    throw std::runtime_error("Distributed HSS callback returned the wrong shape");
  for (int j=0; j<a.lcols(); j++)
    for (int i=0; i<a.lrows(); i++) a(i,j)=v(a.rowl2g(i),a.coll2g(j));
}
static py::array_t<std::int64_t> indices(const std::vector<std::size_t>& ids) {
  py::array_t<std::int64_t> a(ids.size());
  auto p=a.mutable_data();
  std::copy(ids.begin(),ids.end(),p);
  return a;
}

class HSS {
  int n_, rank_, size_;
  MPI_Comm comm_;
  sp::HSS::HSSOptions<double> opts_;
  sp::structured::ClusterTree tree_;
  std::unique_ptr<sp::BLACSGrid> grid_;
  std::unique_ptr<sp::HSS::HSSMatrix<double>> seq_;
  std::unique_ptr<sp::HSS::HSSMatrixMPI<double>> mpi_;
  bool factored_=false, closed_=false;
public:
  HSS(int n, int fcomm, double rtol, double atol, int leaf, int maxrank)
    : n_(n), comm_(MPI_Comm_f2c(MPI_Fint(fcomm))), tree_(n) {
    MPI_Comm_rank(comm_, &rank_); MPI_Comm_size(comm_, &size_);
    if (n<1 || leaf<1 || maxrank<1) throw std::invalid_argument("Invalid HSS dimensions");
    opts_.set_rel_tol(rtol); opts_.set_abs_tol(atol);
    opts_.set_leaf_size(leaf); opts_.set_max_rank(maxrank);
    opts_.set_verbose(false);
    opts_.set_synchronized_compression(true);
    tree_.refine(leaf);
    if (size_==1) seq_.reset(new sp::HSS::HSSMatrix<double>(tree_,opts_));
    else {
      sp::MPIComm c(comm_);
      grid_.reset(new sp::BLACSGrid(c));
      mpi_.reset(new sp::HSS::HSSMatrixMPI<double>(tree_,grid_.get(),opts_));
    }
  }

  void from_dense(const Array& a) {
    OneThread guard;
    Dense input;
    if (rank_==0) { input=Dense(n_,n_); fill(input,a); }
    if (seq_) seq_->compress(input,opts_);
    else {
      Dist distributed(grid_.get(),n_,n_);
      distributed.scatter(input);
      mpi_->compress(distributed,opts_);
    }
  }

  void from_callbacks(py::function multiply, py::function extract) {
    OneThread guard;
    if (seq_) {
      auto mult = [&](Dense& Rr, Dense& Rc, Dense& Sr, Dense& Sc) {
        fill(Sr, multiply(to_array(Rr)).cast<Array>());
        // Kc is real symmetric: its transpose has the same action.
        fill(Sc, multiply(to_array(Rc)).cast<Array>());
      };
      auto elem = [&](const std::vector<std::size_t>& I,
                      const std::vector<std::size_t>& J, Dense& B) {
        fill(B, extract(indices(I),indices(J)).cast<Array>());
      };
      seq_->compress(mult,elem,opts_);
    } else {
      auto mult = [&](Dist& R, Dist& Sr, Dist& Sc) {
        // O(n*r) replicated sampling buffer, not an n-by-n Schur matrix.
        auto full=R.all_gather();
        auto result=multiply(to_array(full)).cast<Array>();
        fill(Sr,result); fill(Sc,result);
      };
      auto elem = [&](const std::vector<std::size_t>& I,
                      const std::vector<std::size_t>& J, Dist& B) {
        // Synchronized compression invokes these requests in the same order
        // on every rank, including ranks given a dummy output matrix.
        auto result=extract(indices(I),indices(J)).cast<Array>();
        fill(B,result);
      };
      mpi_->compress(mult,elem,opts_);
    }
  }

  void factor() {
    if (seq_) seq_->factor(); else mpi_->factor();
    factored_=true;
  }

  Array solve(const Array& b) {
    if (!factored_ || closed_) throw std::runtime_error("HSS is not factored");
    if (b.ndim()!=1 || b.size()!=n_) throw std::invalid_argument("Wrong HSS RHS size");
    Dense result;
    if (seq_) {
      result=Dense(n_,1);
      for (int i=0;i<n_;i++) result(i,0)=b.data()[i];
      seq_->solve(result);
    } else {
      Dist rhs(grid_.get(),n_,1);
      for (int j=0;j<rhs.lcols();j++)
        for (int i=0;i<rhs.lrows();i++) rhs(i,j)=b.data()[rhs.rowl2g(i)];
      mpi_->solve(rhs);
      result=rhs.gather();
    }
    Array x(rank_==0 ? n_ : 0);
    if (rank_==0) for (int i=0;i<n_;i++) x.mutable_data()[i]=result(i,0);
    return x;
  }

  py::dict stats() {
    unsigned long long local[3]={0,0,0}, total[3]={0,0,0};
    int ok=1, all_ok=0;
    if (seq_) {
      local[0]=seq_->memory(); local[1]=seq_->rank();
      if (factored_) local[2]=seq_->factor_nonzeros();
      ok=seq_->is_compressed();
    } else {
      local[0]=mpi_->memory(); local[1]=mpi_->rank();
      if (factored_) local[2]=mpi_->factor_nonzeros();
      ok=!mpi_->active() || mpi_->is_compressed();
    }
    MPI_Allreduce(local,total,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm_);
    MPI_Allreduce(local+1,total+1,1,MPI_UNSIGNED_LONG_LONG,MPI_MAX,comm_);
    MPI_Allreduce(local+2,total+2,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,comm_);
    MPI_Allreduce(&ok,&all_ok,1,MPI_INT,MPI_MIN,comm_);
    py::dict out;
    out["hss_matrix_mib"]=double(total[0])/(1<<20);
    out["hss_max_rank"]=total[1];
    out["ulv_scalar_mib_lower_bound"]=8.0*double(total[2])/(1<<20);
    out["compressed"]=bool(all_ok);
    return out;
  }

  void close() {
    mpi_.reset(); seq_.reset(); grid_.reset(); closed_=true;
  }
};

PYBIND11_MODULE(strumpack_hss,m) {
  m.doc()="MPI HSS construction/factorization for the Schur benchmark";
  py::class_<HSS>(m,"HSS")
    .def(py::init<int,int,double,double,int,int>())
    .def("from_dense",&HSS::from_dense)
    .def("from_callbacks",&HSS::from_callbacks)
    .def("factor",&HSS::factor)
    .def("solve",&HSS::solve)
    .def("stats",&HSS::stats)
    .def("close",&HSS::close);
}
