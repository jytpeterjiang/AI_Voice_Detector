// Double-precision E-step and sufficient statistics for diagonal-covariance GMMs.
// Data rows are [1, x, x^2, padding]. Score-only calls omit the statistics.
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int expectation(const double *x, int n, int d, int k, const double *coef,
                           double *stats, double *loglik) {
    const int block = 2048;
    std::vector<double> prob(block*k), maxima(block), sums(block), logs(block);
    if (stats) std::fill(stats, stats + k*d, 0.);
    for (int first = 0; first < n; first += block) {
        const int m = std::min(block, n-first);
        const int count = m*k;
        const double *data = x + static_cast<size_t>(first)*d;
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, k, d, 1.,
                    data, d, coef, d, 0., prob.data(), k);
        for (int i=0;i<m;++i) {
            double *row = prob.data() + i*k;
            maxima[i] = *std::max_element(row,row+k);
            for (int j=0;j<k;++j) row[j] -= maxima[i];
        }
        vvexp(prob.data(),prob.data(),&count);
        for (int i=0;i<m;++i) {
            double *row = prob.data() + i*k;
            vDSP_sveD(row,1,&sums[i],k);
            if (stats) {
                const double inv = 1./sums[i];
                for (int j=0;j<k;++j) row[j] *= inv;
            }
        }
        vvlog(logs.data(),sums.data(),&m);
        for (int i=0;i<m;++i) loglik[first+i] = maxima[i]+logs[i];
        if (stats) cblas_dgemm(CblasRowMajor,CblasTrans,CblasNoTrans,k,d,m,1.,
                               prob.data(),k,data,d,1.,stats,d);
    }
    return 0;
}
