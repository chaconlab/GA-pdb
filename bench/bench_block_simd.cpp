#include <chrono>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include "gapdb/block_simd.hpp"
#include "gapdb/backbone.hpp"
using namespace gapdb;
int main(){
  const std::size_t nblk=4000, len=30, n=nblk*len;
  ICChain<double> ic; ic.resize(n);
  std::mt19937 g(1); std::uniform_real_distribution<double> u(-M_PI,M_PI);
  for(std::size_t i=1;i<n;++i){ic.bond[i]=1.3+0.2*((i%7)/7.0);
    ic.val[i]=0.5+1.0*((i%5)/5.0); ic.dih[i]=u(g);}
  ICPrepared<double> p; prepare(ic,p);
  std::vector<double> out(3*n), out2(3*n);
  std::vector<Spinor<double>> st(nblk); std::vector<double> pos(3*nblk);
  for(std::size_t k=0;k<nblk;++k){
    Spinor<double> s{u(g),u(g),u(g),u(g)}; normalize(s); st[k]=s;
    pos[3*k]=k*1.0; pos[3*k+1]=k*0.5; pos[3*k+2]=-k*0.3;
  }
  const int reps=60;
  // escalar: un bloque cada vez
  auto t0=std::chrono::steady_clock::now();
  std::vector<double> x(len),y(len),z(len);   // fuera del bucle: la version
  for(int r=0;r<reps;++r)                      // anterior alocaba 240k veces
    for(std::size_t k=0;k<nblk;++k){
      std::size_t s0=k*len;
      build_fwd(p,s0,s0+len,pos[3*k],pos[3*k+1],pos[3*k+2],st[k],
                x.data(),y.data(),z.data());
      for(std::size_t i=0;i<len;++i){out[3*(s0+i)]=x[i];out[3*(s0+i)+1]=y[i];out[3*(s0+i)+2]=z[i];}
    }
  auto t1=std::chrono::steady_clock::now();
  double ts=std::chrono::duration<double>(t1-t0).count();
  // por carriles
  constexpr int W=block_lanes<double>::value;
  t0=std::chrono::steady_clock::now();
  for(int r=0;r<reps;++r)
    for(std::size_t k=0;k+W<=nblk;k+=W){
      std::size_t ss[W]; Spinor<double> s0[W]; double pp[3*W];
      for(int l=0;l<W;++l){ss[l]=(k+l)*len;s0[l]=st[k+l];
        for(int c=0;c<3;++c) pp[3*l+c]=pos[3*(k+l)+c];}
      build_lanes_fwd<double,W>(p.two_l.data(),p.rdih.data(),p.rval.data(),
                                ss,len,s0,pp,out2.data());
    }
  t1=std::chrono::steady_clock::now();
  double tl=std::chrono::duration<double>(t1-t0).count();
  double worst=0;
  for(std::size_t i=0;i<3*n;++i) worst=std::max(worst,std::fabs(out[i]-out2[i]));
  const double at=double(n)*reps;
  std::printf("escalar      %6.3f s  %8.1f Matom/s\n", ts, at/ts/1e6);
  std::printf("carriles W=%d %6.3f s  %8.1f Matom/s   %.2fx\n", W, tl, at/tl/1e6, ts/tl);
  std::printf("max |escalar - carriles| = %.2e A\n", worst);
  return 0;
}
