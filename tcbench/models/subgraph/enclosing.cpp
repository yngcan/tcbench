// Exact enclosing induced graphs. Bitsets for DRNL, CSR for normalized GCN aggregation.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
using Word=uint64_t;
using namespace std;
template<class F> static inline void each(const Word* p,int w,F f) {
  for(int i=0;i<w;++i) for(Word b=p[i];b;b&=b-1) f(i*64+__builtin_ctzll(b));
}
// All pairs are historical nonedges. No opposite endpoint occurs on a shortest path of length <=2.
extern "C" void graphs(int n,int b,int bins,int hops,const int* ptr,const int* col,const int* pairs,
                       float* output,int* ids,int* labels,int* sizes){
  int w=(n+63)/64;
  vector<Word> adj(n*w),ball(n*w),inside(w),todo(w),front(w),next(w);
  vector<int> d0(n),d1(n),pos(n);
  vector<float> norm(n);
  for(int i=0;i<n;++i)
    for(int j=ptr[i];j<ptr[i+1];++j)adj[w*i+col[j]/64]|=Word(1)<<(col[j]%64);
  for(int i=0;i<n;++i){
    Word* a=&ball[i*w];copy_n(&adj[i*w],w,a);a[i/64]|=Word(1)<<(i%64);
    if(hops==2) for(int j=ptr[i];j<ptr[i+1];++j){
      auto other=&adj[w*col[j]];
      for(int l=0;l<w;++l)a[l]|=other[l];
    }
  }
  auto distance=[&](int src,int ban,vector<int>& d){
    fill(d.begin(),d.end(),0);
    for(int l=0;l<w;++l){
      auto a=ball[src*w+l];
      todo[l]=inside[l]&~a;
      front[l]=hops==1 ? adj[src*w+l] : a&~adj[src*w+l];
    }
    todo[ban/64]&=~(Word(1)<<(ban%64));
    front[ban/64]&=~(Word(1)<<(ban%64));
    each(front.data(),w,[&](int i){d[i]=2;});
    for(int k=ptr[src];k<ptr[src+1];++k)d[col[k]]=1;
    d[src]=0;
    for(int depth=hops+1;;++depth){
      if(none_of(todo.begin(),todo.end(),[](Word a){return a!=0;}))break;
      fill(next.begin(),next.end(),0);
      each(front.data(),w,[&](int i){
        auto a=&adj[i*w];
        for(int l=0;l<w;++l)next[l]|=a[l];
      });
      Word any=0;
      for(int l=0;l<w;++l){front[l]=next[l]&todo[l];todo[l]^=front[l];any|=front[l];}
      if(!any)break;
      each(front.data(),w,[&](int i){d[i]=depth;});
    }
  };
  for(int r=0;r<b;++r){
    int u=pairs[r*2],v=pairs[r*2+1];
    for(int l=0;l<w;++l)inside[l]=ball[u*w+l]|ball[v*w+l];
    distance(u,v,d0);distance(v,u,d1);
    int m=2;ids[0]=u;ids[1]=v;
    each(inside.data(),w,[&](int i){if(i!=u&&i!=v)ids[m++]=i;});
    sizes[r]=m;
    fill(norm.begin(),norm.end(),0.f);
    for(int t=0;t<m;++t){
      int i=ids[t],a=d0[i],c=d1[i],h=(a+c)/2;
      int z=(a&&c)?1+min(a,c)+h*(h+(a+c)%2-1):0;
      labels[t]=t<2?1:z;
      pos[i]=min(bins-1,labels[t]);
      int degree=1;
      if(m==n)degree+=ptr[i+1]-ptr[i];
      else {
        auto q=&adj[i*w];
        for(int l=0;l<w;++l) degree+=__builtin_popcountll(q[l]&inside[l]);
      }
      norm[i]=1.f/sqrtf(float(degree));
    }
    for(int t=0;t<m;++t){
      int i=ids[t];auto row=output+t*bins;
      row[pos[i]]=norm[i];
      for(int k=ptr[i];k<ptr[i+1];++k){
        int j=col[k];row[pos[j]]+=norm[j]; // unused vertices have norm 0
      }
      for(int k=0;k<bins;++k)row[k]*=norm[i];
    }
    output+=n*bins;ids+=n;labels+=n;
  }
}

