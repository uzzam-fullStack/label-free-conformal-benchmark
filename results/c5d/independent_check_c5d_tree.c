/* exhaustive depth<=2 tree: maximise efficiently restored training settings. Own code, not the run's. */
#include <math.h>
#include <string.h>
#define M 7
#define F 9
typedef struct {int val,leaves,feat,ml,mr; double thr;} D1;
static int mx(const int*c,int*a){int b=0;for(int i=1;i<M;i++)if(c[i]>c[b])b=i;*a=b;return c[b];}
/* X: n*F row major; feature 1 is the modality code (split = "== code", alphabetical codes). ord: F*n sorted order */
static D1 d1(int n,const double*X,const unsigned char*E,const int*ord,const char*in,int ml){
  int tot[M]={0},N=0,a; for(int i=0;i<n;i++)if(in[i]){N++;for(int m=0;m<M;m++)tot[m]+=E[i*M+m];}
  D1 b; b.val=mx(tot,&a); b.leaves=1;b.feat=-1;b.ml=a;b.mr=a;b.thr=0;
  for(int f=0;f<F;f++){
    int L[M]={0},R[M],nl=0; double last=0;
    if(f==1){ for(int c=0;c<3;c++){ memset(L,0,sizeof L);nl=0;
        for(int i=0;i<n;i++)if(in[i]&&X[i*F+1]==c){nl++;for(int m=0;m<M;m++)L[m]+=E[i*M+m];}
        if(nl<ml||N-nl<ml)continue; for(int m=0;m<M;m++)R[m]=tot[m]-L[m];
        int al,ar,v=mx(L,&al)+mx(R,&ar); if(v>b.val){b.val=v;b.leaves=2;b.feat=f;b.thr=c;b.ml=al;b.mr=ar;} } continue; }
    for(int k=0;k<n;k++){int i=ord[f*n+k]; if(!in[i])continue; double x=X[i*F+f];
      if(nl>0&&x>last&&nl>=ml&&N-nl>=ml){ for(int m=0;m<M;m++)R[m]=tot[m]-L[m];
        int al,ar,v=mx(L,&al)+mx(R,&ar); if(v>b.val){b.val=v;b.leaves=2;b.feat=f;b.thr=(last+x)/2;b.ml=al;b.mr=ar;} }
      nl++;last=x;for(int m=0;m<M;m++)L[m]+=E[i*M+m]; }
  } return b;}
/* out: val,leaves,rootfeat,rootthr, then left(feat,thr,ml,mr), right(...) */
void fit(int n,const double*X,const unsigned char*E,const int*ord,int ml,double*out){
  char in[4096],nin[4096]; memset(in,1,n); D1 r=d1(n,X,E,ord,in,ml);
  int bv=r.val,bl=r.leaves,rf=-1; double rt=0; D1 A=r,B=r;
  for(int f=0;f<F;f++){ int nc=f==1?3:n; double last=0; 
    for(int k=0;k<nc;k++){ double t; 
      if(f==1)t=k; else {double x=X[ord[f*n+k]*F+f]; if(k==0||x==last){last=x;continue;} t=(last+x)/2;last=x;}
      int nl=0; for(int i=0;i<n;i++){in[i]=f==1?X[i*F+1]==t:X[i*F+f]<=t;nin[i]=!in[i];nl+=in[i];}
      if(nl<ml||n-nl<ml)continue; D1 a=d1(n,X,E,ord,in,ml),c=d1(n,X,E,ord,nin,ml);
      int v=a.val+c.val,l=a.leaves+c.leaves; if(v>bv||(v==bv&&l<bl)){bv=v;bl=l;rf=f;rt=t;A=a;B=c;} } }
  double o[]={bv,bl,rf,rt,A.feat,A.thr,A.ml,A.mr,B.feat,B.thr,B.ml,B.mr}; memcpy(out,o,sizeof o);}
