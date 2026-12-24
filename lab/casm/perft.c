// Stardust's board and legal move generator, the same algorithm and data layout, in C.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef uint64_t U; typedef uint16_t M;
enum { P,N,B,R,Q,K,NONE };
#define BIT(s) (1ULL<<(s))
#define CTZ(b) __builtin_ctzll(b)
#define POP(b) __builtin_popcountll(b)
#define EACH(s,b) for(U b_##s=(b);b_##s;b_##s&=b_##s-1) for(int s=CTZ(b_##s),o_##s=1;o_##s;o_##s=0)
static U KN[64],KG[64],PW[2][64],BET[64][64],LIN[64][64];
typedef struct {U mask,magic;uint32_t off,shift;} Mag; static Mag RM[64],BM[64]; static U *RT,*BT;
static U ZP[2][6][64],ZC[2][2][8],ZE[8],ZS;
typedef struct {U pc[6],col[2];uint8_t mb[64];uint8_t stm;int8_t cr[2][2];int8_t ep;uint16_t half,full;U hash,chk;} Board;
static U seed=0xC4E55000; static U rnd(void){U z=(seed+=0x9E3779B97F4A7C15ULL);z=(z^z>>30)*0xBF58476D1CE4E5B9ULL;z=(z^z>>27)*0x94D049BB133111EBULL;return z^z>>31;}
static U stepb(int s,int df,int dr){int f=(s&7)+df,r=(s>>3)+dr;return f<0||f>7||r<0||r>7?0:BIT(r*8+f);}
static const int D[8][2]={{1,0},{0,1},{-1,0},{0,-1},{1,1},{-1,1},{-1,-1},{1,-1}};
static U slow(int s,U occ,int d0){U o=0;for(int d=d0;d<d0+4;d++){int t=s;for(;;){U b=stepb(t,D[d][0],D[d][1]);if(!b)break;o|=b;if(b&occ)break;t=CTZ(b);}}return o;}
static U* magics(Mag*m,int d0){U*t=calloc(110000,8);uint32_t off=0;static U occs[4096],att[4096];static uint32_t ep[4096];uint32_t e=0;
 for(int s=0;s<64;s++){U edge=((0xFFULL|0xFFULL<<56)&~(0xFFULL<<(s&56)))|((0x0101010101010101ULL|0x8080808080808080ULL)&~(0x0101010101010101ULL<<(s&7)));
  m[s].mask=slow(s,0,d0)&~edge;int n=POP(m[s].mask);m[s].shift=64-n;m[s].off=off;int c=0;U o=0;do{occs[c]=o;att[c++]=slow(s,o,d0);o=(o-m[s].mask)&m[s].mask;}while(o);
  for(;;){U g=rnd()&rnd()&rnd();if(POP((m[s].mask*g)>>56)<6)continue;e++;int i;for(i=0;i<c;i++){uint32_t k=occs[i]*g>>m[s].shift;if(ep[k]<e){ep[k]=e;t[off+k]=att[i];}else if(t[off+k]!=att[i])break;}if(i==c){m[s].magic=g;break;}}
  off+=1u<<n;memset(ep,0,sizeof ep);e=0;}return t;}
static inline U rook(int s,U o){Mag*m=&RM[s];return RT[m->off+((o&m->mask)*m->magic>>m->shift)];}
static inline U bish(int s,U o){Mag*m=&BM[s];return BT[m->off+((o&m->mask)*m->magic>>m->shift)];}
static void init(void){static const int kn[8][2]={{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
 for(int s=0;s<64;s++){for(int i=0;i<8;i++){KN[s]|=stepb(s,kn[i][0],kn[i][1]);KG[s]|=stepb(s,D[i][0],D[i][1]);}
  PW[0][s]=stepb(s,-1,1)|stepb(s,1,1);PW[1][s]=stepb(s,-1,-1)|stepb(s,1,-1);}
 RT=magics(RM,0);BT=magics(BM,4);
 for(int a=0;a<64;a++)for(int b=0;b<64;b++)if(a!=b)for(int d0=0;d0<8;d0+=4)if(slow(a,0,d0)&BIT(b)){BET[a][b]=slow(a,BIT(b),d0)&slow(b,BIT(a),d0);LIN[a][b]=(slow(a,0,d0)&slow(b,0,d0))|BIT(a)|BIT(b);}
 for(int c=0;c<2;c++)for(int k=0;k<6;k++)for(int s=0;s<64;s++)ZP[c][k][s]=rnd();for(int i=0;i<32;i++)ZC[i/16][i/8%2][i%8]=rnd();for(int i=0;i<8;i++)ZE[i]=rnd();ZS=rnd();}
static inline U occ(const Board*b){return b->col[0]|b->col[1];}
static inline U bb(const Board*b,int c,int k){return b->pc[k]&b->col[c];}
static inline U atk(const Board*b,int s,U o){return (PW[1][s]&bb(b,0,P))|(PW[0][s]&bb(b,1,P))|(KN[s]&b->pc[N])|(bish(s,o)&(b->pc[B]|b->pc[Q]))|(rook(s,o)&(b->pc[R]|b->pc[Q]))|(KG[s]&b->pc[K]);}
static inline void toggle(Board*b,int c,int k,int s){b->pc[k]^=BIT(s);b->col[c]^=BIT(s);b->mb[s]=b->pc[k]&BIT(s)?k:NONE;b->hash^=ZP[c][k][s];}
static inline int epok(const Board*b,int f,int s){U cap=BIT(s^8),o=(occ(b)^BIT(f)^cap)|BIT(s);return !(atk(b,CTZ(bb(b,b->stm,K)),o)&b->col[!b->stm]&~cap);}
static inline void drop(Board*b,int c,int s){if(b->cr[c][s]>=0){b->hash^=ZC[c][s][b->cr[c][s]&7];b->cr[c][s]=-1;}}
#define MV(f,t,g) ((M)((f)|(t)<<6|(g)<<12))
static void make(Board*b,M m){int us=b->stm,th=!us,f=m&63,t=m>>6&63,g=m>>12,k=b->mb[f],ne=-1;
 if(b->ep>=0){b->hash^=ZE[b->ep&7];b->ep=-1;}b->half++;
 if(g==2){int ks=(t&7)>(f&7),r=f&56;toggle(b,us,K,f);toggle(b,us,R,t);toggle(b,us,K,r+(ks?6:2));toggle(b,us,R,r+(ks?5:3));}
 else{if(g&4){int s=g==5?t^8:t;toggle(b,th,b->mb[s],s);}toggle(b,us,k,f);toggle(b,us,g&8?1+(g&3):k,t);if(k==P||g&4)b->half=0;if(g==1)ne=t^8;}
 for(int s=0;s<2;s++){if(k==K||b->cr[us][s]==f)drop(b,us,s);if(b->cr[th][s]==t)drop(b,th,s);}
 b->stm=th;b->hash^=ZS;if(!th)b->full++;
 if(ne>=0){int ok=0;EACH(q,PW[us][ne]&bb(b,th,P))if(epok(b,q,ne))ok=1;if(ok){b->ep=ne;b->hash^=ZE[ne&7];}}
 b->chk=atk(b,CTZ(bb(b,th,K)),occ(b))&b->col[us];}
static int gen(const Board*b,M*l){M*s0=l;int us=b->stm,th=!us;U ours=b->col[us],thr=b->col[th],o=occ(b);int k=CTZ(bb(b,us,K));U want=~ours;
 EACH(t,KG[k]&want)if(!(atk(b,t,o^BIT(k))&thr))*l++=MV(k,t,thr&BIT(t)?4:0);
 if(POP(b->chk)>1)return l-s0;U cm=b->chk?b->chk|BET[k][CTZ(b->chk)]:~0ULL,pin=0,q=bb(b,th,Q);
 EACH(s,(rook(k,thr)&(bb(b,th,R)|q))|(bish(k,thr)&(bb(b,th,B)|q))){U x=BET[k][s]&ours;if(POP(x)==1)pin|=x;}
#define MASK(f) (pin&BIT(f)?cm&LIN[k][f]:cm)
 EACH(f,bb(b,us,N))EACH(t,KN[f]&want&MASK(f))*l++=MV(f,t,thr&BIT(t)?4:0);
 EACH(f,bb(b,us,B))EACH(t,bish(f,o)&want&MASK(f))*l++=MV(f,t,thr&BIT(t)?4:0);
 EACH(f,bb(b,us,R))EACH(t,rook(f,o)&want&MASK(f))*l++=MV(f,t,thr&BIT(t)?4:0);
 EACH(f,bb(b,us,Q))EACH(t,(rook(f,o)|bish(f,o))&want&MASK(f))*l++=MV(f,t,thr&BIT(t)?4:0);
 int up=us?-8:8,pr=us?1:6,st=us?6:1;
#define ADD(t,g) do{if(f>>3==pr){for(int z=0;z<4;z++)*l++=MV(f,t,(g)|8|z);}else *l++=MV(f,t,g);}while(0)
 EACH(f,bb(b,us,P)){U m=MASK(f);EACH(t,PW[us][f]&thr&m)ADD(t,4);int one=f+up;if(!(o&BIT(one))){if(m&BIT(one))ADD(one,0);int two=one+up;if(f>>3==st&&!(o&BIT(two))&&m&BIT(two))*l++=MV(f,two,1);}
  if(b->ep>=0&&PW[us][f]&BIT(b->ep)&&epok(b,f,b->ep))*l++=MV(f,b->ep,5);}
 if(!b->chk)for(int s=0;s<2;s++){int r=b->cr[us][s];if(r<0)continue;int kt=(k&56)+(s?2:6),rt=(k&56)+(s?3:5);U kp=BET[k][kt]|BIT(kt),rp=BET[r][rt]|BIT(rt);
  if((kp|rp)&(o^BIT(k)^BIT(r))||pin&BIT(r))continue;int ok=1;EACH(t,kp)if(atk(b,t,o^BIT(k))&thr){ok=0;}if(ok)*l++=MV(k,r,2);}
 return l-s0;}
static uint64_t made; static uint64_t perft(const Board*b,int d){M l[256];int n=gen(b,l);if(d==1)return n;uint64_t t=0;for(int i=0;i<n;i++){Board x=*b;make(&x,l[i]);t+=perft(&x,d-1);}return t;}
static Board fen(const char*s){Board b;memset(&b,0,sizeof b);memset(b.mb,NONE,64);b.ep=-1;memset(b.cr,-1,4);int f=0,r=7;for(;*s!=' ';s++){if(*s=='/'){r--;f=0;}else if(*s<='8')f+=*s-'0';else{int c=*s>='a';toggle(&b,c,strchr("pnbrqk",*s|32)-"pnbrqk",r*8+f++);}}
 b.stm=s[1]=='b';for(s+=3;*s&&*s!=' ';s++){if(*s=='K')b.cr[0][0]=7;if(*s=='Q')b.cr[0][1]=0;if(*s=='k')b.cr[1][0]=63;if(*s=='q')b.cr[1][1]=56;}b.chk=atk(&b,CTZ(bb(&b,b.stm,K)),occ(&b))&b.col[!b.stm];return b;}
int main(void){init();const char*F[]={"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1","r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1","8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1","r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"};int D_[]={5,4,6,4};
 double best=1e9;uint64_t t=0;for(int r=0;r<7;r++){struct timespec a,z;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&a);t=0;for(int i=0;i<4;i++){Board b=fen(F[i]);t+=perft(&b,D_[i]);}clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&z);double s=z.tv_sec-a.tv_sec+(z.tv_nsec-a.tv_nsec)*1e-9;if(s<best)best=s;}
 printf("C    perft %llu positions, %.1f million a second\n",(unsigned long long)t,t/best/1e6);}
