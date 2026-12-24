#include <stdint.h>
void c_update(int16_t*restrict to,const int16_t*restrict from,const int16_t*restrict a,const int16_t*restrict s,const int16_t*restrict t){for(int i=0;i<1024;i++)to[i]=from[i]+a[i]-s[i]-t[i];}
void c_sums(const int16_t*restrict v,const int16_t*restrict a,const int16_t*restrict b,int32_t*restrict out){int32_t p=0,q=0;for(int i=0;i<256;i++){int16_t x=v[i]<0?0:v[i]>255?255:v[i];p+=(int16_t)(x*a[i])*x;q+=(int16_t)(x*b[i])*x;}out[0]=p;out[1]=q;}
