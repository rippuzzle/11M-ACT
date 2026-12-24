// One thread per small triangle. Large screen footprints use one block each.
typedef unsigned long long U;
struct T {float3 v[3];float3 normal;float3 color;int body;};
struct Screen {float3 a,b,c;int off, width,x0,y0,nx,ny;unsigned color;};
__device__ inline float3 mul(const float *m,float3 v) {
    return make_float3(m[0]*v.x+m[1]*v.y+m[2]*v.z,m[3]*v.x+m[4]*v.y+m[5]*v.z,m[6]*v.x+m[7]*v.y+m[8]*v.z);
}
__device__ inline unsigned pack(float3 c,float light){
  return (int)fminf(255,c.x*light)|((int)fminf(255,c.y*light)<<8)|((int)fminf(255,c.z*light)<<16);
}
__device__ inline void paint(U *z,Screen s,int th,int stride) {
    float bx=s.b.x-s.a.x,by=s.b.y-s.a.y,cx=s.c.x-s.a.x,cy=s.c.y-s.a.y;
    float inv=1.f/(bx*cy-by*cx);
    for(int p=th;p<s.nx*s.ny;p+=stride){
        int y=s.y0+p/s.nx,x=s.x0+p%s.nx;
        float dx=x+.5f-s.a.x,dy=y+.5f-s.a.y;
        float b=(dx*cy-dy*cx)*inv,c=(dy*bx-dx*by)*inv,a=1.f-b-c;
        if(fminf(a,fminf(b,c))<-.00002f)continue;
        float iz=s.a.z*a+s.b.z*b+s.c.z*c;
        if(iz>0.f)atomicMax(z+s.off+y*s.width+x,((U)__float_as_uint(iz)<<32)|s.color);
    }
}
extern "C" __global__ void tri(const T* data,int n,const float* bodies,int nb,const float* cam,U* z,Screen* big,int *cnt,int cap){
   int id=blockIdx.x*blockDim.x+threadIdx.x;
   if(id>=n)return;
   int f=blockIdx.y/4,view=blockIdx.y%4;
   const T &t=data[id];const float* m=bodies+(f*nb+t.body)*12;
   const float* c=cam+(f*3+view)*13;
   float3 p[3];
   bool shadow=view==3;
   for(int k=0;k<3;k++){
       float3 q=mul(m+3,t.v[k]);q.x+=m[0];q.y+=m[1];q.z+=m[2];
       if(shadow){p[k]=make_float3(192+(q.x+.32f*q.z)*470,160+(q.y+.21f*q.z)*470,q.z+.1f);}
       else{
          q.x-=c[0];q.y-=c[1];q.z-=c[2];
          float3 r=mul(c+3,q);
          if(r.z>-.008f)return;
          float iz=-1.f/r.z;p[k]=make_float3(160+r.x*c[12]*iz,120-r.y*c[12]*iz,iz);
       }
   }
   int width=shadow?384:320,height=shadow?320:240;
   int x0=max(0,(int)ceilf(fminf(p[0].x,fminf(p[1].x,p[2].x))-.5f));
   int x1=min(width-1,(int)floorf(fmaxf(p[0].x,fmaxf(p[1].x,p[2].x))-.5f));
   int y0=max(0,(int)ceilf(fminf(p[0].y,fminf(p[1].y,p[2].y))-.5f));
   int y1=min(height-1,(int)floorf(fmaxf(p[0].y,fmaxf(p[1].y,p[2].y))-.5f));
   if(x1<x0 || y1<y0)return;
   float3 N=mul(m+3,t.normal);
   float light=.73f+.29f*fmaxf(0.f,.895f*N.z-.35f*N.x-.21f*N.y)+.08f*N.z;
   unsigned col=pack(t.color,light);
   Screen s={p[0],p[1],p[2],f*(230400+122880)+view*76800,width,x0,y0,x1-x0+1,y1-y0+1,col};
   if(s.nx*s.ny>80){
      int b=atomicAdd(cnt,1);
      if(b<cap){big[b]=s;return;}
   }
   paint(z,s,0,1);
}
extern "C" __global__ void largeTri(U* z,Screen* big,int *cnt){
    if(blockIdx.x<*cnt)paint(z,big[blockIdx.x],threadIdx.x,blockDim.x);
}
extern "C" __global__ void finish(const U *z,const float* cam,unsigned char* out,int luna){
    int p=blockIdx.x*blockDim.x+threadIdx.x; int f=blockIdx.y/3,view=blockIdx.y%3;
    if(p>=76800)return;
    z+=f*(230400+122880);
    U orig=z[p+view*76800];
    unsigned color=(unsigned)orig;
    const float* c=cam+(f*3+view)*13;
    float u=(p%320+.5f-160.f)/c[12],v=(119.5f-p/320)/c[12];
    float dx=c[3]*u+c[6]*v-c[9],dy=c[4]*u+c[7]*v-c[10],dz=c[5]*u+c[8]*v-c[11];
    float table=dz<-.0001f?-c[2]/dz:999.f,wall=dy>.0001f?(.33f-c[1])/dy:999.f;
    float dist=__uint_as_float(orig>>32);
    if(dist<=.0001f || dist<1.f/fminf(table,wall)){
        float3 bg=luna?make_float3(205,197,207):make_float3(138,140,137);
        float illum=.98f;
        if(table<wall && table<3.f){
            float x=c[0]+table*dx,y=c[1]+table*dy;
            if(fabsf(x)<.625f && y>-.348f){
                bg=luna?make_float3(21,77,165):make_float3(229,228,222);
                int sx=192+x*470,sy=160+y*470,hits=0;
                if(sx>2 && sx<381 && sy>2 && sy<317)
                  for(int i=-2;i<=2;i+=2)for(int j=-2;j<=2;j+=2)
                     hits+=z[230400+(sy+j)*384+sx+i]!=0;
                illum=1.f-.025f*hits;
            }
        }
        color=pack(bg,illum);
    }
    int idx=(blockIdx.y*76800+p)*3;
    out[idx]=color;out[idx+1]=color>>8;out[idx+2]=color>>16;
}
