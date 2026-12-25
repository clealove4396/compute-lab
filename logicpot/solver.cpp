#include <bits/stdc++.h>
using namespace std;
int n=700,K=10,CAP=72;
vector<vector<pair<int,int>>> adj;
vector<array<short,700>> Wmat;
uint64_t rng_state;
inline uint64_t xr(){ uint64_t x=rng_state; x^=x<<13; x^=x>>7; x^=x<<17; rng_state=x; return x; }
inline int ri(int m){ return (int)((xr()>>32)%(uint32_t)m); }
inline double rd(){ return (xr()>>11)*(1.0/9007199254740992.0); }
struct State{
 vector<int> a; int sz[10]={0}; int conn[700][10]={0}; int score=0;
 void build(){ memset(sz,0,sizeof(sz)); memset(conn,0,sizeof(conn)); score=0;
   for(int v=0;v<n;v++) sz[a[v]]++;
   for(int v=0;v<n;v++) for(auto [to,w]:adj[v]) conn[v][a[to]]+=w;
   for(int v=0;v<n;v++) score+=conn[v][a[v]]; score/=2; }
 void move_node(int v,int t){ int cur=a[v]; if(cur==t)return; score+=conn[v][t]-conn[v][cur];
   for(auto [to,w]:adj[v]){conn[to][cur]-=w;conn[to][t]+=w;} sz[cur]--;sz[t]++;a[v]=t; }
 int delta_swap(int v,int u) const { int av=a[v],au=a[u]; return (conn[v][au]-conn[v][av])+(conn[u][av]-conn[u][au])-2*(int)Wmat[v][u]; }
 void swap_nodes(int v,int u){ int av=a[v],au=a[u]; if(av==au)return; score+=delta_swap(v,u);
   for(auto [to,w]:adj[v]){conn[to][av]-=w;conn[to][au]+=w;}
   for(auto [to,w]:adj[u]){conn[to][au]-=w;conn[to][av]+=w;}
   a[v]=au;a[u]=av; }
};
void save_best(const State& s,const string& path){ if(path.empty())return; string tmp=path+".tmp"; ofstream o(tmp); o<<s.score<<"\n";
 for(int i=0;i<n;i++){if(i)o<<' ';o<<s.a[i];} o<<"\n"; o.close(); rename(tmp.c_str(),path.c_str()); }
State load_state(const string& path){ ifstream f(path); int sc; f>>sc; State s; s.a.resize(n); for(int i=0;i<n;i++)f>>s.a[i]; s.build(); return s; }
State greedy_init(double noise,int cap){
 State s; s.a.assign(n,-1); vector<int> order(n); iota(order.begin(),order.end(),0);
 for(int i=n-1;i>0;i--) swap(order[i],order[ri(i+1)]);
 vector<int> wdeg(n,0); for(int v=0;v<n;v++)for(auto[to,w]:adj[v])wdeg[v]+=w;
 sort(order.begin(),order.end(),[&](int x,int y){return wdeg[x]>wdeg[y];});
 int sz[10]={0}; int conn[700][10]={0};
 for(int v:order){ int best=-1; double bv=1e100;
   for(int k=0;k<K;k++){ if(sz[k]>=cap)continue; double val=conn[v][k]+noise*rd(); if(val<bv){bv=val;best=k;} }
   s.a[v]=best;sz[best]++; for(auto[to,w]:adj[v])conn[to][best]+=w; }
 s.build(); return s;
}
State random_init(){ State s;s.a.resize(n); vector<int> p(n);iota(p.begin(),p.end(),0);
 for(int i=n-1;i>0;i--)swap(p[i],p[ri(i+1)]);
 for(int i=0;i<n;i++)s.a[p[i]]=i/70; s.build(); return s; }

// Focused tabu: best move among conflicted vertices, random among near-best
State focused_tabu(State s, chrono::steady_clock::time_point deadline, const string& out,
                   int tenure_base=30,int tenure_rand=30,int slack=1,int perturb_after=20000,int perturb_k=10,bool verbose=true){
 int best=s.score; State bestState=s; save_best(s,out);
 vector<array<int,10>> tabu(n); for(auto&r:tabu)r.fill(-1000000000);
 long long iter=0; int since=0, pert_level=0;
 vector<tuple<int,int,int>> cands; cands.reserve(4096);
 while(chrono::steady_clock::now()<deadline){
   iter++; since++;
   int bd=INT_MAX;
   cands.clear();
   for(int v=0;v<n;v++){ int cur=s.a[v]; int cc=s.conn[v][cur]; if(cc==0) continue;
     for(int t=0;t<K;t++){ if(t==cur||s.sz[t]>=CAP)continue;
       int d=s.conn[v][t]-cc;
       if(bd!=INT_MAX && d>bd+slack) continue;
       if(tabu[v][t]>=iter && s.score+d>=best) continue;
       if(d<bd){bd=d;}
       cands.emplace_back(d,v,t);
     }
   }
   if(cands.empty()) break;
   // filter to d<=bd+slack (some early may exceed after bd dropped)
   int cnt=0; for(auto &c:cands) if(get<0>(c)<=bd+slack) cands[cnt++]=c;
   auto [d,v,t]=cands[ri(cnt)];
   int cur=s.a[v];
   s.move_node(v,t);
   tabu[v][cur]=iter+tenure_base+ri(tenure_rand+1);
   if(s.score<best){best=s.score;bestState=s;since=0;pert_level=0;save_best(s,out);
     if(verbose)cerr<<"[ftabu] iter "<<iter<<" best "<<best<<"\n";}
   if(perturb_after>0 && since>perturb_after){
     pert_level++; if(pert_level>6)pert_level=1;
     s=bestState;
     int kk=perturb_k*pert_level;
     int ptype=ri(3);
     if(ptype==0){
       for(int i=0;i<kk;i++){int vv=ri(n);int tt=ri(K); if(tt!=s.a[vv]&&s.sz[tt]<CAP)s.move_node(vv,tt);}
     }else if(ptype==1){ // BFS cluster to one part
       vector<int> cl; vector<int> incl(n,0); int seed=ri(n); cl.push_back(seed); incl[seed]=1;
       while((int)cl.size()<kk*2){int v=cl[ri(cl.size())]; int to=adj[v][ri(adj[v].size())].first; if(!incl[to]){incl[to]=1;cl.push_back(to);}}
       int tt=ri(K);
       for(int v:cl){ if(s.a[v]!=tt && s.sz[tt]<CAP) s.move_node(v,tt); }
     }else{ // random swaps
       for(int i=0;i<kk;i++){int v=ri(n),u=ri(n); if(s.a[v]!=s.a[u])s.swap_nodes(v,u);}
     }
     for(auto&r:tabu)r.fill(-1000000000);
     since=0;
     if(verbose)cerr<<"[ftabu] perturb lvl "<<pert_level<<" k "<<kk<<" score "<<s.score<<" best "<<best<<" iter "<<iter<<"\n";
   }
 }
 if(verbose)cerr<<"[ftabu] done iter "<<iter<<" best "<<best<<"\n";
 return bestState;
}
// WalkSAT-style focused random
State walksat(State s, chrono::steady_clock::time_point deadline, const string& out,
              double p_walk=0.15,double noise=0.0,long long restart_after=3000000,bool verbose=true){
 int best=s.score; State bestState=s; save_best(s,out);
 long long step=0,since=0;
 // members for swap when full
 while(chrono::steady_clock::now()<deadline){
   step++; since++;
   int v=ri(n); int cur=s.a[v]; if(s.conn[v][cur]==0) continue;
   int t;
   if(rd()<p_walk){ t=ri(K-1); if(t>=cur)t++; }
   else{ int bv=INT_MAX; t=-1; int cnt=0;
     for(int k=0;k<K;k++){ if(k==cur)continue; int val=s.conn[v][k]+(noise>0?(int)(noise*rd()):0);
       if(val<bv){bv=val;t=k;cnt=1;} else if(val==bv){cnt++; if(ri(cnt)==0)t=k;} }
   }
   if(s.sz[t]<CAP) s.move_node(v,t);
   else { // swap with best partner in t (scan)
     int bu=-1,bd=INT_MAX;
     for(int u=0;u<n;u++) if(s.a[u]==t){int d=s.delta_swap(v,u); if(d<bd){bd=d;bu=u;}}
     if(bu>=0)s.swap_nodes(v,bu);
   }
   if(s.score<best){best=s.score;bestState=s;since=0;save_best(s,out);
     if(verbose)cerr<<"[walk] step "<<step<<" best "<<best<<"\n";}
   if(restart_after>0 && since>restart_after){
     s=bestState;
     for(int i=0;i<30;i++){int vv=ri(n);int tt=ri(K); if(tt!=s.a[vv]&&s.sz[tt]<CAP)s.move_node(vv,tt);}
     since=0;
     if(verbose)cerr<<"[walk] restart-perturb score "<<s.score<<" best "<<best<<" step "<<step<<"\n";
   }
   if((step&0x3FFFFF)==0 && chrono::steady_clock::now()>=deadline) break;
 }
 if(verbose)cerr<<"[walk] done step "<<step<<" best "<<best<<"\n";
 return bestState;
}
State gpx_child(const State& p1,const State& p2,int cap){
 vector<vector<int>> parts1(K),parts2(K);
 for(int v=0;v<n;v++){parts1[p1.a[v]].push_back(v);parts2[p2.a[v]].push_back(v);}
 vector<int> used(n,0); vector<int> a(n,-1);
 for(int k=0;k<K;k++){
   auto &parts=(k%2==0?parts1:parts2);
   int bestIdx=-1,bestc=-1;
   for(int idx=0;idx<K;idx++){int c=0;for(int v:parts[idx])if(!used[v])c++; if(c>bestc){bestc=c;bestIdx=idx;}}
   for(int v:parts[bestIdx]) if(!used[v]){used[v]=1;a[v]=k;}
 }
 int sz[10]={0}; int conn[700][10]={0};
 for(int v=0;v<n;v++) if(a[v]>=0){sz[a[v]]++; for(auto[to,w]:adj[v])conn[to][a[v]]+=w;}
 vector<int> rem; for(int v=0;v<n;v++)if(a[v]<0)rem.push_back(v);
 vector<int> wdeg(n,0); for(int v=0;v<n;v++)for(auto[to,w]:adj[v])wdeg[v]+=w;
 sort(rem.begin(),rem.end(),[&](int x,int y){return wdeg[x]>wdeg[y];});
 for(int v:rem){int best=-1;double bv=1e100; for(int k=0;k<K;k++){if(sz[k]>=cap)continue; double val=conn[v][k]+0.5*rd(); if(val<bv){bv=val;best=k;}}
   a[v]=best;sz[best]++; for(auto[to,w]:adj[v])conn[to][best]+=w;}
 State s; s.a=a; s.build(); return s;
}
int partition_distance(const State& x,const State& y){
 // greedy label matching by overlap, return mismatches
 int ov[10][10]={0}; for(int v=0;v<n;v++)ov[x.a[v]][y.a[v]]++;
 int usedx[10]={0},usedy[10]={0},match=0;
 for(int i=0;i<K;i++){int bi=-1,bj=-1,bv=-1;
   for(int a2=0;a2<K;a2++)if(!usedx[a2])for(int b2=0;b2<K;b2++)if(!usedy[b2])if(ov[a2][b2]>bv){bv=ov[a2][b2];bi=a2;bj=b2;}
   usedx[bi]=usedy[bj]=1; match+=bv;}
 return n-match;
}

State heatbath(State s, chrono::steady_clock::time_point deadline, const string& out,
               double T0,double T1,double total_secs,bool verbose=true,double shape=1.0){
 int best=s.score; State bestState=s; save_best(s,out);
 auto start=chrono::steady_clock::now(); long long step=0; double exptab[128];
 auto build_tab=[&](double T){for(int d=0;d<128;d++)exptab[d]=exp(-d/T);};
 double T=T0; build_tab(T);
 while(true){
   for(int i=0;i<200000;i++){ step++; int v=ri(n); int cur=s.a[v];
     int mn=INT_MAX; for(int k=0;k<K;k++){if(k!=cur&&s.sz[k]>=CAP)continue; mn=min(mn,s.conn[v][k]);}
     double wts[10]; double sum=0;
     for(int k=0;k<K;k++){ if(k!=cur&&s.sz[k]>=CAP){wts[k]=0;continue;}
       int d=s.conn[v][k]-mn; if(d>127)d=127; wts[k]=exptab[d]; sum+=wts[k]; }
     double r=rd()*sum; int t=cur;
     for(int k=0;k<K;k++){r-=wts[k]; if(r<=0){t=k;break;}}
     if(t!=cur)s.move_node(v,t);
     if(s.score<best){best=s.score;bestState=s;save_best(s,out);
       if(verbose)cerr<<"[hb] step "<<step<<" T "<<T<<" best "<<best<<"\n";}
   }
   double elapsed=chrono::duration<double>(chrono::steady_clock::now()-start).count();
   if(chrono::steady_clock::now()>=deadline)break;
   double frac=min(1.0,elapsed/total_secs);
   T=T0*pow(T1/T0,pow(frac,shape)); build_tab(T);
 }
 if(verbose)cerr<<"[hb] done step "<<step<<" best "<<best<<"\n";
 return bestState;
}


// ---- solver5 additions ----
State repair_greedy(State s, vector<int> rem, double noise, int cap){
 // s.a[v]=-1 for rem; conn recomputed in build-like fashion
 int sz[10]={0}; int conn[700][10]={0};
 for(int v=0;v<n;v++) if(s.a[v]>=0){sz[s.a[v]]++; for(auto[to,w]:adj[v])conn[to][s.a[v]]+=w;}
 vector<int> wdeg(n,0); for(int v=0;v<n;v++)for(auto[to,w]:adj[v])wdeg[v]+=w;
 sort(rem.begin(),rem.end(),[&](int x,int y){return wdeg[x]>wdeg[y];});
 for(int v:rem){int best=-1;double bv=1e100;
   for(int k=0;k<K;k++){if(sz[k]>=cap)continue; double val=conn[v][k]+noise*rd(); if(val<bv){bv=val;best=k;}}
   s.a[v]=best;sz[best]++; for(auto[to,w]:adj[v])conn[to][best]+=w;}
 s.build(); return s;
}
State destroy_repair(const State& base,int strat,double noise){
 State s=base; vector<int> rem;
 if(strat==0){ // 2-3 whole parts
   int np=2+ri(2); vector<int> parts; while((int)parts.size()<np){int p=ri(K); if(find(parts.begin(),parts.end(),p)==parts.end())parts.push_back(p);}
   for(int v=0;v<n;v++) if(find(parts.begin(),parts.end(),s.a[v])!=parts.end()){rem.push_back(v);s.a[v]=-1;}
 }else if(strat==1){ // conflicted + random
   vector<int> conf; for(int v=0;v<n;v++) if(s.conn[v][s.a[v]]>0)conf.push_back(v);
   for(int i=(int)conf.size()-1;i>0;i--)swap(conf[i],conf[ri(i+1)]);
   int take=min((int)conf.size(),80+ri(120));
   vector<int> inrem(n,0);
   for(int i=0;i<take;i++){rem.push_back(conf[i]);inrem[conf[i]]=1;s.a[conf[i]]=-1;}
   while((int)rem.size()<take+40){int v=ri(n); if(!inrem[v]){inrem[v]=1;rem.push_back(v);s.a[v]=-1;}}
 }else if(strat==2){ // BFS segment
   vector<int> inrem(n,0); int start=ri(n); rem.push_back(start);inrem[start]=1;
   int target=100+ri(150);
   while((int)rem.size()<target){int v=rem[ri(rem.size())]; int to=adj[v][ri(adj[v].size())].first;
     if(!inrem[to]){inrem[to]=1;rem.push_back(to);}}
   for(int v:rem)s.a[v]=-1;
 }else{ // random slice
   vector<int> p(n);iota(p.begin(),p.end(),0);
   for(int i=n-1;i>0;i--)swap(p[i],p[ri(i+1)]);
   int take=80+ri(170);
   for(int i=0;i<take;i++){rem.push_back(p[i]);s.a[p[i]]=-1;}
 }
 return repair_greedy(s,rem,noise,72);
}


// ---- fast heatbath with piecewise schedule ----
// flat adjacency
struct FlatAdj{ vector<int> off; vector<short> to; vector<short> w; };
FlatAdj build_flat(){
 FlatAdj f; f.off.resize(n+1,0);
 for(int v=0;v<n;v++) f.off[v+1]=f.off[v]+(int)adj[v].size();
 f.to.resize(f.off[n]); f.w.resize(f.off[n]);
 for(int v=0;v<n;v++){int i=f.off[v]; for(auto [t,w]:adj[v]){f.to[i]=t;f.w[i]=w;i++;}}
 return f;
}
// schedule: frac<0.08: T0->2.0 ; <0.85: 2.0->0.35 ; else 0.35->0.06 (geometric within segments)
double sched_T(double frac,double T0){
 if(frac<0.08) return T0*pow(2.0/T0,frac/0.08);
 if(frac<0.85) return 2.0*pow(0.35/2.0,(frac-0.08)/0.77);
 return 0.35*pow(0.06/0.35,(frac-0.85)/0.15);
}
State heatbath_fast(State s, chrono::steady_clock::time_point deadline, const string& out, double T0, double total_secs){
 FlatAdj fa=build_flat();
 static short conn[700][10];
 int sz[10]={0}; int a[700];
 for(int v=0;v<n;v++){a[v]=s.a[v];sz[a[v]]++;}
 for(int v=0;v<n;v++)for(int k=0;k<K;k++)conn[v][k]=0;
 for(int v=0;v<n;v++)for(int i=fa.off[v];i<fa.off[v+1];i++)conn[v][a[fa.to[i]]]+=fa.w[i];
 int score=0; for(int v=0;v<n;v++)score+=conn[v][a[v]]; score/=2;
 int best=score; State bestState=s; save_best(s,out);
 auto start=chrono::steady_clock::now(); long long step=0;
 double exptab[160];
 auto build_tab=[&](double T){for(int d=0;d<160;d++)exptab[d]=exp(-d/T);};
 double T=T0; build_tab(T);
 while(true){
   for(int i=0;i<400000;i++){ step++;
     int v=ri(n); int cur=a[v];
     short* cv=conn[v];
     int mn=1000000;
     for(int k=0;k<K;k++){ if(k!=cur&&sz[k]>=CAP)continue; if(cv[k]<mn)mn=cv[k]; }
     double wts[10]; double sum=0;
     for(int k=0;k<K;k++){ if(k!=cur&&sz[k]>=CAP){wts[k]=0;continue;}
       int d=cv[k]-mn; if(d>159)d=159; wts[k]=exptab[d]; sum+=wts[k]; }
     double r=rd()*sum; int t=cur;
     for(int k=0;k<K;k++){r-=wts[k]; if(r<=0){t=k;break;}}
     if(t!=cur){
       score+=cv[t]-cv[cur];
       for(int j=fa.off[v];j<fa.off[v+1];j++){ short* cto=conn[fa.to[j]]; cto[cur]-=fa.w[j]; cto[t]+=fa.w[j]; }
       sz[cur]--;sz[t]++;a[v]=t;
       if(score<best){best=score; bestState.a.assign(a,a+n); bestState.build(); save_best(bestState,out);
         cerr<<"[hbf] step "<<step<<" T "<<T<<" best "<<best<<"\n";}
     }
   }
   double elapsed=chrono::duration<double>(chrono::steady_clock::now()-start).count();
   if(chrono::steady_clock::now()>=deadline)break;
   double frac=min(1.0,elapsed/total_secs);
   T=sched_T(frac,T0); build_tab(T);
 }
 cerr<<"[hbf] done step "<<step<<" best "<<best<<"\n";
 return bestState;
}

// ---- FM/KL locked-gain passes + ILS (solver2 addition) ----
// One FM pass: repeatedly apply the best (within slack) move of an unlocked
// vertex, lock it, remember the best prefix, roll back the rest.
// Returns score improvement (>=0 means score dropped by that much).
// If allow_plateau and best prefix ties start score, keep it w.p. 1/2.
int fm_pass(State& s,int slack,bool allow_plateau,int max_steps){
 int start=s.score;
 vector<char> locked(n,0);
 struct Mv{int v,from,to;};
 vector<Mv> seq; seq.reserve(max_steps);
 int bestScore=start,bestLen=0;
 vector<tuple<int,int,int>> cands; cands.reserve(1024);
 for(int step=0;step<max_steps;step++){
   int bd=INT_MAX; cands.clear();
   for(int v=0;v<n;v++){ if(locked[v])continue; int cur=s.a[v]; int cc=s.conn[v][cur];
     for(int t=0;t<K;t++){ if(t==cur||s.sz[t]>=CAP)continue;
       int d=s.conn[v][t]-cc;
       if(d<bd){bd=d;cands.clear();cands.emplace_back(d,v,t);}
       else if(d<=bd+slack) cands.emplace_back(d,v,t);
     }
   }
   if(cands.empty())break;
   // cands may contain stale entries with d>bd+slack from before bd dropped
   int cnt=0; for(auto&c:cands) if(get<0>(c)<=bd+slack) cands[cnt++]=c;
   auto [d,v,t]=cands[ri(cnt)];
   seq.push_back({v,s.a[v],t});
   s.move_node(v,t); locked[v]=1;
   if(s.score<bestScore){bestScore=s.score;bestLen=(int)seq.size();}
   else if(allow_plateau && s.score==bestScore && bestScore==start && rd()<0.3) bestLen=(int)seq.size();
   if(step>80 && s.score>start+90) break; // hopeless tail, save time
 }
 for(int i=(int)seq.size()-1;i>=bestLen;i--) s.move_node(seq[i].v,seq[i].from);
 return start-s.score;
}
// KL-style locked swap pass with candidate restriction:
// for each unlocked v consider its 2 lowest-conn target groups and scan
// unlocked members there. Expensive; use sparingly as a finisher.
int kl_pass(State& s,int slack,int max_steps){
 int start=s.score;
 vector<char> locked(n,0);
 struct Sw{int v,u;};
 vector<Sw> seq; seq.reserve(max_steps);
 int bestScore=start,bestLen=0;
 vector<int> members[10];
 vector<tuple<int,int,int>> cands; cands.reserve(4096);
 for(int step=0;step<max_steps;step++){
   for(int k=0;k<K;k++)members[k].clear();
   for(int v=0;v<n;v++) if(!locked[v]) members[s.a[v]].push_back(v);
   int bd=INT_MAX; cands.clear();
   for(int v=0;v<n;v++){ if(locked[v])continue; int cur=s.a[v];
     // two best target groups by conn
     int t1=-1,t2=-1,c1=INT_MAX,c2=INT_MAX;
     for(int t=0;t<K;t++){ if(t==cur)continue; int c=s.conn[v][t];
       if(c<c1){c2=c1;t2=t1;c1=c;t1=t;} else if(c<c2){c2=c;t2=t;} }
     for(int t:{t1,t2}){ if(t<0)continue;
       for(int u:members[t]){ if(u<=v)continue;
         int d=s.delta_swap(v,u);
         if(d<bd){bd=d;cands.clear();cands.emplace_back(d,v,u);}
         else if(d<=bd+slack) cands.emplace_back(d,v,u);
       }
     }
   }
   if(cands.empty())break;
   int cnt=0; for(auto&c:cands) if(get<0>(c)<=bd+slack) cands[cnt++]=c;
   auto [d,v,u]=cands[ri(cnt)];
   seq.push_back({v,u});
   s.swap_nodes(v,u); locked[v]=1; locked[u]=1;
   if(s.score<bestScore){bestScore=s.score;bestLen=(int)seq.size();}
   if(step>40 && s.score>start+90) break;
 }
 for(int i=(int)seq.size()-1;i>=bestLen;i--) s.swap_nodes(seq[i].v,seq[i].u);
 return start-s.score;
}
// Polish: FM passes (slack 0/1 alternating) until no improvement; optional KL finisher.
State fm_polish(State s,bool use_kl){
 for(int pass=0;pass<40;pass++){
   int imp=fm_pass(s,pass%3==2?1:0,true,700);
   if(imp<=0){
     if(use_kl){ int imp2=kl_pass(s,0,120); if(imp2>0) continue; }
     // one randomized slack pass to escape plateau determinism
     if(pass<39 && fm_pass(s,2,true,700)>0) continue;
     break;
   }
 }
 return s;
}
void fm_perturb(State& s,int k,int type){
 if(type==0){ // conflicted-biased random swaps
   for(int i=0;i<k;i++){ int v=ri(n); if(s.conn[v][s.a[v]]==0 && rd()<0.7){i--;continue;}
     int u=ri(n); if(s.a[v]!=s.a[u]) s.swap_nodes(v,u); }
 }else if(type==1){ // guided moves: conflicted v to one of 3 lowest-conn groups
   for(int i=0;i<k;i++){ int v=ri(n); int cur=s.a[v]; if(s.conn[v][cur]==0 && rd()<0.7){i--;continue;}
     int ts[9],cs[9],m=0;
     for(int t=0;t<K;t++) if(t!=cur){ts[m]=t;cs[m]=s.conn[v][t];m++;}
     for(int a2=0;a2<3;a2++)for(int b2=a2+1;b2<m;b2++)if(cs[b2]<cs[a2]){swap(cs[a2],cs[b2]);swap(ts[a2],ts[b2]);}
     int t=ts[ri(3)];
     if(s.sz[t]<CAP) s.move_node(v,t);
     else { int u; do{u=ri(n);}while(s.a[u]!=t); s.swap_nodes(v,u); }
   }
 }else if(type==2){ // BFS cluster scattered to best groups
   vector<int> cl; vector<char> incl(n,0); int seed=ri(n); cl.push_back(seed); incl[seed]=1;
   while((int)cl.size()<k){ int v=cl[ri(cl.size())]; int to=adj[v][ri(adj[v].size())].first;
     if(!incl[to]){incl[to]=1;cl.push_back(to);} }
   for(int v:cl){ int cur=s.a[v]; int bt=-1,bc=INT_MAX;
     for(int t=0;t<K;t++){ if(t==cur||s.sz[t]>=CAP)continue; int c=s.conn[v][t]+ri(6); if(c<bc){bc=c;bt=t;} }
     if(bt>=0) s.move_node(v,bt); }
 }else{ // scatter most-conflicted members of one group
   int g=ri(K); vector<int> mem;
   for(int v=0;v<n;v++) if(s.a[v]==g) mem.push_back(v);
   sort(mem.begin(),mem.end(),[&](int x,int y){return s.conn[x][g]>s.conn[y][g];});
   int take=min(k,(int)mem.size());
   for(int i=0;i<take;i++){ int v=mem[i]; int bt=-1,bc=INT_MAX;
     for(int t=0;t<K;t++){ if(t==g||s.sz[t]>=CAP)continue; int c=s.conn[v][t]+ri(4); if(c<bc){bc=c;bt=t;} }
     if(bt>=0) s.move_node(v,bt); }
 }
}

// ---- Breakout-style fast tabu (solver2 addition) ----
// Fast gain maintenance: gain[v]/argt[v] cached, refreshed for moved vertex
// and its neighbours only. Selection scans 700 cached gains (vs 700x9 conn
// scan + candidate vector in focused_tabu). Tabu + aspiration, adaptive
// directed perturbation with assignment-frequency penalty, occasional
// best-swap intensification, restart-from-best on long stagnation.
struct FastTabu{
 int a[700]; int sz[10]={0}; short conn[700][10]; int gain[700]; int argt[700]; int tmask[700];
 int score=0;
 void recompute_gain(int v){
   int cur=a[v]; int cc=conn[v][cur]; int bd=INT_MAX,bt=-1;
   for(int t=0;t<K;t++){ if(t==cur||sz[t]>=CAP||!(tmask[v]>>t&1))continue; int d=conn[v][t]-cc;
     if(d<bd){bd=d;bt=t;} }
   gain[v]=bd; argt[v]=bt;
 }
 void build_from(const State& s){
   for(int k=0;k<K;k++)sz[k]=0;
   for(int v=0;v<n;v++){a[v]=s.a[v];sz[a[v]]++;tmask[v]=(1<<K)-1;}
   for(int v=0;v<n;v++)for(int k=0;k<K;k++)conn[v][k]=0;
   for(int v=0;v<n;v++)for(auto[to,w]:adj[v])conn[v][a[to]]+=w;
   score=0; for(int v=0;v<n;v++)score+=conn[v][a[v]]; score/=2;
   for(int v=0;v<n;v++)recompute_gain(v);
 }
 State to_state() const { State s; s.a.assign(a,a+n); s.build(); return s; }
 void apply_move(int v,int t){
   int cur=a[v]; if(cur==t)return;
   score+=conn[v][t]-conn[v][cur];
   bool t_full=(sz[t]+1>=CAP); bool cur_freed=(sz[cur]>=CAP);
   for(auto[to,w]:adj[v]){conn[to][cur]-=w;conn[to][t]+=w;}
   sz[cur]--;sz[t]++;a[v]=t;
   recompute_gain(v); for(auto[to,w]:adj[v])recompute_gain(to);
   if(t_full||cur_freed) for(int x=0;x<n;x++){
     if(t_full && argt[x]==t) recompute_gain(x);
     else if(cur_freed && a[x]!=cur && conn[x][cur]-conn[x][a[x]]<gain[x]) recompute_gain(x);
   }
 }
 void apply_swap(int v,int u){
   int av=a[v],au=a[u]; if(av==au)return;
   score+=(conn[v][au]-conn[v][av])+(conn[u][av]-conn[u][au])-2*(int)Wmat[v][u];
   for(auto[to,w]:adj[v]){conn[to][av]-=w;conn[to][au]+=w;}
   for(auto[to,w]:adj[u]){conn[to][au]-=w;conn[to][av]+=w;}
   a[v]=au;a[u]=av;
   recompute_gain(v);recompute_gain(u);
   for(auto[to,w]:adj[v])recompute_gain(to);
   for(auto[to,w]:adj[u])recompute_gain(to);
 }
 int delta_swap_ft(int v,int u) const {
   int av=a[v],au=a[u];
   return (conn[v][au]-conn[v][av])+(conn[u][av]-conn[u][au])-2*(int)Wmat[v][u];
 }
};
State bls_run(State init, chrono::steady_clock::time_point deadline, const string& out,
              int tenure_base,int slack,long long patience,double beta,bool verbose=true){
 FastTabu ft; ft.build_from(init);
 int best=ft.score; State bestState=init; save_best(init,out);
 if(verbose)cerr<<"[bls] init "<<best<<"\n";
 static int tabu_until[700][10];
 for(int v=0;v<n;v++)for(int k=0;k<K;k++)tabu_until[v][k]=-1000000000;
 static int freq[700][10];
 for(int v=0;v<n;v++)for(int k=0;k<K;k++)freq[v][k]=0;
 long long iter=0,phases=0;
 int L=10;
 array<int,700> curAssign; for(int v=0;v<n;v++)curAssign[v]=ft.a[v];
 int curScore=best;
 auto t0=chrono::steady_clock::now();
 vector<char> movable(n,1); int subsetMask=(1<<K)-1;
 while(chrono::steady_clock::now()<deadline){
   phases++;
   // --- choose movable subset: half the phases restrict to 2-3 groups ---
   fill(movable.begin(),movable.end(),1); subsetMask=(1<<K)-1;
   if(ri(10)<5){
     int g1=ri(K),g2; do{g2=ri(K);}while(g2==g1);
     subsetMask=(1<<g1)|(1<<g2);
     if(ri(2)){ int g3; do{g3=ri(K);}while(g3==g1||g3==g2); subsetMask|=(1<<g3); }
     for(int v=0;v<n;v++){ movable[v]=(subsetMask>>ft.a[v]&1); ft.tmask[v]=movable[v]?subsetMask:0; }
     for(int v=0;v<n;v++) ft.recompute_gain(v);
   }
   // --- tabu phase from current (already perturbed) state ---
   int phaseBest=ft.score; array<int,700> phaseAssign;
   for(int v=0;v<n;v++)phaseAssign[v]=ft.a[v];
   long long since_phase=0;
   while(since_phase<patience && chrono::steady_clock::now()<deadline){
     iter++; since_phase++;
     int bd=INT_MAX,bv=-1,bt=-1,cnt=0;
     for(int v=0;v<n;v++){
       if(!movable[v]||ft.conn[v][ft.a[v]]==0) continue;
       int t=ft.argt[v]; if(t<0)continue;
       int d=ft.gain[v];
       if(bd!=INT_MAX && d>bd+slack) continue;
       if(tabu_until[v][t]>=iter && ft.score+d>=best){
         // try best non-tabu target for this vertex
         int cur=ft.a[v],ad=INT_MAX,at=-1;
         for(int t2=0;t2<K;t2++){ if(t2==cur||ft.sz[t2]>=CAP||!(ft.tmask[v]>>t2&1))continue;
           if(tabu_until[v][t2]>=iter && ft.score+ft.conn[v][t2]-ft.conn[v][cur]>=best)continue;
           int d2=ft.conn[v][t2]-ft.conn[v][cur]; if(d2<ad){ad=d2;at=t2;} }
         if(at<0) continue; t=at; d=ad;
         if(bd!=INT_MAX && d>bd+slack) continue;
       }
       if(d<bd){bd=d;bv=v;bt=t;cnt=1;}
       else {cnt++; if(ri(cnt)==0){bv=v;bt=t;}}
     }
     if(bv<0) break;
     int cur=ft.a[bv];
     ft.apply_move(bv,bt);
     tabu_until[bv][cur]=iter+tenure_base+ri(tenure_base+1);
     if(ft.score<phaseBest){phaseBest=ft.score;since_phase=0;
       for(int v=0;v<n;v++)phaseAssign[v]=ft.a[v];}
   }
   if(chrono::steady_clock::now()>=deadline)break;
   // swap intensification if phase best is promising
   if(phaseBest<best+30){
     State ps; ps.a.assign(phaseAssign.begin(),phaseAssign.end()); ps.build();
     FastTabu ft2; ft2.build_from(ps);
     int bd=INT_MAX,bv=-1,bu=-1;
     for(int v=0;v<n;v++)for(int u=v+1;u<n;u++){ if(ft2.a[v]==ft2.a[u])continue;
       int d=ft2.delta_swap_ft(v,u); if(d<bd){bd=d;bv=v;bu=u;} }
     if(bd<0){ ft2.apply_swap(bv,bu); phaseBest=ft2.score;
       for(int v=0;v<n;v++)phaseAssign[v]=ft2.a[v]; }
   }
   for(int v=0;v<n;v++)freq[v][phaseAssign[v]]++;
   if(phases%60==0) for(int v=0;v<n;v++)for(int k=0;k<K;k++)freq[v][k]/=2;
   // --- acceptance + adaptive L ---
   if(phaseBest<best){
     best=phaseBest; curAssign=phaseAssign; curScore=phaseBest;
     bestState.a.assign(phaseAssign.begin(),phaseAssign.end()); bestState.build();
     save_best(bestState,out); L=max(4,L-3);
     double el=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
     if(verbose)cerr<<"[bls] phase "<<phases<<" iter "<<iter<<" t "<<el<<" NEW BEST "<<best<<" L "<<L<<"\n";
   }else if(phaseBest<=best+2){
     curAssign=phaseAssign; curScore=phaseBest; L=min(36,L+3);
   }else{
     // restart from global best; tune L by how far phase landed
     for(int v=0;v<n;v++)curAssign[v]=bestState.a[v]; curScore=best;
     if(phaseBest>best+10) L=max(4,L-4);
   }
   if(verbose && phases%100==0) cerr<<"[bls] phase "<<phases<<" iter "<<iter<<" phaseBest "<<phaseBest
                                     <<" best "<<best<<" L "<<L<<"\n";
   // --- directed perturbation of cur ---
   if(phases%40==0){ State child=destroy_repair(bestState,ri(4),0.3+rd()*4.0); ft.build_from(child); continue; }
   { State cs; cs.a.assign(curAssign.begin(),curAssign.end()); cs.build(); ft.build_from(cs); }
   int ptype=ri(10);
   if(ptype<7){
     double scale=beta/max(1.0,(double)min<long long>(phases,60));
     for(int i=0;i<L;i++){
       double bc=1e100; int bv=-1,bt=-1;
       for(int cand=0;cand<160;cand++){ int v=ri(n); if(!movable[v]||ft.conn[v][ft.a[v]]==0)continue;
         int cur=ft.a[v];
         for(int t=0;t<K;t++){ if(t==cur||ft.sz[t]>=CAP||!(subsetMask>>t&1))continue;
           double c=(ft.conn[v][t]-ft.conn[v][cur])+scale*freq[v][t]+rd()*2.0;
           if(c<bc){bc=c;bv=v;bt=t;} }
       }
       if(bv<0)break;
       int cur=ft.a[bv]; ft.apply_move(bv,bt);
       tabu_until[bv][cur]=iter+tenure_base;
     }
   }else if(ptype<9){
     for(int i=0;i<L;i++){ int v=ri(n),u=ri(n);
       if(movable[v]&&movable[u]&&ft.a[v]!=ft.a[u]) ft.apply_swap(v,u); }
   }else{
     vector<int> cl; vector<char> incl(n,0); int seed=ri(n); cl.push_back(seed); incl[seed]=1;
     while((int)cl.size()<L){ int v=cl[ri(cl.size())]; int to=adj[v][ri(adj[v].size())].first;
       if(!incl[to]){incl[to]=1;cl.push_back(to);} }
     for(int v:cl){ if(!movable[v])continue; int t=ri(K); if((subsetMask>>t&1)&&t!=ft.a[v]&&ft.sz[t]<CAP) ft.apply_move(v,t); }
   }
 }
 if(verbose)cerr<<"[bls] done iter "<<iter<<" phases "<<phases<<" best "<<best<<"\n";
 return bestState;
}
// ---- Path relinking + consensus crossover (solver2 addition) ----
// Align s's labels to ref by greedy max-overlap matching; return relabelled a[].
vector<int> align_to(const State& ref,const State& s){
 int ov[10][10]={0}; for(int v=0;v<n;v++)ov[ref.a[v]][s.a[v]]++;
 int usedx[10]={0},usedy[10]={0},mp[10];
 for(int i=0;i<K;i++){int bi=-1,bj=-1,bv=-1;
   for(int x=0;x<K;x++)if(!usedx[x])for(int y=0;y<K;y++)if(!usedy[y])if(ov[x][y]>bv){bv=ov[x][y];bi=x;bj=y;}
   usedx[bi]=usedy[bj]=1;mp[bj]=bi;}
 vector<int> a(n); for(int v=0;v<n;v++)a[v]=mp[s.a[v]]; return a;
}
// Walk A -> B (aligned) moving differing vertices in min-delta order;
// return the best intermediate state seen along the path.
State path_relink(const State& A,const State& B){
 vector<int> target=align_to(A,B);
 State s=A;
 vector<char> rem(n,0); int nrem=0;
 for(int v=0;v<n;v++) if(s.a[v]!=target[v]){rem[v]=1;nrem++;}
 State best=s; int bestScore=s.score;
 while(nrem>0){
   int bd=INT_MAX,bv=-1;
   for(int v=0;v<n;v++){ if(!rem[v])continue; int t=target[v];
     if(s.sz[t]>=CAP)continue;
     int d=s.conn[v][t]-s.conn[v][s.a[v]]+(ri(3)==0?ri(2):0);
     if(d<bd){bd=d;bv=v;} }
   if(bv>=0){ s.move_node(bv,target[bv]); rem[bv]=0; nrem--; }
   else{ // all targets full: best swap of a remaining v with remaining u in its target group
     int bsd=INT_MAX,bsv=-1,bsu=-1;
     for(int v=0;v<n;v++){ if(!rem[v])continue; int t=target[v];
       for(int u=0;u<n;u++){ if(!rem[u]||s.a[u]!=t)continue;
         int d=s.delta_swap(v,u); if(d<bsd){bsd=d;bsv=v;bsu=u;} } }
     if(bsv<0) break;
     s.swap_nodes(bsv,bsu);
     if(s.a[bsv]==target[bsv]){rem[bsv]=0;nrem--;}
     if(s.a[bsu]==target[bsu]){rem[bsu]=0;nrem--;}
   }
   if(s.score<bestScore){bestScore=s.score;best=s;}
 }
 return best;
}
// Consensus child: align m pool members, fix vertices whose modal share
// >= thresh, greedy-repair the rest with noise.
State consensus_child(const vector<State>& pool,int m,int thresh,double noise){
 vector<int> idx(pool.size()); iota(idx.begin(),idx.end(),0);
 for(int i=(int)idx.size()-1;i>0;i--)swap(idx[i],idx[ri(i+1)]);
 const State& ref=pool[idx[0]];
 vector<vector<int>> aligned;
 for(int i=0;i<m && i<(int)idx.size();i++) aligned.push_back(align_to(ref,pool[idx[i]]));
 State s; s.a.assign(n,-1); vector<int> rem;
 for(int v=0;v<n;v++){ int cnt[10]={0};
   for(auto&al:aligned)cnt[al[v]]++;
   int bg=max_element(cnt,cnt+K)-cnt;
   if(cnt[bg]>=thresh) s.a[v]=bg; else rem.push_back(v);
 }
 // respect cap: if a fixed group overflows, unfix its least-consensus members
 // (repair_greedy assumes fixed part within cap)
 int sz[10]={0}; for(int v=0;v<n;v++)if(s.a[v]>=0)sz[s.a[v]]++;
 for(int g=0;g<K;g++) while(sz[g]>CAP){
   int bv=-1; for(int v=0;v<n;v++) if(s.a[v]==g){bv=v;break;}
   s.a[bv]=-1; rem.push_back(bv); sz[g]--;
 }
 return repair_greedy(s,rem,noise,72);
}

// ---- Fast heatbath segment with geometric T schedule (solver2 addition) ----
State hb_segment(State s, chrono::steady_clock::time_point deadline, double Thi,double Tlo,double secs,State* endOut=nullptr){
 FlatAdj fa=build_flat();
 static short conn[700][10];
 int sz[10]={0}; int a[700];
 for(int v=0;v<n;v++){a[v]=s.a[v];sz[a[v]]++;}
 for(int v=0;v<n;v++)for(int k=0;k<K;k++)conn[v][k]=0;
 for(int v=0;v<n;v++)for(int i=fa.off[v];i<fa.off[v+1];i++)conn[v][a[fa.to[i]]]+=fa.w[i];
 int score=0; for(int v=0;v<n;v++)score+=conn[v][a[v]]; score/=2;
 int best=score; State bestState=s;
 auto start=chrono::steady_clock::now();
 double exptab[160];
 auto build_tab=[&](double T){for(int d=0;d<160;d++)exptab[d]=exp(-d/T);};
 double T=Thi; build_tab(T);
 while(true){
   for(int i=0;i<400000;i++){
     int v=ri(n); int cur=a[v]; short* cv=conn[v];
     int mn=1000000;
     for(int k=0;k<K;k++){ if(k!=cur&&sz[k]>=CAP)continue; if(cv[k]<mn)mn=cv[k]; }
     double wts[10]; double sum=0;
     for(int k=0;k<K;k++){ if(k!=cur&&sz[k]>=CAP){wts[k]=0;continue;}
       int d=cv[k]-mn; if(d>159)d=159; wts[k]=exptab[d]; sum+=wts[k]; }
     double r=rd()*sum; int t=cur;
     for(int k=0;k<K;k++){r-=wts[k]; if(r<=0){t=k;break;}}
     if(t!=cur){
       score+=cv[t]-cv[cur];
       for(int j=fa.off[v];j<fa.off[v+1];j++){ short* cto=conn[fa.to[j]]; cto[cur]-=fa.w[j]; cto[t]+=fa.w[j]; }
       sz[cur]--;sz[t]++;a[v]=t;
       if(score<best){best=score; bestState.a.assign(a,a+n); bestState.build();}
     }
   }
   double elapsed=chrono::duration<double>(chrono::steady_clock::now()-start).count();
   if(chrono::steady_clock::now()>=deadline)break;
   double frac=min(1.0,elapsed/secs);
   T=Thi*pow(Tlo/Thi,frac); build_tab(T);
 }
 if(endOut){endOut->a.assign(a,a+n);endOut->build();}
 return bestState;
}

int main(int argc,char**argv){
 string mode=argc>1?argv[1]:"ftabu";
 double secs=argc>2?atof(argv[2]):60;
 rng_state=argc>3?strtoull(argv[3],nullptr,10):88172645463325252ULL; if(!rng_state)rng_state=12345;
 for(int i=0;i<20;i++)xr();
 string out=argc>4?argv[4]:"/tmp/logicpot/best3.txt";
 const char* ipath=getenv("INSTANCE_PATH"); ifstream in(ipath?ipath:"logicpot/instance.json"); string txt((istreambuf_iterator<char>(in)),istreambuf_iterator<char>());
 txt=txt.substr(txt.find("\"quarrels\""));
 vector<int> ints; int cur=0;bool innum=false,neg=false;
 for(char c:txt){if(c=='-')neg=true;else if(isdigit(c)){cur=cur*10+c-'0';innum=true;}else{if(innum){ints.push_back(neg?-cur:cur);cur=0;innum=false;}neg=false;}}
 adj.assign(n,{}); Wmat.assign(n,{}); for(auto&r:Wmat)r.fill(0);
 for(size_t i=0;i+2<ints.size();i+=3){int a=ints[i],b=ints[i+1],w=ints[i+2];adj[a].push_back({b,w});adj[b].push_back({a,w});Wmat[a][b]=Wmat[b][a]=w;}
 auto deadline=chrono::steady_clock::now()+chrono::milliseconds((long long)(secs*1000));
 auto get_init=[&](string init)->State{
   if(init=="greedy")return greedy_init(2.0,72);
   if(init=="random")return random_init();
   return load_state(init);
 };







 if(mode=="hbtabu"){
   string init=argc>5?argv[5]:"random";
   double cycleSecs=argc>6?atof(argv[6]):6.0;
   double peak0=argc>7?atof(argv[7]):1.1;
   double peak1=argc>8?atof(argv[8]):0.55;
   State globalBest=get_init(init); save_best(globalBest,out);
   cerr<<"[hbtabu] init "<<globalBest.score<<"\n";
   auto t0=chrono::steady_clock::now();
   int cycle=0; State cur=globalBest;
   while(chrono::steady_clock::now()<deadline){
     cycle++;
     double elapsed=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
     double frac=min(1.0,elapsed/secs);
     double peak=peak0*pow(peak1/peak0,frac);
     // from scratch-ish states need hotter start
     if(globalBest.score>900) peak=max(peak,2.5*(1.0-frac)+0.8*frac);
     auto dl=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(cycleSecs*1000)));
     State hbEnd; State hb=hb_segment(cur,dl,peak,0.07,cycleSecs,&hbEnd);
     if(hb.score<globalBest.score){globalBest=hb;save_best(hb,out);
       cerr<<"[hbtabu] NEW GLOBAL (hb) "<<hb.score<<"\n";}
     double polishSecs=min(1.5,cycleSecs*0.25);
     auto dl2=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(polishSecs*1000)));
     State b=bls_run(hbEnd,dl2,"",25,1,1500,12.0,false);
     double el=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
     cerr<<"[hbtabu] cycle "<<cycle<<" t "<<el<<" peak "<<peak<<" hb "<<hb.score
         <<" end "<<hbEnd.score<<" polished "<<b.score<<" global "<<globalBest.score<<"\n";
     if(b.score<globalBest.score){globalBest=b;save_best(b,out);cur=b;
       cerr<<"[hbtabu] NEW GLOBAL "<<b.score<<"\n";}
     else if(b.score<=globalBest.score+4 && ri(2)) cur=b;
     else cur=globalBest;
   }
   cerr<<"FINAL hbtabu "<<globalBest.score<<" cycles "<<cycle<<"\n";
 }else
 if(mode=="pr"){
   string init=argc>5?argv[5]:"greedy";
   string poolfile=argc>6?argv[6]:"pool.txt";
   double polishSecs=argc>7?atof(argv[7]):0.8;
   vector<State> pool; ifstream pf(poolfile); string line;
   while(getline(pf,line)){ if(line.empty())continue; pool.push_back(load_state(line)); }
   State globalBest=get_init(init); save_best(globalBest,out);
   cerr<<"[pr] pool "<<pool.size()<<" init "<<globalBest.score<<"\n";
   auto t0=chrono::steady_clock::now(); int gen=0;
   while(chrono::steady_clock::now()<deadline){
     gen++;
     State child; int kind=ri(10);
     if(kind<6){ // path relinking
       const State& A=(kind<2)?globalBest:pool[ri(pool.size())];
       const State& B=pool[ri(pool.size())];
       child=path_relink(A,B);
       if(ri(3)==0) fm_perturb(child,3+ri(10),ri(4));
     }else{ // consensus
       int m=5+ri(7); int thresh=max(3,(int)(m*0.62));
       child=consensus_child(pool,m,thresh,0.3+rd()*3.0);
     }
     int childInit=child.score;
     double cs=polishSecs*(childInit<globalBest.score+10?2.5:(childInit>globalBest.score+60?0.4:1.0));
     auto dl=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(cs*1000)));
     State b=bls_run(child,dl,"",25,1,2500,12.0,false);
     if(b.score<globalBest.score){globalBest=b;save_best(b,out);
       double el=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
       cerr<<"[pr] gen "<<gen<<" t "<<el<<" NEW GLOBAL "<<b.score<<"\n";}
     // evolve pool: replace worst if better and not near-duplicate
     int worst=0; for(int i=0;i<(int)pool.size();i++)if(pool[i].score>pool[worst].score)worst=i;
     int mind=INT_MAX,mini=-1;
     for(int i=0;i<(int)pool.size();i++){int d=partition_distance(b,pool[i]); if(d<mind){mind=d;mini=i;}}
     if(mind<25){ if(b.score<pool[mini].score)pool[mini]=b; }
     else if(b.score<pool[worst].score) pool[worst]=b;
     if(gen%20==0){ vector<int> sc; for(auto&p2:pool)sc.push_back(p2.score); sort(sc.begin(),sc.end());
       cerr<<"[pr] gen "<<gen<<" kind "<<kind<<" childInit "<<childInit<<" child "<<b.score
           <<" global "<<globalBest.score<<" poolbest "<<sc[0]<<" poolmed "<<sc[sc.size()/2]<<"\n"; }
   }
   cerr<<"FINAL pr "<<globalBest.score<<" gens "<<gen<<"\n";
 }else
 if(mode=="bls"){
   string init=argc>5?argv[5]:"greedy";
   int tenure=argc>6?atoi(argv[6]):25;
   int slack=argc>7?atoi(argv[7]):1;
   long long patience=argc>8?atoll(argv[8]):20000;
   double beta=argc>9?atof(argv[9]):12.0;
   State s=get_init(init);
   State b=bls_run(s,deadline,out,tenure,slack,patience,beta);
   cerr<<"FINAL bls "<<b.score<<"\n";
 }else
 if(mode=="fm"){
   string init=argc>5?argv[5]:"greedy";
   string poolfile=argc>6?argv[6]:"";
   int use_kl=argc>7?atoi(argv[7]):1;
   vector<State> pool;
   if(!poolfile.empty()){ ifstream pf(poolfile); string line;
     while(getline(pf,line)){ if(line.empty())continue; pool.push_back(load_state(line)); }
     cerr<<"[fm] pool "<<pool.size()<<"\n"; }
   State cur=fm_polish(get_init(init),use_kl);
   State globalBest=cur; save_best(cur,out);
   cerr<<"[fm] init polished "<<cur.score<<"\n";
   int iter=0,fails=0,k=8;
   auto t0=chrono::steady_clock::now();
   while(chrono::steady_clock::now()<deadline){
     iter++;
     State s;
     int kind=ri(10);
     if(!pool.empty() && kind<3){ // GPX crossover best/pool or pool/pool + FM polish
       const State& p2=pool[ri(pool.size())];
       s=gpx_child(kind==0?globalBest:pool[ri(pool.size())],p2,72);
       if(kind==2) fm_perturb(s,4+ri(12),ri(4));
     }else{
       s=cur;
       fm_perturb(s,k,ri(4));
     }
     State b=fm_polish(s,use_kl && (iter%3==0));
     if(b.score<globalBest.score){ globalBest=b; cur=b; fails=0; k=8; save_best(b,out);
       double el=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
       cerr<<"[fm] iter "<<iter<<" t "<<el<<" NEW GLOBAL "<<b.score<<"\n"; }
     else if(b.score<=cur.score+2){ cur=b; fails++;
       if(b.score<cur.score) {} }
     else fails++;
     if(fails>0 && fails%25==0){ k=min(90,k+8); cur=globalBest; }
     if(fails>220){ fails=0; k=8;
       cur=pool.empty()?globalBest:fm_polish(pool[ri(pool.size())],false);
       if(cur.score>globalBest.score+25) cur=globalBest;
       cerr<<"[fm] restart iter "<<iter<<" cur "<<cur.score<<" global "<<globalBest.score<<"\n"; }
     if(iter%200==0) cerr<<"[fm] iter "<<iter<<" cur "<<cur.score<<" global "<<globalBest.score<<" k "<<k<<" fails "<<fails<<"\n";
   }
   cerr<<"FINAL fm "<<globalBest.score<<" iters "<<iter<<"\n";
 }else
 if(mode=="hbf"){
   string init=argc>5?argv[5]:"random";
   double T0=argc>6?atof(argv[6]):6.0;
   State s=get_init(init); cerr<<"init "<<s.score<<"\n";
   State b=heatbath_fast(s,deadline,out,T0,secs);
   cerr<<"FINAL hbf "<<b.score<<"\n";
 }else
 if(mode=="poolmem"){
   string poolfile=argc>5?argv[5]:"night/pool.txt";
   double childSecs=argc>6?atof(argv[6]):4.0;
   int tenure=argc>7?atoi(argv[7]):25;
   int slack=argc>8?atoi(argv[8]):1;
   vector<State> pop; ifstream pf(poolfile); string line;
   while(getline(pf,line)){ if(line.empty())continue; State s=load_state(line); pop.push_back(s); cerr<<"[pool] "<<line<<" "<<s.score<<"\n"; }
   sort(pop.begin(),pop.end(),[](const State&x,const State&y){return x.score<y.score;});
   State globalBest=pop[0]; save_best(globalBest,out);
   int gen=0;
   while(chrono::steady_clock::now()<deadline){
     gen++;
     auto tourn=[&](){int bi=ri(pop.size()); for(int i=0;i<2;i++){int j=ri(pop.size()); if(pop[j].score<pop[bi].score)bi=j;} return bi;};
     int i1=tourn();
     int i2=i1,bestd=-1;
     for(int t2=0;t2<6;t2++){int j=ri(pop.size()); if(j==i1)continue; int d=partition_distance(pop[i1],pop[j]); if(d>bestd){bestd=d;i2=j;}}
     if(i2==i1)i2=(i2+1)%pop.size();
     State child;
     int kind=gen%4;
     if(kind==3){ child=destroy_repair(pop[i1],ri(4),0.5+rd()*3); }
     else child=gpx_child(pop[i1],pop[i2],72);
     int childInit=child.score;
     double cs=childSecs*(childInit<globalBest.score+15?3.0:(childInit>globalBest.score+80?0.4:1.0));
     auto dl=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(cs*1000)));
     int tn=12+ri(34), sl=ri(3), pa=3000+ri(37000), pk=5+ri(16);
     State b=focused_tabu(child,dl,"",tn,tn,sl,pa,pk,false);
     cerr<<"[poolmem] gen "<<gen<<" kind "<<kind<<" parents "<<pop[i1].score<<","<<pop[i2].score<<" init "<<childInit<<" child "<<b.score<<" global "<<globalBest.score<<"\n";
     if(b.score<globalBest.score){globalBest=b;save_best(b,out);cerr<<"[poolmem] NEW GLOBAL "<<b.score<<"\n";}
     int worst=0; for(int i=0;i<(int)pop.size();i++)if(pop[i].score>pop[worst].score)worst=i;
     int mind=INT_MAX,mini=-1;
     for(int i=0;i<(int)pop.size();i++){int d=partition_distance(b,pop[i]); if(d<mind){mind=d;mini=i;}}
     if(mind<25){ if(b.score<pop[mini].score)pop[mini]=b; }
     else if(b.score<pop[worst].score) pop[worst]=b;
     if(gen%20==0){ cerr<<"[poolmem] pop:"; vector<int> sc; for(auto&p:pop)sc.push_back(p.score); sort(sc.begin(),sc.end()); for(int x:sc)cerr<<" "<<x; cerr<<"\n"; }
   }
   cerr<<"FINAL poolmem "<<globalBest.score<<" gens "<<gen<<"\n";
 }else if(mode=="lns"){
   string init=argc>5?argv[5]:"greedy";
   double childSecs=argc>6?atof(argv[6]):3.0;
   State cur=get_init(init); State globalBest=cur; save_best(cur,out);
   cerr<<"init "<<cur.score<<"\n"; int gen=0,since=0;
   while(chrono::steady_clock::now()<deadline){
     gen++; since++;
     State base=(since>40)?globalBest:cur;
     if(since>40){since=0;}
     State child=destroy_repair(base,gen%4,0.3+rd()*4.5);
     int childInit=child.score;
     double cs=childSecs*(childInit<globalBest.score+15?3.0:(childInit>globalBest.score+80?0.4:1.0));
     auto dl=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(cs*1000)));
     int tn=12+ri(34), sl=ri(3), pa=3000+ri(37000), pk=5+ri(16);
     State b=focused_tabu(child,dl,"",tn,tn,sl,pa,pk,false);
     cerr<<"[lns] gen "<<gen<<" strat "<<gen%4<<" base "<<base.score<<" init "<<childInit<<" child "<<b.score<<" global "<<globalBest.score<<"\n";
     if(b.score<globalBest.score){globalBest=b;save_best(b,out);cur=b;since=0;cerr<<"[lns] NEW GLOBAL "<<b.score<<"\n";}
     else if(b.score<=cur.score+2 || (b.score<=cur.score+7 && rd()<0.25)) cur=b;
   }
   cerr<<"FINAL lns "<<globalBest.score<<" gens "<<gen<<"\n";
 }else if(mode=="hbcycle"){
   string init=argc>5?argv[5]:"random";
   int cycles=argc>6?atoi(argv[6]):6;
   double peak0=argc>7?atof(argv[7]):1.6;
   double peak1=argc>8?atof(argv[8]):0.7;
   State globalBest=get_init(init); save_best(globalBest,out);
   cerr<<"init "<<globalBest.score<<"\n";
   double per=secs/cycles;
   for(int c=0;c<cycles && chrono::steady_clock::now()<deadline;c++){
     double peak=peak0*pow(peak1/peak0,cycles>1?(double)c/(cycles-1):0);
     auto dl=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(per*1000)));
     State b=heatbath(globalBest,dl,out,peak,0.12,per,true,1.0);
     cerr<<"[hbcycle] cycle "<<c<<" peak "<<peak<<" result "<<b.score<<" global "<<globalBest.score<<"\n";
     if(b.score<globalBest.score)globalBest=b;
     save_best(globalBest,out);
   }
   cerr<<"FINAL hbcycle "<<globalBest.score<<"\n";

 }else if(mode=="sacycle"){
   string init=argc>5?argv[5]:"random";
   int cycles=argc>6?atoi(argv[6]):8;
   double peak0=argc>7?atof(argv[7]):2.2;
   double peak1=argc>8?atof(argv[8]):0.9;
   State globalBest=get_init(init); save_best(globalBest,out);
   cerr<<"init "<<globalBest.score<<"\n";
   double per=secs/cycles;
   for(int c=0;c<cycles && chrono::steady_clock::now()<deadline;c++){
     double peak=peak0*pow(peak1/peak0,cycles>1?(double)c/(cycles-1):0);
     State s=globalBest; int best=s.score; State bestState=s;
     auto cstart=chrono::steady_clock::now();
     auto cdl=min(deadline,cstart+chrono::milliseconds((long long)(per*1000)));
     long long step=0;
     while(chrono::steady_clock::now()<cdl){
       double frac=chrono::duration<double>(chrono::steady_clock::now()-cstart).count()/per;
       double T=peak*pow(0.08/peak,min(1.0,frac));
       for(int i=0;i<200000;i++){ step++;
         if(rd()<0.25){ // swap
           int v=ri(n),u=ri(n); if(s.a[v]==s.a[u])continue;
           int d=s.delta_swap(v,u);
           if(d<=0 || rd()<exp(-d/T)){ s.swap_nodes(v,u); }
         }else{ // move, biased to conflicted
           int v=ri(n); int cur=s.a[v]; if(s.conn[v][cur]==0 && rd()<0.8) continue;
           int t=ri(K-1); if(t>=cur)t++;
           if(s.sz[t]>=CAP) continue;
           int d=s.conn[v][t]-s.conn[v][cur];
           if(d<=0 || rd()<exp(-d/T)) s.move_node(v,t);
         }
         if(s.score<best){best=s.score;bestState=s;save_best(s,out);cerr<<"[sa] cycle "<<c<<" step "<<step<<" T "<<T<<" best "<<best<<"\n";}
       }
     }
     cerr<<"[sacycle] cycle "<<c<<" peak "<<peak<<" result "<<best<<" global "<<globalBest.score<<"\n";
     if(best<globalBest.score)globalBest=bestState;
     save_best(globalBest,out);
   }
   cerr<<"FINAL sacycle "<<globalBest.score<<"\n";
 }else
 if(mode=="hb"){
   string init=argc>5?argv[5]:"random";
   double T0=argc>6?atof(argv[6]):5.0;
   double T1=argc>7?atof(argv[7]):0.3;
   double shape=argc>8?atof(argv[8]):1.0;
   State s=get_init(init); cerr<<"init "<<s.score<<"\n";
   State b=heatbath(s,deadline,out,T0,T1,secs,true,shape);
   cerr<<"FINAL hb "<<b.score<<"\n";
 }else
 if(mode=="ftabu"){
   string init=argc>5?argv[5]:"greedy";
   int tenure=argc>6?atoi(argv[6]):30;
   int slack=argc>7?atoi(argv[7]):1;
   int pa=argc>8?atoi(argv[8]):20000;
   int pk=argc>9?atoi(argv[9]):10;
   State s=get_init(init); cerr<<"init "<<s.score<<"\n";
   State b=focused_tabu(s,deadline,out,tenure,tenure,slack,pa,pk);
   cerr<<"FINAL ftabu "<<b.score<<"\n";
 }else if(mode=="walk"){
   string init=argc>5?argv[5]:"greedy";
   double p=argc>6?atof(argv[6]):0.15;
   long long ra=argc>7?atoll(argv[7]):3000000;
   State s=get_init(init); cerr<<"init "<<s.score<<"\n";
   State b=walksat(s,deadline,out,p,0,ra);
   cerr<<"FINAL walk "<<b.score<<"\n";
 }else if(mode=="memetic"){
   int popSize=argc>5?atoi(argv[5]):14;
   double initSecs=argc>6?atof(argv[6]):3.0;
   double childSecs=argc>7?atof(argv[7]):2.0;
   vector<State> pop;
   State globalBest; globalBest.score=INT_MAX;
   for(int i=0;i<popSize && chrono::steady_clock::now()<deadline;i++){
     State s=(i%3==2)?random_init():greedy_init(0.5+rd()*4,72);
     auto dl=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(initSecs*1000)));
     State b=focused_tabu(s,dl,"",30,30,1,20000,10,false);
     pop.push_back(b);
     if(b.score<globalBest.score){globalBest=b;save_best(b,out);}
     cerr<<"[mem] pop "<<i<<" score "<<b.score<<" global "<<globalBest.score<<"\n";
   }
   int gen=0;
   while(chrono::steady_clock::now()<deadline){
     gen++;
     // tournament parents
     auto tourn=[&](){int bi=ri(pop.size()); for(int i=0;i<2;i++){int j=ri(pop.size()); if(pop[j].score<pop[bi].score)bi=j;} return bi;};
     int i1=tourn(),i2=tourn(); if(i2==i1)i2=(i2+1)%pop.size();
     State child=gpx_child(pop[i1],pop[i2],72);
     int childInit=child.score;
     auto dl=min(deadline,chrono::steady_clock::now()+chrono::milliseconds((long long)(childSecs*1000)));
     State b=focused_tabu(child,dl,"",30,30,1,20000,10,false);
     cerr<<"[mem] gen "<<gen<<" parents "<<pop[i1].score<<","<<pop[i2].score<<" childInit "<<childInit<<" child "<<b.score<<" global "<<globalBest.score<<"\n";
     if(b.score<globalBest.score){globalBest=b;save_best(b,out);cerr<<"[mem] NEW GLOBAL "<<b.score<<"\n";}
     // replace worst if better and not too similar to existing (or replace most similar worse)
     int worst=0; for(int i=0;i<(int)pop.size();i++)if(pop[i].score>pop[worst].score)worst=i;
     int mind=INT_MAX,mini=-1;
     for(int i=0;i<(int)pop.size();i++){int d=partition_distance(b,pop[i]); if(d<mind){mind=d;mini=i;}}
     if(mind<30){ if(b.score<pop[mini].score)pop[mini]=b; }
     else if(b.score<pop[worst].score) pop[worst]=b;
   }
   cerr<<"FINAL memetic "<<globalBest.score<<" gens "<<gen<<"\n";
 }
 return 0;
}
