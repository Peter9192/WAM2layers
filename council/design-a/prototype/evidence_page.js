const fs=require('fs'); const h=fs.readFileSync(process.argv[2],'utf8');
const core=h.match(/<script id="core">([\s\S]*?)<\/script>/)[1].replace('async function open','async function open_');
const d=h.match(/const ABOUT = (.*), PACKED = "(.*)";<\/script>/);
eval(core+';globalThis.open_=open_');
(async()=>{const A=JSON.parse(d[1]);let t=performance.now();const g=await open_(d[2],A);console.log('unpack ms',performance.now()-t);
t=performance.now();const ch=g.chance(A.hole,0);console.log('chance ms',performance.now()-t);
let b=-1,p=0;ch.forEach((v,c)=>{if(!A.near[c%g.m]&&v>p){p=v;b=c}});console.log('par',p,'cell',b);
let worst=0,tot=0;const shot=b=>{let a=new Float64Array(g.n);a[b]=1;let s=0,o=0;for(let k=0;k<g.steps;k++){const r=g.forward(k,a);a=r.air;r.rain.forEach((v,c)=>{s+=v*A.hole[c];o+=v});r.edge.forEach(v=>o+=v);r.unexplained.forEach(v=>o+=v)}return [s,o+a.reduce((x,y)=>x+y,0)]};
t=performance.now();console.log('shot',shot(b),'ms',performance.now()-t);
for(let i=0;i<30;i++){const c=(i*211+97)%g.n;const [s,o]=shot(c);worst=Math.max(worst,Math.abs(s-ch[c]));tot=Math.max(tot,Math.abs(o-1))}
console.log('30 cells: worst shot-chance',worst,'worst leak',tot)})()
