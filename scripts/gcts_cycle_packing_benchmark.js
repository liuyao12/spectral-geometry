const graphs={K4:[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]],prism:[[0,1],[0,2],[0,3],[1,4],[2,5],[1,2],[3,4],[3,5],[4,5]],K33:[[0,3],[0,4],[0,5],[1,3],[2,3],[1,4],[1,5],[2,4],[2,5]],cube:[[0,1],[1,2],[2,3],[0,4],[1,5],[2,6],[3,7],[3,0],[4,5],[5,6],[6,7],[7,4]],ladder:[[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,0],[0,4],[1,5],[2,6],[3,7]]};

// Conservative integer lower bounds in units of 1/1000, for Bolza.
// Every nontrivial cycle has length >= systole > 3.057.
// Free reduction alone cannot certify nontriviality in a surface group;
// use nonzero abelianization instead.
function benchmark(name,edges){
 const n=1+Math.max(...edges.flat()),t=n-1,k=edges.length-t;
 const adj=Array.from({length:n},()=>[]),cycles=[];
 edges.forEach(([a,b],i)=>{adj[a].push([b,i,1]);adj[b].push([a,i,-1])});
 for(let s=0;s<n;s++){function walk(v,vs,es){for(let [w,i,d] of adj[v]){
 if(w===s&&vs.length>=3&&vs[1]<v){let c=[...es,[i,d]];cycles.push({mask:c.reduce((m,[j])=>m|(1<<j),0),ch:c.filter(([j])=>j>=t).map(([j,d])=>[j-t,d])});}
 else if(w>s&&!vs.includes(w))walk(w,[...vs,w],[...es,[i,d]]);
 }}walk(s,[s],[])}
 // Precompute edge-disjoint cycle pairs and triples.
 let packs=[];for(let i=0;i<cycles.length;i++)for(let j=i+1;j<cycles.length;j++)if(!(cycles[i].mask&cycles[j].mask)){packs.push([i,j]);for(let l=j+1;l<cycles.length;l++)if(!((cycles[i].mask|cycles[j].mask)&cycles[l].mask))packs.push([i,j,l]);}
 let count=0,three=0,two=0,half=0,combined=0;
 function visit(a){if(a.length<k){for(let i=0;i<8;i++)visit([...a,i]);return}count++;
 let good=cycles.map(c=>{let v=[0,0,0,0];for(let [j,d] of c.ch){let x=a[j];v[x%4]+=d*(x<4?1:-1)}return v.some(x=>x!==0)});
 let p=1;for(let q of packs)if(q.every(i=>good[i]))p=Math.max(p,q.length);
 if(p>=2)two++;if(p>=3)three++;
 // All cycles of a fixed length family may be packed with uniform weight 1/max edge load.
 let best=0;for(let maxLen=3;maxLen<=n;maxLen++){let load=Array(edges.length).fill(0),num=0;cycles.forEach((c,i)=>{if(good[i]&&c.mask.toString(2).replace(/0/g,'').length<=maxLen){num++;for(let j=0;j<edges.length;j++)if(c.mask&(1<<j))load[j]++}});let d=Math.max(...load);if(d)best=Math.max(best,num/d);}
 if(best*3057>8000)half++;if(Math.max(p,best)*3057>8000)combined++;
 }visit([]);return {name,count,cycles:cycles.length,two,three,fractionalReject8:half,combinedReject8:combined};
}
const results=Object.entries(graphs).map(([n,e])=>benchmark(n,e));
console.log(JSON.stringify(results,null,2));