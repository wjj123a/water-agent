const menu=$("menu"), choices=$("choices");
const commandGlyphs={"/new":"plus","/tree":"branch","/model":"cube","/usage":"chart","/settings":"settings",
 "/reload":"refresh","/compact":"book","/workspace":"folder","/clone":"copy","/sessions":"search",
 "/name":"edit","/thinking":"bulb","/fork":"branch"};
let generation=0, debounce, matches=[], index=0, token=null, composing=false;
function hideMenu(){
 generation++;clearTimeout(debounce);matches=[];token=null;menu.hidden=true;
 prompt.removeAttribute("aria-activedescendant");
}
function placeMenu(){
 if(menu.hidden)return;
 const r=$("composer").getBoundingClientRect(), above=r.top>216||r.top>innerHeight-r.bottom;
 const width=Math.min(r.width,552);
 menu.style.width=width+"px";
 menu.style.left=Math.max(8,r.left)+"px";
 menu.style.maxHeight=Math.max(120,Math.min(320,above?r.top-20:innerHeight-r.bottom-20))+"px";
 menu.style.bottom=above?innerHeight-r.top+8+"px":"auto";
 menu.style.top=above?"auto":r.bottom+8+"px";
}
function highlight(i){
 if(!matches.length)return;
 index=(i+matches.length)%matches.length;
 [...choices.children].forEach((el,n)=>{
  el.classList.toggle("selected",n===index);
  el.setAttribute("aria-selected",String(n===index));
 });
 const row=choices.children[index];
 prompt.setAttribute("aria-activedescendant",row.id);
 row.scrollIntoView({block:"nearest"});
}
function showChoices(items,empty="没有匹配项"){
 matches=items;index=0;choices.replaceChildren();
 $("menuHead").firstElementChild.textContent=token.type==="@"?"工作区文件和目录":"可用命令";
 for(const [i,m] of matches.entries()){
  const b=button("",()=>selectMatch(i,true),"pick",m.path?(m.folder?"folder":"file"):commandGlyphs[m.name]||"slash");
  b.id="pick-"+i;b.setAttribute("role","option");b.tabIndex=-1;
  const label=m.path||m.name;
  b.append(node("span","cut"+(m.path?" path":""),label));
  if(m.path)b.append(node("small","filetype",m.folder?"目录":"文件"));
  else b.append(node("small","cut",m.hint||m.group));
  b.title=m.path||m.name+" · "+m.hint;
  b.onmousedown=e=>e.preventDefault();
  b.onpointermove=()=>{if(i!==index)highlight(i)};
  choices.append(b);
 }
 if(!matches.length)choices.append(node("div","menuEmpty",empty));
 menu.hidden=false;placeMenu();highlight(0);
}
function commandItems(){
 return [...Object.entries(commands).map(([name,[hint]])=>({name,hint,local:true})),...state.commands];
}
function complete(){
 hideMenu();
 if(!state||pending||busy||composing||prompt.selectionStart!==prompt.selectionEnd)return;
 const end=prompt.selectionStart, before=prompt.value.slice(0,end);
 const slash=before.match(/^\/[^\s/]*$/u);
 if(slash){
  token={type:"/",start:0,end};
  const q=before.toLowerCase();
  const score=m=>m.name===q?0:m.name.toLowerCase().startsWith(q)?1:2;
  const items=commandItems().filter(m=>m.name.toLowerCase().includes(q.slice(1))||(m.hint||"").includes(q.slice(1)));
  showChoices(items.sort((a,b)=>score(a)-score(b)));
  return;
 }
 const match=before.match(/(?:^|[^\w.+@-])@([^@\r\n]*)$/u);
 if(!match||match[1].length>256)return;
 const query=match[1],version=generation;
 token={type:"@",start:end-query.length-1,end};
 showChoices([],"正在查找…");
 debounce=setTimeout(async()=>{
  try{
   const data=await request("suggest",{query});
   if(version===generation)showChoices(data.items,"没有匹配的文件或目录");
  }catch(e){if(version===generation)showChoices([],e.message)}
 },90);
}
async function selectMatch(i,run){
 const item=matches[i],selected=token;
 if(!item||!selected)return;
 const {start,end}=selected;
 hideMenu();
 if(item.path){
  const old=prompt.value;
  if(await act("mention",{path:item.path})&&prompt.value===old){
   prompt.setRangeText("",start,end,"end");
   resize();prompt.focus();
  }
 }else if(item.local&&run&&end===prompt.value.length){
  fill("");commands[item.name][1]();
 }else{
  prompt.setRangeText(item.name+(item.local?"":" "),start,end,"end");
  prompt.focus();resize();
 }
}
function editorKey(e){
 if(e.isComposing||composing||e.keyCode===229)return;
 if(!menu.hidden){
  if(e.key==="Escape"){e.preventDefault();e.stopPropagation();hideMenu();return}
  if(matches.length&&(e.key==="ArrowDown"||e.key==="ArrowUp")){
   e.preventDefault();highlight(index+(e.key==="ArrowDown"?1:-1));return;
  }
  if(e.key==="Tab"||e.key==="Enter"&&!e.shiftKey&&!e.ctrlKey&&!e.metaKey){
   e.preventDefault();if(matches.length)selectMatch(index,e.key==="Enter");return;
  }
 }
 if(e.key==="Enter"&&!e.shiftKey&&(state?.preferences?.sendKey!=="ctrl"||e.ctrlKey||e.metaKey)){
  e.preventDefault();if(!busy)send();
 }
}
prompt.onkeydown=editorKey;
prompt.oninput=()=>{resize();complete()};
prompt.oncompositionstart=()=>{composing=true;hideMenu()};
prompt.oncompositionend=()=>{composing=false;complete()};
prompt.onkeyup=e=>{if(["ArrowLeft","ArrowRight","Home","End"].includes(e.key))complete()};
prompt.onclick=complete;
$("mention").onclick=()=>{
 const start=prompt.selectionStart;
 const prefix=start>0&&!/\s/.test(prompt.value[start-1])?" @":"@";
 prompt.setRangeText(prefix,start,prompt.selectionEnd,"end");
 prompt.focus();resize();complete();
};
document.addEventListener("pointerdown",e=>{if(!menu.contains(e.target)&&e.target!==prompt)hideMenu()});
window.addEventListener("resize",placeMenu);
$("stage").addEventListener("scroll",placeMenu);
