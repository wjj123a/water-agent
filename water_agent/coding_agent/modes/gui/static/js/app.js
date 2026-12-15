(() => {
"use strict";
const $ = id => document.getElementById(id);
const glyphs = {
 package:"M3 7l9-5 9 5v10l-9 5-9-5ZM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5V13",
 at:"M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M16 8v6a2.5 2.5 0 0 0 5 0v-2a9 9 0 1 0-4 7.5",
 more:"M5 12h.2m6.8 0h.2m6.8 0h.2M5 11v2m7-2v2m7-2v2",
 pin:"M9 4h6v4l3 5v1H6v-1l3-5zM12 14v7",
 file:"M5 3h9l5 5v13H5zM14 3v6h5M9 13h6M9 17h4",
 slash:"M15 4 9 20",
 sidebar:"M4 4h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1M9 4v16",
 plus:"M12 4v16M4 12h16", close:"M6 6l12 12M18 6L6 18", down:"M6 9l6 6 6-6",
 search:"M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6",
 refresh:"M20 11a8 8 0 1 0-2 6M20 4v7h-6",
 folder:"M3 19V5q0-1 1-1h6l2 3h8q1 0 1 1v11q0 1-1 1H4q-1 0-1-1ZM3 10h18",
 switch:"M8 9l4-4 4 4M8 15l4 4 4-4", edit:"M15 5l4 4M4 20l5-1L21 7q1-1-1-3t-3-1L5 15z",
 branch:"M9 5a3 3 0 1 0-6 0 3 3 0 0 0 6 0M6 8v8M9 19a3 3 0 1 0-6 0 3 3 0 0 0 6 0M21 5a3 3 0 1 0-6 0 3 3 0 0 0 6 0M18 8c0 7-12 3-12 8",
 chart:"M4 19V9m5 10V5m6 14v-7m5 7V7",
 settings:"M10 2h4l.6 2.4 2.3 1.3L19 5l2 3.5-1.8 1.7v3.6l1.8 1.7-2 3.5-2.1-.7-2.3 1.3L14 22h-4l-.6-2.4-2.3-1.3L5 19l-2-3.5 1.8-1.7v-3.6L3 8.5 5 5l2.1.7 2.3-1.3ZM15.5 12a3.5 3.5 0 1 0-7 0 3.5 3.5 0 0 0 7 0",
 clip:"M20 10l-9 9a5 5 0 0 1-7-7l10-10a3.5 3.5 0 0 1 5 5L9 17a2 2 0 0 1-3-3l9-9",
 cube:"M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10M8 5l9 5",
 bulb:"M9 18h6M10 21h4M9 15c0-3-4-3-4-7a7 7 0 0 1 14 0c0 4-4 4-4 7",
 up:"M12 20V4m-7 7 7-7 7 7",stop:"M6 6h12v12H6z",
 book:"M12 6Q6 3 2 5v14q4-2 10 1 6-3 10-1V5q-6-2-10 1v14",
 diff:"M9 4h10q2 0 2 2v12q0 2-2 2H9M7 4H5q-2 0-2 2v12q0 2 2 2h2M9 2v20M13 9h5m-2.5-2.5v5M13 15h5",
 flask:"M9 3h6m-5 0v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8",
 chat:"M4 4h16q1 0 1 2v10q0 2-2 2H9l-5 3v-3q-1 0-1-2V6q0-2 1-2z",
 copy:"M9 8h10q2 0 2 2v10q0 1-2 1H9q-1 0-1-1V9q0-1 1-1zM4 15H3V3h12v1",
 star:"M12 3l2.8 5.7 6.2.9-4.5 4.4 1.1 6.2-5.6-3-5.6 3 1.1-6.2L3 9.6l6.2-.9Z",
 next:"M9 5l7 7-7 7",back:"M15 5l-7 7 7 7",
 check:"M4 12l5 5L20 6"
};
function node(tag, cls="", text=""){
 const el=document.createElement(tag);
 if(cls) el.className=cls;
 if(text) el.textContent=text;
 return el;
}
function icon(name){
 const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
 svg.setAttribute("viewBox","0 0 24 24");
 svg.setAttribute("class","icon");
 svg.setAttribute("aria-hidden","true");
 const path=document.createElementNS(svg.namespaceURI,"path");
 path.setAttribute("d",glyphs[name]);
 if(name==="stop")path.setAttribute("fill","currentColor");
 svg.append(path);
 return svg;
}
function button(label,action,cls="option",image){
 const b=node("button",cls,label);
 if(image)b.prepend(icon(image));
 b.onclick=action;
 return b;
}
document.querySelectorAll("[data-icon]").forEach(el=>{
 el.prepend(icon(el.dataset.icon));
 if(el.title)el.setAttribute("aria-label",el.title);
});
document.addEventListener("pointermove",ev=>{
 const b=ev.target.closest(".glass");
 if(!b)return;
 const r=b.getBoundingClientRect();
 b.style.setProperty("--mx",ev.clientX-r.left+"px");
 b.style.setProperty("--my",ev.clientY-r.top+"px");
});
for(const name of ["drop","dragover"])document.addEventListener(name,e=>e.preventDefault());
const prompt=$("prompt"), feed=$("feed"), panel=$("panel"), content=$("panelBody"), root=document.documentElement;
let state, busy=false, pending=false, files=[], noticeTimer, pollTimer, pin=true;
const drafts=new Map();
const mobile=matchMedia("(max-width:760px)");
const dark=matchMedia("(prefers-color-scheme: dark)");
function theme(){
 const selected=state?.theme;
 root.dataset.theme=(selected==="dark" || (selected==="system" && dark.matches))?"dark":"light";
}
dark.onchange=theme;
function toast(text,error=false){
 clearTimeout(noticeTimer);
 $("toast").textContent=text;
 $("toast").classList.toggle("error",error);
 $("toast").hidden=!text;
 noticeTimer=setTimeout(()=>$("toast").hidden=true,error?10000:4500);
}
$("toast").onclick=()=>toast("");
function resize(){
 prompt.style.height="auto";
 prompt.style.height=prompt.scrollHeight+"px";
 $("send").disabled=(!busy&&!prompt.value.trim())||pending||!state;
}
function fill(text){prompt.value=text;resize();prompt.focus()}
function follow(){
 if(pin)requestAnimationFrame(()=>feed.scrollTop=feed.scrollHeight);
}
feed.onscroll=()=>{pin=feed.scrollHeight-feed.scrollTop-feed.clientHeight<80};
function rail(show){
 if(mobile.matches)$("shell").classList.toggle("showRail",show);
 else $("shell").classList.toggle("collapsed",!show);
}
$("open").onclick=()=>rail(true);
$("fold").onclick=$("veil").onclick=()=>rail(false);
function closeRail(){if(mobile.matches)rail(false)}
function clearProviderKey(){
 const key=$("providerKey");
 if(key)key.value="";
}
function closePanel(){clearProviderKey();if(panel.open)panel.close()}
panel.onclose=()=>{if(!panel.open)clearProviderKey()};
panel.onclick=e=>{if(e.target===panel&&!$("dismiss").disabled){
 const r=panel.getBoundingClientRect();
 if(e.clientX<r.left||e.clientY<r.top||e.clientX>r.right||e.clientY>r.bottom)closePanel();
}};
$("dismiss").onclick=closePanel;
function show(title,source){
 hideMenu();
 closePanel();
 panel.classList.remove("modelDialog","packageDialog");
 content.replaceChildren();
 $("panelTitle").textContent=title;
 panel.showModal();
 panel.scrollTop=0;
 const a=source.getBoundingClientRect(), r=panel.getBoundingClientRect();
 panel.style.setProperty("--origin",Math.min(r.width,Math.max(0,a.x-r.x))+"px "+(a.y>r.top?"100%":"0%"));
 return content;
}
function rows(){
 workspaces(state.workspaces||[]);
 const recent=$("recent"), q=$("filter").value.trim().toLowerCase();
 recent.replaceChildren();
 const list=state.sessions.filter(item=>[item.title,item.preview,...item.tags].join(" ").toLowerCase().includes(q));
 if(!list.length)recent.append(node("p","",q?"没有匹配的会话":state.persistent?"还没有历史会话":"本次会话不保存"));
 for(const item of list){
  const row=button("",()=>act("switch",{id:item.id}),"session"+(item.id===state.id?" current":""),item.fork?"branch":"chat");
  const time=new Date(item.time*1000);
  const stamp=time.toDateString()===new Date().toDateString()?time.toTimeString().slice(0,5):(time.getMonth()+1)+"/"+time.getDate();
  row.append(node("span","cut",item.title),node("time","",stamp));
  row.title=[item.title,...item.tags.map(tag=>"#"+tag)].join("  ");
  row.disabled=busy;
  recent.append(row);
 }
}
function copy(text){
 return button("复制",async()=>{
  try{
   if(navigator.clipboard)await navigator.clipboard.writeText(text);
   else {
    const field=node("textarea");field.value=text;document.body.append(field);field.select();
    const ok=document.execCommand("copy");field.remove();if(!ok)throw Error();
   }
   toast("已复制");
  }catch{toast("复制失败，请选中文字复制",true)}
 },"copy","copy");
}
function rich(target,blocks){
 for(const block of blocks){
  if(block.tag==="text"){target.append(document.createTextNode(block.text));continue}
  if(block.tag==="pre"){
   const wrap=node("div","code"), bar=node("div","row"), code=node("pre");
   bar.append(node("span","",block.lang||"代码"),copy(block.parts.map(pair=>pair[1]).join("")));
   for(const [cls,part] of block.parts)code.append(node("span",cls,part));
   wrap.append(bar,code);target.append(wrap);continue;
  }
  if(!["p","br","code","ol","ul","li","blockquote","h1","h2","h3","h4","h5","h6","table","thead","tbody","tr","th","td","em","strong","hr"].includes(block.tag))continue;
  const el=node(block.tag,"",block.text);
  if(block.children)rich(el,block.children);
  target.append(el);
 }
}
function message(m){
 if(m.role==="tool"){
  const tool=node("details"), summary=node("summary","",m.name+"  "+m.path+"  ·  "+(m.error?"失败":"已完成"));
  tool.open=!!state?.preferences?.expandTools;
  if(m.error)summary.className="remove";
  tool.append(summary);
  if(m.diff){
   const diff=node("pre");
   for(const l of m.diff.split("\n"))diff.append(node("span",l.startsWith("+")?"add":l.startsWith("-")?"remove":"",l+"\n"));
   tool.append(diff);
  }
  if(m.text)tool.append(node("pre","",m.text));
  return tool;
 }
 const row=node("div","message "+m.role);
 if(m.role==="user"){
  const bubble=node("p","",(m.images?"[图片 × "+m.images+"]\n":"")+m.text);
  for(const name of m.files||[]){
   const file=node("span","reference",name);
   file.prepend(icon("file"));bubble.append(file);
  }
  row.append(bubble);
 }else{
  const avatar=node("div","avatar"), body=node("div","answer");
  avatar.append(document.querySelector(".brand .mark").cloneNode(true));
  if(m.blocks){rich(body,m.blocks);body.append(copy(m.text))}
  else body.append(node("div","streaming",m.text),node("div","wait",m.status));
  row.append(avatar,body);
 }
 return row;
}
function renderFiles(){
 $("files").replaceChildren();
 for(const f of files){
  const b=button("",async()=>{
   if(await act("remove_file",{id:f.id})){
    files=files.filter(v=>v!==f);renderFiles();
   }
  },"","clip");
  b.append(node("span","cut",f.name),icon("close"));
  b.title="移除 "+f.name;b.disabled=busy;$("files").append(b);
 }
}
function controls(){
 for(const id of ["attach","mention","model","thinking","new","title","tree","settings","refresh","packages"]){
  $(id).disabled=busy||pending;
 }
 for(const id of ["workspace","project","addPlace"])$(id).disabled=pending;
 $("send").replaceChildren(icon(busy?"stop":"up"));
 $("send").title=busy?"停止生成":"发送";
 $("send").setAttribute("aria-label",$("send").title);
 $("activity").textContent=busy?"运行中":"就绪";
 resize();
}
function display(next){
 const wasBusy=busy;
 if(next.busy||next.id!==state?.id||next.model!==state?.model)$("requestError").hidden=true;
 busy=next.busy;
 if(busy){
  if(!wasBusy){
   $("main").classList.remove("empty");
   $("live").replaceChildren(message({role:"user",text:next.pending}),message({role:"assistant",text:next.stream,status:next.status}));
   pin=true;
   rows();renderFiles();
  }
  for(const tool of next.tools)$("live").lastElementChild.before(message(tool));
  $("live").querySelector(".streaming").textContent=next.stream;
  $("live").querySelector(".wait").textContent=next.status;
  follow();
  pollTimer=setTimeout(()=>act("sync",{toolOffset:$("live").querySelectorAll("details").length}),90);
  return;
 }
 const switched=state?.id!==next.id||state?.workspaceId!==next.workspaceId;
 if(switched&&state)drafts.set(draftKey(state),prompt.value);
 state=next;theme();applyPreferences();
 packageBadge();
 $("live").replaceChildren();
 $("main").classList.toggle("empty",!state.messages.length);
 $("history").replaceChildren(...state.messages.map(message));
 $("title").querySelector("span").textContent=state.title;
 for(const id of ["model","thinking"]){
  $(id).querySelector("span").textContent=id==="model"?modelLabel(state.model):state.thinking||"推理等级";
 }
 $("model").title="选择模型 · "+modelLabel(state.model);
 $("thinking").hidden=!state.levels.length;
 $("folder").textContent=state.folder||state.cwd;
 $("path").textContent=state.cwd;
 $("project").title=state.cwd+" · 切换工作区";
 $("total").textContent=state.stats.usage.total_tokens.toLocaleString()+" tokens";
 files=state.attachments||[];
 if(switched){pin=true;prompt.value=drafts.get(draftKey(state))||"";$("filter").value=""}
 if(state.draft&&!prompt.value)prompt.value=state.draft;
 if(state.error){
  $("requestError").querySelector("span").textContent=modelLabel(state.model)+" · "+state.error;
  $("requestError").hidden=false;
 }
 else if(state.notice)toast(state.notice);
 rows();renderFiles();follow();
 if(state.running)display(state.running);
}
let epoch=0;
function draftKey(s){return (s.workspaceId||s.cwd)+":"+s.id}
async function request(type,params={}){
 const scope=state?.workspaceId?{workspaceId:state.workspaceId}:{};
 const result=await window.pywebview.api.request("__WINDOW_KEY__",{type,...scope,...params});
 if(result.fatal){document.body.replaceChildren(node("p","",result.fatal));throw Error(result.fatal)}
 if(result.error)throw Error(result.error);
 return result.data;
}
async function act(type,params={}){
 if(pending&&type!=="sync")return;
 const control=type!=="sync";
 if(control){epoch++;pending=true;controls();hideMenu();closePanel();closeRail();clearTimeout(pollTimer)}
 const version=epoch;
 try{
  const next=await request(type,params);
  if(version!==epoch)return;
  if(next.cancelled)return;
  if(type==="pick"||type==="mention"){files.push(...next.files);renderFiles()}
  else if(type!=="remove_file"){
   if(type==="prompt"){prompt.value="";toast("")}
   display(next);
  }
  if(control)prompt.focus();
  return true;
 }catch(error){
  if(version!==epoch)return;
  toast(error.message||"操作失败",true);
 }finally{
  if(control){
   pending=false;
   if(busy){clearTimeout(pollTimer);pollTimer=setTimeout(()=>act("sync",{toolOffset:$("live").querySelectorAll("details").length}),120)}
  }
  controls();
 }
}

function choose(title,source,items,selected,select){
 show(title,source);
 for(const item of items){
  const row=button(item,()=>select(item),"option"+(item===selected?" on":""));
  if(item===selected)row.append(icon("check"));
  content.append(row);
 }
}
/* models */
/* providers */
/* packages */
function editTitle(){
 show("会话信息",$("title"));
 const name=node("input"), tags=node("input");
 name.value=state.title;name.maxLength=200;tags.value=state.tags.join(" ");tags.placeholder="用空格分隔";
 const save=()=>act("rename",{name:name.value,tags:tags.value.trim().split(/\s+/).filter(Boolean)});
 for(const input of [name,tags])input.onkeydown=e=>{if(e.key==="Enter"&&!e.isComposing)save()};
 content.append(node("h3","","名称"),name,node("h3","","标签"),tags,node("p","",state.saved?"修改后自动保存":"首次发送消息后随会话保存"),button("保存",save,"primary"));
 name.focus();name.select();
}
function tree(){
 show("会话树",$("tree"));
 if(!state.tree.length){content.append(node("p","",state.persistent?"发送第一条消息后，这里会显示会话节点。":"本次未开启持久化。"));return}
 content.append(node("p","","选择节点可回到该处继续。右侧分支按钮会把这个节点之前的对话复制到新会话。"));
 for(const entry of state.tree){
  const row=node("div","treeItem"), item=button(entry.label,()=>act("branch",{id:entry.id}),"option"+(entry.current?" on":""));
  const branch=button("",()=>act("fork",{id:entry.id}),"iconBtn","branch");
  branch.title="从此节点之前创建独立会话";
  row.append(item,branch);content.append(row);
 }
 content.append(button("复制完整会话",()=>act("clone"),"option","copy"));
}
function stat(label,value){
 const row=node("div","setting");row.append(node("span","",label),node("span","",value));content.append(row);
}
function usage(){
 show("本次会话",$("usage"));
 const s=state.stats,u=s.usage;
 const main=node("div","metric");
 main.append(node("span","big",u.total_tokens.toLocaleString()),node("small","","tokens"));
 content.append(main);
 stat("输入 / 输出",u.input_tokens.toLocaleString()+" / "+u.output_tokens.toLocaleString());
 stat("缓存读取 / 写入",u.cache_read_tokens+" / "+u.cache_write_tokens);
 stat("模型请求 / 重试",u.requests+" / "+u.retries);
 stat("用户提问 / 工具调用",s.user_messages+" / "+s.tool_calls);
 stat("上下文估算","约 "+state.context.toLocaleString()+(state.window?" / "+state.window.toLocaleString():"")+" tokens");
 if(u.missing_usage_requests)content.append(node("p","",u.missing_usage_requests+" 次请求未返回用量。"));
 if(u.estimated_requests||u.reported_requests)stat("已知费用（美元）",(u.estimated_usd+u.reported_usd).toFixed(5));
 if(!busy)content.append(button("压缩较早的对话",()=>settings("压缩"),"option","refresh"));
}
/* preferences */
/* editor */
function newChat(){if(!busy)act("new")}
const commands={
 "/new":["新建会话",newChat],"/model":["选择模型",models],"/tree":["会话树",tree],
 "/usage":["用量统计",usage],"/settings":["设置",settings],"/reload":["重新加载",()=>act("reload")],
 "/compact":["压缩预览与保留量",()=>settings("压缩")],"/name":["会话信息",editTitle],
 "/workspace":["切换或添加工作区",workspacePicker],"/clone":["复制当前会话",()=>act("clone")],
 "/providers":["管理自定义模型提供商",()=>settings("提供商")],
 "/packages":["资源包管理中心",packageCenter],
 "/fork":["选择分支起点",tree],"/thinking":["模型和推理等级",()=>settings("模型")],
 "/tools":["查看工具和项目资源",()=>settings("工作区")],"/theme":["选择主题",()=>settings()],
 "/help":["快捷键",()=>settings("快捷键")],
 "/sessions":["搜索会话",()=>{rail(true);$("filter").focus()}]
};
function send(){
 if(busy){act("cancel");return}
 const text=prompt.value.trim();
 if(!text||pending||!state)return;
 if(text==="/"){
  show("可用命令",prompt);
  for(const [cmd,[label,action]] of Object.entries(commands)){
   content.append(button(cmd+"   "+label,()=>{fill("");closePanel();action()}));
  }
  return;
 }
 if(Object.hasOwn(commands,text)){fill("");commands[text][1]();return}
 const compact=text.match(/^\/compact\s+--keep\s+(\d+)(?:\s+([\s\S]*))?$/u);
 if(compact){fill("");settings("压缩",Number(compact[1]),compact[2]);return}
 if(text.startsWith("/compact ")){toast("用法：/compact --keep 5000 摘要重点",true);return}
 if(text.startsWith("/model ")){fill("");act("model",{name:text.slice(7).trim()});return}
 act("prompt",{text,files:files.map(f=>f.id)});
}
$("filter").oninput=()=>{if(state)rows()};
$("settings").onclick=()=>settings();
$("tree").onclick=tree;
$("usage").onclick=$("total").onclick=usage;
$("new").onclick=newChat;
$("refresh").onclick=()=>act("state");
$("project").onclick=$("workspace").onclick=workspacePicker;
$("addPlace").onclick=()=>act("workspace");
$("title").onclick=editTitle;
$("model").onclick=()=>models();
$("errorModel").onclick=()=>models();
$("dismissError").onclick=()=>{$("requestError").hidden=true};
$("thinking").onclick=()=>choose("推理等级",$("thinking"),["跟随模型",...state.levels],state.thinking||"跟随模型",
 level=>act("thinking",{level:level==="跟随模型"?null:level}));
$("attach").onclick=()=>act("pick");
$("send").onclick=send;
document.onkeydown=e=>{
 if(e.isComposing||panel.open||!state)return;
 if(e.key==="Escape"){
  if(busy)act("cancel");
  else{closeRail();prompt.focus()}
 }
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="p"&&e.shiftKey){e.preventDefault();workspacePicker();return}
 if(!busy&&(e.ctrlKey||e.metaKey)){
  if(e.key===","){e.preventDefault();settings()}
  if(e.key.toLowerCase()==="k"){e.preventDefault();hideMenu();commands["/sessions"][1]()}
  if(e.key.toLowerCase()==="o"&&e.shiftKey){e.preventDefault();newChat()}
 }
};
document.querySelectorAll("[data-task]").forEach(el=>el.onclick=()=>fill(el.dataset.task));
window.addEventListener("pywebviewready",()=>act("state"),{once:true});
})();
