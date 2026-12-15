// 资源包选择在点击应用前只保留在当前对话框内。
function packageBadge(){
 const names=state.activePackages||[],b=$("packages");
 const summary=names.length?names[0]+(names.length>1?" +"+(names.length-1):""):"未加载资源包";
 b.classList.toggle("loaded",names.length>0);
 b.querySelector("span").textContent=summary;
 b.title="资源包管理中心 · "+(names.join("、")||summary);
 b.setAttribute("aria-label",b.title);
}
$("packages").onclick=packageCenter;

async function packageCenter(){
 if(busy||pending)return;
 show("资源包管理中心",$("packages"));
 panel.classList.add("packageDialog");
 const frame=node("div","packCenter"),notice=node("div","packNotice");
 notice.setAttribute("role","status");
 content.append(frame);
 let catalog,chosen,focus,working=false;
 const labels={commands:"命令",skills:"技能",prompts:"提示词模板",tools:"工具",
               providers:"模型提供商",hooks:"事件钩子",themes:"终端主题",extensions:"扩展文件"};
 const selected=()=>chosen===null?catalog.defaults:chosen;
 const changed=()=>!!catalog.warning||JSON.stringify(chosen)!==JSON.stringify(catalog.selected);
 function setChoice(next){
  chosen=next;draw();
 }
 function toggle(item){
  const current=selected();
  setChoice(current.includes(item.path)?current.filter(p=>p!==item.path):[...current,item.path]);
 }
 function modeButton(label,value){
  const b=button(label,()=>setChoice(value),"");
  const on=value===null?chosen===null:chosen!==null&&!chosen.length;
  b.classList.toggle("on",on);
  b.setAttribute("aria-pressed",String(on));
  return b;
 }
 function draw(){
  const scroll=frame.querySelector(".packList")?.scrollTop||0;
  frame.replaceChildren();
  notice.textContent=catalog.warning||"";notice.classList.toggle("danger",!!catalog.warning);
  if(catalog.locked){
   frame.append(node("p","","本次启动使用了 --no-packages。移除该参数并重新启动后即可管理资源包。"));return;
  }
  const active=catalog.items.filter(i=>i.active).map(i=>i.name);
  const bar=node("div","packBar");
  const current=node("div","flex");
  current.append(node("strong","","已加载 "+active.length+" 个资源包"),node("p","",active.join("、")||"当前未使用资源包"));
  const add=button("添加本地包",()=>update("package_pick"),"chip glass","plus");
  add.title="选择已解压的资源包根目录，保留原文件位置";
  bar.append(current,add);
  const grid=node("div","packGrid"),list=node("div","packList"),detail=node("div","packDetail");
  const options=node("div","packModes");
  options.append(modeButton("跟随配置",null),modeButton("不使用资源包",[]));
  list.append(options);
  const picks=selected();
  const items=catalog.items;
  let item=items.find(i=>i.path===focus)||items.find(i=>i.active)||items[0];
  focus=item?.path;
  if(!items.length)list.append(node("p","","还没有可用的资源包"));
  for(const row of items){
   const enabled=picks.includes(row.path);
   const entry=node("div","packRow"+(row===item?" focused":""));
   const view=button("",()=>{focus=row.path;draw()},"packView");
   view.title=row.path;
   view.setAttribute("aria-pressed",String(row===item));
   const title=node("span","cut",row.name);
   const note=node("small","cut",row.source+" · "+(!row.available?"目录失效":row.active?"已加载":"未加载"));
   const body=node("span","flex cut");
   body.append(title,note);
   view.append(body);
   const check=button("",()=>{focus=row.path;toggle(row)},"packToggle");
   check.setAttribute("role","switch");
   check.setAttribute("aria-checked",String(enabled));
   check.setAttribute("aria-label","使用 "+row.name);
   check.disabled=!row.available&&!enabled;
   entry.append(view,check);
   list.append(entry);
  }
  grid.append(list,detail);
  if(item)showDetail(detail,item);
  else detail.append(node("p","","选择包含 extensions、skills、prompts 或 themes 的本地目录。"));
  const footer=node("div","packFooter");
  const next=items.filter(i=>picks.includes(i.path)&&!i.active);
  const confirm=next.length>0;
  const apply=button(confirm?"信任并应用":"应用更改",()=>update("package_apply",{selected:chosen,confirmed:confirm}),"primary");
  apply.disabled=!changed();
  const hint=node("div","flex packHint");
  hint.append(node("strong","",chosen===null?"跟随配置":picks.length?"已选择 "+picks.length+" 个资源包":"不使用资源包"));
  hint.append(node("small","",confirm?"启用将运行本地扩展，请确认来源可信。":"只影响当前工作区，保留对话历史。"));
  footer.append(hint,button("取消",closePanel,"chip"),apply);
  frame.append(bar,grid,notice,footer);
  list.scrollTop=scroll;
  const currentRow=list.querySelector(".focused");
  if(currentRow&&(currentRow.offsetTop<list.scrollTop||currentRow.offsetTop+currentRow.offsetHeight>list.scrollTop+list.clientHeight)){
   list.scrollTop=currentRow.offsetTop+currentRow.offsetHeight-list.clientHeight;
  }
 }
 function showDetail(detail,item){
  const header=node("div","packTitle");
  header.append(icon("package"),node("strong","flex",item.name),node("small",item.active?"packActive":"",
   item.active?"已加载":"功能预览"));
  detail.append(header);
  if(item.description)detail.append(node("p","",item.description));
  const path=node("div","packPath",item.path);
  detail.append(path);
  const jump=node("div","packJump");
  if(item.available&&!(selected().length===1&&selected()[0]===item.path)){
   const only=button("仅使用此包",()=>setChoice([item.path]),"chip","check");
   header.append(only);
  }
  detail.append(jump);
  if(!item.available)detail.append(node("p","danger","资源包目录已移除或路径已变化。"));
  else if(!item.active)detail.append(node("p","packHint","预览来自包说明和文件名。启用后会显示实际注册的功能。"));
  for(const [key,label] of Object.entries(labels)){
   const features=item.features.filter(f=>f.kind===key);
   if(!features.length)continue;
   const heading=node("h3","",label+" · "+features.length);
   detail.append(heading);
   jump.append(button(label+" "+features.length,()=>{detail.scrollTop=heading.offsetTop-8},""));
   for(const feature of features){
    const shortcut=feature.enabled&&["commands","prompts","skills"].includes(key);
    const row=node("div","packFeature");
    const text=node("div","flex");
    text.append(node("div","packName",feature.name));
    if(feature.description)text.append(node("small","",feature.description));
    row.append(text);
    if(item.active&&!feature.enabled)row.append(node("small","packRestricted","工具权限受限"));
    if(shortcut){
     const insert=button("填入",()=>{closePanel();fill(feature.name+" ")},"chip");
     insert.title="填入输入框，不自动发送";
     insert.disabled=changed()||!!prompt.value.trim();
     row.append(insert);
    }
    detail.append(row);
   }
  }
  if(!item.features.length)detail.append(node("p","",item.active?"未注册可显示的能力。":"暂无功能说明。"));
  if(item.removable){
   const remove=button("从列表移除",()=>update("package_forget",{path:item.path}),"chip danger");
   remove.title="保留磁盘上的资源包文件";
   remove.disabled=selected().includes(item.path);
   detail.append(remove);
  }
 }
 async function update(type,params={}){
  if(working)return;
  working=true;
  frame.inert=true;
  pending=true;controls();
  $("dismiss").disabled=true;
  panel.oncancel=e=>e.preventDefault();
  notice.textContent=type==="package_apply"?"正在加载资源包…":"";
  try{
   const result=await request(type,params);
   if(result.cancelled)return;
   if(type==="package_apply"){
    display(result);
    if(!frame.isConnected||!panel.open)return;
    catalog=await request("package_list");
    chosen=catalog.selected;
   }else{
    catalog=result;
    if(type==="package_pick")focus=catalog.items.at(-1)?.path;
   }
   if(frame.isConnected&&panel.open)draw();
  }catch(error){
   notice.textContent=error.message;
   notice.classList.add("danger");
   if(!notice.isConnected)frame.append(notice);
  }finally{
   working=false;frame.inert=false;
   pending=false;controls();
   $("dismiss").disabled=false;
   panel.oncancel=null;
  }
 }
 frame.append(node("p","","正在读取当前工作区的资源包…"));
 try{
  catalog=await request("package_list");
  chosen=catalog.selected;
  if(frame.isConnected&&panel.open)draw();
 }catch(error){frame.replaceChildren(node("p","danger",error.message))}
}
