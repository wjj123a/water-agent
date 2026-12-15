let bgTimer;
function workspaces(entries){
 const list=$("places");
 list.replaceChildren();
 const current=entries.find(item=>item.id===state.workspaceId);
 if(current){
  $("folder").textContent=current.name;
 }
 for(const place of entries){
  const active=place.id===state.workspaceId;
  const row=node("div","place"+(active?" active":""));
  const pick=button("",()=>active?closeRail():act("workspace_select",{id:place.id}),"placeName","folder");
  pick.title=place.path;
  pick.append(node("span","cut",place.name));
  if(place.pinned){const p=icon("pin");p.classList.add("pin");pick.append(p)}
  if(place.busy||active&&busy){
   const dot=node("span","dot running");dot.title="任务执行中";pick.append(dot);
  }
  const more=button("",()=>managePlace(place,more),"iconBtn","more");
  more.title="管理 "+place.name;
  row.append(pick,more);list.append(row);
 }
 clearTimeout(bgTimer);
 if(entries.some(item=>item.id!==state.workspaceId&&item.busy)){
  const version=epoch;
  bgTimer=setTimeout(async()=>{
   try{
    const result=await request("workspace_status");
    if(version===epoch){
     state.workspaces=result.workspaces;
     workspaces(result.workspaces);
    }
   }catch{}
  },1500);
 }
}
function workspacePicker(){
 show("切换工作区",$("workspace"));
 for(const place of state.workspaces||[]){
  const active=place.id===state.workspaceId;
  const b=button("",()=>active?closePanel():act("workspace_select",{id:place.id}),"option"+(active?" on":""));
  const label=node("div","flex cut");
  label.append(node("div","cut",place.name),node("small","cut",place.path));
  b.append(icon("folder"),label);
  if(place.busy)b.append(node("small","","运行中"));
  else if(active)b.append(icon("check"));
  content.append(b);
 }
 content.append(button("添加工作区",()=>act("workspace"),"option","plus"));
}
function managePlace(place,anchor){
 show("管理工作区",anchor);
 const name=node("input");
 name.value=place.alias;name.maxLength=64;name.placeholder=place.name;
 const pinned=node("input");pinned.type="checkbox";pinned.checked=place.pinned;
 const save=()=>act("workspace_edit",{id:place.id,alias:name.value.trim(),pinned:pinned.checked});
 content.append(node("p","",place.path),node("h3","","显示名称"),name,field("置顶工作区",pinned));
 const actions=node("div","controlRow");
 if(place.id!==state.workspaceId){
  const remove=button("从列表移除",()=>{
   remove.textContent="确认移除";
   remove.onclick=()=>act("workspace_remove",{id:place.id});
   content.prepend(node("p","","仅移除工作区并关闭这里的会话，不删除文件和历史。未发送的草稿和附件选择会丢失。"));
  },"danger");
  remove.disabled=place.busy;
  actions.append(remove);
 }
 actions.append(button("保存",save,"primary"));content.append(actions);
 name.focus();
 name.onkeydown=e=>{if(e.key==="Enter"&&!e.isComposing)save()};
}
function applyPreferences(){
 const p=state.preferences||{};
 root.dataset.reduceTransparency=String(!!p.reduceTransparency);
 root.dataset.reduceMotion=String(!!p.reduceMotion);
 root.style.setProperty("--reading",(p.fontSize||15)+"px");
 document.querySelector(".shortcut").textContent=p.sendKey==="ctrl"?"Ctrl + Enter 发送 · Enter 换行":"Enter 发送 · Shift + Enter 换行";
}
function field(label,input){
 const row=node("label","setting",label);row.append(input);return row;
}
function checkbox(value){
 const el=node("input");el.type="checkbox";el.checked=value;return el;
}
function selectBox(items,value){
 const select=node("select");
 for(const [key,label] of items)select.append(new Option(label,key));
 select.value=value;
 return select;
}
function numberInput(value,min,step=1){
 const input=node("input");input.type="number";input.min=min;input.step=step;input.value=value??"";return input;
}
function general(){
 const p=state.preferences||{};
 const appearance=node("div","setting","外观"), segment=node("div","segment");
 for(const [name,label] of [["system","跟随系统"],["light","浅色"],["dark","深色"]]){
  segment.append(button(label,()=>act("theme",{name}),state.theme===name?"on":""));
 }
 appearance.append(segment);
 const font=selectBox([13,14,15,16,17,18,19,20].map(n=>[String(n),n+" px"]),String(p.fontSize||15));
 const sendKey=selectBox([["enter","Enter"],["ctrl","Ctrl + Enter"]],p.sendKey||"enter");
 const reduce=checkbox(p.reduceTransparency),motion=checkbox(p.reduceMotion),expand=checkbox(p.expandTools);
 content.append(appearance,field("对话字号",font),field("发送快捷键",sendKey),field("降低透明度",reduce),
  field("减少动效",motion),field("自动展开工具结果",expand));
 const bar=node("div","controlRow");
 bar.append(button("保存偏好",()=>act("preferences",{changes:{fontSize:Number(font.value),sendKey:sendKey.value,
  reduceTransparency:reduce.checked,reduceMotion:motion.checked,expandTools:expand.checked}}),"primary"));
 content.append(bar);
}
function modelSettings(){
 const picker=state.modelPicker;
 content.append(modelSettingRow("当前会话",state.model,"current"));
 if(state.levels.length){
  const thinking=selectBox([["","跟随模型"],...state.levels.map(n=>[n,n])],state.thinking||"");
  thinking.onchange=()=>act("thinking",{level:thinking.value||null});content.append(field("推理等级",thinking));
 }
 content.append(node("h3","","新会话默认值"),
  modelSettingRow("此工作区",picker.workspace?.name||"跟随全局","workspace"),
  modelSettingRow("全局",picker.global?.name||"未指定","global"),
  node("p","","已有会话保留原模型。工作区设置优先于全局。"));
 content.append(node("h3","","请求参数"));
 const option=selectBox([["temperature","温度"],["top_p","Top P"],["max_output_tokens","最大输出 tokens"]],"temperature");
 const value=numberInput(null,0,.1);
 const update=()=>{
  value.value=state.options[option.value]??"";value.placeholder="模型默认值";
  value.step=option.value==="max_output_tokens"?1:0.01;
  value.min=option.value==="max_output_tokens"?1:0;
 };
 option.onchange=update;update();
 const save=checkbox(false),apply=button("应用参数",()=>act("option",{name:option.value,value:value.value,save:save.checked}),"primary");
 content.append(field("参数",option),field("数值",value),field("同时保存到用户设置",save),apply);
}
function workspaceSettings(){
 content.append(node("p","",state.cwd));
 const manage=button("资源包管理中心",packageCenter,"option","package");
 manage.append(node("small","cut",(state.activePackages||[]).join("、")||"未加载"));
 content.append(manage);
 stat("项目资源",state.trusted?"已信任":"未信任");
 content.append(node("p","","信任后会加载项目设置、技能和扩展代码。工作区工具权限由启动参数控制。"));
 const trust=node("div","row");
 for(const [choice,label] of (state.trusted?[["off","本次停用"],["revoke","撤销信任"]]:[["once","仅本次信任"],["always","始终信任"]])){
  trust.append(button(label,()=>act("trust",{choice}),"glass chip"));
 }
 content.append(trust,node("h3","","可用工具"),node("p","",state.tools.join(" · ")||"已禁用工具"));
 if(state.commands.length)content.append(node("h3","","已加载命令"),node("p","",state.commands.map(c=>c.name).join(" · ")));
 content.append(button("重新加载设置和资源",()=>act("reload"),"option","refresh"));
}
function compaction(keepValue,focusValue){
 const config=state.compaction;
 const enabled=checkbox(config.enabled);
 const scope=selectBox([["global","所有模型"],["model","仅当前模型"]],config.overridden?"model":"global");
 const keep=numberInput(keepValue??config.keep,1),reserve=numberInput(config.reserve,0);
 const focus=node("input");focus.placeholder="摘要重点（选填）";focus.value=focusValue||"";
 const preview=node("div","preview","正在估算…"),note=node("small");
 const manual=button("立即压缩",()=>act("compact",{keep:Number(keep.value),focus:focus.value.trim()}),"primary");
 const save=button("保存设置",()=>act("compaction_settings",{scope:scope.value,enabled:enabled.checked,
  keep:Number(keep.value),reserve:Number(reserve.value)}),"glass chip");
 const actions=node("div","controlRow");
 actions.append(save,manual);
 let sequence=0;
 async function update(){
  const n=++sequence;
  manual.disabled=true;
  save.disabled=!(keep.value&&reserve.value&&keep.validity.valid&&reserve.validity.valid);
  if(!keep.value||!keep.validity.valid){preview.textContent="保留量必须为正整数";return}
  try{
   const data=await request("compact_preview",{keep:Number(keep.value)});
   if(n!==sequence)return;
   preview.replaceChildren();
   if(!data.reason)preview.append(node("div","","当前历史约 "+data.estimated.toLocaleString()+" tokens"));
   const text=data.reason||"预计压缩 "+data.removed+" 条，保留 "+data.retained+" 条（约 "+data.retainedTokens.toLocaleString()+" tokens）";
   preview.append(node("p","",text));manual.disabled=!data.removed;
  }catch(e){preview.textContent=e.message}
 }
 scope.onchange=()=>{
  const global=scope.value==="global";
  keep.value=global?config.globalKeep:config.keep;
  reserve.value=global?config.globalReserve:config.reserve;
  update();
 };
 keep.oninput=reserve.oninput=update;
 note.textContent=state.window?"窗口 "+state.window.toLocaleString()+" tokens。自动压缩开关对所有模型生效。":"当前模型未声明窗口大小。手动压缩可用，自动压缩需要配置上下文窗口。";
 content.append(node("p","",modelLabel(state.model)),field("自动压缩",enabled),note,field("保留量和预留量适用范围",scope),
  field("最近保留 tokens",keep),field("输出预留 tokens",reserve),preview,focus,actions);
 if(config.overridden)content.append(button("移除当前模型的单独设置",()=>act("compaction_settings",{scope:"reset"})));
 update();
}
function shortcuts(){
 for(const [label,key] of [["搜索会话","Ctrl K"],["新建会话","Ctrl Shift O"],["设置","Ctrl ,"],["切换工作区","Ctrl Shift P"],
  ["引用文件或目录","@"],["可用命令","/"],["选择候选项","↑ ↓"],["补全 / 确认","Tab / Enter"],["关闭提示或停止生成","Esc"]])stat(label,key);
}
function settings(tab="通用",keep,focus){
 if(busy)return;
 show("设置",$("settings"));
 const tabs=node("div","tabs");
 const sections={"通用":general,"模型":modelSettings,"提供商":providerSettings,"工作区":workspaceSettings,"压缩":()=>compaction(keep,focus),"快捷键":shortcuts};
 for(const name of Object.keys(sections))tabs.append(button(name,()=>settings(name),tab===name?"on":""));
 content.append(tabs);
 sections[tab]();
}
