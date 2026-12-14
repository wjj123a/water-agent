// 设置页、输入框和 /model 共用的选择器。
function modelSettingRow(label,name,scope){
 const row=button("",()=>models(scope,true),"modelSetting");
 const picked=state.modelPicker.items.find(item=>item.name===name);
 const value=node("span","modelValue");
 value.append(node("span","cut",picked&&state.modelPicker.custom.some(p=>p.id===picked.provider)?picked.id:name));
 const level=scope==="current"?state.thinking:state.modelPicker[scope]?.thinking;
 if(picked)value.append(node("small","cut",[providerLabel(picked.provider),level].filter(Boolean).join(" · ")));
 row.append(node("span","",label),value,icon("next"));
 row.dataset.scope=scope;
 return row;
}
function models(scope="current",fromSettings=false,initial="",query="",favoriteOnly=false){
 const picker=state.modelPicker, current=scope==="current";
 const title=current?"切换当前模型":scope==="workspace"?"工作区默认模型":"全局默认模型";
 show(title,$("model"));
 panel.classList.add("modelDialog");
 const chosen=current?state.model:picker[scope]?.name;
 const head=node("div","modelHead"),search=node("label","modelSearch");
 const input=node("input");
 input.type="search";input.placeholder="搜索模型或提供方";input.value=query;
 input.setAttribute("aria-label",input.placeholder);
 search.append(icon("search"),input);
 if(fromSettings){
  const back=button("",()=>settings("模型"),"iconBtn","back");
  back.title="返回模型设置";head.append(back);
 }
 const favorites=button("",()=>{favoriteOnly=!favoriteOnly;render();input.focus()},"iconBtn","star");
 favorites.title="只看收藏";favorites.setAttribute("aria-label","只看收藏");
 head.append(search,favorites);
 const list=node("div","modelList"), status=node("div","modelNote",initial);
 const footer=node("div","modelFoot");
 content.append(head,status,list,footer);
 const reopen=(message="")=>models(scope,fromSettings,message,input.value,favoriteOnly);
 async function change(type,data,done){
  if(pending)return;
  pending=true;
  panel.inert=true;
  status.textContent=type==="models_refresh"?"正在读取 Agnes 国内站模型目录…":"正在检查模型设置…";
  status.classList.remove("danger");
  try{
   const next=await request(type,data);
   const message=next.notice;
   next.notice="";
   display(next);
   panel.inert=false;
   done(message);
  }catch(err){
   status.textContent=err.message;status.classList.add("danger");
  }finally{
   pending=false;panel.inert=false;controls();
  }
 }
 function finish(message){
  if(fromSettings)settings("模型");
  else {closePanel();prompt.focus()}
  if(message)toast(message);
 }
 function pick(item){
  if(current){
   if(item.name===chosen){finish("");return}
   change("model",{name:item.name},finish);
   return;
  }
  const save=thinking=>change("model_default",{scope,name:item.name,thinking},finish);
  if(!item.levels.length){save(null);return}
  list.replaceChildren();
  head.hidden=true;
  footer.replaceChildren(button("返回列表",()=>reopen(),"chip","back"));
  list.append(node("h3","",item.name+" · 默认推理等级"));
  status.textContent="仅适用于之后新建的会话";
  for(const level of [null,...item.levels]){
   const row=button(level||"跟随模型设置",()=>save(level));
   if((picker[scope]?.thinking??null)===level)row.append(icon("check"));
   list.append(row);
  }
 }
 function addModel(){
  list.replaceChildren();head.hidden=true;footer.replaceChildren();
  const provider=selectBox(picker.providers.map(p=>[p.id,p.id]),
   picker.items.find(item=>item.name===state.model)?.provider||"agnes");
  if(!provider.value)provider.selectedIndex=0;
  const id=node("input"),hint=node("p");
  id.placeholder="提供方给出的模型 ID";id.maxLength=200;
  const update=()=>{
   const entry=picker.providers.find(p=>p.id===provider.value);
   hint.textContent="凭据来自 "+entry.env+" 或本地登录记录。这里只填写模型 ID。";
  };
  provider.onchange=update;update();
  const add=()=>change("model_add",{provider:provider.value,id:id.value},
   message=>models(scope,fromSettings,message,id.value,false));
  list.append(node("h3","","添加对话模型"),field("提供方",provider),id,hint,
   node("p","","使用内置协议和文本输入。模型是否可用由提供方和你的账号权限决定。"));
  footer.append(button("返回列表",()=>reopen(),"chip","back"),button("添加到列表",add,"primary"));
  status.textContent="";
  id.onkeydown=e=>{if(e.key==="Enter"&&!e.isComposing)add()};
  id.focus();
 }
 let active=-1, selectable=[];
 function highlight(n){
  if(!selectable.length)return;
  active=(n+selectable.length)%selectable.length;
  selectable.forEach((b,i)=>b.classList.toggle("highlight",i===active));
  selectable[active].scrollIntoView({block:"nearest"});
 }
 function render(){
  favorites.setAttribute("aria-pressed",String(favoriteOnly));
  const words=input.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const fav=name=>picker.favorites.includes(name);
  const recent=name=>picker.recent.includes(name)?picker.recent.indexOf(name):1000;
  const matches=picker.items.filter(m=> (!favoriteOnly||fav(m.name))&&
   words.every(w=>[m.name,m.id,providerLabel(m.provider)].join(" ").toLowerCase().includes(w)));
  const groups=new Map();
  const selectedProvider=picker.items.find(m=>m.name===chosen)?.provider;
  const rank=m=>m.name===chosen?-3:fav(m.name)?-2:recent(m.name)+(/-(alpha|beta|theta)$/.test(m.id)&&recent(m.name)===1000?1:0);
  matches.sort((a,b)=>rank(a)-rank(b)||a.name.localeCompare(b.name));
  for(const item of matches){
   if(!groups.has(item.provider))groups.set(item.provider,[]);
   groups.get(item.provider).push(item);
  }
  active=-1;selectable=[];list.replaceChildren();
  const providers=[...groups.keys()].sort((a,b)=>Number(b===selectedProvider)-Number(a===selectedProvider));
  if(!matches.length)list.append(node("p","",favoriteOnly?"没有匹配的收藏模型":"没有匹配的模型"));
  for(const provider of providers){
   const title=node("div","modelGroup");
   title.append(node("span","cut",providerLabel(provider)),node("small","",String(groups.get(provider).length)));
   list.append(title);
   for(const item of groups.get(provider)){
    const row=node("div","modelEntry"+(item.name===chosen?" selected":""));
    const select=button("",()=>pick(item),"modelChoice");
    const label=node("span","flex cut");
    label.append(node("span","cut",picker.custom.some(p=>p.id===item.provider)?item.id:item.name));
    const fields=[];
    if(item.name!==item.id&&!item.name.endsWith("::"+item.id))fields.push(item.id);
    if(item.window)fields.push(item.window.toLocaleString()+" 上下文");
    if(item.maxOutput)fields.push(item.maxOutput.toLocaleString()+" 输出");
    if(item.vision)fields.push("图片");
    if(item.levels.length)fields.push("推理");
    if(current&&item.blocked)fields.push("当前历史包含图片，无法切换");
    if(fields.length)label.append(node("small","cut",fields.join(" · ")));
    select.append(label);
    select.title=[item.id,item.api,...fields].join(" · ");
    if(item.name===chosen)select.append(icon("check"));
    else if(recent(item.name)<3)select.append(node("small","","最近"));
    select.disabled=current&&item.blocked;
    if(!select.disabled)selectable.push(select);
    const star=button("",()=>change("model_favorite",{name:item.name},()=>reopen()),"iconBtn","star");
    star.setAttribute("aria-pressed",String(fav(item.name)));
    star.title=fav(item.name)?"取消收藏":"收藏";
    star.setAttribute("aria-label",star.title+" "+modelLabel(item.name));
    row.append(select,star);
    if(item.manual&&item.name!==state.model){
     const remove=button("",()=>change("model_remove",{name:item.name},()=>reopen()),"iconBtn","close");
     remove.title="移除手动添加的模型";row.append(remove);
    }
    list.append(row);
   }
  }
  list.scrollTop=0;
 }
 input.oninput=render;
 input.onkeydown=e=>{
  if(e.isComposing)return;
  if(e.key==="ArrowDown"||e.key==="ArrowUp"){
   e.preventDefault();highlight(active<0?(e.key==="ArrowDown"?0:-1):active+(e.key==="ArrowDown"?1:-1));
  }else if(e.key==="Enter"){
   e.preventDefault();selectable[Math.max(active,0)]?.click();
  }
 };
 if(!current&&chosen)footer.append(button(scope==="global"?"清除默认":"跟随全局",
  ()=>change("model_default",{scope,name:null},finish),"chip"));
 if(picker.canRefresh)footer.append(button("刷新目录",()=>change("models_refresh",{},reopen),"chip","refresh"));
 if(picker.canAdd)footer.append(button("自定义提供商",()=>settings("提供商"),"chip","settings"),button("添加模型",addModel,"chip","plus"));
 else footer.append(node("small","","仅显示 settings.json 中配置的模型"));
 render();input.focus();
}
