function providerLabel(id){
 if(id==="agnes")return "Agnes 国内站";
 return state.modelPicker.custom.find(p=>p.id===id)?.name||id;
}
function modelLabel(name){
 const item=state.modelPicker.items.find(m=>m.name===name);
 if(!item||!state.modelPicker.custom.some(p=>p.id===item.provider))return name;
 return providerLabel(item.provider)+" · "+item.id;
}
function providerSettings(){
 const picker=state.modelPicker;
 if(!picker.canAdd){
  content.append(node("p","","当前使用 settings.json 的 models 限定目录。请先调整该目录再添加自定义连接。"));
  return;
 }
 const intro=node("div","providerIntro");
 intro.append(node("span","","自定义提供商"),button("添加",()=>providerForm(),"primary","plus"));
 content.append(intro);
 if(!picker.custom.length){
  content.append(node("p","","连接 OpenAI 兼容服务。请准备服务地址、API Key 和模型 ID。"));
 }
 for(const item of picker.custom){
  const row=button("",()=>providerForm(item),"providerCard");
  const body=node("span","flex cut");
  const title=node("span","providerIntro");
  title.append(node("span","cut",item.name),node("small","",item.models.length+" 个模型"));
  body.append(title,node("small","cut",item.baseUrl));
  row.append(icon("cube"),body,icon("next"));
  content.append(row);
 }
 content.append(node("h3","","密钥存储"),node("p","",picker.protectedKeys?
  "密钥由当前 Windows 用户的 DPAPI 保护，保存在本机用户目录。已保存的密钥不会回填到输入框。":
  "密钥以明文保存在本机用户目录的 providers.json，请保护好此文件。"));
}
function providerForm(item=null){
 show(item?"编辑提供商":"添加提供商",$("settings"));
 panel.classList.add("modelDialog");
 const name=node("input"),url=node("input"),key=node("input"),ids=node("textarea");
 name.maxLength=64;name.id="providerName";name.placeholder="例如：本地服务";name.value=item?.name||"";
 url.id="providerUrl";url.placeholder="https://api.example.com/v1";url.value=item?.baseUrl||"";
 url.type="url";url.spellcheck=false;url.autocomplete="off";
 key.type="password";key.id="providerKey";key.autocomplete="new-password";key.spellcheck=false;
 key.placeholder=item?"已保存，留空保留原密钥":"仅用于此连接，不沿用内置密钥";
 ids.id="providerModels";ids.rows=2;ids.placeholder="每行一个模型 ID，也可以用逗号分隔";
 ids.value=(item?.models||[]).join("\n");ids.spellcheck=false;
 const protocol=selectBox([["openai-completions","Chat Completions"],["openai-responses","Responses"]],
  item?.api||"openai-completions");
 protocol.id="providerApi";
 const note=node("p","providerNote",state.modelPicker.protectedKeys?
  "密钥受 Windows 用户保护。获取模型时会向上述地址发送密钥，请核对地址。":
  "密钥以明文保存到本机。获取模型时会向上述地址发送密钥，请核对地址。");
 const status=node("div","modelNote");
 function notify(text,failed=false){
  status.textContent=text;status.classList.toggle("danger",failed);
  if(failed)status.scrollIntoView({block:"nearest"});
 }
 const modelIds=()=>[...new Set(ids.value.split(/[\s,，]+/).filter(Boolean))];
 const discovered=node("div","discovery");
 const draw=rows=>{
  discovered.replaceChildren();
  if(!rows.length)return;
  const search=node("input");search.type="search";search.placeholder="搜索并点击模型加入列表";
  const matches=node("div","providerMatches");
  function render(){
   matches.replaceChildren();
   const selected=modelIds();
   for(const model of rows.filter(m=>m.toLowerCase().includes(search.value.toLowerCase()))){
    const chosen=selected.includes(model);
    const b=button("",()=>{
     ids.value=(chosen?selected.filter(m=>m!==model):[...selected,model]).join("\n");
     render();
    },"option"+(chosen?" on":""));
    b.append(node("span","cut",model),icon(chosen?"check":"plus"));
    matches.append(b);
   }
  }
  search.oninput=ids.oninput=render;
  discovered.append(search,matches);render();
 };
 url.oninput=()=>{
  draw([]);
  if(item)key.placeholder=url.value.trim().replace(/\/+$/,"")===item.baseUrl?
   "已保存，留空保留原密钥":"地址有变化，请重新输入密钥";
 };
 const inputs=(label,input)=>{
  const wrap=node("label","providerField",label);wrap.append(input);return wrap;
 };
 const actions=node("div","controlRow providerActions"),discover=button("获取模型",()=>submit("provider_discover"),"chip","refresh");
 const modelHead=node("div","providerIntro");modelHead.append(node("label","","模型 ID"),discover);
 modelHead.firstChild.htmlFor=ids.id;
 const back=button("返回",()=>settings("提供商"),"chip");
 const save=button("保存",()=>submit("provider_save"),"glass chip");
 const use=button("保存并使用",()=>submit("provider_save",true),"primary");
 use.title="保存后切换到列表中的第一个模型";
 if(item){
  const remove=button("删除",()=>{
   notify("再次点击确认删除。此操作会删除本机保存的该提供商及其密钥。");
   remove.textContent="确认删除";remove.onclick=()=>submit("provider_delete");
  },"chip danger");
  actions.append(remove);
 }
 actions.append(back,save,use);
 content.append(inputs("提供商名称",name),field("OpenAI 兼容协议",protocol),inputs("Base URL",url),
  inputs("API Key",key),note,modelHead,ids,discovered,status,actions);
 name.focus();
 async function submit(type,switchNow=false){
  if(pending)return;
  if(type==="provider_save"&&(!name.value.trim()||!modelIds().length)){
   notify("请填写提供商名称和至少一个模型 ID",true);return;
  }
  pending=true;
  const fields=content.querySelectorAll("button,input,select,textarea");
  fields.forEach(el=>el.disabled=true);
  notify(type==="provider_discover"?"正在读取模型目录…":"正在保存…");
  const params={};
  if(item)params.id=item.id;
  if(type!=="provider_delete"){
   params.baseUrl=url.value.trim();params.apiKey=key.value;
   if(type==="provider_save")Object.assign(params,{name:name.value.trim(),api:protocol.value,models:modelIds()});
  }
  try{
   const next=await request(type,params);
   if(type==="provider_discover"){
    if(status.isConnected){
     draw(next.ids);
     notify("已获取 "+next.ids.length+" 个模型，点击选择需要添加的模型。");
    }
    return;
   }
   key.value="";
   const saved=next.savedProvider;
   next.notice="";
   display(next);
   if(switchNow){
    const config=next.modelPicker.custom.find(p=>p.id===saved);
    try{
     display(await request("model",{name:saved+"::"+config.models[0]}));
     closePanel();prompt.focus();
    }catch(error){
     settings("提供商");
     content.prepend(node("p","danger","连接已保存，未能切换。"+error.message));
    }
   }else if(status.isConnected)settings("提供商");
  }catch(error){notify(error.message||"操作失败，请检查连接设置",true)}
  finally{
   delete params.apiKey;
   fields.forEach(el=>el.disabled=false);
   pending=false;controls();
  }
 }
}
