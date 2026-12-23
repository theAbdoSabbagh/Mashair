"use strict";
const $ = id => document.getElementById(id);
const labels = {positive:"إيجابي", neutral:"محايد", negative:"سلبي"};
let batch = false, data = [];
function add(parent, tag, value="", cls="") {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = value;
  parent.append(el);
  return el;
}
for(let i=0;i<25;i++){
  const path=document.createElementNS("http://www.w3.org/2000/svg","path");
  path.setAttribute("d", "M-5 "+(28+i*7)+" C200 "+(280-i*7)+" 250 "+(-180+i*11)+" 555 "+(138-i*2));
  path.setAttribute("stroke","#a1dfaf");
  path.setAttribute("fill","none");
  $("waves").append(path);
}
function update(){
  $("count").textContent=$("text").value.length+" حرف";
}
function mode(multi){
  batch=multi;
  $("single").setAttribute("aria-pressed",!multi);
  $("batch").setAttribute("aria-pressed",multi);
  $("importer").hidden=!multi;
  $("hint").textContent=multi?"مراجعة في كل سطر · حتى ١٢ مراجعة":"اكتب مراجعة أو اختر مثالًا";
  $("text").maxLength=multi?24012:2000;
  update();
}
$("single").onclick=()=>mode(false);
$("batch").onclick=()=>mode(true);
$("text").oninput=update;
for(const [title,text] of [["رأي مختلط","الغرفة نظيفة لكن الخدمة سيئة"],["إيجابي","الخدمة ممتازة"],["سلبي","الفندق سيئ جدا"]]){
  const btn=add($("examples"),"button",title);
  btn.type="button";
  btn.onclick=()=>{
    $("text").value=batch && $("text").value ? $("text").value+"\n"+text : text;
    $("term").value="";
    update();
  };
}
$("file").onchange=async e=>{
  const file=e.target.files[0];
  if(!file)return;
  if(file.size>100000){$("error").textContent="الملف أكبر من ١٠٠ كيلوبايت";return;}
  $("text").value=await file.text();
  update();
};
function score(parent,title,result){
  const row=add(parent,"div","","row "+result.label);
  add(row,"span",title);
  add(row,"strong",labels[result.label]+" · "+(100*result.score).toFixed(1)+"%");
  const track=add(parent,"div","","track "+result.label);
  add(track,"div").style.width=(100*result.score)+"%";
}
function render(){
  const root=$("results");
  root.replaceChildren();
  $("save").hidden=false;
  if(data.length>1){
    add(root,"p",Object.keys(labels).map(k=>labels[k]+" "+data.filter(r=>r.sentence.label===k).length).join("  ·  "));
  }
  for(const item of data){
    const card=add(root,"article");
    add(card,"p",item.text);
    score(card,"الانطباع العام",item.sentence);
    const details=add(card,"details");
    add(details,"summary","توزيع الدرجات");
    for(const [label,value] of Object.entries(item.sentence.scores)){
      add(details,"div",labels[label]+"  "+(value*100).toFixed(1)+"%",label);
    }
    add(card,"small",{dictionary:"اقتراحات من قاموس الفنادق",manual:"الجانب المحدد",bio:"جوانب مستخرجة آليًا"}[item.method]);
    if(!item.aspects.length)add(card,"p","لم نجد جانبًا واضحًا. جرّب تحديد عبارة من النص.");
    for(const a of item.aspects)score(card,a.term,a);
    if(item.mixed)add(card,"small","تختلف المشاعر بين الجوانب.");
    if(item.truncated)add(card,"p","عُرض جزء من المراجعة أو الجوانب فقط.");
  }
}
$("editor").onsubmit=async e=>{
  e.preventDefault();
  const texts=(batch?$("text").value.split(/\r?\n/):[$("text").value]).map(s=>s.trim()).filter(Boolean);
  if(!texts.length||texts.length>12||texts.some(t=>t.length>2000)){
    $("error").textContent="أدخل من ١ إلى ١٢ مراجعة، بحد أقصى ٢٠٠٠ حرف لكل مراجعة.";return;
  }
  $("error").textContent="";
  $("go").disabled=true;
  $("save").hidden=true;
  $("results").textContent="جارٍ التحليل محليًا…";
  try{
    const res=await fetch("/analyze",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({texts,aspect:$("term").value})});
    if(!res.ok)throw Error(res.status===422?"تأكد من وجود الجانب في كل مراجعة.":"تعذر تشغيل النموذج.");
    data=(await res.json()).reviews;
    render();
  }catch(err){$("results").textContent="";$("error").textContent=err.message;}
  finally{$("go").disabled=false;}
};
$("save").onclick=()=>{
  const rows=[["text","aspect","label","score","negative","neutral","positive"]];
  for(const r of data)for(const v of [r.sentence,...r.aspects]){
    rows.push([r.text,v.term||"",v.label,v.score,v.scores.negative,v.scores.neutral,v.scores.positive]);
  }
  const quote=x=>'"'+(/^[\s]*[=+@-]/.test(x)?"'":"")+String(x).replaceAll('"','""')+'"';
  const csv=rows.map(row=>row.map(quote).join(",")).join("\r\n");
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));
  a.download="mashair.csv";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
update();
$("results").textContent="اضغط على تحليل المشاعر لعرض النتائج هنا.";
fetch("/health").then(r=>r.json()).then(h=>{
  $("status").textContent=h.ready?"● متصل محليًا":"النماذج غير متاحة";
}).catch(()=>{$("status").textContent="غير متصل";});
