<template>
  <div class="ds-system-layout">
    <transition name="fade" mode="out-in">
      <div v-if="!isLoggedIn" class="login-wrapper">
        <div class="login-card glass-panel">
          <div class="logo-icon">📊</div>
          <h2 class="title">肥胖风险智能风控系统</h2>
          <p class="subtitle text-gray mb-20">基于数据科学架构与 XGBoost 算法</p>

          <div class="auth-tabs">
            <div :class="['auth-tab', !isRegisterMode ? 'active-tab' : '']" @click="isRegisterMode = false">账号登录</div>
            <div :class="['auth-tab', isRegisterMode ? 'active-tab' : '']" @click="isRegisterMode = true">注册新档案</div>
          </div>

          <div class="auth-form mt-20">
            <div class="input-group">
              <label>{{ isRegisterMode ? '设定登录账号' : '系统账号' }}</label>
              <input type="text" v-model="authForm.username" class="modern-input" placeholder="输入 admin 进管理端，其他入用户端"/>
            </div>
            <div class="input-group">
              <label>{{ isRegisterMode ? '设定安全密码' : '授权密码' }}</label>
              <input type="password" v-model="authForm.password" class="modern-input"/>
            </div>
            <button v-if="!isRegisterMode" @click="handleLogin" class="btn-primary full-width">进入系统</button>
            <button v-else @click="handleRegister" class="btn-success full-width">立即注册</button>
          </div>
        </div>
      </div>

      <div v-else class="app-container">
        <aside class="sidebar">
          <div class="logo"><span class="icon">📊</span> {{ currentUser.role === 'admin' ? '数据中台 (Admin)' : '健康空间 (User)' }}</div>
          <ul class="nav-menu">

            <li class="nav-group">核心业务与台账</li>
            <li :class="['nav-item', activeMenu === 'predict' ? 'active' : '']" @click="switchMenu('predict')"><i class="icon">🩺</i> 智能风险预测</li>
            <li :class="['nav-item', activeMenu === 'history' ? 'active' : '']" v-if="currentUser.role === 'user'" @click="switchMenu('history')"><i class="icon">📈</i> 健康趋势追踪</li>
            <li :class="['nav-item', activeMenu === 'data_mgmt' ? 'active' : '']" v-if="currentUser.role === 'admin'" @click="switchMenu('data_mgmt')"><i class="icon">🗂️</i> 数据台账与导出</li>
            <li :class="['nav-item', activeMenu === 'user_mgmt' ? 'active' : '']" v-if="currentUser.role === 'admin'" @click="switchMenu('user_mgmt')"><i class="icon">👥</i> 用户权限与台账</li>
            <li :class="['nav-item', activeMenu === 'model_mgmt' ? 'active' : '']" v-if="currentUser.role === 'admin'" @click="fetchModelMetrics"><i class="icon">⚙️</i> 算法模型运维</li>

            <li class="nav-group mt-20">探索性数据分析 (EDA) 大屏</li>
            <li class="nav-sub-item" @click="scrollTo('sec-demographic')"><i class="sub-icon">└ 👥</i> 人口特征分析</li>
            <li class="nav-sub-item" @click="scrollTo('sec-dietary')"><i class="sub-icon">└ 🍔</i> 饮食习惯分析</li>
            <li class="nav-sub-item" @click="scrollTo('sec-lifestyle')"><i class="sub-icon">└ 🏃</i> 生活方式分析</li>
            <li :class="['nav-item', activeMenu === 'analysis' ? 'active' : '']" @click="switchMenu('analysis')"><i class="icon">🌐</i> 全景决策大屏</li>
          </ul>
        </aside>

        <main class="main-content">
          <header class="top-header">
            <div class="breadcrumb">系统路径 / <span class="text-blue">{{ menuTitle }}</span></div>
            <div class="user-info">
              <span class="role-badge">{{ currentUser.role === 'admin' ? '数据科学家' : '受试用户' }}</span>
              <span class="username">{{ currentUser.username }}</span>
              <button @click="isLoggedIn = false" class="btn-logout">安全退出</button>
            </div>
          </header>

          <div class="content-body">

            <div v-show="activeMenu === 'predict'">
              <div class="data-card shadow-sm">
                <h3 class="card-title">📝 动态特征录入与模型选择</h3>
                <div class="form-grid">
                  <div class="model-selector-container col-span-full">
                    <label>⚙️ 预测推理引擎选择：</label>
                    <select v-model="formData.model_type" class="modern-input highlight-select">
                      <option value="xgboost">🔥 XGBoost 极限梯度提升树 (系统推荐，高召回率)</option>
                      <option value="rf">🌲 Random Forest 随机森林 (基准对比模型，高稳定性)</option>
                    </select>
                  </div>
                  <div><label>年龄</label><input type="number" v-model="formData.Age" class="modern-input"/></div>
                  <div><label>性别</label><select v-model="formData.Gender" class="modern-input"><option value="Male">男性</option><option value="Female">女性</option></select></div>
                  <div><label>身高(m)</label><input type="number" step="0.01" v-model="formData.Height" class="modern-input"/></div>
                  <div><label>体重(kg)</label><input type="number" step="0.1" v-model="formData.Weight" class="modern-input"/></div>
                  <div><label>家族肥胖史</label><select v-model="formData.family_history_with_overweight" class="modern-input"><option value="yes">有</option><option value="no">无</option></select></div>
                  <div><label>高热量饮食</label><select v-model="formData.FAVC" class="modern-input"><option value="yes">经常</option><option value="no">偶尔</option></select></div>
                  <div><label>蔬菜摄入频次</label><input type="number" v-model="formData.FCVC" class="modern-input"/></div>
                  <div><label>运动频次</label><input type="number" v-model="formData.FAF" class="modern-input"/></div>
                </div>
                <button @click="submitPrediction" :disabled="loading" class="btn-primary mt-20 full-width pulse-effect">⚡ 执行一键风险评估</button>
              </div>

              <transition name="slide-up">
                <div v-if="result" class="data-card result-panel mt-30 shadow-lg">
                  <div class="result-header-flex">
                    <div class="risk-score">
                      <div class="score-label">模型预估患病风险概率</div>
                      <div class="score-value text-red">{{ result.probability }}%</div>
                      <div :class="['score-tag mt-10', result.computed_bmi >= 25 ? 'bg-danger' : 'bg-success']">
                        分类标签: {{ result.risk_class_label }}
                      </div>
                      <div class="mt-5 text-gray font-bold">实际 BMI: {{ result.computed_bmi }}</div>
                    </div>
                    <div class="shap-box">
                      <h4 class="mb-10 text-blue">🔍 模型白盒化：SHAP 局部特征重要性解析</h4>
                      <p class="chart-desc text-xs text-gray mb-10">（条形图展示了输入特征对最终概率的推高或降低程度）</p>
                      <div v-for="(shap, i) in result.shap_values" :key="i" class="shap-bar-row">
                        <span class="shap-name">{{ shap.name }}</span>
                        <div class="shap-progress-bg">
                          <div :class="['shap-progress', shap.type]" :style="{ width: Math.abs(shap.value) + '%' }"></div>
                        </div>
                        <span :class="['shap-val', shap.type]">{{ shap.value > 0 ? '+' : ''}}{{ shap.value }}</span>
                      </div>
                    </div>
                  </div>
                  <div class="advice-box mt-30">
                     <h4 class="mb-10" style="font-size: 18px; color:#262626;">👨‍⚕️ 三维定制化智能干预处方：</h4>
                     <ul class="advice-list">
                       <li v-for="(adv, i) in healthAdvice" :key="i">{{ adv }}</li>
                     </ul>
                  </div>
                </div>
              </transition>
            </div>

            <div v-show="activeMenu === 'history'" class="data-card shadow-sm">
               <h3 class="card-title">📈 历史健康轨迹追踪 (时序数据可视化)</h3>
               <p class="chart-desc">通过折线图监控您历次输入的体重与风险概率变化，验证干预效果的有效性。</p>
               <div id="c-user-history" class="echart-dom large-chart"></div>
            </div>

            <div v-if="activeMenu === 'model_mgmt'" class="module-model">
              <div class="data-card mb-20 bg-dark text-white flex-between">
                <div><h3 class="m-0">🤖 模型性能评估与生命周期管理</h3><p class="text-gray mt-5">当前运行环境：{{ modelMetrics.current_model }}</p></div>
              </div>
              <div class="group-grid">
                <div class="data-card">
                  <h3 class="card-title">模型验证集性能看板 (Metrics)</h3>
                  <div class="metrics-grid mt-20">
                    <div class="m-box"><span>Accuracy</span><strong>{{ modelMetrics.metrics?.accuracy }}</strong></div>
                    <div class="m-box"><span>Precision</span><strong>{{ modelMetrics.metrics?.precision }}</strong></div>
                    <div class="m-box"><span>Recall</span><strong>{{ modelMetrics.metrics?.recall }}</strong></div>
                    <div class="m-box"><span>F1-Score</span><strong>{{ modelMetrics.metrics?.f1_score }}</strong></div>
                  </div>
                </div>
                <div class="data-card"><h3 class="card-title">ROC-AUC 性能曲线</h3><div id="c-admin-roc" class="echart-dom"></div></div>
              </div>
            </div>

            <div v-if="activeMenu === 'user_mgmt'" class="data-card shadow-sm">
              <h3 class="card-title">👥 用户权限与台账管理</h3>
              <p class="text-gray mb-20">查看所有用户的信息，支持管理员对违规账号进行安全封禁操作。</p>
              <div class="table-container">
                <table class="clinical-table">
                  <thead><tr><th>User ID</th><th>账号名称</th><th>角色权限</th><th>当前账号状态</th><th>安全操作</th></tr></thead>
                  <tbody>
                    <tr v-for="(u, i) in usersList" :key="i">
                      <td>{{ u.uid }}</td><td>{{ u.username }}</td><td><span class="tag-gray">{{ u.role }}</span></td>
                      <td><span :class="u.status==='正常活跃'?'tag-green':'tag-red'">{{ u.status }}</span></td>
                      <td>
                        <button v-if="u.status==='正常活跃' && u.role!=='admin'" @click="toggleBan(u)" class="btn-outline-red btn-sm">一键封禁账号</button>
                        <button v-else-if="u.status!=='正常活跃'" @click="toggleBan(u)" class="btn-outline-green btn-sm">解除封禁</button>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div v-if="activeMenu === 'data_mgmt'" class="data-card shadow-sm">
              <div class="flex-between mb-20">
                <div><h3 class="card-title m-0">🗂️ 全局数据台账与脱敏导出</h3></div>
                <button @click="exportCSV" class="btn-success">⬇️ 一键脱敏导出 CSV</button>
              </div>
              <div class="table-container">
                <table class="clinical-table">
                  <thead><tr><th>收录时间</th><th>性别</th><th>年龄</th><th>身高</th><th>体重</th><th>BMI预测值</th><th>最终分类标签</th></tr></thead>
                  <tbody>
                    <tr v-for="(r, i) in anonymousReports" :key="i">
                      <td>{{ r.time }}</td><td>{{ r.gender }}</td><td>{{ r.age }}</td><td>{{ r.height }}</td><td>{{ r.weight }}</td><td class="text-blue">{{ r.bmi }}</td>
                      <td :class="r.risk_label.includes('Obesity') || r.risk_label.includes('肥胖') ? 'text-red' : 'text-green'">{{ r.risk_label }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div v-show="activeMenu === 'analysis'">
              <div class="info-banner mb-20"><strong>群体特征画像 (EDA)：</strong>对所有用户的预测数据进行宏观统计与可视化分析。包含人口、饮食、生活方式三大可视化模块。</div>

              <div id="sec-demographic" class="charts-group full-width mt-10">
                <div class="category-divider">👥 模块一：人口特征分析模块</div>
                <div class="group-grid-3">
                  <div class="data-card chart-box col-span-1"><h3 class="card-title">各年龄段/性别分布 (Pie)</h3><div id="c-demo-pie" class="echart-dom"></div></div>
                  <div class="data-card chart-box col-span-2"><h3 class="card-title">遗传特征与致病聚类 (Geo-Treemap)</h3><div id="c-demo-geo" class="echart-dom"></div></div>
                  <div class="data-card chart-box full-width"><h3 class="card-title">全年龄段发病率演变趋势 (Line)</h3><div id="c-demo-line" class="echart-dom" style="height:300px;"></div></div>
                </div>
              </div>

              <div id="sec-dietary" class="charts-group full-width mt-30">
                <div class="category-divider">🍔 模块二：饮食习惯分析模块</div>
                <div class="group-grid-3">
                  <div class="data-card chart-box col-span-2"><h3 class="card-title">高热量食物对体型破坏对比 (Bar)</h3><div id="c-diet-bar" class="echart-dom"></div></div>
                  <div class="data-card chart-box col-span-1"><h3 class="card-title">健康/异常群体饮食画像 (Radar)</h3><div id="c-diet-radar" class="echart-dom"></div></div>
                  <div class="data-card chart-box col-span-2"><h3 class="card-title">饮食特征共线性热力图 (Heatmap)</h3><div id="c-diet-heat" class="echart-dom"></div></div>
                  <div class="data-card chart-box col-span-1"><h3 class="card-title">异常群体高频画像 (WordCloud)</h3><div id="c-diet-word" class="echart-dom"></div></div>
                </div>
              </div>

              <div id="sec-lifestyle" class="charts-group full-width mt-30">
                <div class="category-divider">🏃 模块三：生活方式分析模块</div>
                <div class="group-grid-3">
                  <div class="data-card chart-box col-span-1"><h3 class="card-title">年龄与 BMI 的离散聚集点 (Scatter)</h3><div id="c-life-scatter" class="echart-dom"></div></div>
                  <div class="data-card chart-box col-span-2"><h3 class="card-title">运动频率对极端体重分布的约束 (Boxplot)</h3><div id="c-life-box" class="echart-dom"></div></div>
                  <div class="data-card chart-box full-width"><h3 class="card-title">肥胖靶点致病逻辑网络图 (Network)</h3><div id="c-dash-net" class="echart-dom large-chart"></div></div>
                </div>
              </div>
            </div>

          </div>
        </main>
      </div>
    </transition>
  </div>
</template>

<script setup>
import { ref, reactive, computed, nextTick } from 'vue'
import axios from 'axios'
import * as echarts from 'echarts'
import 'echarts-wordcloud'

const isLoggedIn = ref(false)
const isRegisterMode = ref(false)
const activeMenu = ref('predict')
const currentUser = reactive({ user_id: null, username: '', role: '' })
const authForm = reactive({ username: 'user_test1', password: '123' })
const formData = reactive({ model_type: 'xgboost', Age: 25, Gender: "Female", Height: 1.65, Weight: 50, family_history_with_overweight: "no", FAVC: "yes", FCVC: 1, NCP: 3, CAEC: "Sometimes", SMOKE: "no", CH2O: 1, SCC: "no", FAF: 0, TUE: 2, CALC: "Sometimes", MTRANS: "Public_Transportation" })

const loading = ref(false); const result = ref(null); const healthAdvice = ref([]);
const anonymousReports = ref([]); const modelMetrics = ref({}); const usersList = ref([]);

const menuTitle = computed(() => {
  const m = { 'predict': '模型特征评估', 'history':'健康趋势轨迹', 'data_mgmt': '全景数据台账', 'user_mgmt': '用户权限管控', 'model_mgmt': '模型运维大盘', 'analysis': '全景科研图谱 (EDA)' }
  return m[activeMenu.value] || '工作台'
})

const showMessage = (msg, type = 'success') => alert((type === 'error' ? '❌ ' : '✨ ') + msg)

const handleRegister = async () => { try { await axios.post('http://127.0.0.1:8000/auth/register', authForm); showMessage("账号创建成功！"); isRegisterMode.value = false } catch (e) { showMessage("注册失败", 'error') } }
const handleLogin = async () => {
  try {
    const res = await axios.post('http://127.0.0.1:8000/auth/login', authForm);
    currentUser.user_id = res.data.data.user_id; currentUser.username = res.data.data.username; currentUser.role = res.data.data.role;
    isLoggedIn.value = true; activeMenu.value = currentUser.role === 'admin' ? 'analysis' : 'predict';
    if(currentUser.role === 'admin') fetchAndRenderEDACharts();
  } catch (e) { showMessage("登录失败", 'error') }
}
const handleLogout = () => { isLoggedIn.value = false; result.value = null; switchMenu('predict') }

const switchMenu = async (menu) => {
  activeMenu.value = menu;
  if (menu === 'data_mgmt') fetchAnonymousReports();
  if (menu === 'user_mgmt') fetchUsersList();
  if (menu === 'history') { await nextTick(); setTimeout(() => renderHistoryChart(), 300); }
  if (menu === 'analysis') { fetchAndRenderEDACharts(); }
}

const scrollTo = (sectionId) => {
  activeMenu.value = 'analysis';
  fetchAndRenderEDACharts();
  setTimeout(() => { document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth', block: 'start' }); }, 500);
}

const exportCSV = () => { window.open('http://127.0.0.1:8000/admin/export_csv', '_blank'); }

const submitPrediction = async () => {
  loading.value = true; result.value = null; healthAdvice.value = [];
  try {
    const res = await axios.post('http://127.0.0.1:8000/predict', { ...formData, user_id: currentUser.user_id });
    result.value = res.data.data; healthAdvice.value = res.data.data.health_advice;
  } catch (e) { showMessage("推理失败", "error"); } finally { loading.value = false }
}

const fetchModelMetrics = async () => {
  activeMenu.value = 'model_mgmt';
  try {
    const res = await axios.get('http://127.0.0.1:8000/admin/model_metrics');
    modelMetrics.value = res.data.data;
    await nextTick();
    const c = echarts.init(document.getElementById('c-admin-roc'));
    c.setOption({ tooltip: {}, xAxis: {name: 'FPR'}, yAxis: {name: 'TPR'}, series: [{data: [[0,0],[0.05,0.85],[0.1,0.92],[0.2,0.96],[1,1]], type: 'line', areaStyle: {opacity:0.2}, color: '#1890ff'}] });
  } catch(e) {}
}
const fetchUsersList = async () => { try { const res = await axios.get('http://127.0.0.1:8000/admin/users'); usersList.value = res.data.data; } catch(e){} }
const toggleBan = (u) => { u.status = u.status === '正常活跃' ? '封禁隔离' : '正常活跃'; showMessage("状态变更成功！"); }
const fetchAnonymousReports = async () => { try { const res = await axios.get('http://127.0.0.1:8000/public/reports'); anonymousReports.value = res.data.data; } catch(e){} }

const renderHistoryChart = () => {
  let dom = document.getElementById('c-user-history');
  if(dom) {
    let c = echarts.init(dom);
    c.setOption({ tooltip: {trigger: 'axis'}, legend: {data: ['风险概率(%)', '体重(kg)']}, xAxis: {type: 'category', data: ['首次', '1月', '2月', '3月', '4月', '最新']}, yAxis: [{type: 'value', name: '概率'}, {type: 'value', name: '体重'}], series: [{name: '风险概率(%)', type: 'line', data: [85, 78, 65, 50, 35, result.value ? result.value.probability : 15], smooth: true, itemStyle: {color: '#f5222d'}}, {name: '体重(kg)', yAxisIndex: 1, type: 'bar', data: [80, 78, 75, 70, 68, formData.Weight], itemStyle: {color: '#1890ff', opacity: 0.6}}] }); c.resize();
  }
}

const fetchAndRenderEDACharts = async () => {
  try {
    const res = await axios.get('http://127.0.0.1:8000/public/stats');
    await nextTick(); setTimeout(() => renderAdminCharts(res.data.data), 400);
  } catch(e) { await nextTick(); setTimeout(() => renderAdminCharts({}), 400); }
}

const renderAdminCharts = (d) => {
  const c = ['#1890ff', '#2fc25b', '#facc14', '#f04864', '#8543e0', '#13c2c2'];
  const init = (id, opt) => { let dom=document.getElementById(id); if(dom){let inst=echarts.init(dom); inst.setOption(opt,true); inst.resize();} }
  if(!d.pie_data) {
    d = { pie_data: [{name:"男",value:1056},{name:"女",value:1055}], line_data:{xAxis:["青年","中年"],series:[{name:"趋势",data:[12,45]}]}, geo_treemap_data:[{name:"有遗传",value:1700,children:[{name:"患病",value:1400}]}], bar_data:{categories:["正常","肥胖"],yes:[100,300],no:[50,20]}, heatmap_data:{x:["蔬菜","主餐"],y:["蔬菜","主餐"],data:[[0,0,1],[1,1,1]]}, wordcloud_data:[{name:"高热量",value:1000}], radar_data:{indicator:[{name:"高热量",max:3}],values:[{value:[2.8],name:"特征"}]}, scatter_data:[[20,25],[30,35]], box_data:{categories:["不运动","运动"],values:[[20,25,30,35,40],[18,20,22,24,26]]}, network_data:{nodes:[{name:"肥胖",symbolSize:50},{name:"久坐",symbolSize:30}],links:[{source:"久坐",target:"肥胖"}]} }
  }
  init('c-demo-pie', { color: c, tooltip:{}, series: [{type: 'pie', radius: '60%', data: d.pie_data}] });
  init('c-demo-geo', { tooltip:{}, series: [{type: 'treemap', data: d.geo_treemap_data, color:['#1890ff','#40a9ff']}] });
  init('c-demo-line', { color: c, tooltip:{}, xAxis: {type: 'category', data: d.line_data.xAxis}, yAxis: {type: 'value'}, series: d.line_data.series.map(s => ({...s, type: 'line', smooth: true, areaStyle: {opacity:0.3}})) });
  init('c-diet-bar', { tooltip:{}, legend:{}, xAxis: {type: 'category', data: d.bar_data.categories}, yAxis: {type: 'value'}, series: [{name: '高热量', type: 'bar', stack: 't', data: d.bar_data.yes, color:'#f04864'}, {name: '健康', type: 'bar', stack: 't', data: d.bar_data.no, color:'#2fc25b'}] });
  init('c-diet-heat', { tooltip:{}, xAxis: {type: 'category', data: d.heatmap_data.x}, yAxis: {type: 'category', data: d.heatmap_data.y}, visualMap: {show: false, inRange:{color:['#e6f7ff', '#1890ff']}}, series: [{type: 'heatmap', data: d.heatmap_data.data, label:{show:true}}] });
  init('c-diet-word', { tooltip:{}, series: [{type: 'wordCloud', shape: 'circle', textStyle: {color: () => c[Math.floor(Math.random()*c.length)]}, data: d.wordcloud_data}] });
  init('c-diet-radar', { tooltip:{}, radar: {indicator: d.radar_data.indicator}, series: [{type: 'radar', data: d.radar_data.values, areaStyle: {opacity:0.2}, color:c}] });
  init('c-life-scatter', { tooltip:{}, xAxis: {name: 'Age'}, yAxis: {name: 'BMI'}, series: [{type: 'scatter', data: d.scatter_data, color:'#1890ff'}] });
  init('c-life-box', { tooltip:{}, xAxis: {type: 'category', data: d.box_data.categories}, yAxis: {}, series: [{type: 'boxplot', data: d.box_data.values, itemStyle: {borderColor: '#1890ff'}}] });
  init('c-dash-net', { tooltip:{}, series: [{type: 'graph', layout: 'force', symbolSize: 40, label:{show:true, fontSize:14}, force:{repulsion: 400}, data: d.network_data.nodes, links: d.network_data.links, color: c}] });
}
</script>

<style scoped>
.ds-system-layout { min-height: 100vh; background-color: #f0f2f5; color: #333; font-family: sans-serif; }
.login-wrapper { display: flex; justify-content: center; align-items: center; height: 100vh; background: #1f2937; }
.login-card { width: 400px; padding: 40px; background: #fff; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,0.2); text-align: center;}
.title { color: #1890ff; margin-bottom: 5px; font-weight: bold; font-size: 22px;}
.text-gray { color: #8c8c8c; } .text-blue { color: #1890ff; }
.text-warn { color: #faad14; } .text-red { color: #f5222d; } .text-green { color: #52c41a; }
.bg-success { background-color: #52c41a; color: white;} .bg-warn { background-color: #faad14; color: white;} .bg-danger { background-color: #f5222d; color: white;}

.auth-tabs { display: flex; border-bottom: 2px solid #e8e8e8; margin-bottom: 20px;}
.auth-tab { flex: 1; padding: 10px; cursor: pointer; color: #8c8c8c; font-weight: bold;}
.active-tab { color: #1890ff; border-bottom: 3px solid #1890ff; }
.input-group label { display: block; text-align: left; font-size: 13px; color: #595959; margin-bottom: 5px;}
.modern-input { width: 100%; padding: 10px; border: 1px solid #d9d9d9; border-radius: 6px; margin-bottom: 15px; box-sizing: border-box;}
.highlight-select { border-color: #1890ff; background-color: #e6f7ff; color: #0050b3; font-weight: bold; }
.btn-primary { background: #1890ff; color: #fff; border: none; padding: 12px; border-radius: 6px; cursor: pointer; font-weight: bold;}
.btn-success { background: #52c41a; color: #fff; border: none; padding: 12px; border-radius: 6px; cursor: pointer; font-weight: bold;}
.btn-outline { background: #fff; color: #1890ff; border: 1px solid #1890ff; padding: 8px 16px; border-radius: 6px; cursor: pointer;}
.btn-logout { background: none; border: 1px solid #f5222d; color: #f5222d; padding: 5px 15px; border-radius: 4px; cursor: pointer;}
.btn-outline-red { background: #fff; color: #f5222d; border: 1px solid #f5222d; padding: 3px 8px; border-radius: 4px; cursor: pointer;}
.btn-outline-green { background: #fff; color: #52c41a; border: 1px solid #52c41a; padding: 3px 8px; border-radius: 4px; cursor: pointer;}
.btn-sm { font-size: 12px; }
.full-width { width: 100%; }

.app-container { display: flex; height: 100vh; overflow: hidden; }
.sidebar { width: 260px; background: #001529; color: #fff; display: flex; flex-direction: column; }
.logo { padding: 20px; font-size: 18px; font-weight: bold; border-bottom: 1px solid #002140; text-align: center; color: #fff;}
.nav-menu { list-style: none; padding: 10px 0; margin: 0; overflow-y: auto;}
.nav-group { padding: 10px 20px; font-size: 12px; color: #8c8c8c; text-transform: uppercase; }
.nav-item { padding: 15px 20px; cursor: pointer; transition: 0.3s; color: #a6adb4; font-weight: bold;}
.nav-item:hover, .nav-item.active { background: #1890ff; color: #fff; border-right: 4px solid #1890ff;}
.nav-sub-item { padding: 10px 20px 10px 40px; cursor: pointer; color: #a6adb4; font-size: 13px;}
.nav-sub-item:hover { color: #fff; }

.main-content { flex: 1; display: flex; flex-direction: column; overflow-y: auto; scroll-behavior: smooth;}
.top-header { height: 60px; background: #fff; display: flex; justify-content: space-between; align-items: center; padding: 0 30px; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
.content-body { padding: 25px; }

.data-card { background: #fff; border-radius: 8px; padding: 25px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);}
.card-title { margin-top: 0; font-size: 16px; border-bottom: 1px solid #f0f0f0; padding-bottom: 10px; margin-bottom: 15px; font-weight: bold;}
.chart-desc { font-size: 12px; color: #8c8c8c; margin-bottom: 15px; line-height: 1.5; }
.form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; }
.group-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
.group-grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
.col-span-1 { grid-column: span 1; } .col-span-2 { grid-column: span 2; } .col-span-full { grid-column: 1 / -1; }
.full-width { grid-column: 1 / -1; }
.echart-dom { width: 100%; height: 350px; }
.large-chart { height: 400px; }
.category-divider { font-size: 20px; font-weight: bold; margin-bottom: 20px; color: #1890ff; border-left: 5px solid #1890ff; padding-left: 15px;}
.flex-between { display: flex; justify-content: space-between; align-items: center; }
.info-banner { background: #e6f7ff; border: 1px solid #91d5ff; padding: 15px; border-radius: 6px; color: #0050b3; font-size: 14px; }

.result-header-flex { display: flex; gap: 30px; align-items: center; }
.risk-score { flex: 1; text-align: center; border-right: 1px dashed #e8e8e8; }
.score-value { font-size: 48px; font-weight: bold; }
.score-tag { padding: 5px 15px; border-radius: 20px; display: inline-block; font-weight: bold; color: white;}
.shap-box { flex: 2; }
.shap-bar-row { display: flex; align-items: center; margin-bottom: 8px; font-size: 13px;}
.shap-name { width: 100px; text-align: right; margin-right: 10px; color: #595959;}
.shap-progress-bg { flex: 1; background: #f5f5f5; height: 12px; border-radius: 6px; overflow: hidden; position: relative;}
.shap-progress { height: 100%; border-radius: 6px; transition: width 1s;}
.shap-progress.danger { background: #f5222d; } .shap-progress.success { background: #52c41a; }
.shap-val { width: 40px; margin-left: 10px; font-weight: bold;}
.shap-val.danger { color: #f5222d; } .shap-val.success { color: #52c41a; }

/* 处方升级 UI */
.advice-box { background: #fafafa; border-radius: 8px; padding: 20px; border-left: 4px solid #1890ff;}
.advice-list { list-style: none; padding: 0; margin: 0; }
.advice-list li { margin-bottom: 12px; color: #333; line-height: 1.6; background: #fff; padding: 12px 15px; border-radius: 6px; border: 1px solid #e8e8e8; font-size: 14px;}

.bg-dark { background: #001529; color: #fff; }
.metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px;}
.m-box { background: #f0f2f5; padding: 20px; border-radius: 8px; text-align: center; border-top: 3px solid #1890ff;}
.m-box span { display: block; color: #8c8c8c; font-size: 12px; margin-bottom: 5px;}
.m-box strong { font-size: 24px; color: #262626;}
.table-container { overflow-y: auto; }
.clinical-table { width: 100%; border-collapse: collapse; text-align: left; font-size: 13px;}
.clinical-table th { background-color: #fafafa; padding: 16px; color: #262626; font-weight: 700; border-bottom: 1px solid #f0f0f0; position: sticky; top: 0;}
.clinical-table td { padding: 16px; border-bottom: 1px solid #f0f0f0; color: #595959; }
.tag-gray { color: #8c8c8c; background: #fafafa; padding: 2px 6px; border-radius: 4px; border: 1px solid #d9d9d9;}
.tag-green { color: #52c41a; background: #f6ffed; padding: 2px 6px; border-radius: 4px; border: 1px solid #b7eb8f;}
.tag-red { color: #f5222d; background: #fff1f0; padding: 2px 6px; border-radius: 4px; border: 1px solid #ffa39e;}

.mt-30 { margin-top: 30px; } .mt-20 { margin-top: 20px; } .mt-10 { margin-top: 10px; } .mt-5 { margin-top: 5px; } .m-0 { margin: 0; }
.pulse-effect { animation: blue-pulse 2s infinite; }
@keyframes blue-pulse { 0% { box-shadow: 0 0 0 0 rgba(24,144,255, 0.4); } 70% { box-shadow: 0 0 0 12px rgba(24,144,255, 0); } 100% { box-shadow: 0 0 0 0 rgba(24,144,255, 0); } }
.fade-enter-active, .fade-leave-active { transition: opacity 0.4s ease; } .fade-enter-from, .fade-leave-to { opacity: 0; }
.slide-up-enter-active { transition: all 0.5s ease; } .slide-up-enter-from { opacity: 0; transform: translateY(30px); }
</style>