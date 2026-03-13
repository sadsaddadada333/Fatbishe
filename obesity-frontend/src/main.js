import { createApp } from 'vue'
import App from './App.vue'
// 引入饿了么 UI 组件库和它的 CSS 样式
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'

// 实例化 Vue 应用并挂载 Element Plus 插件
const app = createApp(App)
app.use(ElementPlus)
app.mount('#app')
