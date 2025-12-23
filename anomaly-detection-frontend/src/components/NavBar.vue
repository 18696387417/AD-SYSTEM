<template>
  <nav class="navbar">
    <div class="navbar__brand">
      <div class="navbar__logo">AD</div>
      <div>
        <div class="navbar__title">图像异常检测系统</div>
        <div class="navbar__subtitle">Anomaly Detection Dashboard</div>
      </div>
    </div>

    <div class="navbar__actions">
      <div
        class="server-status"
        :class="{ 'server-status--online': status?.isConfigured }"
        :title="statusTooltip"
      >
        <span class="status-dot"></span>
        <div class="status-copy">
          <span class="status-label">{{ status?.isConfigured ? "服务器已配置" : "服务器未配置" }}</span>
          <span class="status-text">{{ status?.text || "尚未配置" }}</span>
        </div>
      </div>

      <el-button class="history-btn" type="primary" plain @click="onOpenHistory">
        查看历史
      </el-button>
      <el-button class="config-btn" type="primary" plain @click="onOpenConfig">
        配置服务
      </el-button>
    </div>
  </nav>
</template>

<script setup>
import { computed } from "vue";

const props = defineProps({
  status: {
    type: Object,
    default: () => ({
      isConfigured: false,
      text: "尚未配置",
    }),
  },
});

const emit = defineEmits(["open-config", "open-history"]);

const statusTooltip = computed(() =>
  props.status?.isConfigured ? `已连接：${props.status.text}` : "点击配置服务器地址"
);

const onOpenConfig = () => {
  emit("open-config");
};

const onOpenHistory = () => {
  emit("open-history");
};
</script>

<style scoped>
.navbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  background: linear-gradient(135deg, rgba(26, 44, 95, 0.95), rgba(42, 76, 143, 0.92));
  border-radius: 22px;
  padding: 18px 26px;
  color: #fff;
  box-shadow: 0 24px 40px -28px rgba(22, 44, 96, 0.9);
}

.navbar__brand {
  display: flex;
  align-items: center;
  gap: 14px;
}

.navbar__logo {
  width: 44px;
  height: 44px;
  border-radius: 14px;
  background: linear-gradient(135deg, #ffc85a, #ff8f58);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 18px;
  font-weight: 700;
  color: #1a2550;
  box-shadow: 0 10px 18px -12px rgba(255, 136, 71, 0.8);
}

.navbar__title {
  font-size: 18px;
  font-weight: 600;
  letter-spacing: 0.4px;
}

.navbar__subtitle {
  font-size: 12px;
  opacity: 0.8;
}

.navbar__actions {
  display: flex;
  align-items: center;
  gap: 18px;
}

.server-status {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 14px;
  border-radius: 16px;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.14);
  transition: background 0.2s ease, border 0.2s ease;
}

.server-status--online {
  background: rgba(130, 255, 197, 0.14);
  border-color: rgba(130, 255, 197, 0.54);
}

.status-dot {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  background: #ff6b6b;
  box-shadow: 0 0 8px rgba(255, 107, 107, 0.6);
  transition: background 0.2s ease, box-shadow 0.2s ease;
}

.server-status--online .status-dot {
  background: #2ecc71;
  box-shadow: 0 0 8px rgba(46, 204, 113, 0.7);
}

.status-copy {
  display: flex;
  flex-direction: column;
  line-height: 1.1;
}

.status-label {
  font-size: 12px;
  opacity: 0.7;
}

.status-text {
  font-size: 13px;
  font-weight: 600;
}

.history-btn {
  border-radius: 18px;
  border: 1px solid rgba(255, 255, 255, 0.28);
  color: #fff;
  background: rgba(255, 255, 255, 0.06);
  padding: 12px 20px;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.history-btn:hover {
  transform: translateY(-2px);
  box-shadow: 0 14px 20px -16px rgba(160, 205, 255, 0.8);
  color: #1a2550;
  background: #74c0fc;
  border-color: #4dabf7;
}

.config-btn {
  border-radius: 18px;
  border: 1px solid rgba(255, 255, 255, 0.28);
  color: #fff;
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.16), rgba(255, 255, 255, 0.04));
  padding: 12px 20px;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.config-btn:hover {
  transform: translateY(-2px);
  box-shadow: 0 14px 20px -16px rgba(255, 222, 149, 0.8);
  color: #1a2550;
  background: #ffd43b;
  border-color: #ffd43b;
}

@media (max-width: 640px) {
  .navbar {
    flex-direction: column;
    gap: 16px;
    align-items: flex-start;
  }

  .navbar__actions {
    width: 100%;
    justify-content: space-between;
  }
}
</style>
