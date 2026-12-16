#include "wifi_web_server.h"

#ifdef USE_WIFI_WEB_SERVER

#include <esp_event.h>
#include <esp_http_server.h>
#include <esp_log.h>
#include <esp_netif.h>
#include <esp_system.h>
#include <esp_wifi.h>
#include <freertos/FreeRTOS.h>
#include <freertos/portmacro.h>
#include <lwip/sockets.h>
#include <nvs_flash.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "web_assets.h"

namespace {

static constexpr const char* TAG            = "CardioPatchWifi";
static constexpr const char* WIFI_AP_SSID   = "miniprojekt";
static constexpr const char* WIFI_AP_PASS   = "cardiopatch";
static constexpr uint8_t     WIFI_AP_CHAN   = 1;
static constexpr uint8_t     WIFI_AP_MAXCON = 4;
static constexpr int         MAX_WS_CLIENTS = 4;
static constexpr int         MAX_IN_FLIGHT  = 8;

struct WifiServerState {
  httpd_handle_t     server        = nullptr;
  CmdCallback        onCmd         = nullptr;
  DisconnectCallback onDisconnect  = nullptr;
  int                wsClients[MAX_WS_CLIENTS] = { -1, -1, -1, -1 };
  int                inFlight      = 0;
  float              tempC         = 0.0f;
  uint8_t            thermalLevel  = 0;
  portMUX_TYPE       mux           = portMUX_INITIALIZER_UNLOCKED;
};

static WifiServerState gState;

struct WsSendJob {
  httpd_handle_t hd;
  size_t         len;
  uint8_t        data[];
};

static inline void writeU16LE(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

static inline void writeI16LE(uint8_t* p, int16_t v) {
  writeU16LE(p, static_cast<uint16_t>(v));
}

static inline void writeU32LE(uint8_t* p, uint32_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFF);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

static void addWsClient(int fd) {
  if (fd < 0) return;
  portENTER_CRITICAL(&gState.mux);
  for (int i = 0; i < MAX_WS_CLIENTS; ++i) {
    if (gState.wsClients[i] == fd) {
      portEXIT_CRITICAL(&gState.mux);
      return;
    }
  }
  for (int i = 0; i < MAX_WS_CLIENTS; ++i) {
    if (gState.wsClients[i] < 0) {
      gState.wsClients[i] = fd;
      portEXIT_CRITICAL(&gState.mux);
      return;
    }
  }
  portEXIT_CRITICAL(&gState.mux);
}

static bool removeWsClient(int fd, bool& becameEmptyOut) {
  bool removed = false;
  int remaining = 0;
  portENTER_CRITICAL(&gState.mux);
  for (int i = 0; i < MAX_WS_CLIENTS; ++i) {
    if (gState.wsClients[i] == fd) {
      gState.wsClients[i] = -1;
      removed = true;
    } else if (gState.wsClients[i] >= 0) {
      remaining++;
    }
  }
  portEXIT_CRITICAL(&gState.mux);
  becameEmptyOut = removed && (remaining == 0);
  return removed;
}

static int activeClientCount() {
  int count = 0;
  portENTER_CRITICAL(&gState.mux);
  for (int i = 0; i < MAX_WS_CLIENTS; ++i) {
    if (gState.wsClients[i] >= 0) count++;
  }
  portEXIT_CRITICAL(&gState.mux);
  return count;
}

static int snapshotWsClients(int* outFds) {
  int count = 0;
  portENTER_CRITICAL(&gState.mux);
  for (int i = 0; i < MAX_WS_CLIENTS; ++i) {
    if (gState.wsClients[i] >= 0) {
      outFds[count++] = gState.wsClients[i];
    }
  }
  portEXIT_CRITICAL(&gState.mux);
  return count;
}

static void onSocketClose(httpd_handle_t /*hd*/, int sockfd) {
  bool becameEmpty = false;
  bool wasWs = removeWsClient(sockfd, becameEmpty);
  close(sockfd);
  if (wasWs && becameEmpty && gState.onDisconnect) {
    gState.onDisconnect();
  }
}

static esp_err_t wsHandler(httpd_req_t* req) {
  if (req->method == HTTP_GET) {
    int fd = httpd_req_to_sockfd(req);
    addWsClient(fd);
    ESP_LOGI(TAG, "WebSocket client connected (fd=%d)", fd);
    return ESP_OK;
  }

  httpd_ws_frame_t wsPkt;
  memset(&wsPkt, 0, sizeof(httpd_ws_frame_t));
  wsPkt.type = HTTPD_WS_TYPE_BINARY;

  esp_err_t ret = httpd_ws_recv_frame(req, &wsPkt, 0);
  if (ret != ESP_OK) {
    return ret;
  }

  if (wsPkt.len > 256) {
    return ESP_ERR_INVALID_SIZE;
  }

  uint8_t buf[257];
  if (wsPkt.len > 0) {
    wsPkt.payload = buf;
    ret = httpd_ws_recv_frame(req, &wsPkt, wsPkt.len);
    if (ret != ESP_OK) {
      return ret;
    }
  }

  if (wsPkt.type == HTTPD_WS_TYPE_CLOSE) {
    bool becameEmpty = false;
    bool wasWs = removeWsClient(httpd_req_to_sockfd(req), becameEmpty);
    if (wasWs && becameEmpty && gState.onDisconnect) {
      gState.onDisconnect();
    }
    return ESP_OK;
  }

  if (wsPkt.type == HTTPD_WS_TYPE_BINARY && wsPkt.len > 0 && gState.onCmd) {
    gState.onCmd(buf, wsPkt.len);
  }
  return ESP_OK;
}

static esp_err_t apiInfoHandler(httpd_req_t* req) {
  char json[320];
  int len = snprintf(
    json,
    sizeof(json),
    "{\"device\":\"miniprojekt\",\"transport\":\"wifi\",\"model\":\"esp-dl-v3-int8\","
    "\"ssid\":\"%s\",\"ip\":\"192.168.4.1\",\"clients\":%d,\"freeHeap\":%u,"
    "\"tempC\":%.1f,\"thermalLevel\":%u}",
    WIFI_AP_SSID,
    activeClientCount(),
    static_cast<unsigned>(esp_get_free_heap_size()),
    gState.tempC,
    static_cast<unsigned>(gState.thermalLevel)
  );
  (void)len;
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t staticAssetHandler(httpd_req_t* req) {
  char cleanUri[128];
  const char* rawUri = req->uri;
  size_t copyLen = 0;
  while (rawUri[copyLen] && rawUri[copyLen] != '?' && copyLen < sizeof(cleanUri) - 1) {
    cleanUri[copyLen] = rawUri[copyLen];
    copyLen++;
  }
  cleanUri[copyLen] = '\0';

  const char* lookupUri = (strcmp(cleanUri, "/") == 0) ? "/index.html" : cleanUri;

  for (size_t i = 0; i < kWebAssetCount; ++i) {
    if (strcmp(lookupUri, kWebAssets[i].uri) == 0) {
      httpd_resp_set_type(req, kWebAssets[i].contentType);
      httpd_resp_set_hdr(req, "Content-Encoding", "gzip");
      httpd_resp_set_hdr(req, "Cache-Control", "no-cache, no-store, must-revalidate");
      httpd_resp_set_hdr(req, "Pragma", "no-cache");
      return httpd_resp_send(
        req,
        reinterpret_cast<const char*>(kWebAssets[i].data),
        static_cast<ssize_t>(kWebAssets[i].len)
      );
    }
  }

  httpd_resp_set_status(req, "404 Not Found");
  httpd_resp_set_type(req, "text/plain");
  return httpd_resp_send(req, "Not found", HTTPD_RESP_USE_STRLEN);
}

static void wsSendWorkFn(void* arg) {
  auto* job = static_cast<WsSendJob*>(arg);
  if (!job) return;

  httpd_ws_frame_t frame;
  memset(&frame, 0, sizeof(httpd_ws_frame_t));
  frame.final = true;
  frame.fragmented = false;
  frame.type = HTTPD_WS_TYPE_BINARY;
  frame.payload = job->data;
  frame.len = job->len;

  int fds[MAX_WS_CLIENTS];
  int n = snapshotWsClients(fds);
  for (int i = 0; i < n; ++i) {
    int fd = fds[i];
    if (httpd_ws_get_fd_info(job->hd, fd) == HTTPD_WS_CLIENT_WEBSOCKET) {
      httpd_ws_send_frame_async(job->hd, fd, &frame);
    } else {
      bool becameEmpty = false;
      bool wasWs = removeWsClient(fd, becameEmpty);
      if (wasWs && becameEmpty && gState.onDisconnect) {
        gState.onDisconnect();
      }
    }
  }

  portENTER_CRITICAL(&gState.mux);
  if (gState.inFlight > 0) gState.inFlight--;
  portEXIT_CRITICAL(&gState.mux);
  free(job);
}

static void broadcastBinary(const uint8_t* data, size_t len) {
  if (!gState.server || len == 0) return;

  bool hasClient = false;
  bool canSend = false;
  portENTER_CRITICAL(&gState.mux);
  for (int i = 0; i < MAX_WS_CLIENTS; ++i) {
    if (gState.wsClients[i] >= 0) {
      hasClient = true;
      break;
    }
  }
  if (hasClient && gState.inFlight < MAX_IN_FLIGHT) {
    gState.inFlight++;
    canSend = true;
  }
  portEXIT_CRITICAL(&gState.mux);

  if (!canSend) return;

  auto* job = static_cast<WsSendJob*>(malloc(sizeof(WsSendJob) + len));
  if (!job) {
    portENTER_CRITICAL(&gState.mux);
    if (gState.inFlight > 0) gState.inFlight--;
    portEXIT_CRITICAL(&gState.mux);
    return;
  }
  job->hd = gState.server;
  job->len = len;
  memcpy(job->data, data, len);

  if (httpd_queue_work(gState.server, wsSendWorkFn, job) != ESP_OK) {
    portENTER_CRITICAL(&gState.mux);
    if (gState.inFlight > 0) gState.inFlight--;
    portEXIT_CRITICAL(&gState.mux);
    free(job);
  }
}

} // namespace

void WifiWebServer::init(CmdCallback onCmd, DisconnectCallback onDisconnect) {
  gState.onCmd = std::move(onCmd);
  gState.onDisconnect = std::move(onDisconnect);

  esp_err_t nvsErr = nvs_flash_init();
  if (nvsErr == ESP_ERR_NVS_NO_FREE_PAGES || nvsErr == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    nvs_flash_erase();
    nvsErr = nvs_flash_init();
  }
  ESP_ERROR_CHECK(nvsErr);

  esp_err_t netifErr = esp_netif_init();
  if (netifErr != ESP_OK && netifErr != ESP_ERR_INVALID_STATE) {
    ESP_ERROR_CHECK(netifErr);
  }
  esp_err_t loopErr = esp_event_loop_create_default();
  if (loopErr != ESP_OK && loopErr != ESP_ERR_INVALID_STATE) {
    ESP_ERROR_CHECK(loopErr);
  }

  esp_netif_create_default_wifi_ap();

  wifi_init_config_t wifiInitCfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&wifiInitCfg));
  ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));

  wifi_config_t apCfg;
  memset(&apCfg, 0, sizeof(apCfg));
  strncpy(reinterpret_cast<char*>(apCfg.ap.ssid), WIFI_AP_SSID, sizeof(apCfg.ap.ssid) - 1);
  apCfg.ap.ssid_len = static_cast<uint8_t>(strlen(WIFI_AP_SSID));
  strncpy(reinterpret_cast<char*>(apCfg.ap.password), WIFI_AP_PASS, sizeof(apCfg.ap.password) - 1);
  apCfg.ap.channel = WIFI_AP_CHAN;
  apCfg.ap.authmode = WIFI_AUTH_WPA2_PSK;
  apCfg.ap.max_connection = WIFI_AP_MAXCON;

  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &apCfg));
  ESP_ERROR_CHECK(esp_wifi_start());
  esp_wifi_set_ps(WIFI_PS_NONE);

  httpd_config_t hc = HTTPD_DEFAULT_CONFIG();
  hc.stack_size = 6144;
  hc.max_open_sockets = 6;
  hc.max_uri_handlers = 8;
  hc.lru_purge_enable = true;
  hc.uri_match_fn = httpd_uri_match_wildcard;
  hc.close_fn = onSocketClose;

  if (httpd_start(&gState.server, &hc) == ESP_OK) {
    httpd_uri_t wsUri = {};
    wsUri.uri = "/ws/ble";
    wsUri.method = HTTP_GET;
    wsUri.handler = wsHandler;
    wsUri.user_ctx = nullptr;
    wsUri.is_websocket = true;
    wsUri.handle_ws_control_frames = true;
    httpd_register_uri_handler(gState.server, &wsUri);

    httpd_uri_t infoUri = {};
    infoUri.uri = "/api/info";
    infoUri.method = HTTP_GET;
    infoUri.handler = apiInfoHandler;
    infoUri.user_ctx = nullptr;
    httpd_register_uri_handler(gState.server, &infoUri);

    httpd_uri_t staticUri = {};
    staticUri.uri = "/*";
    staticUri.method = HTTP_GET;
    staticUri.handler = staticAssetHandler;
    staticUri.user_ctx = nullptr;
    httpd_register_uri_handler(gState.server, &staticUri);
  } else {
    ESP_LOGE(TAG, "Failed to start HTTP/WebSocket server");
  }
}

bool WifiWebServer::isConnected() const {
  return clientCount() > 0;
}

int WifiWebServer::clientCount() const {
  return activeClientCount();
}

void WifiWebServer::setThermalState(float tempC, uint8_t throttleLevel) {
  gState.tempC = tempC;
  if (throttleLevel != gState.thermalLevel) {
    gState.thermalLevel = throttleLevel;
    if (throttleLevel == 0) {
      esp_wifi_set_max_tx_power(78); // 19.5 dBm (normal)
      esp_wifi_set_ps(WIFI_PS_NONE);
    } else if (throttleLevel == 1) {
      esp_wifi_set_max_tx_power(34); // 8.5 dBm (high-temp throttle)
      esp_wifi_set_ps(WIFI_PS_MIN_MODEM);
    } else {
      esp_wifi_set_max_tx_power(8);  // 2.0 dBm (emergency thermal cutoff)
      esp_wifi_set_ps(WIFI_PS_MIN_MODEM);
    }
  }
}

void WifiWebServer::notifyEcgBurst(uint32_t startSampleIdx, const int16_t* samplesUv, uint8_t count) {
  if (count == 0 || count > ECG_BURST_SAMPLES || !isConnected()) return;
  uint8_t pkt[6 + ECG_BURST_SAMPLES * 2];
  pkt[0] = 0x01;
  pkt[1] = count;
  writeU32LE(pkt + 2, startSampleIdx);
  for (uint8_t i = 0; i < count; ++i) {
    writeI16LE(pkt + 6 + i * 2, samplesUv[i]);
  }
  broadcastBinary(pkt, 6 + count * 2);
}

void WifiWebServer::notifyTelemetry(
  uint8_t sqaStatus,
  uint8_t sqaScore,
  uint8_t batteryPct,
  float hrBpm,
  uint16_t lastRrMs,
  uint16_t hrvRmssdMs,
  uint8_t powerMode,
  uint16_t inferLatencyUs,
  float mae,
  float theta,
  uint8_t triageState,
  uint8_t rhythmClass,
  uint16_t rPeakAmpUv,
  uint16_t retainedCount,
  uint16_t deferredCount
) {
  if (!isConnected()) return;
  uint8_t pkt[32];
  pkt[0] = 0x02;
  pkt[1] = sqaStatus;
  pkt[2] = sqaScore;
  pkt[3] = batteryPct;
  writeU16LE(pkt + 4,  static_cast<uint16_t>(lroundf(hrBpm * 10.0f)));
  writeU16LE(pkt + 6,  0);
  writeU16LE(pkt + 8,  lastRrMs);
  writeU16LE(pkt + 10, hrvRmssdMs);
  writeI16LE(pkt + 12, 0);
  pkt[14] = 0;
  pkt[15] = powerMode;
  writeU16LE(pkt + 16, inferLatencyUs);
  writeU16LE(pkt + 18, static_cast<uint16_t>(lroundf(fminf(6.5f, mae) * 10000.0f)));
  writeU16LE(pkt + 20, static_cast<uint16_t>(lroundf(fminf(6.5f, theta) * 10000.0f)));
  pkt[22] = triageState;
  pkt[23] = rhythmClass;
  writeU16LE(pkt + 24, rPeakAmpUv);
  writeU16LE(pkt + 26, retainedCount);
  writeU16LE(pkt + 28, deferredCount);
  writeU16LE(pkt + 30, 0);
  broadcastBinary(pkt, sizeof(pkt));
}

void WifiWebServer::notifyBeatDiag(const BeatDiagEvent& ev) {
  if (!isConnected()) return;
  uint8_t pkt[16 + ECG_DIAG_POINTS * 2];
  pkt[0] = 0x03;
  pkt[1] = ev.triageState;
  pkt[2] = ev.rhythmClass;
  pkt[3] = ev.sqaScore;
  writeU16LE(pkt + 4,  ev.beatId);
  writeU16LE(pkt + 6,  ev.rrMs);
  writeU16LE(pkt + 8,  ev.maeX10000);
  writeU16LE(pkt + 10, ev.thetaX10000);
  writeU16LE(pkt + 12, ev.inferLatencyUs);
  writeU16LE(pkt + 14, ev.hrBpmX10);
  memcpy(pkt + 16, ev.input150, ECG_DIAG_POINTS);
  memcpy(pkt + 16 + ECG_DIAG_POINTS, ev.recon150, ECG_DIAG_POINTS);
  broadcastBinary(pkt, sizeof(pkt));
}

#endif // USE_WIFI_WEB_SERVER
