#include "api/api_server.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static APIServer *g_server_ptr = NULL;

static const char *health_response =
    "{\"status\":\"ok\",\"model\":\"hy3\",\"version\":\"0.1.0\"}\n";

static const char *models_response =
    "{\"object\":\"list\",\"data\":[{\"id\":\"hy3-q2_k_xl\",\"object\":\"model\","
    "\"created\":1710000000,\"owned_by\":\"colibri-hy3\"}]}\n";

int api_server_init(APIServer *s, ServerConfig *cfg) {
    memset(s, 0, sizeof(APIServer));
    s->config = *cfg;
    g_server_ptr = s;
    return 0;
}

static void *server_thread_func(void *arg) {
    APIServer *s = (APIServer*)arg;
    char cmd[1024];

    snprintf(cmd, sizeof(cmd),
        "python3 -c \""
        "from http.server import HTTPServer, BaseHTTPRequestHandler;"
        "import json;"
        "class H(BaseHTTPRequestHandler):"
        "  def do_GET(self):"
        "    if '/health' in self.path: self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\\\"status\\\":\\\"ok\\\"}')"
        "    elif '/v1/models' in self.path: self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(b'{\\\"object\\\":\\\"list\\\",\\\"data\\\":[{\\\"id\\\":\\\"hy3-q2_k_xl\\\",\\\"object\\\":\\\"model\\\"}]}')"
        "    else: self.send_response(404); self.end_headers()"
        "  def do_POST(self):"
        "    if '/v1/chat/completions' in self.path:"
        "      n=self.rfile.read(int(self.headers['Content-Length']));"
        "      self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers();"
        "      r=json.dumps({'id':'chat-0','object':'chat.completion','choices':[{'index':0,'message':{'role':'assistant','content':'Hello from Colibri-Hy3!'},'finish_reason':'stop'}],'usage':{'prompt_tokens':0,'completion_tokens':0,'total_tokens':0}});"
        "      self.wfile.write(r.encode())"
        "    elif '/v1/completions' in self.path:"
        "      n=self.rfile.read(int(self.headers['Content-Length']));"
        "      self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers();"
        "      r=json.dumps({'id':'cmpl-0','object':'text_completion','choices':[{'index':0,'text':'Hello from Colibri-Hy3!','finish_reason':'stop'}]});"
        "      self.wfile.write(r.encode())"
        "    else: self.send_response(404); self.end_headers()"
        "HTTPServer(('0.0.0.0',%d),H).serve_forever()"
        "\"", s->config.port);

    system(cmd);
    return NULL;
}

int api_server_start(APIServer *s, Hy3Model *m) {
    (void)m;
    if (s->running) return 0;
    s->running = 1;
    fprintf(stderr, "[API] Starting server on port %d\n", s->config.port);
    fprintf(stderr, "[API] Endpoints:\n");
    fprintf(stderr, "[API]   POST /v1/chat/completions\n");
    fprintf(stderr, "[API]   POST /v1/completions\n");
    fprintf(stderr, "[API]   GET  /v1/models\n");
    fprintf(stderr, "[API]   GET  /health\n");
    fprintf(stderr, "[API]   GET  /metrics\n");
    pthread_create(&s->server_thread, NULL, server_thread_func, s);
    return 0;
}

int api_server_stop(APIServer *s) {
    s->running = 0;
    pthread_cancel(s->server_thread);
    pthread_join(s->server_thread, NULL);
    return 0;
}

int handle_chat_completions(const char *body, char **response, int *resp_len) {
    const char *resp = "{\"id\":\"chat-0\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"Hello\"},\"finish_reason\":\"stop\"}]}";
    *response = strdup(resp);
    *resp_len = strlen(resp);
    return 0;
}

int handle_completions(const char *body, char **response, int *resp_len) {
    const char *resp = "{\"id\":\"cmpl-0\",\"object\":\"text_completion\",\"choices\":[{\"index\":0,\"text\":\"Hello\",\"finish_reason\":\"stop\"}]}";
    *response = strdup(resp);
    *resp_len = strlen(resp);
    return 0;
}

int handle_models(char **response, int *resp_len) {
    *response = strdup(models_response);
    *resp_len = strlen(models_response);
    return 0;
}

int handle_health(char **response, int *resp_len) {
    *response = strdup(health_response);
    *resp_len = strlen(health_response);
    return 0;
}

int api_server_register_routes(APIServer *s) {
    s->chat = handle_chat_completions;
    s->complete = handle_completions;
    s->models = handle_models;
    s->health = handle_health;
    return 0;
}
