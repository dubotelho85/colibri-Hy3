#ifndef API_SERVER_H
#define API_SERVER_H

#include "core/hy3.h"

typedef struct {
    char *model;
    int port;
    int n_slots;
    int max_tokens;
    float temperature;
    float top_p;
    int stream;
    int verbose;
} ServerConfig;

typedef int (*chat_completions_cb)(const char *body, char **response, int *resp_len);
typedef int (*completions_cb)(const char *body, char **response, int *resp_len);
typedef int (*models_cb)(char **response, int *resp_len);
typedef int (*health_cb)(char **response, int *resp_len);

typedef struct {
    ServerConfig config;
    chat_completions_cb chat;
    completions_cb complete;
    models_cb models;
    health_cb health;
    pthread_t server_thread;
    int running;
} APIServer;

int api_server_init(APIServer *s, ServerConfig *cfg);
int api_server_start(APIServer *s, Hy3Model *m);
int api_server_stop(APIServer *s);
int api_server_register_routes(APIServer *s);

int handle_chat_completions(const char *body, char **response, int *resp_len);
int handle_completions(const char *body, char **response, int *resp_len);
int handle_models(char **response, int *resp_len);
int handle_health(char **response, int *resp_len);

#endif
