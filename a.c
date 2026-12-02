#include "stdio.h"
float conf = 0.5; 
int main(int argc, const char** argv) {
    for (int i = 0; i < argc; i++){
        printf("%d: %s\n", i, argv[i]);
    }
}