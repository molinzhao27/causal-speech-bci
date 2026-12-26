// Test-only helpers to simulate ParcelFileDescriptor.detachFd on a desktop
// JVM. Keep the raw numbers above ordinary file and classloader activity.
#include "org_bitexperiments_bci_Client.h"
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

JNIEXPORT jint JNICALL Java_org_bitexperiments_bci_Client_detach(
    JNIEnv *env, jclass cls, jbyteArray path) {
    (void)cls;
    char buf[4096];
    jsize n = (*env)->GetArrayLength(env, path);
    if (n <= 0 || n >= (jsize)sizeof(buf)) return -1;
    (*env)->GetByteArrayRegion(env, path, 0, n, (jbyte *)buf);
    if ((*env)->ExceptionCheck(env)) return -1;
    buf[n] = 0;
    int file = open(buf, O_RDONLY);
    if (file < 0) return -1;
    int result = fcntl(file, F_DUPFD, 128);
    close(file);
    return result;
}

JNIEXPORT jboolean JNICALL Java_org_bitexperiments_bci_Client_closed(
    JNIEnv *env, jclass cls, jint fd) {
    (void)env;
    (void)cls;
    return fcntl(fd, F_GETFD) == -1 && errno == EBADF;
}
