#include <asm/unistd.h>

.text
.global _start
.type _start, %function
_start:
#if defined(__x86_64__)
    mov (%rsp), %rdi
    lea 8(%rsp), %rsi
    lea 8(%rsi,%rdi,8), %rdx
    call mini_launch
    mov %eax, %edi
    mov $__NR_exit_group, %eax
    syscall
#elif defined(__aarch64__)
    ldr x0, [sp]
    add x1, sp, #8
    add x2, x1, x0, lsl #3
    add x2, x2, #8
    bl mini_launch
    mov x8, #__NR_exit_group
    svc #0
#else
#error Unsupported Linux startup ABI
#endif
.size _start, .-_start
.section .note.GNU-stack,"",%progbits
