ENTRY(_start)

PHDRS
{
    image PT_LOAD FILEHDR PHDRS FLAGS(5);
    stack PT_GNU_STACK FLAGS(6);
}

SECTIONS
{
    . = SIZEOF_HEADERS;
    .text : { *(.text .text.*) } :image
    .rodata : { *(.rodata .rodata.*) } :image

    /* No dynamic loader or writable image is needed at startup. */
    .rela.dyn : { *(.rela.* .rel.*) } :image
    ASSERT(SIZEOF(.rela.dyn) == 0, "The launcher cannot apply runtime relocations")
    .data : { *(.data .data.* .bss .bss.* COMMON) } :image
    ASSERT(SIZEOF(.data) == 0, "The launcher has no writable segment")
}
