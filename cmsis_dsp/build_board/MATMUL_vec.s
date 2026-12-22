
build_board/MATMUL.elf:     file format elf32-littlearm


Disassembly of section .text:

34180750 <__do_global_dtors_aux>:
34180750:	b510      	push	{r4, lr}
34180752:	4c05      	ldr	r4, [pc, #20]	@ (34180768 <__do_global_dtors_aux+0x18>)
34180754:	7823      	ldrb	r3, [r4, #0]
34180756:	b933      	cbnz	r3, 34180766 <__do_global_dtors_aux+0x16>
34180758:	4b04      	ldr	r3, [pc, #16]	@ (3418076c <__do_global_dtors_aux+0x1c>)
3418075a:	b113      	cbz	r3, 34180762 <__do_global_dtors_aux+0x12>
3418075c:	4804      	ldr	r0, [pc, #16]	@ (34180770 <__do_global_dtors_aux+0x20>)
3418075e:	f3af 8000 	nop.w
34180762:	2301      	movs	r3, #1
34180764:	7023      	strb	r3, [r4, #0]
34180766:	bd10      	pop	{r4, pc}
34180768:	341c01e0 	.word	0x341c01e0
3418076c:	00000000 	.word	0x00000000
34180770:	3418b878 	.word	0x3418b878

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341c01e4 	.word	0x341c01e4
3418078c:	3418b878 	.word	0x3418b878

34180790 <__aeabi_uldivmod>:
34180790:	b953      	cbnz	r3, 341807a8 <__aeabi_uldivmod+0x18>
34180792:	b94a      	cbnz	r2, 341807a8 <__aeabi_uldivmod+0x18>
34180794:	2900      	cmp	r1, #0
34180796:	bf08      	it	eq
34180798:	2800      	cmpeq	r0, #0
3418079a:	bf1c      	itt	ne
3418079c:	f04f 31ff 	movne.w	r1, #4294967295	@ 0xffffffff
341807a0:	f04f 30ff 	movne.w	r0, #4294967295	@ 0xffffffff
341807a4:	f000 b9b2 	b.w	34180b0c <__aeabi_idiv0>
341807a8:	f1ad 0c08 	sub.w	ip, sp, #8
341807ac:	e96d ce04 	strd	ip, lr, [sp, #-16]!
341807b0:	f000 f806 	bl	341807c0 <__udivmoddi4>
341807b4:	f8dd e004 	ldr.w	lr, [sp, #4]
341807b8:	e9dd 2302 	ldrd	r2, r3, [sp, #8]
341807bc:	b004      	add	sp, #16
341807be:	4770      	bx	lr

341807c0 <__udivmoddi4>:
341807c0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341807c4:	468c      	mov	ip, r1
341807c6:	9e09      	ldr	r6, [sp, #36]	@ 0x24
341807c8:	4604      	mov	r4, r0
341807ca:	460f      	mov	r7, r1
341807cc:	2b00      	cmp	r3, #0
341807ce:	d148      	bne.n	34180862 <__udivmoddi4+0xa2>
341807d0:	428a      	cmp	r2, r1
341807d2:	4615      	mov	r5, r2
341807d4:	d95e      	bls.n	34180894 <__udivmoddi4+0xd4>
341807d6:	fab2 f382 	clz	r3, r2
341807da:	b13b      	cbz	r3, 341807ec <__udivmoddi4+0x2c>
341807dc:	f1c3 0220 	rsb	r2, r3, #32
341807e0:	409f      	lsls	r7, r3
341807e2:	409d      	lsls	r5, r3
341807e4:	409c      	lsls	r4, r3
341807e6:	fa20 f202 	lsr.w	r2, r0, r2
341807ea:	4317      	orrs	r7, r2
341807ec:	ea4f 4e15 	mov.w	lr, r5, lsr #16
341807f0:	fa1f fc85 	uxth.w	ip, r5
341807f4:	0c22      	lsrs	r2, r4, #16
341807f6:	fbb7 f1fe 	udiv	r1, r7, lr
341807fa:	fb0e 7711 	mls	r7, lr, r1, r7
341807fe:	fb01 f00c 	mul.w	r0, r1, ip
34180802:	ea42 4207 	orr.w	r2, r2, r7, lsl #16
34180806:	4290      	cmp	r0, r2
34180808:	d907      	bls.n	3418081a <__udivmoddi4+0x5a>
3418080a:	18aa      	adds	r2, r5, r2
3418080c:	f101 37ff 	add.w	r7, r1, #4294967295	@ 0xffffffff
34180810:	d202      	bcs.n	34180818 <__udivmoddi4+0x58>
34180812:	4290      	cmp	r0, r2
34180814:	f200 8158 	bhi.w	34180ac8 <__udivmoddi4+0x308>
34180818:	4639      	mov	r1, r7
3418081a:	1a12      	subs	r2, r2, r0
3418081c:	b2a4      	uxth	r4, r4
3418081e:	fbb2 f0fe 	udiv	r0, r2, lr
34180822:	fb0e 2210 	mls	r2, lr, r0, r2
34180826:	fb00 fc0c 	mul.w	ip, r0, ip
3418082a:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418082e:	45a4      	cmp	ip, r4
34180830:	d90b      	bls.n	3418084a <__udivmoddi4+0x8a>
34180832:	192c      	adds	r4, r5, r4
34180834:	f100 32ff 	add.w	r2, r0, #4294967295	@ 0xffffffff
34180838:	bf2c      	ite	cs
3418083a:	2701      	movcs	r7, #1
3418083c:	2700      	movcc	r7, #0
3418083e:	45a4      	cmp	ip, r4
34180840:	d902      	bls.n	34180848 <__udivmoddi4+0x88>
34180842:	2f00      	cmp	r7, #0
34180844:	f000 8143 	beq.w	34180ace <__udivmoddi4+0x30e>
34180848:	4610      	mov	r0, r2
3418084a:	ea40 4001 	orr.w	r0, r0, r1, lsl #16
3418084e:	eba4 040c 	sub.w	r4, r4, ip
34180852:	2100      	movs	r1, #0
34180854:	b11e      	cbz	r6, 3418085e <__udivmoddi4+0x9e>
34180856:	40dc      	lsrs	r4, r3
34180858:	2300      	movs	r3, #0
3418085a:	e9c6 4300 	strd	r4, r3, [r6]
3418085e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180862:	428b      	cmp	r3, r1
34180864:	d906      	bls.n	34180874 <__udivmoddi4+0xb4>
34180866:	b10e      	cbz	r6, 3418086c <__udivmoddi4+0xac>
34180868:	e9c6 0100 	strd	r0, r1, [r6]
3418086c:	2100      	movs	r1, #0
3418086e:	4608      	mov	r0, r1
34180870:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180874:	fab3 f183 	clz	r1, r3
34180878:	2900      	cmp	r1, #0
3418087a:	d151      	bne.n	34180920 <__udivmoddi4+0x160>
3418087c:	4563      	cmp	r3, ip
3418087e:	f0c0 8116 	bcc.w	34180aae <__udivmoddi4+0x2ee>
34180882:	4282      	cmp	r2, r0
34180884:	f240 8113 	bls.w	34180aae <__udivmoddi4+0x2ee>
34180888:	4608      	mov	r0, r1
3418088a:	2e00      	cmp	r6, #0
3418088c:	d0e7      	beq.n	3418085e <__udivmoddi4+0x9e>
3418088e:	e9c6 4700 	strd	r4, r7, [r6]
34180892:	e7e4      	b.n	3418085e <__udivmoddi4+0x9e>
34180894:	2a00      	cmp	r2, #0
34180896:	f000 80af 	beq.w	341809f8 <__udivmoddi4+0x238>
3418089a:	fab2 f382 	clz	r3, r2
3418089e:	2b00      	cmp	r3, #0
341808a0:	f040 80c2 	bne.w	34180a28 <__udivmoddi4+0x268>
341808a4:	1a8a      	subs	r2, r1, r2
341808a6:	ea4f 4e15 	mov.w	lr, r5, lsr #16
341808aa:	b2af      	uxth	r7, r5
341808ac:	2101      	movs	r1, #1
341808ae:	0c20      	lsrs	r0, r4, #16
341808b0:	fbb2 fcfe 	udiv	ip, r2, lr
341808b4:	fb0e 221c 	mls	r2, lr, ip, r2
341808b8:	ea40 4202 	orr.w	r2, r0, r2, lsl #16
341808bc:	fb07 f00c 	mul.w	r0, r7, ip
341808c0:	4290      	cmp	r0, r2
341808c2:	d90e      	bls.n	341808e2 <__udivmoddi4+0x122>
341808c4:	18aa      	adds	r2, r5, r2
341808c6:	f10c 38ff 	add.w	r8, ip, #4294967295	@ 0xffffffff
341808ca:	bf2c      	ite	cs
341808cc:	f04f 0901 	movcs.w	r9, #1
341808d0:	f04f 0900 	movcc.w	r9, #0
341808d4:	4290      	cmp	r0, r2
341808d6:	d903      	bls.n	341808e0 <__udivmoddi4+0x120>
341808d8:	f1b9 0f00 	cmp.w	r9, #0
341808dc:	f000 80f0 	beq.w	34180ac0 <__udivmoddi4+0x300>
341808e0:	46c4      	mov	ip, r8
341808e2:	1a12      	subs	r2, r2, r0
341808e4:	b2a4      	uxth	r4, r4
341808e6:	fbb2 f0fe 	udiv	r0, r2, lr
341808ea:	fb0e 2210 	mls	r2, lr, r0, r2
341808ee:	fb00 f707 	mul.w	r7, r0, r7
341808f2:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
341808f6:	42a7      	cmp	r7, r4
341808f8:	d90e      	bls.n	34180918 <__udivmoddi4+0x158>
341808fa:	192c      	adds	r4, r5, r4
341808fc:	f100 32ff 	add.w	r2, r0, #4294967295	@ 0xffffffff
34180900:	bf2c      	ite	cs
34180902:	f04f 0e01 	movcs.w	lr, #1
34180906:	f04f 0e00 	movcc.w	lr, #0
3418090a:	42a7      	cmp	r7, r4
3418090c:	d903      	bls.n	34180916 <__udivmoddi4+0x156>
3418090e:	f1be 0f00 	cmp.w	lr, #0
34180912:	f000 80d2 	beq.w	34180aba <__udivmoddi4+0x2fa>
34180916:	4610      	mov	r0, r2
34180918:	1be4      	subs	r4, r4, r7
3418091a:	ea40 400c 	orr.w	r0, r0, ip, lsl #16
3418091e:	e799      	b.n	34180854 <__udivmoddi4+0x94>
34180920:	f1c1 0520 	rsb	r5, r1, #32
34180924:	408b      	lsls	r3, r1
34180926:	fa0c f401 	lsl.w	r4, ip, r1
3418092a:	fa00 f901 	lsl.w	r9, r0, r1
3418092e:	fa22 f705 	lsr.w	r7, r2, r5
34180932:	fa2c fc05 	lsr.w	ip, ip, r5
34180936:	408a      	lsls	r2, r1
34180938:	431f      	orrs	r7, r3
3418093a:	fa20 f305 	lsr.w	r3, r0, r5
3418093e:	0c38      	lsrs	r0, r7, #16
34180940:	4323      	orrs	r3, r4
34180942:	fa1f fe87 	uxth.w	lr, r7
34180946:	0c1c      	lsrs	r4, r3, #16
34180948:	fbbc f8f0 	udiv	r8, ip, r0
3418094c:	fb00 cc18 	mls	ip, r0, r8, ip
34180950:	ea44 440c 	orr.w	r4, r4, ip, lsl #16
34180954:	fb08 fc0e 	mul.w	ip, r8, lr
34180958:	45a4      	cmp	ip, r4
3418095a:	d90e      	bls.n	3418097a <__udivmoddi4+0x1ba>
3418095c:	193c      	adds	r4, r7, r4
3418095e:	f108 3aff 	add.w	sl, r8, #4294967295	@ 0xffffffff
34180962:	bf2c      	ite	cs
34180964:	f04f 0b01 	movcs.w	fp, #1
34180968:	f04f 0b00 	movcc.w	fp, #0
3418096c:	45a4      	cmp	ip, r4
3418096e:	d903      	bls.n	34180978 <__udivmoddi4+0x1b8>
34180970:	f1bb 0f00 	cmp.w	fp, #0
34180974:	f000 80b8 	beq.w	34180ae8 <__udivmoddi4+0x328>
34180978:	46d0      	mov	r8, sl
3418097a:	eba4 040c 	sub.w	r4, r4, ip
3418097e:	fa1f fc83 	uxth.w	ip, r3
34180982:	fbb4 f3f0 	udiv	r3, r4, r0
34180986:	fb00 4413 	mls	r4, r0, r3, r4
3418098a:	fb03 fe0e 	mul.w	lr, r3, lr
3418098e:	ea4c 4404 	orr.w	r4, ip, r4, lsl #16
34180992:	45a6      	cmp	lr, r4
34180994:	d90e      	bls.n	341809b4 <__udivmoddi4+0x1f4>
34180996:	193c      	adds	r4, r7, r4
34180998:	f103 30ff 	add.w	r0, r3, #4294967295	@ 0xffffffff
3418099c:	bf2c      	ite	cs
3418099e:	f04f 0c01 	movcs.w	ip, #1
341809a2:	f04f 0c00 	movcc.w	ip, #0
341809a6:	45a6      	cmp	lr, r4
341809a8:	d903      	bls.n	341809b2 <__udivmoddi4+0x1f2>
341809aa:	f1bc 0f00 	cmp.w	ip, #0
341809ae:	f000 809f 	beq.w	34180af0 <__udivmoddi4+0x330>
341809b2:	4603      	mov	r3, r0
341809b4:	ea43 4008 	orr.w	r0, r3, r8, lsl #16
341809b8:	eba4 040e 	sub.w	r4, r4, lr
341809bc:	fba0 ec02 	umull	lr, ip, r0, r2
341809c0:	4564      	cmp	r4, ip
341809c2:	4673      	mov	r3, lr
341809c4:	46e0      	mov	r8, ip
341809c6:	d302      	bcc.n	341809ce <__udivmoddi4+0x20e>
341809c8:	d107      	bne.n	341809da <__udivmoddi4+0x21a>
341809ca:	45f1      	cmp	r9, lr
341809cc:	d205      	bcs.n	341809da <__udivmoddi4+0x21a>
341809ce:	ebbe 0302 	subs.w	r3, lr, r2
341809d2:	eb6c 0c07 	sbc.w	ip, ip, r7
341809d6:	3801      	subs	r0, #1
341809d8:	46e0      	mov	r8, ip
341809da:	b15e      	cbz	r6, 341809f4 <__udivmoddi4+0x234>
341809dc:	ebb9 0203 	subs.w	r2, r9, r3
341809e0:	eb64 0408 	sbc.w	r4, r4, r8
341809e4:	fa04 f505 	lsl.w	r5, r4, r5
341809e8:	fa22 f301 	lsr.w	r3, r2, r1
341809ec:	40cc      	lsrs	r4, r1
341809ee:	431d      	orrs	r5, r3
341809f0:	e9c6 5400 	strd	r5, r4, [r6]
341809f4:	2100      	movs	r1, #0
341809f6:	e732      	b.n	3418085e <__udivmoddi4+0x9e>
341809f8:	0842      	lsrs	r2, r0, #1
341809fa:	462f      	mov	r7, r5
341809fc:	084b      	lsrs	r3, r1, #1
341809fe:	46ac      	mov	ip, r5
34180a00:	ea42 72c1 	orr.w	r2, r2, r1, lsl #31
34180a04:	46ae      	mov	lr, r5
34180a06:	07c4      	lsls	r4, r0, #31
34180a08:	0c11      	lsrs	r1, r2, #16
34180a0a:	b292      	uxth	r2, r2
34180a0c:	ea41 4103 	orr.w	r1, r1, r3, lsl #16
34180a10:	ea42 4201 	orr.w	r2, r2, r1, lsl #16
34180a14:	fbb1 f1f5 	udiv	r1, r1, r5
34180a18:	fbb3 f0f5 	udiv	r0, r3, r5
34180a1c:	231f      	movs	r3, #31
34180a1e:	eba2 020c 	sub.w	r2, r2, ip
34180a22:	ea41 4100 	orr.w	r1, r1, r0, lsl #16
34180a26:	e742      	b.n	341808ae <__udivmoddi4+0xee>
34180a28:	409d      	lsls	r5, r3
34180a2a:	f1c3 0220 	rsb	r2, r3, #32
34180a2e:	4099      	lsls	r1, r3
34180a30:	409c      	lsls	r4, r3
34180a32:	fa2c fc02 	lsr.w	ip, ip, r2
34180a36:	ea4f 4e15 	mov.w	lr, r5, lsr #16
34180a3a:	fa20 f202 	lsr.w	r2, r0, r2
34180a3e:	b2af      	uxth	r7, r5
34180a40:	fbbc f8fe 	udiv	r8, ip, lr
34180a44:	430a      	orrs	r2, r1
34180a46:	fb0e cc18 	mls	ip, lr, r8, ip
34180a4a:	0c11      	lsrs	r1, r2, #16
34180a4c:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34180a50:	fb08 fc07 	mul.w	ip, r8, r7
34180a54:	458c      	cmp	ip, r1
34180a56:	d950      	bls.n	34180afa <__udivmoddi4+0x33a>
34180a58:	1869      	adds	r1, r5, r1
34180a5a:	f108 30ff 	add.w	r0, r8, #4294967295	@ 0xffffffff
34180a5e:	bf2c      	ite	cs
34180a60:	f04f 0901 	movcs.w	r9, #1
34180a64:	f04f 0900 	movcc.w	r9, #0
34180a68:	458c      	cmp	ip, r1
34180a6a:	d902      	bls.n	34180a72 <__udivmoddi4+0x2b2>
34180a6c:	f1b9 0f00 	cmp.w	r9, #0
34180a70:	d030      	beq.n	34180ad4 <__udivmoddi4+0x314>
34180a72:	eba1 010c 	sub.w	r1, r1, ip
34180a76:	fbb1 f8fe 	udiv	r8, r1, lr
34180a7a:	fb08 fc07 	mul.w	ip, r8, r7
34180a7e:	fb0e 1118 	mls	r1, lr, r8, r1
34180a82:	b292      	uxth	r2, r2
34180a84:	ea42 4201 	orr.w	r2, r2, r1, lsl #16
34180a88:	4562      	cmp	r2, ip
34180a8a:	d234      	bcs.n	34180af6 <__udivmoddi4+0x336>
34180a8c:	18aa      	adds	r2, r5, r2
34180a8e:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
34180a92:	bf2c      	ite	cs
34180a94:	f04f 0901 	movcs.w	r9, #1
34180a98:	f04f 0900 	movcc.w	r9, #0
34180a9c:	4562      	cmp	r2, ip
34180a9e:	d2be      	bcs.n	34180a1e <__udivmoddi4+0x25e>
34180aa0:	f1b9 0f00 	cmp.w	r9, #0
34180aa4:	d1bb      	bne.n	34180a1e <__udivmoddi4+0x25e>
34180aa6:	f1a8 0102 	sub.w	r1, r8, #2
34180aaa:	442a      	add	r2, r5
34180aac:	e7b7      	b.n	34180a1e <__udivmoddi4+0x25e>
34180aae:	1a84      	subs	r4, r0, r2
34180ab0:	eb6c 0203 	sbc.w	r2, ip, r3
34180ab4:	2001      	movs	r0, #1
34180ab6:	4617      	mov	r7, r2
34180ab8:	e6e7      	b.n	3418088a <__udivmoddi4+0xca>
34180aba:	442c      	add	r4, r5
34180abc:	3802      	subs	r0, #2
34180abe:	e72b      	b.n	34180918 <__udivmoddi4+0x158>
34180ac0:	f1ac 0c02 	sub.w	ip, ip, #2
34180ac4:	442a      	add	r2, r5
34180ac6:	e70c      	b.n	341808e2 <__udivmoddi4+0x122>
34180ac8:	3902      	subs	r1, #2
34180aca:	442a      	add	r2, r5
34180acc:	e6a5      	b.n	3418081a <__udivmoddi4+0x5a>
34180ace:	442c      	add	r4, r5
34180ad0:	3802      	subs	r0, #2
34180ad2:	e6ba      	b.n	3418084a <__udivmoddi4+0x8a>
34180ad4:	eba5 0c0c 	sub.w	ip, r5, ip
34180ad8:	f1a8 0002 	sub.w	r0, r8, #2
34180adc:	4461      	add	r1, ip
34180ade:	fbb1 f8fe 	udiv	r8, r1, lr
34180ae2:	fb08 fc07 	mul.w	ip, r8, r7
34180ae6:	e7ca      	b.n	34180a7e <__udivmoddi4+0x2be>
34180ae8:	f1a8 0802 	sub.w	r8, r8, #2
34180aec:	443c      	add	r4, r7
34180aee:	e744      	b.n	3418097a <__udivmoddi4+0x1ba>
34180af0:	3b02      	subs	r3, #2
34180af2:	443c      	add	r4, r7
34180af4:	e75e      	b.n	341809b4 <__udivmoddi4+0x1f4>
34180af6:	4641      	mov	r1, r8
34180af8:	e791      	b.n	34180a1e <__udivmoddi4+0x25e>
34180afa:	eba1 010c 	sub.w	r1, r1, ip
34180afe:	4640      	mov	r0, r8
34180b00:	fbb1 f8fe 	udiv	r8, r1, lr
34180b04:	fb08 fc07 	mul.w	ip, r8, r7
34180b08:	e7b9      	b.n	34180a7e <__udivmoddi4+0x2be>
34180b0a:	bf00      	nop

34180b0c <__aeabi_idiv0>:
34180b0c:	4770      	bx	lr
34180b0e:	bf00      	nop

34180b10 <strlen>:
34180b10:	4603      	mov	r3, r0
34180b12:	f813 2b01 	ldrb.w	r2, [r3], #1
34180b16:	2a00      	cmp	r2, #0
34180b18:	d1fb      	bne.n	34180b12 <strlen+0x2>
34180b1a:	1a18      	subs	r0, r3, r0
34180b1c:	3801      	subs	r0, #1
34180b1e:	4770      	bx	lr

34180b20 <cmsis_bench_run_all>:
34180b20:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34180b24:	2400      	movs	r4, #0
34180b26:	ed2d 8b08 	vpush	{d8-d11}
34180b2a:	2532      	movs	r5, #50	@ 0x32
34180b2c:	f04f 38ff 	mov.w	r8, #4294967295	@ 0xffffffff
34180b30:	4626      	mov	r6, r4
34180b32:	49c3      	ldr	r1, [pc, #780]	@ (34180e40 <cmsis_bench_run_all+0x320>)
34180b34:	4fc3      	ldr	r7, [pc, #780]	@ (34180e44 <cmsis_bench_run_all+0x324>)
34180b36:	f8d1 30fc 	ldr.w	r3, [r1, #252]	@ 0xfc
34180b3a:	b08b      	sub	sp, #44	@ 0x2c
34180b3c:	f043 7380 	orr.w	r3, r3, #16777216	@ 0x1000000
34180b40:	f8c1 30fc 	str.w	r3, [r1, #252]	@ 0xfc
34180b44:	607c      	str	r4, [r7, #4]
34180b46:	683b      	ldr	r3, [r7, #0]
34180b48:	4abf      	ldr	r2, [pc, #764]	@ (34180e48 <cmsis_bench_run_all+0x328>)
34180b4a:	f043 0301 	orr.w	r3, r3, #1
34180b4e:	f8df 9320 	ldr.w	r9, [pc, #800]	@ 34180e70 <cmsis_bench_run_all+0x350>
34180b52:	4611      	mov	r1, r2
34180b54:	48bd      	ldr	r0, [pc, #756]	@ (34180e4c <cmsis_bench_run_all+0x32c>)
34180b56:	603b      	str	r3, [r7, #0]
34180b58:	f008 ff24 	bl	341899a4 <iprintf>
34180b5c:	f8d9 a010 	ldr.w	sl, [r9, #16]
34180b60:	47d0      	blx	sl
34180b62:	f3bf 8f4f 	dsb	sy
34180b66:	f3bf 8f6f 	isb	sy
34180b6a:	f8d9 3014 	ldr.w	r3, [r9, #20]
34180b6e:	f8d7 b004 	ldr.w	fp, [r7, #4]
34180b72:	4798      	blx	r3
34180b74:	f3bf 8f4f 	dsb	sy
34180b78:	f3bf 8f6f 	isb	sy
34180b7c:	687b      	ldr	r3, [r7, #4]
34180b7e:	eba3 030b 	sub.w	r3, r3, fp
34180b82:	191c      	adds	r4, r3, r4
34180b84:	f146 0600 	adc.w	r6, r6, #0
34180b88:	4598      	cmp	r8, r3
34180b8a:	bf28      	it	cs
34180b8c:	4698      	movcs	r8, r3
34180b8e:	3d01      	subs	r5, #1
34180b90:	d1e6      	bne.n	34180b60 <cmsis_bench_run_all+0x40>
34180b92:	4622      	mov	r2, r4
34180b94:	4633      	mov	r3, r6
34180b96:	ea52 531f 	lsrl	r2, r3, #20
34180b9a:	f3c4 0a13 	ubfx	sl, r4, #0, #20
34180b9e:	f3c2 0313 	ubfx	r3, r2, #0, #20
34180ba2:	f3c6 2e13 	ubfx	lr, r6, #8, #20
34180ba6:	4453      	add	r3, sl
34180ba8:	49a9      	ldr	r1, [pc, #676]	@ (34180e50 <cmsis_bench_run_all+0x330>)
34180baa:	4473      	add	r3, lr
34180bac:	eb03 7316 	add.w	r3, r3, r6, lsr #28
34180bb0:	fba1 2103 	umull	r2, r1, r1, r3
34180bb4:	08c9      	lsrs	r1, r1, #3
34180bb6:	eb01 0181 	add.w	r1, r1, r1, lsl #2
34180bba:	eb01 0181 	add.w	r1, r1, r1, lsl #2
34180bbe:	1a5b      	subs	r3, r3, r1
34180bc0:	f8df c29c 	ldr.w	ip, [pc, #668]	@ 34180e60 <cmsis_bench_run_all+0x340>
34180bc4:	1ae3      	subs	r3, r4, r3
34180bc6:	fb0c f103 	mul.w	r1, ip, r3
34180bca:	48a2      	ldr	r0, [pc, #648]	@ (34180e54 <cmsis_bench_run_all+0x334>)
34180bcc:	f166 0600 	sbc.w	r6, r6, #0
34180bd0:	fb00 1106 	mla	r1, r0, r6, r1
34180bd4:	fba3 4000 	umull	r4, r0, r3, r0
34180bd8:	4622      	mov	r2, r4
34180bda:	180b      	adds	r3, r1, r0
34180bdc:	ea52 035f 	lsrl	r2, r3, #1
34180be0:	ee07 2a90 	vmov	s15, r2
34180be4:	f8d9 7008 	ldr.w	r7, [r9, #8]
34180be8:	eeb8 aa67 	vcvt.f32.u32	s20, s15
34180bec:	9209      	str	r2, [sp, #36]	@ 0x24
34180bee:	2f00      	cmp	r7, #0
34180bf0:	f000 8118 	beq.w	34180e24 <cmsis_bench_run_all+0x304>
34180bf4:	f8df b26c 	ldr.w	fp, [pc, #620]	@ 34180e64 <cmsis_bench_run_all+0x344>
34180bf8:	46aa      	mov	sl, r5
34180bfa:	465e      	mov	r6, fp
34180bfc:	f8d9 4018 	ldr.w	r4, [r9, #24]
34180c00:	4650      	mov	r0, sl
34180c02:	47a0      	blx	r4
34180c04:	f10a 0a01 	add.w	sl, sl, #1
34180c08:	45ba      	cmp	sl, r7
34180c0a:	eca6 0a01 	vstmia	r6!, {s0}
34180c0e:	d1f7      	bne.n	34180c00 <cmsis_bench_run_all+0xe0>
34180c10:	ed9f 9b89 	vldr	d9, [pc, #548]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180c14:	f04f 0a00 	mov.w	sl, #0
34180c18:	eeb0 8b49 	vmov.f64	d8, d9
34180c1c:	4650      	mov	r0, sl
34180c1e:	47a0      	blx	r4
34180c20:	ecbb 6a01 	vldmia	fp!, {s12}
34180c24:	eeb7 7ac0 	vcvt.f64.f32	d7, s0
34180c28:	eeb7 6ac6 	vcvt.f64.f32	d6, s12
34180c2c:	ee37 7b46 	vsub.f64	d7, d7, d6
34180c30:	eeb0 6bc7 	vabs.f64	d6, d7
34180c34:	eeb4 9bc6 	vcmpe.f64	d9, d6
34180c38:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180c3c:	eeb5 7b40 	vcmp.f64	d7, #0.0
34180c40:	fe29 9b06 	vselge.f64	d9, d9, d6
34180c44:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180c48:	f10a 0a01 	add.w	sl, sl, #1
34180c4c:	bf18      	it	ne
34180c4e:	3501      	addne	r5, #1
34180c50:	45ba      	cmp	sl, r7
34180c52:	eea7 8b07 	vfma.f64	d8, d7, d7
34180c56:	d3e1      	bcc.n	34180c1c <cmsis_bench_run_all+0xfc>
34180c58:	ee07 7a90 	vmov	s15, r7
34180c5c:	eeb8 bbe7 	vcvt.f64.s32	d11, s15
34180c60:	e9d9 1200 	ldrd	r1, r2, [r9]
34180c64:	ee8a 7a0a 	vdiv.f32	s14, s20, s20
34180c68:	eeb7 7ac7 	vcvt.f64.f32	d7, s14
34180c6c:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34180c6e:	ed8d 7b02 	vstr	d7, [sp, #8]
34180c72:	4879      	ldr	r0, [pc, #484]	@ (34180e58 <cmsis_bench_run_all+0x338>)
34180c74:	f8cd 8000 	str.w	r8, [sp]
34180c78:	f008 fe94 	bl	341899a4 <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f008 fe86 	bl	341899a4 <iprintf>
34180c98:	f8df b1d8 	ldr.w	fp, [pc, #472]	@ 34180e74 <cmsis_bench_run_all+0x354>
34180c9c:	f8df 91b4 	ldr.w	r9, [pc, #436]	@ 34180e54 <cmsis_bench_run_all+0x334>
34180ca0:	2400      	movs	r4, #0
34180ca2:	2532      	movs	r5, #50	@ 0x32
34180ca4:	f04f 36ff 	mov.w	r6, #4294967295	@ 0xffffffff
34180ca8:	4627      	mov	r7, r4
34180caa:	f85b 8f04 	ldr.w	r8, [fp, #4]!
34180cae:	f8df a194 	ldr.w	sl, [pc, #404]	@ 34180e44 <cmsis_bench_run_all+0x324>
34180cb2:	f8cd b024 	str.w	fp, [sp, #36]	@ 0x24
34180cb6:	f8d8 3010 	ldr.w	r3, [r8, #16]
34180cba:	4798      	blx	r3
34180cbc:	f3bf 8f4f 	dsb	sy
34180cc0:	f3bf 8f6f 	isb	sy
34180cc4:	f8d8 3014 	ldr.w	r3, [r8, #20]
34180cc8:	f8da b004 	ldr.w	fp, [sl, #4]
34180ccc:	4798      	blx	r3
34180cce:	f3bf 8f4f 	dsb	sy
34180cd2:	f3bf 8f6f 	isb	sy
34180cd6:	f8da 3004 	ldr.w	r3, [sl, #4]
34180cda:	eba3 030b 	sub.w	r3, r3, fp
34180cde:	191c      	adds	r4, r3, r4
34180ce0:	f147 0700 	adc.w	r7, r7, #0
34180ce4:	429e      	cmp	r6, r3
34180ce6:	bf28      	it	cs
34180ce8:	461e      	movcs	r6, r3
34180cea:	3d01      	subs	r5, #1
34180cec:	d1e3      	bne.n	34180cb6 <cmsis_bench_run_all+0x196>
34180cee:	f8d8 2008 	ldr.w	r2, [r8, #8]
34180cf2:	9404      	str	r4, [sp, #16]
34180cf4:	9705      	str	r7, [sp, #20]
34180cf6:	f8dd b024 	ldr.w	fp, [sp, #36]	@ 0x24
34180cfa:	9209      	str	r2, [sp, #36]	@ 0x24
34180cfc:	e9dd 2304 	ldrd	r2, r3, [sp, #16]
34180d00:	ea52 531f 	lsrl	r2, r3, #20
34180d04:	f3c4 0113 	ubfx	r1, r4, #0, #20
34180d08:	f3c2 0c13 	ubfx	ip, r2, #0, #20
34180d0c:	f3c7 2013 	ubfx	r0, r7, #8, #20
34180d10:	4461      	add	r1, ip
34180d12:	e9cd 2304 	strd	r2, r3, [sp, #16]
34180d16:	4401      	add	r1, r0
34180d18:	4b4d      	ldr	r3, [pc, #308]	@ (34180e50 <cmsis_bench_run_all+0x330>)
34180d1a:	eb01 7117 	add.w	r1, r1, r7, lsr #28
34180d1e:	fba3 c001 	umull	ip, r0, r3, r1
34180d22:	08c0      	lsrs	r0, r0, #3
34180d24:	eb00 0080 	add.w	r0, r0, r0, lsl #2
34180d28:	eb00 0080 	add.w	r0, r0, r0, lsl #2
34180d2c:	1a09      	subs	r1, r1, r0
34180d2e:	484c      	ldr	r0, [pc, #304]	@ (34180e60 <cmsis_bench_run_all+0x340>)
34180d30:	1a61      	subs	r1, r4, r1
34180d32:	fb00 f001 	mul.w	r0, r0, r1
34180d36:	f167 0300 	sbc.w	r3, r7, #0
34180d3a:	fb09 0303 	mla	r3, r9, r3, r0
34180d3e:	fba1 1009 	umull	r1, r0, r1, r9
34180d42:	4403      	add	r3, r0
34180d44:	9106      	str	r1, [sp, #24]
34180d46:	9307      	str	r3, [sp, #28]
34180d48:	e9dd 2306 	ldrd	r2, r3, [sp, #24]
34180d4c:	ea52 035f 	lsrl	r2, r3, #1
34180d50:	e9cd 2306 	strd	r2, r3, [sp, #24]
34180d54:	4613      	mov	r3, r2
34180d56:	9a09      	ldr	r2, [sp, #36]	@ 0x24
34180d58:	2a00      	cmp	r2, #0
34180d5a:	d05c      	beq.n	34180e16 <cmsis_bench_run_all+0x2f6>
34180d5c:	ed9f 9b36 	vldr	d9, [pc, #216]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180d60:	462c      	mov	r4, r5
34180d62:	eeb0 8b49 	vmov.f64	d8, d9
34180d66:	469a      	mov	sl, r3
34180d68:	4f3e      	ldr	r7, [pc, #248]	@ (34180e64 <cmsis_bench_run_all+0x344>)
34180d6a:	4620      	mov	r0, r4
34180d6c:	f8d8 3018 	ldr.w	r3, [r8, #24]
34180d70:	4798      	blx	r3
34180d72:	ecb7 7a01 	vldmia	r7!, {s14}
34180d76:	eeb7 0ac0 	vcvt.f64.f32	d0, s0
34180d7a:	eeb7 7ac7 	vcvt.f64.f32	d7, s14
34180d7e:	ee30 0b47 	vsub.f64	d0, d0, d7
34180d82:	eeb0 7bc0 	vabs.f64	d7, d0
34180d86:	eeb4 9bc7 	vcmpe.f64	d9, d7
34180d8a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180d8e:	eeb5 0b40 	vcmp.f64	d0, #0.0
34180d92:	fe29 9b07 	vselge.f64	d9, d9, d7
34180d96:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34180d9a:	f8d8 2008 	ldr.w	r2, [r8, #8]
34180d9e:	f104 0401 	add.w	r4, r4, #1
34180da2:	bf18      	it	ne
34180da4:	3501      	addne	r5, #1
34180da6:	4294      	cmp	r4, r2
34180da8:	eea0 8b00 	vfma.f64	d8, d0, d0
34180dac:	d3dd      	bcc.n	34180d6a <cmsis_bench_run_all+0x24a>
34180dae:	ee07 2a90 	vmov	s15, r2
34180db2:	4653      	mov	r3, sl
34180db4:	eeb8 bbe7 	vcvt.f64.s32	d11, s15
34180db8:	e9d8 1200 	ldrd	r1, r2, [r8]
34180dbc:	ee07 3a90 	vmov	s15, r3
34180dc0:	eef8 7a67 	vcvt.f32.u32	s15, s15
34180dc4:	ee8a 7a27 	vdiv.f32	s14, s20, s15
34180dc8:	eeb7 7ac7 	vcvt.f64.f32	d7, s14
34180dcc:	4822      	ldr	r0, [pc, #136]	@ (34180e58 <cmsis_bench_run_all+0x338>)
34180dce:	ed8d 7b02 	vstr	d7, [sp, #8]
34180dd2:	9600      	str	r6, [sp, #0]
34180dd4:	f008 fde6 	bl	341899a4 <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f008 fddf 	bl	341899a4 <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f008 fdd2 	bl	341899a4 <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f008 fdc8 	bl	341899a4 <iprintf>
34180e14:	e7e7      	b.n	34180de6 <cmsis_bench_run_all+0x2c6>
34180e16:	ed9f bb08 	vldr	d11, [pc, #32]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180e1a:	eeb0 9b4b 	vmov.f64	d9, d11
34180e1e:	eeb0 8b4b 	vmov.f64	d8, d11
34180e22:	e7c9      	b.n	34180db8 <cmsis_bench_run_all+0x298>
34180e24:	ed9f bb04 	vldr	d11, [pc, #16]	@ 34180e38 <cmsis_bench_run_all+0x318>
34180e28:	eeb0 9b4b 	vmov.f64	d9, d11
34180e2c:	eeb0 8b4b 	vmov.f64	d8, d11
34180e30:	e716      	b.n	34180c60 <cmsis_bench_run_all+0x140>
34180e32:	bf00      	nop
34180e34:	f3af 8000 	nop.w
	...
34180e40:	e000ed00 	.word	0xe000ed00
34180e44:	e0001000 	.word	0xe0001000
34180e48:	3418b8c0 	.word	0x3418b8c0
34180e4c:	3418b8c8 	.word	0x3418b8c8
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418b924 	.word	0x3418b924
34180e5c:	3418b940 	.word	0x3418b940
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341c0200 	.word	0x341c0200
34180e68:	3418b938 	.word	0x3418b938
34180e6c:	3418b9dc 	.word	0x3418b9dc
34180e70:	3418f440 	.word	0x3418f440
34180e74:	3418b9d0 	.word	0x3418b9d0

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f006 fbb2 	bl	341875f0 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341c3e00 	.word	0x341c3e00

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f006 fffa 	bl	34187e94 <BSP_LED_On>
34180ea0:	e7fe      	b.n	34180ea0 <Error_Handler+0x8>
34180ea2:	bf00      	nop
34180ea4:	0000      	movs	r0, r0
	...

34180ea8 <SystemClock_Config>:
34180ea8:	b530      	push	{r4, r5, lr}
34180eaa:	b0b7      	sub	sp, #220	@ 0xdc
34180eac:	2298      	movs	r2, #152	@ 0x98
34180eae:	2100      	movs	r1, #0
34180eb0:	a810      	add	r0, sp, #64	@ 0x40
34180eb2:	f008 febd 	bl	34189c30 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f008 feb8 	bl	34189c30 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f000 fe25 	bl	34181b10 <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f000 fe3b 	bl	34181b44 <HAL_PWREx_ControlVoltageScaling>
34180ece:	4603      	mov	r3, r0
34180ed0:	2800      	cmp	r0, #0
34180ed2:	d154      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ed4:	2102      	movs	r1, #2
34180ed6:	2208      	movs	r2, #8
34180ed8:	a810      	add	r0, sp, #64	@ 0x40
34180eda:	e9cd 3314 	strd	r3, r3, [sp, #80]	@ 0x50
34180ede:	931a      	str	r3, [sp, #104]	@ 0x68
34180ee0:	9321      	str	r3, [sp, #132]	@ 0x84
34180ee2:	9328      	str	r3, [sp, #160]	@ 0xa0
34180ee4:	932f      	str	r3, [sp, #188]	@ 0xbc
34180ee6:	9110      	str	r1, [sp, #64]	@ 0x40
34180ee8:	9213      	str	r2, [sp, #76]	@ 0x4c
34180eea:	f000 ff89 	bl	34181e00 <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f001 fe54 	bl	34182ba0 <HAL_RCC_GetClockConfig>
34180ef8:	9b01      	ldr	r3, [sp, #4]
34180efa:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
34180efe:	d033      	beq.n	34180f68 <SystemClock_Config+0xc0>
34180f00:	9b02      	ldr	r3, [sp, #8]
34180f02:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
34180f06:	d02f      	beq.n	34180f68 <SystemClock_Config+0xc0>
34180f08:	ed9f 6b1f 	vldr	d6, [pc, #124]	@ 34180f88 <SystemClock_Config+0xe0>
34180f0c:	ed9f 7b20 	vldr	d7, [pc, #128]	@ 34180f90 <SystemClock_Config+0xe8>
34180f10:	2300      	movs	r3, #0
34180f12:	ed8d 7f1a 	vstrw.32	q3, [sp, #104]
34180f16:	ed9f 6b20 	vldr	d6, [pc, #128]	@ 34180f98 <SystemClock_Config+0xf0>
34180f1a:	ed9f 7b21 	vldr	d7, [pc, #132]	@ 34180fa0 <SystemClock_Config+0xf8>
34180f1e:	a810      	add	r0, sp, #64	@ 0x40
34180f20:	ed8d 7f1e 	vstrw.32	q3, [sp, #120]
34180f24:	9310      	str	r3, [sp, #64]	@ 0x40
34180f26:	9328      	str	r3, [sp, #160]	@ 0xa0
34180f28:	932f      	str	r3, [sp, #188]	@ 0xbc
34180f2a:	f000 ff69 	bl	34181e00 <HAL_RCC_OscConfig>
34180f2e:	bb30      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f30:	ed9f 6b1d 	vldr	d6, [pc, #116]	@ 34180fa8 <SystemClock_Config+0x100>
34180f34:	ed9f 7b1e 	vldr	d7, [pc, #120]	@ 34180fb0 <SystemClock_Config+0x108>
34180f38:	ed8d 7f00 	vstrw.32	q3, [sp, #0]
34180f3c:	ef80 6050 	vmov.i32	q3, #0	@ 0x00000000
34180f40:	ed8d 7f04 	vstrw.32	q3, [sp, #16]
34180f44:	ed9f 6b1c 	vldr	d6, [pc, #112]	@ 34180fb8 <SystemClock_Config+0x110>
34180f48:	ed9f 7b1d 	vldr	d7, [pc, #116]	@ 34180fc0 <SystemClock_Config+0x118>
34180f4c:	ed8d 7f08 	vstrw.32	q3, [sp, #32]
34180f50:	ed9f 6b1d 	vldr	d6, [pc, #116]	@ 34180fc8 <SystemClock_Config+0x120>
34180f54:	ed9f 7b1e 	vldr	d7, [pc, #120]	@ 34180fd0 <SystemClock_Config+0x128>
34180f58:	4668      	mov	r0, sp
34180f5a:	ed8d 7f0c 	vstrw.32	q3, [sp, #48]
34180f5e:	f001 fc57 	bl	34182810 <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f001 fc4b 	bl	34182810 <HAL_RCC_ClockConfig>
34180f7a:	2800      	cmp	r0, #0
34180f7c:	d0c4      	beq.n	34180f08 <SystemClock_Config+0x60>
34180f7e:	f7ff ff8b 	bl	34180e98 <Error_Handler>
34180f82:	bf00      	nop
34180f84:	f3af 8000 	nop.w
34180f88:	00000002 	.word	0x00000002
34180f8c:	00000000 	.word	0x00000000
34180f90:	00000004 	.word	0x00000004
34180f94:	00000000 	.word	0x00000000
34180f98:	0000004b 	.word	0x0000004b
34180f9c:	00000001 	.word	0x00000001
34180fa0:	00000001 	.word	0x00000001
34180fa4:	00000000 	.word	0x00000000
34180fa8:	0000007f 	.word	0x0000007f
34180fac:	00030000 	.word	0x00030000
34180fb0:	03000000 	.word	0x03000000
34180fb4:	00200000 	.word	0x00200000
34180fb8:	00000000 	.word	0x00000000
34180fbc:	00000002 	.word	0x00000002
34180fc0:	00000000 	.word	0x00000000
34180fc4:	00000003 	.word	0x00000003
34180fc8:	00000000 	.word	0x00000000
34180fcc:	00000004 	.word	0x00000004
34180fd0:	00000000 	.word	0x00000000
34180fd4:	00000003 	.word	0x00000003

34180fd8 <main>:
34180fd8:	b500      	push	{lr}
34180fda:	4a5f      	ldr	r2, [pc, #380]	@ (34181158 <main+0x180>)
34180fdc:	b089      	sub	sp, #36	@ 0x24
34180fde:	6953      	ldr	r3, [r2, #20]
34180fe0:	f413 3300 	ands.w	r3, r3, #131072	@ 0x20000
34180fe4:	d111      	bne.n	3418100a <main+0x32>
34180fe6:	f3bf 8f4f 	dsb	sy
34180fea:	f3bf 8f6f 	isb	sy
34180fee:	f8c2 3250 	str.w	r3, [r2, #592]	@ 0x250
34180ff2:	f3bf 8f4f 	dsb	sy
34180ff6:	f3bf 8f6f 	isb	sy
34180ffa:	6953      	ldr	r3, [r2, #20]
34180ffc:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181000:	6153      	str	r3, [r2, #20]
34181002:	f3bf 8f4f 	dsb	sy
34181006:	f3bf 8f6f 	isb	sy
3418100a:	4853      	ldr	r0, [pc, #332]	@ (34181158 <main+0x180>)
3418100c:	6943      	ldr	r3, [r0, #20]
3418100e:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
34181012:	d12a      	bne.n	3418106a <main+0x92>
34181014:	f8c0 3084 	str.w	r3, [r0, #132]	@ 0x84
34181018:	f3bf 8f4f 	dsb	sy
3418101c:	f643 75e0 	movw	r5, #16352	@ 0x3fe0
34181020:	f8d0 4080 	ldr.w	r4, [r0, #128]	@ 0x80
34181024:	f3c4 3c4e 	ubfx	ip, r4, #13, #15
34181028:	ea4f 1c4c 	mov.w	ip, ip, lsl #5
3418102c:	f3c4 04c9 	ubfx	r4, r4, #3, #10
34181030:	f104 0e01 	add.w	lr, r4, #1
34181034:	4623      	mov	r3, r4
34181036:	f04e e001 	dls	lr, lr
3418103a:	ea0c 0105 	and.w	r1, ip, r5
3418103e:	ea41 7283 	orr.w	r2, r1, r3, lsl #30
34181042:	f8c0 2260 	str.w	r2, [r0, #608]	@ 0x260
34181046:	3b01      	subs	r3, #1
34181048:	f00f c807 	le	lr, 3418103e <main+0x66>
3418104c:	f1ac 0c20 	sub.w	ip, ip, #32
34181050:	f11c 0f20 	cmn.w	ip, #32
34181054:	d1ec      	bne.n	34181030 <main+0x58>
34181056:	f3bf 8f4f 	dsb	sy
3418105a:	6943      	ldr	r3, [r0, #20]
3418105c:	f443 3380 	orr.w	r3, r3, #65536	@ 0x10000
34181060:	6143      	str	r3, [r0, #20]
34181062:	f3bf 8f4f 	dsb	sy
34181066:	f3bf 8f6f 	isb	sy
3418106a:	2400      	movs	r4, #0
3418106c:	f000 fac6 	bl	341815fc <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f006 fedb 	bl	34187e30 <BSP_LED_Init>
3418107a:	2210      	movs	r2, #16
3418107c:	e9cd 4402 	strd	r4, r4, [sp, #8]
34181080:	e9cd 4404 	strd	r4, r4, [sp, #16]
34181084:	4b35      	ldr	r3, [pc, #212]	@ (3418115c <main+0x184>)
34181086:	9406      	str	r4, [sp, #24]
34181088:	f8c3 2a5c 	str.w	r2, [r3, #2652]	@ 0xa5c
3418108c:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
34181090:	4622      	mov	r2, r4
34181092:	f44f 6100 	mov.w	r1, #2048	@ 0x800
34181096:	4832      	ldr	r0, [pc, #200]	@ (34181160 <main+0x188>)
34181098:	9301      	str	r3, [sp, #4]
3418109a:	9b01      	ldr	r3, [sp, #4]
3418109c:	f000 fd32 	bl	34181b04 <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f000 fb2d 	bl	34181710 <HAL_GPIO_Init>
341810b6:	4b2b      	ldr	r3, [pc, #172]	@ (34181164 <main+0x18c>)
341810b8:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34181138 <main+0x160>
341810bc:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34181140 <main+0x168>
341810c0:	461d      	mov	r5, r3
341810c2:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181148 <main+0x170>
341810c6:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181150 <main+0x178>
341810ca:	4927      	ldr	r1, [pc, #156]	@ (34181168 <main+0x190>)
341810cc:	4618      	mov	r0, r3
341810ce:	e9c3 4409 	strd	r4, r4, [r3, #36]	@ 0x24
341810d2:	f843 1b04 	str.w	r1, [r3], #4
341810d6:	ed83 5f00 	vstrw.32	q2, [r3, #0]
341810da:	ed85 7f05 	vstrw.32	q3, [r5, #20]
341810de:	f006 fc9f 	bl	34187a20 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f006 fe1a 	bl	34187d20 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f006 fe59 	bl	34187da8 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f006 fdf3 	bl	34187ce4 <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f008 fcb7 	bl	34189a74 <puts>
34181106:	f001 fb33 	bl	34182770 <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f008 fc49 	bl	341899a4 <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f008 fcac 	bl	34189a74 <puts>
3418111c:	e7fe      	b.n	3418111c <main+0x144>
3418111e:	f7ff febb 	bl	34180e98 <Error_Handler>
34181122:	bf00      	nop
34181124:	f3af 8000 	nop.w
34181128:	00000800 	.word	0x00000800
3418112c:	00000001 	.word	0x00000001
	...
34181138:	0001c200 	.word	0x0001c200
	...
34181144:	00000600 	.word	0x00000600
34181148:	0000000c 	.word	0x0000000c
	...
34181158:	e000ed00 	.word	0xe000ed00
3418115c:	56028000 	.word	0x56028000
34181160:	56021000 	.word	0x56021000
34181164:	341c3e00 	.word	0x341c3e00
34181168:	52001000 	.word	0x52001000
3418116c:	3418b950 	.word	0x3418b950
34181170:	3418b95c 	.word	0x3418b95c
34181174:	3418b974 	.word	0x3418b974

34181178 <out>:
34181178:	4b03      	ldr	r3, [pc, #12]	@ (34181188 <out+0x10>)
3418117a:	eb03 0340 	add.w	r3, r3, r0, lsl #1
3418117e:	ed93 0900 	vldr.16	s0, [r3]
34181182:	eeb2 0a40 	vcvtb.f32.f16	s0, s0
34181186:	4770      	bx	lr
34181188:	341c5ac0 	.word	0x341c5ac0

3418118c <dot_product_f16_mve>:
3418118c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34181190:	f240 0300 	movw	r3, #0
34181194:	ed2d 8b10 	vpush	{d8-d15}
34181198:	ed91 5e90 	vldrh.u16	q2, [r1, #32]
3418119c:	ed90 3e98 	vldrh.u16	q1, [r0, #48]
341811a0:	ed90 9ea0 	vldrh.u16	q4, [r0, #64]
341811a4:	eea6 3b30 	vdup.16	q3, r3
341811a8:	4603      	mov	r3, r0
341811aa:	b098      	sub	sp, #96	@ 0x60
341811ac:	ed8d 5e88 	vstrh.16	q2, [sp, #16]
341811b0:	ed8d 3e90 	vstrh.16	q1, [sp, #32]
341811b4:	ecb3 de88 	vldrh.u16	q6, [r3], #16
341811b8:	edd1 2938 	vldr.16	s5, [r1, #112]	@ 0x70
341811bc:	ed91 1e98 	vldrh.u16	q0, [r1, #48]
341811c0:	ed90 be90 	vldrh.u16	q5, [r0, #32]
341811c4:	edd1 3939 	vldr.16	s7, [r1, #114]	@ 0x72
341811c8:	edd1 493a 	vldr.16	s9, [r1, #116]	@ 0x74
341811cc:	edd1 593b 	vldr.16	s11, [r1, #118]	@ 0x76
341811d0:	ed8d 9ea0 	vstrh.16	q4, [sp, #64]
341811d4:	f101 0450 	add.w	r4, r1, #80	@ 0x50
341811d8:	ed91 9ea0 	vldrh.u16	q4, [r1, #64]
341811dc:	f101 0c60 	add.w	ip, r1, #96	@ 0x60
341811e0:	ecb1 fe88 	vldrh.u16	q7, [r1], #16
341811e4:	ed8d be80 	vstrh.16	q5, [sp, #0]
341811e8:	ef1c 6c5e 	vfma.f16	q3, q6, q7
341811ec:	ed93 be80 	vldrh.u16	q5, [r3, #0]
341811f0:	ed91 de80 	vldrh.u16	q6, [r1, #0]
341811f4:	ef1a 6c5c 	vfma.f16	q3, q5, q6
341811f8:	ed9d be80 	vldrh.u16	q5, [sp, #0]
341811fc:	ed9d de88 	vldrh.u16	q6, [sp, #16]
34181200:	ed8d 1e98 	vstrh.16	q0, [sp, #48]
34181204:	ed90 2938 	vldr.16	s4, [r0, #112]	@ 0x70
34181208:	ed90 1ea8 	vldrh.u16	q0, [r0, #80]
3418120c:	ed90 3939 	vldr.16	s6, [r0, #114]	@ 0x72
34181210:	ed90 493a 	vldr.16	s8, [r0, #116]	@ 0x74
34181214:	ed90 593b 	vldr.16	s10, [r0, #118]	@ 0x76
34181218:	ef1a 6c5c 	vfma.f16	q3, q5, q6
3418121c:	ed9d be90 	vldrh.u16	q5, [sp, #32]
34181220:	ed9d de98 	vldrh.u16	q6, [sp, #48]
34181224:	ef1a 6c5c 	vfma.f16	q3, q5, q6
34181228:	ed9d bea0 	vldrh.u16	q5, [sp, #64]
3418122c:	ef1a 6c58 	vfma.f16	q3, q5, q4
34181230:	ed94 9e80 	vldrh.u16	q4, [r4, #0]
34181234:	f100 0e60 	add.w	lr, r0, #96	@ 0x60
34181238:	ef10 6c58 	vfma.f16	q3, q0, q4
3418123c:	ed9e 1e80 	vldrh.u16	q0, [lr, #0]
34181240:	ed9c 9e80 	vldrh.u16	q4, [ip, #0]
34181244:	ef10 6c58 	vfma.f16	q3, q0, q4
34181248:	ed8d 7ea8 	vstrh.16	q3, [sp, #80]
3418124c:	eddd 7928 	vldr.16	s15, [sp, #80]	@ 0x50
34181250:	eee2 7922 	vfma.f16	s15, s4, s5
34181254:	eee3 7923 	vfma.f16	s15, s6, s7
34181258:	eee4 7924 	vfma.f16	s15, s8, s9
3418125c:	eddd 1929 	vldr.16	s3, [sp, #82]	@ 0x52
34181260:	eee5 7925 	vfma.f16	s15, s10, s11
34181264:	ed9d 292a 	vldr.16	s4, [sp, #84]	@ 0x54
34181268:	ee77 79a1 	vadd.f16	s15, s15, s3
3418126c:	eddd 292b 	vldr.16	s5, [sp, #86]	@ 0x56
34181270:	ee77 7982 	vadd.f16	s15, s15, s4
34181274:	ed9d 692c 	vldr.16	s12, [sp, #88]	@ 0x58
34181278:	ee77 79a2 	vadd.f16	s15, s15, s5
3418127c:	eddd 692d 	vldr.16	s13, [sp, #90]	@ 0x5a
34181280:	ee77 7986 	vadd.f16	s15, s15, s12
34181284:	ed9d 792e 	vldr.16	s14, [sp, #92]	@ 0x5c
34181288:	ee77 79a6 	vadd.f16	s15, s15, s13
3418128c:	ed9d 092f 	vldr.16	s0, [sp, #94]	@ 0x5e
34181290:	ee77 7987 	vadd.f16	s15, s15, s14
34181294:	ee37 0980 	vadd.f16	s0, s15, s0
34181298:	f100 0740 	add.w	r7, r0, #64	@ 0x40
3418129c:	f100 0550 	add.w	r5, r0, #80	@ 0x50
341812a0:	b018      	add	sp, #96	@ 0x60
341812a2:	ecbd 8b10 	vpop	{d8-d15}
341812a6:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
341812aa:	bf00      	nop

341812ac <run_cmsis>:
341812ac:	b510      	push	{r4, lr}
341812ae:	4b0d      	ldr	r3, [pc, #52]	@ (341812e4 <run_cmsis+0x38>)
341812b0:	b086      	sub	sp, #24
341812b2:	f10d 0e08 	add.w	lr, sp, #8
341812b6:	e893 0003 	ldmia.w	r3, {r0, r1}
341812ba:	aa04      	add	r2, sp, #16
341812bc:	f103 0408 	add.w	r4, r3, #8
341812c0:	3310      	adds	r3, #16
341812c2:	e9cd 0100 	strd	r0, r1, [sp]
341812c6:	e894 0003 	ldmia.w	r4, {r0, r1}
341812ca:	e88e 0003 	stmia.w	lr, {r0, r1}
341812ce:	e893 0003 	ldmia.w	r3, {r0, r1}
341812d2:	e882 0003 	stmia.w	r2, {r0, r1}
341812d6:	4671      	mov	r1, lr
341812d8:	4668      	mov	r0, sp
341812da:	f007 f981 	bl	341885e0 <arm_mat_mult_f16>
341812de:	b006      	add	sp, #24
341812e0:	bd10      	pop	{r4, pc}
341812e2:	bf00      	nop
341812e4:	3418b890 	.word	0x3418b890

341812e8 <tl_transpose_b_f16>:
341812e8:	f04f 0c00 	mov.w	ip, #0
341812ec:	b510      	push	{r4, lr}
341812ee:	f04f 0e3c 	mov.w	lr, #60	@ 0x3c
341812f2:	4602      	mov	r2, r0
341812f4:	2300      	movs	r3, #0
341812f6:	f04e e001 	dls	lr, lr
341812fa:	4614      	mov	r4, r2
341812fc:	edd4 7900 	vldr.16	s15, [r4]
34181300:	eb01 0443 	add.w	r4, r1, r3, lsl #1
34181304:	edc4 7900 	vstr.16	s15, [r4]
34181308:	3202      	adds	r2, #2
3418130a:	333c      	adds	r3, #60	@ 0x3c
3418130c:	f00f c80b 	le	lr, 341812fa <tl_transpose_b_f16+0x12>
34181310:	f10c 0c01 	add.w	ip, ip, #1
34181314:	f1bc 0f3c 	cmp.w	ip, #60	@ 0x3c
34181318:	f100 0078 	add.w	r0, r0, #120	@ 0x78
3418131c:	f101 0102 	add.w	r1, r1, #2
34181320:	d1e5      	bne.n	341812ee <tl_transpose_b_f16+0x6>
34181322:	bd10      	pop	{r4, pc}

34181324 <prepare>:
34181324:	b500      	push	{lr}
34181326:	f44f 6e70 	mov.w	lr, #3840	@ 0xf00
3418132a:	f643 03e3 	movw	r3, #14563	@ 0x38e3
3418132e:	f04e e001 	dls	lr, lr
34181332:	ee07 3990 	vmov.f16	s15, r3
34181336:	4a14      	ldr	r2, [pc, #80]	@ (34181388 <prepare+0x64>)
34181338:	4b14      	ldr	r3, [pc, #80]	@ (3418138c <prepare+0x68>)
3418133a:	4619      	mov	r1, r3
3418133c:	3302      	adds	r3, #2
3418133e:	edc1 7900 	vstr.16	s15, [r1]
34181342:	f1be 0e01 	subs.w	lr, lr, #1
34181346:	d114      	bne.n	34181372 <prepare+0x4e>
34181348:	f44f 6e61 	mov.w	lr, #3600	@ 0xe10
3418134c:	eef5 790e 	vmov.f16	s15, #94	@ 0x3ef00000  0.4687500
34181350:	f04e e001 	dls	lr, lr
34181354:	4b0e      	ldr	r3, [pc, #56]	@ (34181390 <prepare+0x6c>)
34181356:	4a0f      	ldr	r2, [pc, #60]	@ (34181394 <prepare+0x70>)
34181358:	4619      	mov	r1, r3
3418135a:	3302      	adds	r3, #2
3418135c:	edc1 7900 	vstr.16	s15, [r1]
34181360:	f1be 0e01 	subs.w	lr, lr, #1
34181364:	d10a      	bne.n	3418137c <prepare+0x58>
34181366:	490c      	ldr	r1, [pc, #48]	@ (34181398 <prepare+0x74>)
34181368:	4809      	ldr	r0, [pc, #36]	@ (34181390 <prepare+0x6c>)
3418136a:	f85d eb04 	ldr.w	lr, [sp], #4
3418136e:	f7ff bfbb 	b.w	341812e8 <tl_transpose_b_f16>
34181372:	4611      	mov	r1, r2
34181374:	3202      	adds	r2, #2
34181376:	edd1 7900 	vldr.16	s15, [r1]
3418137a:	e7de      	b.n	3418133a <prepare+0x16>
3418137c:	4611      	mov	r1, r2
3418137e:	3202      	adds	r2, #2
34181380:	edd1 7900 	vldr.16	s15, [r1]
34181384:	e7e8      	b.n	34181358 <prepare+0x34>
34181386:	bf00      	nop
34181388:	3418d642 	.word	0x3418d642
3418138c:	341c94e0 	.word	0x341c94e0
34181390:	341c78c0 	.word	0x341c78c0
34181394:	3418ba22 	.word	0x3418ba22
34181398:	341c3ea0 	.word	0x341c3ea0

3418139c <tl_matmul_f16_mve>:
3418139c:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341813a0:	2700      	movs	r7, #0
341813a2:	4688      	mov	r8, r1
341813a4:	4691      	mov	r9, r2
341813a6:	f501 56e1 	add.w	r6, r1, #7200	@ 0x1c20
341813aa:	4644      	mov	r4, r8
341813ac:	eb09 0547 	add.w	r5, r9, r7, lsl #1
341813b0:	4621      	mov	r1, r4
341813b2:	223c      	movs	r2, #60	@ 0x3c
341813b4:	f7ff feea 	bl	3418118c <dot_product_f16_mve>
341813b8:	462b      	mov	r3, r5
341813ba:	3478      	adds	r4, #120	@ 0x78
341813bc:	42b4      	cmp	r4, r6
341813be:	ed83 0900 	vstr.16	s0, [r3]
341813c2:	f105 0502 	add.w	r5, r5, #2
341813c6:	d1f3      	bne.n	341813b0 <tl_matmul_f16_mve+0x14>
341813c8:	4417      	add	r7, r2
341813ca:	f5b7 6f70 	cmp.w	r7, #3840	@ 0xf00
341813ce:	f100 0078 	add.w	r0, r0, #120	@ 0x78
341813d2:	d1ea      	bne.n	341813aa <tl_matmul_f16_mve+0xe>
341813d4:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}

341813d8 <run_translib>:
341813d8:	4a02      	ldr	r2, [pc, #8]	@ (341813e4 <run_translib+0xc>)
341813da:	4903      	ldr	r1, [pc, #12]	@ (341813e8 <run_translib+0x10>)
341813dc:	4803      	ldr	r0, [pc, #12]	@ (341813ec <run_translib+0x14>)
341813de:	f7ff bfdd 	b.w	3418139c <tl_matmul_f16_mve>
341813e2:	bf00      	nop
341813e4:	341c5ac0 	.word	0x341c5ac0
341813e8:	341c3ea0 	.word	0x341c3ea0
341813ec:	341c94e0 	.word	0x341c94e0

341813f0 <prepare>:
341813f0:	b500      	push	{lr}
341813f2:	f44f 6e70 	mov.w	lr, #3840	@ 0xf00
341813f6:	f04e e001 	dls	lr, lr
341813fa:	4a0d      	ldr	r2, [pc, #52]	@ (34181430 <prepare+0x40>)
341813fc:	4b0d      	ldr	r3, [pc, #52]	@ (34181434 <prepare+0x44>)
341813fe:	490e      	ldr	r1, [pc, #56]	@ (34181438 <prepare+0x48>)
34181400:	f843 2b04 	str.w	r2, [r3], #4
34181404:	f1be 0e01 	subs.w	lr, lr, #1
34181408:	d10c      	bne.n	34181424 <prepare+0x34>
3418140a:	f44f 6e61 	mov.w	lr, #3600	@ 0xe10
3418140e:	f04e e001 	dls	lr, lr
34181412:	4a0a      	ldr	r2, [pc, #40]	@ (3418143c <prepare+0x4c>)
34181414:	4b0a      	ldr	r3, [pc, #40]	@ (34181440 <prepare+0x50>)
34181416:	490b      	ldr	r1, [pc, #44]	@ (34181444 <prepare+0x54>)
34181418:	f843 2b04 	str.w	r2, [r3], #4
3418141c:	f1be 0e01 	subs.w	lr, lr, #1
34181420:	d103      	bne.n	3418142a <prepare+0x3a>
34181422:	bd00      	pop	{pc}
34181424:	f851 2b04 	ldr.w	r2, [r1], #4
34181428:	e7ea      	b.n	34181400 <prepare+0x10>
3418142a:	f851 2b04 	ldr.w	r2, [r1], #4
3418142e:	e7f3      	b.n	34181418 <prepare+0x28>
34181430:	3f1c6000 	.word	0x3f1c6000
34181434:	341d2720 	.word	0x341d2720
34181438:	34192cc4 	.word	0x34192cc4
3418143c:	3ef00000 	.word	0x3ef00000
34181440:	341ceee0 	.word	0x341ceee0
34181444:	3418f484 	.word	0x3418f484

34181448 <out>:
34181448:	4b02      	ldr	r3, [pc, #8]	@ (34181454 <out+0xc>)
3418144a:	eb03 0380 	add.w	r3, r3, r0, lsl #2
3418144e:	ed93 0a00 	vldr	s0, [r3]
34181452:	4770      	bx	lr
34181454:	341cb2e0 	.word	0x341cb2e0

34181458 <run_cmsis>:
34181458:	b510      	push	{r4, lr}
3418145a:	4b0d      	ldr	r3, [pc, #52]	@ (34181490 <run_cmsis+0x38>)
3418145c:	b086      	sub	sp, #24
3418145e:	f10d 0e08 	add.w	lr, sp, #8
34181462:	e893 0003 	ldmia.w	r3, {r0, r1}
34181466:	aa04      	add	r2, sp, #16
34181468:	f103 0408 	add.w	r4, r3, #8
3418146c:	3310      	adds	r3, #16
3418146e:	e9cd 0100 	strd	r0, r1, [sp]
34181472:	e894 0003 	ldmia.w	r4, {r0, r1}
34181476:	e88e 0003 	stmia.w	lr, {r0, r1}
3418147a:	e893 0003 	ldmia.w	r3, {r0, r1}
3418147e:	e882 0003 	stmia.w	r2, {r0, r1}
34181482:	4671      	mov	r1, lr
34181484:	4668      	mov	r0, sp
34181486:	f007 fafb 	bl	34188a80 <arm_mat_mult_f32>
3418148a:	b006      	add	sp, #24
3418148c:	bd10      	pop	{r4, pc}
3418148e:	bf00      	nop
34181490:	3418b8a8 	.word	0x3418b8a8

34181494 <tl_matmul_f32>:
34181494:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181498:	ed9f 5a3e 	vldr	s10, [pc, #248]	@ 34181594 <tl_matmul_f32+0x100>
3418149c:	f04f 0800 	mov.w	r8, #0
341814a0:	4681      	mov	r9, r0
341814a2:	4617      	mov	r7, r2
341814a4:	f501 5664 	add.w	r6, r1, #14592	@ 0x3900
341814a8:	f501 5a61 	add.w	sl, r1, #14400	@ 0x3840
341814ac:	3630      	adds	r6, #48	@ 0x30
341814ae:	46d6      	mov	lr, sl
341814b0:	463d      	mov	r5, r7
341814b2:	eb09 0488 	add.w	r4, r9, r8, lsl #2
341814b6:	f5ae 5361 	sub.w	r3, lr, #14400	@ 0x3840
341814ba:	ed93 6a00 	vldr	s12, [r3]
341814be:	edd4 5a00 	vldr	s11, [r4]
341814c2:	eef0 7a45 	vmov.f32	s15, s10
341814c6:	ed93 7a3c 	vldr	s14, [r3, #240]	@ 0xf0
341814ca:	eee5 7a86 	vfma.f32	s15, s11, s12
341814ce:	edd4 6a01 	vldr	s13, [r4, #4]
341814d2:	ed93 6a78 	vldr	s12, [r3, #480]	@ 0x1e0
341814d6:	eee6 7a87 	vfma.f32	s15, s13, s14
341814da:	edd4 5a02 	vldr	s11, [r4, #8]
341814de:	f5ae 5352 	sub.w	r3, lr, #13440	@ 0x3480
341814e2:	ed13 7a3c 	vldr	s14, [r3, #-240]	@ 0xffffff10
341814e6:	edd4 6a03 	vldr	s13, [r4, #12]
341814ea:	eee5 7a86 	vfma.f32	s15, s11, s12
341814ee:	f04f 0c07 	mov.w	ip, #7
341814f2:	eee6 7a87 	vfma.f32	s15, s13, s14
341814f6:	f104 0010 	add.w	r0, r4, #16
341814fa:	ed93 6a00 	vldr	s12, [r3]
341814fe:	edd0 5a00 	vldr	s11, [r0]
34181502:	ed93 7a3c 	vldr	s14, [r3, #240]	@ 0xf0
34181506:	edd0 6a01 	vldr	s13, [r0, #4]
3418150a:	eee5 7a86 	vfma.f32	s15, s11, s12
3418150e:	4602      	mov	r2, r0
34181510:	edd0 5a02 	vldr	s11, [r0, #8]
34181514:	ed93 6a78 	vldr	s12, [r3, #480]	@ 0x1e0
34181518:	eee6 7a87 	vfma.f32	s15, s13, s14
3418151c:	ed93 7ab4 	vldr	s14, [r3, #720]	@ 0x2d0
34181520:	eee5 7a86 	vfma.f32	s15, s11, s12
34181524:	edd2 6a03 	vldr	s13, [r2, #12]
34181528:	ed93 6af0 	vldr	s12, [r3, #960]	@ 0x3c0
3418152c:	eee6 7a87 	vfma.f32	s15, s13, s14
34181530:	edd2 5a04 	vldr	s11, [r2, #16]
34181534:	f503 71f0 	add.w	r1, r3, #480	@ 0x1e0
34181538:	f503 7370 	add.w	r3, r3, #960	@ 0x3c0
3418153c:	ed93 7a3c 	vldr	s14, [r3, #240]	@ 0xf0
34181540:	eee5 7a86 	vfma.f32	s15, s11, s12
34181544:	edd2 6a05 	vldr	s13, [r2, #20]
34181548:	edd2 5a06 	vldr	s11, [r2, #24]
3418154c:	eee6 7a87 	vfma.f32	s15, s13, s14
34181550:	ed91 6af0 	vldr	s12, [r1, #960]	@ 0x3c0
34181554:	f501 7370 	add.w	r3, r1, #960	@ 0x3c0
34181558:	ed93 7a3c 	vldr	s14, [r3, #240]	@ 0xf0
3418155c:	edd2 6a07 	vldr	s13, [r2, #28]
34181560:	eee5 7a86 	vfma.f32	s15, s11, s12
34181564:	f1bc 0c01 	subs.w	ip, ip, #1
34181568:	eee6 7a87 	vfma.f32	s15, s13, s14
3418156c:	f100 0020 	add.w	r0, r0, #32
34181570:	f501 63b4 	add.w	r3, r1, #1440	@ 0x5a0
34181574:	d1c1      	bne.n	341814fa <tl_matmul_f32+0x66>
34181576:	f10e 0e04 	add.w	lr, lr, #4
3418157a:	4576      	cmp	r6, lr
3418157c:	ece5 7a01 	vstmia	r5!, {s15}
34181580:	d199      	bne.n	341814b6 <tl_matmul_f32+0x22>
34181582:	f108 083c 	add.w	r8, r8, #60	@ 0x3c
34181586:	f5b8 6f70 	cmp.w	r8, #3840	@ 0xf00
3418158a:	f107 07f0 	add.w	r7, r7, #240	@ 0xf0
3418158e:	d18e      	bne.n	341814ae <tl_matmul_f32+0x1a>
34181590:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181594:	00000000 	.word	0x00000000

34181598 <run_translib>:
34181598:	4a02      	ldr	r2, [pc, #8]	@ (341815a4 <run_translib+0xc>)
3418159a:	4903      	ldr	r1, [pc, #12]	@ (341815a8 <run_translib+0x10>)
3418159c:	4803      	ldr	r0, [pc, #12]	@ (341815ac <run_translib+0x14>)
3418159e:	f7ff bf79 	b.w	34181494 <tl_matmul_f32>
341815a2:	bf00      	nop
341815a4:	341cb2e0 	.word	0x341cb2e0
341815a8:	341ceee0 	.word	0x341ceee0
341815ac:	341d2720 	.word	0x341d2720

341815b0 <HAL_InitTick>:
341815b0:	b538      	push	{r3, r4, r5, lr}
341815b2:	4b0f      	ldr	r3, [pc, #60]	@ (341815f0 <HAL_InitTick+0x40>)
341815b4:	781b      	ldrb	r3, [r3, #0]
341815b6:	b90b      	cbnz	r3, 341815bc <HAL_InitTick+0xc>
341815b8:	2001      	movs	r0, #1
341815ba:	bd38      	pop	{r3, r4, r5, pc}
341815bc:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
341815c0:	fbb2 f3f3 	udiv	r3, r2, r3
341815c4:	490b      	ldr	r1, [pc, #44]	@ (341815f4 <HAL_InitTick+0x44>)
341815c6:	4605      	mov	r5, r0
341815c8:	6808      	ldr	r0, [r1, #0]
341815ca:	fbb0 f0f3 	udiv	r0, r0, r3
341815ce:	f000 f885 	bl	341816dc <HAL_SYSTICK_Config>
341815d2:	4604      	mov	r4, r0
341815d4:	2800      	cmp	r0, #0
341815d6:	d1ef      	bne.n	341815b8 <HAL_InitTick+0x8>
341815d8:	2d0f      	cmp	r5, #15
341815da:	d8ed      	bhi.n	341815b8 <HAL_InitTick+0x8>
341815dc:	4602      	mov	r2, r0
341815de:	4629      	mov	r1, r5
341815e0:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341815e4:	f000 f840 	bl	34181668 <HAL_NVIC_SetPriority>
341815e8:	4b03      	ldr	r3, [pc, #12]	@ (341815f8 <HAL_InitTick+0x48>)
341815ea:	4620      	mov	r0, r4
341815ec:	601d      	str	r5, [r3, #0]
341815ee:	bd38      	pop	{r3, r4, r5, pc}
341815f0:	341c0000 	.word	0x341c0000
341815f4:	341c0008 	.word	0x341c0008
341815f8:	341c0004 	.word	0x341c0004

341815fc <HAL_Init>:
341815fc:	2003      	movs	r0, #3
341815fe:	b510      	push	{r4, lr}
34181600:	f000 f820 	bl	34181644 <HAL_NVIC_SetPriorityGrouping>
34181604:	f006 fdd2 	bl	341881ac <SystemCoreClockUpdate>
34181608:	200f      	movs	r0, #15
3418160a:	f7ff ffd1 	bl	341815b0 <HAL_InitTick>
3418160e:	b110      	cbz	r0, 34181616 <HAL_Init+0x1a>
34181610:	2401      	movs	r4, #1
34181612:	4620      	mov	r0, r4
34181614:	bd10      	pop	{r4, pc}
34181616:	4604      	mov	r4, r0
34181618:	f006 fc4c 	bl	34187eb4 <HAL_MspInit>
3418161c:	4620      	mov	r0, r4
3418161e:	bd10      	pop	{r4, pc}

34181620 <HAL_IncTick>:
34181620:	4a03      	ldr	r2, [pc, #12]	@ (34181630 <HAL_IncTick+0x10>)
34181622:	4b04      	ldr	r3, [pc, #16]	@ (34181634 <HAL_IncTick+0x14>)
34181624:	6811      	ldr	r1, [r2, #0]
34181626:	781b      	ldrb	r3, [r3, #0]
34181628:	440b      	add	r3, r1
3418162a:	6013      	str	r3, [r2, #0]
3418162c:	4770      	bx	lr
3418162e:	bf00      	nop
34181630:	341d6320 	.word	0x341d6320
34181634:	341c0000 	.word	0x341c0000

34181638 <HAL_GetTick>:
34181638:	4b01      	ldr	r3, [pc, #4]	@ (34181640 <HAL_GetTick+0x8>)
3418163a:	6818      	ldr	r0, [r3, #0]
3418163c:	4770      	bx	lr
3418163e:	bf00      	nop
34181640:	341d6320 	.word	0x341d6320

34181644 <HAL_NVIC_SetPriorityGrouping>:
34181644:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
34181648:	4906      	ldr	r1, [pc, #24]	@ (34181664 <HAL_NVIC_SetPriorityGrouping+0x20>)
3418164a:	0203      	lsls	r3, r0, #8
3418164c:	68ca      	ldr	r2, [r1, #12]
3418164e:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34181652:	ea02 020c 	and.w	r2, r2, ip
34181656:	4313      	orrs	r3, r2
34181658:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
3418165c:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181660:	60cb      	str	r3, [r1, #12]
34181662:	4770      	bx	lr
34181664:	e000ed00 	.word	0xe000ed00

34181668 <HAL_NVIC_SetPriority>:
34181668:	4b1a      	ldr	r3, [pc, #104]	@ (341816d4 <HAL_NVIC_SetPriority+0x6c>)
3418166a:	b510      	push	{r4, lr}
3418166c:	68db      	ldr	r3, [r3, #12]
3418166e:	f3c3 2302 	ubfx	r3, r3, #8, #3
34181672:	f1c3 0e07 	rsb	lr, r3, #7
34181676:	f1be 0f04 	cmp.w	lr, #4
3418167a:	f103 0404 	add.w	r4, r3, #4
3418167e:	bf28      	it	cs
34181680:	f04f 0e04 	movcs.w	lr, #4
34181684:	2c06      	cmp	r4, #6
34181686:	d91b      	bls.n	341816c0 <HAL_NVIC_SetPriority+0x58>
34181688:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418168c:	f1a3 0c03 	sub.w	ip, r3, #3
34181690:	fa04 f30c 	lsl.w	r3, r4, ip
34181694:	ea22 0203 	bic.w	r2, r2, r3
34181698:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
3418169c:	fa03 f30e 	lsl.w	r3, r3, lr
341816a0:	ea21 0303 	bic.w	r3, r1, r3
341816a4:	fa03 f30c 	lsl.w	r3, r3, ip
341816a8:	4313      	orrs	r3, r2
341816aa:	011b      	lsls	r3, r3, #4
341816ac:	2800      	cmp	r0, #0
341816ae:	b2db      	uxtb	r3, r3
341816b0:	db09      	blt.n	341816c6 <HAL_NVIC_SetPriority+0x5e>
341816b2:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
341816b6:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
341816ba:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
341816be:	bd10      	pop	{r4, pc}
341816c0:	2200      	movs	r2, #0
341816c2:	4694      	mov	ip, r2
341816c4:	e7e8      	b.n	34181698 <HAL_NVIC_SetPriority+0x30>
341816c6:	4a04      	ldr	r2, [pc, #16]	@ (341816d8 <HAL_NVIC_SetPriority+0x70>)
341816c8:	f000 000f 	and.w	r0, r0, #15
341816cc:	4402      	add	r2, r0
341816ce:	7613      	strb	r3, [r2, #24]
341816d0:	bd10      	pop	{r4, pc}
341816d2:	bf00      	nop
341816d4:	e000ed00 	.word	0xe000ed00
341816d8:	e000ecfc 	.word	0xe000ecfc

341816dc <HAL_SYSTICK_Config>:
341816dc:	3801      	subs	r0, #1
341816de:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
341816e2:	d301      	bcc.n	341816e8 <HAL_SYSTICK_Config+0xc>
341816e4:	2001      	movs	r0, #1
341816e6:	4770      	bx	lr
341816e8:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
341816ec:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
341816f0:	2200      	movs	r2, #0
341816f2:	2107      	movs	r1, #7
341816f4:	b410      	push	{r4}
341816f6:	4c05      	ldr	r4, [pc, #20]	@ (3418170c <HAL_SYSTICK_Config+0x30>)
341816f8:	6158      	str	r0, [r3, #20]
341816fa:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
341816fe:	4610      	mov	r0, r2
34181700:	619a      	str	r2, [r3, #24]
34181702:	f85d 4b04 	ldr.w	r4, [sp], #4
34181706:	6119      	str	r1, [r3, #16]
34181708:	4770      	bx	lr
3418170a:	bf00      	nop
3418170c:	e000ed00 	.word	0xe000ed00

34181710 <HAL_GPIO_Init>:
34181710:	680b      	ldr	r3, [r1, #0]
34181712:	2b00      	cmp	r3, #0
34181714:	f000 81d1 	beq.w	34181aba <HAL_GPIO_Init+0x3aa>
34181718:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418171c:	4a81      	ldr	r2, [pc, #516]	@ (34181924 <HAL_GPIO_Init+0x214>)
3418171e:	b083      	sub	sp, #12
34181720:	4290      	cmp	r0, r2
34181722:	f04f 0200 	mov.w	r2, #0
34181726:	f000 80f9 	beq.w	3418191c <HAL_GPIO_Init+0x20c>
3418172a:	f04f 0b01 	mov.w	fp, #1
3418172e:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 34181930 <HAL_GPIO_Init+0x220>
34181732:	9100      	str	r1, [sp, #0]
34181734:	fa0b fc02 	lsl.w	ip, fp, r2
34181738:	ea1c 0903 	ands.w	r9, ip, r3
3418173c:	f000 80a3 	beq.w	34181886 <HAL_GPIO_Init+0x176>
34181740:	9900      	ldr	r1, [sp, #0]
34181742:	0054      	lsls	r4, r2, #1
34181744:	684d      	ldr	r5, [r1, #4]
34181746:	2103      	movs	r1, #3
34181748:	f005 0703 	and.w	r7, r5, #3
3418174c:	fa01 f604 	lsl.w	r6, r1, r4
34181750:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
34181754:	9900      	ldr	r1, [sp, #0]
34181756:	f1be 0f01 	cmp.w	lr, #1
3418175a:	ea6f 0606 	mvn.w	r6, r6
3418175e:	f8d1 a008 	ldr.w	sl, [r1, #8]
34181762:	f240 8098 	bls.w	34181896 <HAL_GPIO_Init+0x186>
34181766:	2f03      	cmp	r7, #3
34181768:	d102      	bne.n	34181770 <HAL_GPIO_Init+0x60>
3418176a:	f1ba 0f01 	cmp.w	sl, #1
3418176e:	d009      	beq.n	34181784 <HAL_GPIO_Init+0x74>
34181770:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34181774:	fa0a fa04 	lsl.w	sl, sl, r4
34181778:	ea0c 0c06 	and.w	ip, ip, r6
3418177c:	ea4a 0a0c 	orr.w	sl, sl, ip
34181780:	f8c0 a00c 	str.w	sl, [r0, #12]
34181784:	fa07 f404 	lsl.w	r4, r7, r4
34181788:	6807      	ldr	r7, [r0, #0]
3418178a:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
3418178e:	ea06 0607 	and.w	r6, r6, r7
34181792:	ea44 0406 	orr.w	r4, r4, r6
34181796:	6004      	str	r4, [r0, #0]
34181798:	d075      	beq.n	34181886 <HAL_GPIO_Init+0x176>
3418179a:	210f      	movs	r1, #15
3418179c:	f022 0403 	bic.w	r4, r2, #3
341817a0:	f002 0703 	and.w	r7, r2, #3
341817a4:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
341817a8:	00ff      	lsls	r7, r7, #3
341817aa:	fa01 fc07 	lsl.w	ip, r1, r7
341817ae:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
341817b2:	495d      	ldr	r1, [pc, #372]	@ (34181928 <HAL_GPIO_Init+0x218>)
341817b4:	6e26      	ldr	r6, [r4, #96]	@ 0x60
341817b6:	4288      	cmp	r0, r1
341817b8:	ea26 060c 	bic.w	r6, r6, ip
341817bc:	f000 80a8 	beq.w	34181910 <HAL_GPIO_Init+0x200>
341817c0:	495a      	ldr	r1, [pc, #360]	@ (3418192c <HAL_GPIO_Init+0x21c>)
341817c2:	4288      	cmp	r0, r1
341817c4:	d033      	beq.n	3418182e <HAL_GPIO_Init+0x11e>
341817c6:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 34181934 <HAL_GPIO_Init+0x224>
341817ca:	4560      	cmp	r0, ip
341817cc:	f000 816f 	beq.w	34181aae <HAL_GPIO_Init+0x39e>
341817d0:	f8df c164 	ldr.w	ip, [pc, #356]	@ 34181938 <HAL_GPIO_Init+0x228>
341817d4:	4560      	cmp	r0, ip
341817d6:	f000 8171 	beq.w	34181abc <HAL_GPIO_Init+0x3ac>
341817da:	f8df c160 	ldr.w	ip, [pc, #352]	@ 3418193c <HAL_GPIO_Init+0x22c>
341817de:	4560      	cmp	r0, ip
341817e0:	f000 815f 	beq.w	34181aa2 <HAL_GPIO_Init+0x392>
341817e4:	f8df c158 	ldr.w	ip, [pc, #344]	@ 34181940 <HAL_GPIO_Init+0x230>
341817e8:	4560      	cmp	r0, ip
341817ea:	f000 8173 	beq.w	34181ad4 <HAL_GPIO_Init+0x3c4>
341817ee:	f8df c154 	ldr.w	ip, [pc, #340]	@ 34181944 <HAL_GPIO_Init+0x234>
341817f2:	4560      	cmp	r0, ip
341817f4:	f000 8174 	beq.w	34181ae0 <HAL_GPIO_Init+0x3d0>
341817f8:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 34181948 <HAL_GPIO_Init+0x238>
341817fc:	4560      	cmp	r0, ip
341817fe:	f000 8175 	beq.w	34181aec <HAL_GPIO_Init+0x3dc>
34181802:	f8df c148 	ldr.w	ip, [pc, #328]	@ 3418194c <HAL_GPIO_Init+0x23c>
34181806:	4560      	cmp	r0, ip
34181808:	f000 815e 	beq.w	34181ac8 <HAL_GPIO_Init+0x3b8>
3418180c:	f8df c140 	ldr.w	ip, [pc, #320]	@ 34181950 <HAL_GPIO_Init+0x240>
34181810:	4560      	cmp	r0, ip
34181812:	f000 8171 	beq.w	34181af8 <HAL_GPIO_Init+0x3e8>
34181816:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 34181954 <HAL_GPIO_Init+0x244>
3418181a:	4560      	cmp	r0, ip
3418181c:	bf0c      	ite	eq
3418181e:	f04f 0c0b 	moveq.w	ip, #11
34181822:	f04f 0c10 	movne.w	ip, #16
34181826:	fa0c f707 	lsl.w	r7, ip, r7
3418182a:	433e      	orrs	r6, r7
3418182c:	e004      	b.n	34181838 <HAL_GPIO_Init+0x128>
3418182e:	f04f 0c02 	mov.w	ip, #2
34181832:	fa0c f707 	lsl.w	r7, ip, r7
34181836:	433e      	orrs	r6, r7
34181838:	6626      	str	r6, [r4, #96]	@ 0x60
3418183a:	ea6f 0609 	mvn.w	r6, r9
3418183e:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34181842:	03ef      	lsls	r7, r5, #15
34181844:	bf54      	ite	pl
34181846:	4034      	andpl	r4, r6
34181848:	ea49 0404 	orrmi.w	r4, r9, r4
3418184c:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34181850:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181854:	03a9      	lsls	r1, r5, #14
34181856:	bf54      	ite	pl
34181858:	4034      	andpl	r4, r6
3418185a:	ea49 0404 	orrmi.w	r4, r9, r4
3418185e:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
34181862:	f8d8 4000 	ldr.w	r4, [r8]
34181866:	02ef      	lsls	r7, r5, #11
34181868:	bf54      	ite	pl
3418186a:	4034      	andpl	r4, r6
3418186c:	ea49 0404 	orrmi.w	r4, r9, r4
34181870:	f8c8 4000 	str.w	r4, [r8]
34181874:	f8d8 4004 	ldr.w	r4, [r8, #4]
34181878:	02a9      	lsls	r1, r5, #10
3418187a:	bf54      	ite	pl
3418187c:	4034      	andpl	r4, r6
3418187e:	ea49 0404 	orrmi.w	r4, r9, r4
34181882:	f8c8 4004 	str.w	r4, [r8, #4]
34181886:	3201      	adds	r2, #1
34181888:	fa33 f402 	lsrs.w	r4, r3, r2
3418188c:	f47f af52 	bne.w	34181734 <HAL_GPIO_Init+0x24>
34181890:	b003      	add	sp, #12
34181892:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181896:	f8d0 e008 	ldr.w	lr, [r0, #8]
3418189a:	68c9      	ldr	r1, [r1, #12]
3418189c:	ea0e 0e06 	and.w	lr, lr, r6
341818a0:	40a1      	lsls	r1, r4
341818a2:	ea41 0e0e 	orr.w	lr, r1, lr
341818a6:	f8c0 e008 	str.w	lr, [r0, #8]
341818aa:	f8d0 e004 	ldr.w	lr, [r0, #4]
341818ae:	fa0a fa04 	lsl.w	sl, sl, r4
341818b2:	ea2e 0e0c 	bic.w	lr, lr, ip
341818b6:	f3c5 1c00 	ubfx	ip, r5, #4, #1
341818ba:	fa0c fc02 	lsl.w	ip, ip, r2
341818be:	ea4c 0c0e 	orr.w	ip, ip, lr
341818c2:	f8c0 c004 	str.w	ip, [r0, #4]
341818c6:	f8d0 c00c 	ldr.w	ip, [r0, #12]
341818ca:	2f02      	cmp	r7, #2
341818cc:	ea0c 0c06 	and.w	ip, ip, r6
341818d0:	ea4a 0a0c 	orr.w	sl, sl, ip
341818d4:	f8c0 a00c 	str.w	sl, [r0, #12]
341818d8:	f47f af54 	bne.w	34181784 <HAL_GPIO_Init+0x74>
341818dc:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
341818e0:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
341818e4:	f8de 1020 	ldr.w	r1, [lr, #32]
341818e8:	f002 0c07 	and.w	ip, r2, #7
341818ec:	9101      	str	r1, [sp, #4]
341818ee:	9900      	ldr	r1, [sp, #0]
341818f0:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
341818f4:	6909      	ldr	r1, [r1, #16]
341818f6:	fa01 fa0c 	lsl.w	sl, r1, ip
341818fa:	210f      	movs	r1, #15
341818fc:	fa01 fc0c 	lsl.w	ip, r1, ip
34181900:	9901      	ldr	r1, [sp, #4]
34181902:	ea21 0c0c 	bic.w	ip, r1, ip
34181906:	ea4a 0a0c 	orr.w	sl, sl, ip
3418190a:	f8ce a020 	str.w	sl, [lr, #32]
3418190e:	e739      	b.n	34181784 <HAL_GPIO_Init+0x74>
34181910:	f04f 0c01 	mov.w	ip, #1
34181914:	fa0c f707 	lsl.w	r7, ip, r7
34181918:	433e      	orrs	r6, r7
3418191a:	e78d      	b.n	34181838 <HAL_GPIO_Init+0x128>
3418191c:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 34181930 <HAL_GPIO_Init+0x220>
34181920:	e062      	b.n	341819e8 <HAL_GPIO_Init+0x2d8>
34181922:	bf00      	nop
34181924:	56020000 	.word	0x56020000
34181928:	56020400 	.word	0x56020400
3418192c:	56020800 	.word	0x56020800
34181930:	56025000 	.word	0x56025000
34181934:	56020c00 	.word	0x56020c00
34181938:	56021000 	.word	0x56021000
3418193c:	56021400 	.word	0x56021400
34181940:	56021800 	.word	0x56021800
34181944:	56021c00 	.word	0x56021c00
34181948:	56023400 	.word	0x56023400
3418194c:	56023800 	.word	0x56023800
34181950:	56023c00 	.word	0x56023c00
34181954:	56024000 	.word	0x56024000
34181958:	2c03      	cmp	r4, #3
3418195a:	d101      	bne.n	34181960 <HAL_GPIO_Init+0x250>
3418195c:	2e01      	cmp	r6, #1
3418195e:	d006      	beq.n	3418196e <HAL_GPIO_Init+0x25e>
34181960:	68c5      	ldr	r5, [r0, #12]
34181962:	fa06 f60e 	lsl.w	r6, r6, lr
34181966:	ea0c 0505 	and.w	r5, ip, r5
3418196a:	432e      	orrs	r6, r5
3418196c:	60c6      	str	r6, [r0, #12]
3418196e:	6805      	ldr	r5, [r0, #0]
34181970:	fa04 f40e 	lsl.w	r4, r4, lr
34181974:	ea05 050c 	and.w	r5, r5, ip
34181978:	432c      	orrs	r4, r5
3418197a:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
3418197e:	6004      	str	r4, [r0, #0]
34181980:	d02d      	beq.n	341819de <HAL_GPIO_Init+0x2ce>
34181982:	260f      	movs	r6, #15
34181984:	f022 0403 	bic.w	r4, r2, #3
34181988:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
3418198c:	f002 0503 	and.w	r5, r2, #3
34181990:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
34181994:	00ed      	lsls	r5, r5, #3
34181996:	fa06 f505 	lsl.w	r5, r6, r5
3418199a:	6e26      	ldr	r6, [r4, #96]	@ 0x60
3418199c:	ea26 0505 	bic.w	r5, r6, r5
341819a0:	6625      	str	r5, [r4, #96]	@ 0x60
341819a2:	03fe      	lsls	r6, r7, #15
341819a4:	ea6f 0509 	mvn.w	r5, r9
341819a8:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
341819ac:	d476      	bmi.n	34181a9c <HAL_GPIO_Init+0x38c>
341819ae:	402c      	ands	r4, r5
341819b0:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
341819b4:	03be      	lsls	r6, r7, #14
341819b6:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
341819ba:	d46c      	bmi.n	34181a96 <HAL_GPIO_Init+0x386>
341819bc:	402c      	ands	r4, r5
341819be:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
341819c2:	02fe      	lsls	r6, r7, #11
341819c4:	f8d8 4000 	ldr.w	r4, [r8]
341819c8:	d462      	bmi.n	34181a90 <HAL_GPIO_Init+0x380>
341819ca:	402c      	ands	r4, r5
341819cc:	f8c8 4000 	str.w	r4, [r8]
341819d0:	02be      	lsls	r6, r7, #10
341819d2:	f8d8 4004 	ldr.w	r4, [r8, #4]
341819d6:	d458      	bmi.n	34181a8a <HAL_GPIO_Init+0x37a>
341819d8:	402c      	ands	r4, r5
341819da:	f8c8 4004 	str.w	r4, [r8, #4]
341819de:	3201      	adds	r2, #1
341819e0:	fa33 f402 	lsrs.w	r4, r3, r2
341819e4:	f43f af54 	beq.w	34181890 <HAL_GPIO_Init+0x180>
341819e8:	2401      	movs	r4, #1
341819ea:	fa04 f502 	lsl.w	r5, r4, r2
341819ee:	ea13 0905 	ands.w	r9, r3, r5
341819f2:	d0f4      	beq.n	341819de <HAL_GPIO_Init+0x2ce>
341819f4:	2603      	movs	r6, #3
341819f6:	684f      	ldr	r7, [r1, #4]
341819f8:	fa02 fe04 	lsl.w	lr, r2, r4
341819fc:	f007 0403 	and.w	r4, r7, #3
34181a00:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
34181a04:	fa06 fc0e 	lsl.w	ip, r6, lr
34181a08:	f1ba 0f01 	cmp.w	sl, #1
34181a0c:	ea6f 0c0c 	mvn.w	ip, ip
34181a10:	688e      	ldr	r6, [r1, #8]
34181a12:	d8a1      	bhi.n	34181958 <HAL_GPIO_Init+0x248>
34181a14:	fa06 f60e 	lsl.w	r6, r6, lr
34181a18:	f8d0 b008 	ldr.w	fp, [r0, #8]
34181a1c:	9600      	str	r6, [sp, #0]
34181a1e:	68ce      	ldr	r6, [r1, #12]
34181a20:	ea0c 0b0b 	and.w	fp, ip, fp
34181a24:	fa06 fa0e 	lsl.w	sl, r6, lr
34181a28:	ea4a 0a0b 	orr.w	sl, sl, fp
34181a2c:	f8c0 a008 	str.w	sl, [r0, #8]
34181a30:	f8d0 a004 	ldr.w	sl, [r0, #4]
34181a34:	9e00      	ldr	r6, [sp, #0]
34181a36:	ea2a 0a05 	bic.w	sl, sl, r5
34181a3a:	f3c7 1500 	ubfx	r5, r7, #4, #1
34181a3e:	4095      	lsls	r5, r2
34181a40:	ea45 050a 	orr.w	r5, r5, sl
34181a44:	6045      	str	r5, [r0, #4]
34181a46:	68c5      	ldr	r5, [r0, #12]
34181a48:	2c02      	cmp	r4, #2
34181a4a:	ea0c 0505 	and.w	r5, ip, r5
34181a4e:	ea46 0605 	orr.w	r6, r6, r5
34181a52:	60c6      	str	r6, [r0, #12]
34181a54:	d18b      	bne.n	3418196e <HAL_GPIO_Init+0x25e>
34181a56:	690d      	ldr	r5, [r1, #16]
34181a58:	f002 0a07 	and.w	sl, r2, #7
34181a5c:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
34181a60:	fa05 f50a 	lsl.w	r5, r5, sl
34181a64:	9500      	str	r5, [sp, #0]
34181a66:	250f      	movs	r5, #15
34181a68:	08d6      	lsrs	r6, r2, #3
34181a6a:	00b6      	lsls	r6, r6, #2
34181a6c:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
34181a70:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
34181a74:	f8d6 b020 	ldr.w	fp, [r6, #32]
34181a78:	fa05 fa0a 	lsl.w	sl, r5, sl
34181a7c:	9d00      	ldr	r5, [sp, #0]
34181a7e:	ea2b 0b0a 	bic.w	fp, fp, sl
34181a82:	ea45 050b 	orr.w	r5, r5, fp
34181a86:	6235      	str	r5, [r6, #32]
34181a88:	e771      	b.n	3418196e <HAL_GPIO_Init+0x25e>
34181a8a:	ea49 0404 	orr.w	r4, r9, r4
34181a8e:	e7a4      	b.n	341819da <HAL_GPIO_Init+0x2ca>
34181a90:	ea44 0409 	orr.w	r4, r4, r9
34181a94:	e79a      	b.n	341819cc <HAL_GPIO_Init+0x2bc>
34181a96:	ea44 0409 	orr.w	r4, r4, r9
34181a9a:	e790      	b.n	341819be <HAL_GPIO_Init+0x2ae>
34181a9c:	ea44 0409 	orr.w	r4, r4, r9
34181aa0:	e786      	b.n	341819b0 <HAL_GPIO_Init+0x2a0>
34181aa2:	f04f 0c05 	mov.w	ip, #5
34181aa6:	fa0c f707 	lsl.w	r7, ip, r7
34181aaa:	433e      	orrs	r6, r7
34181aac:	e6c4      	b.n	34181838 <HAL_GPIO_Init+0x128>
34181aae:	f04f 0c03 	mov.w	ip, #3
34181ab2:	fa0c f707 	lsl.w	r7, ip, r7
34181ab6:	433e      	orrs	r6, r7
34181ab8:	e6be      	b.n	34181838 <HAL_GPIO_Init+0x128>
34181aba:	4770      	bx	lr
34181abc:	f04f 0c04 	mov.w	ip, #4
34181ac0:	fa0c f707 	lsl.w	r7, ip, r7
34181ac4:	433e      	orrs	r6, r7
34181ac6:	e6b7      	b.n	34181838 <HAL_GPIO_Init+0x128>
34181ac8:	f04f 0c09 	mov.w	ip, #9
34181acc:	fa0c f707 	lsl.w	r7, ip, r7
34181ad0:	433e      	orrs	r6, r7
34181ad2:	e6b1      	b.n	34181838 <HAL_GPIO_Init+0x128>
34181ad4:	f04f 0c06 	mov.w	ip, #6
34181ad8:	fa0c f707 	lsl.w	r7, ip, r7
34181adc:	433e      	orrs	r6, r7
34181ade:	e6ab      	b.n	34181838 <HAL_GPIO_Init+0x128>
34181ae0:	f04f 0c07 	mov.w	ip, #7
34181ae4:	fa0c f707 	lsl.w	r7, ip, r7
34181ae8:	433e      	orrs	r6, r7
34181aea:	e6a5      	b.n	34181838 <HAL_GPIO_Init+0x128>
34181aec:	f04f 0c08 	mov.w	ip, #8
34181af0:	fa0c f707 	lsl.w	r7, ip, r7
34181af4:	433e      	orrs	r6, r7
34181af6:	e69f      	b.n	34181838 <HAL_GPIO_Init+0x128>
34181af8:	f04f 0c0a 	mov.w	ip, #10
34181afc:	fa0c f707 	lsl.w	r7, ip, r7
34181b00:	433e      	orrs	r6, r7
34181b02:	e699      	b.n	34181838 <HAL_GPIO_Init+0x128>

34181b04 <HAL_GPIO_WritePin>:
34181b04:	b10a      	cbz	r2, 34181b0a <HAL_GPIO_WritePin+0x6>
34181b06:	6181      	str	r1, [r0, #24]
34181b08:	4770      	bx	lr
34181b0a:	6281      	str	r1, [r0, #40]	@ 0x28
34181b0c:	4770      	bx	lr
34181b0e:	bf00      	nop

34181b10 <HAL_PWREx_ConfigSupply>:
34181b10:	b538      	push	{r3, r4, r5, lr}
34181b12:	4c0b      	ldr	r4, [pc, #44]	@ (34181b40 <HAL_PWREx_ConfigSupply+0x30>)
34181b14:	6823      	ldr	r3, [r4, #0]
34181b16:	f023 0304 	bic.w	r3, r3, #4
34181b1a:	4303      	orrs	r3, r0
34181b1c:	6023      	str	r3, [r4, #0]
34181b1e:	f7ff fd8b 	bl	34181638 <HAL_GetTick>
34181b22:	4605      	mov	r5, r0
34181b24:	e005      	b.n	34181b32 <HAL_PWREx_ConfigSupply+0x22>
34181b26:	f7ff fd87 	bl	34181638 <HAL_GetTick>
34181b2a:	1b40      	subs	r0, r0, r5
34181b2c:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181b30:	d804      	bhi.n	34181b3c <HAL_PWREx_ConfigSupply+0x2c>
34181b32:	6a23      	ldr	r3, [r4, #32]
34181b34:	039b      	lsls	r3, r3, #14
34181b36:	d5f6      	bpl.n	34181b26 <HAL_PWREx_ConfigSupply+0x16>
34181b38:	2000      	movs	r0, #0
34181b3a:	bd38      	pop	{r3, r4, r5, pc}
34181b3c:	2001      	movs	r0, #1
34181b3e:	bd38      	pop	{r3, r4, r5, pc}
34181b40:	56024800 	.word	0x56024800

34181b44 <HAL_PWREx_ControlVoltageScaling>:
34181b44:	b538      	push	{r3, r4, r5, lr}
34181b46:	4c0b      	ldr	r4, [pc, #44]	@ (34181b74 <HAL_PWREx_ControlVoltageScaling+0x30>)
34181b48:	6a23      	ldr	r3, [r4, #32]
34181b4a:	f023 0301 	bic.w	r3, r3, #1
34181b4e:	4303      	orrs	r3, r0
34181b50:	6223      	str	r3, [r4, #32]
34181b52:	f7ff fd71 	bl	34181638 <HAL_GetTick>
34181b56:	4605      	mov	r5, r0
34181b58:	e005      	b.n	34181b66 <HAL_PWREx_ControlVoltageScaling+0x22>
34181b5a:	f7ff fd6d 	bl	34181638 <HAL_GetTick>
34181b5e:	1b40      	subs	r0, r0, r5
34181b60:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181b64:	d804      	bhi.n	34181b70 <HAL_PWREx_ControlVoltageScaling+0x2c>
34181b66:	6a23      	ldr	r3, [r4, #32]
34181b68:	079b      	lsls	r3, r3, #30
34181b6a:	d5f6      	bpl.n	34181b5a <HAL_PWREx_ControlVoltageScaling+0x16>
34181b6c:	2000      	movs	r0, #0
34181b6e:	bd38      	pop	{r3, r4, r5, pc}
34181b70:	2001      	movs	r0, #1
34181b72:	bd38      	pop	{r3, r4, r5, pc}
34181b74:	56024800 	.word	0x56024800

34181b78 <RCC_IC_CheckPLLSources>:
34181b78:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34181b7c:	d042      	beq.n	34181c04 <RCC_IC_CheckPLLSources+0x8c>
34181b7e:	d813      	bhi.n	34181ba8 <RCC_IC_CheckPLLSources+0x30>
34181b80:	2800      	cmp	r0, #0
34181b82:	d048      	beq.n	34181c16 <RCC_IC_CheckPLLSources+0x9e>
34181b84:	4b2e      	ldr	r3, [pc, #184]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181b86:	685a      	ldr	r2, [r3, #4]
34181b88:	0590      	lsls	r0, r2, #22
34181b8a:	d554      	bpl.n	34181c36 <RCC_IC_CheckPLLSources+0xbe>
34181b8c:	2001      	movs	r0, #1
34181b8e:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181b92:	d017      	beq.n	34181bc4 <RCC_IC_CheckPLLSources+0x4c>
34181b94:	d81f      	bhi.n	34181bd6 <RCC_IC_CheckPLLSources+0x5e>
34181b96:	b361      	cbz	r1, 34181bf2 <RCC_IC_CheckPLLSources+0x7a>
34181b98:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34181b9c:	d127      	bne.n	34181bee <RCC_IC_CheckPLLSources+0x76>
34181b9e:	4b28      	ldr	r3, [pc, #160]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181ba0:	685a      	ldr	r2, [r3, #4]
34181ba2:	0592      	lsls	r2, r2, #22
34181ba4:	d540      	bpl.n	34181c28 <RCC_IC_CheckPLLSources+0xb0>
34181ba6:	4770      	bx	lr
34181ba8:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34181bac:	d141      	bne.n	34181c32 <RCC_IC_CheckPLLSources+0xba>
34181bae:	4b24      	ldr	r3, [pc, #144]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181bb0:	685a      	ldr	r2, [r3, #4]
34181bb2:	0510      	lsls	r0, r2, #20
34181bb4:	d4ea      	bmi.n	34181b8c <RCC_IC_CheckPLLSources+0x14>
34181bb6:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
34181bba:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181bbe:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181bc2:	d1e7      	bne.n	34181b94 <RCC_IC_CheckPLLSources+0x1c>
34181bc4:	4b1e      	ldr	r3, [pc, #120]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181bc6:	685a      	ldr	r2, [r3, #4]
34181bc8:	0551      	lsls	r1, r2, #21
34181bca:	d4ec      	bmi.n	34181ba6 <RCC_IC_CheckPLLSources+0x2e>
34181bcc:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
34181bd0:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181bd4:	4770      	bx	lr
34181bd6:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34181bda:	d108      	bne.n	34181bee <RCC_IC_CheckPLLSources+0x76>
34181bdc:	4b18      	ldr	r3, [pc, #96]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181bde:	685a      	ldr	r2, [r3, #4]
34181be0:	0512      	lsls	r2, r2, #20
34181be2:	bf5c      	itt	pl
34181be4:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
34181be8:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
34181bec:	4770      	bx	lr
34181bee:	2000      	movs	r0, #0
34181bf0:	4770      	bx	lr
34181bf2:	4b13      	ldr	r3, [pc, #76]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181bf4:	685a      	ldr	r2, [r3, #4]
34181bf6:	05d1      	lsls	r1, r2, #23
34181bf8:	d4d5      	bmi.n	34181ba6 <RCC_IC_CheckPLLSources+0x2e>
34181bfa:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
34181bfe:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181c02:	4770      	bx	lr
34181c04:	4b0e      	ldr	r3, [pc, #56]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181c06:	685a      	ldr	r2, [r3, #4]
34181c08:	0552      	lsls	r2, r2, #21
34181c0a:	d4bf      	bmi.n	34181b8c <RCC_IC_CheckPLLSources+0x14>
34181c0c:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
34181c10:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181c14:	e7bb      	b.n	34181b8e <RCC_IC_CheckPLLSources+0x16>
34181c16:	4b0a      	ldr	r3, [pc, #40]	@ (34181c40 <RCC_IC_CheckPLLSources+0xc8>)
34181c18:	685a      	ldr	r2, [r3, #4]
34181c1a:	05d2      	lsls	r2, r2, #23
34181c1c:	d4b6      	bmi.n	34181b8c <RCC_IC_CheckPLLSources+0x14>
34181c1e:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
34181c22:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181c26:	e7b2      	b.n	34181b8e <RCC_IC_CheckPLLSources+0x16>
34181c28:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
34181c2c:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181c30:	4770      	bx	lr
34181c32:	2000      	movs	r0, #0
34181c34:	e7ab      	b.n	34181b8e <RCC_IC_CheckPLLSources+0x16>
34181c36:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
34181c3a:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181c3e:	e7a6      	b.n	34181b8e <RCC_IC_CheckPLLSources+0x16>
34181c40:	56028000 	.word	0x56028000

34181c44 <RCC_PLL_Config>:
34181c44:	680b      	ldr	r3, [r1, #0]
34181c46:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34181c4a:	2b02      	cmp	r3, #2
34181c4c:	460c      	mov	r4, r1
34181c4e:	4e66      	ldr	r6, [pc, #408]	@ (34181de8 <RCC_PLL_Config+0x1a4>)
34181c50:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 34181dfc <RCC_PLL_Config+0x1b8>
34181c54:	ea4f 1700 	mov.w	r7, r0, lsl #4
34181c58:	d007      	beq.n	34181c6a <RCC_PLL_Config+0x26>
34181c5a:	2b03      	cmp	r3, #3
34181c5c:	d06b      	beq.n	34181d36 <RCC_PLL_Config+0xf2>
34181c5e:	2b01      	cmp	r3, #1
34181c60:	f000 8091 	beq.w	34181d86 <RCC_PLL_Config+0x142>
34181c64:	2000      	movs	r0, #0
34181c66:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181c6a:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181c6e:	4b5f      	ldr	r3, [pc, #380]	@ (34181dec <RCC_PLL_Config+0x1a8>)
34181c70:	4085      	lsls	r5, r0
34181c72:	601d      	str	r5, [r3, #0]
34181c74:	f7ff fce0 	bl	34181638 <HAL_GetTick>
34181c78:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 34181df8 <RCC_PLL_Config+0x1b4>
34181c7c:	4680      	mov	r8, r0
34181c7e:	e005      	b.n	34181c8c <RCC_PLL_Config+0x48>
34181c80:	f7ff fcda 	bl	34181638 <HAL_GetTick>
34181c84:	eba0 0308 	sub.w	r3, r0, r8
34181c88:	2b01      	cmp	r3, #1
34181c8a:	d851      	bhi.n	34181d30 <RCC_PLL_Config+0xec>
34181c8c:	f8da 3004 	ldr.w	r3, [sl, #4]
34181c90:	ea35 0303 	bics.w	r3, r5, r3
34181c94:	d0f4      	beq.n	34181c80 <RCC_PLL_Config+0x3c>
34181c96:	f857 3009 	ldr.w	r3, [r7, r9]
34181c9a:	4a55      	ldr	r2, [pc, #340]	@ (34181df0 <RCC_PLL_Config+0x1ac>)
34181c9c:	f043 0304 	orr.w	r3, r3, #4
34181ca0:	f847 3009 	str.w	r3, [r7, r9]
34181ca4:	59bb      	ldr	r3, [r7, r6]
34181ca6:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181caa:	51bb      	str	r3, [r7, r6]
34181cac:	6923      	ldr	r3, [r4, #16]
34181cae:	68a1      	ldr	r1, [r4, #8]
34181cb0:	021b      	lsls	r3, r3, #8
34181cb2:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
34181cb6:	6861      	ldr	r1, [r4, #4]
34181cb8:	59b8      	ldr	r0, [r7, r6]
34181cba:	430b      	orrs	r3, r1
34181cbc:	494d      	ldr	r1, [pc, #308]	@ (34181df4 <RCC_PLL_Config+0x1b0>)
34181cbe:	4001      	ands	r1, r0
34181cc0:	430b      	orrs	r3, r1
34181cc2:	51bb      	str	r3, [r7, r6]
34181cc4:	69a3      	ldr	r3, [r4, #24]
34181cc6:	f857 1009 	ldr.w	r1, [r7, r9]
34181cca:	6960      	ldr	r0, [r4, #20]
34181ccc:	061b      	lsls	r3, r3, #24
34181cce:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
34181cd2:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34181cd6:	430b      	orrs	r3, r1
34181cd8:	f847 3009 	str.w	r3, [r7, r9]
34181cdc:	58bb      	ldr	r3, [r7, r2]
34181cde:	68e1      	ldr	r1, [r4, #12]
34181ce0:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
34181ce4:	430b      	orrs	r3, r1
34181ce6:	50bb      	str	r3, [r7, r2]
34181ce8:	f857 3009 	ldr.w	r3, [r7, r9]
34181cec:	f023 0308 	bic.w	r3, r3, #8
34181cf0:	f847 3009 	str.w	r3, [r7, r9]
34181cf4:	68e3      	ldr	r3, [r4, #12]
34181cf6:	b12b      	cbz	r3, 34181d04 <RCC_PLL_Config+0xc0>
34181cf8:	f857 3009 	ldr.w	r3, [r7, r9]
34181cfc:	f043 030a 	orr.w	r3, r3, #10
34181d00:	f847 3009 	str.w	r3, [r7, r9]
34181d04:	f857 3009 	ldr.w	r3, [r7, r9]
34181d08:	4e3b      	ldr	r6, [pc, #236]	@ (34181df8 <RCC_PLL_Config+0x1b4>)
34181d0a:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
34181d0e:	f043 0301 	orr.w	r3, r3, #1
34181d12:	f847 3009 	str.w	r3, [r7, r9]
34181d16:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
34181d1a:	f7ff fc8d 	bl	34181638 <HAL_GetTick>
34181d1e:	4604      	mov	r4, r0
34181d20:	6873      	ldr	r3, [r6, #4]
34181d22:	421d      	tst	r5, r3
34181d24:	d19e      	bne.n	34181c64 <RCC_PLL_Config+0x20>
34181d26:	f7ff fc87 	bl	34181638 <HAL_GetTick>
34181d2a:	1b00      	subs	r0, r0, r4
34181d2c:	2801      	cmp	r0, #1
34181d2e:	d9f7      	bls.n	34181d20 <RCC_PLL_Config+0xdc>
34181d30:	2003      	movs	r0, #3
34181d32:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181d36:	684b      	ldr	r3, [r1, #4]
34181d38:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34181d3c:	d04e      	beq.n	34181ddc <RCC_PLL_Config+0x198>
34181d3e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181d42:	d046      	beq.n	34181dd2 <RCC_PLL_Config+0x18e>
34181d44:	2b00      	cmp	r3, #0
34181d46:	d03e      	beq.n	34181dc6 <RCC_PLL_Config+0x182>
34181d48:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181d4c:	4b27      	ldr	r3, [pc, #156]	@ (34181dec <RCC_PLL_Config+0x1a8>)
34181d4e:	4085      	lsls	r5, r0
34181d50:	601d      	str	r5, [r3, #0]
34181d52:	f7ff fc71 	bl	34181638 <HAL_GetTick>
34181d56:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 34181df8 <RCC_PLL_Config+0x1b4>
34181d5a:	4680      	mov	r8, r0
34181d5c:	e005      	b.n	34181d6a <RCC_PLL_Config+0x126>
34181d5e:	f7ff fc6b 	bl	34181638 <HAL_GetTick>
34181d62:	eba0 0308 	sub.w	r3, r0, r8
34181d66:	2b01      	cmp	r3, #1
34181d68:	d8e2      	bhi.n	34181d30 <RCC_PLL_Config+0xec>
34181d6a:	f8d9 3004 	ldr.w	r3, [r9, #4]
34181d6e:	ea35 0303 	bics.w	r3, r5, r3
34181d72:	d0f4      	beq.n	34181d5e <RCC_PLL_Config+0x11a>
34181d74:	59bb      	ldr	r3, [r7, r6]
34181d76:	6862      	ldr	r2, [r4, #4]
34181d78:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
34181d7c:	4313      	orrs	r3, r2
34181d7e:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
34181d82:	51bb      	str	r3, [r7, r6]
34181d84:	e76e      	b.n	34181c64 <RCC_PLL_Config+0x20>
34181d86:	f44f 7480 	mov.w	r4, #256	@ 0x100
34181d8a:	f857 3009 	ldr.w	r3, [r7, r9]
34181d8e:	4084      	lsls	r4, r0
34181d90:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
34181d94:	f847 3009 	str.w	r3, [r7, r9]
34181d98:	4b14      	ldr	r3, [pc, #80]	@ (34181dec <RCC_PLL_Config+0x1a8>)
34181d9a:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 34181df8 <RCC_PLL_Config+0x1b4>
34181d9e:	601c      	str	r4, [r3, #0]
34181da0:	f7ff fc4a 	bl	34181638 <HAL_GetTick>
34181da4:	4605      	mov	r5, r0
34181da6:	e004      	b.n	34181db2 <RCC_PLL_Config+0x16e>
34181da8:	f7ff fc46 	bl	34181638 <HAL_GetTick>
34181dac:	1b43      	subs	r3, r0, r5
34181dae:	2b01      	cmp	r3, #1
34181db0:	d8be      	bhi.n	34181d30 <RCC_PLL_Config+0xec>
34181db2:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181db6:	ea34 0303 	bics.w	r3, r4, r3
34181dba:	d0f5      	beq.n	34181da8 <RCC_PLL_Config+0x164>
34181dbc:	59bb      	ldr	r3, [r7, r6]
34181dbe:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181dc2:	51bb      	str	r3, [r7, r6]
34181dc4:	e74e      	b.n	34181c64 <RCC_PLL_Config+0x20>
34181dc6:	4b0c      	ldr	r3, [pc, #48]	@ (34181df8 <RCC_PLL_Config+0x1b4>)
34181dc8:	685b      	ldr	r3, [r3, #4]
34181dca:	0719      	lsls	r1, r3, #28
34181dcc:	d4bc      	bmi.n	34181d48 <RCC_PLL_Config+0x104>
34181dce:	2001      	movs	r0, #1
34181dd0:	e749      	b.n	34181c66 <RCC_PLL_Config+0x22>
34181dd2:	4b09      	ldr	r3, [pc, #36]	@ (34181df8 <RCC_PLL_Config+0x1b4>)
34181dd4:	685b      	ldr	r3, [r3, #4]
34181dd6:	06db      	lsls	r3, r3, #27
34181dd8:	d4b6      	bmi.n	34181d48 <RCC_PLL_Config+0x104>
34181dda:	e7f8      	b.n	34181dce <RCC_PLL_Config+0x18a>
34181ddc:	4b06      	ldr	r3, [pc, #24]	@ (34181df8 <RCC_PLL_Config+0x1b4>)
34181dde:	685b      	ldr	r3, [r3, #4]
34181de0:	075a      	lsls	r2, r3, #29
34181de2:	d4b1      	bmi.n	34181d48 <RCC_PLL_Config+0x104>
34181de4:	e7f3      	b.n	34181dce <RCC_PLL_Config+0x18a>
34181de6:	bf00      	nop
34181de8:	56028080 	.word	0x56028080
34181dec:	56029000 	.word	0x56029000
34181df0:	56028084 	.word	0x56028084
34181df4:	8c0000ff 	.word	0x8c0000ff
34181df8:	56028000 	.word	0x56028000
34181dfc:	56028088 	.word	0x56028088

34181e00 <HAL_RCC_OscConfig>:
34181e00:	2800      	cmp	r0, #0
34181e02:	f000 8291 	beq.w	34182328 <HAL_RCC_OscConfig+0x528>
34181e06:	4b9a      	ldr	r3, [pc, #616]	@ (34182070 <HAL_RCC_OscConfig+0x270>)
34181e08:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181e0c:	6a1d      	ldr	r5, [r3, #32]
34181e0e:	6a1e      	ldr	r6, [r3, #32]
34181e10:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
34181e14:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34181e18:	b083      	sub	sp, #12
34181e1a:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
34181e1e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34181e22:	4604      	mov	r4, r0
34181e24:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
34181e28:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34181e2c:	685b      	ldr	r3, [r3, #4]
34181e2e:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
34181e32:	9300      	str	r3, [sp, #0]
34181e34:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
34181e38:	9301      	str	r3, [sp, #4]
34181e3a:	6803      	ldr	r3, [r0, #0]
34181e3c:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
34181e40:	07d9      	lsls	r1, r3, #31
34181e42:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
34181e46:	d53c      	bpl.n	34181ec2 <HAL_RCC_OscConfig+0xc2>
34181e48:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34181e4c:	f000 80dd 	beq.w	3418200a <HAL_RCC_OscConfig+0x20a>
34181e50:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
34181e54:	f000 80d9 	beq.w	3418200a <HAL_RCC_OscConfig+0x20a>
34181e58:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
34181e5c:	f000 80d1 	beq.w	34182002 <HAL_RCC_OscConfig+0x202>
34181e60:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
34181e64:	f000 8276 	beq.w	34182354 <HAL_RCC_OscConfig+0x554>
34181e68:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
34181e6c:	f000 82f1 	beq.w	34182452 <HAL_RCC_OscConfig+0x652>
34181e70:	9b01      	ldr	r3, [sp, #4]
34181e72:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181e76:	f000 82f1 	beq.w	3418245c <HAL_RCC_OscConfig+0x65c>
34181e7a:	6863      	ldr	r3, [r4, #4]
34181e7c:	2b10      	cmp	r3, #16
34181e7e:	f000 833e 	beq.w	341824fe <HAL_RCC_OscConfig+0x6fe>
34181e82:	2b00      	cmp	r3, #0
34181e84:	f040 827c 	bne.w	34182380 <HAL_RCC_OscConfig+0x580>
34181e88:	2210      	movs	r2, #16
34181e8a:	4b7a      	ldr	r3, [pc, #488]	@ (34182074 <HAL_RCC_OscConfig+0x274>)
34181e8c:	601a      	str	r2, [r3, #0]
34181e8e:	4a78      	ldr	r2, [pc, #480]	@ (34182070 <HAL_RCC_OscConfig+0x270>)
34181e90:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34181e92:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
34181e96:	6553      	str	r3, [r2, #84]	@ 0x54
34181e98:	f7ff fbce 	bl	34181638 <HAL_GetTick>
34181e9c:	6863      	ldr	r3, [r4, #4]
34181e9e:	4681      	mov	r9, r0
34181ea0:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 34182070 <HAL_RCC_OscConfig+0x270>
34181ea4:	2b00      	cmp	r3, #0
34181ea6:	f000 8266 	beq.w	34182376 <HAL_RCC_OscConfig+0x576>
34181eaa:	e005      	b.n	34181eb8 <HAL_RCC_OscConfig+0xb8>
34181eac:	f7ff fbc4 	bl	34181638 <HAL_GetTick>
34181eb0:	eba0 0009 	sub.w	r0, r0, r9
34181eb4:	2864      	cmp	r0, #100	@ 0x64
34181eb6:	d83c      	bhi.n	34181f32 <HAL_RCC_OscConfig+0x132>
34181eb8:	f8da 3004 	ldr.w	r3, [sl, #4]
34181ebc:	06db      	lsls	r3, r3, #27
34181ebe:	d5f5      	bpl.n	34181eac <HAL_RCC_OscConfig+0xac>
34181ec0:	6823      	ldr	r3, [r4, #0]
34181ec2:	0799      	lsls	r1, r3, #30
34181ec4:	d439      	bmi.n	34181f3a <HAL_RCC_OscConfig+0x13a>
34181ec6:	06d9      	lsls	r1, r3, #27
34181ec8:	d553      	bpl.n	34181f72 <HAL_RCC_OscConfig+0x172>
34181eca:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34181ece:	f000 8189 	beq.w	341821e4 <HAL_RCC_OscConfig+0x3e4>
34181ed2:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
34181ed6:	f000 8185 	beq.w	341821e4 <HAL_RCC_OscConfig+0x3e4>
34181eda:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
34181ede:	f000 817d 	beq.w	341821dc <HAL_RCC_OscConfig+0x3dc>
34181ee2:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
34181ee6:	f000 830e 	beq.w	34182506 <HAL_RCC_OscConfig+0x706>
34181eea:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
34181eee:	f000 8288 	beq.w	34182402 <HAL_RCC_OscConfig+0x602>
34181ef2:	9a01      	ldr	r2, [sp, #4]
34181ef4:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34181ef8:	f000 8288 	beq.w	3418240c <HAL_RCC_OscConfig+0x60c>
34181efc:	69e3      	ldr	r3, [r4, #28]
34181efe:	2b00      	cmp	r3, #0
34181f00:	f000 832c 	beq.w	3418255c <HAL_RCC_OscConfig+0x75c>
34181f04:	2204      	movs	r2, #4
34181f06:	4f5a      	ldr	r7, [pc, #360]	@ (34182070 <HAL_RCC_OscConfig+0x270>)
34181f08:	6a21      	ldr	r1, [r4, #32]
34181f0a:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34181f0c:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
34181f10:	430b      	orrs	r3, r1
34181f12:	647b      	str	r3, [r7, #68]	@ 0x44
34181f14:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
34181f18:	f7ff fb8e 	bl	34181638 <HAL_GetTick>
34181f1c:	4680      	mov	r8, r0
34181f1e:	687b      	ldr	r3, [r7, #4]
34181f20:	075a      	lsls	r2, r3, #29
34181f22:	f100 8329 	bmi.w	34182578 <HAL_RCC_OscConfig+0x778>
34181f26:	f7ff fb87 	bl	34181638 <HAL_GetTick>
34181f2a:	eba0 0308 	sub.w	r3, r0, r8
34181f2e:	2b01      	cmp	r3, #1
34181f30:	d9f5      	bls.n	34181f1e <HAL_RCC_OscConfig+0x11e>
34181f32:	2003      	movs	r0, #3
34181f34:	b003      	add	sp, #12
34181f36:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181f3a:	b13d      	cbz	r5, 34181f4c <HAL_RCC_OscConfig+0x14c>
34181f3c:	b136      	cbz	r6, 34181f4c <HAL_RCC_OscConfig+0x14c>
34181f3e:	2f00      	cmp	r7, #0
34181f40:	f040 81bd 	bne.w	341822be <HAL_RCC_OscConfig+0x4be>
34181f44:	9a00      	ldr	r2, [sp, #0]
34181f46:	05d2      	lsls	r2, r2, #23
34181f48:	f140 81b9 	bpl.w	341822be <HAL_RCC_OscConfig+0x4be>
34181f4c:	68e2      	ldr	r2, [r4, #12]
34181f4e:	2a00      	cmp	r2, #0
34181f50:	d05d      	beq.n	3418200e <HAL_RCC_OscConfig+0x20e>
34181f52:	4947      	ldr	r1, [pc, #284]	@ (34182070 <HAL_RCC_OscConfig+0x270>)
34181f54:	6920      	ldr	r0, [r4, #16]
34181f56:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34181f58:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
34181f5c:	4302      	orrs	r2, r0
34181f5e:	648a      	str	r2, [r1, #72]	@ 0x48
34181f60:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34181f62:	6960      	ldr	r0, [r4, #20]
34181f64:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
34181f68:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34181f6c:	648a      	str	r2, [r1, #72]	@ 0x48
34181f6e:	06d9      	lsls	r1, r3, #27
34181f70:	d4ab      	bmi.n	34181eca <HAL_RCC_OscConfig+0xca>
34181f72:	071f      	lsls	r7, r3, #28
34181f74:	d516      	bpl.n	34181fa4 <HAL_RCC_OscConfig+0x1a4>
34181f76:	69a3      	ldr	r3, [r4, #24]
34181f78:	2b00      	cmp	r3, #0
34181f7a:	f000 81d7 	beq.w	3418232c <HAL_RCC_OscConfig+0x52c>
34181f7e:	2301      	movs	r3, #1
34181f80:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 34182070 <HAL_RCC_OscConfig+0x270>
34181f84:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
34181f88:	f7ff fb56 	bl	34181638 <HAL_GetTick>
34181f8c:	4607      	mov	r7, r0
34181f8e:	e004      	b.n	34181f9a <HAL_RCC_OscConfig+0x19a>
34181f90:	f7ff fb52 	bl	34181638 <HAL_GetTick>
34181f94:	1bc0      	subs	r0, r0, r7
34181f96:	2801      	cmp	r0, #1
34181f98:	d8cb      	bhi.n	34181f32 <HAL_RCC_OscConfig+0x132>
34181f9a:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181f9e:	07d8      	lsls	r0, r3, #31
34181fa0:	d5f6      	bpl.n	34181f90 <HAL_RCC_OscConfig+0x190>
34181fa2:	6823      	ldr	r3, [r4, #0]
34181fa4:	075a      	lsls	r2, r3, #29
34181fa6:	d536      	bpl.n	34182016 <HAL_RCC_OscConfig+0x216>
34181fa8:	68a3      	ldr	r3, [r4, #8]
34181faa:	2b02      	cmp	r3, #2
34181fac:	f000 824d 	beq.w	3418244a <HAL_RCC_OscConfig+0x64a>
34181fb0:	2b00      	cmp	r3, #0
34181fb2:	f000 8168 	beq.w	34182286 <HAL_RCC_OscConfig+0x486>
34181fb6:	f248 0202 	movw	r2, #32770	@ 0x8002
34181fba:	4293      	cmp	r3, r2
34181fbc:	f000 82eb 	beq.w	34182596 <HAL_RCC_OscConfig+0x796>
34181fc0:	4a2d      	ldr	r2, [pc, #180]	@ (34182078 <HAL_RCC_OscConfig+0x278>)
34181fc2:	2102      	movs	r1, #2
34181fc4:	4293      	cmp	r3, r2
34181fc6:	f000 82f3 	beq.w	341825b0 <HAL_RCC_OscConfig+0x7b0>
34181fca:	4a2a      	ldr	r2, [pc, #168]	@ (34182074 <HAL_RCC_OscConfig+0x274>)
34181fcc:	4b28      	ldr	r3, [pc, #160]	@ (34182070 <HAL_RCC_OscConfig+0x270>)
34181fce:	6011      	str	r1, [r2, #0]
34181fd0:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34181fd2:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
34181fd6:	641a      	str	r2, [r3, #64]	@ 0x40
34181fd8:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34181fda:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34181fde:	641a      	str	r2, [r3, #64]	@ 0x40
34181fe0:	f7ff fb2a 	bl	34181638 <HAL_GetTick>
34181fe4:	4607      	mov	r7, r0
34181fe6:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 34182070 <HAL_RCC_OscConfig+0x270>
34181fea:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181fee:	079b      	lsls	r3, r3, #30
34181ff0:	d411      	bmi.n	34182016 <HAL_RCC_OscConfig+0x216>
34181ff2:	f7ff fb21 	bl	34181638 <HAL_GetTick>
34181ff6:	f241 3388 	movw	r3, #5000	@ 0x1388
34181ffa:	1bc0      	subs	r0, r0, r7
34181ffc:	4298      	cmp	r0, r3
34181ffe:	d9f4      	bls.n	34181fea <HAL_RCC_OscConfig+0x1ea>
34182000:	e797      	b.n	34181f32 <HAL_RCC_OscConfig+0x132>
34182002:	9b00      	ldr	r3, [sp, #0]
34182004:	05da      	lsls	r2, r3, #23
34182006:	f57f af2b 	bpl.w	34181e60 <HAL_RCC_OscConfig+0x60>
3418200a:	6863      	ldr	r3, [r4, #4]
3418200c:	b9a3      	cbnz	r3, 34182038 <HAL_RCC_OscConfig+0x238>
3418200e:	2001      	movs	r0, #1
34182010:	b003      	add	sp, #12
34182012:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182016:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34182018:	bb82      	cbnz	r2, 3418207c <HAL_RCC_OscConfig+0x27c>
3418201a:	6c62      	ldr	r2, [r4, #68]	@ 0x44
3418201c:	2a00      	cmp	r2, #0
3418201e:	d161      	bne.n	341820e4 <HAL_RCC_OscConfig+0x2e4>
34182020:	6e22      	ldr	r2, [r4, #96]	@ 0x60
34182022:	2a00      	cmp	r2, #0
34182024:	f040 809c 	bne.w	34182160 <HAL_RCC_OscConfig+0x360>
34182028:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
3418202a:	2a00      	cmp	r2, #0
3418202c:	f040 80ea 	bne.w	34182204 <HAL_RCC_OscConfig+0x404>
34182030:	2000      	movs	r0, #0
34182032:	b003      	add	sp, #12
34182034:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182038:	f7ff fafe 	bl	34181638 <HAL_GetTick>
3418203c:	f8df a030 	ldr.w	sl, [pc, #48]	@ 34182070 <HAL_RCC_OscConfig+0x270>
34182040:	4681      	mov	r9, r0
34182042:	e006      	b.n	34182052 <HAL_RCC_OscConfig+0x252>
34182044:	f7ff faf8 	bl	34181638 <HAL_GetTick>
34182048:	eba0 0009 	sub.w	r0, r0, r9
3418204c:	2864      	cmp	r0, #100	@ 0x64
3418204e:	f63f af70 	bhi.w	34181f32 <HAL_RCC_OscConfig+0x132>
34182052:	f8da 3004 	ldr.w	r3, [sl, #4]
34182056:	06da      	lsls	r2, r3, #27
34182058:	d5f4      	bpl.n	34182044 <HAL_RCC_OscConfig+0x244>
3418205a:	f7ff faed 	bl	34181638 <HAL_GetTick>
3418205e:	4681      	mov	r9, r0
34182060:	f7ff faea 	bl	34181638 <HAL_GetTick>
34182064:	eba0 0009 	sub.w	r0, r0, r9
34182068:	2801      	cmp	r0, #1
3418206a:	d9f9      	bls.n	34182060 <HAL_RCC_OscConfig+0x260>
3418206c:	e728      	b.n	34181ec0 <HAL_RCC_OscConfig+0xc0>
3418206e:	bf00      	nop
34182070:	56028000 	.word	0x56028000
34182074:	56029000 	.word	0x56029000
34182078:	00018002 	.word	0x00018002
3418207c:	4fb8      	ldr	r7, [pc, #736]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
3418207e:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
34182080:	6b20      	ldr	r0, [r4, #48]	@ 0x30
34182082:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
34182086:	021b      	lsls	r3, r3, #8
34182088:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
3418208c:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
3418208e:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182092:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182096:	4303      	orrs	r3, r0
34182098:	4299      	cmp	r1, r3
3418209a:	f000 81e4 	beq.w	34182466 <HAL_RCC_OscConfig+0x666>
3418209e:	4bb0      	ldr	r3, [pc, #704]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
341820a0:	685b      	ldr	r3, [r3, #4]
341820a2:	4baf      	ldr	r3, [pc, #700]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
341820a4:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341820a8:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
341820ac:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341820b0:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
341820b4:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341820b8:	f000 81ad 	beq.w	34182416 <HAL_RCC_OscConfig+0x616>
341820bc:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341820c0:	d108      	bne.n	341820d4 <HAL_RCC_OscConfig+0x2d4>
341820c2:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
341820c6:	d0a2      	beq.n	3418200e <HAL_RCC_OscConfig+0x20e>
341820c8:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
341820cc:	d09f      	beq.n	3418200e <HAL_RCC_OscConfig+0x20e>
341820ce:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
341820d2:	d09c      	beq.n	3418200e <HAL_RCC_OscConfig+0x20e>
341820d4:	2000      	movs	r0, #0
341820d6:	f104 0128 	add.w	r1, r4, #40	@ 0x28
341820da:	f7ff fdb3 	bl	34181c44 <RCC_PLL_Config>
341820de:	2800      	cmp	r0, #0
341820e0:	d09b      	beq.n	3418201a <HAL_RCC_OscConfig+0x21a>
341820e2:	e794      	b.n	3418200e <HAL_RCC_OscConfig+0x20e>
341820e4:	4f9e      	ldr	r7, [pc, #632]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
341820e6:	6d63      	ldr	r3, [r4, #84]	@ 0x54
341820e8:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
341820ea:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
341820ee:	021b      	lsls	r3, r3, #8
341820f0:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341820f4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341820f6:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341820fa:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341820fe:	4303      	orrs	r3, r0
34182100:	4299      	cmp	r1, r3
34182102:	f000 81d6 	beq.w	341824b2 <HAL_RCC_OscConfig+0x6b2>
34182106:	4b96      	ldr	r3, [pc, #600]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
34182108:	685b      	ldr	r3, [r3, #4]
3418210a:	4b95      	ldr	r3, [pc, #596]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
3418210c:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182110:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182114:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182118:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
3418211c:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182120:	f000 817e 	beq.w	34182420 <HAL_RCC_OscConfig+0x620>
34182124:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182128:	d111      	bne.n	3418214e <HAL_RCC_OscConfig+0x34e>
3418212a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
3418212e:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182132:	f43f af6c 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
34182136:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
3418213a:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
3418213e:	f43f af66 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
34182142:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182146:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418214a:	f43f af60 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
3418214e:	2001      	movs	r0, #1
34182150:	f104 0144 	add.w	r1, r4, #68	@ 0x44
34182154:	f7ff fd76 	bl	34181c44 <RCC_PLL_Config>
34182158:	2800      	cmp	r0, #0
3418215a:	f43f af61 	beq.w	34182020 <HAL_RCC_OscConfig+0x220>
3418215e:	e756      	b.n	3418200e <HAL_RCC_OscConfig+0x20e>
34182160:	4f7f      	ldr	r7, [pc, #508]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
34182162:	6f23      	ldr	r3, [r4, #112]	@ 0x70
34182164:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34182166:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
3418216a:	021b      	lsls	r3, r3, #8
3418216c:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182170:	6e60      	ldr	r0, [r4, #100]	@ 0x64
34182172:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182176:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
3418217a:	4303      	orrs	r3, r0
3418217c:	4299      	cmp	r1, r3
3418217e:	f000 81c7 	beq.w	34182510 <HAL_RCC_OscConfig+0x710>
34182182:	4b77      	ldr	r3, [pc, #476]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
34182184:	685b      	ldr	r3, [r3, #4]
34182186:	4b76      	ldr	r3, [pc, #472]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
34182188:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
3418218c:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182190:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182194:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182198:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
3418219c:	f000 8147 	beq.w	3418242e <HAL_RCC_OscConfig+0x62e>
341821a0:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341821a4:	d111      	bne.n	341821ca <HAL_RCC_OscConfig+0x3ca>
341821a6:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341821aa:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
341821ae:	f43f af2e 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
341821b2:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
341821b6:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341821ba:	f43f af28 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
341821be:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341821c2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341821c6:	f43f af22 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
341821ca:	2002      	movs	r0, #2
341821cc:	f104 0160 	add.w	r1, r4, #96	@ 0x60
341821d0:	f7ff fd38 	bl	34181c44 <RCC_PLL_Config>
341821d4:	2800      	cmp	r0, #0
341821d6:	f43f af27 	beq.w	34182028 <HAL_RCC_OscConfig+0x228>
341821da:	e718      	b.n	3418200e <HAL_RCC_OscConfig+0x20e>
341821dc:	9a00      	ldr	r2, [sp, #0]
341821de:	05d2      	lsls	r2, r2, #23
341821e0:	f57f ae7f 	bpl.w	34181ee2 <HAL_RCC_OscConfig+0xe2>
341821e4:	69e2      	ldr	r2, [r4, #28]
341821e6:	2a00      	cmp	r2, #0
341821e8:	f43f af11 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
341821ec:	495c      	ldr	r1, [pc, #368]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
341821ee:	6a60      	ldr	r0, [r4, #36]	@ 0x24
341821f0:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
341821f2:	071f      	lsls	r7, r3, #28
341821f4:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
341821f8:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
341821fc:	644a      	str	r2, [r1, #68]	@ 0x44
341821fe:	f57f aed1 	bpl.w	34181fa4 <HAL_RCC_OscConfig+0x1a4>
34182202:	e6b8      	b.n	34181f76 <HAL_RCC_OscConfig+0x176>
34182204:	4f56      	ldr	r7, [pc, #344]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
34182206:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
3418220a:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
3418220e:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
34182212:	021b      	lsls	r3, r3, #8
34182214:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182218:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
3418221c:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182220:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182224:	4303      	orrs	r3, r0
34182226:	4299      	cmp	r1, r3
34182228:	f000 80bc 	beq.w	341823a4 <HAL_RCC_OscConfig+0x5a4>
3418222c:	4b4c      	ldr	r3, [pc, #304]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
3418222e:	685b      	ldr	r3, [r3, #4]
34182230:	4b4b      	ldr	r3, [pc, #300]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
34182232:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182236:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
3418223a:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
3418223e:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182242:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182246:	f000 80f9 	beq.w	3418243c <HAL_RCC_OscConfig+0x63c>
3418224a:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
3418224e:	d111      	bne.n	34182274 <HAL_RCC_OscConfig+0x474>
34182250:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182254:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34182258:	f43f aed9 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
3418225c:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182260:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182264:	f43f aed3 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
34182268:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418226c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182270:	f43f aecd 	beq.w	3418200e <HAL_RCC_OscConfig+0x20e>
34182274:	2003      	movs	r0, #3
34182276:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
3418227a:	f7ff fce3 	bl	34181c44 <RCC_PLL_Config>
3418227e:	3800      	subs	r0, #0
34182280:	bf18      	it	ne
34182282:	2001      	movne	r0, #1
34182284:	e6c4      	b.n	34182010 <HAL_RCC_OscConfig+0x210>
34182286:	2202      	movs	r2, #2
34182288:	4b36      	ldr	r3, [pc, #216]	@ (34182364 <HAL_RCC_OscConfig+0x564>)
3418228a:	4f35      	ldr	r7, [pc, #212]	@ (34182360 <HAL_RCC_OscConfig+0x560>)
3418228c:	601a      	str	r2, [r3, #0]
3418228e:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182290:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
34182294:	643b      	str	r3, [r7, #64]	@ 0x40
34182296:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182298:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
3418229c:	643b      	str	r3, [r7, #64]	@ 0x40
3418229e:	f7ff f9cb 	bl	34181638 <HAL_GetTick>
341822a2:	4680      	mov	r8, r0
341822a4:	687b      	ldr	r3, [r7, #4]
341822a6:	0798      	lsls	r0, r3, #30
341822a8:	f57f aeb5 	bpl.w	34182016 <HAL_RCC_OscConfig+0x216>
341822ac:	f7ff f9c4 	bl	34181638 <HAL_GetTick>
341822b0:	f241 3388 	movw	r3, #5000	@ 0x1388
341822b4:	eba0 0008 	sub.w	r0, r0, r8
341822b8:	4298      	cmp	r0, r3
341822ba:	d9f3      	bls.n	341822a4 <HAL_RCC_OscConfig+0x4a4>
341822bc:	e639      	b.n	34181f32 <HAL_RCC_OscConfig+0x132>
341822be:	f1b8 0f00 	cmp.w	r8, #0
341822c2:	f000 8099 	beq.w	341823f8 <HAL_RCC_OscConfig+0x5f8>
341822c6:	f1bb 0f00 	cmp.w	fp, #0
341822ca:	d103      	bne.n	341822d4 <HAL_RCC_OscConfig+0x4d4>
341822cc:	9a00      	ldr	r2, [sp, #0]
341822ce:	0551      	lsls	r1, r2, #21
341822d0:	f53f ae3c 	bmi.w	34181f4c <HAL_RCC_OscConfig+0x14c>
341822d4:	9a01      	ldr	r2, [sp, #4]
341822d6:	b91a      	cbnz	r2, 341822e0 <HAL_RCC_OscConfig+0x4e0>
341822d8:	9a00      	ldr	r2, [sp, #0]
341822da:	0512      	lsls	r2, r2, #20
341822dc:	f53f ae36 	bmi.w	34181f4c <HAL_RCC_OscConfig+0x14c>
341822e0:	68e3      	ldr	r3, [r4, #12]
341822e2:	2b00      	cmp	r3, #0
341822e4:	f000 8170 	beq.w	341825c8 <HAL_RCC_OscConfig+0x7c8>
341822e8:	2308      	movs	r3, #8
341822ea:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 34182360 <HAL_RCC_OscConfig+0x560>
341822ee:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
341822f2:	f7ff f9a1 	bl	34181638 <HAL_GetTick>
341822f6:	4682      	mov	sl, r0
341822f8:	f8d9 3004 	ldr.w	r3, [r9, #4]
341822fc:	071b      	lsls	r3, r3, #28
341822fe:	f140 8171 	bpl.w	341825e4 <HAL_RCC_OscConfig+0x7e4>
34182302:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182306:	6922      	ldr	r2, [r4, #16]
34182308:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
3418230c:	4313      	orrs	r3, r2
3418230e:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182312:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182316:	6962      	ldr	r2, [r4, #20]
34182318:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
3418231c:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182320:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182324:	6823      	ldr	r3, [r4, #0]
34182326:	e5ce      	b.n	34181ec6 <HAL_RCC_OscConfig+0xc6>
34182328:	2001      	movs	r0, #1
3418232a:	4770      	bx	lr
3418232c:	2201      	movs	r2, #1
3418232e:	4b0d      	ldr	r3, [pc, #52]	@ (34182364 <HAL_RCC_OscConfig+0x564>)
34182330:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 34182360 <HAL_RCC_OscConfig+0x560>
34182334:	601a      	str	r2, [r3, #0]
34182336:	f7ff f97f 	bl	34181638 <HAL_GetTick>
3418233a:	4607      	mov	r7, r0
3418233c:	e005      	b.n	3418234a <HAL_RCC_OscConfig+0x54a>
3418233e:	f7ff f97b 	bl	34181638 <HAL_GetTick>
34182342:	1bc0      	subs	r0, r0, r7
34182344:	2801      	cmp	r0, #1
34182346:	f63f adf4 	bhi.w	34181f32 <HAL_RCC_OscConfig+0x132>
3418234a:	f8d8 3004 	ldr.w	r3, [r8, #4]
3418234e:	07d9      	lsls	r1, r3, #31
34182350:	d4f5      	bmi.n	3418233e <HAL_RCC_OscConfig+0x53e>
34182352:	e626      	b.n	34181fa2 <HAL_RCC_OscConfig+0x1a2>
34182354:	9b00      	ldr	r3, [sp, #0]
34182356:	059b      	lsls	r3, r3, #22
34182358:	f53f ae57 	bmi.w	3418200a <HAL_RCC_OscConfig+0x20a>
3418235c:	e584      	b.n	34181e68 <HAL_RCC_OscConfig+0x68>
3418235e:	bf00      	nop
34182360:	56028000 	.word	0x56028000
34182364:	56029000 	.word	0x56029000
34182368:	f7ff f966 	bl	34181638 <HAL_GetTick>
3418236c:	eba0 0009 	sub.w	r0, r0, r9
34182370:	2864      	cmp	r0, #100	@ 0x64
34182372:	f63f adde 	bhi.w	34181f32 <HAL_RCC_OscConfig+0x132>
34182376:	f8da 3004 	ldr.w	r3, [sl, #4]
3418237a:	06d8      	lsls	r0, r3, #27
3418237c:	d4f4      	bmi.n	34182368 <HAL_RCC_OscConfig+0x568>
3418237e:	e59f      	b.n	34181ec0 <HAL_RCC_OscConfig+0xc0>
34182380:	f248 0210 	movw	r2, #32784	@ 0x8010
34182384:	4293      	cmp	r3, r2
34182386:	f000 813c 	beq.w	34182602 <HAL_RCC_OscConfig+0x802>
3418238a:	4aaf      	ldr	r2, [pc, #700]	@ (34182648 <HAL_RCC_OscConfig+0x848>)
3418238c:	4293      	cmp	r3, r2
3418238e:	f47f ad7b 	bne.w	34181e88 <HAL_RCC_OscConfig+0x88>
34182392:	2110      	movs	r1, #16
34182394:	4bad      	ldr	r3, [pc, #692]	@ (3418264c <HAL_RCC_OscConfig+0x84c>)
34182396:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182398:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
3418239c:	655a      	str	r2, [r3, #84]	@ 0x54
3418239e:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341823a2:	e579      	b.n	34181e98 <HAL_RCC_OscConfig+0x98>
341823a4:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
341823a8:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
341823ac:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
341823b0:	428b      	cmp	r3, r1
341823b2:	f47f af3b 	bne.w	3418222c <HAL_RCC_OscConfig+0x42c>
341823b6:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
341823ba:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
341823be:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
341823c2:	061b      	lsls	r3, r3, #24
341823c4:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341823c8:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341823cc:	4299      	cmp	r1, r3
341823ce:	f47f af2d 	bne.w	3418222c <HAL_RCC_OscConfig+0x42c>
341823d2:	687b      	ldr	r3, [r7, #4]
341823d4:	0518      	lsls	r0, r3, #20
341823d6:	f100 818d 	bmi.w	341826f4 <HAL_RCC_OscConfig+0x8f4>
341823da:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
341823de:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
341823e2:	687b      	ldr	r3, [r7, #4]
341823e4:	f040 8166 	bne.w	341826b4 <HAL_RCC_OscConfig+0x8b4>
341823e8:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341823ec:	f040 81be 	bne.w	3418276c <HAL_RCC_OscConfig+0x96c>
341823f0:	2a01      	cmp	r2, #1
341823f2:	f43f ae1d 	beq.w	34182030 <HAL_RCC_OscConfig+0x230>
341823f6:	e71b      	b.n	34182230 <HAL_RCC_OscConfig+0x430>
341823f8:	9a00      	ldr	r2, [sp, #0]
341823fa:	0590      	lsls	r0, r2, #22
341823fc:	f53f ada6 	bmi.w	34181f4c <HAL_RCC_OscConfig+0x14c>
34182400:	e761      	b.n	341822c6 <HAL_RCC_OscConfig+0x4c6>
34182402:	9a00      	ldr	r2, [sp, #0]
34182404:	0550      	lsls	r0, r2, #21
34182406:	f53f aeed 	bmi.w	341821e4 <HAL_RCC_OscConfig+0x3e4>
3418240a:	e572      	b.n	34181ef2 <HAL_RCC_OscConfig+0xf2>
3418240c:	9a00      	ldr	r2, [sp, #0]
3418240e:	0511      	lsls	r1, r2, #20
34182410:	f57f ad74 	bpl.w	34181efc <HAL_RCC_OscConfig+0xfc>
34182414:	e6e6      	b.n	341821e4 <HAL_RCC_OscConfig+0x3e4>
34182416:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
3418241a:	f47f ae4f 	bne.w	341820bc <HAL_RCC_OscConfig+0x2bc>
3418241e:	e5f6      	b.n	3418200e <HAL_RCC_OscConfig+0x20e>
34182420:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182424:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
34182428:	f47f ae7c 	bne.w	34182124 <HAL_RCC_OscConfig+0x324>
3418242c:	e5ef      	b.n	3418200e <HAL_RCC_OscConfig+0x20e>
3418242e:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182432:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34182436:	f47f aeb3 	bne.w	341821a0 <HAL_RCC_OscConfig+0x3a0>
3418243a:	e5e8      	b.n	3418200e <HAL_RCC_OscConfig+0x20e>
3418243c:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182440:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182444:	f47f af01 	bne.w	3418224a <HAL_RCC_OscConfig+0x44a>
34182448:	e5e1      	b.n	3418200e <HAL_RCC_OscConfig+0x20e>
3418244a:	4a80      	ldr	r2, [pc, #512]	@ (3418264c <HAL_RCC_OscConfig+0x84c>)
3418244c:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182450:	e5c6      	b.n	34181fe0 <HAL_RCC_OscConfig+0x1e0>
34182452:	9b00      	ldr	r3, [sp, #0]
34182454:	0558      	lsls	r0, r3, #21
34182456:	f53f add8 	bmi.w	3418200a <HAL_RCC_OscConfig+0x20a>
3418245a:	e509      	b.n	34181e70 <HAL_RCC_OscConfig+0x70>
3418245c:	9b00      	ldr	r3, [sp, #0]
3418245e:	0519      	lsls	r1, r3, #20
34182460:	f57f ad0b 	bpl.w	34181e7a <HAL_RCC_OscConfig+0x7a>
34182464:	e5d1      	b.n	3418200a <HAL_RCC_OscConfig+0x20a>
34182466:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
3418246a:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418246c:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182470:	428b      	cmp	r3, r1
34182472:	f47f ae14 	bne.w	3418209e <HAL_RCC_OscConfig+0x29e>
34182476:	6c23      	ldr	r3, [r4, #64]	@ 0x40
34182478:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
3418247c:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
3418247e:	061b      	lsls	r3, r3, #24
34182480:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182484:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182488:	4299      	cmp	r1, r3
3418248a:	f47f ae08 	bne.w	3418209e <HAL_RCC_OscConfig+0x29e>
3418248e:	687b      	ldr	r3, [r7, #4]
34182490:	05d9      	lsls	r1, r3, #23
34182492:	f100 80f0 	bmi.w	34182676 <HAL_RCC_OscConfig+0x876>
34182496:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
3418249a:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
3418249e:	687b      	ldr	r3, [r7, #4]
341824a0:	f040 80e3 	bne.w	3418266a <HAL_RCC_OscConfig+0x86a>
341824a4:	05d8      	lsls	r0, r3, #23
341824a6:	f100 8149 	bmi.w	3418273c <HAL_RCC_OscConfig+0x93c>
341824aa:	2a01      	cmp	r2, #1
341824ac:	f43f adb5 	beq.w	3418201a <HAL_RCC_OscConfig+0x21a>
341824b0:	e5f7      	b.n	341820a2 <HAL_RCC_OscConfig+0x2a2>
341824b2:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
341824b6:	6d21      	ldr	r1, [r4, #80]	@ 0x50
341824b8:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
341824bc:	428b      	cmp	r3, r1
341824be:	f47f ae22 	bne.w	34182106 <HAL_RCC_OscConfig+0x306>
341824c2:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
341824c4:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
341824c8:	6da0      	ldr	r0, [r4, #88]	@ 0x58
341824ca:	061b      	lsls	r3, r3, #24
341824cc:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341824d0:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341824d4:	4299      	cmp	r1, r3
341824d6:	f47f ae16 	bne.w	34182106 <HAL_RCC_OscConfig+0x306>
341824da:	687b      	ldr	r3, [r7, #4]
341824dc:	059b      	lsls	r3, r3, #22
341824de:	f100 80a4 	bmi.w	3418262a <HAL_RCC_OscConfig+0x82a>
341824e2:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
341824e6:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
341824ea:	687b      	ldr	r3, [r7, #4]
341824ec:	f040 8096 	bne.w	3418261c <HAL_RCC_OscConfig+0x81c>
341824f0:	059f      	lsls	r7, r3, #22
341824f2:	f100 811c 	bmi.w	3418272e <HAL_RCC_OscConfig+0x92e>
341824f6:	2a01      	cmp	r2, #1
341824f8:	f43f ad92 	beq.w	34182020 <HAL_RCC_OscConfig+0x220>
341824fc:	e605      	b.n	3418210a <HAL_RCC_OscConfig+0x30a>
341824fe:	4a53      	ldr	r2, [pc, #332]	@ (3418264c <HAL_RCC_OscConfig+0x84c>)
34182500:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182504:	e4c8      	b.n	34181e98 <HAL_RCC_OscConfig+0x98>
34182506:	9a00      	ldr	r2, [sp, #0]
34182508:	0597      	lsls	r7, r2, #22
3418250a:	f53f ae6b 	bmi.w	341821e4 <HAL_RCC_OscConfig+0x3e4>
3418250e:	e4ec      	b.n	34181eea <HAL_RCC_OscConfig+0xea>
34182510:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
34182514:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
34182516:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
3418251a:	428b      	cmp	r3, r1
3418251c:	f47f ae31 	bne.w	34182182 <HAL_RCC_OscConfig+0x382>
34182520:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
34182522:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
34182526:	6f60      	ldr	r0, [r4, #116]	@ 0x74
34182528:	061b      	lsls	r3, r3, #24
3418252a:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
3418252e:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182532:	4299      	cmp	r1, r3
34182534:	f47f ae25 	bne.w	34182182 <HAL_RCC_OscConfig+0x382>
34182538:	687b      	ldr	r3, [r7, #4]
3418253a:	055b      	lsls	r3, r3, #21
3418253c:	f100 80c1 	bmi.w	341826c2 <HAL_RCC_OscConfig+0x8c2>
34182540:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182544:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182548:	687b      	ldr	r3, [r7, #4]
3418254a:	f040 80ad 	bne.w	341826a8 <HAL_RCC_OscConfig+0x8a8>
3418254e:	055f      	lsls	r7, r3, #21
34182550:	f100 80ef 	bmi.w	34182732 <HAL_RCC_OscConfig+0x932>
34182554:	2a01      	cmp	r2, #1
34182556:	f43f ad67 	beq.w	34182028 <HAL_RCC_OscConfig+0x228>
3418255a:	e614      	b.n	34182186 <HAL_RCC_OscConfig+0x386>
3418255c:	2204      	movs	r2, #4
3418255e:	4b3c      	ldr	r3, [pc, #240]	@ (34182650 <HAL_RCC_OscConfig+0x850>)
34182560:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 3418264c <HAL_RCC_OscConfig+0x84c>
34182564:	601a      	str	r2, [r3, #0]
34182566:	f7ff f867 	bl	34181638 <HAL_GetTick>
3418256a:	4607      	mov	r7, r0
3418256c:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182570:	075b      	lsls	r3, r3, #29
34182572:	d40a      	bmi.n	3418258a <HAL_RCC_OscConfig+0x78a>
34182574:	6823      	ldr	r3, [r4, #0]
34182576:	e4fc      	b.n	34181f72 <HAL_RCC_OscConfig+0x172>
34182578:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
3418257a:	6a62      	ldr	r2, [r4, #36]	@ 0x24
3418257c:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
34182580:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182584:	647b      	str	r3, [r7, #68]	@ 0x44
34182586:	6823      	ldr	r3, [r4, #0]
34182588:	e4f3      	b.n	34181f72 <HAL_RCC_OscConfig+0x172>
3418258a:	f7ff f855 	bl	34181638 <HAL_GetTick>
3418258e:	1bc3      	subs	r3, r0, r7
34182590:	2b01      	cmp	r3, #1
34182592:	d9eb      	bls.n	3418256c <HAL_RCC_OscConfig+0x76c>
34182594:	e4cd      	b.n	34181f32 <HAL_RCC_OscConfig+0x132>
34182596:	2102      	movs	r1, #2
34182598:	4b2c      	ldr	r3, [pc, #176]	@ (3418264c <HAL_RCC_OscConfig+0x84c>)
3418259a:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
3418259c:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341825a0:	641a      	str	r2, [r3, #64]	@ 0x40
341825a2:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341825a4:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
341825a8:	641a      	str	r2, [r3, #64]	@ 0x40
341825aa:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341825ae:	e517      	b.n	34181fe0 <HAL_RCC_OscConfig+0x1e0>
341825b0:	4b26      	ldr	r3, [pc, #152]	@ (3418264c <HAL_RCC_OscConfig+0x84c>)
341825b2:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341825b4:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341825b8:	641a      	str	r2, [r3, #64]	@ 0x40
341825ba:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341825bc:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
341825c0:	641a      	str	r2, [r3, #64]	@ 0x40
341825c2:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341825c6:	e50b      	b.n	34181fe0 <HAL_RCC_OscConfig+0x1e0>
341825c8:	2208      	movs	r2, #8
341825ca:	4b21      	ldr	r3, [pc, #132]	@ (34182650 <HAL_RCC_OscConfig+0x850>)
341825cc:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 3418264c <HAL_RCC_OscConfig+0x84c>
341825d0:	601a      	str	r2, [r3, #0]
341825d2:	f7ff f831 	bl	34181638 <HAL_GetTick>
341825d6:	4681      	mov	r9, r0
341825d8:	f8da 3004 	ldr.w	r3, [sl, #4]
341825dc:	0718      	lsls	r0, r3, #28
341825de:	d409      	bmi.n	341825f4 <HAL_RCC_OscConfig+0x7f4>
341825e0:	6823      	ldr	r3, [r4, #0]
341825e2:	e470      	b.n	34181ec6 <HAL_RCC_OscConfig+0xc6>
341825e4:	f7ff f828 	bl	34181638 <HAL_GetTick>
341825e8:	eba0 030a 	sub.w	r3, r0, sl
341825ec:	2b01      	cmp	r3, #1
341825ee:	f67f ae83 	bls.w	341822f8 <HAL_RCC_OscConfig+0x4f8>
341825f2:	e49e      	b.n	34181f32 <HAL_RCC_OscConfig+0x132>
341825f4:	f7ff f820 	bl	34181638 <HAL_GetTick>
341825f8:	eba0 0309 	sub.w	r3, r0, r9
341825fc:	2b01      	cmp	r3, #1
341825fe:	d9eb      	bls.n	341825d8 <HAL_RCC_OscConfig+0x7d8>
34182600:	e497      	b.n	34181f32 <HAL_RCC_OscConfig+0x132>
34182602:	2110      	movs	r1, #16
34182604:	4b11      	ldr	r3, [pc, #68]	@ (3418264c <HAL_RCC_OscConfig+0x84c>)
34182606:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182608:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
3418260c:	655a      	str	r2, [r3, #84]	@ 0x54
3418260e:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182610:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182614:	655a      	str	r2, [r3, #84]	@ 0x54
34182616:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
3418261a:	e43d      	b.n	34181e98 <HAL_RCC_OscConfig+0x98>
3418261c:	0598      	lsls	r0, r3, #22
3418261e:	f100 8081 	bmi.w	34182724 <HAL_RCC_OscConfig+0x924>
34182622:	2a03      	cmp	r2, #3
34182624:	f43f acfc 	beq.w	34182020 <HAL_RCC_OscConfig+0x220>
34182628:	e56f      	b.n	3418210a <HAL_RCC_OscConfig+0x30a>
3418262a:	687b      	ldr	r3, [r7, #4]
3418262c:	0599      	lsls	r1, r3, #22
3418262e:	f100 808a 	bmi.w	34182746 <HAL_RCC_OscConfig+0x946>
34182632:	2a02      	cmp	r2, #2
34182634:	f47f ad69 	bne.w	3418210a <HAL_RCC_OscConfig+0x30a>
34182638:	f44f 7300 	mov.w	r3, #512	@ 0x200
3418263c:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182640:	f7fe fffa 	bl	34181638 <HAL_GetTick>
34182644:	4680      	mov	r8, r0
34182646:	e00c      	b.n	34182662 <HAL_RCC_OscConfig+0x862>
34182648:	00018010 	.word	0x00018010
3418264c:	56028000 	.word	0x56028000
34182650:	56029000 	.word	0x56029000
34182654:	f7fe fff0 	bl	34181638 <HAL_GetTick>
34182658:	eba0 0008 	sub.w	r0, r0, r8
3418265c:	2801      	cmp	r0, #1
3418265e:	f63f acd6 	bhi.w	3418200e <HAL_RCC_OscConfig+0x20e>
34182662:	687b      	ldr	r3, [r7, #4]
34182664:	059a      	lsls	r2, r3, #22
34182666:	d5f5      	bpl.n	34182654 <HAL_RCC_OscConfig+0x854>
34182668:	e4da      	b.n	34182020 <HAL_RCC_OscConfig+0x220>
3418266a:	05d9      	lsls	r1, r3, #23
3418266c:	d46d      	bmi.n	3418274a <HAL_RCC_OscConfig+0x94a>
3418266e:	2a03      	cmp	r2, #3
34182670:	f43f acd3 	beq.w	3418201a <HAL_RCC_OscConfig+0x21a>
34182674:	e515      	b.n	341820a2 <HAL_RCC_OscConfig+0x2a2>
34182676:	687b      	ldr	r3, [r7, #4]
34182678:	05db      	lsls	r3, r3, #23
3418267a:	d468      	bmi.n	3418274e <HAL_RCC_OscConfig+0x94e>
3418267c:	2a02      	cmp	r2, #2
3418267e:	f47f ad10 	bne.w	341820a2 <HAL_RCC_OscConfig+0x2a2>
34182682:	f44f 7380 	mov.w	r3, #256	@ 0x100
34182686:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
3418268a:	f7fe ffd5 	bl	34181638 <HAL_GetTick>
3418268e:	4680      	mov	r8, r0
34182690:	e006      	b.n	341826a0 <HAL_RCC_OscConfig+0x8a0>
34182692:	f7fe ffd1 	bl	34181638 <HAL_GetTick>
34182696:	eba0 0008 	sub.w	r0, r0, r8
3418269a:	2801      	cmp	r0, #1
3418269c:	f63f acb7 	bhi.w	3418200e <HAL_RCC_OscConfig+0x20e>
341826a0:	687b      	ldr	r3, [r7, #4]
341826a2:	05da      	lsls	r2, r3, #23
341826a4:	d5f5      	bpl.n	34182692 <HAL_RCC_OscConfig+0x892>
341826a6:	e4b8      	b.n	3418201a <HAL_RCC_OscConfig+0x21a>
341826a8:	0558      	lsls	r0, r3, #21
341826aa:	d452      	bmi.n	34182752 <HAL_RCC_OscConfig+0x952>
341826ac:	2a03      	cmp	r2, #3
341826ae:	f43f acbb 	beq.w	34182028 <HAL_RCC_OscConfig+0x228>
341826b2:	e568      	b.n	34182186 <HAL_RCC_OscConfig+0x386>
341826b4:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341826b8:	d14f      	bne.n	3418275a <HAL_RCC_OscConfig+0x95a>
341826ba:	2a03      	cmp	r2, #3
341826bc:	f43f acb8 	beq.w	34182030 <HAL_RCC_OscConfig+0x230>
341826c0:	e5b6      	b.n	34182230 <HAL_RCC_OscConfig+0x430>
341826c2:	687b      	ldr	r3, [r7, #4]
341826c4:	0559      	lsls	r1, r3, #21
341826c6:	d446      	bmi.n	34182756 <HAL_RCC_OscConfig+0x956>
341826c8:	2a02      	cmp	r2, #2
341826ca:	f47f ad5c 	bne.w	34182186 <HAL_RCC_OscConfig+0x386>
341826ce:	f44f 6380 	mov.w	r3, #1024	@ 0x400
341826d2:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341826d6:	f7fe ffaf 	bl	34181638 <HAL_GetTick>
341826da:	4680      	mov	r8, r0
341826dc:	e006      	b.n	341826ec <HAL_RCC_OscConfig+0x8ec>
341826de:	f7fe ffab 	bl	34181638 <HAL_GetTick>
341826e2:	eba0 0008 	sub.w	r0, r0, r8
341826e6:	2801      	cmp	r0, #1
341826e8:	f63f ac91 	bhi.w	3418200e <HAL_RCC_OscConfig+0x20e>
341826ec:	687b      	ldr	r3, [r7, #4]
341826ee:	055b      	lsls	r3, r3, #21
341826f0:	d5f5      	bpl.n	341826de <HAL_RCC_OscConfig+0x8de>
341826f2:	e499      	b.n	34182028 <HAL_RCC_OscConfig+0x228>
341826f4:	687b      	ldr	r3, [r7, #4]
341826f6:	0519      	lsls	r1, r3, #20
341826f8:	d436      	bmi.n	34182768 <HAL_RCC_OscConfig+0x968>
341826fa:	2a02      	cmp	r2, #2
341826fc:	f47f ad98 	bne.w	34182230 <HAL_RCC_OscConfig+0x430>
34182700:	f44f 6300 	mov.w	r3, #2048	@ 0x800
34182704:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182708:	f7fe ff96 	bl	34181638 <HAL_GetTick>
3418270c:	4604      	mov	r4, r0
3418270e:	e005      	b.n	3418271c <HAL_RCC_OscConfig+0x91c>
34182710:	f7fe ff92 	bl	34181638 <HAL_GetTick>
34182714:	1b00      	subs	r0, r0, r4
34182716:	2801      	cmp	r0, #1
34182718:	f63f ac79 	bhi.w	3418200e <HAL_RCC_OscConfig+0x20e>
3418271c:	687b      	ldr	r3, [r7, #4]
3418271e:	051b      	lsls	r3, r3, #20
34182720:	d5f6      	bpl.n	34182710 <HAL_RCC_OscConfig+0x910>
34182722:	e485      	b.n	34182030 <HAL_RCC_OscConfig+0x230>
34182724:	2303      	movs	r3, #3
34182726:	429a      	cmp	r2, r3
34182728:	f43f ac7a 	beq.w	34182020 <HAL_RCC_OscConfig+0x220>
3418272c:	e4ed      	b.n	3418210a <HAL_RCC_OscConfig+0x30a>
3418272e:	2301      	movs	r3, #1
34182730:	e7f9      	b.n	34182726 <HAL_RCC_OscConfig+0x926>
34182732:	2301      	movs	r3, #1
34182734:	429a      	cmp	r2, r3
34182736:	f43f ac77 	beq.w	34182028 <HAL_RCC_OscConfig+0x228>
3418273a:	e524      	b.n	34182186 <HAL_RCC_OscConfig+0x386>
3418273c:	2301      	movs	r3, #1
3418273e:	429a      	cmp	r2, r3
34182740:	f43f ac6b 	beq.w	3418201a <HAL_RCC_OscConfig+0x21a>
34182744:	e4ad      	b.n	341820a2 <HAL_RCC_OscConfig+0x2a2>
34182746:	2302      	movs	r3, #2
34182748:	e7ed      	b.n	34182726 <HAL_RCC_OscConfig+0x926>
3418274a:	2303      	movs	r3, #3
3418274c:	e7f7      	b.n	3418273e <HAL_RCC_OscConfig+0x93e>
3418274e:	2302      	movs	r3, #2
34182750:	e7f5      	b.n	3418273e <HAL_RCC_OscConfig+0x93e>
34182752:	2303      	movs	r3, #3
34182754:	e7ee      	b.n	34182734 <HAL_RCC_OscConfig+0x934>
34182756:	2302      	movs	r3, #2
34182758:	e7ec      	b.n	34182734 <HAL_RCC_OscConfig+0x934>
3418275a:	2303      	movs	r3, #3
3418275c:	429a      	cmp	r2, r3
3418275e:	f04f 0000 	mov.w	r0, #0
34182762:	f43f ac55 	beq.w	34182010 <HAL_RCC_OscConfig+0x210>
34182766:	e563      	b.n	34182230 <HAL_RCC_OscConfig+0x430>
34182768:	2302      	movs	r3, #2
3418276a:	e7f7      	b.n	3418275c <HAL_RCC_OscConfig+0x95c>
3418276c:	2301      	movs	r3, #1
3418276e:	e7f5      	b.n	3418275c <HAL_RCC_OscConfig+0x95c>

34182770 <HAL_RCC_GetCpuClockFreq>:
34182770:	4a22      	ldr	r2, [pc, #136]	@ (341827fc <HAL_RCC_GetCpuClockFreq+0x8c>)
34182772:	6a13      	ldr	r3, [r2, #32]
34182774:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34182778:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
3418277c:	d01e      	beq.n	341827bc <HAL_RCC_GetCpuClockFreq+0x4c>
3418277e:	d805      	bhi.n	3418278c <HAL_RCC_GetCpuClockFreq+0x1c>
34182780:	b1f3      	cbz	r3, 341827c0 <HAL_RCC_GetCpuClockFreq+0x50>
34182782:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182784:	059b      	lsls	r3, r3, #22
34182786:	d523      	bpl.n	341827d0 <HAL_RCC_GetCpuClockFreq+0x60>
34182788:	481d      	ldr	r0, [pc, #116]	@ (34182800 <HAL_RCC_GetCpuClockFreq+0x90>)
3418278a:	4770      	bx	lr
3418278c:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34182790:	d11c      	bne.n	341827cc <HAL_RCC_GetCpuClockFreq+0x5c>
34182792:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
34182796:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
3418279a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418279e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341827a2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341827a6:	b510      	push	{r4, lr}
341827a8:	f100 0401 	add.w	r4, r0, #1
341827ac:	d01a      	beq.n	341827e4 <HAL_RCC_GetCpuClockFreq+0x74>
341827ae:	d811      	bhi.n	341827d4 <HAL_RCC_GetCpuClockFreq+0x64>
341827b0:	b1fb      	cbz	r3, 341827f2 <HAL_RCC_GetCpuClockFreq+0x82>
341827b2:	f002 fae3 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
341827b6:	fbb0 f0f4 	udiv	r0, r0, r4
341827ba:	bd10      	pop	{r4, pc}
341827bc:	4811      	ldr	r0, [pc, #68]	@ (34182804 <HAL_RCC_GetCpuClockFreq+0x94>)
341827be:	4770      	bx	lr
341827c0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341827c2:	4811      	ldr	r0, [pc, #68]	@ (34182808 <HAL_RCC_GetCpuClockFreq+0x98>)
341827c4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341827c8:	40d8      	lsrs	r0, r3
341827ca:	4770      	bx	lr
341827cc:	2000      	movs	r0, #0
341827ce:	4770      	bx	lr
341827d0:	480e      	ldr	r0, [pc, #56]	@ (3418280c <HAL_RCC_GetCpuClockFreq+0x9c>)
341827d2:	4770      	bx	lr
341827d4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341827d8:	d109      	bne.n	341827ee <HAL_RCC_GetCpuClockFreq+0x7e>
341827da:	f002 fc43 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341827de:	fbb0 f0f4 	udiv	r0, r0, r4
341827e2:	bd10      	pop	{r4, pc}
341827e4:	f002 fb84 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341827e8:	fbb0 f0f4 	udiv	r0, r0, r4
341827ec:	bd10      	pop	{r4, pc}
341827ee:	2000      	movs	r0, #0
341827f0:	bd10      	pop	{r4, pc}
341827f2:	f002 fa09 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341827f6:	fbb0 f0f4 	udiv	r0, r0, r4
341827fa:	bd10      	pop	{r4, pc}
341827fc:	56028000 	.word	0x56028000
34182800:	00f42400 	.word	0x00f42400
34182804:	02dc6c00 	.word	0x02dc6c00
34182808:	03d09000 	.word	0x03d09000
3418280c:	003d0900 	.word	0x003d0900

34182810 <HAL_RCC_ClockConfig>:
34182810:	2800      	cmp	r0, #0
34182812:	f000 811b 	beq.w	34182a4c <HAL_RCC_ClockConfig+0x23c>
34182816:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418281a:	6803      	ldr	r3, [r0, #0]
3418281c:	4604      	mov	r4, r0
3418281e:	f013 0108 	ands.w	r1, r3, #8
34182822:	d00b      	beq.n	3418283c <HAL_RCC_ClockConfig+0x2c>
34182824:	4896      	ldr	r0, [pc, #600]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182826:	6925      	ldr	r5, [r4, #16]
34182828:	6a42      	ldr	r2, [r0, #36]	@ 0x24
3418282a:	f002 0207 	and.w	r2, r2, #7
3418282e:	4295      	cmp	r5, r2
34182830:	d904      	bls.n	3418283c <HAL_RCC_ClockConfig+0x2c>
34182832:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34182834:	f022 0207 	bic.w	r2, r2, #7
34182838:	432a      	orrs	r2, r5
3418283a:	6242      	str	r2, [r0, #36]	@ 0x24
3418283c:	f013 0010 	ands.w	r0, r3, #16
34182840:	d00b      	beq.n	3418285a <HAL_RCC_ClockConfig+0x4a>
34182842:	4d8f      	ldr	r5, [pc, #572]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182844:	6966      	ldr	r6, [r4, #20]
34182846:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34182848:	f002 0270 	and.w	r2, r2, #112	@ 0x70
3418284c:	4296      	cmp	r6, r2
3418284e:	d904      	bls.n	3418285a <HAL_RCC_ClockConfig+0x4a>
34182850:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34182852:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
34182856:	4332      	orrs	r2, r6
34182858:	626a      	str	r2, [r5, #36]	@ 0x24
3418285a:	f013 0520 	ands.w	r5, r3, #32
3418285e:	d00b      	beq.n	34182878 <HAL_RCC_ClockConfig+0x68>
34182860:	4e87      	ldr	r6, [pc, #540]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182862:	69a7      	ldr	r7, [r4, #24]
34182864:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34182866:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
3418286a:	4297      	cmp	r7, r2
3418286c:	d904      	bls.n	34182878 <HAL_RCC_ClockConfig+0x68>
3418286e:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34182870:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
34182874:	433a      	orrs	r2, r7
34182876:	6272      	str	r2, [r6, #36]	@ 0x24
34182878:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
3418287c:	d00d      	beq.n	3418289a <HAL_RCC_ClockConfig+0x8a>
3418287e:	4f80      	ldr	r7, [pc, #512]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182880:	f8d4 c01c 	ldr.w	ip, [r4, #28]
34182884:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182886:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
3418288a:	4594      	cmp	ip, r2
3418288c:	d905      	bls.n	3418289a <HAL_RCC_ClockConfig+0x8a>
3418288e:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182890:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
34182894:	ea42 020c 	orr.w	r2, r2, ip
34182898:	627a      	str	r2, [r7, #36]	@ 0x24
3418289a:	075f      	lsls	r7, r3, #29
3418289c:	d53e      	bpl.n	3418291c <HAL_RCC_ClockConfig+0x10c>
3418289e:	4f78      	ldr	r7, [pc, #480]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
341828a0:	f8d4 c00c 	ldr.w	ip, [r4, #12]
341828a4:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341828a6:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
341828aa:	4594      	cmp	ip, r2
341828ac:	d905      	bls.n	341828ba <HAL_RCC_ClockConfig+0xaa>
341828ae:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341828b0:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
341828b4:	ea42 020c 	orr.w	r2, r2, ip
341828b8:	627a      	str	r2, [r7, #36]	@ 0x24
341828ba:	07df      	lsls	r7, r3, #31
341828bc:	d46c      	bmi.n	34182998 <HAL_RCC_ClockConfig+0x188>
341828be:	079b      	lsls	r3, r3, #30
341828c0:	f140 80a2 	bpl.w	34182a08 <HAL_RCC_ClockConfig+0x1f8>
341828c4:	68a6      	ldr	r6, [r4, #8]
341828c6:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
341828ca:	f000 80ac 	beq.w	34182a26 <HAL_RCC_ClockConfig+0x216>
341828ce:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
341828d2:	f000 80db 	beq.w	34182a8c <HAL_RCC_ClockConfig+0x27c>
341828d6:	4b6a      	ldr	r3, [pc, #424]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
341828d8:	685b      	ldr	r3, [r3, #4]
341828da:	2e00      	cmp	r6, #0
341828dc:	f040 80b8 	bne.w	34182a50 <HAL_RCC_ClockConfig+0x240>
341828e0:	0718      	lsls	r0, r3, #28
341828e2:	f140 80a5 	bpl.w	34182a30 <HAL_RCC_ClockConfig+0x220>
341828e6:	4d66      	ldr	r5, [pc, #408]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
341828e8:	f241 3788 	movw	r7, #5000	@ 0x1388
341828ec:	6a2b      	ldr	r3, [r5, #32]
341828ee:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
341828f2:	4333      	orrs	r3, r6
341828f4:	622b      	str	r3, [r5, #32]
341828f6:	f7fe fe9f 	bl	34181638 <HAL_GetTick>
341828fa:	4606      	mov	r6, r0
341828fc:	e005      	b.n	3418290a <HAL_RCC_ClockConfig+0xfa>
341828fe:	f7fe fe9b 	bl	34181638 <HAL_GetTick>
34182902:	1b80      	subs	r0, r0, r6
34182904:	42b8      	cmp	r0, r7
34182906:	f200 8099 	bhi.w	34182a3c <HAL_RCC_ClockConfig+0x22c>
3418290a:	6a2b      	ldr	r3, [r5, #32]
3418290c:	68a2      	ldr	r2, [r4, #8]
3418290e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182912:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34182916:	d1f2      	bne.n	341828fe <HAL_RCC_ClockConfig+0xee>
34182918:	6823      	ldr	r3, [r4, #0]
3418291a:	e06b      	b.n	341829f4 <HAL_RCC_ClockConfig+0x1e4>
3418291c:	07da      	lsls	r2, r3, #31
3418291e:	d43b      	bmi.n	34182998 <HAL_RCC_ClockConfig+0x188>
34182920:	079b      	lsls	r3, r3, #30
34182922:	d4cf      	bmi.n	341828c4 <HAL_RCC_ClockConfig+0xb4>
34182924:	b159      	cbz	r1, 3418293e <HAL_RCC_ClockConfig+0x12e>
34182926:	4a56      	ldr	r2, [pc, #344]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182928:	6921      	ldr	r1, [r4, #16]
3418292a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418292c:	f003 0307 	and.w	r3, r3, #7
34182930:	4299      	cmp	r1, r3
34182932:	d204      	bcs.n	3418293e <HAL_RCC_ClockConfig+0x12e>
34182934:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182936:	f023 0307 	bic.w	r3, r3, #7
3418293a:	430b      	orrs	r3, r1
3418293c:	6253      	str	r3, [r2, #36]	@ 0x24
3418293e:	b158      	cbz	r0, 34182958 <HAL_RCC_ClockConfig+0x148>
34182940:	4a4f      	ldr	r2, [pc, #316]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182942:	6961      	ldr	r1, [r4, #20]
34182944:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182946:	f003 0370 	and.w	r3, r3, #112	@ 0x70
3418294a:	4299      	cmp	r1, r3
3418294c:	d204      	bcs.n	34182958 <HAL_RCC_ClockConfig+0x148>
3418294e:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182950:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
34182954:	430b      	orrs	r3, r1
34182956:	6253      	str	r3, [r2, #36]	@ 0x24
34182958:	b15d      	cbz	r5, 34182972 <HAL_RCC_ClockConfig+0x162>
3418295a:	4a49      	ldr	r2, [pc, #292]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
3418295c:	69a1      	ldr	r1, [r4, #24]
3418295e:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182960:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
34182964:	4299      	cmp	r1, r3
34182966:	d204      	bcs.n	34182972 <HAL_RCC_ClockConfig+0x162>
34182968:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418296a:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
3418296e:	430b      	orrs	r3, r1
34182970:	6253      	str	r3, [r2, #36]	@ 0x24
34182972:	b15e      	cbz	r6, 3418298c <HAL_RCC_ClockConfig+0x17c>
34182974:	4a42      	ldr	r2, [pc, #264]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182976:	69e1      	ldr	r1, [r4, #28]
34182978:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418297a:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
3418297e:	4299      	cmp	r1, r3
34182980:	d204      	bcs.n	3418298c <HAL_RCC_ClockConfig+0x17c>
34182982:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182984:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
34182988:	430b      	orrs	r3, r1
3418298a:	6253      	str	r3, [r2, #36]	@ 0x24
3418298c:	4b3d      	ldr	r3, [pc, #244]	@ (34182a84 <HAL_RCC_ClockConfig+0x274>)
3418298e:	6818      	ldr	r0, [r3, #0]
34182990:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34182994:	f7fe be0c 	b.w	341815b0 <HAL_InitTick>
34182998:	6866      	ldr	r6, [r4, #4]
3418299a:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
3418299e:	d050      	beq.n	34182a42 <HAL_RCC_ClockConfig+0x232>
341829a0:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
341829a4:	d057      	beq.n	34182a56 <HAL_RCC_ClockConfig+0x246>
341829a6:	4b36      	ldr	r3, [pc, #216]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
341829a8:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
341829ac:	685b      	ldr	r3, [r3, #4]
341829ae:	d042      	beq.n	34182a36 <HAL_RCC_ClockConfig+0x226>
341829b0:	071f      	lsls	r7, r3, #28
341829b2:	d53d      	bpl.n	34182a30 <HAL_RCC_ClockConfig+0x220>
341829b4:	4d32      	ldr	r5, [pc, #200]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
341829b6:	f241 3788 	movw	r7, #5000	@ 0x1388
341829ba:	6a2b      	ldr	r3, [r5, #32]
341829bc:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
341829c0:	4333      	orrs	r3, r6
341829c2:	622b      	str	r3, [r5, #32]
341829c4:	f7fe fe38 	bl	34181638 <HAL_GetTick>
341829c8:	4606      	mov	r6, r0
341829ca:	e004      	b.n	341829d6 <HAL_RCC_ClockConfig+0x1c6>
341829cc:	f7fe fe34 	bl	34181638 <HAL_GetTick>
341829d0:	1b80      	subs	r0, r0, r6
341829d2:	42b8      	cmp	r0, r7
341829d4:	d832      	bhi.n	34182a3c <HAL_RCC_ClockConfig+0x22c>
341829d6:	6a2b      	ldr	r3, [r5, #32]
341829d8:	6862      	ldr	r2, [r4, #4]
341829da:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341829de:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
341829e2:	d1f3      	bne.n	341829cc <HAL_RCC_ClockConfig+0x1bc>
341829e4:	f7ff fec4 	bl	34182770 <HAL_RCC_GetCpuClockFreq>
341829e8:	6823      	ldr	r3, [r4, #0]
341829ea:	4a27      	ldr	r2, [pc, #156]	@ (34182a88 <HAL_RCC_ClockConfig+0x278>)
341829ec:	079e      	lsls	r6, r3, #30
341829ee:	6010      	str	r0, [r2, #0]
341829f0:	f53f af68 	bmi.w	341828c4 <HAL_RCC_ClockConfig+0xb4>
341829f4:	075a      	lsls	r2, r3, #29
341829f6:	f003 0108 	and.w	r1, r3, #8
341829fa:	f003 0010 	and.w	r0, r3, #16
341829fe:	f003 0520 	and.w	r5, r3, #32
34182a02:	f003 0640 	and.w	r6, r3, #64	@ 0x40
34182a06:	d58d      	bpl.n	34182924 <HAL_RCC_ClockConfig+0x114>
34182a08:	4a1d      	ldr	r2, [pc, #116]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182a0a:	68e7      	ldr	r7, [r4, #12]
34182a0c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a0e:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
34182a12:	429f      	cmp	r7, r3
34182a14:	d286      	bcs.n	34182924 <HAL_RCC_ClockConfig+0x114>
34182a16:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a18:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
34182a1c:	433b      	orrs	r3, r7
34182a1e:	6253      	str	r3, [r2, #36]	@ 0x24
34182a20:	2900      	cmp	r1, #0
34182a22:	d08c      	beq.n	3418293e <HAL_RCC_ClockConfig+0x12e>
34182a24:	e77f      	b.n	34182926 <HAL_RCC_ClockConfig+0x116>
34182a26:	4b16      	ldr	r3, [pc, #88]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182a28:	685b      	ldr	r3, [r3, #4]
34182a2a:	06dd      	lsls	r5, r3, #27
34182a2c:	f53f af5b 	bmi.w	341828e6 <HAL_RCC_ClockConfig+0xd6>
34182a30:	2001      	movs	r0, #1
34182a32:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34182a36:	075b      	lsls	r3, r3, #29
34182a38:	d4bc      	bmi.n	341829b4 <HAL_RCC_ClockConfig+0x1a4>
34182a3a:	e7f9      	b.n	34182a30 <HAL_RCC_ClockConfig+0x220>
34182a3c:	2003      	movs	r0, #3
34182a3e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34182a42:	4b0f      	ldr	r3, [pc, #60]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182a44:	685b      	ldr	r3, [r3, #4]
34182a46:	06da      	lsls	r2, r3, #27
34182a48:	d4b4      	bmi.n	341829b4 <HAL_RCC_ClockConfig+0x1a4>
34182a4a:	e7f1      	b.n	34182a30 <HAL_RCC_ClockConfig+0x220>
34182a4c:	2001      	movs	r0, #1
34182a4e:	4770      	bx	lr
34182a50:	0759      	lsls	r1, r3, #29
34182a52:	d5ed      	bpl.n	34182a30 <HAL_RCC_ClockConfig+0x220>
34182a54:	e747      	b.n	341828e6 <HAL_RCC_ClockConfig+0xd6>
34182a56:	4f0a      	ldr	r7, [pc, #40]	@ (34182a80 <HAL_RCC_ClockConfig+0x270>)
34182a58:	6a25      	ldr	r5, [r4, #32]
34182a5a:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
34182a5e:	4629      	mov	r1, r5
34182a60:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182a64:	f7ff f888 	bl	34181b78 <RCC_IC_CheckPLLSources>
34182a68:	2801      	cmp	r0, #1
34182a6a:	d1e1      	bne.n	34182a30 <HAL_RCC_ClockConfig+0x220>
34182a6c:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34182a6e:	3b01      	subs	r3, #1
34182a70:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
34182a74:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
34182a78:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
34182a7c:	e79a      	b.n	341829b4 <HAL_RCC_ClockConfig+0x1a4>
34182a7e:	bf00      	nop
34182a80:	56028000 	.word	0x56028000
34182a84:	341c0004 	.word	0x341c0004
34182a88:	341c0008 	.word	0x341c0008
34182a8c:	4d1b      	ldr	r5, [pc, #108]	@ (34182afc <HAL_RCC_ClockConfig+0x2ec>)
34182a8e:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
34182a90:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
34182a94:	4639      	mov	r1, r7
34182a96:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182a9a:	f7ff f86d 	bl	34181b78 <RCC_IC_CheckPLLSources>
34182a9e:	2801      	cmp	r0, #1
34182aa0:	d1c6      	bne.n	34182a30 <HAL_RCC_ClockConfig+0x220>
34182aa2:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
34182aa6:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
34182aaa:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182aae:	4641      	mov	r1, r8
34182ab0:	f7ff f862 	bl	34181b78 <RCC_IC_CheckPLLSources>
34182ab4:	2801      	cmp	r0, #1
34182ab6:	d1bb      	bne.n	34182a30 <HAL_RCC_ClockConfig+0x220>
34182ab8:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
34182abc:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
34182ac0:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182ac4:	4649      	mov	r1, r9
34182ac6:	f7ff f857 	bl	34181b78 <RCC_IC_CheckPLLSources>
34182aca:	2801      	cmp	r0, #1
34182acc:	d1b0      	bne.n	34182a30 <HAL_RCC_ClockConfig+0x220>
34182ace:	f240 4222 	movw	r2, #1058	@ 0x422
34182ad2:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
34182ad4:	3b01      	subs	r3, #1
34182ad6:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
34182ada:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
34182ade:	6b63      	ldr	r3, [r4, #52]	@ 0x34
34182ae0:	3b01      	subs	r3, #1
34182ae2:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
34182ae6:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
34182aea:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
34182aec:	3b01      	subs	r3, #1
34182aee:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
34182af2:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
34182af6:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
34182afa:	e6f4      	b.n	341828e6 <HAL_RCC_ClockConfig+0xd6>
34182afc:	56028000 	.word	0x56028000

34182b00 <HAL_RCC_GetSysClockFreq>:
34182b00:	4a22      	ldr	r2, [pc, #136]	@ (34182b8c <HAL_RCC_GetSysClockFreq+0x8c>)
34182b02:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
34182b06:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
34182b0a:	6a13      	ldr	r3, [r2, #32]
34182b0c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182b10:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182b14:	d01a      	beq.n	34182b4c <HAL_RCC_GetSysClockFreq+0x4c>
34182b16:	d805      	bhi.n	34182b24 <HAL_RCC_GetSysClockFreq+0x24>
34182b18:	b1d3      	cbz	r3, 34182b50 <HAL_RCC_GetSysClockFreq+0x50>
34182b1a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182b1c:	059b      	lsls	r3, r3, #22
34182b1e:	d51f      	bpl.n	34182b60 <HAL_RCC_GetSysClockFreq+0x60>
34182b20:	481b      	ldr	r0, [pc, #108]	@ (34182b90 <HAL_RCC_GetSysClockFreq+0x90>)
34182b22:	4770      	bx	lr
34182b24:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182b28:	d118      	bne.n	34182b5c <HAL_RCC_GetSysClockFreq+0x5c>
34182b2a:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182b2e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34182b32:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182b36:	b510      	push	{r4, lr}
34182b38:	f100 0401 	add.w	r4, r0, #1
34182b3c:	d01a      	beq.n	34182b74 <HAL_RCC_GetSysClockFreq+0x74>
34182b3e:	d811      	bhi.n	34182b64 <HAL_RCC_GetSysClockFreq+0x64>
34182b40:	b1f9      	cbz	r1, 34182b82 <HAL_RCC_GetSysClockFreq+0x82>
34182b42:	f002 f91b 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34182b46:	fbb0 f0f4 	udiv	r0, r0, r4
34182b4a:	bd10      	pop	{r4, pc}
34182b4c:	4811      	ldr	r0, [pc, #68]	@ (34182b94 <HAL_RCC_GetSysClockFreq+0x94>)
34182b4e:	4770      	bx	lr
34182b50:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34182b52:	4811      	ldr	r0, [pc, #68]	@ (34182b98 <HAL_RCC_GetSysClockFreq+0x98>)
34182b54:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34182b58:	40d8      	lsrs	r0, r3
34182b5a:	4770      	bx	lr
34182b5c:	2000      	movs	r0, #0
34182b5e:	4770      	bx	lr
34182b60:	480e      	ldr	r0, [pc, #56]	@ (34182b9c <HAL_RCC_GetSysClockFreq+0x9c>)
34182b62:	4770      	bx	lr
34182b64:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182b68:	d109      	bne.n	34182b7e <HAL_RCC_GetSysClockFreq+0x7e>
34182b6a:	f002 fa7b 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34182b6e:	fbb0 f0f4 	udiv	r0, r0, r4
34182b72:	bd10      	pop	{r4, pc}
34182b74:	f002 f9bc 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34182b78:	fbb0 f0f4 	udiv	r0, r0, r4
34182b7c:	bd10      	pop	{r4, pc}
34182b7e:	2000      	movs	r0, #0
34182b80:	bd10      	pop	{r4, pc}
34182b82:	f002 f841 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34182b86:	fbb0 f0f4 	udiv	r0, r0, r4
34182b8a:	bd10      	pop	{r4, pc}
34182b8c:	56028000 	.word	0x56028000
34182b90:	00f42400 	.word	0x00f42400
34182b94:	02dc6c00 	.word	0x02dc6c00
34182b98:	03d09000 	.word	0x03d09000
34182b9c:	003d0900 	.word	0x003d0900

34182ba0 <HAL_RCC_GetClockConfig>:
34182ba0:	227f      	movs	r2, #127	@ 0x7f
34182ba2:	4b25      	ldr	r3, [pc, #148]	@ (34182c38 <HAL_RCC_GetClockConfig+0x98>)
34182ba4:	b410      	push	{r4}
34182ba6:	6002      	str	r2, [r0, #0]
34182ba8:	6a1a      	ldr	r2, [r3, #32]
34182baa:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34182c28 <HAL_RCC_GetClockConfig+0x88>
34182bae:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34182c30 <HAL_RCC_GetClockConfig+0x90>
34182bb2:	0912      	lsrs	r2, r2, #4
34182bb4:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
34182bb8:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
34182bbc:	e9c0 4201 	strd	r4, r2, [r0, #4]
34182bc0:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34182bc2:	f85d 4b04 	ldr.w	r4, [sp], #4
34182bc6:	eea6 2b10 	vdup.32	q3, r2
34182bca:	ef06 6154 	vand	q3, q3, q2
34182bce:	ed80 7f03 	vstrw.32	q3, [r0, #12]
34182bd2:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34182bd6:	61c2      	str	r2, [r0, #28]
34182bd8:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
34182bdc:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182be0:	3101      	adds	r1, #1
34182be2:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182be6:	e9c0 2108 	strd	r2, r1, [r0, #32]
34182bea:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182bee:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182bf2:	3101      	adds	r1, #1
34182bf4:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182bf8:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
34182bfc:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34182c00:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182c04:	3101      	adds	r1, #1
34182c06:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182c0a:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
34182c0e:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182c12:	f3c3 4207 	ubfx	r2, r3, #16, #8
34182c16:	3201      	adds	r2, #1
34182c18:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182c1c:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
34182c20:	4770      	bx	lr
34182c22:	bf00      	nop
34182c24:	f3af 8000 	nop.w
34182c28:	00700000 	.word	0x00700000
34182c2c:	00000007 	.word	0x00000007
34182c30:	00000070 	.word	0x00000070
34182c34:	00007000 	.word	0x00007000
34182c38:	56028000 	.word	0x56028000

34182c3c <HAL_RCCEx_PeriphCLKConfig>:
34182c3c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34182c40:	e9d0 3200 	ldrd	r3, r2, [r0]
34182c44:	011e      	lsls	r6, r3, #4
34182c46:	4604      	mov	r4, r0
34182c48:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
34182c4c:	d51c      	bpl.n	34182c88 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34182c4e:	4915      	ldr	r1, [pc, #84]	@ (34182ca4 <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182c50:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
34182c54:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
34182c58:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
34182c5c:	f040 879d 	bne.w	34183b9a <HAL_RCCEx_PeriphCLKConfig+0xf5e>
34182c60:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
34182c64:	f001 87b3 	beq.w	34184bce <HAL_RCCEx_PeriphCLKConfig+0x1f92>
34182c68:	f400 7640 	and.w	r6, r0, #768	@ 0x300
34182c6c:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
34182c70:	f001 80cc 	beq.w	34183e0c <HAL_RCCEx_PeriphCLKConfig+0x11d0>
34182c74:	f04f 0800 	mov.w	r8, #0
34182c78:	4d0a      	ldr	r5, [pc, #40]	@ (34182ca4 <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182c7a:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182c7e:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
34182c82:	4331      	orrs	r1, r6
34182c84:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182c88:	0759      	lsls	r1, r3, #29
34182c8a:	d528      	bpl.n	34182cde <HAL_RCCEx_PeriphCLKConfig+0xa2>
34182c8c:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
34182c90:	1ef1      	subs	r1, r6, #3
34182c92:	2904      	cmp	r1, #4
34182c94:	d81b      	bhi.n	34182cce <HAL_RCCEx_PeriphCLKConfig+0x92>
34182c96:	e8df f011 	tbh	[pc, r1, lsl #1]
34182c9a:	07d3      	.short	0x07d3
34182c9c:	07920007 	.word	0x07920007
34182ca0:	07bc07a7 	.word	0x07bc07a7
34182ca4:	56028000 	.word	0x56028000
34182ca8:	f04f 0c10 	mov.w	ip, #16
34182cac:	4dbe      	ldr	r5, [pc, #760]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182cae:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34182cb0:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
34182cb4:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34182cb6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182cba:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34182cbe:	3f01      	subs	r7, #1
34182cc0:	4301      	orrs	r1, r0
34182cc2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34182cc6:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
34182cca:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34182cce:	4db6      	ldr	r5, [pc, #728]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182cd0:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182cd4:	f021 0107 	bic.w	r1, r1, #7
34182cd8:	4331      	orrs	r1, r6
34182cda:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182cde:	0257      	lsls	r7, r2, #9
34182ce0:	d51e      	bpl.n	34182d20 <HAL_RCCEx_PeriphCLKConfig+0xe4>
34182ce2:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
34182ce6:	4db1      	ldr	r5, [pc, #708]	@ (34182fac <HAL_RCCEx_PeriphCLKConfig+0x370>)
34182ce8:	42a9      	cmp	r1, r5
34182cea:	f001 813f 	beq.w	34183f6c <HAL_RCCEx_PeriphCLKConfig+0x1330>
34182cee:	4db0      	ldr	r5, [pc, #704]	@ (34182fb0 <HAL_RCCEx_PeriphCLKConfig+0x374>)
34182cf0:	42a9      	cmp	r1, r5
34182cf2:	f001 8684 	beq.w	341849fe <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
34182cf6:	4daf      	ldr	r5, [pc, #700]	@ (34182fb4 <HAL_RCCEx_PeriphCLKConfig+0x378>)
34182cf8:	42a9      	cmp	r1, r5
34182cfa:	f000 87e8 	beq.w	34183cce <HAL_RCCEx_PeriphCLKConfig+0x1092>
34182cfe:	4eae      	ldr	r6, [pc, #696]	@ (34182fb8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182d00:	b2cf      	uxtb	r7, r1
34182d02:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182d06:	59bd      	ldr	r5, [r7, r6]
34182d08:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182d0c:	fa0c fc0e 	lsl.w	ip, ip, lr
34182d10:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182d14:	ea25 050c 	bic.w	r5, r5, ip
34182d18:	fa01 f10e 	lsl.w	r1, r1, lr
34182d1c:	4329      	orrs	r1, r5
34182d1e:	51b9      	str	r1, [r7, r6]
34182d20:	0216      	lsls	r6, r2, #8
34182d22:	d51e      	bpl.n	34182d62 <HAL_RCCEx_PeriphCLKConfig+0x126>
34182d24:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
34182d28:	4da4      	ldr	r5, [pc, #656]	@ (34182fbc <HAL_RCCEx_PeriphCLKConfig+0x380>)
34182d2a:	42a9      	cmp	r1, r5
34182d2c:	f001 8133 	beq.w	34183f96 <HAL_RCCEx_PeriphCLKConfig+0x135a>
34182d30:	4da3      	ldr	r5, [pc, #652]	@ (34182fc0 <HAL_RCCEx_PeriphCLKConfig+0x384>)
34182d32:	42a9      	cmp	r1, r5
34182d34:	f001 8678 	beq.w	34184a28 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
34182d38:	4da2      	ldr	r5, [pc, #648]	@ (34182fc4 <HAL_RCCEx_PeriphCLKConfig+0x388>)
34182d3a:	42a9      	cmp	r1, r5
34182d3c:	f000 87cd 	beq.w	34183cda <HAL_RCCEx_PeriphCLKConfig+0x109e>
34182d40:	4e9d      	ldr	r6, [pc, #628]	@ (34182fb8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182d42:	b2cf      	uxtb	r7, r1
34182d44:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182d48:	59bd      	ldr	r5, [r7, r6]
34182d4a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182d4e:	fa0c fc0e 	lsl.w	ip, ip, lr
34182d52:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182d56:	ea25 050c 	bic.w	r5, r5, ip
34182d5a:	fa01 f10e 	lsl.w	r1, r1, lr
34182d5e:	4329      	orrs	r1, r5
34182d60:	51b9      	str	r1, [r7, r6]
34182d62:	01d5      	lsls	r5, r2, #7
34182d64:	d51e      	bpl.n	34182da4 <HAL_RCCEx_PeriphCLKConfig+0x168>
34182d66:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
34182d6a:	4d97      	ldr	r5, [pc, #604]	@ (34182fc8 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
34182d6c:	42a9      	cmp	r1, r5
34182d6e:	f001 8165 	beq.w	3418403c <HAL_RCCEx_PeriphCLKConfig+0x1400>
34182d72:	4d96      	ldr	r5, [pc, #600]	@ (34182fcc <HAL_RCCEx_PeriphCLKConfig+0x390>)
34182d74:	42a9      	cmp	r1, r5
34182d76:	f001 862d 	beq.w	341849d4 <HAL_RCCEx_PeriphCLKConfig+0x1d98>
34182d7a:	4d95      	ldr	r5, [pc, #596]	@ (34182fd0 <HAL_RCCEx_PeriphCLKConfig+0x394>)
34182d7c:	42a9      	cmp	r1, r5
34182d7e:	f000 8794 	beq.w	34183caa <HAL_RCCEx_PeriphCLKConfig+0x106e>
34182d82:	4e8d      	ldr	r6, [pc, #564]	@ (34182fb8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182d84:	b2cf      	uxtb	r7, r1
34182d86:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182d8a:	59bd      	ldr	r5, [r7, r6]
34182d8c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182d90:	fa0c fc0e 	lsl.w	ip, ip, lr
34182d94:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182d98:	ea25 050c 	bic.w	r5, r5, ip
34182d9c:	fa01 f10e 	lsl.w	r1, r1, lr
34182da0:	4329      	orrs	r1, r5
34182da2:	51b9      	str	r1, [r7, r6]
34182da4:	0518      	lsls	r0, r3, #20
34182da6:	d512      	bpl.n	34182dce <HAL_RCCEx_PeriphCLKConfig+0x192>
34182da8:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
34182dac:	2d20      	cmp	r5, #32
34182dae:	f001 825b 	beq.w	34184268 <HAL_RCCEx_PeriphCLKConfig+0x162c>
34182db2:	2d30      	cmp	r5, #48	@ 0x30
34182db4:	f001 84a6 	beq.w	34184704 <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
34182db8:	2d10      	cmp	r5, #16
34182dba:	f000 87a0 	beq.w	34183cfe <HAL_RCCEx_PeriphCLKConfig+0x10c2>
34182dbe:	4e7a      	ldr	r6, [pc, #488]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182dc0:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34182dc4:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34182dc8:	4329      	orrs	r1, r5
34182dca:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34182dce:	0059      	lsls	r1, r3, #1
34182dd0:	d51e      	bpl.n	34182e10 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
34182dd2:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
34182dd6:	4d7f      	ldr	r5, [pc, #508]	@ (34182fd4 <HAL_RCCEx_PeriphCLKConfig+0x398>)
34182dd8:	42a9      	cmp	r1, r5
34182dda:	f001 811a 	beq.w	34184012 <HAL_RCCEx_PeriphCLKConfig+0x13d6>
34182dde:	4d7e      	ldr	r5, [pc, #504]	@ (34182fd8 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
34182de0:	42a9      	cmp	r1, r5
34182de2:	f001 85e2 	beq.w	341849aa <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
34182de6:	4d7d      	ldr	r5, [pc, #500]	@ (34182fdc <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
34182de8:	42a9      	cmp	r1, r5
34182dea:	f000 8758 	beq.w	34183c9e <HAL_RCCEx_PeriphCLKConfig+0x1062>
34182dee:	4e72      	ldr	r6, [pc, #456]	@ (34182fb8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182df0:	b2cf      	uxtb	r7, r1
34182df2:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182df6:	59bd      	ldr	r5, [r7, r6]
34182df8:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182dfc:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e00:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e04:	ea25 050c 	bic.w	r5, r5, ip
34182e08:	fa01 f10e 	lsl.w	r1, r1, lr
34182e0c:	4329      	orrs	r1, r5
34182e0e:	51b9      	str	r1, [r7, r6]
34182e10:	2b00      	cmp	r3, #0
34182e12:	da1e      	bge.n	34182e52 <HAL_RCCEx_PeriphCLKConfig+0x216>
34182e14:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
34182e18:	4d71      	ldr	r5, [pc, #452]	@ (34182fe0 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
34182e1a:	42a9      	cmp	r1, r5
34182e1c:	f001 807c 	beq.w	34183f18 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
34182e20:	4d70      	ldr	r5, [pc, #448]	@ (34182fe4 <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
34182e22:	42a9      	cmp	r1, r5
34182e24:	f001 867d 	beq.w	34184b22 <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
34182e28:	4d6f      	ldr	r5, [pc, #444]	@ (34182fe8 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
34182e2a:	42a9      	cmp	r1, r5
34182e2c:	f000 875b 	beq.w	34183ce6 <HAL_RCCEx_PeriphCLKConfig+0x10aa>
34182e30:	4e61      	ldr	r6, [pc, #388]	@ (34182fb8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182e32:	b2cf      	uxtb	r7, r1
34182e34:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182e38:	59bd      	ldr	r5, [r7, r6]
34182e3a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182e3e:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e42:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e46:	ea25 050c 	bic.w	r5, r5, ip
34182e4a:	fa01 f10e 	lsl.w	r1, r1, lr
34182e4e:	4329      	orrs	r1, r5
34182e50:	51b9      	str	r1, [r7, r6]
34182e52:	07df      	lsls	r7, r3, #31
34182e54:	d51a      	bpl.n	34182e8c <HAL_RCCEx_PeriphCLKConfig+0x250>
34182e56:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
34182e5a:	2d20      	cmp	r5, #32
34182e5c:	f001 8230 	beq.w	341842c0 <HAL_RCCEx_PeriphCLKConfig+0x1684>
34182e60:	2d30      	cmp	r5, #48	@ 0x30
34182e62:	f001 84a3 	beq.w	341847ac <HAL_RCCEx_PeriphCLKConfig+0x1b70>
34182e66:	2d10      	cmp	r5, #16
34182e68:	f000 8725 	beq.w	34183cb6 <HAL_RCCEx_PeriphCLKConfig+0x107a>
34182e6c:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
34182e70:	4e4d      	ldr	r6, [pc, #308]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182e72:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
34182e76:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182e7a:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
34182e7e:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
34182e82:	4329      	orrs	r1, r5
34182e84:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
34182e88:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182e8c:	079e      	lsls	r6, r3, #30
34182e8e:	d512      	bpl.n	34182eb6 <HAL_RCCEx_PeriphCLKConfig+0x27a>
34182e90:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
34182e94:	2d02      	cmp	r5, #2
34182e96:	f001 81bd 	beq.w	34184214 <HAL_RCCEx_PeriphCLKConfig+0x15d8>
34182e9a:	2d03      	cmp	r5, #3
34182e9c:	f001 8447 	beq.w	3418472e <HAL_RCCEx_PeriphCLKConfig+0x1af2>
34182ea0:	2d01      	cmp	r5, #1
34182ea2:	f000 8732 	beq.w	34183d0a <HAL_RCCEx_PeriphCLKConfig+0x10ce>
34182ea6:	4e40      	ldr	r6, [pc, #256]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ea8:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182eac:	f021 0107 	bic.w	r1, r1, #7
34182eb0:	4329      	orrs	r1, r5
34182eb2:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182eb6:	071d      	lsls	r5, r3, #28
34182eb8:	d515      	bpl.n	34182ee6 <HAL_RCCEx_PeriphCLKConfig+0x2aa>
34182eba:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
34182ebe:	4d3a      	ldr	r5, [pc, #232]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ec0:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
34182ec4:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
34182ec8:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
34182ecc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182ed0:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
34182ed4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34182ed8:	4331      	orrs	r1, r6
34182eda:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34182ede:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
34182ee2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34182ee6:	06d8      	lsls	r0, r3, #27
34182ee8:	d514      	bpl.n	34182f14 <HAL_RCCEx_PeriphCLKConfig+0x2d8>
34182eea:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
34182eee:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34182ef2:	f001 80cd 	beq.w	34184090 <HAL_RCCEx_PeriphCLKConfig+0x1454>
34182ef6:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34182efa:	d103      	bne.n	34182f04 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34182efc:	2640      	movs	r6, #64	@ 0x40
34182efe:	492a      	ldr	r1, [pc, #168]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f00:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34182f04:	4e28      	ldr	r6, [pc, #160]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f06:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182f0a:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
34182f0e:	4329      	orrs	r1, r5
34182f10:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182f14:	0699      	lsls	r1, r3, #26
34182f16:	d514      	bpl.n	34182f42 <HAL_RCCEx_PeriphCLKConfig+0x306>
34182f18:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
34182f1c:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
34182f20:	f001 80a1 	beq.w	34184066 <HAL_RCCEx_PeriphCLKConfig+0x142a>
34182f24:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34182f28:	d103      	bne.n	34182f32 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34182f2a:	2640      	movs	r6, #64	@ 0x40
34182f2c:	491e      	ldr	r1, [pc, #120]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f2e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34182f32:	4e1d      	ldr	r6, [pc, #116]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f34:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
34182f38:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
34182f3c:	4329      	orrs	r1, r5
34182f3e:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
34182f42:	065f      	lsls	r7, r3, #25
34182f44:	d509      	bpl.n	34182f5a <HAL_RCCEx_PeriphCLKConfig+0x31e>
34182f46:	4d18      	ldr	r5, [pc, #96]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f48:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
34182f4c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34182f50:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34182f54:	4331      	orrs	r1, r6
34182f56:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34182f5a:	061e      	lsls	r6, r3, #24
34182f5c:	d509      	bpl.n	34182f72 <HAL_RCCEx_PeriphCLKConfig+0x336>
34182f5e:	4d12      	ldr	r5, [pc, #72]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f60:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
34182f64:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34182f68:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
34182f6c:	4331      	orrs	r1, r6
34182f6e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34182f72:	05dd      	lsls	r5, r3, #23
34182f74:	d509      	bpl.n	34182f8a <HAL_RCCEx_PeriphCLKConfig+0x34e>
34182f76:	4d0c      	ldr	r5, [pc, #48]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f78:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
34182f7c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34182f80:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
34182f84:	4331      	orrs	r1, r6
34182f86:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34182f8a:	0598      	lsls	r0, r3, #22
34182f8c:	d53b      	bpl.n	34183006 <HAL_RCCEx_PeriphCLKConfig+0x3ca>
34182f8e:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
34182f92:	2e02      	cmp	r6, #2
34182f94:	f001 8093 	beq.w	341840be <HAL_RCCEx_PeriphCLKConfig+0x1482>
34182f98:	2e01      	cmp	r6, #1
34182f9a:	d127      	bne.n	34182fec <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34182f9c:	2540      	movs	r5, #64	@ 0x40
34182f9e:	4902      	ldr	r1, [pc, #8]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182fa0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34182fa4:	e022      	b.n	34182fec <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34182fa6:	bf00      	nop
34182fa8:	56028000 	.word	0x56028000
34182fac:	03020014 	.word	0x03020014
34182fb0:	03030014 	.word	0x03030014
34182fb4:	03010014 	.word	0x03010014
34182fb8:	56028144 	.word	0x56028144
34182fbc:	03020414 	.word	0x03020414
34182fc0:	03030414 	.word	0x03030414
34182fc4:	03010414 	.word	0x03010414
34182fc8:	03020814 	.word	0x03020814
34182fcc:	03030814 	.word	0x03030814
34182fd0:	03010814 	.word	0x03010814
34182fd4:	0302001c 	.word	0x0302001c
34182fd8:	0303001c 	.word	0x0303001c
34182fdc:	0301001c 	.word	0x0301001c
34182fe0:	0302041c 	.word	0x0302041c
34182fe4:	0303041c 	.word	0x0303041c
34182fe8:	0301041c 	.word	0x0301041c
34182fec:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
34182ff0:	4fb6      	ldr	r7, [pc, #728]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34182ff2:	1e4d      	subs	r5, r1, #1
34182ff4:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
34182ff8:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
34182ffc:	4331      	orrs	r1, r6
34182ffe:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
34183002:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
34183006:	0559      	lsls	r1, r3, #21
34183008:	d512      	bpl.n	34183030 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
3418300a:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
3418300e:	2d02      	cmp	r5, #2
34183010:	f001 813f 	beq.w	34184292 <HAL_RCCEx_PeriphCLKConfig+0x1656>
34183014:	2d01      	cmp	r5, #1
34183016:	d103      	bne.n	34183020 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34183018:	2640      	movs	r6, #64	@ 0x40
3418301a:	49ac      	ldr	r1, [pc, #688]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418301c:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183020:	4eaa      	ldr	r6, [pc, #680]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183022:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34183026:	f021 0103 	bic.w	r1, r1, #3
3418302a:	4329      	orrs	r1, r5
3418302c:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34183030:	04df      	lsls	r7, r3, #19
34183032:	d51e      	bpl.n	34183072 <HAL_RCCEx_PeriphCLKConfig+0x436>
34183034:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
34183038:	4da5      	ldr	r5, [pc, #660]	@ (341832d0 <HAL_RCCEx_PeriphCLKConfig+0x694>)
3418303a:	42a9      	cmp	r1, r5
3418303c:	f001 806b 	beq.w	34184116 <HAL_RCCEx_PeriphCLKConfig+0x14da>
34183040:	4da4      	ldr	r5, [pc, #656]	@ (341832d4 <HAL_RCCEx_PeriphCLKConfig+0x698>)
34183042:	42a9      	cmp	r1, r5
34183044:	f001 8487 	beq.w	34184956 <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
34183048:	4da3      	ldr	r5, [pc, #652]	@ (341832d8 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
3418304a:	42a9      	cmp	r1, r5
3418304c:	f000 860f 	beq.w	34183c6e <HAL_RCCEx_PeriphCLKConfig+0x1032>
34183050:	4ea2      	ldr	r6, [pc, #648]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183052:	b2cf      	uxtb	r7, r1
34183054:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183058:	59bd      	ldr	r5, [r7, r6]
3418305a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418305e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183062:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183066:	ea25 050c 	bic.w	r5, r5, ip
3418306a:	fa01 f10e 	lsl.w	r1, r1, lr
3418306e:	4329      	orrs	r1, r5
34183070:	51b9      	str	r1, [r7, r6]
34183072:	049e      	lsls	r6, r3, #18
34183074:	d51e      	bpl.n	341830b4 <HAL_RCCEx_PeriphCLKConfig+0x478>
34183076:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
3418307a:	4d99      	ldr	r5, [pc, #612]	@ (341832e0 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
3418307c:	42a9      	cmp	r1, r5
3418307e:	f001 8134 	beq.w	341842ea <HAL_RCCEx_PeriphCLKConfig+0x16ae>
34183082:	4d98      	ldr	r5, [pc, #608]	@ (341832e4 <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
34183084:	42a9      	cmp	r1, r5
34183086:	f001 83a9 	beq.w	341847dc <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
3418308a:	4d97      	ldr	r5, [pc, #604]	@ (341832e8 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
3418308c:	42a9      	cmp	r1, r5
3418308e:	f000 8600 	beq.w	34183c92 <HAL_RCCEx_PeriphCLKConfig+0x1056>
34183092:	4e92      	ldr	r6, [pc, #584]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183094:	b2cf      	uxtb	r7, r1
34183096:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418309a:	59bd      	ldr	r5, [r7, r6]
3418309c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341830a0:	fa0c fc0e 	lsl.w	ip, ip, lr
341830a4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341830a8:	ea25 050c 	bic.w	r5, r5, ip
341830ac:	fa01 f10e 	lsl.w	r1, r1, lr
341830b0:	4329      	orrs	r1, r5
341830b2:	51b9      	str	r1, [r7, r6]
341830b4:	045d      	lsls	r5, r3, #17
341830b6:	d51e      	bpl.n	341830f6 <HAL_RCCEx_PeriphCLKConfig+0x4ba>
341830b8:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
341830bc:	4d8b      	ldr	r5, [pc, #556]	@ (341832ec <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
341830be:	42a9      	cmp	r1, r5
341830c0:	f001 803e 	beq.w	34184140 <HAL_RCCEx_PeriphCLKConfig+0x1504>
341830c4:	4d8a      	ldr	r5, [pc, #552]	@ (341832f0 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
341830c6:	42a9      	cmp	r1, r5
341830c8:	f001 845a 	beq.w	34184980 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
341830cc:	4d89      	ldr	r5, [pc, #548]	@ (341832f4 <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
341830ce:	42a9      	cmp	r1, r5
341830d0:	f000 85d9 	beq.w	34183c86 <HAL_RCCEx_PeriphCLKConfig+0x104a>
341830d4:	4e81      	ldr	r6, [pc, #516]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341830d6:	b2cf      	uxtb	r7, r1
341830d8:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341830dc:	59bd      	ldr	r5, [r7, r6]
341830de:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341830e2:	fa0c fc0e 	lsl.w	ip, ip, lr
341830e6:	f3c1 4107 	ubfx	r1, r1, #16, #8
341830ea:	ea25 050c 	bic.w	r5, r5, ip
341830ee:	fa01 f10e 	lsl.w	r1, r1, lr
341830f2:	4329      	orrs	r1, r5
341830f4:	51b9      	str	r1, [r7, r6]
341830f6:	0418      	lsls	r0, r3, #16
341830f8:	d51e      	bpl.n	34183138 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
341830fa:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
341830fe:	4d7e      	ldr	r5, [pc, #504]	@ (341832f8 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
34183100:	42a9      	cmp	r1, r5
34183102:	f001 8072 	beq.w	341841ea <HAL_RCCEx_PeriphCLKConfig+0x15ae>
34183106:	4d7d      	ldr	r5, [pc, #500]	@ (341832fc <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
34183108:	42a9      	cmp	r1, r5
3418310a:	f001 82e6 	beq.w	341846da <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
3418310e:	4d7c      	ldr	r5, [pc, #496]	@ (34183300 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
34183110:	42a9      	cmp	r1, r5
34183112:	f000 85ee 	beq.w	34183cf2 <HAL_RCCEx_PeriphCLKConfig+0x10b6>
34183116:	4e71      	ldr	r6, [pc, #452]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183118:	b2cf      	uxtb	r7, r1
3418311a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418311e:	59bd      	ldr	r5, [r7, r6]
34183120:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183124:	fa0c fc0e 	lsl.w	ip, ip, lr
34183128:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418312c:	ea25 050c 	bic.w	r5, r5, ip
34183130:	fa01 f10e 	lsl.w	r1, r1, lr
34183134:	4329      	orrs	r1, r5
34183136:	51b9      	str	r1, [r7, r6]
34183138:	03d9      	lsls	r1, r3, #15
3418313a:	d51e      	bpl.n	3418317a <HAL_RCCEx_PeriphCLKConfig+0x53e>
3418313c:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
34183140:	4d70      	ldr	r5, [pc, #448]	@ (34183304 <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
34183142:	42a9      	cmp	r1, r5
34183144:	f000 8750 	beq.w	34183fe8 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
34183148:	4d6f      	ldr	r5, [pc, #444]	@ (34183308 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
3418314a:	42a9      	cmp	r1, r5
3418314c:	f001 8481 	beq.w	34184a52 <HAL_RCCEx_PeriphCLKConfig+0x1e16>
34183150:	4d6e      	ldr	r5, [pc, #440]	@ (3418330c <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
34183152:	42a9      	cmp	r1, r5
34183154:	f000 8591 	beq.w	34183c7a <HAL_RCCEx_PeriphCLKConfig+0x103e>
34183158:	4e60      	ldr	r6, [pc, #384]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418315a:	b2cf      	uxtb	r7, r1
3418315c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183160:	59bd      	ldr	r5, [r7, r6]
34183162:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183166:	fa0c fc0e 	lsl.w	ip, ip, lr
3418316a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418316e:	ea25 050c 	bic.w	r5, r5, ip
34183172:	fa01 f10e 	lsl.w	r1, r1, lr
34183176:	4329      	orrs	r1, r5
34183178:	51b9      	str	r1, [r7, r6]
3418317a:	039f      	lsls	r7, r3, #14
3418317c:	d51e      	bpl.n	341831bc <HAL_RCCEx_PeriphCLKConfig+0x580>
3418317e:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
34183182:	4d63      	ldr	r5, [pc, #396]	@ (34183310 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
34183184:	42a9      	cmp	r1, r5
34183186:	f000 86dc 	beq.w	34183f42 <HAL_RCCEx_PeriphCLKConfig+0x1306>
3418318a:	4d62      	ldr	r5, [pc, #392]	@ (34183314 <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
3418318c:	42a9      	cmp	r1, r5
3418318e:	f001 84df 	beq.w	34184b50 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
34183192:	4d61      	ldr	r5, [pc, #388]	@ (34183318 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
34183194:	42a9      	cmp	r1, r5
34183196:	f000 8594 	beq.w	34183cc2 <HAL_RCCEx_PeriphCLKConfig+0x1086>
3418319a:	4e50      	ldr	r6, [pc, #320]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418319c:	b2cf      	uxtb	r7, r1
3418319e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341831a2:	59bd      	ldr	r5, [r7, r6]
341831a4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341831a8:	fa0c fc0e 	lsl.w	ip, ip, lr
341831ac:	f3c1 4107 	ubfx	r1, r1, #16, #8
341831b0:	ea25 050c 	bic.w	r5, r5, ip
341831b4:	fa01 f10e 	lsl.w	r1, r1, lr
341831b8:	4329      	orrs	r1, r5
341831ba:	51b9      	str	r1, [r7, r6]
341831bc:	035e      	lsls	r6, r3, #13
341831be:	d51d      	bpl.n	341831fc <HAL_RCCEx_PeriphCLKConfig+0x5c0>
341831c0:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
341831c4:	4d55      	ldr	r5, [pc, #340]	@ (3418331c <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
341831c6:	42a9      	cmp	r1, r5
341831c8:	f000 8790 	beq.w	341840ec <HAL_RCCEx_PeriphCLKConfig+0x14b0>
341831cc:	4d54      	ldr	r5, [pc, #336]	@ (34183320 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
341831ce:	42a9      	cmp	r1, r5
341831d0:	d103      	bne.n	341831da <HAL_RCCEx_PeriphCLKConfig+0x59e>
341831d2:	2640      	movs	r6, #64	@ 0x40
341831d4:	4d3d      	ldr	r5, [pc, #244]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x690>)
341831d6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341831da:	4e40      	ldr	r6, [pc, #256]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341831dc:	b2cf      	uxtb	r7, r1
341831de:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341831e2:	59bd      	ldr	r5, [r7, r6]
341831e4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341831e8:	fa0c fc0e 	lsl.w	ip, ip, lr
341831ec:	f3c1 4107 	ubfx	r1, r1, #16, #8
341831f0:	ea25 050c 	bic.w	r5, r5, ip
341831f4:	fa01 f10e 	lsl.w	r1, r1, lr
341831f8:	4329      	orrs	r1, r5
341831fa:	51b9      	str	r1, [r7, r6]
341831fc:	031d      	lsls	r5, r3, #12
341831fe:	d51d      	bpl.n	3418323c <HAL_RCCEx_PeriphCLKConfig+0x600>
34183200:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
34183204:	4d47      	ldr	r5, [pc, #284]	@ (34183324 <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
34183206:	42a9      	cmp	r1, r5
34183208:	f001 8019 	beq.w	3418423e <HAL_RCCEx_PeriphCLKConfig+0x1602>
3418320c:	4d46      	ldr	r5, [pc, #280]	@ (34183328 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
3418320e:	42a9      	cmp	r1, r5
34183210:	d103      	bne.n	3418321a <HAL_RCCEx_PeriphCLKConfig+0x5de>
34183212:	2640      	movs	r6, #64	@ 0x40
34183214:	4d2d      	ldr	r5, [pc, #180]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183216:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418321a:	4e30      	ldr	r6, [pc, #192]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418321c:	b2cf      	uxtb	r7, r1
3418321e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183222:	59bd      	ldr	r5, [r7, r6]
34183224:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183228:	fa0c fc0e 	lsl.w	ip, ip, lr
3418322c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183230:	ea25 050c 	bic.w	r5, r5, ip
34183234:	fa01 f10e 	lsl.w	r1, r1, lr
34183238:	4329      	orrs	r1, r5
3418323a:	51b9      	str	r1, [r7, r6]
3418323c:	02d8      	lsls	r0, r3, #11
3418323e:	d51d      	bpl.n	3418327c <HAL_RCCEx_PeriphCLKConfig+0x640>
34183240:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
34183244:	4d39      	ldr	r5, [pc, #228]	@ (3418332c <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
34183246:	42a9      	cmp	r1, r5
34183248:	f000 878f 	beq.w	3418416a <HAL_RCCEx_PeriphCLKConfig+0x152e>
3418324c:	4d38      	ldr	r5, [pc, #224]	@ (34183330 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
3418324e:	42a9      	cmp	r1, r5
34183250:	d103      	bne.n	3418325a <HAL_RCCEx_PeriphCLKConfig+0x61e>
34183252:	2640      	movs	r6, #64	@ 0x40
34183254:	4d1d      	ldr	r5, [pc, #116]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183256:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418325a:	4e20      	ldr	r6, [pc, #128]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418325c:	b2cf      	uxtb	r7, r1
3418325e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183262:	59bd      	ldr	r5, [r7, r6]
34183264:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183268:	fa0c fc0e 	lsl.w	ip, ip, lr
3418326c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183270:	ea25 050c 	bic.w	r5, r5, ip
34183274:	fa01 f10e 	lsl.w	r1, r1, lr
34183278:	4329      	orrs	r1, r5
3418327a:	51b9      	str	r1, [r7, r6]
3418327c:	0299      	lsls	r1, r3, #10
3418327e:	d51d      	bpl.n	341832bc <HAL_RCCEx_PeriphCLKConfig+0x680>
34183280:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
34183284:	4d2b      	ldr	r5, [pc, #172]	@ (34183334 <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
34183286:	42a9      	cmp	r1, r5
34183288:	f000 85f4 	beq.w	34183e74 <HAL_RCCEx_PeriphCLKConfig+0x1238>
3418328c:	4d2a      	ldr	r5, [pc, #168]	@ (34183338 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
3418328e:	42a9      	cmp	r1, r5
34183290:	d103      	bne.n	3418329a <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183292:	2640      	movs	r6, #64	@ 0x40
34183294:	4d0d      	ldr	r5, [pc, #52]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183296:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418329a:	4e10      	ldr	r6, [pc, #64]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418329c:	b2cf      	uxtb	r7, r1
3418329e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341832a2:	59bd      	ldr	r5, [r7, r6]
341832a4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341832a8:	fa0c fc0e 	lsl.w	ip, ip, lr
341832ac:	f3c1 4107 	ubfx	r1, r1, #16, #8
341832b0:	ea25 050c 	bic.w	r5, r5, ip
341832b4:	fa01 f10e 	lsl.w	r1, r1, lr
341832b8:	4329      	orrs	r1, r5
341832ba:	51b9      	str	r1, [r7, r6]
341832bc:	025f      	lsls	r7, r3, #9
341832be:	d559      	bpl.n	34183374 <HAL_RCCEx_PeriphCLKConfig+0x738>
341832c0:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
341832c4:	4d1d      	ldr	r5, [pc, #116]	@ (3418333c <HAL_RCCEx_PeriphCLKConfig+0x700>)
341832c6:	42a9      	cmp	r1, r5
341832c8:	e03a      	b.n	34183340 <HAL_RCCEx_PeriphCLKConfig+0x704>
341832ca:	bf00      	nop
341832cc:	56028000 	.word	0x56028000
341832d0:	0702000c 	.word	0x0702000c
341832d4:	0703000c 	.word	0x0703000c
341832d8:	0701000c 	.word	0x0701000c
341832dc:	56028144 	.word	0x56028144
341832e0:	0702040c 	.word	0x0702040c
341832e4:	0703040c 	.word	0x0703040c
341832e8:	0701040c 	.word	0x0701040c
341832ec:	0702080c 	.word	0x0702080c
341832f0:	0703080c 	.word	0x0703080c
341832f4:	0701080c 	.word	0x0701080c
341832f8:	07020c0c 	.word	0x07020c0c
341832fc:	07030c0c 	.word	0x07030c0c
34183300:	07010c0c 	.word	0x07010c0c
34183304:	0702100c 	.word	0x0702100c
34183308:	0703100c 	.word	0x0703100c
3418330c:	0701100c 	.word	0x0701100c
34183310:	0702140c 	.word	0x0702140c
34183314:	0703140c 	.word	0x0703140c
34183318:	0701140c 	.word	0x0701140c
3418331c:	0702082c 	.word	0x0702082c
34183320:	0701082c 	.word	0x0701082c
34183324:	07020c2c 	.word	0x07020c2c
34183328:	07010c2c 	.word	0x07010c2c
3418332c:	0702102c 	.word	0x0702102c
34183330:	0701102c 	.word	0x0701102c
34183334:	0702142c 	.word	0x0702142c
34183338:	0701142c 	.word	0x0701142c
3418333c:	0702182c 	.word	0x0702182c
34183340:	f001 807b 	beq.w	3418443a <HAL_RCCEx_PeriphCLKConfig+0x17fe>
34183344:	4dbf      	ldr	r5, [pc, #764]	@ (34183644 <HAL_RCCEx_PeriphCLKConfig+0xa08>)
34183346:	42a9      	cmp	r1, r5
34183348:	d103      	bne.n	34183352 <HAL_RCCEx_PeriphCLKConfig+0x716>
3418334a:	2640      	movs	r6, #64	@ 0x40
3418334c:	4dbe      	ldr	r5, [pc, #760]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
3418334e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183352:	4ebe      	ldr	r6, [pc, #760]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183354:	b2cf      	uxtb	r7, r1
34183356:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418335a:	59bd      	ldr	r5, [r7, r6]
3418335c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183360:	fa0c fc0e 	lsl.w	ip, ip, lr
34183364:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183368:	ea25 050c 	bic.w	r5, r5, ip
3418336c:	fa01 f10e 	lsl.w	r1, r1, lr
34183370:	4329      	orrs	r1, r5
34183372:	51b9      	str	r1, [r7, r6]
34183374:	021e      	lsls	r6, r3, #8
34183376:	d515      	bpl.n	341833a4 <HAL_RCCEx_PeriphCLKConfig+0x768>
34183378:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
3418337c:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34183380:	f001 80c7 	beq.w	34184512 <HAL_RCCEx_PeriphCLKConfig+0x18d6>
34183384:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
34183388:	f001 8291 	beq.w	341848ae <HAL_RCCEx_PeriphCLKConfig+0x1c72>
3418338c:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34183390:	f000 84e8 	beq.w	34183d64 <HAL_RCCEx_PeriphCLKConfig+0x1128>
34183394:	4eac      	ldr	r6, [pc, #688]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183396:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
3418339a:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
3418339e:	4329      	orrs	r1, r5
341833a0:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
341833a4:	01dd      	lsls	r5, r3, #7
341833a6:	d514      	bpl.n	341833d2 <HAL_RCCEx_PeriphCLKConfig+0x796>
341833a8:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
341833ac:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
341833b0:	f000 86f0 	beq.w	34184194 <HAL_RCCEx_PeriphCLKConfig+0x1558>
341833b4:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
341833b8:	d103      	bne.n	341833c2 <HAL_RCCEx_PeriphCLKConfig+0x786>
341833ba:	2640      	movs	r6, #64	@ 0x40
341833bc:	49a2      	ldr	r1, [pc, #648]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341833be:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341833c2:	4ea1      	ldr	r6, [pc, #644]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341833c4:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
341833c8:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
341833cc:	4329      	orrs	r1, r5
341833ce:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
341833d2:	0198      	lsls	r0, r3, #6
341833d4:	d515      	bpl.n	34183402 <HAL_RCCEx_PeriphCLKConfig+0x7c6>
341833d6:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
341833da:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
341833de:	f001 8017 	beq.w	34184410 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
341833e2:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
341833e6:	f001 8349 	beq.w	34184a7c <HAL_RCCEx_PeriphCLKConfig+0x1e40>
341833ea:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
341833ee:	f000 84ae 	beq.w	34183d4e <HAL_RCCEx_PeriphCLKConfig+0x1112>
341833f2:	4e95      	ldr	r6, [pc, #596]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341833f4:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
341833f8:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
341833fc:	4329      	orrs	r1, r5
341833fe:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
34183402:	0159      	lsls	r1, r3, #5
34183404:	d512      	bpl.n	3418342c <HAL_RCCEx_PeriphCLKConfig+0x7f0>
34183406:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
3418340a:	2d20      	cmp	r5, #32
3418340c:	f001 802c 	beq.w	34184468 <HAL_RCCEx_PeriphCLKConfig+0x182c>
34183410:	2d10      	cmp	r5, #16
34183412:	d103      	bne.n	3418341c <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34183414:	2640      	movs	r6, #64	@ 0x40
34183416:	498c      	ldr	r1, [pc, #560]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183418:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418341c:	4e8a      	ldr	r6, [pc, #552]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
3418341e:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
34183422:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34183426:	4329      	orrs	r1, r5
34183428:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
3418342c:	00df      	lsls	r7, r3, #3
3418342e:	d521      	bpl.n	34183474 <HAL_RCCEx_PeriphCLKConfig+0x838>
34183430:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
34183434:	4d86      	ldr	r5, [pc, #536]	@ (34183650 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
34183436:	42a9      	cmp	r1, r5
34183438:	f001 80d2 	beq.w	341845e0 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
3418343c:	4d85      	ldr	r5, [pc, #532]	@ (34183654 <HAL_RCCEx_PeriphCLKConfig+0xa18>)
3418343e:	42a9      	cmp	r1, r5
34183440:	f001 81e1 	beq.w	34184806 <HAL_RCCEx_PeriphCLKConfig+0x1bca>
34183444:	4d84      	ldr	r5, [pc, #528]	@ (34183658 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
34183446:	42a9      	cmp	r1, r5
34183448:	f000 8498 	beq.w	34183d7c <HAL_RCCEx_PeriphCLKConfig+0x1140>
3418344c:	4e7f      	ldr	r6, [pc, #508]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418344e:	fa5f fe81 	uxtb.w	lr, r1
34183452:	f3c1 2704 	ubfx	r7, r1, #8, #5
34183456:	f85e 5006 	ldr.w	r5, [lr, r6]
3418345a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418345e:	fa0c fc07 	lsl.w	ip, ip, r7
34183462:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183466:	ea25 0c0c 	bic.w	ip, r5, ip
3418346a:	40b9      	lsls	r1, r7
3418346c:	ea4c 0101 	orr.w	r1, ip, r1
34183470:	f84e 1006 	str.w	r1, [lr, r6]
34183474:	009e      	lsls	r6, r3, #2
34183476:	d520      	bpl.n	341834ba <HAL_RCCEx_PeriphCLKConfig+0x87e>
34183478:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
3418347c:	4977      	ldr	r1, [pc, #476]	@ (3418365c <HAL_RCCEx_PeriphCLKConfig+0xa20>)
3418347e:	428b      	cmp	r3, r1
34183480:	f000 869f 	beq.w	341841c2 <HAL_RCCEx_PeriphCLKConfig+0x1586>
34183484:	4976      	ldr	r1, [pc, #472]	@ (34183660 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
34183486:	428b      	cmp	r3, r1
34183488:	f001 8113 	beq.w	341846b2 <HAL_RCCEx_PeriphCLKConfig+0x1a76>
3418348c:	4975      	ldr	r1, [pc, #468]	@ (34183664 <HAL_RCCEx_PeriphCLKConfig+0xa28>)
3418348e:	428b      	cmp	r3, r1
34183490:	f000 8441 	beq.w	34183d16 <HAL_RCCEx_PeriphCLKConfig+0x10da>
34183494:	4e6d      	ldr	r6, [pc, #436]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183496:	fa5f fc83 	uxtb.w	ip, r3
3418349a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418349e:	f85c 1006 	ldr.w	r1, [ip, r6]
341834a2:	0e1d      	lsrs	r5, r3, #24
341834a4:	fa05 f50e 	lsl.w	r5, r5, lr
341834a8:	f3c3 4307 	ubfx	r3, r3, #16, #8
341834ac:	ea21 0105 	bic.w	r1, r1, r5
341834b0:	fa03 f30e 	lsl.w	r3, r3, lr
341834b4:	430b      	orrs	r3, r1
341834b6:	f84c 3006 	str.w	r3, [ip, r6]
341834ba:	07d5      	lsls	r5, r2, #31
341834bc:	d512      	bpl.n	341834e4 <HAL_RCCEx_PeriphCLKConfig+0x8a8>
341834be:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
341834c2:	2902      	cmp	r1, #2
341834c4:	f000 84eb 	beq.w	34183e9e <HAL_RCCEx_PeriphCLKConfig+0x1262>
341834c8:	2903      	cmp	r1, #3
341834ca:	f001 82ec 	beq.w	34184aa6 <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
341834ce:	2901      	cmp	r1, #1
341834d0:	f000 8437 	beq.w	34183d42 <HAL_RCCEx_PeriphCLKConfig+0x1106>
341834d4:	4d5c      	ldr	r5, [pc, #368]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341834d6:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
341834da:	f023 0307 	bic.w	r3, r3, #7
341834de:	430b      	orrs	r3, r1
341834e0:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
341834e4:	0790      	lsls	r0, r2, #30
341834e6:	d520      	bpl.n	3418352a <HAL_RCCEx_PeriphCLKConfig+0x8ee>
341834e8:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
341834ec:	495e      	ldr	r1, [pc, #376]	@ (34183668 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
341834ee:	428b      	cmp	r3, r1
341834f0:	f000 87d1 	beq.w	34184496 <HAL_RCCEx_PeriphCLKConfig+0x185a>
341834f4:	495d      	ldr	r1, [pc, #372]	@ (3418366c <HAL_RCCEx_PeriphCLKConfig+0xa30>)
341834f6:	428b      	cmp	r3, r1
341834f8:	f001 81ee 	beq.w	341848d8 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
341834fc:	495c      	ldr	r1, [pc, #368]	@ (34183670 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
341834fe:	428b      	cmp	r3, r1
34183500:	f000 8414 	beq.w	34183d2c <HAL_RCCEx_PeriphCLKConfig+0x10f0>
34183504:	4e51      	ldr	r6, [pc, #324]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183506:	fa5f fc83 	uxtb.w	ip, r3
3418350a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418350e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183512:	0e1d      	lsrs	r5, r3, #24
34183514:	fa05 f50e 	lsl.w	r5, r5, lr
34183518:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418351c:	ea21 0105 	bic.w	r1, r1, r5
34183520:	fa03 f30e 	lsl.w	r3, r3, lr
34183524:	430b      	orrs	r3, r1
34183526:	f84c 3006 	str.w	r3, [ip, r6]
3418352a:	0751      	lsls	r1, r2, #29
3418352c:	d520      	bpl.n	34183570 <HAL_RCCEx_PeriphCLKConfig+0x934>
3418352e:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
34183532:	4950      	ldr	r1, [pc, #320]	@ (34183674 <HAL_RCCEx_PeriphCLKConfig+0xa38>)
34183534:	428b      	cmp	r3, r1
34183536:	f001 8001 	beq.w	3418453c <HAL_RCCEx_PeriphCLKConfig+0x1900>
3418353a:	494f      	ldr	r1, [pc, #316]	@ (34183678 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
3418353c:	428b      	cmp	r3, r1
3418353e:	f001 8177 	beq.w	34184830 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
34183542:	494e      	ldr	r1, [pc, #312]	@ (3418367c <HAL_RCCEx_PeriphCLKConfig+0xa40>)
34183544:	428b      	cmp	r3, r1
34183546:	f000 8413 	beq.w	34183d70 <HAL_RCCEx_PeriphCLKConfig+0x1134>
3418354a:	4e40      	ldr	r6, [pc, #256]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418354c:	fa5f fc83 	uxtb.w	ip, r3
34183550:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183554:	f85c 1006 	ldr.w	r1, [ip, r6]
34183558:	0e1d      	lsrs	r5, r3, #24
3418355a:	fa05 f50e 	lsl.w	r5, r5, lr
3418355e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183562:	ea21 0105 	bic.w	r1, r1, r5
34183566:	fa03 f30e 	lsl.w	r3, r3, lr
3418356a:	430b      	orrs	r3, r1
3418356c:	f84c 3006 	str.w	r3, [ip, r6]
34183570:	0713      	lsls	r3, r2, #28
34183572:	d520      	bpl.n	341835b6 <HAL_RCCEx_PeriphCLKConfig+0x97a>
34183574:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
34183578:	4941      	ldr	r1, [pc, #260]	@ (34183680 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
3418357a:	428b      	cmp	r3, r1
3418357c:	f000 84a3 	beq.w	34183ec6 <HAL_RCCEx_PeriphCLKConfig+0x128a>
34183580:	4940      	ldr	r1, [pc, #256]	@ (34183684 <HAL_RCCEx_PeriphCLKConfig+0xa48>)
34183582:	428b      	cmp	r3, r1
34183584:	f001 82f9 	beq.w	34184b7a <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
34183588:	493f      	ldr	r1, [pc, #252]	@ (34183688 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
3418358a:	428b      	cmp	r3, r1
3418358c:	f000 83c9 	beq.w	34183d22 <HAL_RCCEx_PeriphCLKConfig+0x10e6>
34183590:	4e2e      	ldr	r6, [pc, #184]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183592:	fa5f fc83 	uxtb.w	ip, r3
34183596:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418359a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418359e:	0e1d      	lsrs	r5, r3, #24
341835a0:	fa05 f50e 	lsl.w	r5, r5, lr
341835a4:	f3c3 4307 	ubfx	r3, r3, #16, #8
341835a8:	ea21 0105 	bic.w	r1, r1, r5
341835ac:	fa03 f30e 	lsl.w	r3, r3, lr
341835b0:	430b      	orrs	r3, r1
341835b2:	f84c 3006 	str.w	r3, [ip, r6]
341835b6:	06d7      	lsls	r7, r2, #27
341835b8:	d520      	bpl.n	341835fc <HAL_RCCEx_PeriphCLKConfig+0x9c0>
341835ba:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
341835be:	4933      	ldr	r1, [pc, #204]	@ (3418368c <HAL_RCCEx_PeriphCLKConfig+0xa50>)
341835c0:	428b      	cmp	r3, r1
341835c2:	f000 8710 	beq.w	341843e6 <HAL_RCCEx_PeriphCLKConfig+0x17aa>
341835c6:	4932      	ldr	r1, [pc, #200]	@ (34183690 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
341835c8:	428b      	cmp	r3, r1
341835ca:	f001 81af 	beq.w	3418492c <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
341835ce:	4931      	ldr	r1, [pc, #196]	@ (34183694 <HAL_RCCEx_PeriphCLKConfig+0xa58>)
341835d0:	428b      	cmp	r3, r1
341835d2:	f000 83c2 	beq.w	34183d5a <HAL_RCCEx_PeriphCLKConfig+0x111e>
341835d6:	4e1d      	ldr	r6, [pc, #116]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341835d8:	fa5f fc83 	uxtb.w	ip, r3
341835dc:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341835e0:	f85c 1006 	ldr.w	r1, [ip, r6]
341835e4:	0e1d      	lsrs	r5, r3, #24
341835e6:	fa05 f50e 	lsl.w	r5, r5, lr
341835ea:	f3c3 4307 	ubfx	r3, r3, #16, #8
341835ee:	ea21 0105 	bic.w	r1, r1, r5
341835f2:	fa03 f30e 	lsl.w	r3, r3, lr
341835f6:	430b      	orrs	r3, r1
341835f8:	f84c 3006 	str.w	r3, [ip, r6]
341835fc:	0696      	lsls	r6, r2, #26
341835fe:	d551      	bpl.n	341836a4 <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183600:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34183604:	4924      	ldr	r1, [pc, #144]	@ (34183698 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
34183606:	428b      	cmp	r3, r1
34183608:	f000 8471 	beq.w	34183eee <HAL_RCCEx_PeriphCLKConfig+0x12b2>
3418360c:	4923      	ldr	r1, [pc, #140]	@ (3418369c <HAL_RCCEx_PeriphCLKConfig+0xa60>)
3418360e:	428b      	cmp	r3, r1
34183610:	f001 82c8 	beq.w	34184ba4 <HAL_RCCEx_PeriphCLKConfig+0x1f68>
34183614:	4922      	ldr	r1, [pc, #136]	@ (341836a0 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
34183616:	428b      	cmp	r3, r1
34183618:	f000 838e 	beq.w	34183d38 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
3418361c:	4e0b      	ldr	r6, [pc, #44]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418361e:	fa5f fc83 	uxtb.w	ip, r3
34183622:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183626:	f85c 1006 	ldr.w	r1, [ip, r6]
3418362a:	0e1d      	lsrs	r5, r3, #24
3418362c:	fa05 f50e 	lsl.w	r5, r5, lr
34183630:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183634:	ea21 0105 	bic.w	r1, r1, r5
34183638:	fa03 f30e 	lsl.w	r3, r3, lr
3418363c:	430b      	orrs	r3, r1
3418363e:	f84c 3006 	str.w	r3, [ip, r6]
34183642:	e02f      	b.n	341836a4 <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183644:	0701182c 	.word	0x0701182c
34183648:	56028000 	.word	0x56028000
3418364c:	56028144 	.word	0x56028144
34183650:	07021418 	.word	0x07021418
34183654:	07031418 	.word	0x07031418
34183658:	07011418 	.word	0x07011418
3418365c:	07021818 	.word	0x07021818
34183660:	07031818 	.word	0x07031818
34183664:	07011818 	.word	0x07011818
34183668:	07020420 	.word	0x07020420
3418366c:	07030420 	.word	0x07030420
34183670:	07010420 	.word	0x07010420
34183674:	07020820 	.word	0x07020820
34183678:	07030820 	.word	0x07030820
3418367c:	07010820 	.word	0x07010820
34183680:	07020c20 	.word	0x07020c20
34183684:	07030c20 	.word	0x07030c20
34183688:	07010c20 	.word	0x07010c20
3418368c:	07021020 	.word	0x07021020
34183690:	07031020 	.word	0x07031020
34183694:	07011020 	.word	0x07011020
34183698:	07021420 	.word	0x07021420
3418369c:	07031420 	.word	0x07031420
341836a0:	07011420 	.word	0x07011420
341836a4:	0655      	lsls	r5, r2, #25
341836a6:	d520      	bpl.n	341836ea <HAL_RCCEx_PeriphCLKConfig+0xaae>
341836a8:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341836ac:	49c4      	ldr	r1, [pc, #784]	@ (341839c0 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
341836ae:	428b      	cmp	r3, r1
341836b0:	f000 8782 	beq.w	341845b8 <HAL_RCCEx_PeriphCLKConfig+0x197c>
341836b4:	49c3      	ldr	r1, [pc, #780]	@ (341839c4 <HAL_RCCEx_PeriphCLKConfig+0xd88>)
341836b6:	428b      	cmp	r3, r1
341836b8:	f000 87a7 	beq.w	3418460a <HAL_RCCEx_PeriphCLKConfig+0x19ce>
341836bc:	49c2      	ldr	r1, [pc, #776]	@ (341839c8 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
341836be:	428b      	cmp	r3, r1
341836c0:	f000 8362 	beq.w	34183d88 <HAL_RCCEx_PeriphCLKConfig+0x114c>
341836c4:	4ec1      	ldr	r6, [pc, #772]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341836c6:	fa5f fc83 	uxtb.w	ip, r3
341836ca:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341836ce:	f85c 1006 	ldr.w	r1, [ip, r6]
341836d2:	0e1d      	lsrs	r5, r3, #24
341836d4:	fa05 f50e 	lsl.w	r5, r5, lr
341836d8:	f3c3 4307 	ubfx	r3, r3, #16, #8
341836dc:	ea21 0105 	bic.w	r1, r1, r5
341836e0:	fa03 f30e 	lsl.w	r3, r3, lr
341836e4:	430b      	orrs	r3, r1
341836e6:	f84c 3006 	str.w	r3, [ip, r6]
341836ea:	05d0      	lsls	r0, r2, #23
341836ec:	d520      	bpl.n	34183730 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
341836ee:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
341836f2:	49b7      	ldr	r1, [pc, #732]	@ (341839d0 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
341836f4:	428b      	cmp	r3, r1
341836f6:	f000 8735 	beq.w	34184564 <HAL_RCCEx_PeriphCLKConfig+0x1928>
341836fa:	49b6      	ldr	r1, [pc, #728]	@ (341839d4 <HAL_RCCEx_PeriphCLKConfig+0xd98>)
341836fc:	428b      	cmp	r3, r1
341836fe:	f000 8799 	beq.w	34184634 <HAL_RCCEx_PeriphCLKConfig+0x19f8>
34183702:	49b5      	ldr	r1, [pc, #724]	@ (341839d8 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
34183704:	428b      	cmp	r3, r1
34183706:	f000 834f 	beq.w	34183da8 <HAL_RCCEx_PeriphCLKConfig+0x116c>
3418370a:	4eb0      	ldr	r6, [pc, #704]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418370c:	fa5f fc83 	uxtb.w	ip, r3
34183710:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183714:	f85c 1006 	ldr.w	r1, [ip, r6]
34183718:	0e1d      	lsrs	r5, r3, #24
3418371a:	fa05 f50e 	lsl.w	r5, r5, lr
3418371e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183722:	ea21 0105 	bic.w	r1, r1, r5
34183726:	fa03 f30e 	lsl.w	r3, r3, lr
3418372a:	430b      	orrs	r3, r1
3418372c:	f84c 3006 	str.w	r3, [ip, r6]
34183730:	0591      	lsls	r1, r2, #22
34183732:	d520      	bpl.n	34183776 <HAL_RCCEx_PeriphCLKConfig+0xb3a>
34183734:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34183738:	49a8      	ldr	r1, [pc, #672]	@ (341839dc <HAL_RCCEx_PeriphCLKConfig+0xda0>)
3418373a:	428b      	cmp	r3, r1
3418373c:	f000 8372 	beq.w	34183e24 <HAL_RCCEx_PeriphCLKConfig+0x11e8>
34183740:	49a7      	ldr	r1, [pc, #668]	@ (341839e0 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
34183742:	428b      	cmp	r3, r1
34183744:	f001 809e 	beq.w	34184884 <HAL_RCCEx_PeriphCLKConfig+0x1c48>
34183748:	49a6      	ldr	r1, [pc, #664]	@ (341839e4 <HAL_RCCEx_PeriphCLKConfig+0xda8>)
3418374a:	428b      	cmp	r3, r1
3418374c:	f000 8340 	beq.w	34183dd0 <HAL_RCCEx_PeriphCLKConfig+0x1194>
34183750:	4e9e      	ldr	r6, [pc, #632]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183752:	fa5f fc83 	uxtb.w	ip, r3
34183756:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418375a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418375e:	0e1d      	lsrs	r5, r3, #24
34183760:	fa05 f50e 	lsl.w	r5, r5, lr
34183764:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183768:	ea21 0105 	bic.w	r1, r1, r5
3418376c:	fa03 f30e 	lsl.w	r3, r3, lr
34183770:	430b      	orrs	r3, r1
34183772:	f84c 3006 	str.w	r3, [ip, r6]
34183776:	0553      	lsls	r3, r2, #21
34183778:	d520      	bpl.n	341837bc <HAL_RCCEx_PeriphCLKConfig+0xb80>
3418377a:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
3418377e:	499a      	ldr	r1, [pc, #616]	@ (341839e8 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
34183780:	428b      	cmp	r3, r1
34183782:	f000 86b1 	beq.w	341844e8 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
34183786:	4999      	ldr	r1, [pc, #612]	@ (341839ec <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
34183788:	428b      	cmp	r3, r1
3418378a:	f000 8768 	beq.w	3418465e <HAL_RCCEx_PeriphCLKConfig+0x1a22>
3418378e:	4998      	ldr	r1, [pc, #608]	@ (341839f0 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
34183790:	428b      	cmp	r3, r1
34183792:	f000 8313 	beq.w	34183dbc <HAL_RCCEx_PeriphCLKConfig+0x1180>
34183796:	4e8d      	ldr	r6, [pc, #564]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183798:	fa5f fc83 	uxtb.w	ip, r3
3418379c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341837a0:	f85c 1006 	ldr.w	r1, [ip, r6]
341837a4:	0e1d      	lsrs	r5, r3, #24
341837a6:	fa05 f50e 	lsl.w	r5, r5, lr
341837aa:	f3c3 4307 	ubfx	r3, r3, #16, #8
341837ae:	ea21 0105 	bic.w	r1, r1, r5
341837b2:	fa03 f30e 	lsl.w	r3, r3, lr
341837b6:	430b      	orrs	r3, r1
341837b8:	f84c 3006 	str.w	r3, [ip, r6]
341837bc:	0517      	lsls	r7, r2, #20
341837be:	d520      	bpl.n	34183802 <HAL_RCCEx_PeriphCLKConfig+0xbc6>
341837c0:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
341837c4:	498b      	ldr	r1, [pc, #556]	@ (341839f4 <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
341837c6:	428b      	cmp	r3, r1
341837c8:	f000 85b9 	beq.w	3418433e <HAL_RCCEx_PeriphCLKConfig+0x1702>
341837cc:	498a      	ldr	r1, [pc, #552]	@ (341839f8 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
341837ce:	428b      	cmp	r3, r1
341837d0:	f001 817d 	beq.w	34184ace <HAL_RCCEx_PeriphCLKConfig+0x1e92>
341837d4:	4989      	ldr	r1, [pc, #548]	@ (341839fc <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
341837d6:	428b      	cmp	r3, r1
341837d8:	f000 8304 	beq.w	34183de4 <HAL_RCCEx_PeriphCLKConfig+0x11a8>
341837dc:	4e7b      	ldr	r6, [pc, #492]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341837de:	fa5f fc83 	uxtb.w	ip, r3
341837e2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341837e6:	f85c 1006 	ldr.w	r1, [ip, r6]
341837ea:	0e1d      	lsrs	r5, r3, #24
341837ec:	fa05 f50e 	lsl.w	r5, r5, lr
341837f0:	f3c3 4307 	ubfx	r3, r3, #16, #8
341837f4:	ea21 0105 	bic.w	r1, r1, r5
341837f8:	fa03 f30e 	lsl.w	r3, r3, lr
341837fc:	430b      	orrs	r3, r1
341837fe:	f84c 3006 	str.w	r3, [ip, r6]
34183802:	04d6      	lsls	r6, r2, #19
34183804:	d520      	bpl.n	34183848 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
34183806:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
3418380a:	497d      	ldr	r1, [pc, #500]	@ (34183a00 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
3418380c:	428b      	cmp	r3, r1
3418380e:	f000 86be 	beq.w	3418458e <HAL_RCCEx_PeriphCLKConfig+0x1952>
34183812:	497c      	ldr	r1, [pc, #496]	@ (34183a04 <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
34183814:	428b      	cmp	r3, r1
34183816:	f000 8737 	beq.w	34184688 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
3418381a:	497b      	ldr	r1, [pc, #492]	@ (34183a08 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
3418381c:	428b      	cmp	r3, r1
3418381e:	f000 82c8 	beq.w	34183db2 <HAL_RCCEx_PeriphCLKConfig+0x1176>
34183822:	4e6a      	ldr	r6, [pc, #424]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183824:	fa5f fc83 	uxtb.w	ip, r3
34183828:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418382c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183830:	0e1d      	lsrs	r5, r3, #24
34183832:	fa05 f50e 	lsl.w	r5, r5, lr
34183836:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418383a:	ea21 0105 	bic.w	r1, r1, r5
3418383e:	fa03 f30e 	lsl.w	r3, r3, lr
34183842:	430b      	orrs	r3, r1
34183844:	f84c 3006 	str.w	r3, [ip, r6]
34183848:	0495      	lsls	r5, r2, #18
3418384a:	d520      	bpl.n	3418388e <HAL_RCCEx_PeriphCLKConfig+0xc52>
3418384c:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
34183850:	496e      	ldr	r1, [pc, #440]	@ (34183a0c <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
34183852:	428b      	cmp	r3, r1
34183854:	f000 82fa 	beq.w	34183e4c <HAL_RCCEx_PeriphCLKConfig+0x1210>
34183858:	496d      	ldr	r1, [pc, #436]	@ (34183a10 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
3418385a:	428b      	cmp	r3, r1
3418385c:	f001 814c 	beq.w	34184af8 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
34183860:	496c      	ldr	r1, [pc, #432]	@ (34183a14 <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
34183862:	428b      	cmp	r3, r1
34183864:	f000 82b9 	beq.w	34183dda <HAL_RCCEx_PeriphCLKConfig+0x119e>
34183868:	4e58      	ldr	r6, [pc, #352]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418386a:	fa5f fc83 	uxtb.w	ip, r3
3418386e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183872:	f85c 1006 	ldr.w	r1, [ip, r6]
34183876:	0e1d      	lsrs	r5, r3, #24
34183878:	fa05 f50e 	lsl.w	r5, r5, lr
3418387c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183880:	ea21 0105 	bic.w	r1, r1, r5
34183884:	fa03 f30e 	lsl.w	r3, r3, lr
34183888:	430b      	orrs	r3, r1
3418388a:	f84c 3006 	str.w	r3, [ip, r6]
3418388e:	0450      	lsls	r0, r2, #17
34183890:	d520      	bpl.n	341838d4 <HAL_RCCEx_PeriphCLKConfig+0xc98>
34183892:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
34183896:	4960      	ldr	r1, [pc, #384]	@ (34183a18 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
34183898:	428b      	cmp	r3, r1
3418389a:	f000 8610 	beq.w	341844be <HAL_RCCEx_PeriphCLKConfig+0x1882>
3418389e:	495f      	ldr	r1, [pc, #380]	@ (34183a1c <HAL_RCCEx_PeriphCLKConfig+0xde0>)
341838a0:	428b      	cmp	r3, r1
341838a2:	f000 87da 	beq.w	3418485a <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
341838a6:	495e      	ldr	r1, [pc, #376]	@ (34183a20 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
341838a8:	428b      	cmp	r3, r1
341838aa:	f000 828c 	beq.w	34183dc6 <HAL_RCCEx_PeriphCLKConfig+0x118a>
341838ae:	4e47      	ldr	r6, [pc, #284]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341838b0:	fa5f fc83 	uxtb.w	ip, r3
341838b4:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341838b8:	f85c 1006 	ldr.w	r1, [ip, r6]
341838bc:	0e1d      	lsrs	r5, r3, #24
341838be:	fa05 f50e 	lsl.w	r5, r5, lr
341838c2:	f3c3 4307 	ubfx	r3, r3, #16, #8
341838c6:	ea21 0105 	bic.w	r1, r1, r5
341838ca:	fa03 f30e 	lsl.w	r3, r3, lr
341838ce:	430b      	orrs	r3, r1
341838d0:	f84c 3006 	str.w	r3, [ip, r6]
341838d4:	0411      	lsls	r1, r2, #16
341838d6:	d520      	bpl.n	3418391a <HAL_RCCEx_PeriphCLKConfig+0xcde>
341838d8:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
341838dc:	4951      	ldr	r1, [pc, #324]	@ (34183a24 <HAL_RCCEx_PeriphCLKConfig+0xde8>)
341838de:	428b      	cmp	r3, r1
341838e0:	f000 8518 	beq.w	34184314 <HAL_RCCEx_PeriphCLKConfig+0x16d8>
341838e4:	4950      	ldr	r1, [pc, #320]	@ (34183a28 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
341838e6:	428b      	cmp	r3, r1
341838e8:	f000 8736 	beq.w	34184758 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
341838ec:	494f      	ldr	r1, [pc, #316]	@ (34183a2c <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
341838ee:	428b      	cmp	r3, r1
341838f0:	f000 827d 	beq.w	34183dee <HAL_RCCEx_PeriphCLKConfig+0x11b2>
341838f4:	4e35      	ldr	r6, [pc, #212]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341838f6:	fa5f fc83 	uxtb.w	ip, r3
341838fa:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341838fe:	f85c 1006 	ldr.w	r1, [ip, r6]
34183902:	0e1d      	lsrs	r5, r3, #24
34183904:	fa05 f50e 	lsl.w	r5, r5, lr
34183908:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418390c:	ea21 0105 	bic.w	r1, r1, r5
34183910:	fa03 f30e 	lsl.w	r3, r3, lr
34183914:	430b      	orrs	r3, r1
34183916:	f84c 3006 	str.w	r3, [ip, r6]
3418391a:	03d3      	lsls	r3, r2, #15
3418391c:	d520      	bpl.n	34183960 <HAL_RCCEx_PeriphCLKConfig+0xd24>
3418391e:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
34183922:	4943      	ldr	r1, [pc, #268]	@ (34183a30 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
34183924:	428b      	cmp	r3, r1
34183926:	f000 834b 	beq.w	34183fc0 <HAL_RCCEx_PeriphCLKConfig+0x1384>
3418392a:	4942      	ldr	r1, [pc, #264]	@ (34183a34 <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
3418392c:	428b      	cmp	r3, r1
3418392e:	f000 8728 	beq.w	34184782 <HAL_RCCEx_PeriphCLKConfig+0x1b46>
34183932:	4941      	ldr	r1, [pc, #260]	@ (34183a38 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
34183934:	428b      	cmp	r3, r1
34183936:	f000 825f 	beq.w	34183df8 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
3418393a:	4e24      	ldr	r6, [pc, #144]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418393c:	fa5f fc83 	uxtb.w	ip, r3
34183940:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183944:	f85c 1006 	ldr.w	r1, [ip, r6]
34183948:	0e1d      	lsrs	r5, r3, #24
3418394a:	fa05 f50e 	lsl.w	r5, r5, lr
3418394e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183952:	ea21 0105 	bic.w	r1, r1, r5
34183956:	fa03 f30e 	lsl.w	r3, r3, lr
3418395a:	430b      	orrs	r3, r1
3418395c:	f84c 3006 	str.w	r3, [ip, r6]
34183960:	0397      	lsls	r7, r2, #14
34183962:	d520      	bpl.n	341839a6 <HAL_RCCEx_PeriphCLKConfig+0xd6a>
34183964:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
34183968:	4934      	ldr	r1, [pc, #208]	@ (34183a3c <HAL_RCCEx_PeriphCLKConfig+0xe00>)
3418396a:	428b      	cmp	r3, r1
3418396c:	f000 84fc 	beq.w	34184368 <HAL_RCCEx_PeriphCLKConfig+0x172c>
34183970:	4933      	ldr	r1, [pc, #204]	@ (34183a40 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
34183972:	428b      	cmp	r3, r1
34183974:	f000 87c5 	beq.w	34184902 <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
34183978:	4932      	ldr	r1, [pc, #200]	@ (34183a44 <HAL_RCCEx_PeriphCLKConfig+0xe08>)
3418397a:	428b      	cmp	r3, r1
3418397c:	f000 8241 	beq.w	34183e02 <HAL_RCCEx_PeriphCLKConfig+0x11c6>
34183980:	4e12      	ldr	r6, [pc, #72]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183982:	fa5f fc83 	uxtb.w	ip, r3
34183986:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418398a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418398e:	0e1d      	lsrs	r5, r3, #24
34183990:	fa05 f50e 	lsl.w	r5, r5, lr
34183994:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183998:	ea21 0105 	bic.w	r1, r1, r5
3418399c:	fa03 f30e 	lsl.w	r3, r3, lr
341839a0:	430b      	orrs	r3, r1
341839a2:	f84c 3006 	str.w	r3, [ip, r6]
341839a6:	0356      	lsls	r6, r2, #13
341839a8:	d575      	bpl.n	34183a96 <HAL_RCCEx_PeriphCLKConfig+0xe5a>
341839aa:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
341839ae:	4926      	ldr	r1, [pc, #152]	@ (34183a48 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
341839b0:	428b      	cmp	r3, r1
341839b2:	f000 84ee 	beq.w	34184392 <HAL_RCCEx_PeriphCLKConfig+0x1756>
341839b6:	4925      	ldr	r1, [pc, #148]	@ (34183a4c <HAL_RCCEx_PeriphCLKConfig+0xe10>)
341839b8:	428b      	cmp	r3, r1
341839ba:	d14d      	bne.n	34183a58 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
341839bc:	e048      	b.n	34183a50 <HAL_RCCEx_PeriphCLKConfig+0xe14>
341839be:	bf00      	nop
341839c0:	07021820 	.word	0x07021820
341839c4:	07031820 	.word	0x07031820
341839c8:	07011820 	.word	0x07011820
341839cc:	56028144 	.word	0x56028144
341839d0:	07020030 	.word	0x07020030
341839d4:	07030030 	.word	0x07030030
341839d8:	07010030 	.word	0x07010030
341839dc:	07020430 	.word	0x07020430
341839e0:	07030430 	.word	0x07030430
341839e4:	07010430 	.word	0x07010430
341839e8:	07020830 	.word	0x07020830
341839ec:	07030830 	.word	0x07030830
341839f0:	07010830 	.word	0x07010830
341839f4:	07020c30 	.word	0x07020c30
341839f8:	07030c30 	.word	0x07030c30
341839fc:	07010c30 	.word	0x07010c30
34183a00:	07021030 	.word	0x07021030
34183a04:	07031030 	.word	0x07031030
34183a08:	07011030 	.word	0x07011030
34183a0c:	07021430 	.word	0x07021430
34183a10:	07031430 	.word	0x07031430
34183a14:	07011430 	.word	0x07011430
34183a18:	07021830 	.word	0x07021830
34183a1c:	07031830 	.word	0x07031830
34183a20:	07011830 	.word	0x07011830
34183a24:	07021c30 	.word	0x07021c30
34183a28:	07031c30 	.word	0x07031c30
34183a2c:	07011c30 	.word	0x07011c30
34183a30:	07020034 	.word	0x07020034
34183a34:	07030034 	.word	0x07030034
34183a38:	07010034 	.word	0x07010034
34183a3c:	07020434 	.word	0x07020434
34183a40:	07030434 	.word	0x07030434
34183a44:	07010434 	.word	0x07010434
34183a48:	03020c14 	.word	0x03020c14
34183a4c:	03010c14 	.word	0x03010c14
34183a50:	2540      	movs	r5, #64	@ 0x40
34183a52:	49d0      	ldr	r1, [pc, #832]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183a54:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183a58:	4ecf      	ldr	r6, [pc, #828]	@ (34183d98 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183a5a:	fa5f fc83 	uxtb.w	ip, r3
34183a5e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183a62:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183a66:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183a6a:	fa05 f50e 	lsl.w	r5, r5, lr
34183a6e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a72:	ea21 0105 	bic.w	r1, r1, r5
34183a76:	fa03 f30e 	lsl.w	r3, r3, lr
34183a7a:	430b      	orrs	r3, r1
34183a7c:	f84c 3006 	str.w	r3, [ip, r6]
34183a80:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34183a84:	49c3      	ldr	r1, [pc, #780]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183a86:	2b00      	cmp	r3, #0
34183a88:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183a8a:	bfb4      	ite	lt
34183a8c:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183a90:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183a94:	654b      	str	r3, [r1, #84]	@ 0x54
34183a96:	02d5      	lsls	r5, r2, #11
34183a98:	d52b      	bpl.n	34183af2 <HAL_RCCEx_PeriphCLKConfig+0xeb6>
34183a9a:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183a9e:	49bf      	ldr	r1, [pc, #764]	@ (34183d9c <HAL_RCCEx_PeriphCLKConfig+0x1160>)
34183aa0:	428b      	cmp	r3, r1
34183aa2:	f000 848b 	beq.w	341843bc <HAL_RCCEx_PeriphCLKConfig+0x1780>
34183aa6:	49be      	ldr	r1, [pc, #760]	@ (34183da0 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
34183aa8:	428b      	cmp	r3, r1
34183aaa:	d103      	bne.n	34183ab4 <HAL_RCCEx_PeriphCLKConfig+0xe78>
34183aac:	2540      	movs	r5, #64	@ 0x40
34183aae:	49b9      	ldr	r1, [pc, #740]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ab0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ab4:	4eb8      	ldr	r6, [pc, #736]	@ (34183d98 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183ab6:	fa5f fc83 	uxtb.w	ip, r3
34183aba:	f85c 1006 	ldr.w	r1, [ip, r6]
34183abe:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183ac2:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183ac6:	fa05 f50e 	lsl.w	r5, r5, lr
34183aca:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183ace:	ea21 0105 	bic.w	r1, r1, r5
34183ad2:	fa03 f30e 	lsl.w	r3, r3, lr
34183ad6:	430b      	orrs	r3, r1
34183ad8:	f84c 3006 	str.w	r3, [ip, r6]
34183adc:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183ae0:	49ac      	ldr	r1, [pc, #688]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ae2:	2b00      	cmp	r3, #0
34183ae4:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183ae6:	bfb4      	ite	lt
34183ae8:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183aec:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183af0:	654b      	str	r3, [r1, #84]	@ 0x54
34183af2:	0310      	lsls	r0, r2, #12
34183af4:	d520      	bpl.n	34183b38 <HAL_RCCEx_PeriphCLKConfig+0xefc>
34183af6:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183afa:	4ea7      	ldr	r6, [pc, #668]	@ (34183d98 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183afc:	fa5f fc83 	uxtb.w	ip, r3
34183b00:	f85c 1006 	ldr.w	r1, [ip, r6]
34183b04:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183b08:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183b0c:	fa05 f50e 	lsl.w	r5, r5, lr
34183b10:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183b14:	ea21 0105 	bic.w	r1, r1, r5
34183b18:	fa03 f30e 	lsl.w	r3, r3, lr
34183b1c:	430b      	orrs	r3, r1
34183b1e:	f84c 3006 	str.w	r3, [ip, r6]
34183b22:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183b26:	499b      	ldr	r1, [pc, #620]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b28:	2b00      	cmp	r3, #0
34183b2a:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183b2c:	bfb4      	ite	lt
34183b2e:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183b32:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183b36:	654b      	str	r3, [r1, #84]	@ 0x54
34183b38:	0291      	lsls	r1, r2, #10
34183b3a:	d520      	bpl.n	34183b7e <HAL_RCCEx_PeriphCLKConfig+0xf42>
34183b3c:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183b40:	4e95      	ldr	r6, [pc, #596]	@ (34183d98 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183b42:	fa5f fc83 	uxtb.w	ip, r3
34183b46:	f85c 1006 	ldr.w	r1, [ip, r6]
34183b4a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183b4e:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183b52:	fa05 f50e 	lsl.w	r5, r5, lr
34183b56:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183b5a:	ea21 0105 	bic.w	r1, r1, r5
34183b5e:	fa03 f30e 	lsl.w	r3, r3, lr
34183b62:	430b      	orrs	r3, r1
34183b64:	f84c 3006 	str.w	r3, [ip, r6]
34183b68:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183b6c:	4989      	ldr	r1, [pc, #548]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b6e:	2b00      	cmp	r3, #0
34183b70:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183b72:	bfb4      	ite	lt
34183b74:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183b78:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183b7c:	654b      	str	r3, [r1, #84]	@ 0x54
34183b7e:	0613      	lsls	r3, r2, #24
34183b80:	d508      	bpl.n	34183b94 <HAL_RCCEx_PeriphCLKConfig+0xf58>
34183b82:	4a84      	ldr	r2, [pc, #528]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b84:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
34183b88:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183b8a:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34183b8e:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
34183b92:	6253      	str	r3, [r2, #36]	@ 0x24
34183b94:	4640      	mov	r0, r8
34183b96:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
34183b9a:	f400 7540 	and.w	r5, r0, #768	@ 0x300
34183b9e:	428d      	cmp	r5, r1
34183ba0:	f43f a85e 	beq.w	34182c60 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183ba4:	497f      	ldr	r1, [pc, #508]	@ (34183da4 <HAL_RCCEx_PeriphCLKConfig+0x1168>)
34183ba6:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
34183ba8:	f045 0501 	orr.w	r5, r5, #1
34183bac:	62cd      	str	r5, [r1, #44]	@ 0x2c
34183bae:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
34183bb0:	07cd      	lsls	r5, r1, #31
34183bb2:	f53f a855 	bmi.w	34182c60 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183bb6:	f04f 0801 	mov.w	r8, #1
34183bba:	f7ff b865 	b.w	34182c88 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34183bbe:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183bc2:	4d74      	ldr	r5, [pc, #464]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183bc4:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183bc6:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
34183bca:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183bcc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183bd0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183bd4:	3f01      	subs	r7, #1
34183bd6:	4301      	orrs	r1, r0
34183bd8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183bdc:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
34183be0:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183be4:	f7ff b873 	b.w	34182cce <HAL_RCCEx_PeriphCLKConfig+0x92>
34183be8:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183bec:	4d69      	ldr	r5, [pc, #420]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183bee:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183bf0:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34183bf4:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183bf6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183bfa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183bfe:	3f01      	subs	r7, #1
34183c00:	4301      	orrs	r1, r0
34183c02:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183c06:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34183c0a:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183c0e:	f7ff b85e 	b.w	34182cce <HAL_RCCEx_PeriphCLKConfig+0x92>
34183c12:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34183c16:	4d5f      	ldr	r5, [pc, #380]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c18:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34183c1c:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
34183c20:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34183c24:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183c28:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183c2c:	3f01      	subs	r7, #1
34183c2e:	4301      	orrs	r1, r0
34183c30:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183c34:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
34183c38:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183c3c:	f7ff b847 	b.w	34182cce <HAL_RCCEx_PeriphCLKConfig+0x92>
34183c40:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34183c44:	4d53      	ldr	r5, [pc, #332]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c46:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34183c4a:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
34183c4e:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34183c52:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183c56:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183c5a:	3f01      	subs	r7, #1
34183c5c:	4301      	orrs	r1, r0
34183c5e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183c62:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
34183c66:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183c6a:	f7ff b830 	b.w	34182cce <HAL_RCCEx_PeriphCLKConfig+0x92>
34183c6e:	2640      	movs	r6, #64	@ 0x40
34183c70:	4d48      	ldr	r5, [pc, #288]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c72:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c76:	f7ff b9eb 	b.w	34183050 <HAL_RCCEx_PeriphCLKConfig+0x414>
34183c7a:	2640      	movs	r6, #64	@ 0x40
34183c7c:	4d45      	ldr	r5, [pc, #276]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c7e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c82:	f7ff ba69 	b.w	34183158 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34183c86:	2640      	movs	r6, #64	@ 0x40
34183c88:	4d42      	ldr	r5, [pc, #264]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c8a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c8e:	f7ff ba21 	b.w	341830d4 <HAL_RCCEx_PeriphCLKConfig+0x498>
34183c92:	2640      	movs	r6, #64	@ 0x40
34183c94:	4d3f      	ldr	r5, [pc, #252]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c96:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c9a:	f7ff b9fa 	b.w	34183092 <HAL_RCCEx_PeriphCLKConfig+0x456>
34183c9e:	2640      	movs	r6, #64	@ 0x40
34183ca0:	4d3c      	ldr	r5, [pc, #240]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ca2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183ca6:	f7ff b8a2 	b.w	34182dee <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34183caa:	2640      	movs	r6, #64	@ 0x40
34183cac:	4d39      	ldr	r5, [pc, #228]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cae:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cb2:	f7ff b866 	b.w	34182d82 <HAL_RCCEx_PeriphCLKConfig+0x146>
34183cb6:	2640      	movs	r6, #64	@ 0x40
34183cb8:	4936      	ldr	r1, [pc, #216]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cba:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183cbe:	f7ff b8d5 	b.w	34182e6c <HAL_RCCEx_PeriphCLKConfig+0x230>
34183cc2:	2640      	movs	r6, #64	@ 0x40
34183cc4:	4d33      	ldr	r5, [pc, #204]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cc6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cca:	f7ff ba66 	b.w	3418319a <HAL_RCCEx_PeriphCLKConfig+0x55e>
34183cce:	2640      	movs	r6, #64	@ 0x40
34183cd0:	4d30      	ldr	r5, [pc, #192]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cd2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cd6:	f7ff b812 	b.w	34182cfe <HAL_RCCEx_PeriphCLKConfig+0xc2>
34183cda:	2640      	movs	r6, #64	@ 0x40
34183cdc:	4d2d      	ldr	r5, [pc, #180]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cde:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183ce2:	f7ff b82d 	b.w	34182d40 <HAL_RCCEx_PeriphCLKConfig+0x104>
34183ce6:	2640      	movs	r6, #64	@ 0x40
34183ce8:	4d2a      	ldr	r5, [pc, #168]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cea:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cee:	f7ff b89f 	b.w	34182e30 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34183cf2:	2640      	movs	r6, #64	@ 0x40
34183cf4:	4d27      	ldr	r5, [pc, #156]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cf6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cfa:	f7ff ba0c 	b.w	34183116 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34183cfe:	2640      	movs	r6, #64	@ 0x40
34183d00:	4924      	ldr	r1, [pc, #144]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d02:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d06:	f7ff b85a 	b.w	34182dbe <HAL_RCCEx_PeriphCLKConfig+0x182>
34183d0a:	2640      	movs	r6, #64	@ 0x40
34183d0c:	4921      	ldr	r1, [pc, #132]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d0e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d12:	f7ff b8c8 	b.w	34182ea6 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34183d16:	2540      	movs	r5, #64	@ 0x40
34183d18:	491e      	ldr	r1, [pc, #120]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d1a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d1e:	f7ff bbb9 	b.w	34183494 <HAL_RCCEx_PeriphCLKConfig+0x858>
34183d22:	2540      	movs	r5, #64	@ 0x40
34183d24:	491b      	ldr	r1, [pc, #108]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d26:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d2a:	e431      	b.n	34183590 <HAL_RCCEx_PeriphCLKConfig+0x954>
34183d2c:	2540      	movs	r5, #64	@ 0x40
34183d2e:	4919      	ldr	r1, [pc, #100]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d30:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d34:	f7ff bbe6 	b.w	34183504 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34183d38:	2540      	movs	r5, #64	@ 0x40
34183d3a:	4916      	ldr	r1, [pc, #88]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d3c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d40:	e46c      	b.n	3418361c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34183d42:	2540      	movs	r5, #64	@ 0x40
34183d44:	4b13      	ldr	r3, [pc, #76]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d46:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
34183d4a:	f7ff bbc3 	b.w	341834d4 <HAL_RCCEx_PeriphCLKConfig+0x898>
34183d4e:	2640      	movs	r6, #64	@ 0x40
34183d50:	4910      	ldr	r1, [pc, #64]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d52:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d56:	f7ff bb4c 	b.w	341833f2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34183d5a:	2540      	movs	r5, #64	@ 0x40
34183d5c:	490d      	ldr	r1, [pc, #52]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d5e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d62:	e438      	b.n	341835d6 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34183d64:	2640      	movs	r6, #64	@ 0x40
34183d66:	490b      	ldr	r1, [pc, #44]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d68:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d6c:	f7ff bb12 	b.w	34183394 <HAL_RCCEx_PeriphCLKConfig+0x758>
34183d70:	2540      	movs	r5, #64	@ 0x40
34183d72:	4908      	ldr	r1, [pc, #32]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d74:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d78:	f7ff bbe7 	b.w	3418354a <HAL_RCCEx_PeriphCLKConfig+0x90e>
34183d7c:	2640      	movs	r6, #64	@ 0x40
34183d7e:	4d05      	ldr	r5, [pc, #20]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d80:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d84:	f7ff bb62 	b.w	3418344c <HAL_RCCEx_PeriphCLKConfig+0x810>
34183d88:	2540      	movs	r5, #64	@ 0x40
34183d8a:	4902      	ldr	r1, [pc, #8]	@ (34183d94 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d8c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d90:	e498      	b.n	341836c4 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34183d92:	bf00      	nop
34183d94:	56028000 	.word	0x56028000
34183d98:	56028144 	.word	0x56028144
34183d9c:	03021414 	.word	0x03021414
34183da0:	03011414 	.word	0x03011414
34183da4:	56024800 	.word	0x56024800
34183da8:	2540      	movs	r5, #64	@ 0x40
34183daa:	49cf      	ldr	r1, [pc, #828]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dac:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183db0:	e4ab      	b.n	3418370a <HAL_RCCEx_PeriphCLKConfig+0xace>
34183db2:	2540      	movs	r5, #64	@ 0x40
34183db4:	49cc      	ldr	r1, [pc, #816]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183db6:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dba:	e532      	b.n	34183822 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34183dbc:	2540      	movs	r5, #64	@ 0x40
34183dbe:	49ca      	ldr	r1, [pc, #808]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dc0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dc4:	e4e7      	b.n	34183796 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34183dc6:	2540      	movs	r5, #64	@ 0x40
34183dc8:	49c7      	ldr	r1, [pc, #796]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dca:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dce:	e56e      	b.n	341838ae <HAL_RCCEx_PeriphCLKConfig+0xc72>
34183dd0:	2540      	movs	r5, #64	@ 0x40
34183dd2:	49c5      	ldr	r1, [pc, #788]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dd4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dd8:	e4ba      	b.n	34183750 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183dda:	2540      	movs	r5, #64	@ 0x40
34183ddc:	49c2      	ldr	r1, [pc, #776]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dde:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183de2:	e541      	b.n	34183868 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183de4:	2540      	movs	r5, #64	@ 0x40
34183de6:	49c0      	ldr	r1, [pc, #768]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183de8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dec:	e4f6      	b.n	341837dc <HAL_RCCEx_PeriphCLKConfig+0xba0>
34183dee:	2540      	movs	r5, #64	@ 0x40
34183df0:	49bd      	ldr	r1, [pc, #756]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183df2:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183df6:	e57d      	b.n	341838f4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34183df8:	2540      	movs	r5, #64	@ 0x40
34183dfa:	49bb      	ldr	r1, [pc, #748]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dfc:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e00:	e59b      	b.n	3418393a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34183e02:	2540      	movs	r5, #64	@ 0x40
34183e04:	49b8      	ldr	r1, [pc, #736]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e06:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e0a:	e5b9      	b.n	34183980 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34183e0c:	4db6      	ldr	r5, [pc, #728]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e0e:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
34183e12:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34183e16:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
34183e1a:	4308      	orrs	r0, r1
34183e1c:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
34183e20:	f7fe bf28 	b.w	34182c74 <HAL_RCCEx_PeriphCLKConfig+0x38>
34183e24:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183e28:	4daf      	ldr	r5, [pc, #700]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e2a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183e2c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183e30:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183e32:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183e36:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183e3a:	3e01      	subs	r6, #1
34183e3c:	4301      	orrs	r1, r0
34183e3e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183e42:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183e46:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183e4a:	e481      	b.n	34183750 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183e4c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183e50:	4da5      	ldr	r5, [pc, #660]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e52:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183e54:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183e58:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183e5a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183e5e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183e62:	3e01      	subs	r6, #1
34183e64:	4301      	orrs	r1, r0
34183e66:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183e6a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183e6e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183e72:	e4f9      	b.n	34183868 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183e74:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183e78:	4e9b      	ldr	r6, [pc, #620]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e7a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183e7c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34183e80:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183e82:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183e86:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183e8a:	3f01      	subs	r7, #1
34183e8c:	4305      	orrs	r5, r0
34183e8e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183e92:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34183e96:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183e9a:	f7ff b9fe 	b.w	3418329a <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183e9e:	2740      	movs	r7, #64	@ 0x40
34183ea0:	4d91      	ldr	r5, [pc, #580]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ea2:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34183ea4:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
34183ea8:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34183eaa:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34183eae:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34183eb2:	3e01      	subs	r6, #1
34183eb4:	4303      	orrs	r3, r0
34183eb6:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34183eba:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
34183ebe:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183ec2:	f7ff bb07 	b.w	341834d4 <HAL_RCCEx_PeriphCLKConfig+0x898>
34183ec6:	2780      	movs	r7, #128	@ 0x80
34183ec8:	4d87      	ldr	r5, [pc, #540]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183eca:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34183ecc:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34183ed0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34183ed2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183ed6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183eda:	3e01      	subs	r6, #1
34183edc:	4301      	orrs	r1, r0
34183ede:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183ee2:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34183ee6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183eea:	f7ff bb51 	b.w	34183590 <HAL_RCCEx_PeriphCLKConfig+0x954>
34183eee:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183ef2:	4d7d      	ldr	r5, [pc, #500]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ef4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183ef6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183efa:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183efc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183f00:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183f04:	3e01      	subs	r6, #1
34183f06:	4301      	orrs	r1, r0
34183f08:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183f0c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183f10:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183f14:	f7ff bb82 	b.w	3418361c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34183f18:	f04f 0c08 	mov.w	ip, #8
34183f1c:	4e72      	ldr	r6, [pc, #456]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f1e:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34183f20:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34183f24:	6a20      	ldr	r0, [r4, #32]
34183f26:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183f2a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183f2e:	3f01      	subs	r7, #1
34183f30:	4305      	orrs	r5, r0
34183f32:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183f36:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34183f3a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183f3e:	f7fe bf77 	b.w	34182e30 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34183f42:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183f46:	4e68      	ldr	r6, [pc, #416]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f48:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183f4a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34183f4e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183f50:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183f54:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183f58:	3f01      	subs	r7, #1
34183f5a:	4305      	orrs	r5, r0
34183f5c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183f60:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34183f64:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183f68:	f7ff b917 	b.w	3418319a <HAL_RCCEx_PeriphCLKConfig+0x55e>
34183f6c:	f04f 0c04 	mov.w	ip, #4
34183f70:	4e5d      	ldr	r6, [pc, #372]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f72:	69e7      	ldr	r7, [r4, #28]
34183f74:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34183f78:	69a0      	ldr	r0, [r4, #24]
34183f7a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183f7e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183f82:	3f01      	subs	r7, #1
34183f84:	4305      	orrs	r5, r0
34183f86:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183f8a:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34183f8e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183f92:	f7fe beb4 	b.w	34182cfe <HAL_RCCEx_PeriphCLKConfig+0xc2>
34183f96:	f04f 0c04 	mov.w	ip, #4
34183f9a:	4e53      	ldr	r6, [pc, #332]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f9c:	69e7      	ldr	r7, [r4, #28]
34183f9e:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34183fa2:	69a0      	ldr	r0, [r4, #24]
34183fa4:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183fa8:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183fac:	3f01      	subs	r7, #1
34183fae:	4305      	orrs	r5, r0
34183fb0:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183fb4:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34183fb8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183fbc:	f7fe bec0 	b.w	34182d40 <HAL_RCCEx_PeriphCLKConfig+0x104>
34183fc0:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183fc4:	4d48      	ldr	r5, [pc, #288]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fc6:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183fc8:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183fcc:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183fce:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183fd2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183fd6:	3e01      	subs	r6, #1
34183fd8:	4301      	orrs	r1, r0
34183fda:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183fde:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183fe2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183fe6:	e4a8      	b.n	3418393a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34183fe8:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183fec:	4e3e      	ldr	r6, [pc, #248]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fee:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183ff0:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34183ff4:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183ff6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183ffa:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183ffe:	3f01      	subs	r7, #1
34184000:	4305      	orrs	r5, r0
34184002:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184006:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418400a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418400e:	f7ff b8a3 	b.w	34183158 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184012:	f04f 0c08 	mov.w	ip, #8
34184016:	4e34      	ldr	r6, [pc, #208]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184018:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418401a:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418401e:	6a20      	ldr	r0, [r4, #32]
34184020:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184024:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184028:	3f01      	subs	r7, #1
3418402a:	4305      	orrs	r5, r0
3418402c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184030:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184034:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184038:	f7fe bed9 	b.w	34182dee <HAL_RCCEx_PeriphCLKConfig+0x1b2>
3418403c:	f04f 0c04 	mov.w	ip, #4
34184040:	4e29      	ldr	r6, [pc, #164]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184042:	69e7      	ldr	r7, [r4, #28]
34184044:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184048:	69a0      	ldr	r0, [r4, #24]
3418404a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418404e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184052:	3f01      	subs	r7, #1
34184054:	4305      	orrs	r5, r0
34184056:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418405a:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
3418405e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184062:	f7fe be8e 	b.w	34182d82 <HAL_RCCEx_PeriphCLKConfig+0x146>
34184066:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
3418406a:	4e1f      	ldr	r6, [pc, #124]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418406c:	6e67      	ldr	r7, [r4, #100]	@ 0x64
3418406e:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
34184072:	6e20      	ldr	r0, [r4, #96]	@ 0x60
34184074:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184078:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418407c:	3f01      	subs	r7, #1
3418407e:	4301      	orrs	r1, r0
34184080:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184084:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
34184088:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418408c:	f7fe bf51 	b.w	34182f32 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34184090:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
34184094:	4e14      	ldr	r6, [pc, #80]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184096:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
3418409a:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
3418409e:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
341840a2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341840a6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341840aa:	3f01      	subs	r7, #1
341840ac:	4301      	orrs	r1, r0
341840ae:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341840b2:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
341840b6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341840ba:	f7fe bf23 	b.w	34182f04 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
341840be:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
341840c2:	4d09      	ldr	r5, [pc, #36]	@ (341840e8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341840c4:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
341840c6:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
341840ca:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
341840cc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341840d0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341840d4:	3f01      	subs	r7, #1
341840d6:	4301      	orrs	r1, r0
341840d8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341840dc:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
341840e0:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341840e4:	f7fe bf82 	b.w	34182fec <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341840e8:	56028000 	.word	0x56028000
341840ec:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341840f0:	4edc      	ldr	r6, [pc, #880]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341840f2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341840f4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341840f8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341840fa:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341840fe:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184102:	3f01      	subs	r7, #1
34184104:	4305      	orrs	r5, r0
34184106:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418410a:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418410e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184112:	f7ff b862 	b.w	341831da <HAL_RCCEx_PeriphCLKConfig+0x59e>
34184116:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418411a:	4ed2      	ldr	r6, [pc, #840]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418411c:	6d67      	ldr	r7, [r4, #84]	@ 0x54
3418411e:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184122:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184124:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184128:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418412c:	3f01      	subs	r7, #1
3418412e:	4305      	orrs	r5, r0
34184130:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184134:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184138:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418413c:	f7fe bf88 	b.w	34183050 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184140:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184144:	4ec7      	ldr	r6, [pc, #796]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184146:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184148:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418414c:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418414e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184152:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184156:	3f01      	subs	r7, #1
34184158:	4305      	orrs	r5, r0
3418415a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418415e:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184162:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184166:	f7fe bfb5 	b.w	341830d4 <HAL_RCCEx_PeriphCLKConfig+0x498>
3418416a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418416e:	4ebd      	ldr	r6, [pc, #756]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184170:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184172:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184176:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184178:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418417c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184180:	3f01      	subs	r7, #1
34184182:	4305      	orrs	r5, r0
34184184:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184188:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418418c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184190:	f7ff b863 	b.w	3418325a <HAL_RCCEx_PeriphCLKConfig+0x61e>
34184194:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
34184198:	4eb2      	ldr	r6, [pc, #712]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418419a:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
3418419e:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
341841a2:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
341841a6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341841aa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841ae:	3f01      	subs	r7, #1
341841b0:	4301      	orrs	r1, r0
341841b2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341841b6:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
341841ba:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341841be:	f7ff b900 	b.w	341833c2 <HAL_RCCEx_PeriphCLKConfig+0x786>
341841c2:	2740      	movs	r7, #64	@ 0x40
341841c4:	4da7      	ldr	r5, [pc, #668]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341841c6:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
341841c8:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
341841cc:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341841ce:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341841d2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841d6:	3e01      	subs	r6, #1
341841d8:	4301      	orrs	r1, r0
341841da:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341841de:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
341841e2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341841e6:	f7ff b955 	b.w	34183494 <HAL_RCCEx_PeriphCLKConfig+0x858>
341841ea:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341841ee:	4e9d      	ldr	r6, [pc, #628]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341841f0:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341841f2:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341841f6:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341841f8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341841fc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184200:	3f01      	subs	r7, #1
34184202:	4305      	orrs	r5, r0
34184204:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184208:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418420c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184210:	f7fe bf81 	b.w	34183116 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184214:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184218:	4e92      	ldr	r6, [pc, #584]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418421a:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
3418421c:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184220:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184222:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184226:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418422a:	3f01      	subs	r7, #1
3418422c:	4301      	orrs	r1, r0
3418422e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184232:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184236:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418423a:	f7fe be34 	b.w	34182ea6 <HAL_RCCEx_PeriphCLKConfig+0x26a>
3418423e:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184242:	4e88      	ldr	r6, [pc, #544]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184244:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184246:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418424a:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418424c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184250:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184254:	3f01      	subs	r7, #1
34184256:	4305      	orrs	r5, r0
34184258:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418425c:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184260:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184264:	f7fe bfd9 	b.w	3418321a <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184268:	f04f 0c04 	mov.w	ip, #4
3418426c:	4e7d      	ldr	r6, [pc, #500]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418426e:	69e7      	ldr	r7, [r4, #28]
34184270:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
34184274:	69a0      	ldr	r0, [r4, #24]
34184276:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418427a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418427e:	3f01      	subs	r7, #1
34184280:	4301      	orrs	r1, r0
34184282:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184286:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
3418428a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418428e:	f7fe bd96 	b.w	34182dbe <HAL_RCCEx_PeriphCLKConfig+0x182>
34184292:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34184296:	4e73      	ldr	r6, [pc, #460]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184298:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
3418429c:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
341842a0:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
341842a4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842a8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842ac:	3f01      	subs	r7, #1
341842ae:	4301      	orrs	r1, r0
341842b0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341842b4:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
341842b8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341842bc:	f7fe beb0 	b.w	34183020 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
341842c0:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341842c4:	4e67      	ldr	r6, [pc, #412]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842c6:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341842c8:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
341842cc:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341842ce:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842d2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842d6:	3f01      	subs	r7, #1
341842d8:	4301      	orrs	r1, r0
341842da:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341842de:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
341842e2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341842e6:	f7fe bdc1 	b.w	34182e6c <HAL_RCCEx_PeriphCLKConfig+0x230>
341842ea:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341842ee:	4e5d      	ldr	r6, [pc, #372]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842f0:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341842f2:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341842f6:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341842f8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341842fc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184300:	3f01      	subs	r7, #1
34184302:	4305      	orrs	r5, r0
34184304:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184308:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418430c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184310:	f7fe bebf 	b.w	34183092 <HAL_RCCEx_PeriphCLKConfig+0x456>
34184314:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184318:	4d52      	ldr	r5, [pc, #328]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418431a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418431c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184320:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184322:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184326:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418432a:	3e01      	subs	r6, #1
3418432c:	4301      	orrs	r1, r0
3418432e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184332:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184336:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418433a:	f7ff badb 	b.w	341838f4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
3418433e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184342:	4d48      	ldr	r5, [pc, #288]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184344:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184346:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418434a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418434c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184350:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184354:	3e01      	subs	r6, #1
34184356:	4301      	orrs	r1, r0
34184358:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418435c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184360:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184364:	f7ff ba3a 	b.w	341837dc <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184368:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418436c:	4d3d      	ldr	r5, [pc, #244]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418436e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184370:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184374:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184376:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418437a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418437e:	3e01      	subs	r6, #1
34184380:	4301      	orrs	r1, r0
34184382:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184386:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418438a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418438e:	f7ff baf7 	b.w	34183980 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184392:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184396:	4d33      	ldr	r5, [pc, #204]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184398:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
3418439a:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
3418439e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341843a0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843a4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843a8:	3e01      	subs	r6, #1
341843aa:	4301      	orrs	r1, r0
341843ac:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341843b0:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
341843b4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341843b8:	f7ff bb4e 	b.w	34183a58 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
341843bc:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
341843c0:	4d28      	ldr	r5, [pc, #160]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843c2:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
341843c4:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
341843c8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341843ca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843ce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843d2:	3e01      	subs	r6, #1
341843d4:	4301      	orrs	r1, r0
341843d6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341843da:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
341843de:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341843e2:	f7ff bb67 	b.w	34183ab4 <HAL_RCCEx_PeriphCLKConfig+0xe78>
341843e6:	f44f 7780 	mov.w	r7, #256	@ 0x100
341843ea:	4d1e      	ldr	r5, [pc, #120]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843ec:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341843ee:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341843f2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341843f4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843f8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843fc:	3e01      	subs	r6, #1
341843fe:	4301      	orrs	r1, r0
34184400:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184404:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184408:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418440c:	f7ff b8e3 	b.w	341835d6 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184410:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184414:	4e13      	ldr	r6, [pc, #76]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184416:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184418:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
3418441c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
3418441e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184422:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184426:	3f01      	subs	r7, #1
34184428:	4301      	orrs	r1, r0
3418442a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418442e:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184432:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184436:	f7fe bfdc 	b.w	341833f2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
3418443a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418443e:	4e09      	ldr	r6, [pc, #36]	@ (34184464 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184440:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184442:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184446:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184448:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418444c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184450:	3f01      	subs	r7, #1
34184452:	4305      	orrs	r5, r0
34184454:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184458:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418445c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184460:	f7fe bf77 	b.w	34183352 <HAL_RCCEx_PeriphCLKConfig+0x716>
34184464:	56028000 	.word	0x56028000
34184468:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
3418446c:	4eda      	ldr	r6, [pc, #872]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418446e:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34184472:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
34184476:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
3418447a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418447e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184482:	3f01      	subs	r7, #1
34184484:	4301      	orrs	r1, r0
34184486:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418448a:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
3418448e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184492:	f7fe bfc3 	b.w	3418341c <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34184496:	2780      	movs	r7, #128	@ 0x80
34184498:	4dcf      	ldr	r5, [pc, #828]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418449a:	6c66      	ldr	r6, [r4, #68]	@ 0x44
3418449c:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341844a0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341844a2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844a6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844aa:	3e01      	subs	r6, #1
341844ac:	4301      	orrs	r1, r0
341844ae:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844b2:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341844b6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844ba:	f7ff b823 	b.w	34183504 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
341844be:	f44f 7780 	mov.w	r7, #256	@ 0x100
341844c2:	4dc5      	ldr	r5, [pc, #788]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341844c4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341844c6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341844ca:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341844cc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844d0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844d4:	3e01      	subs	r6, #1
341844d6:	4301      	orrs	r1, r0
341844d8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844dc:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341844e0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844e4:	f7ff b9e3 	b.w	341838ae <HAL_RCCEx_PeriphCLKConfig+0xc72>
341844e8:	f44f 7780 	mov.w	r7, #256	@ 0x100
341844ec:	4dba      	ldr	r5, [pc, #744]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341844ee:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341844f0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341844f4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341844f6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844fa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844fe:	3e01      	subs	r6, #1
34184500:	4301      	orrs	r1, r0
34184502:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184506:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418450a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418450e:	f7ff b942 	b.w	34183796 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184512:	f44f 7c80 	mov.w	ip, #256	@ 0x100
34184516:	4eb0      	ldr	r6, [pc, #704]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184518:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
3418451a:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
3418451e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184520:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184524:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184528:	3f01      	subs	r7, #1
3418452a:	4301      	orrs	r1, r0
3418452c:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184530:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
34184534:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184538:	f7fe bf2c 	b.w	34183394 <HAL_RCCEx_PeriphCLKConfig+0x758>
3418453c:	2780      	movs	r7, #128	@ 0x80
3418453e:	4da6      	ldr	r5, [pc, #664]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184540:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184542:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184546:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184548:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418454c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184550:	3e01      	subs	r6, #1
34184552:	4301      	orrs	r1, r0
34184554:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184558:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
3418455c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184560:	f7fe bff3 	b.w	3418354a <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184564:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184568:	4d9b      	ldr	r5, [pc, #620]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418456a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418456c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184570:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184572:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184576:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418457a:	3e01      	subs	r6, #1
3418457c:	4301      	orrs	r1, r0
3418457e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184582:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184586:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418458a:	f7ff b8be 	b.w	3418370a <HAL_RCCEx_PeriphCLKConfig+0xace>
3418458e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184592:	4d91      	ldr	r5, [pc, #580]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184594:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184596:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418459a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418459c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845a0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845a4:	3e01      	subs	r6, #1
341845a6:	4301      	orrs	r1, r0
341845a8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845ac:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341845b0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341845b4:	f7ff b935 	b.w	34183822 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341845b8:	2780      	movs	r7, #128	@ 0x80
341845ba:	4d87      	ldr	r5, [pc, #540]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845bc:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341845be:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341845c2:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341845c4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845c8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845cc:	3e01      	subs	r6, #1
341845ce:	4301      	orrs	r1, r0
341845d0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845d4:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341845d8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341845dc:	f7ff b872 	b.w	341836c4 <HAL_RCCEx_PeriphCLKConfig+0xa88>
341845e0:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341845e4:	4e7c      	ldr	r6, [pc, #496]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845e6:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341845e8:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
341845ec:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341845ee:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341845f2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341845f6:	3f01      	subs	r7, #1
341845f8:	4305      	orrs	r5, r0
341845fa:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341845fe:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
34184602:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184606:	f7fe bf21 	b.w	3418344c <HAL_RCCEx_PeriphCLKConfig+0x810>
3418460a:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418460e:	4d72      	ldr	r5, [pc, #456]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184610:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184612:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184616:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184618:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418461c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184620:	3e01      	subs	r6, #1
34184622:	4301      	orrs	r1, r0
34184624:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184628:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418462c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184630:	f7ff b848 	b.w	341836c4 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184634:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184638:	4d67      	ldr	r5, [pc, #412]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418463a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418463c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184640:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184642:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184646:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418464a:	3e01      	subs	r6, #1
3418464c:	4301      	orrs	r1, r0
3418464e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184652:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184656:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418465a:	f7ff b856 	b.w	3418370a <HAL_RCCEx_PeriphCLKConfig+0xace>
3418465e:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184662:	4d5d      	ldr	r5, [pc, #372]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184664:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184666:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418466a:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418466c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184670:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184674:	3e01      	subs	r6, #1
34184676:	4301      	orrs	r1, r0
34184678:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418467c:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184680:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184684:	f7ff b887 	b.w	34183796 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184688:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418468c:	4d52      	ldr	r5, [pc, #328]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418468e:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184690:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184694:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184696:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418469a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418469e:	3e01      	subs	r6, #1
341846a0:	4301      	orrs	r1, r0
341846a2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341846a6:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341846aa:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341846ae:	f7ff b8b8 	b.w	34183822 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341846b2:	2780      	movs	r7, #128	@ 0x80
341846b4:	4d48      	ldr	r5, [pc, #288]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846b6:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341846b8:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341846bc:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341846be:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341846c2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341846c6:	3e01      	subs	r6, #1
341846c8:	4301      	orrs	r1, r0
341846ca:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341846ce:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341846d2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341846d6:	f7fe bedd 	b.w	34183494 <HAL_RCCEx_PeriphCLKConfig+0x858>
341846da:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341846de:	4e3e      	ldr	r6, [pc, #248]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846e0:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341846e2:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341846e6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341846e8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341846ec:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341846f0:	3f01      	subs	r7, #1
341846f2:	4305      	orrs	r5, r0
341846f4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341846f8:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341846fc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184700:	f7fe bd09 	b.w	34183116 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184704:	f04f 0c08 	mov.w	ip, #8
34184708:	4e33      	ldr	r6, [pc, #204]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418470a:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418470c:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
34184710:	6a20      	ldr	r0, [r4, #32]
34184712:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184716:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418471a:	3f01      	subs	r7, #1
3418471c:	4301      	orrs	r1, r0
3418471e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184722:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
34184726:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418472a:	f7fe bb48 	b.w	34182dbe <HAL_RCCEx_PeriphCLKConfig+0x182>
3418472e:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184732:	4e29      	ldr	r6, [pc, #164]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184734:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184736:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
3418473a:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418473c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184740:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184744:	3f01      	subs	r7, #1
34184746:	4301      	orrs	r1, r0
34184748:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418474c:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184750:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184754:	f7fe bba7 	b.w	34182ea6 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184758:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418475c:	4d1e      	ldr	r5, [pc, #120]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418475e:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184760:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184764:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184766:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418476a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418476e:	3e01      	subs	r6, #1
34184770:	4301      	orrs	r1, r0
34184772:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184776:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418477a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418477e:	f7ff b8b9 	b.w	341838f4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184782:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184786:	4d14      	ldr	r5, [pc, #80]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184788:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418478a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418478e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184790:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184794:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184798:	3e01      	subs	r6, #1
3418479a:	4301      	orrs	r1, r0
3418479c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341847a0:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341847a4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847a8:	f7ff b8c7 	b.w	3418393a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
341847ac:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341847b0:	4e09      	ldr	r6, [pc, #36]	@ (341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341847b2:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341847b4:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341847b8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341847ba:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341847be:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341847c2:	3f01      	subs	r7, #1
341847c4:	4301      	orrs	r1, r0
341847c6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341847ca:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341847ce:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847d2:	f7fe bb4b 	b.w	34182e6c <HAL_RCCEx_PeriphCLKConfig+0x230>
341847d6:	bf00      	nop
341847d8:	56028000 	.word	0x56028000
341847dc:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341847e0:	4eda      	ldr	r6, [pc, #872]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341847e2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341847e4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341847e8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341847ea:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847ee:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847f2:	3f01      	subs	r7, #1
341847f4:	4305      	orrs	r5, r0
341847f6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847fa:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341847fe:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184802:	f7fe bc46 	b.w	34183092 <HAL_RCCEx_PeriphCLKConfig+0x456>
34184806:	f04f 0c80 	mov.w	ip, #128	@ 0x80
3418480a:	4ed0      	ldr	r6, [pc, #832]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418480c:	6c67      	ldr	r7, [r4, #68]	@ 0x44
3418480e:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
34184812:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184814:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184818:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418481c:	3f01      	subs	r7, #1
3418481e:	4305      	orrs	r5, r0
34184820:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184824:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
34184828:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418482c:	f7fe be0e 	b.w	3418344c <HAL_RCCEx_PeriphCLKConfig+0x810>
34184830:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184834:	4dc5      	ldr	r5, [pc, #788]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184836:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184838:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418483c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418483e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184842:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184846:	3e01      	subs	r6, #1
34184848:	4301      	orrs	r1, r0
3418484a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418484e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184852:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184856:	f7fe be78 	b.w	3418354a <HAL_RCCEx_PeriphCLKConfig+0x90e>
3418485a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418485e:	4dbb      	ldr	r5, [pc, #748]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184860:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184862:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184866:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184868:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418486c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184870:	3e01      	subs	r6, #1
34184872:	4301      	orrs	r1, r0
34184874:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184878:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418487c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184880:	f7ff b815 	b.w	341838ae <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184884:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184888:	4db0      	ldr	r5, [pc, #704]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418488a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418488c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184890:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184892:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184896:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418489a:	3e01      	subs	r6, #1
3418489c:	4301      	orrs	r1, r0
3418489e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341848a2:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341848a6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848aa:	f7fe bf51 	b.w	34183750 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341848ae:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
341848b2:	4ea6      	ldr	r6, [pc, #664]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341848b4:	6f67      	ldr	r7, [r4, #116]	@ 0x74
341848b6:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
341848ba:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341848bc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848c0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848c4:	3f01      	subs	r7, #1
341848c6:	4301      	orrs	r1, r0
341848c8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341848cc:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
341848d0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848d4:	f7fe bd5e 	b.w	34183394 <HAL_RCCEx_PeriphCLKConfig+0x758>
341848d8:	f44f 7780 	mov.w	r7, #256	@ 0x100
341848dc:	4d9b      	ldr	r5, [pc, #620]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341848de:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341848e0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341848e4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341848e6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848ea:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848ee:	3e01      	subs	r6, #1
341848f0:	4301      	orrs	r1, r0
341848f2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341848f6:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341848fa:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848fe:	f7fe be01 	b.w	34183504 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184902:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184906:	4d91      	ldr	r5, [pc, #580]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184908:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418490a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418490e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184910:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184914:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184918:	3e01      	subs	r6, #1
3418491a:	4301      	orrs	r1, r0
3418491c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184920:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184924:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184928:	f7ff b82a 	b.w	34183980 <HAL_RCCEx_PeriphCLKConfig+0xd44>
3418492c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184930:	4d86      	ldr	r5, [pc, #536]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184932:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184934:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184938:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418493a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418493e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184942:	3e01      	subs	r6, #1
34184944:	4301      	orrs	r1, r0
34184946:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418494a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418494e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184952:	f7fe be40 	b.w	341835d6 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184956:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418495a:	4e7c      	ldr	r6, [pc, #496]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418495c:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418495e:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184962:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184964:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184968:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418496c:	3f01      	subs	r7, #1
3418496e:	4305      	orrs	r5, r0
34184970:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184974:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184978:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418497c:	f7fe bb68 	b.w	34183050 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184980:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184984:	4e71      	ldr	r6, [pc, #452]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184986:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184988:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418498c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418498e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184992:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184996:	3f01      	subs	r7, #1
34184998:	4305      	orrs	r5, r0
3418499a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418499e:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341849a2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849a6:	f7fe bb95 	b.w	341830d4 <HAL_RCCEx_PeriphCLKConfig+0x498>
341849aa:	f04f 0c10 	mov.w	ip, #16
341849ae:	4e67      	ldr	r6, [pc, #412]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849b0:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
341849b2:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
341849b6:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
341849b8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849bc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849c0:	3f01      	subs	r7, #1
341849c2:	4305      	orrs	r5, r0
341849c4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341849c8:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
341849cc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849d0:	f7fe ba0d 	b.w	34182dee <HAL_RCCEx_PeriphCLKConfig+0x1b2>
341849d4:	f04f 0c08 	mov.w	ip, #8
341849d8:	4e5c      	ldr	r6, [pc, #368]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849da:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341849dc:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341849e0:	6a20      	ldr	r0, [r4, #32]
341849e2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849e6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849ea:	3f01      	subs	r7, #1
341849ec:	4305      	orrs	r5, r0
341849ee:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341849f2:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341849f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849fa:	f7fe b9c2 	b.w	34182d82 <HAL_RCCEx_PeriphCLKConfig+0x146>
341849fe:	f04f 0c08 	mov.w	ip, #8
34184a02:	4e52      	ldr	r6, [pc, #328]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a04:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184a06:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184a0a:	6a20      	ldr	r0, [r4, #32]
34184a0c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a10:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a14:	3f01      	subs	r7, #1
34184a16:	4305      	orrs	r5, r0
34184a18:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a1c:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184a20:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a24:	f7fe b96b 	b.w	34182cfe <HAL_RCCEx_PeriphCLKConfig+0xc2>
34184a28:	f04f 0c08 	mov.w	ip, #8
34184a2c:	4e47      	ldr	r6, [pc, #284]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a2e:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184a30:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184a34:	6a20      	ldr	r0, [r4, #32]
34184a36:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a3a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a3e:	3f01      	subs	r7, #1
34184a40:	4305      	orrs	r5, r0
34184a42:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a46:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184a4a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a4e:	f7fe b977 	b.w	34182d40 <HAL_RCCEx_PeriphCLKConfig+0x104>
34184a52:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a56:	4e3d      	ldr	r6, [pc, #244]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a58:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a5a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a5e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a60:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a64:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a68:	3f01      	subs	r7, #1
34184a6a:	4305      	orrs	r5, r0
34184a6c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a70:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184a74:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a78:	f7fe bb6e 	b.w	34183158 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184a7c:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184a80:	4e32      	ldr	r6, [pc, #200]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a82:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184a84:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184a88:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184a8a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a8e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a92:	3f01      	subs	r7, #1
34184a94:	4301      	orrs	r1, r0
34184a96:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184a9a:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184a9e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184aa2:	f7fe bca6 	b.w	341833f2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184aa6:	2780      	movs	r7, #128	@ 0x80
34184aa8:	4d28      	ldr	r5, [pc, #160]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184aaa:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184aac:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
34184ab0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184ab2:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34184ab6:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34184aba:	3e01      	subs	r6, #1
34184abc:	4303      	orrs	r3, r0
34184abe:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34184ac2:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
34184ac6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184aca:	f7fe bd03 	b.w	341834d4 <HAL_RCCEx_PeriphCLKConfig+0x898>
34184ace:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184ad2:	4d1e      	ldr	r5, [pc, #120]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ad4:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184ad6:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184ada:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184adc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ae0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ae4:	3e01      	subs	r6, #1
34184ae6:	4301      	orrs	r1, r0
34184ae8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184aec:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184af0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184af4:	f7fe be72 	b.w	341837dc <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184af8:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184afc:	4d13      	ldr	r5, [pc, #76]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184afe:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184b00:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184b04:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184b06:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b0a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b0e:	3e01      	subs	r6, #1
34184b10:	4301      	orrs	r1, r0
34184b12:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b16:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184b1a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184b1e:	f7fe bea3 	b.w	34183868 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34184b22:	f04f 0c10 	mov.w	ip, #16
34184b26:	4e09      	ldr	r6, [pc, #36]	@ (34184b4c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b28:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34184b2a:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34184b2e:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34184b30:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b34:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b38:	3f01      	subs	r7, #1
34184b3a:	4305      	orrs	r5, r0
34184b3c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b40:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34184b44:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b48:	f7fe b972 	b.w	34182e30 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34184b4c:	56028000 	.word	0x56028000
34184b50:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184b54:	4e2b      	ldr	r6, [pc, #172]	@ (34184c04 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184b56:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184b58:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184b5c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184b5e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b62:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b66:	3f01      	subs	r7, #1
34184b68:	4305      	orrs	r5, r0
34184b6a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b6e:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184b72:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b76:	f7fe bb10 	b.w	3418319a <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184b7a:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184b7e:	4d21      	ldr	r5, [pc, #132]	@ (34184c04 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184b80:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184b82:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184b86:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184b88:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b8c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b90:	3e01      	subs	r6, #1
34184b92:	4301      	orrs	r1, r0
34184b94:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b98:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184b9c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ba0:	f7fe bcf6 	b.w	34183590 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184ba4:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184ba8:	4d16      	ldr	r5, [pc, #88]	@ (34184c04 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184baa:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184bac:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184bb0:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184bb2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bb6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bba:	3e01      	subs	r6, #1
34184bbc:	4301      	orrs	r1, r0
34184bbe:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184bc2:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184bc6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184bca:	f7fe bd27 	b.w	3418361c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184bce:	f7fc fd33 	bl	34181638 <HAL_GetTick>
34184bd2:	4605      	mov	r5, r0
34184bd4:	4e0b      	ldr	r6, [pc, #44]	@ (34184c04 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184bd6:	6873      	ldr	r3, [r6, #4]
34184bd8:	0798      	lsls	r0, r3, #30
34184bda:	d505      	bpl.n	34184be8 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
34184bdc:	e9d4 3200 	ldrd	r3, r2, [r4]
34184be0:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
34184be4:	f7fe b840 	b.w	34182c68 <HAL_RCCEx_PeriphCLKConfig+0x2c>
34184be8:	f7fc fd26 	bl	34181638 <HAL_GetTick>
34184bec:	f241 3388 	movw	r3, #5000	@ 0x1388
34184bf0:	1b40      	subs	r0, r0, r5
34184bf2:	4298      	cmp	r0, r3
34184bf4:	d9ef      	bls.n	34184bd6 <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
34184bf6:	f04f 0801 	mov.w	r8, #1
34184bfa:	e9d4 3200 	ldrd	r3, r2, [r4]
34184bfe:	f7fe b843 	b.w	34182c88 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34184c02:	bf00      	nop
34184c04:	56028000 	.word	0x56028000

34184c08 <HAL_RCCEx_GetPLL1CLKFreq>:
34184c08:	4a55      	ldr	r2, [pc, #340]	@ (34184d60 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184c0a:	6853      	ldr	r3, [r2, #4]
34184c0c:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
34184c10:	d019      	beq.n	34184c46 <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
34184c12:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
34184c16:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184c1a:	d02d      	beq.n	34184c78 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
34184c1c:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34184c20:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184c24:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184c28:	d02d      	beq.n	34184c86 <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
34184c2a:	d837      	bhi.n	34184c9c <HAL_RCCEx_GetPLL1CLKFreq+0x94>
34184c2c:	2b00      	cmp	r3, #0
34184c2e:	f000 8085 	beq.w	34184d3c <HAL_RCCEx_GetPLL1CLKFreq+0x134>
34184c32:	6850      	ldr	r0, [r2, #4]
34184c34:	f010 0004 	ands.w	r0, r0, #4
34184c38:	d024      	beq.n	34184c84 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184c3a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184c3c:	059a      	lsls	r2, r3, #22
34184c3e:	f140 808c 	bpl.w	34184d5a <HAL_RCCEx_GetPLL1CLKFreq+0x152>
34184c42:	4948      	ldr	r1, [pc, #288]	@ (34184d64 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184c44:	e02e      	b.n	34184ca4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184c46:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
34184c4a:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184c4e:	d012      	beq.n	34184c76 <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
34184c50:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
34184c54:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184c58:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184c5c:	d00d      	beq.n	34184c7a <HAL_RCCEx_GetPLL1CLKFreq+0x72>
34184c5e:	d818      	bhi.n	34184c92 <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
34184c60:	2900      	cmp	r1, #0
34184c62:	d061      	beq.n	34184d28 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
34184c64:	6850      	ldr	r0, [r2, #4]
34184c66:	f010 0004 	ands.w	r0, r0, #4
34184c6a:	d00b      	beq.n	34184c84 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184c6c:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184c6e:	059b      	lsls	r3, r3, #22
34184c70:	d471      	bmi.n	34184d56 <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
34184c72:	483d      	ldr	r0, [pc, #244]	@ (34184d68 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184c74:	4770      	bx	lr
34184c76:	4770      	bx	lr
34184c78:	4770      	bx	lr
34184c7a:	6850      	ldr	r0, [r2, #4]
34184c7c:	f010 0010 	ands.w	r0, r0, #16
34184c80:	d068      	beq.n	34184d54 <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
34184c82:	483a      	ldr	r0, [pc, #232]	@ (34184d6c <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184c84:	4770      	bx	lr
34184c86:	6850      	ldr	r0, [r2, #4]
34184c88:	f010 0010 	ands.w	r0, r0, #16
34184c8c:	d0fa      	beq.n	34184c84 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184c8e:	4937      	ldr	r1, [pc, #220]	@ (34184d6c <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184c90:	e008      	b.n	34184ca4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184c92:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184c96:	d15b      	bne.n	34184d50 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184c98:	4835      	ldr	r0, [pc, #212]	@ (34184d70 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184c9a:	4770      	bx	lr
34184c9c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184ca0:	d156      	bne.n	34184d50 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184ca2:	4933      	ldr	r1, [pc, #204]	@ (34184d70 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184ca4:	4b2e      	ldr	r3, [pc, #184]	@ (34184d60 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184ca6:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184caa:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184cae:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184cb2:	4660      	mov	r0, ip
34184cb4:	d0e6      	beq.n	34184c84 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184cb6:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184cba:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
34184cbe:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184cc2:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184cc6:	ee07 0a10 	vmov	s14, r0
34184cca:	ee07 2a90 	vmov	s15, r2
34184cce:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184cd2:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34184d74 <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
34184cd6:	ee07 1a10 	vmov	s14, r1
34184cda:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184cde:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184ce2:	eee5 7a24 	vfma.f32	s15, s10, s9
34184ce6:	ee06 ca90 	vmov	s13, ip
34184cea:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34184cee:	ee67 7a27 	vmul.f32	s15, s14, s15
34184cf2:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184cf6:	ee06 2a10 	vmov	s12, r2
34184cfa:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184cfe:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
34184d02:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184d06:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184d0a:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184d0e:	ee06 3a10 	vmov	s12, r3
34184d12:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184d16:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184d1a:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184d1e:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184d22:	ee17 0a90 	vmov	r0, s15
34184d26:	4770      	bx	lr
34184d28:	6850      	ldr	r0, [r2, #4]
34184d2a:	f010 0008 	ands.w	r0, r0, #8
34184d2e:	d0a9      	beq.n	34184c84 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d30:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184d32:	4811      	ldr	r0, [pc, #68]	@ (34184d78 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184d34:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184d38:	40d8      	lsrs	r0, r3
34184d3a:	4770      	bx	lr
34184d3c:	6850      	ldr	r0, [r2, #4]
34184d3e:	f010 0008 	ands.w	r0, r0, #8
34184d42:	d09f      	beq.n	34184c84 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d44:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184d46:	490c      	ldr	r1, [pc, #48]	@ (34184d78 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184d48:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184d4c:	40d9      	lsrs	r1, r3
34184d4e:	e7a9      	b.n	34184ca4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184d50:	2000      	movs	r0, #0
34184d52:	4770      	bx	lr
34184d54:	4770      	bx	lr
34184d56:	4803      	ldr	r0, [pc, #12]	@ (34184d64 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184d58:	4770      	bx	lr
34184d5a:	4903      	ldr	r1, [pc, #12]	@ (34184d68 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184d5c:	e7a2      	b.n	34184ca4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184d5e:	bf00      	nop
34184d60:	56028000 	.word	0x56028000
34184d64:	00f42400 	.word	0x00f42400
34184d68:	003d0900 	.word	0x003d0900
34184d6c:	02dc6c00 	.word	0x02dc6c00
34184d70:	00bb8000 	.word	0x00bb8000
34184d74:	33800000 	.word	0x33800000
34184d78:	03d09000 	.word	0x03d09000

34184d7c <HAL_RCCEx_GetPLL2CLKFreq>:
34184d7c:	4a55      	ldr	r2, [pc, #340]	@ (34184ed4 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184d7e:	6853      	ldr	r3, [r2, #4]
34184d80:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
34184d84:	d019      	beq.n	34184dba <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
34184d86:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
34184d8a:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184d8e:	d02d      	beq.n	34184dec <HAL_RCCEx_GetPLL2CLKFreq+0x70>
34184d90:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34184d94:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184d98:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184d9c:	d02d      	beq.n	34184dfa <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
34184d9e:	d837      	bhi.n	34184e10 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
34184da0:	2b00      	cmp	r3, #0
34184da2:	f000 8085 	beq.w	34184eb0 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
34184da6:	6850      	ldr	r0, [r2, #4]
34184da8:	f010 0004 	ands.w	r0, r0, #4
34184dac:	d024      	beq.n	34184df8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184dae:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184db0:	059a      	lsls	r2, r3, #22
34184db2:	f140 808c 	bpl.w	34184ece <HAL_RCCEx_GetPLL2CLKFreq+0x152>
34184db6:	4948      	ldr	r1, [pc, #288]	@ (34184ed8 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184db8:	e02e      	b.n	34184e18 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184dba:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
34184dbe:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184dc2:	d012      	beq.n	34184dea <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
34184dc4:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
34184dc8:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184dcc:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184dd0:	d00d      	beq.n	34184dee <HAL_RCCEx_GetPLL2CLKFreq+0x72>
34184dd2:	d818      	bhi.n	34184e06 <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
34184dd4:	2900      	cmp	r1, #0
34184dd6:	d061      	beq.n	34184e9c <HAL_RCCEx_GetPLL2CLKFreq+0x120>
34184dd8:	6850      	ldr	r0, [r2, #4]
34184dda:	f010 0004 	ands.w	r0, r0, #4
34184dde:	d00b      	beq.n	34184df8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184de0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184de2:	059b      	lsls	r3, r3, #22
34184de4:	d471      	bmi.n	34184eca <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
34184de6:	483d      	ldr	r0, [pc, #244]	@ (34184edc <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184de8:	4770      	bx	lr
34184dea:	4770      	bx	lr
34184dec:	4770      	bx	lr
34184dee:	6850      	ldr	r0, [r2, #4]
34184df0:	f010 0010 	ands.w	r0, r0, #16
34184df4:	d068      	beq.n	34184ec8 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
34184df6:	483a      	ldr	r0, [pc, #232]	@ (34184ee0 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184df8:	4770      	bx	lr
34184dfa:	6850      	ldr	r0, [r2, #4]
34184dfc:	f010 0010 	ands.w	r0, r0, #16
34184e00:	d0fa      	beq.n	34184df8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184e02:	4937      	ldr	r1, [pc, #220]	@ (34184ee0 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184e04:	e008      	b.n	34184e18 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184e06:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184e0a:	d15b      	bne.n	34184ec4 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184e0c:	4835      	ldr	r0, [pc, #212]	@ (34184ee4 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184e0e:	4770      	bx	lr
34184e10:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184e14:	d156      	bne.n	34184ec4 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184e16:	4933      	ldr	r1, [pc, #204]	@ (34184ee4 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184e18:	4b2e      	ldr	r3, [pc, #184]	@ (34184ed4 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184e1a:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184e1e:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184e22:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184e26:	4660      	mov	r0, ip
34184e28:	d0e6      	beq.n	34184df8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184e2a:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184e2e:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
34184e32:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184e36:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184e3a:	ee07 0a10 	vmov	s14, r0
34184e3e:	ee07 2a90 	vmov	s15, r2
34184e42:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184e46:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34184ee8 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
34184e4a:	ee07 1a10 	vmov	s14, r1
34184e4e:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184e52:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184e56:	eee5 7a24 	vfma.f32	s15, s10, s9
34184e5a:	ee06 ca90 	vmov	s13, ip
34184e5e:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
34184e62:	ee67 7a27 	vmul.f32	s15, s14, s15
34184e66:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184e6a:	ee06 2a10 	vmov	s12, r2
34184e6e:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184e72:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
34184e76:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184e7a:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184e7e:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184e82:	ee06 3a10 	vmov	s12, r3
34184e86:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184e8a:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184e8e:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184e92:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184e96:	ee17 0a90 	vmov	r0, s15
34184e9a:	4770      	bx	lr
34184e9c:	6850      	ldr	r0, [r2, #4]
34184e9e:	f010 0008 	ands.w	r0, r0, #8
34184ea2:	d0a9      	beq.n	34184df8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184ea4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184ea6:	4811      	ldr	r0, [pc, #68]	@ (34184eec <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184ea8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184eac:	40d8      	lsrs	r0, r3
34184eae:	4770      	bx	lr
34184eb0:	6850      	ldr	r0, [r2, #4]
34184eb2:	f010 0008 	ands.w	r0, r0, #8
34184eb6:	d09f      	beq.n	34184df8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184eb8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184eba:	490c      	ldr	r1, [pc, #48]	@ (34184eec <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184ebc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184ec0:	40d9      	lsrs	r1, r3
34184ec2:	e7a9      	b.n	34184e18 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184ec4:	2000      	movs	r0, #0
34184ec6:	4770      	bx	lr
34184ec8:	4770      	bx	lr
34184eca:	4803      	ldr	r0, [pc, #12]	@ (34184ed8 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184ecc:	4770      	bx	lr
34184ece:	4903      	ldr	r1, [pc, #12]	@ (34184edc <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184ed0:	e7a2      	b.n	34184e18 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184ed2:	bf00      	nop
34184ed4:	56028000 	.word	0x56028000
34184ed8:	00f42400 	.word	0x00f42400
34184edc:	003d0900 	.word	0x003d0900
34184ee0:	02dc6c00 	.word	0x02dc6c00
34184ee4:	00bb8000 	.word	0x00bb8000
34184ee8:	33800000 	.word	0x33800000
34184eec:	03d09000 	.word	0x03d09000

34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>:
34184ef0:	4a55      	ldr	r2, [pc, #340]	@ (34185048 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34184ef2:	6853      	ldr	r3, [r2, #4]
34184ef4:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
34184ef8:	d019      	beq.n	34184f2e <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
34184efa:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
34184efe:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184f02:	d02d      	beq.n	34184f60 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
34184f04:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34184f08:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184f0c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184f10:	d02d      	beq.n	34184f6e <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
34184f12:	d837      	bhi.n	34184f84 <HAL_RCCEx_GetPLL3CLKFreq+0x94>
34184f14:	2b00      	cmp	r3, #0
34184f16:	f000 8085 	beq.w	34185024 <HAL_RCCEx_GetPLL3CLKFreq+0x134>
34184f1a:	6850      	ldr	r0, [r2, #4]
34184f1c:	f010 0004 	ands.w	r0, r0, #4
34184f20:	d024      	beq.n	34184f6c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184f22:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184f24:	059a      	lsls	r2, r3, #22
34184f26:	f140 808c 	bpl.w	34185042 <HAL_RCCEx_GetPLL3CLKFreq+0x152>
34184f2a:	4948      	ldr	r1, [pc, #288]	@ (3418504c <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34184f2c:	e02e      	b.n	34184f8c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34184f2e:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
34184f32:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184f36:	d012      	beq.n	34184f5e <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
34184f38:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
34184f3c:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184f40:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184f44:	d00d      	beq.n	34184f62 <HAL_RCCEx_GetPLL3CLKFreq+0x72>
34184f46:	d818      	bhi.n	34184f7a <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
34184f48:	2900      	cmp	r1, #0
34184f4a:	d061      	beq.n	34185010 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
34184f4c:	6850      	ldr	r0, [r2, #4]
34184f4e:	f010 0004 	ands.w	r0, r0, #4
34184f52:	d00b      	beq.n	34184f6c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184f54:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184f56:	059b      	lsls	r3, r3, #22
34184f58:	d471      	bmi.n	3418503e <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
34184f5a:	483d      	ldr	r0, [pc, #244]	@ (34185050 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34184f5c:	4770      	bx	lr
34184f5e:	4770      	bx	lr
34184f60:	4770      	bx	lr
34184f62:	6850      	ldr	r0, [r2, #4]
34184f64:	f010 0010 	ands.w	r0, r0, #16
34184f68:	d068      	beq.n	3418503c <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
34184f6a:	483a      	ldr	r0, [pc, #232]	@ (34185054 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34184f6c:	4770      	bx	lr
34184f6e:	6850      	ldr	r0, [r2, #4]
34184f70:	f010 0010 	ands.w	r0, r0, #16
34184f74:	d0fa      	beq.n	34184f6c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184f76:	4937      	ldr	r1, [pc, #220]	@ (34185054 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34184f78:	e008      	b.n	34184f8c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34184f7a:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184f7e:	d15b      	bne.n	34185038 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34184f80:	4835      	ldr	r0, [pc, #212]	@ (34185058 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
34184f82:	4770      	bx	lr
34184f84:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184f88:	d156      	bne.n	34185038 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34184f8a:	4933      	ldr	r1, [pc, #204]	@ (34185058 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
34184f8c:	4b2e      	ldr	r3, [pc, #184]	@ (34185048 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34184f8e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34184f92:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184f96:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184f9a:	4660      	mov	r0, ip
34184f9c:	d0e6      	beq.n	34184f6c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184f9e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34184fa2:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
34184fa6:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184faa:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184fae:	ee07 0a10 	vmov	s14, r0
34184fb2:	ee07 2a90 	vmov	s15, r2
34184fb6:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184fba:	eddf 4a28 	vldr	s9, [pc, #160]	@ 3418505c <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
34184fbe:	ee07 1a10 	vmov	s14, r1
34184fc2:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184fc6:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184fca:	eee5 7a24 	vfma.f32	s15, s10, s9
34184fce:	ee06 ca90 	vmov	s13, ip
34184fd2:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
34184fd6:	ee67 7a27 	vmul.f32	s15, s14, s15
34184fda:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184fde:	ee06 2a10 	vmov	s12, r2
34184fe2:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184fe6:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
34184fea:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184fee:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184ff2:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184ff6:	ee06 3a10 	vmov	s12, r3
34184ffa:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184ffe:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185002:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185006:	eefc 7ae7 	vcvt.u32.f32	s15, s15
3418500a:	ee17 0a90 	vmov	r0, s15
3418500e:	4770      	bx	lr
34185010:	6850      	ldr	r0, [r2, #4]
34185012:	f010 0008 	ands.w	r0, r0, #8
34185016:	d0a9      	beq.n	34184f6c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185018:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418501a:	4811      	ldr	r0, [pc, #68]	@ (34185060 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
3418501c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185020:	40d8      	lsrs	r0, r3
34185022:	4770      	bx	lr
34185024:	6850      	ldr	r0, [r2, #4]
34185026:	f010 0008 	ands.w	r0, r0, #8
3418502a:	d09f      	beq.n	34184f6c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418502c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418502e:	490c      	ldr	r1, [pc, #48]	@ (34185060 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185030:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185034:	40d9      	lsrs	r1, r3
34185036:	e7a9      	b.n	34184f8c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185038:	2000      	movs	r0, #0
3418503a:	4770      	bx	lr
3418503c:	4770      	bx	lr
3418503e:	4803      	ldr	r0, [pc, #12]	@ (3418504c <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185040:	4770      	bx	lr
34185042:	4903      	ldr	r1, [pc, #12]	@ (34185050 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34185044:	e7a2      	b.n	34184f8c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185046:	bf00      	nop
34185048:	56028000 	.word	0x56028000
3418504c:	00f42400 	.word	0x00f42400
34185050:	003d0900 	.word	0x003d0900
34185054:	02dc6c00 	.word	0x02dc6c00
34185058:	00bb8000 	.word	0x00bb8000
3418505c:	33800000 	.word	0x33800000
34185060:	03d09000 	.word	0x03d09000

34185064 <HAL_RCCEx_GetPLL4CLKFreq>:
34185064:	4a55      	ldr	r2, [pc, #340]	@ (341851bc <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
34185066:	6853      	ldr	r3, [r2, #4]
34185068:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
3418506c:	d019      	beq.n	341850a2 <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
3418506e:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
34185072:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34185076:	d02d      	beq.n	341850d4 <HAL_RCCEx_GetPLL4CLKFreq+0x70>
34185078:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
3418507c:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185080:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185084:	d02d      	beq.n	341850e2 <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
34185086:	d837      	bhi.n	341850f8 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
34185088:	2b00      	cmp	r3, #0
3418508a:	f000 8085 	beq.w	34185198 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
3418508e:	6850      	ldr	r0, [r2, #4]
34185090:	f010 0004 	ands.w	r0, r0, #4
34185094:	d024      	beq.n	341850e0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185096:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185098:	059a      	lsls	r2, r3, #22
3418509a:	f140 808c 	bpl.w	341851b6 <HAL_RCCEx_GetPLL4CLKFreq+0x152>
3418509e:	4948      	ldr	r1, [pc, #288]	@ (341851c0 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
341850a0:	e02e      	b.n	34185100 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341850a2:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
341850a6:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341850aa:	d012      	beq.n	341850d2 <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
341850ac:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
341850b0:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341850b4:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341850b8:	d00d      	beq.n	341850d6 <HAL_RCCEx_GetPLL4CLKFreq+0x72>
341850ba:	d818      	bhi.n	341850ee <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
341850bc:	2900      	cmp	r1, #0
341850be:	d061      	beq.n	34185184 <HAL_RCCEx_GetPLL4CLKFreq+0x120>
341850c0:	6850      	ldr	r0, [r2, #4]
341850c2:	f010 0004 	ands.w	r0, r0, #4
341850c6:	d00b      	beq.n	341850e0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341850c8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341850ca:	059b      	lsls	r3, r3, #22
341850cc:	d471      	bmi.n	341851b2 <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
341850ce:	483d      	ldr	r0, [pc, #244]	@ (341851c4 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
341850d0:	4770      	bx	lr
341850d2:	4770      	bx	lr
341850d4:	4770      	bx	lr
341850d6:	6850      	ldr	r0, [r2, #4]
341850d8:	f010 0010 	ands.w	r0, r0, #16
341850dc:	d068      	beq.n	341851b0 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
341850de:	483a      	ldr	r0, [pc, #232]	@ (341851c8 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
341850e0:	4770      	bx	lr
341850e2:	6850      	ldr	r0, [r2, #4]
341850e4:	f010 0010 	ands.w	r0, r0, #16
341850e8:	d0fa      	beq.n	341850e0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341850ea:	4937      	ldr	r1, [pc, #220]	@ (341851c8 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
341850ec:	e008      	b.n	34185100 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341850ee:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341850f2:	d15b      	bne.n	341851ac <HAL_RCCEx_GetPLL4CLKFreq+0x148>
341850f4:	4835      	ldr	r0, [pc, #212]	@ (341851cc <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
341850f6:	4770      	bx	lr
341850f8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341850fc:	d156      	bne.n	341851ac <HAL_RCCEx_GetPLL4CLKFreq+0x148>
341850fe:	4933      	ldr	r1, [pc, #204]	@ (341851cc <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185100:	4b2e      	ldr	r3, [pc, #184]	@ (341851bc <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
34185102:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185106:	f3c2 5c05 	ubfx	ip, r2, #20, #6
3418510a:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
3418510e:	4660      	mov	r0, ip
34185110:	d0e6      	beq.n	341850e0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185112:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185116:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
3418511a:	f3c2 220b 	ubfx	r2, r2, #8, #12
3418511e:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34185122:	ee07 0a10 	vmov	s14, r0
34185126:	ee07 2a90 	vmov	s15, r2
3418512a:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
3418512e:	eddf 4a28 	vldr	s9, [pc, #160]	@ 341851d0 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
34185132:	ee07 1a10 	vmov	s14, r1
34185136:	eef8 7ae7 	vcvt.f32.s32	s15, s15
3418513a:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
3418513e:	eee5 7a24 	vfma.f32	s15, s10, s9
34185142:	ee06 ca90 	vmov	s13, ip
34185146:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
3418514a:	ee67 7a27 	vmul.f32	s15, s14, s15
3418514e:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185152:	ee06 2a10 	vmov	s12, r2
34185156:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418515a:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
3418515e:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185162:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185166:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418516a:	ee06 3a10 	vmov	s12, r3
3418516e:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185172:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185176:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418517a:	eefc 7ae7 	vcvt.u32.f32	s15, s15
3418517e:	ee17 0a90 	vmov	r0, s15
34185182:	4770      	bx	lr
34185184:	6850      	ldr	r0, [r2, #4]
34185186:	f010 0008 	ands.w	r0, r0, #8
3418518a:	d0a9      	beq.n	341850e0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
3418518c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418518e:	4811      	ldr	r0, [pc, #68]	@ (341851d4 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185190:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185194:	40d8      	lsrs	r0, r3
34185196:	4770      	bx	lr
34185198:	6850      	ldr	r0, [r2, #4]
3418519a:	f010 0008 	ands.w	r0, r0, #8
3418519e:	d09f      	beq.n	341850e0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341851a0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341851a2:	490c      	ldr	r1, [pc, #48]	@ (341851d4 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
341851a4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341851a8:	40d9      	lsrs	r1, r3
341851aa:	e7a9      	b.n	34185100 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341851ac:	2000      	movs	r0, #0
341851ae:	4770      	bx	lr
341851b0:	4770      	bx	lr
341851b2:	4803      	ldr	r0, [pc, #12]	@ (341851c0 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
341851b4:	4770      	bx	lr
341851b6:	4903      	ldr	r1, [pc, #12]	@ (341851c4 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
341851b8:	e7a2      	b.n	34185100 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341851ba:	bf00      	nop
341851bc:	56028000 	.word	0x56028000
341851c0:	00f42400 	.word	0x00f42400
341851c4:	003d0900 	.word	0x003d0900
341851c8:	02dc6c00 	.word	0x02dc6c00
341851cc:	00bb8000 	.word	0x00bb8000
341851d0:	33800000 	.word	0x33800000
341851d4:	03d09000 	.word	0x03d09000

341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>:
341851d8:	4b43      	ldr	r3, [pc, #268]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341851da:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
341851de:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341851e2:	d00d      	beq.n	34185200 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
341851e4:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
341851e8:	b510      	push	{r4, lr}
341851ea:	f003 0307 	and.w	r3, r3, #7
341851ee:	3b01      	subs	r3, #1
341851f0:	2b06      	cmp	r3, #6
341851f2:	d86c      	bhi.n	341852ce <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
341851f4:	e8df f003 	tbb	[pc, r3]
341851f8:	291e1710 	.word	0x291e1710
341851fc:	3f34      	.short	0x3f34
341851fe:	05          	.byte	0x05
341851ff:	00          	.byte	0x00
34185200:	4770      	bx	lr
34185202:	4b39      	ldr	r3, [pc, #228]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185204:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185208:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
3418520c:	d00a      	beq.n	34185224 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418520e:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
34185212:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
34185216:	e038      	b.n	3418528a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185218:	4b33      	ldr	r3, [pc, #204]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418521a:	6858      	ldr	r0, [r3, #4]
3418521c:	f010 0004 	ands.w	r0, r0, #4
34185220:	d000      	beq.n	34185224 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185222:	4832      	ldr	r0, [pc, #200]	@ (341852ec <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
34185224:	bd10      	pop	{r4, pc}
34185226:	4b30      	ldr	r3, [pc, #192]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185228:	6858      	ldr	r0, [r3, #4]
3418522a:	f010 0010 	ands.w	r0, r0, #16
3418522e:	d0f9      	beq.n	34185224 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185230:	482f      	ldr	r0, [pc, #188]	@ (341852f0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
34185232:	bd10      	pop	{r4, pc}
34185234:	4b2c      	ldr	r3, [pc, #176]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185236:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418523a:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
3418523e:	d0f1      	beq.n	34185224 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185240:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
34185244:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
34185248:	e01f      	b.n	3418528a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
3418524a:	4b27      	ldr	r3, [pc, #156]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418524c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185250:	f010 0010 	ands.w	r0, r0, #16
34185254:	d0e6      	beq.n	34185224 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185256:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
3418525a:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
3418525e:	e014      	b.n	3418528a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185260:	4b21      	ldr	r3, [pc, #132]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185262:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185266:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
3418526a:	d0db      	beq.n	34185224 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418526c:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185270:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34185274:	e009      	b.n	3418528a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185276:	4b1c      	ldr	r3, [pc, #112]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185278:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418527c:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185280:	d0d0      	beq.n	34185224 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185282:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185286:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
3418528a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418528e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185292:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185296:	f100 0401 	add.w	r4, r0, #1
3418529a:	d00e      	beq.n	341852ba <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
3418529c:	d805      	bhi.n	341852aa <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
3418529e:	b18b      	cbz	r3, 341852c4 <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
341852a0:	f7ff fd6c 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
341852a4:	fbb0 f0f4 	udiv	r0, r0, r4
341852a8:	bd10      	pop	{r4, pc}
341852aa:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341852ae:	d113      	bne.n	341852d8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
341852b0:	f7ff fed8 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341852b4:	fbb0 f0f4 	udiv	r0, r0, r4
341852b8:	bd10      	pop	{r4, pc}
341852ba:	f7ff fe19 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341852be:	fbb0 f0f4 	udiv	r0, r0, r4
341852c2:	bd10      	pop	{r4, pc}
341852c4:	f7ff fca0 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341852c8:	fbb0 f0f4 	udiv	r0, r0, r4
341852cc:	bd10      	pop	{r4, pc}
341852ce:	4a06      	ldr	r2, [pc, #24]	@ (341852e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341852d0:	6853      	ldr	r3, [r2, #4]
341852d2:	f013 0308 	ands.w	r3, r3, #8
341852d6:	d101      	bne.n	341852dc <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
341852d8:	2000      	movs	r0, #0
341852da:	bd10      	pop	{r4, pc}
341852dc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341852de:	4805      	ldr	r0, [pc, #20]	@ (341852f4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
341852e0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341852e4:	40d8      	lsrs	r0, r3
341852e6:	bd10      	pop	{r4, pc}
341852e8:	56028000 	.word	0x56028000
341852ec:	003d0900 	.word	0x003d0900
341852f0:	02dc6c00 	.word	0x02dc6c00
341852f4:	03d09000 	.word	0x03d09000

341852f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
341852f8:	4b35      	ldr	r3, [pc, #212]	@ (341853d0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341852fa:	b510      	push	{r4, lr}
341852fc:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
34185300:	f003 0307 	and.w	r3, r3, #7
34185304:	2b06      	cmp	r3, #6
34185306:	d860      	bhi.n	341853ca <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185308:	e8df f003 	tbb	[pc, r3]
3418530c:	30161206 	.word	0x30161206
34185310:	423b      	.short	0x423b
34185312:	04          	.byte	0x04
34185313:	00          	.byte	0x00
34185314:	482f      	ldr	r0, [pc, #188]	@ (341853d4 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
34185316:	bd10      	pop	{r4, pc}
34185318:	f7fd fbf2 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
3418531c:	4b2c      	ldr	r3, [pc, #176]	@ (341853d0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
3418531e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185320:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185322:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185326:	f003 0307 	and.w	r3, r3, #7
3418532a:	40d0      	lsrs	r0, r2
3418532c:	40d8      	lsrs	r0, r3
3418532e:	bd10      	pop	{r4, pc}
34185330:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185334:	f7ff bf50 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185338:	4b25      	ldr	r3, [pc, #148]	@ (341853d0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
3418533a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418533e:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185342:	d0e8      	beq.n	34185316 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185344:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185348:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
3418534c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185350:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185354:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185358:	f100 0401 	add.w	r4, r0, #1
3418535c:	d030      	beq.n	341853c0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
3418535e:	d827      	bhi.n	341853b0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
34185360:	b30b      	cbz	r3, 341853a6 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
34185362:	f7ff fd0b 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34185366:	fbb0 f0f4 	udiv	r0, r0, r4
3418536a:	bd10      	pop	{r4, pc}
3418536c:	4b18      	ldr	r3, [pc, #96]	@ (341853d0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
3418536e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185372:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185376:	d0ce      	beq.n	34185316 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185378:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
3418537c:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185380:	e7e4      	b.n	3418534c <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
34185382:	4b13      	ldr	r3, [pc, #76]	@ (341853d0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185384:	6858      	ldr	r0, [r3, #4]
34185386:	f010 0004 	ands.w	r0, r0, #4
3418538a:	d0c4      	beq.n	34185316 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
3418538c:	4812      	ldr	r0, [pc, #72]	@ (341853d8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
3418538e:	bd10      	pop	{r4, pc}
34185390:	4b0f      	ldr	r3, [pc, #60]	@ (341853d0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185392:	6858      	ldr	r0, [r3, #4]
34185394:	f010 0008 	ands.w	r0, r0, #8
34185398:	d0bd      	beq.n	34185316 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
3418539a:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418539c:	480f      	ldr	r0, [pc, #60]	@ (341853dc <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
3418539e:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341853a2:	40d8      	lsrs	r0, r3
341853a4:	bd10      	pop	{r4, pc}
341853a6:	f7ff fc2f 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341853aa:	fbb0 f0f4 	udiv	r0, r0, r4
341853ae:	bd10      	pop	{r4, pc}
341853b0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341853b4:	d109      	bne.n	341853ca <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
341853b6:	f7ff fe55 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341853ba:	fbb0 f0f4 	udiv	r0, r0, r4
341853be:	bd10      	pop	{r4, pc}
341853c0:	f7ff fd96 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341853c4:	fbb0 f0f4 	udiv	r0, r0, r4
341853c8:	bd10      	pop	{r4, pc}
341853ca:	2000      	movs	r0, #0
341853cc:	bd10      	pop	{r4, pc}
341853ce:	bf00      	nop
341853d0:	56028000 	.word	0x56028000
341853d4:	00bb8000 	.word	0x00bb8000
341853d8:	003d0900 	.word	0x003d0900
341853dc:	03d09000 	.word	0x03d09000

341853e0 <RCCEx_GetXSPICLKFreq>:
341853e0:	2303      	movs	r3, #3
341853e2:	4a3e      	ldr	r2, [pc, #248]	@ (341854dc <RCCEx_GetXSPICLKFreq+0xfc>)
341853e4:	b510      	push	{r4, lr}
341853e6:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
341853ea:	f3c0 2204 	ubfx	r2, r0, #8, #5
341853ee:	4093      	lsls	r3, r2
341853f0:	4023      	ands	r3, r4
341853f2:	493b      	ldr	r1, [pc, #236]	@ (341854e0 <RCCEx_GetXSPICLKFreq+0x100>)
341853f4:	40d3      	lsrs	r3, r2
341853f6:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341853fa:	4288      	cmp	r0, r1
341853fc:	d02b      	beq.n	34185456 <RCCEx_GetXSPICLKFreq+0x76>
341853fe:	d815      	bhi.n	3418542c <RCCEx_GetXSPICLKFreq+0x4c>
34185400:	4b38      	ldr	r3, [pc, #224]	@ (341854e4 <RCCEx_GetXSPICLKFreq+0x104>)
34185402:	4298      	cmp	r0, r3
34185404:	d039      	beq.n	3418547a <RCCEx_GetXSPICLKFreq+0x9a>
34185406:	d831      	bhi.n	3418546c <RCCEx_GetXSPICLKFreq+0x8c>
34185408:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418540c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185410:	429a      	cmp	r2, r3
34185412:	d003      	beq.n	3418541c <RCCEx_GetXSPICLKFreq+0x3c>
34185414:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185418:	4298      	cmp	r0, r3
3418541a:	d112      	bne.n	34185442 <RCCEx_GetXSPICLKFreq+0x62>
3418541c:	f7fd fb70 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185420:	4b2e      	ldr	r3, [pc, #184]	@ (341854dc <RCCEx_GetXSPICLKFreq+0xfc>)
34185422:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185424:	f3c3 5302 	ubfx	r3, r3, #20, #3
34185428:	40d8      	lsrs	r0, r3
3418542a:	bd10      	pop	{r4, pc}
3418542c:	4b2e      	ldr	r3, [pc, #184]	@ (341854e8 <RCCEx_GetXSPICLKFreq+0x108>)
3418542e:	4298      	cmp	r0, r3
34185430:	d027      	beq.n	34185482 <RCCEx_GetXSPICLKFreq+0xa2>
34185432:	d908      	bls.n	34185446 <RCCEx_GetXSPICLKFreq+0x66>
34185434:	4b2d      	ldr	r3, [pc, #180]	@ (341854ec <RCCEx_GetXSPICLKFreq+0x10c>)
34185436:	4298      	cmp	r0, r3
34185438:	d023      	beq.n	34185482 <RCCEx_GetXSPICLKFreq+0xa2>
3418543a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418543e:	4298      	cmp	r0, r3
34185440:	d01f      	beq.n	34185482 <RCCEx_GetXSPICLKFreq+0xa2>
34185442:	2000      	movs	r0, #0
34185444:	bd10      	pop	{r4, pc}
34185446:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
3418544a:	4298      	cmp	r0, r3
3418544c:	d003      	beq.n	34185456 <RCCEx_GetXSPICLKFreq+0x76>
3418544e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185452:	4298      	cmp	r0, r3
34185454:	d1f5      	bne.n	34185442 <RCCEx_GetXSPICLKFreq+0x62>
34185456:	4b21      	ldr	r3, [pc, #132]	@ (341854dc <RCCEx_GetXSPICLKFreq+0xfc>)
34185458:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418545c:	f010 0004 	ands.w	r0, r0, #4
34185460:	d0e3      	beq.n	3418542a <RCCEx_GetXSPICLKFreq+0x4a>
34185462:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
34185466:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
3418546a:	e014      	b.n	34185496 <RCCEx_GetXSPICLKFreq+0xb6>
3418546c:	4b20      	ldr	r3, [pc, #128]	@ (341854f0 <RCCEx_GetXSPICLKFreq+0x110>)
3418546e:	4298      	cmp	r0, r3
34185470:	d003      	beq.n	3418547a <RCCEx_GetXSPICLKFreq+0x9a>
34185472:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185476:	4298      	cmp	r0, r3
34185478:	d1e3      	bne.n	34185442 <RCCEx_GetXSPICLKFreq+0x62>
3418547a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418547e:	f7ff beab 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185482:	4b16      	ldr	r3, [pc, #88]	@ (341854dc <RCCEx_GetXSPICLKFreq+0xfc>)
34185484:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185488:	f010 0008 	ands.w	r0, r0, #8
3418548c:	d0cd      	beq.n	3418542a <RCCEx_GetXSPICLKFreq+0x4a>
3418548e:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34185492:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34185496:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418549a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418549e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341854a2:	f100 0401 	add.w	r4, r0, #1
341854a6:	d013      	beq.n	341854d0 <RCCEx_GetXSPICLKFreq+0xf0>
341854a8:	d805      	bhi.n	341854b6 <RCCEx_GetXSPICLKFreq+0xd6>
341854aa:	b163      	cbz	r3, 341854c6 <RCCEx_GetXSPICLKFreq+0xe6>
341854ac:	f7ff fc66 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
341854b0:	fbb0 f0f4 	udiv	r0, r0, r4
341854b4:	bd10      	pop	{r4, pc}
341854b6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341854ba:	d1c2      	bne.n	34185442 <RCCEx_GetXSPICLKFreq+0x62>
341854bc:	f7ff fdd2 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341854c0:	fbb0 f0f4 	udiv	r0, r0, r4
341854c4:	bd10      	pop	{r4, pc}
341854c6:	f7ff fb9f 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341854ca:	fbb0 f0f4 	udiv	r0, r0, r4
341854ce:	bd10      	pop	{r4, pc}
341854d0:	f7ff fd0e 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341854d4:	fbb0 f0f4 	udiv	r0, r0, r4
341854d8:	bd10      	pop	{r4, pc}
341854da:	bf00      	nop
341854dc:	56028000 	.word	0x56028000
341854e0:	03020014 	.word	0x03020014
341854e4:	03010014 	.word	0x03010014
341854e8:	03030014 	.word	0x03030014
341854ec:	03030414 	.word	0x03030414
341854f0:	03010414 	.word	0x03010414

341854f4 <RCCEx_GetOTGPHYCLKFreq>:
341854f4:	2303      	movs	r3, #3
341854f6:	4a36      	ldr	r2, [pc, #216]	@ (341855d0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
341854f8:	b510      	push	{r4, lr}
341854fa:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
341854fe:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185502:	4093      	lsls	r3, r2
34185504:	4023      	ands	r3, r4
34185506:	4933      	ldr	r1, [pc, #204]	@ (341855d4 <RCCEx_GetOTGPHYCLKFreq+0xe0>)
34185508:	40d3      	lsrs	r3, r2
3418550a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418550e:	4288      	cmp	r0, r1
34185510:	d020      	beq.n	34185554 <RCCEx_GetOTGPHYCLKFreq+0x60>
34185512:	d812      	bhi.n	3418553a <RCCEx_GetOTGPHYCLKFreq+0x46>
34185514:	4b30      	ldr	r3, [pc, #192]	@ (341855d8 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
34185516:	4298      	cmp	r0, r3
34185518:	d043      	beq.n	341855a2 <RCCEx_GetOTGPHYCLKFreq+0xae>
3418551a:	d83f      	bhi.n	3418559c <RCCEx_GetOTGPHYCLKFreq+0xa8>
3418551c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185520:	4298      	cmp	r0, r3
34185522:	d003      	beq.n	3418552c <RCCEx_GetOTGPHYCLKFreq+0x38>
34185524:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185528:	4298      	cmp	r0, r3
3418552a:	d111      	bne.n	34185550 <RCCEx_GetOTGPHYCLKFreq+0x5c>
3418552c:	4b28      	ldr	r3, [pc, #160]	@ (341855d0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
3418552e:	6858      	ldr	r0, [r3, #4]
34185530:	f010 0010 	ands.w	r0, r0, #16
34185534:	d000      	beq.n	34185538 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185536:	4829      	ldr	r0, [pc, #164]	@ (341855dc <RCCEx_GetOTGPHYCLKFreq+0xe8>)
34185538:	bd10      	pop	{r4, pc}
3418553a:	4b29      	ldr	r3, [pc, #164]	@ (341855e0 <RCCEx_GetOTGPHYCLKFreq+0xec>)
3418553c:	4298      	cmp	r0, r3
3418553e:	d023      	beq.n	34185588 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185540:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185544:	4298      	cmp	r0, r3
34185546:	d01f      	beq.n	34185588 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185548:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418554c:	4298      	cmp	r0, r3
3418554e:	d001      	beq.n	34185554 <RCCEx_GetOTGPHYCLKFreq+0x60>
34185550:	2000      	movs	r0, #0
34185552:	bd10      	pop	{r4, pc}
34185554:	4b1e      	ldr	r3, [pc, #120]	@ (341855d0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185556:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418555a:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
3418555e:	d0eb      	beq.n	34185538 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185560:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185564:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185568:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418556c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185570:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185574:	f100 0401 	add.w	r4, r0, #1
34185578:	d024      	beq.n	341855c4 <RCCEx_GetOTGPHYCLKFreq+0xd0>
3418557a:	d81b      	bhi.n	341855b4 <RCCEx_GetOTGPHYCLKFreq+0xc0>
3418557c:	b1ab      	cbz	r3, 341855aa <RCCEx_GetOTGPHYCLKFreq+0xb6>
3418557e:	f7ff fbfd 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34185582:	fbb0 f0f4 	udiv	r0, r0, r4
34185586:	bd10      	pop	{r4, pc}
34185588:	4b11      	ldr	r3, [pc, #68]	@ (341855d0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
3418558a:	6858      	ldr	r0, [r3, #4]
3418558c:	f010 0010 	ands.w	r0, r0, #16
34185590:	d0d2      	beq.n	34185538 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185592:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
34185594:	065b      	lsls	r3, r3, #25
34185596:	d4ce      	bmi.n	34185536 <RCCEx_GetOTGPHYCLKFreq+0x42>
34185598:	4812      	ldr	r0, [pc, #72]	@ (341855e4 <RCCEx_GetOTGPHYCLKFreq+0xf0>)
3418559a:	bd10      	pop	{r4, pc}
3418559c:	4b12      	ldr	r3, [pc, #72]	@ (341855e8 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
3418559e:	4298      	cmp	r0, r3
341855a0:	d1d6      	bne.n	34185550 <RCCEx_GetOTGPHYCLKFreq+0x5c>
341855a2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341855a6:	f7ff be17 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341855aa:	f7ff fb2d 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341855ae:	fbb0 f0f4 	udiv	r0, r0, r4
341855b2:	bd10      	pop	{r4, pc}
341855b4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341855b8:	d1ca      	bne.n	34185550 <RCCEx_GetOTGPHYCLKFreq+0x5c>
341855ba:	f7ff fd53 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341855be:	fbb0 f0f4 	udiv	r0, r0, r4
341855c2:	bd10      	pop	{r4, pc}
341855c4:	f7ff fc94 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341855c8:	fbb0 f0f4 	udiv	r0, r0, r4
341855cc:	bd10      	pop	{r4, pc}
341855ce:	bf00      	nop
341855d0:	56028000 	.word	0x56028000
341855d4:	03020c14 	.word	0x03020c14
341855d8:	03010c14 	.word	0x03010c14
341855dc:	016e3600 	.word	0x016e3600
341855e0:	03030c14 	.word	0x03030c14
341855e4:	02dc6c00 	.word	0x02dc6c00
341855e8:	03011414 	.word	0x03011414

341855ec <RCCEx_GetUSARTCLKFreq>:
341855ec:	2307      	movs	r3, #7
341855ee:	4a86      	ldr	r2, [pc, #536]	@ (34185808 <RCCEx_GetUSARTCLKFreq+0x21c>)
341855f0:	b510      	push	{r4, lr}
341855f2:	b2c4      	uxtb	r4, r0
341855f4:	58a4      	ldr	r4, [r4, r2]
341855f6:	f3c0 2204 	ubfx	r2, r0, #8, #5
341855fa:	4093      	lsls	r3, r2
341855fc:	4023      	ands	r3, r4
341855fe:	4983      	ldr	r1, [pc, #524]	@ (3418580c <RCCEx_GetUSARTCLKFreq+0x220>)
34185600:	40d3      	lsrs	r3, r2
34185602:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185606:	4288      	cmp	r0, r1
34185608:	d063      	beq.n	341856d2 <RCCEx_GetUSARTCLKFreq+0xe6>
3418560a:	d91a      	bls.n	34185642 <RCCEx_GetUSARTCLKFreq+0x56>
3418560c:	4b80      	ldr	r3, [pc, #512]	@ (34185810 <RCCEx_GetUSARTCLKFreq+0x224>)
3418560e:	4298      	cmp	r0, r3
34185610:	f000 8094 	beq.w	3418573c <RCCEx_GetUSARTCLKFreq+0x150>
34185614:	d834      	bhi.n	34185680 <RCCEx_GetUSARTCLKFreq+0x94>
34185616:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418561a:	4298      	cmp	r0, r3
3418561c:	d06e      	beq.n	341856fc <RCCEx_GetUSARTCLKFreq+0x110>
3418561e:	d863      	bhi.n	341856e8 <RCCEx_GetUSARTCLKFreq+0xfc>
34185620:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
34185624:	3bfc      	subs	r3, #252	@ 0xfc
34185626:	4298      	cmp	r0, r3
34185628:	f000 80a4 	beq.w	34185774 <RCCEx_GetUSARTCLKFreq+0x188>
3418562c:	f200 809a 	bhi.w	34185764 <RCCEx_GetUSARTCLKFreq+0x178>
34185630:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185634:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185638:	4298      	cmp	r0, r3
3418563a:	f000 809b 	beq.w	34185774 <RCCEx_GetUSARTCLKFreq+0x188>
3418563e:	2000      	movs	r0, #0
34185640:	bd10      	pop	{r4, pc}
34185642:	4b74      	ldr	r3, [pc, #464]	@ (34185814 <RCCEx_GetUSARTCLKFreq+0x228>)
34185644:	4298      	cmp	r0, r3
34185646:	f000 8081 	beq.w	3418574c <RCCEx_GetUSARTCLKFreq+0x160>
3418564a:	d833      	bhi.n	341856b4 <RCCEx_GetUSARTCLKFreq+0xc8>
3418564c:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185650:	4298      	cmp	r0, r3
34185652:	d07b      	beq.n	3418574c <RCCEx_GetUSARTCLKFreq+0x160>
34185654:	f200 80a9 	bhi.w	341857aa <RCCEx_GetUSARTCLKFreq+0x1be>
34185658:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418565c:	4298      	cmp	r0, r3
3418565e:	d075      	beq.n	3418574c <RCCEx_GetUSARTCLKFreq+0x160>
34185660:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185664:	4298      	cmp	r0, r3
34185666:	d1ea      	bne.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
34185668:	f7fd fa4a 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
3418566c:	4b6a      	ldr	r3, [pc, #424]	@ (34185818 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418566e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185670:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185672:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185676:	f003 0307 	and.w	r3, r3, #7
3418567a:	40d0      	lsrs	r0, r2
3418567c:	40d8      	lsrs	r0, r3
3418567e:	bd10      	pop	{r4, pc}
34185680:	4b66      	ldr	r3, [pc, #408]	@ (3418581c <RCCEx_GetUSARTCLKFreq+0x230>)
34185682:	4298      	cmp	r0, r3
34185684:	d00b      	beq.n	3418569e <RCCEx_GetUSARTCLKFreq+0xb2>
34185686:	d94e      	bls.n	34185726 <RCCEx_GetUSARTCLKFreq+0x13a>
34185688:	4b65      	ldr	r3, [pc, #404]	@ (34185820 <RCCEx_GetUSARTCLKFreq+0x234>)
3418568a:	4298      	cmp	r0, r3
3418568c:	d007      	beq.n	3418569e <RCCEx_GetUSARTCLKFreq+0xb2>
3418568e:	f200 80ac 	bhi.w	341857ea <RCCEx_GetUSARTCLKFreq+0x1fe>
34185692:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185696:	f020 0004 	bic.w	r0, r0, #4
3418569a:	4298      	cmp	r0, r3
3418569c:	d1cf      	bne.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
3418569e:	4b5e      	ldr	r3, [pc, #376]	@ (34185818 <RCCEx_GetUSARTCLKFreq+0x22c>)
341856a0:	6858      	ldr	r0, [r3, #4]
341856a2:	f010 0008 	ands.w	r0, r0, #8
341856a6:	d0cb      	beq.n	34185640 <RCCEx_GetUSARTCLKFreq+0x54>
341856a8:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341856aa:	485e      	ldr	r0, [pc, #376]	@ (34185824 <RCCEx_GetUSARTCLKFreq+0x238>)
341856ac:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341856b0:	40d8      	lsrs	r0, r3
341856b2:	bd10      	pop	{r4, pc}
341856b4:	4b5c      	ldr	r3, [pc, #368]	@ (34185828 <RCCEx_GetUSARTCLKFreq+0x23c>)
341856b6:	4298      	cmp	r0, r3
341856b8:	d031      	beq.n	3418571e <RCCEx_GetUSARTCLKFreq+0x132>
341856ba:	d925      	bls.n	34185708 <RCCEx_GetUSARTCLKFreq+0x11c>
341856bc:	4b5b      	ldr	r3, [pc, #364]	@ (3418582c <RCCEx_GetUSARTCLKFreq+0x240>)
341856be:	4298      	cmp	r0, r3
341856c0:	d007      	beq.n	341856d2 <RCCEx_GetUSARTCLKFreq+0xe6>
341856c2:	f200 8085 	bhi.w	341857d0 <RCCEx_GetUSARTCLKFreq+0x1e4>
341856c6:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
341856ca:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341856ce:	4298      	cmp	r0, r3
341856d0:	d1b5      	bne.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341856d2:	4b51      	ldr	r3, [pc, #324]	@ (34185818 <RCCEx_GetUSARTCLKFreq+0x22c>)
341856d4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341856d8:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
341856dc:	d0b0      	beq.n	34185640 <RCCEx_GetUSARTCLKFreq+0x54>
341856de:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341856e2:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341856e6:	e050      	b.n	3418578a <RCCEx_GetUSARTCLKFreq+0x19e>
341856e8:	4b51      	ldr	r3, [pc, #324]	@ (34185830 <RCCEx_GetUSARTCLKFreq+0x244>)
341856ea:	4298      	cmp	r0, r3
341856ec:	d006      	beq.n	341856fc <RCCEx_GetUSARTCLKFreq+0x110>
341856ee:	d874      	bhi.n	341857da <RCCEx_GetUSARTCLKFreq+0x1ee>
341856f0:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341856f4:	f020 0004 	bic.w	r0, r0, #4
341856f8:	4298      	cmp	r0, r3
341856fa:	d1a0      	bne.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341856fc:	4b46      	ldr	r3, [pc, #280]	@ (34185818 <RCCEx_GetUSARTCLKFreq+0x22c>)
341856fe:	6858      	ldr	r0, [r3, #4]
34185700:	f3c0 0040 	ubfx	r0, r0, #1, #1
34185704:	03c0      	lsls	r0, r0, #15
34185706:	bd10      	pop	{r4, pc}
34185708:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418570c:	4298      	cmp	r0, r3
3418570e:	d006      	beq.n	3418571e <RCCEx_GetUSARTCLKFreq+0x132>
34185710:	d870      	bhi.n	341857f4 <RCCEx_GetUSARTCLKFreq+0x208>
34185712:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185716:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418571a:	4298      	cmp	r0, r3
3418571c:	d18f      	bne.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
3418571e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185722:	f7ff bd59 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185726:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
3418572a:	4298      	cmp	r0, r3
3418572c:	d006      	beq.n	3418573c <RCCEx_GetUSARTCLKFreq+0x150>
3418572e:	d858      	bhi.n	341857e2 <RCCEx_GetUSARTCLKFreq+0x1f6>
34185730:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185734:	f020 0004 	bic.w	r0, r0, #4
34185738:	4298      	cmp	r0, r3
3418573a:	d180      	bne.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
3418573c:	4b36      	ldr	r3, [pc, #216]	@ (34185818 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418573e:	6858      	ldr	r0, [r3, #4]
34185740:	f010 0004 	ands.w	r0, r0, #4
34185744:	f43f af7c 	beq.w	34185640 <RCCEx_GetUSARTCLKFreq+0x54>
34185748:	483a      	ldr	r0, [pc, #232]	@ (34185834 <RCCEx_GetUSARTCLKFreq+0x248>)
3418574a:	bd10      	pop	{r4, pc}
3418574c:	f7fd f9d8 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185750:	4b31      	ldr	r3, [pc, #196]	@ (34185818 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185752:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185754:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185756:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418575a:	f3c3 1302 	ubfx	r3, r3, #4, #3
3418575e:	40d0      	lsrs	r0, r2
34185760:	40d8      	lsrs	r0, r3
34185762:	bd10      	pop	{r4, pc}
34185764:	4b34      	ldr	r3, [pc, #208]	@ (34185838 <RCCEx_GetUSARTCLKFreq+0x24c>)
34185766:	4298      	cmp	r0, r3
34185768:	d004      	beq.n	34185774 <RCCEx_GetUSARTCLKFreq+0x188>
3418576a:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
3418576e:	4298      	cmp	r0, r3
34185770:	f47f af65 	bne.w	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
34185774:	4b28      	ldr	r3, [pc, #160]	@ (34185818 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185776:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418577a:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
3418577e:	f43f af5f 	beq.w	34185640 <RCCEx_GetUSARTCLKFreq+0x54>
34185782:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
34185786:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
3418578a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418578e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185792:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185796:	f100 0401 	add.w	r4, r0, #1
3418579a:	d02f      	beq.n	341857fc <RCCEx_GetUSARTCLKFreq+0x210>
3418579c:	d80f      	bhi.n	341857be <RCCEx_GetUSARTCLKFreq+0x1d2>
3418579e:	b14b      	cbz	r3, 341857b4 <RCCEx_GetUSARTCLKFreq+0x1c8>
341857a0:	f7ff faec 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
341857a4:	fbb0 f0f4 	udiv	r0, r0, r4
341857a8:	bd10      	pop	{r4, pc}
341857aa:	4b24      	ldr	r3, [pc, #144]	@ (3418583c <RCCEx_GetUSARTCLKFreq+0x250>)
341857ac:	4298      	cmp	r0, r3
341857ae:	f43f af5b 	beq.w	34185668 <RCCEx_GetUSARTCLKFreq+0x7c>
341857b2:	e744      	b.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341857b4:	f7ff fa28 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341857b8:	fbb0 f0f4 	udiv	r0, r0, r4
341857bc:	bd10      	pop	{r4, pc}
341857be:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341857c2:	f47f af3c 	bne.w	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341857c6:	f7ff fc4d 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341857ca:	fbb0 f0f4 	udiv	r0, r0, r4
341857ce:	bd10      	pop	{r4, pc}
341857d0:	4b1b      	ldr	r3, [pc, #108]	@ (34185840 <RCCEx_GetUSARTCLKFreq+0x254>)
341857d2:	4298      	cmp	r0, r3
341857d4:	f43f af7d 	beq.w	341856d2 <RCCEx_GetUSARTCLKFreq+0xe6>
341857d8:	e731      	b.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341857da:	4b1a      	ldr	r3, [pc, #104]	@ (34185844 <RCCEx_GetUSARTCLKFreq+0x258>)
341857dc:	4298      	cmp	r0, r3
341857de:	d08d      	beq.n	341856fc <RCCEx_GetUSARTCLKFreq+0x110>
341857e0:	e72d      	b.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341857e2:	4b19      	ldr	r3, [pc, #100]	@ (34185848 <RCCEx_GetUSARTCLKFreq+0x25c>)
341857e4:	4298      	cmp	r0, r3
341857e6:	d0a9      	beq.n	3418573c <RCCEx_GetUSARTCLKFreq+0x150>
341857e8:	e729      	b.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341857ea:	4b18      	ldr	r3, [pc, #96]	@ (3418584c <RCCEx_GetUSARTCLKFreq+0x260>)
341857ec:	4298      	cmp	r0, r3
341857ee:	f43f af56 	beq.w	3418569e <RCCEx_GetUSARTCLKFreq+0xb2>
341857f2:	e724      	b.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341857f4:	4b16      	ldr	r3, [pc, #88]	@ (34185850 <RCCEx_GetUSARTCLKFreq+0x264>)
341857f6:	4298      	cmp	r0, r3
341857f8:	d091      	beq.n	3418571e <RCCEx_GetUSARTCLKFreq+0x132>
341857fa:	e720      	b.n	3418563e <RCCEx_GetUSARTCLKFreq+0x52>
341857fc:	f7ff fb78 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34185800:	fbb0 f0f4 	udiv	r0, r0, r4
34185804:	bd10      	pop	{r4, pc}
34185806:	bf00      	nop
34185808:	56028144 	.word	0x56028144
3418580c:	07021430 	.word	0x07021430
34185810:	07050030 	.word	0x07050030
34185814:	07001430 	.word	0x07001430
34185818:	56028000 	.word	0x56028000
3418581c:	07060030 	.word	0x07060030
34185820:	07060830 	.word	0x07060830
34185824:	03d09000 	.word	0x03d09000
34185828:	07011430 	.word	0x07011430
3418582c:	07020434 	.word	0x07020434
34185830:	07040830 	.word	0x07040830
34185834:	003d0900 	.word	0x003d0900
34185838:	07030830 	.word	0x07030830
3418583c:	07000830 	.word	0x07000830
34185840:	07020830 	.word	0x07020830
34185844:	07041430 	.word	0x07041430
34185848:	07051430 	.word	0x07051430
3418584c:	07061430 	.word	0x07061430
34185850:	07010830 	.word	0x07010830

34185854 <RCCEx_GetUARTCLKFreq>:
34185854:	2307      	movs	r3, #7
34185856:	4a88      	ldr	r2, [pc, #544]	@ (34185a78 <RCCEx_GetUARTCLKFreq+0x224>)
34185858:	b510      	push	{r4, lr}
3418585a:	b2c4      	uxtb	r4, r0
3418585c:	58a4      	ldr	r4, [r4, r2]
3418585e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185862:	4093      	lsls	r3, r2
34185864:	4023      	ands	r3, r4
34185866:	4985      	ldr	r1, [pc, #532]	@ (34185a7c <RCCEx_GetUARTCLKFreq+0x228>)
34185868:	40d3      	lsrs	r3, r2
3418586a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418586e:	4288      	cmp	r0, r1
34185870:	d073      	beq.n	3418595a <RCCEx_GetUARTCLKFreq+0x106>
34185872:	d926      	bls.n	341858c2 <RCCEx_GetUARTCLKFreq+0x6e>
34185874:	4b82      	ldr	r3, [pc, #520]	@ (34185a80 <RCCEx_GetUARTCLKFreq+0x22c>)
34185876:	4298      	cmp	r0, r3
34185878:	f000 80b5 	beq.w	341859e6 <RCCEx_GetUARTCLKFreq+0x192>
3418587c:	d83f      	bhi.n	341858fe <RCCEx_GetUARTCLKFreq+0xaa>
3418587e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185882:	4298      	cmp	r0, r3
34185884:	f000 80c2 	beq.w	34185a0c <RCCEx_GetUARTCLKFreq+0x1b8>
34185888:	f200 80b4 	bhi.w	341859f4 <RCCEx_GetUARTCLKFreq+0x1a0>
3418588c:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185890:	3b04      	subs	r3, #4
34185892:	4298      	cmp	r0, r3
34185894:	d00a      	beq.n	341858ac <RCCEx_GetUARTCLKFreq+0x58>
34185896:	f200 80bf 	bhi.w	34185a18 <RCCEx_GetUARTCLKFreq+0x1c4>
3418589a:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418589e:	4298      	cmp	r0, r3
341858a0:	d004      	beq.n	341858ac <RCCEx_GetUARTCLKFreq+0x58>
341858a2:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341858a6:	4298      	cmp	r0, r3
341858a8:	f040 80bc 	bne.w	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
341858ac:	4b75      	ldr	r3, [pc, #468]	@ (34185a84 <RCCEx_GetUARTCLKFreq+0x230>)
341858ae:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341858b2:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341858b6:	d021      	beq.n	341858fc <RCCEx_GetUARTCLKFreq+0xa8>
341858b8:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341858bc:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341858c0:	e055      	b.n	3418596e <RCCEx_GetUARTCLKFreq+0x11a>
341858c2:	4b71      	ldr	r3, [pc, #452]	@ (34185a88 <RCCEx_GetUARTCLKFreq+0x234>)
341858c4:	4298      	cmp	r0, r3
341858c6:	d00e      	beq.n	341858e6 <RCCEx_GetUARTCLKFreq+0x92>
341858c8:	d836      	bhi.n	34185938 <RCCEx_GetUARTCLKFreq+0xe4>
341858ca:	4b70      	ldr	r3, [pc, #448]	@ (34185a8c <RCCEx_GetUARTCLKFreq+0x238>)
341858cc:	4298      	cmp	r0, r3
341858ce:	d05f      	beq.n	34185990 <RCCEx_GetUARTCLKFreq+0x13c>
341858d0:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
341858d4:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
341858d8:	429a      	cmp	r2, r3
341858da:	d004      	beq.n	341858e6 <RCCEx_GetUARTCLKFreq+0x92>
341858dc:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341858e0:	4298      	cmp	r0, r3
341858e2:	f040 809f 	bne.w	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
341858e6:	f7fd f90b 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
341858ea:	4b66      	ldr	r3, [pc, #408]	@ (34185a84 <RCCEx_GetUARTCLKFreq+0x230>)
341858ec:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341858ee:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341858f0:	f3c2 5202 	ubfx	r2, r2, #20, #3
341858f4:	f003 0307 	and.w	r3, r3, #7
341858f8:	40d0      	lsrs	r0, r2
341858fa:	40d8      	lsrs	r0, r3
341858fc:	bd10      	pop	{r4, pc}
341858fe:	4b64      	ldr	r3, [pc, #400]	@ (34185a90 <RCCEx_GetUARTCLKFreq+0x23c>)
34185900:	4298      	cmp	r0, r3
34185902:	d00e      	beq.n	34185922 <RCCEx_GetUARTCLKFreq+0xce>
34185904:	d961      	bls.n	341859ca <RCCEx_GetUARTCLKFreq+0x176>
34185906:	4b63      	ldr	r3, [pc, #396]	@ (34185a94 <RCCEx_GetUARTCLKFreq+0x240>)
34185908:	4298      	cmp	r0, r3
3418590a:	d00a      	beq.n	34185922 <RCCEx_GetUARTCLKFreq+0xce>
3418590c:	f200 8099 	bhi.w	34185a42 <RCCEx_GetUARTCLKFreq+0x1ee>
34185910:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185914:	4298      	cmp	r0, r3
34185916:	d004      	beq.n	34185922 <RCCEx_GetUARTCLKFreq+0xce>
34185918:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418591c:	4298      	cmp	r0, r3
3418591e:	f040 8081 	bne.w	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185922:	4b58      	ldr	r3, [pc, #352]	@ (34185a84 <RCCEx_GetUARTCLKFreq+0x230>)
34185924:	6858      	ldr	r0, [r3, #4]
34185926:	f010 0008 	ands.w	r0, r0, #8
3418592a:	d0e7      	beq.n	341858fc <RCCEx_GetUARTCLKFreq+0xa8>
3418592c:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418592e:	485a      	ldr	r0, [pc, #360]	@ (34185a98 <RCCEx_GetUARTCLKFreq+0x244>)
34185930:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185934:	40d8      	lsrs	r0, r3
34185936:	bd10      	pop	{r4, pc}
34185938:	4b58      	ldr	r3, [pc, #352]	@ (34185a9c <RCCEx_GetUARTCLKFreq+0x248>)
3418593a:	4298      	cmp	r0, r3
3418593c:	d041      	beq.n	341859c2 <RCCEx_GetUARTCLKFreq+0x16e>
3418593e:	d933      	bls.n	341859a8 <RCCEx_GetUARTCLKFreq+0x154>
34185940:	4b57      	ldr	r3, [pc, #348]	@ (34185aa0 <RCCEx_GetUARTCLKFreq+0x24c>)
34185942:	4298      	cmp	r0, r3
34185944:	d009      	beq.n	3418595a <RCCEx_GetUARTCLKFreq+0x106>
34185946:	f200 8085 	bhi.w	34185a54 <RCCEx_GetUARTCLKFreq+0x200>
3418594a:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418594e:	4298      	cmp	r0, r3
34185950:	d003      	beq.n	3418595a <RCCEx_GetUARTCLKFreq+0x106>
34185952:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185956:	4298      	cmp	r0, r3
34185958:	d164      	bne.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
3418595a:	4b4a      	ldr	r3, [pc, #296]	@ (34185a84 <RCCEx_GetUARTCLKFreq+0x230>)
3418595c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185960:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185964:	d0ca      	beq.n	341858fc <RCCEx_GetUARTCLKFreq+0xa8>
34185966:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
3418596a:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
3418596e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185972:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185976:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418597a:	f100 0401 	add.w	r4, r0, #1
3418597e:	d076      	beq.n	34185a6e <RCCEx_GetUARTCLKFreq+0x21a>
34185980:	d857      	bhi.n	34185a32 <RCCEx_GetUARTCLKFreq+0x1de>
34185982:	2b00      	cmp	r3, #0
34185984:	d050      	beq.n	34185a28 <RCCEx_GetUARTCLKFreq+0x1d4>
34185986:	f7ff f9f9 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
3418598a:	fbb0 f0f4 	udiv	r0, r0, r4
3418598e:	bd10      	pop	{r4, pc}
34185990:	f7fd f8b6 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185994:	4b3b      	ldr	r3, [pc, #236]	@ (34185a84 <RCCEx_GetUARTCLKFreq+0x230>)
34185996:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185998:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418599a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418599e:	f3c3 1302 	ubfx	r3, r3, #4, #3
341859a2:	40d0      	lsrs	r0, r2
341859a4:	40d8      	lsrs	r0, r3
341859a6:	bd10      	pop	{r4, pc}
341859a8:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341859ac:	4298      	cmp	r0, r3
341859ae:	d008      	beq.n	341859c2 <RCCEx_GetUARTCLKFreq+0x16e>
341859b0:	d84c      	bhi.n	34185a4c <RCCEx_GetUARTCLKFreq+0x1f8>
341859b2:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341859b6:	4298      	cmp	r0, r3
341859b8:	d003      	beq.n	341859c2 <RCCEx_GetUARTCLKFreq+0x16e>
341859ba:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341859be:	4298      	cmp	r0, r3
341859c0:	d130      	bne.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
341859c2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341859c6:	f7ff bc07 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341859ca:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
341859ce:	3b04      	subs	r3, #4
341859d0:	4298      	cmp	r0, r3
341859d2:	d008      	beq.n	341859e6 <RCCEx_GetUARTCLKFreq+0x192>
341859d4:	d847      	bhi.n	34185a66 <RCCEx_GetUARTCLKFreq+0x212>
341859d6:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341859da:	4298      	cmp	r0, r3
341859dc:	d003      	beq.n	341859e6 <RCCEx_GetUARTCLKFreq+0x192>
341859de:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341859e2:	4298      	cmp	r0, r3
341859e4:	d11e      	bne.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
341859e6:	4b27      	ldr	r3, [pc, #156]	@ (34185a84 <RCCEx_GetUARTCLKFreq+0x230>)
341859e8:	6858      	ldr	r0, [r3, #4]
341859ea:	f010 0004 	ands.w	r0, r0, #4
341859ee:	d085      	beq.n	341858fc <RCCEx_GetUARTCLKFreq+0xa8>
341859f0:	482c      	ldr	r0, [pc, #176]	@ (34185aa4 <RCCEx_GetUARTCLKFreq+0x250>)
341859f2:	bd10      	pop	{r4, pc}
341859f4:	4b2c      	ldr	r3, [pc, #176]	@ (34185aa8 <RCCEx_GetUARTCLKFreq+0x254>)
341859f6:	4298      	cmp	r0, r3
341859f8:	d008      	beq.n	34185a0c <RCCEx_GetUARTCLKFreq+0x1b8>
341859fa:	d830      	bhi.n	34185a5e <RCCEx_GetUARTCLKFreq+0x20a>
341859fc:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185a00:	4298      	cmp	r0, r3
34185a02:	d003      	beq.n	34185a0c <RCCEx_GetUARTCLKFreq+0x1b8>
34185a04:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185a08:	4298      	cmp	r0, r3
34185a0a:	d10b      	bne.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a0c:	4b1d      	ldr	r3, [pc, #116]	@ (34185a84 <RCCEx_GetUARTCLKFreq+0x230>)
34185a0e:	6858      	ldr	r0, [r3, #4]
34185a10:	f3c0 0040 	ubfx	r0, r0, #1, #1
34185a14:	03c0      	lsls	r0, r0, #15
34185a16:	bd10      	pop	{r4, pc}
34185a18:	4b24      	ldr	r3, [pc, #144]	@ (34185aac <RCCEx_GetUARTCLKFreq+0x258>)
34185a1a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185a1e:	4298      	cmp	r0, r3
34185a20:	f43f af44 	beq.w	341858ac <RCCEx_GetUARTCLKFreq+0x58>
34185a24:	2000      	movs	r0, #0
34185a26:	bd10      	pop	{r4, pc}
34185a28:	f7ff f8ee 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34185a2c:	fbb0 f0f4 	udiv	r0, r0, r4
34185a30:	bd10      	pop	{r4, pc}
34185a32:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185a36:	d1f5      	bne.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a38:	f7ff fb14 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34185a3c:	fbb0 f0f4 	udiv	r0, r0, r4
34185a40:	bd10      	pop	{r4, pc}
34185a42:	4b1b      	ldr	r3, [pc, #108]	@ (34185ab0 <RCCEx_GetUARTCLKFreq+0x25c>)
34185a44:	4298      	cmp	r0, r3
34185a46:	f43f af6c 	beq.w	34185922 <RCCEx_GetUARTCLKFreq+0xce>
34185a4a:	e7eb      	b.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a4c:	4b19      	ldr	r3, [pc, #100]	@ (34185ab4 <RCCEx_GetUARTCLKFreq+0x260>)
34185a4e:	4298      	cmp	r0, r3
34185a50:	d0b7      	beq.n	341859c2 <RCCEx_GetUARTCLKFreq+0x16e>
34185a52:	e7e7      	b.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a54:	4b18      	ldr	r3, [pc, #96]	@ (34185ab8 <RCCEx_GetUARTCLKFreq+0x264>)
34185a56:	4298      	cmp	r0, r3
34185a58:	f43f af7f 	beq.w	3418595a <RCCEx_GetUARTCLKFreq+0x106>
34185a5c:	e7e2      	b.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a5e:	4b17      	ldr	r3, [pc, #92]	@ (34185abc <RCCEx_GetUARTCLKFreq+0x268>)
34185a60:	4298      	cmp	r0, r3
34185a62:	d0d3      	beq.n	34185a0c <RCCEx_GetUARTCLKFreq+0x1b8>
34185a64:	e7de      	b.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a66:	4b16      	ldr	r3, [pc, #88]	@ (34185ac0 <RCCEx_GetUARTCLKFreq+0x26c>)
34185a68:	4298      	cmp	r0, r3
34185a6a:	d0bc      	beq.n	341859e6 <RCCEx_GetUARTCLKFreq+0x192>
34185a6c:	e7da      	b.n	34185a24 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a6e:	f7ff fa3f 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34185a72:	fbb0 f0f4 	udiv	r0, r0, r4
34185a76:	bd10      	pop	{r4, pc}
34185a78:	56028144 	.word	0x56028144
34185a7c:	07021c30 	.word	0x07021c30
34185a80:	07050034 	.word	0x07050034
34185a84:	56028000 	.word	0x56028000
34185a88:	07001c30 	.word	0x07001c30
34185a8c:	07000034 	.word	0x07000034
34185a90:	07060034 	.word	0x07060034
34185a94:	07061830 	.word	0x07061830
34185a98:	03d09000 	.word	0x03d09000
34185a9c:	07011c30 	.word	0x07011c30
34185aa0:	07021030 	.word	0x07021030
34185aa4:	003d0900 	.word	0x003d0900
34185aa8:	07041830 	.word	0x07041830
34185aac:	07031830 	.word	0x07031830
34185ab0:	07061c30 	.word	0x07061c30
34185ab4:	07011830 	.word	0x07011830
34185ab8:	07021830 	.word	0x07021830
34185abc:	07041c30 	.word	0x07041c30
34185ac0:	07051c30 	.word	0x07051c30

34185ac4 <RCCEx_GetSPICLKFreq>:
34185ac4:	b538      	push	{r3, r4, r5, lr}
34185ac6:	2307      	movs	r3, #7
34185ac8:	4ca1      	ldr	r4, [pc, #644]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185aca:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185ace:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
34185ad2:	4093      	lsls	r3, r2
34185ad4:	402b      	ands	r3, r5
34185ad6:	499f      	ldr	r1, [pc, #636]	@ (34185d54 <RCCEx_GetSPICLKFreq+0x290>)
34185ad8:	40d3      	lsrs	r3, r2
34185ada:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185ade:	4288      	cmp	r0, r1
34185ae0:	d060      	beq.n	34185ba4 <RCCEx_GetSPICLKFreq+0xe0>
34185ae2:	d81f      	bhi.n	34185b24 <RCCEx_GetSPICLKFreq+0x60>
34185ae4:	4b9c      	ldr	r3, [pc, #624]	@ (34185d58 <RCCEx_GetSPICLKFreq+0x294>)
34185ae6:	4298      	cmp	r0, r3
34185ae8:	f000 80a2 	beq.w	34185c30 <RCCEx_GetSPICLKFreq+0x16c>
34185aec:	d97d      	bls.n	34185bea <RCCEx_GetSPICLKFreq+0x126>
34185aee:	4b9b      	ldr	r3, [pc, #620]	@ (34185d5c <RCCEx_GetSPICLKFreq+0x298>)
34185af0:	4298      	cmp	r0, r3
34185af2:	f000 80bd 	beq.w	34185c70 <RCCEx_GetSPICLKFreq+0x1ac>
34185af6:	d860      	bhi.n	34185bba <RCCEx_GetSPICLKFreq+0xf6>
34185af8:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34185afc:	4298      	cmp	r0, r3
34185afe:	d00d      	beq.n	34185b1c <RCCEx_GetSPICLKFreq+0x58>
34185b00:	f240 8101 	bls.w	34185d06 <RCCEx_GetSPICLKFreq+0x242>
34185b04:	4b96      	ldr	r3, [pc, #600]	@ (34185d60 <RCCEx_GetSPICLKFreq+0x29c>)
34185b06:	4298      	cmp	r0, r3
34185b08:	d008      	beq.n	34185b1c <RCCEx_GetSPICLKFreq+0x58>
34185b0a:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185b0e:	4298      	cmp	r0, r3
34185b10:	f000 80ae 	beq.w	34185c70 <RCCEx_GetSPICLKFreq+0x1ac>
34185b14:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185b18:	4298      	cmp	r0, r3
34185b1a:	d137      	bne.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185b1c:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34185b20:	f7ff bb5a 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185b24:	4b8f      	ldr	r3, [pc, #572]	@ (34185d64 <RCCEx_GetSPICLKFreq+0x2a0>)
34185b26:	4298      	cmp	r0, r3
34185b28:	f000 8097 	beq.w	34185c5a <RCCEx_GetSPICLKFreq+0x196>
34185b2c:	d81e      	bhi.n	34185b6c <RCCEx_GetSPICLKFreq+0xa8>
34185b2e:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
34185b32:	4298      	cmp	r0, r3
34185b34:	d036      	beq.n	34185ba4 <RCCEx_GetSPICLKFreq+0xe0>
34185b36:	d92b      	bls.n	34185b90 <RCCEx_GetSPICLKFreq+0xcc>
34185b38:	4b8b      	ldr	r3, [pc, #556]	@ (34185d68 <RCCEx_GetSPICLKFreq+0x2a4>)
34185b3a:	4298      	cmp	r0, r3
34185b3c:	d00f      	beq.n	34185b5e <RCCEx_GetSPICLKFreq+0x9a>
34185b3e:	f200 80d5 	bhi.w	34185cec <RCCEx_GetSPICLKFreq+0x228>
34185b42:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185b46:	4298      	cmp	r0, r3
34185b48:	d009      	beq.n	34185b5e <RCCEx_GetSPICLKFreq+0x9a>
34185b4a:	f200 80fc 	bhi.w	34185d46 <RCCEx_GetSPICLKFreq+0x282>
34185b4e:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185b52:	4298      	cmp	r0, r3
34185b54:	d003      	beq.n	34185b5e <RCCEx_GetSPICLKFreq+0x9a>
34185b56:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185b5a:	4298      	cmp	r0, r3
34185b5c:	d116      	bne.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185b5e:	4b7c      	ldr	r3, [pc, #496]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185b60:	6858      	ldr	r0, [r3, #4]
34185b62:	f010 0004 	ands.w	r0, r0, #4
34185b66:	d000      	beq.n	34185b6a <RCCEx_GetSPICLKFreq+0xa6>
34185b68:	4880      	ldr	r0, [pc, #512]	@ (34185d6c <RCCEx_GetSPICLKFreq+0x2a8>)
34185b6a:	bd38      	pop	{r3, r4, r5, pc}
34185b6c:	4b80      	ldr	r3, [pc, #512]	@ (34185d70 <RCCEx_GetSPICLKFreq+0x2ac>)
34185b6e:	4298      	cmp	r0, r3
34185b70:	d034      	beq.n	34185bdc <RCCEx_GetSPICLKFreq+0x118>
34185b72:	d830      	bhi.n	34185bd6 <RCCEx_GetSPICLKFreq+0x112>
34185b74:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185b78:	4298      	cmp	r0, r3
34185b7a:	f000 80ac 	beq.w	34185cd6 <RCCEx_GetSPICLKFreq+0x212>
34185b7e:	d962      	bls.n	34185c46 <RCCEx_GetSPICLKFreq+0x182>
34185b80:	4b7c      	ldr	r3, [pc, #496]	@ (34185d74 <RCCEx_GetSPICLKFreq+0x2b0>)
34185b82:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185b86:	4298      	cmp	r0, r3
34185b88:	f000 80a5 	beq.w	34185cd6 <RCCEx_GetSPICLKFreq+0x212>
34185b8c:	2000      	movs	r0, #0
34185b8e:	bd38      	pop	{r3, r4, r5, pc}
34185b90:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185b94:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185b98:	429a      	cmp	r2, r3
34185b9a:	d03f      	beq.n	34185c1c <RCCEx_GetSPICLKFreq+0x158>
34185b9c:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185ba0:	4298      	cmp	r0, r3
34185ba2:	d1f3      	bne.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185ba4:	4b6a      	ldr	r3, [pc, #424]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185ba6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185baa:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185bae:	d0dc      	beq.n	34185b6a <RCCEx_GetSPICLKFreq+0xa6>
34185bb0:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34185bb4:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34185bb8:	e065      	b.n	34185c86 <RCCEx_GetSPICLKFreq+0x1c2>
34185bba:	4b6f      	ldr	r3, [pc, #444]	@ (34185d78 <RCCEx_GetSPICLKFreq+0x2b4>)
34185bbc:	4298      	cmp	r0, r3
34185bbe:	d0f1      	beq.n	34185ba4 <RCCEx_GetSPICLKFreq+0xe0>
34185bc0:	f200 808b 	bhi.w	34185cda <RCCEx_GetSPICLKFreq+0x216>
34185bc4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185bc8:	4298      	cmp	r0, r3
34185bca:	d051      	beq.n	34185c70 <RCCEx_GetSPICLKFreq+0x1ac>
34185bcc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185bd0:	4298      	cmp	r0, r3
34185bd2:	d0e7      	beq.n	34185ba4 <RCCEx_GetSPICLKFreq+0xe0>
34185bd4:	e7da      	b.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185bd6:	4b69      	ldr	r3, [pc, #420]	@ (34185d7c <RCCEx_GetSPICLKFreq+0x2b8>)
34185bd8:	4298      	cmp	r0, r3
34185bda:	d177      	bne.n	34185ccc <RCCEx_GetSPICLKFreq+0x208>
34185bdc:	4b5c      	ldr	r3, [pc, #368]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185bde:	6858      	ldr	r0, [r3, #4]
34185be0:	f010 0010 	ands.w	r0, r0, #16
34185be4:	d0c1      	beq.n	34185b6a <RCCEx_GetSPICLKFreq+0xa6>
34185be6:	4866      	ldr	r0, [pc, #408]	@ (34185d80 <RCCEx_GetSPICLKFreq+0x2bc>)
34185be8:	bd38      	pop	{r3, r4, r5, pc}
34185bea:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185bee:	4298      	cmp	r0, r3
34185bf0:	d008      	beq.n	34185c04 <RCCEx_GetSPICLKFreq+0x140>
34185bf2:	d859      	bhi.n	34185ca8 <RCCEx_GetSPICLKFreq+0x1e4>
34185bf4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185bf8:	4298      	cmp	r0, r3
34185bfa:	d05b      	beq.n	34185cb4 <RCCEx_GetSPICLKFreq+0x1f0>
34185bfc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185c00:	4298      	cmp	r0, r3
34185c02:	d1c3      	bne.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185c04:	f7fc ff7c 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185c08:	4b51      	ldr	r3, [pc, #324]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185c0a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185c0c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185c0e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185c12:	f003 0307 	and.w	r3, r3, #7
34185c16:	40d0      	lsrs	r0, r2
34185c18:	40d8      	lsrs	r0, r3
34185c1a:	bd38      	pop	{r3, r4, r5, pc}
34185c1c:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34185c20:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185c24:	d0a1      	beq.n	34185b6a <RCCEx_GetSPICLKFreq+0xa6>
34185c26:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
34185c2a:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
34185c2e:	e02a      	b.n	34185c86 <RCCEx_GetSPICLKFreq+0x1c2>
34185c30:	f7fc ff66 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185c34:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34185c36:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34185c38:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185c3c:	40d0      	lsrs	r0, r2
34185c3e:	f3c3 3302 	ubfx	r3, r3, #12, #3
34185c42:	40d8      	lsrs	r0, r3
34185c44:	bd38      	pop	{r3, r4, r5, pc}
34185c46:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34185c4a:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185c4e:	429a      	cmp	r2, r3
34185c50:	d003      	beq.n	34185c5a <RCCEx_GetSPICLKFreq+0x196>
34185c52:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185c56:	4298      	cmp	r0, r3
34185c58:	d198      	bne.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185c5a:	4b3d      	ldr	r3, [pc, #244]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185c5c:	6858      	ldr	r0, [r3, #4]
34185c5e:	f010 0008 	ands.w	r0, r0, #8
34185c62:	d082      	beq.n	34185b6a <RCCEx_GetSPICLKFreq+0xa6>
34185c64:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185c66:	4847      	ldr	r0, [pc, #284]	@ (34185d84 <RCCEx_GetSPICLKFreq+0x2c0>)
34185c68:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185c6c:	40d8      	lsrs	r0, r3
34185c6e:	bd38      	pop	{r3, r4, r5, pc}
34185c70:	4b37      	ldr	r3, [pc, #220]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185c72:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c76:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185c7a:	f43f af76 	beq.w	34185b6a <RCCEx_GetSPICLKFreq+0xa6>
34185c7e:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185c82:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185c86:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185c8a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185c8e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185c92:	f100 0401 	add.w	r4, r0, #1
34185c96:	d04c      	beq.n	34185d32 <RCCEx_GetSPICLKFreq+0x26e>
34185c98:	d842      	bhi.n	34185d20 <RCCEx_GetSPICLKFreq+0x25c>
34185c9a:	2b00      	cmp	r3, #0
34185c9c:	d04e      	beq.n	34185d3c <RCCEx_GetSPICLKFreq+0x278>
34185c9e:	f7ff f86d 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34185ca2:	fbb0 f0f4 	udiv	r0, r0, r4
34185ca6:	bd38      	pop	{r3, r4, r5, pc}
34185ca8:	4b37      	ldr	r3, [pc, #220]	@ (34185d88 <RCCEx_GetSPICLKFreq+0x2c4>)
34185caa:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185cae:	4298      	cmp	r0, r3
34185cb0:	f47f af6c 	bne.w	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185cb4:	f7fc ff24 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185cb8:	4b25      	ldr	r3, [pc, #148]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x28c>)
34185cba:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185cbc:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185cbe:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185cc2:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185cc6:	40d0      	lsrs	r0, r2
34185cc8:	40d8      	lsrs	r0, r3
34185cca:	bd38      	pop	{r3, r4, r5, pc}
34185ccc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185cd0:	4298      	cmp	r0, r3
34185cd2:	f47f af5b 	bne.w	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185cd6:	482d      	ldr	r0, [pc, #180]	@ (34185d8c <RCCEx_GetSPICLKFreq+0x2c8>)
34185cd8:	bd38      	pop	{r3, r4, r5, pc}
34185cda:	4b2d      	ldr	r3, [pc, #180]	@ (34185d90 <RCCEx_GetSPICLKFreq+0x2cc>)
34185cdc:	4298      	cmp	r0, r3
34185cde:	d0c7      	beq.n	34185c70 <RCCEx_GetSPICLKFreq+0x1ac>
34185ce0:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185ce4:	4298      	cmp	r0, r3
34185ce6:	f43f af5d 	beq.w	34185ba4 <RCCEx_GetSPICLKFreq+0xe0>
34185cea:	e74f      	b.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185cec:	4b29      	ldr	r3, [pc, #164]	@ (34185d94 <RCCEx_GetSPICLKFreq+0x2d0>)
34185cee:	4298      	cmp	r0, r3
34185cf0:	d0b3      	beq.n	34185c5a <RCCEx_GetSPICLKFreq+0x196>
34185cf2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185cf6:	4298      	cmp	r0, r3
34185cf8:	d0af      	beq.n	34185c5a <RCCEx_GetSPICLKFreq+0x196>
34185cfa:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185cfe:	4298      	cmp	r0, r3
34185d00:	f43f af2d 	beq.w	34185b5e <RCCEx_GetSPICLKFreq+0x9a>
34185d04:	e742      	b.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185d06:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185d0a:	4298      	cmp	r0, r3
34185d0c:	f43f af06 	beq.w	34185b1c <RCCEx_GetSPICLKFreq+0x58>
34185d10:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185d14:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
34185d18:	4298      	cmp	r0, r3
34185d1a:	f47f af37 	bne.w	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185d1e:	e6fd      	b.n	34185b1c <RCCEx_GetSPICLKFreq+0x58>
34185d20:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185d24:	f47f af32 	bne.w	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185d28:	f7ff f99c 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34185d2c:	fbb0 f0f4 	udiv	r0, r0, r4
34185d30:	bd38      	pop	{r3, r4, r5, pc}
34185d32:	f7ff f8dd 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34185d36:	fbb0 f0f4 	udiv	r0, r0, r4
34185d3a:	bd38      	pop	{r3, r4, r5, pc}
34185d3c:	f7fe ff64 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34185d40:	fbb0 f0f4 	udiv	r0, r0, r4
34185d44:	bd38      	pop	{r3, r4, r5, pc}
34185d46:	4b14      	ldr	r3, [pc, #80]	@ (34185d98 <RCCEx_GetSPICLKFreq+0x2d4>)
34185d48:	4298      	cmp	r0, r3
34185d4a:	f43f af08 	beq.w	34185b5e <RCCEx_GetSPICLKFreq+0x9a>
34185d4e:	e71d      	b.n	34185b8c <RCCEx_GetSPICLKFreq+0xc8>
34185d50:	56028000 	.word	0x56028000
34185d54:	07030820 	.word	0x07030820
34185d58:	07001820 	.word	0x07001820
34185d5c:	07020820 	.word	0x07020820
34185d60:	07011820 	.word	0x07011820
34185d64:	07050c20 	.word	0x07050c20
34185d68:	07041420 	.word	0x07041420
34185d6c:	003d0900 	.word	0x003d0900
34185d70:	07061020 	.word	0x07061020
34185d74:	07060820 	.word	0x07060820
34185d78:	07021420 	.word	0x07021420
34185d7c:	07061420 	.word	0x07061420
34185d80:	02dc6c00 	.word	0x02dc6c00
34185d84:	03d09000 	.word	0x03d09000
34185d88:	07001020 	.word	0x07001020
34185d8c:	00bb8000 	.word	0x00bb8000
34185d90:	07021820 	.word	0x07021820
34185d94:	07050420 	.word	0x07050420
34185d98:	07041020 	.word	0x07041020

34185d9c <RCCEx_GetSAICLKFreq>:
34185d9c:	2307      	movs	r3, #7
34185d9e:	4a55      	ldr	r2, [pc, #340]	@ (34185ef4 <RCCEx_GetSAICLKFreq+0x158>)
34185da0:	b510      	push	{r4, lr}
34185da2:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
34185da6:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185daa:	4093      	lsls	r3, r2
34185dac:	4023      	ands	r3, r4
34185dae:	4952      	ldr	r1, [pc, #328]	@ (34185ef8 <RCCEx_GetSAICLKFreq+0x15c>)
34185db0:	40d3      	lsrs	r3, r2
34185db2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185db6:	4288      	cmp	r0, r1
34185db8:	d03a      	beq.n	34185e30 <RCCEx_GetSAICLKFreq+0x94>
34185dba:	d81c      	bhi.n	34185df6 <RCCEx_GetSAICLKFreq+0x5a>
34185dbc:	4b4f      	ldr	r3, [pc, #316]	@ (34185efc <RCCEx_GetSAICLKFreq+0x160>)
34185dbe:	4298      	cmp	r0, r3
34185dc0:	d04f      	beq.n	34185e62 <RCCEx_GetSAICLKFreq+0xc6>
34185dc2:	d843      	bhi.n	34185e4c <RCCEx_GetSAICLKFreq+0xb0>
34185dc4:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185dc8:	4298      	cmp	r0, r3
34185dca:	d03b      	beq.n	34185e44 <RCCEx_GetSAICLKFreq+0xa8>
34185dcc:	d837      	bhi.n	34185e3e <RCCEx_GetSAICLKFreq+0xa2>
34185dce:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185dd2:	4298      	cmp	r0, r3
34185dd4:	d003      	beq.n	34185dde <RCCEx_GetSAICLKFreq+0x42>
34185dd6:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185dda:	4298      	cmp	r0, r3
34185ddc:	d15b      	bne.n	34185e96 <RCCEx_GetSAICLKFreq+0xfa>
34185dde:	f7fc fe8f 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185de2:	4b44      	ldr	r3, [pc, #272]	@ (34185ef4 <RCCEx_GetSAICLKFreq+0x158>)
34185de4:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185de6:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185de8:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185dec:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185df0:	40d0      	lsrs	r0, r2
34185df2:	40d8      	lsrs	r0, r3
34185df4:	bd10      	pop	{r4, pc}
34185df6:	4b42      	ldr	r3, [pc, #264]	@ (34185f00 <RCCEx_GetSAICLKFreq+0x164>)
34185df8:	4298      	cmp	r0, r3
34185dfa:	d00b      	beq.n	34185e14 <RCCEx_GetSAICLKFreq+0x78>
34185dfc:	d90c      	bls.n	34185e18 <RCCEx_GetSAICLKFreq+0x7c>
34185dfe:	4b41      	ldr	r3, [pc, #260]	@ (34185f04 <RCCEx_GetSAICLKFreq+0x168>)
34185e00:	4298      	cmp	r0, r3
34185e02:	d055      	beq.n	34185eb0 <RCCEx_GetSAICLKFreq+0x114>
34185e04:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e08:	4298      	cmp	r0, r3
34185e0a:	d051      	beq.n	34185eb0 <RCCEx_GetSAICLKFreq+0x114>
34185e0c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e10:	4298      	cmp	r0, r3
34185e12:	d140      	bne.n	34185e96 <RCCEx_GetSAICLKFreq+0xfa>
34185e14:	483c      	ldr	r0, [pc, #240]	@ (34185f08 <RCCEx_GetSAICLKFreq+0x16c>)
34185e16:	bd10      	pop	{r4, pc}
34185e18:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e1c:	4298      	cmp	r0, r3
34185e1e:	d04b      	beq.n	34185eb8 <RCCEx_GetSAICLKFreq+0x11c>
34185e20:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e24:	4298      	cmp	r0, r3
34185e26:	d047      	beq.n	34185eb8 <RCCEx_GetSAICLKFreq+0x11c>
34185e28:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e2c:	4298      	cmp	r0, r3
34185e2e:	d132      	bne.n	34185e96 <RCCEx_GetSAICLKFreq+0xfa>
34185e30:	4b30      	ldr	r3, [pc, #192]	@ (34185ef4 <RCCEx_GetSAICLKFreq+0x158>)
34185e32:	6858      	ldr	r0, [r3, #4]
34185e34:	f010 0004 	ands.w	r0, r0, #4
34185e38:	d0dc      	beq.n	34185df4 <RCCEx_GetSAICLKFreq+0x58>
34185e3a:	4834      	ldr	r0, [pc, #208]	@ (34185f0c <RCCEx_GetSAICLKFreq+0x170>)
34185e3c:	bd10      	pop	{r4, pc}
34185e3e:	4b34      	ldr	r3, [pc, #208]	@ (34185f10 <RCCEx_GetSAICLKFreq+0x174>)
34185e40:	4298      	cmp	r0, r3
34185e42:	d128      	bne.n	34185e96 <RCCEx_GetSAICLKFreq+0xfa>
34185e44:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185e48:	f7ff b9c6 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185e4c:	4b31      	ldr	r3, [pc, #196]	@ (34185f14 <RCCEx_GetSAICLKFreq+0x178>)
34185e4e:	4298      	cmp	r0, r3
34185e50:	d023      	beq.n	34185e9a <RCCEx_GetSAICLKFreq+0xfe>
34185e52:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e56:	4298      	cmp	r0, r3
34185e58:	d01f      	beq.n	34185e9a <RCCEx_GetSAICLKFreq+0xfe>
34185e5a:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e5e:	4298      	cmp	r0, r3
34185e60:	d119      	bne.n	34185e96 <RCCEx_GetSAICLKFreq+0xfa>
34185e62:	4b24      	ldr	r3, [pc, #144]	@ (34185ef4 <RCCEx_GetSAICLKFreq+0x158>)
34185e64:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185e68:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185e6c:	d0c2      	beq.n	34185df4 <RCCEx_GetSAICLKFreq+0x58>
34185e6e:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185e72:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185e76:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185e7a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185e7e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185e82:	f100 0401 	add.w	r4, r0, #1
34185e86:	d02f      	beq.n	34185ee8 <RCCEx_GetSAICLKFreq+0x14c>
34185e88:	d826      	bhi.n	34185ed8 <RCCEx_GetSAICLKFreq+0x13c>
34185e8a:	b303      	cbz	r3, 34185ece <RCCEx_GetSAICLKFreq+0x132>
34185e8c:	f7fe ff76 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34185e90:	fbb0 f0f4 	udiv	r0, r0, r4
34185e94:	bd10      	pop	{r4, pc}
34185e96:	2000      	movs	r0, #0
34185e98:	bd10      	pop	{r4, pc}
34185e9a:	4b16      	ldr	r3, [pc, #88]	@ (34185ef4 <RCCEx_GetSAICLKFreq+0x158>)
34185e9c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185ea0:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185ea4:	d0a6      	beq.n	34185df4 <RCCEx_GetSAICLKFreq+0x58>
34185ea6:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185eaa:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185eae:	e7e2      	b.n	34185e76 <RCCEx_GetSAICLKFreq+0xda>
34185eb0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185eb4:	f7ff ba20 	b.w	341852f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34185eb8:	4b0e      	ldr	r3, [pc, #56]	@ (34185ef4 <RCCEx_GetSAICLKFreq+0x158>)
34185eba:	6858      	ldr	r0, [r3, #4]
34185ebc:	f010 0008 	ands.w	r0, r0, #8
34185ec0:	d098      	beq.n	34185df4 <RCCEx_GetSAICLKFreq+0x58>
34185ec2:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185ec4:	4814      	ldr	r0, [pc, #80]	@ (34185f18 <RCCEx_GetSAICLKFreq+0x17c>)
34185ec6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185eca:	40d8      	lsrs	r0, r3
34185ecc:	bd10      	pop	{r4, pc}
34185ece:	f7fe fe9b 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34185ed2:	fbb0 f0f4 	udiv	r0, r0, r4
34185ed6:	bd10      	pop	{r4, pc}
34185ed8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185edc:	d1db      	bne.n	34185e96 <RCCEx_GetSAICLKFreq+0xfa>
34185ede:	f7ff f8c1 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34185ee2:	fbb0 f0f4 	udiv	r0, r0, r4
34185ee6:	bd10      	pop	{r4, pc}
34185ee8:	f7ff f802 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34185eec:	fbb0 f0f4 	udiv	r0, r0, r4
34185ef0:	bd10      	pop	{r4, pc}
34185ef2:	bf00      	nop
34185ef4:	56028000 	.word	0x56028000
34185ef8:	07041418 	.word	0x07041418
34185efc:	07021418 	.word	0x07021418
34185f00:	07061418 	.word	0x07061418
34185f04:	07071418 	.word	0x07071418
34185f08:	00bb8000 	.word	0x00bb8000
34185f0c:	003d0900 	.word	0x003d0900
34185f10:	07011818 	.word	0x07011818
34185f14:	07031418 	.word	0x07031418
34185f18:	03d09000 	.word	0x03d09000

34185f1c <RCCEx_GetI3CCLKFreq>:
34185f1c:	b538      	push	{r3, r4, r5, lr}
34185f1e:	2307      	movs	r3, #7
34185f20:	4a46      	ldr	r2, [pc, #280]	@ (3418603c <RCCEx_GetI3CCLKFreq+0x120>)
34185f22:	f3c0 2104 	ubfx	r1, r0, #8, #5
34185f26:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
34185f2a:	408b      	lsls	r3, r1
34185f2c:	402b      	ands	r3, r5
34185f2e:	4c44      	ldr	r4, [pc, #272]	@ (34186040 <RCCEx_GetI3CCLKFreq+0x124>)
34185f30:	40cb      	lsrs	r3, r1
34185f32:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185f36:	42a0      	cmp	r0, r4
34185f38:	d062      	beq.n	34186000 <RCCEx_GetI3CCLKFreq+0xe4>
34185f3a:	d81b      	bhi.n	34185f74 <RCCEx_GetI3CCLKFreq+0x58>
34185f3c:	4b41      	ldr	r3, [pc, #260]	@ (34186044 <RCCEx_GetI3CCLKFreq+0x128>)
34185f3e:	4298      	cmp	r0, r3
34185f40:	d05a      	beq.n	34185ff8 <RCCEx_GetI3CCLKFreq+0xdc>
34185f42:	d831      	bhi.n	34185fa8 <RCCEx_GetI3CCLKFreq+0x8c>
34185f44:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f48:	4298      	cmp	r0, r3
34185f4a:	d007      	beq.n	34185f5c <RCCEx_GetI3CCLKFreq+0x40>
34185f4c:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34185f50:	4298      	cmp	r0, r3
34185f52:	d051      	beq.n	34185ff8 <RCCEx_GetI3CCLKFreq+0xdc>
34185f54:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f58:	4298      	cmp	r0, r3
34185f5a:	d114      	bne.n	34185f86 <RCCEx_GetI3CCLKFreq+0x6a>
34185f5c:	f7fc fdd0 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34185f60:	4b36      	ldr	r3, [pc, #216]	@ (3418603c <RCCEx_GetI3CCLKFreq+0x120>)
34185f62:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185f64:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185f66:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185f6a:	f003 0307 	and.w	r3, r3, #7
34185f6e:	40d0      	lsrs	r0, r2
34185f70:	40d8      	lsrs	r0, r3
34185f72:	bd38      	pop	{r3, r4, r5, pc}
34185f74:	4b34      	ldr	r3, [pc, #208]	@ (34186048 <RCCEx_GetI3CCLKFreq+0x12c>)
34185f76:	4298      	cmp	r0, r3
34185f78:	d00f      	beq.n	34185f9a <RCCEx_GetI3CCLKFreq+0x7e>
34185f7a:	d906      	bls.n	34185f8a <RCCEx_GetI3CCLKFreq+0x6e>
34185f7c:	4b33      	ldr	r3, [pc, #204]	@ (3418604c <RCCEx_GetI3CCLKFreq+0x130>)
34185f7e:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185f82:	4298      	cmp	r0, r3
34185f84:	d02e      	beq.n	34185fe4 <RCCEx_GetI3CCLKFreq+0xc8>
34185f86:	2000      	movs	r0, #0
34185f88:	bd38      	pop	{r3, r4, r5, pc}
34185f8a:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f8e:	4298      	cmp	r0, r3
34185f90:	d036      	beq.n	34186000 <RCCEx_GetI3CCLKFreq+0xe4>
34185f92:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34185f96:	4298      	cmp	r0, r3
34185f98:	d1f5      	bne.n	34185f86 <RCCEx_GetI3CCLKFreq+0x6a>
34185f9a:	4b28      	ldr	r3, [pc, #160]	@ (3418603c <RCCEx_GetI3CCLKFreq+0x120>)
34185f9c:	6858      	ldr	r0, [r3, #4]
34185f9e:	f010 0004 	ands.w	r0, r0, #4
34185fa2:	bf18      	it	ne
34185fa4:	482a      	ldrne	r0, [pc, #168]	@ (34186050 <RCCEx_GetI3CCLKFreq+0x134>)
34185fa6:	bd38      	pop	{r3, r4, r5, pc}
34185fa8:	4b2a      	ldr	r3, [pc, #168]	@ (34186054 <RCCEx_GetI3CCLKFreq+0x138>)
34185faa:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185fae:	4298      	cmp	r0, r3
34185fb0:	d1e9      	bne.n	34185f86 <RCCEx_GetI3CCLKFreq+0x6a>
34185fb2:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
34185fb6:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185fba:	d0da      	beq.n	34185f72 <RCCEx_GetI3CCLKFreq+0x56>
34185fbc:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
34185fc0:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
34185fc4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185fc8:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185fcc:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185fd0:	f100 0401 	add.w	r4, r0, #1
34185fd4:	d02c      	beq.n	34186030 <RCCEx_GetI3CCLKFreq+0x114>
34185fd6:	d823      	bhi.n	34186020 <RCCEx_GetI3CCLKFreq+0x104>
34185fd8:	b1eb      	cbz	r3, 34186016 <RCCEx_GetI3CCLKFreq+0xfa>
34185fda:	f7fe fecf 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34185fde:	fbb0 f0f4 	udiv	r0, r0, r4
34185fe2:	bd38      	pop	{r3, r4, r5, pc}
34185fe4:	6850      	ldr	r0, [r2, #4]
34185fe6:	f010 0008 	ands.w	r0, r0, #8
34185fea:	d0c2      	beq.n	34185f72 <RCCEx_GetI3CCLKFreq+0x56>
34185fec:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185fee:	481a      	ldr	r0, [pc, #104]	@ (34186058 <RCCEx_GetI3CCLKFreq+0x13c>)
34185ff0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185ff4:	40d8      	lsrs	r0, r3
34185ff6:	bd38      	pop	{r3, r4, r5, pc}
34185ff8:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34185ffc:	f7ff b8ec 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186000:	4b0e      	ldr	r3, [pc, #56]	@ (3418603c <RCCEx_GetI3CCLKFreq+0x120>)
34186002:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186006:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
3418600a:	d0b2      	beq.n	34185f72 <RCCEx_GetI3CCLKFreq+0x56>
3418600c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186010:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186014:	e7d6      	b.n	34185fc4 <RCCEx_GetI3CCLKFreq+0xa8>
34186016:	f7fe fdf7 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
3418601a:	fbb0 f0f4 	udiv	r0, r0, r4
3418601e:	bd38      	pop	{r3, r4, r5, pc}
34186020:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186024:	d1af      	bne.n	34185f86 <RCCEx_GetI3CCLKFreq+0x6a>
34186026:	f7ff f81d 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
3418602a:	fbb0 f0f4 	udiv	r0, r0, r4
3418602e:	bd38      	pop	{r3, r4, r5, pc}
34186030:	f7fe ff5e 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34186034:	fbb0 f0f4 	udiv	r0, r0, r4
34186038:	bd38      	pop	{r3, r4, r5, pc}
3418603a:	bf00      	nop
3418603c:	56028000 	.word	0x56028000
34186040:	0703100c 	.word	0x0703100c
34186044:	0701140c 	.word	0x0701140c
34186048:	0704140c 	.word	0x0704140c
3418604c:	0705100c 	.word	0x0705100c
34186050:	003d0900 	.word	0x003d0900
34186054:	0702100c 	.word	0x0702100c
34186058:	03d09000 	.word	0x03d09000

3418605c <RCCEx_GetSDMMCCLKFreq>:
3418605c:	b538      	push	{r3, r4, r5, lr}
3418605e:	2303      	movs	r3, #3
34186060:	4c33      	ldr	r4, [pc, #204]	@ (34186130 <RCCEx_GetSDMMCCLKFreq+0xd4>)
34186062:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186066:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
3418606a:	4093      	lsls	r3, r2
3418606c:	402b      	ands	r3, r5
3418606e:	4931      	ldr	r1, [pc, #196]	@ (34186134 <RCCEx_GetSDMMCCLKFreq+0xd8>)
34186070:	40d3      	lsrs	r3, r2
34186072:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186076:	4288      	cmp	r0, r1
34186078:	d015      	beq.n	341860a6 <RCCEx_GetSDMMCCLKFreq+0x4a>
3418607a:	d80b      	bhi.n	34186094 <RCCEx_GetSDMMCCLKFreq+0x38>
3418607c:	4b2e      	ldr	r3, [pc, #184]	@ (34186138 <RCCEx_GetSDMMCCLKFreq+0xdc>)
3418607e:	4298      	cmp	r0, r3
34186080:	d026      	beq.n	341860d0 <RCCEx_GetSDMMCCLKFreq+0x74>
34186082:	d822      	bhi.n	341860ca <RCCEx_GetSDMMCCLKFreq+0x6e>
34186084:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186088:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418608c:	4298      	cmp	r0, r3
3418608e:	d015      	beq.n	341860bc <RCCEx_GetSDMMCCLKFreq+0x60>
34186090:	2000      	movs	r0, #0
34186092:	bd38      	pop	{r3, r4, r5, pc}
34186094:	4b29      	ldr	r3, [pc, #164]	@ (3418613c <RCCEx_GetSDMMCCLKFreq+0xe0>)
34186096:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
3418609a:	429a      	cmp	r2, r3
3418609c:	d01c      	beq.n	341860d8 <RCCEx_GetSDMMCCLKFreq+0x7c>
3418609e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
341860a2:	4298      	cmp	r0, r3
341860a4:	d1f4      	bne.n	34186090 <RCCEx_GetSDMMCCLKFreq+0x34>
341860a6:	4b22      	ldr	r3, [pc, #136]	@ (34186130 <RCCEx_GetSDMMCCLKFreq+0xd4>)
341860a8:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341860ac:	f010 0008 	ands.w	r0, r0, #8
341860b0:	d0ef      	beq.n	34186092 <RCCEx_GetSDMMCCLKFreq+0x36>
341860b2:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
341860b6:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
341860ba:	e016      	b.n	341860ea <RCCEx_GetSDMMCCLKFreq+0x8e>
341860bc:	f7fc fd20 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
341860c0:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341860c2:	f3c3 5302 	ubfx	r3, r3, #20, #3
341860c6:	40d8      	lsrs	r0, r3
341860c8:	bd38      	pop	{r3, r4, r5, pc}
341860ca:	4b1d      	ldr	r3, [pc, #116]	@ (34186140 <RCCEx_GetSDMMCCLKFreq+0xe4>)
341860cc:	4298      	cmp	r0, r3
341860ce:	d1df      	bne.n	34186090 <RCCEx_GetSDMMCCLKFreq+0x34>
341860d0:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341860d4:	f7ff b880 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341860d8:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341860dc:	f010 0010 	ands.w	r0, r0, #16
341860e0:	d0d7      	beq.n	34186092 <RCCEx_GetSDMMCCLKFreq+0x36>
341860e2:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
341860e6:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
341860ea:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341860ee:	f3c0 4007 	ubfx	r0, r0, #16, #8
341860f2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341860f6:	f100 0401 	add.w	r4, r0, #1
341860fa:	d013      	beq.n	34186124 <RCCEx_GetSDMMCCLKFreq+0xc8>
341860fc:	d805      	bhi.n	3418610a <RCCEx_GetSDMMCCLKFreq+0xae>
341860fe:	b163      	cbz	r3, 3418611a <RCCEx_GetSDMMCCLKFreq+0xbe>
34186100:	f7fe fe3c 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186104:	fbb0 f0f4 	udiv	r0, r0, r4
34186108:	bd38      	pop	{r3, r4, r5, pc}
3418610a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418610e:	d1bf      	bne.n	34186090 <RCCEx_GetSDMMCCLKFreq+0x34>
34186110:	f7fe ffa8 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34186114:	fbb0 f0f4 	udiv	r0, r0, r4
34186118:	bd38      	pop	{r3, r4, r5, pc}
3418611a:	f7fe fd75 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
3418611e:	fbb0 f0f4 	udiv	r0, r0, r4
34186122:	bd38      	pop	{r3, r4, r5, pc}
34186124:	f7fe fee4 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34186128:	fbb0 f0f4 	udiv	r0, r0, r4
3418612c:	bd38      	pop	{r3, r4, r5, pc}
3418612e:	bf00      	nop
34186130:	56028000 	.word	0x56028000
34186134:	0302001c 	.word	0x0302001c
34186138:	0301001c 	.word	0x0301001c
3418613c:	0303001c 	.word	0x0303001c
34186140:	0301041c 	.word	0x0301041c

34186144 <RCCEx_GetI2CCLKFreq>:
34186144:	2307      	movs	r3, #7
34186146:	4a5f      	ldr	r2, [pc, #380]	@ (341862c4 <RCCEx_GetI2CCLKFreq+0x180>)
34186148:	b510      	push	{r4, lr}
3418614a:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
3418614e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186152:	4093      	lsls	r3, r2
34186154:	4023      	ands	r3, r4
34186156:	495c      	ldr	r1, [pc, #368]	@ (341862c8 <RCCEx_GetI2CCLKFreq+0x184>)
34186158:	40d3      	lsrs	r3, r2
3418615a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418615e:	4288      	cmp	r0, r1
34186160:	d026      	beq.n	341861b0 <RCCEx_GetI2CCLKFreq+0x6c>
34186162:	d814      	bhi.n	3418618e <RCCEx_GetI2CCLKFreq+0x4a>
34186164:	4b59      	ldr	r3, [pc, #356]	@ (341862cc <RCCEx_GetI2CCLKFreq+0x188>)
34186166:	4298      	cmp	r0, r3
34186168:	d06f      	beq.n	3418624a <RCCEx_GetI2CCLKFreq+0x106>
3418616a:	d843      	bhi.n	341861f4 <RCCEx_GetI2CCLKFreq+0xb0>
3418616c:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186170:	4298      	cmp	r0, r3
34186172:	d07a      	beq.n	3418626a <RCCEx_GetI2CCLKFreq+0x126>
34186174:	d864      	bhi.n	34186240 <RCCEx_GetI2CCLKFreq+0xfc>
34186176:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418617a:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
3418617e:	429a      	cmp	r2, r3
34186180:	d073      	beq.n	3418626a <RCCEx_GetI2CCLKFreq+0x126>
34186182:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186186:	4298      	cmp	r0, r3
34186188:	d06f      	beq.n	3418626a <RCCEx_GetI2CCLKFreq+0x126>
3418618a:	2000      	movs	r0, #0
3418618c:	bd10      	pop	{r4, pc}
3418618e:	4b50      	ldr	r3, [pc, #320]	@ (341862d0 <RCCEx_GetI2CCLKFreq+0x18c>)
34186190:	4298      	cmp	r0, r3
34186192:	d063      	beq.n	3418625c <RCCEx_GetI2CCLKFreq+0x118>
34186194:	d817      	bhi.n	341861c6 <RCCEx_GetI2CCLKFreq+0x82>
34186196:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
3418619a:	4298      	cmp	r0, r3
3418619c:	d008      	beq.n	341861b0 <RCCEx_GetI2CCLKFreq+0x6c>
3418619e:	d858      	bhi.n	34186252 <RCCEx_GetI2CCLKFreq+0x10e>
341861a0:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341861a4:	4298      	cmp	r0, r3
341861a6:	d003      	beq.n	341861b0 <RCCEx_GetI2CCLKFreq+0x6c>
341861a8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341861ac:	4298      	cmp	r0, r3
341861ae:	d1ec      	bne.n	3418618a <RCCEx_GetI2CCLKFreq+0x46>
341861b0:	4b44      	ldr	r3, [pc, #272]	@ (341862c4 <RCCEx_GetI2CCLKFreq+0x180>)
341861b2:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341861b6:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
341861ba:	d0e7      	beq.n	3418618c <RCCEx_GetI2CCLKFreq+0x48>
341861bc:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
341861c0:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
341861c4:	e02c      	b.n	34186220 <RCCEx_GetI2CCLKFreq+0xdc>
341861c6:	4b43      	ldr	r3, [pc, #268]	@ (341862d4 <RCCEx_GetI2CCLKFreq+0x190>)
341861c8:	4298      	cmp	r0, r3
341861ca:	d008      	beq.n	341861de <RCCEx_GetI2CCLKFreq+0x9a>
341861cc:	d859      	bhi.n	34186282 <RCCEx_GetI2CCLKFreq+0x13e>
341861ce:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
341861d2:	4298      	cmp	r0, r3
341861d4:	d042      	beq.n	3418625c <RCCEx_GetI2CCLKFreq+0x118>
341861d6:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
341861da:	4298      	cmp	r0, r3
341861dc:	d1d5      	bne.n	3418618a <RCCEx_GetI2CCLKFreq+0x46>
341861de:	4b39      	ldr	r3, [pc, #228]	@ (341862c4 <RCCEx_GetI2CCLKFreq+0x180>)
341861e0:	6858      	ldr	r0, [r3, #4]
341861e2:	f010 0008 	ands.w	r0, r0, #8
341861e6:	d0d1      	beq.n	3418618c <RCCEx_GetI2CCLKFreq+0x48>
341861e8:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341861ea:	483b      	ldr	r0, [pc, #236]	@ (341862d8 <RCCEx_GetI2CCLKFreq+0x194>)
341861ec:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341861f0:	40d8      	lsrs	r0, r3
341861f2:	bd10      	pop	{r4, pc}
341861f4:	4b39      	ldr	r3, [pc, #228]	@ (341862dc <RCCEx_GetI2CCLKFreq+0x198>)
341861f6:	4298      	cmp	r0, r3
341861f8:	d008      	beq.n	3418620c <RCCEx_GetI2CCLKFreq+0xc8>
341861fa:	d849      	bhi.n	34186290 <RCCEx_GetI2CCLKFreq+0x14c>
341861fc:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186200:	4298      	cmp	r0, r3
34186202:	d022      	beq.n	3418624a <RCCEx_GetI2CCLKFreq+0x106>
34186204:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186208:	4298      	cmp	r0, r3
3418620a:	d1be      	bne.n	3418618a <RCCEx_GetI2CCLKFreq+0x46>
3418620c:	4b2d      	ldr	r3, [pc, #180]	@ (341862c4 <RCCEx_GetI2CCLKFreq+0x180>)
3418620e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186212:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34186216:	d0b9      	beq.n	3418618c <RCCEx_GetI2CCLKFreq+0x48>
34186218:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
3418621c:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34186220:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186224:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186228:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418622c:	f100 0401 	add.w	r4, r0, #1
34186230:	d043      	beq.n	341862ba <RCCEx_GetI2CCLKFreq+0x176>
34186232:	d839      	bhi.n	341862a8 <RCCEx_GetI2CCLKFreq+0x164>
34186234:	b39b      	cbz	r3, 3418629e <RCCEx_GetI2CCLKFreq+0x15a>
34186236:	f7fe fda1 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
3418623a:	fbb0 f0f4 	udiv	r0, r0, r4
3418623e:	bd10      	pop	{r4, pc}
34186240:	4b27      	ldr	r3, [pc, #156]	@ (341862e0 <RCCEx_GetI2CCLKFreq+0x19c>)
34186242:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186246:	4298      	cmp	r0, r3
34186248:	d19f      	bne.n	3418618a <RCCEx_GetI2CCLKFreq+0x46>
3418624a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418624e:	f7fe bfc3 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186252:	4b24      	ldr	r3, [pc, #144]	@ (341862e4 <RCCEx_GetI2CCLKFreq+0x1a0>)
34186254:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186258:	4298      	cmp	r0, r3
3418625a:	d196      	bne.n	3418618a <RCCEx_GetI2CCLKFreq+0x46>
3418625c:	4b19      	ldr	r3, [pc, #100]	@ (341862c4 <RCCEx_GetI2CCLKFreq+0x180>)
3418625e:	6858      	ldr	r0, [r3, #4]
34186260:	f010 0004 	ands.w	r0, r0, #4
34186264:	bf18      	it	ne
34186266:	4820      	ldrne	r0, [pc, #128]	@ (341862e8 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186268:	bd10      	pop	{r4, pc}
3418626a:	f7fc fc49 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
3418626e:	4b15      	ldr	r3, [pc, #84]	@ (341862c4 <RCCEx_GetI2CCLKFreq+0x180>)
34186270:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186272:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186274:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186278:	f003 0307 	and.w	r3, r3, #7
3418627c:	40d0      	lsrs	r0, r2
3418627e:	40d8      	lsrs	r0, r3
34186280:	bd10      	pop	{r4, pc}
34186282:	4b1a      	ldr	r3, [pc, #104]	@ (341862ec <RCCEx_GetI2CCLKFreq+0x1a8>)
34186284:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186288:	4298      	cmp	r0, r3
3418628a:	f47f af7e 	bne.w	3418618a <RCCEx_GetI2CCLKFreq+0x46>
3418628e:	e7a6      	b.n	341861de <RCCEx_GetI2CCLKFreq+0x9a>
34186290:	4b17      	ldr	r3, [pc, #92]	@ (341862f0 <RCCEx_GetI2CCLKFreq+0x1ac>)
34186292:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186296:	4298      	cmp	r0, r3
34186298:	f47f af77 	bne.w	3418618a <RCCEx_GetI2CCLKFreq+0x46>
3418629c:	e7b6      	b.n	3418620c <RCCEx_GetI2CCLKFreq+0xc8>
3418629e:	f7fe fcb3 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341862a2:	fbb0 f0f4 	udiv	r0, r0, r4
341862a6:	bd10      	pop	{r4, pc}
341862a8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341862ac:	f47f af6d 	bne.w	3418618a <RCCEx_GetI2CCLKFreq+0x46>
341862b0:	f7fe fed8 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341862b4:	fbb0 f0f4 	udiv	r0, r0, r4
341862b8:	bd10      	pop	{r4, pc}
341862ba:	f7fe fe19 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341862be:	fbb0 f0f4 	udiv	r0, r0, r4
341862c2:	bd10      	pop	{r4, pc}
341862c4:	56028000 	.word	0x56028000
341862c8:	0703000c 	.word	0x0703000c
341862cc:	0701080c 	.word	0x0701080c
341862d0:	0704080c 	.word	0x0704080c
341862d4:	0705040c 	.word	0x0705040c
341862d8:	03d09000 	.word	0x03d09000
341862dc:	0702040c 	.word	0x0702040c
341862e0:	0701000c 	.word	0x0701000c
341862e4:	0704000c 	.word	0x0704000c
341862e8:	003d0900 	.word	0x003d0900
341862ec:	0705080c 	.word	0x0705080c
341862f0:	0702080c 	.word	0x0702080c

341862f4 <RCCEx_GetLPTIMCLKFreq>:
341862f4:	b538      	push	{r3, r4, r5, lr}
341862f6:	2307      	movs	r3, #7
341862f8:	4c73      	ldr	r4, [pc, #460]	@ (341864c8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
341862fa:	f3c0 2204 	ubfx	r2, r0, #8, #5
341862fe:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
34186302:	4093      	lsls	r3, r2
34186304:	402b      	ands	r3, r5
34186306:	4971      	ldr	r1, [pc, #452]	@ (341864cc <RCCEx_GetLPTIMCLKFreq+0x1d8>)
34186308:	40d3      	lsrs	r3, r2
3418630a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418630e:	4288      	cmp	r0, r1
34186310:	d02e      	beq.n	34186370 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186312:	d812      	bhi.n	3418633a <RCCEx_GetLPTIMCLKFreq+0x46>
34186314:	4b6e      	ldr	r3, [pc, #440]	@ (341864d0 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
34186316:	4298      	cmp	r0, r3
34186318:	d076      	beq.n	34186408 <RCCEx_GetLPTIMCLKFreq+0x114>
3418631a:	d846      	bhi.n	341863aa <RCCEx_GetLPTIMCLKFreq+0xb6>
3418631c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186320:	4298      	cmp	r0, r3
34186322:	d17d      	bne.n	34186420 <RCCEx_GetLPTIMCLKFreq+0x12c>
34186324:	f7fc fbec 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186328:	6a62      	ldr	r2, [r4, #36]	@ 0x24
3418632a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418632c:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186330:	40d0      	lsrs	r0, r2
34186332:	f003 0307 	and.w	r3, r3, #7
34186336:	40d8      	lsrs	r0, r3
34186338:	bd38      	pop	{r3, r4, r5, pc}
3418633a:	4b66      	ldr	r3, [pc, #408]	@ (341864d4 <RCCEx_GetLPTIMCLKFreq+0x1e0>)
3418633c:	4298      	cmp	r0, r3
3418633e:	f000 809a 	beq.w	34186476 <RCCEx_GetLPTIMCLKFreq+0x182>
34186342:	d846      	bhi.n	341863d2 <RCCEx_GetLPTIMCLKFreq+0xde>
34186344:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186348:	4298      	cmp	r0, r3
3418634a:	f000 808e 	beq.w	3418646a <RCCEx_GetLPTIMCLKFreq+0x176>
3418634e:	f200 8081 	bhi.w	34186454 <RCCEx_GetLPTIMCLKFreq+0x160>
34186352:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186356:	4298      	cmp	r0, r3
34186358:	f000 8087 	beq.w	3418646a <RCCEx_GetLPTIMCLKFreq+0x176>
3418635c:	f200 809c 	bhi.w	34186498 <RCCEx_GetLPTIMCLKFreq+0x1a4>
34186360:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186364:	4298      	cmp	r0, r3
34186366:	d003      	beq.n	34186370 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186368:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418636c:	4298      	cmp	r0, r3
3418636e:	d13f      	bne.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186370:	4b55      	ldr	r3, [pc, #340]	@ (341864c8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186372:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186376:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
3418637a:	d0dd      	beq.n	34186338 <RCCEx_GetLPTIMCLKFreq+0x44>
3418637c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186380:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186384:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186388:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418638c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186390:	f100 0401 	add.w	r4, r0, #1
34186394:	f000 8092 	beq.w	341864bc <RCCEx_GetLPTIMCLKFreq+0x1c8>
34186398:	d876      	bhi.n	34186488 <RCCEx_GetLPTIMCLKFreq+0x194>
3418639a:	2b00      	cmp	r3, #0
3418639c:	f000 8089 	beq.w	341864b2 <RCCEx_GetLPTIMCLKFreq+0x1be>
341863a0:	f7fe fcec 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
341863a4:	fbb0 f0f4 	udiv	r0, r0, r4
341863a8:	bd38      	pop	{r3, r4, r5, pc}
341863aa:	4b4b      	ldr	r3, [pc, #300]	@ (341864d8 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
341863ac:	4298      	cmp	r0, r3
341863ae:	d00c      	beq.n	341863ca <RCCEx_GetLPTIMCLKFreq+0xd6>
341863b0:	d920      	bls.n	341863f4 <RCCEx_GetLPTIMCLKFreq+0x100>
341863b2:	4b4a      	ldr	r3, [pc, #296]	@ (341864dc <RCCEx_GetLPTIMCLKFreq+0x1e8>)
341863b4:	4298      	cmp	r0, r3
341863b6:	d0db      	beq.n	34186370 <RCCEx_GetLPTIMCLKFreq+0x7c>
341863b8:	d872      	bhi.n	341864a0 <RCCEx_GetLPTIMCLKFreq+0x1ac>
341863ba:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341863be:	4298      	cmp	r0, r3
341863c0:	d003      	beq.n	341863ca <RCCEx_GetLPTIMCLKFreq+0xd6>
341863c2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341863c6:	4298      	cmp	r0, r3
341863c8:	d112      	bne.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
341863ca:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341863ce:	f7fe bf03 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341863d2:	4b43      	ldr	r3, [pc, #268]	@ (341864e0 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
341863d4:	4298      	cmp	r0, r3
341863d6:	d035      	beq.n	34186444 <RCCEx_GetLPTIMCLKFreq+0x150>
341863d8:	d82b      	bhi.n	34186432 <RCCEx_GetLPTIMCLKFreq+0x13e>
341863da:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341863de:	4298      	cmp	r0, r3
341863e0:	d049      	beq.n	34186476 <RCCEx_GetLPTIMCLKFreq+0x182>
341863e2:	d862      	bhi.n	341864aa <RCCEx_GetLPTIMCLKFreq+0x1b6>
341863e4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341863e8:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341863ec:	4298      	cmp	r0, r3
341863ee:	d042      	beq.n	34186476 <RCCEx_GetLPTIMCLKFreq+0x182>
341863f0:	2000      	movs	r0, #0
341863f2:	bd38      	pop	{r3, r4, r5, pc}
341863f4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341863f8:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341863fc:	429a      	cmp	r2, r3
341863fe:	d0e4      	beq.n	341863ca <RCCEx_GetLPTIMCLKFreq+0xd6>
34186400:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186404:	4298      	cmp	r0, r3
34186406:	d1f3      	bne.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186408:	f7fc fb7a 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
3418640c:	4b2e      	ldr	r3, [pc, #184]	@ (341864c8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
3418640e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186410:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186412:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186416:	f3c3 3302 	ubfx	r3, r3, #12, #3
3418641a:	40d0      	lsrs	r0, r2
3418641c:	40d8      	lsrs	r0, r3
3418641e:	bd38      	pop	{r3, r4, r5, pc}
34186420:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186424:	4298      	cmp	r0, r3
34186426:	d0ef      	beq.n	34186408 <RCCEx_GetLPTIMCLKFreq+0x114>
34186428:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418642c:	4298      	cmp	r0, r3
3418642e:	d0eb      	beq.n	34186408 <RCCEx_GetLPTIMCLKFreq+0x114>
34186430:	e7de      	b.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186432:	4b2c      	ldr	r3, [pc, #176]	@ (341864e4 <RCCEx_GetLPTIMCLKFreq+0x1f0>)
34186434:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186438:	429a      	cmp	r2, r3
3418643a:	d003      	beq.n	34186444 <RCCEx_GetLPTIMCLKFreq+0x150>
3418643c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186440:	4298      	cmp	r0, r3
34186442:	d1d5      	bne.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186444:	f7fc fb5c 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186448:	4b1f      	ldr	r3, [pc, #124]	@ (341864c8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
3418644a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418644c:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186450:	40d8      	lsrs	r0, r3
34186452:	bd38      	pop	{r3, r4, r5, pc}
34186454:	4b24      	ldr	r3, [pc, #144]	@ (341864e8 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
34186456:	4298      	cmp	r0, r3
34186458:	d007      	beq.n	3418646a <RCCEx_GetLPTIMCLKFreq+0x176>
3418645a:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
3418645e:	4298      	cmp	r0, r3
34186460:	d009      	beq.n	34186476 <RCCEx_GetLPTIMCLKFreq+0x182>
34186462:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186466:	4298      	cmp	r0, r3
34186468:	d1c2      	bne.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418646a:	4b17      	ldr	r3, [pc, #92]	@ (341864c8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
3418646c:	6858      	ldr	r0, [r3, #4]
3418646e:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186472:	03c0      	lsls	r0, r0, #15
34186474:	bd38      	pop	{r3, r4, r5, pc}
34186476:	4b14      	ldr	r3, [pc, #80]	@ (341864c8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186478:	685b      	ldr	r3, [r3, #4]
3418647a:	f013 0f01 	tst.w	r3, #1
3418647e:	bf14      	ite	ne
34186480:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186484:	2000      	moveq	r0, #0
34186486:	bd38      	pop	{r3, r4, r5, pc}
34186488:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418648c:	d1b0      	bne.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418648e:	f7fe fde9 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34186492:	fbb0 f0f4 	udiv	r0, r0, r4
34186496:	bd38      	pop	{r3, r4, r5, pc}
34186498:	4b14      	ldr	r3, [pc, #80]	@ (341864ec <RCCEx_GetLPTIMCLKFreq+0x1f8>)
3418649a:	4298      	cmp	r0, r3
3418649c:	d0e5      	beq.n	3418646a <RCCEx_GetLPTIMCLKFreq+0x176>
3418649e:	e7a7      	b.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
341864a0:	4b13      	ldr	r3, [pc, #76]	@ (341864f0 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
341864a2:	4298      	cmp	r0, r3
341864a4:	f43f af64 	beq.w	34186370 <RCCEx_GetLPTIMCLKFreq+0x7c>
341864a8:	e7a2      	b.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
341864aa:	4b12      	ldr	r3, [pc, #72]	@ (341864f4 <RCCEx_GetLPTIMCLKFreq+0x200>)
341864ac:	4298      	cmp	r0, r3
341864ae:	d0c9      	beq.n	34186444 <RCCEx_GetLPTIMCLKFreq+0x150>
341864b0:	e79e      	b.n	341863f0 <RCCEx_GetLPTIMCLKFreq+0xfc>
341864b2:	f7fe fba9 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341864b6:	fbb0 f0f4 	udiv	r0, r0, r4
341864ba:	bd38      	pop	{r3, r4, r5, pc}
341864bc:	f7fe fd18 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341864c0:	fbb0 f0f4 	udiv	r0, r0, r4
341864c4:	bd38      	pop	{r3, r4, r5, pc}
341864c6:	bf00      	nop
341864c8:	56028000 	.word	0x56028000
341864cc:	0702102c 	.word	0x0702102c
341864d0:	0700142c 	.word	0x0700142c
341864d4:	07040c2c 	.word	0x07040c2c
341864d8:	0701102c 	.word	0x0701102c
341864dc:	0702082c 	.word	0x0702082c
341864e0:	07050c2c 	.word	0x07050c2c
341864e4:	0705102c 	.word	0x0705102c
341864e8:	0703182c 	.word	0x0703182c
341864ec:	07030c2c 	.word	0x07030c2c
341864f0:	07020c2c 	.word	0x07020c2c
341864f4:	0705082c 	.word	0x0705082c

341864f8 <HAL_RCCEx_GetPeriphCLKFreq>:
341864f8:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
341864fc:	430b      	orrs	r3, r1
341864fe:	f000 840d 	beq.w	34186d1c <HAL_RCCEx_GetPeriphCLKFreq+0x824>
34186502:	4bc2      	ldr	r3, [pc, #776]	@ (3418680c <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
34186504:	4298      	cmp	r0, r3
34186506:	f171 0300 	sbcs.w	r3, r1, #0
3418650a:	d333      	bcc.n	34186574 <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
3418650c:	2300      	movs	r3, #0
3418650e:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
34186512:	4291      	cmp	r1, r2
34186514:	bf08      	it	eq
34186516:	4298      	cmpeq	r0, r3
34186518:	f000 8357 	beq.w	34186bca <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
3418651c:	4283      	cmp	r3, r0
3418651e:	418a      	sbcs	r2, r1
34186520:	d374      	bcc.n	3418660c <HAL_RCCEx_GetPeriphCLKFreq+0x114>
34186522:	2210      	movs	r2, #16
34186524:	4291      	cmp	r1, r2
34186526:	bf08      	it	eq
34186528:	4298      	cmpeq	r0, r3
3418652a:	f000 83f4 	beq.w	34186d16 <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
3418652e:	4283      	cmp	r3, r0
34186530:	418a      	sbcs	r2, r1
34186532:	f080 80d2 	bcs.w	341866da <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
34186536:	f44f 7200 	mov.w	r2, #512	@ 0x200
3418653a:	4291      	cmp	r1, r2
3418653c:	bf08      	it	eq
3418653e:	4298      	cmpeq	r0, r3
34186540:	f000 83f7 	beq.w	34186d32 <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
34186544:	4283      	cmp	r3, r0
34186546:	418a      	sbcs	r2, r1
34186548:	f0c0 81b6 	bcc.w	341868b8 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
3418654c:	2940      	cmp	r1, #64	@ 0x40
3418654e:	bf08      	it	eq
34186550:	4298      	cmpeq	r0, r3
34186552:	f000 814d 	beq.w	341867f0 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
34186556:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
3418655a:	bf08      	it	eq
3418655c:	4298      	cmpeq	r0, r3
3418655e:	f000 8376 	beq.w	34186c4e <HAL_RCCEx_GetPeriphCLKFreq+0x756>
34186562:	2300      	movs	r3, #0
34186564:	2920      	cmp	r1, #32
34186566:	bf08      	it	eq
34186568:	4298      	cmpeq	r0, r3
3418656a:	f040 83e9 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418656e:	48a8      	ldr	r0, [pc, #672]	@ (34186810 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186570:	f7ff baa8 	b.w	34185ac4 <RCCEx_GetSPICLKFreq>
34186574:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
34186578:	430b      	orrs	r3, r1
3418657a:	f000 8399 	beq.w	34186cb0 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
3418657e:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
34186582:	f171 0300 	sbcs.w	r3, r1, #0
34186586:	b510      	push	{r4, lr}
34186588:	d26b      	bcs.n	34186662 <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
3418658a:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
3418658e:	430b      	orrs	r3, r1
34186590:	f000 8391 	beq.w	34186cb6 <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
34186594:	f240 2301 	movw	r3, #513	@ 0x201
34186598:	4298      	cmp	r0, r3
3418659a:	f171 0300 	sbcs.w	r3, r1, #0
3418659e:	f0c0 808a 	bcc.w	341866b6 <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
341865a2:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
341865a6:	430b      	orrs	r3, r1
341865a8:	f000 8349 	beq.w	34186c3e <HAL_RCCEx_GetPeriphCLKFreq+0x746>
341865ac:	f242 0301 	movw	r3, #8193	@ 0x2001
341865b0:	4298      	cmp	r0, r3
341865b2:	f171 0300 	sbcs.w	r3, r1, #0
341865b6:	f080 815d 	bcs.w	34186874 <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
341865ba:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
341865be:	430b      	orrs	r3, r1
341865c0:	f000 8144 	beq.w	3418684c <HAL_RCCEx_GetPeriphCLKFreq+0x354>
341865c4:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
341865c8:	430b      	orrs	r3, r1
341865ca:	f000 8333 	beq.w	34186c34 <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
341865ce:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
341865d2:	4308      	orrs	r0, r1
341865d4:	bf18      	it	ne
341865d6:	2000      	movne	r0, #0
341865d8:	d117      	bne.n	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341865da:	4c8e      	ldr	r4, [pc, #568]	@ (34186814 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
341865dc:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
341865e0:	f003 0303 	and.w	r3, r3, #3
341865e4:	2b02      	cmp	r3, #2
341865e6:	f000 84ba 	beq.w	34186f5e <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
341865ea:	2b03      	cmp	r3, #3
341865ec:	f000 8496 	beq.w	34186f1c <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
341865f0:	2b01      	cmp	r3, #1
341865f2:	f000 80d9 	beq.w	341867a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341865f6:	f7fc fa83 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
341865fa:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341865fc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341865fe:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186602:	40d0      	lsrs	r0, r2
34186604:	f003 0307 	and.w	r3, r3, #7
34186608:	40d8      	lsrs	r0, r3
3418660a:	bd10      	pop	{r4, pc}
3418660c:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
34186610:	4291      	cmp	r1, r2
34186612:	bf08      	it	eq
34186614:	4298      	cmpeq	r0, r3
34186616:	f000 836b 	beq.w	34186cf0 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
3418661a:	4283      	cmp	r3, r0
3418661c:	418a      	sbcs	r2, r1
3418661e:	d379      	bcc.n	34186714 <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
34186620:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
34186624:	4291      	cmp	r1, r2
34186626:	bf08      	it	eq
34186628:	4298      	cmpeq	r0, r3
3418662a:	f000 830d 	beq.w	34186c48 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
3418662e:	4283      	cmp	r3, r0
34186630:	418a      	sbcs	r2, r1
34186632:	f0c0 815d 	bcc.w	341868f0 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
34186636:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
3418663a:	bf08      	it	eq
3418663c:	4298      	cmpeq	r0, r3
3418663e:	f000 80da 	beq.w	341867f6 <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
34186642:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
34186646:	bf08      	it	eq
34186648:	4298      	cmpeq	r0, r3
3418664a:	f000 836a 	beq.w	34186d22 <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
3418664e:	2300      	movs	r3, #0
34186650:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
34186654:	bf08      	it	eq
34186656:	4298      	cmpeq	r0, r3
34186658:	f040 8372 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418665c:	486e      	ldr	r0, [pc, #440]	@ (34186818 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
3418665e:	f7fe bfc5 	b.w	341855ec <RCCEx_GetUSARTCLKFreq>
34186662:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
34186666:	430b      	orrs	r3, r1
34186668:	f000 8301 	beq.w	34186c6e <HAL_RCCEx_GetPeriphCLKFreq+0x776>
3418666c:	4b6b      	ldr	r3, [pc, #428]	@ (3418681c <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
3418666e:	4298      	cmp	r0, r3
34186670:	f171 0300 	sbcs.w	r3, r1, #0
34186674:	d26e      	bcs.n	34186754 <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
34186676:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
3418667a:	430b      	orrs	r3, r1
3418667c:	f000 82a0 	beq.w	34186bc0 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
34186680:	4b67      	ldr	r3, [pc, #412]	@ (34186820 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
34186682:	4298      	cmp	r0, r3
34186684:	f171 0300 	sbcs.w	r3, r1, #0
34186688:	f080 8105 	bcs.w	34186896 <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
3418668c:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
34186690:	430b      	orrs	r3, r1
34186692:	f000 80b3 	beq.w	341867fc <HAL_RCCEx_GetPeriphCLKFreq+0x304>
34186696:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
3418669a:	430b      	orrs	r3, r1
3418669c:	f000 825f 	beq.w	34186b5e <HAL_RCCEx_GetPeriphCLKFreq+0x666>
341866a0:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
341866a4:	4308      	orrs	r0, r1
341866a6:	bf18      	it	ne
341866a8:	2000      	movne	r0, #0
341866aa:	d1ae      	bne.n	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341866ac:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341866b0:	485c      	ldr	r0, [pc, #368]	@ (34186824 <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
341866b2:	f7ff bc33 	b.w	34185f1c <RCCEx_GetI3CCLKFreq>
341866b6:	1e43      	subs	r3, r0, #1
341866b8:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
341866bc:	2b20      	cmp	r3, #32
341866be:	f172 0200 	sbcs.w	r2, r2, #0
341866c2:	f080 8630 	bcs.w	34187326 <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
341866c6:	3801      	subs	r0, #1
341866c8:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
341866cc:	2b20      	cmp	r3, #32
341866ce:	f171 0100 	sbcs.w	r1, r1, #0
341866d2:	f0c0 811c 	bcc.w	3418690e <HAL_RCCEx_GetPeriphCLKFreq+0x416>
341866d6:	2000      	movs	r0, #0
341866d8:	bd10      	pop	{r4, pc}
341866da:	2202      	movs	r2, #2
341866dc:	4291      	cmp	r1, r2
341866de:	bf08      	it	eq
341866e0:	4298      	cmpeq	r0, r3
341866e2:	f000 82a4 	beq.w	34186c2e <HAL_RCCEx_GetPeriphCLKFreq+0x736>
341866e6:	4283      	cmp	r3, r0
341866e8:	418a      	sbcs	r2, r1
341866ea:	f0c0 80f4 	bcc.w	341868d6 <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
341866ee:	4299      	cmp	r1, r3
341866f0:	bf08      	it	eq
341866f2:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
341866f6:	f000 8086 	beq.w	34186806 <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
341866fa:	2901      	cmp	r1, #1
341866fc:	bf08      	it	eq
341866fe:	4298      	cmpeq	r0, r3
34186700:	f000 82b0 	beq.w	34186c64 <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
34186704:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
34186708:	4308      	orrs	r0, r1
3418670a:	f040 8319 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418670e:	4846      	ldr	r0, [pc, #280]	@ (34186828 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
34186710:	f7ff bca4 	b.w	3418605c <RCCEx_GetSDMMCCLKFreq>
34186714:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
34186718:	4291      	cmp	r1, r2
3418671a:	bf08      	it	eq
3418671c:	4298      	cmpeq	r0, r3
3418671e:	f000 82f7 	beq.w	34186d10 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
34186722:	4283      	cmp	r3, r0
34186724:	418a      	sbcs	r2, r1
34186726:	d354      	bcc.n	341867d2 <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
34186728:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
3418672c:	bf08      	it	eq
3418672e:	4298      	cmpeq	r0, r3
34186730:	d00d      	beq.n	3418674e <HAL_RCCEx_GetPeriphCLKFreq+0x256>
34186732:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
34186736:	bf08      	it	eq
34186738:	4298      	cmpeq	r0, r3
3418673a:	f040 8301 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418673e:	4a35      	ldr	r2, [pc, #212]	@ (34186814 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186740:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34186744:	f3c3 6300 	ubfx	r3, r3, #24, #1
34186748:	2b00      	cmp	r3, #0
3418674a:	f040 82d7 	bne.w	34186cfc <HAL_RCCEx_GetPeriphCLKFreq+0x804>
3418674e:	4837      	ldr	r0, [pc, #220]	@ (3418682c <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
34186750:	f7fe bed0 	b.w	341854f4 <RCCEx_GetOTGPHYCLKFreq>
34186754:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
34186758:	430b      	orrs	r3, r1
3418675a:	f000 823c 	beq.w	34186bd6 <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
3418675e:	4b34      	ldr	r3, [pc, #208]	@ (34186830 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
34186760:	4298      	cmp	r0, r3
34186762:	f171 0300 	sbcs.w	r3, r1, #0
34186766:	d223      	bcs.n	341867b0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
34186768:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
3418676c:	430b      	orrs	r3, r1
3418676e:	f000 81fb 	beq.w	34186b68 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
34186772:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
34186776:	4308      	orrs	r0, r1
34186778:	bf18      	it	ne
3418677a:	2000      	movne	r0, #0
3418677c:	f47f af45 	bne.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186780:	4c24      	ldr	r4, [pc, #144]	@ (34186814 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186782:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34186786:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
3418678a:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
3418678e:	f000 8579 	beq.w	34187284 <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
34186792:	f200 82fd 	bhi.w	34186d90 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
34186796:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
3418679a:	f000 8539 	beq.w	34187210 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
3418679e:	f200 84be 	bhi.w	3418711e <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
341867a2:	2b00      	cmp	r3, #0
341867a4:	f000 857b 	beq.w	3418729e <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
341867a8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341867ac:	f7fe bd14 	b.w	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341867b0:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
341867b4:	430b      	orrs	r3, r1
341867b6:	f000 8223 	beq.w	34186c00 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
341867ba:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
341867be:	4308      	orrs	r0, r1
341867c0:	bf18      	it	ne
341867c2:	2000      	movne	r0, #0
341867c4:	f47f af21 	bne.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341867c8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341867cc:	4819      	ldr	r0, [pc, #100]	@ (34186834 <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
341867ce:	f7ff bae5 	b.w	34185d9c <RCCEx_GetSAICLKFreq>
341867d2:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
341867d6:	bf08      	it	eq
341867d8:	4298      	cmpeq	r0, r3
341867da:	f000 81f9 	beq.w	34186bd0 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
341867de:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
341867e2:	bf08      	it	eq
341867e4:	4298      	cmpeq	r0, r3
341867e6:	f040 82ab 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341867ea:	4813      	ldr	r0, [pc, #76]	@ (34186838 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
341867ec:	f7fe bdf8 	b.w	341853e0 <RCCEx_GetXSPICLKFreq>
341867f0:	4812      	ldr	r0, [pc, #72]	@ (3418683c <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
341867f2:	f7ff b967 	b.w	34185ac4 <RCCEx_GetSPICLKFreq>
341867f6:	4812      	ldr	r0, [pc, #72]	@ (34186840 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
341867f8:	f7ff b82c 	b.w	34185854 <RCCEx_GetUARTCLKFreq>
341867fc:	4811      	ldr	r0, [pc, #68]	@ (34186844 <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
341867fe:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186802:	f7ff bd77 	b.w	341862f4 <RCCEx_GetLPTIMCLKFreq>
34186806:	4810      	ldr	r0, [pc, #64]	@ (34186848 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
34186808:	f7ff bc28 	b.w	3418605c <RCCEx_GetSDMMCCLKFreq>
3418680c:	20000001 	.word	0x20000001
34186810:	07001420 	.word	0x07001420
34186814:	56028000 	.word	0x56028000
34186818:	07001430 	.word	0x07001430
3418681c:	00800001 	.word	0x00800001
34186820:	00100001 	.word	0x00100001
34186824:	0700140c 	.word	0x0700140c
34186828:	0300001c 	.word	0x0300001c
3418682c:	03001414 	.word	0x03001414
34186830:	04000001 	.word	0x04000001
34186834:	07001418 	.word	0x07001418
34186838:	03000814 	.word	0x03000814
3418683c:	07001820 	.word	0x07001820
34186840:	07001830 	.word	0x07001830
34186844:	0700082c 	.word	0x0700082c
34186848:	0300041c 	.word	0x0300041c
3418684c:	4bd3      	ldr	r3, [pc, #844]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418684e:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
34186852:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34186856:	2b20      	cmp	r3, #32
34186858:	f000 83be 	beq.w	34186fd8 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
3418685c:	f200 82bf 	bhi.w	34186dde <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
34186860:	2b00      	cmp	r3, #0
34186862:	d1a1      	bne.n	341867a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186864:	f7fc f94c 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186868:	4bcc      	ldr	r3, [pc, #816]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418686a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418686c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186870:	40d8      	lsrs	r0, r3
34186872:	bd10      	pop	{r4, pc}
34186874:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
34186878:	430b      	orrs	r3, r1
3418687a:	f000 81eb 	beq.w	34186c54 <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
3418687e:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
34186882:	4308      	orrs	r0, r1
34186884:	bf18      	it	ne
34186886:	2000      	movne	r0, #0
34186888:	f47f aebf 	bne.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418688c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186890:	48c3      	ldr	r0, [pc, #780]	@ (34186ba0 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
34186892:	f7ff bc57 	b.w	34186144 <RCCEx_GetI2CCLKFreq>
34186896:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
3418689a:	430b      	orrs	r3, r1
3418689c:	f000 8244 	beq.w	34186d28 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
341868a0:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
341868a4:	4308      	orrs	r0, r1
341868a6:	bf18      	it	ne
341868a8:	2000      	movne	r0, #0
341868aa:	f47f aeae 	bne.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341868ae:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868b2:	48bc      	ldr	r0, [pc, #752]	@ (34186ba4 <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
341868b4:	f7ff bd1e 	b.w	341862f4 <RCCEx_GetLPTIMCLKFreq>
341868b8:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
341868bc:	bf08      	it	eq
341868be:	4298      	cmpeq	r0, r3
341868c0:	f000 81cd 	beq.w	34186c5e <HAL_RCCEx_GetPeriphCLKFreq+0x766>
341868c4:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
341868c8:	bf08      	it	eq
341868ca:	4298      	cmpeq	r0, r3
341868cc:	f040 8238 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341868d0:	48b5      	ldr	r0, [pc, #724]	@ (34186ba8 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
341868d2:	f7fe bfbf 	b.w	34185854 <RCCEx_GetUARTCLKFreq>
341868d6:	2904      	cmp	r1, #4
341868d8:	bf08      	it	eq
341868da:	4298      	cmpeq	r0, r3
341868dc:	f000 81c4 	beq.w	34186c68 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
341868e0:	2908      	cmp	r1, #8
341868e2:	bf08      	it	eq
341868e4:	4298      	cmpeq	r0, r3
341868e6:	f040 822b 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341868ea:	48b0      	ldr	r0, [pc, #704]	@ (34186bac <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
341868ec:	f7ff b8ea 	b.w	34185ac4 <RCCEx_GetSPICLKFreq>
341868f0:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
341868f4:	bf08      	it	eq
341868f6:	4298      	cmpeq	r0, r3
341868f8:	f000 821e 	beq.w	34186d38 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
341868fc:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
34186900:	bf08      	it	eq
34186902:	4298      	cmpeq	r0, r3
34186904:	f040 821c 	bne.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186908:	48a9      	ldr	r0, [pc, #676]	@ (34186bb0 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
3418690a:	f7fe bdf3 	b.w	341854f4 <RCCEx_GetOTGPHYCLKFreq>
3418690e:	2b1f      	cmp	r3, #31
34186910:	f63f aee1 	bhi.w	341866d6 <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
34186914:	a201      	add	r2, pc, #4	@ (adr r2, 3418691c <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
34186916:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
3418691a:	bf00      	nop
3418691c:	34186b25 	.word	0x34186b25
34186920:	34186a37 	.word	0x34186a37
34186924:	341866d7 	.word	0x341866d7
34186928:	341867a9 	.word	0x341867a9
3418692c:	341866d7 	.word	0x341866d7
34186930:	341866d7 	.word	0x341866d7
34186934:	341866d7 	.word	0x341866d7
34186938:	341869f9 	.word	0x341869f9
3418693c:	341866d7 	.word	0x341866d7
34186940:	341866d7 	.word	0x341866d7
34186944:	341866d7 	.word	0x341866d7
34186948:	341866d7 	.word	0x341866d7
3418694c:	341866d7 	.word	0x341866d7
34186950:	341866d7 	.word	0x341866d7
34186954:	341866d7 	.word	0x341866d7
34186958:	341869c7 	.word	0x341869c7
3418695c:	341866d7 	.word	0x341866d7
34186960:	341866d7 	.word	0x341866d7
34186964:	341866d7 	.word	0x341866d7
34186968:	341866d7 	.word	0x341866d7
3418696c:	341866d7 	.word	0x341866d7
34186970:	341866d7 	.word	0x341866d7
34186974:	341866d7 	.word	0x341866d7
34186978:	341866d7 	.word	0x341866d7
3418697c:	341866d7 	.word	0x341866d7
34186980:	341866d7 	.word	0x341866d7
34186984:	341866d7 	.word	0x341866d7
34186988:	341866d7 	.word	0x341866d7
3418698c:	341866d7 	.word	0x341866d7
34186990:	341866d7 	.word	0x341866d7
34186994:	341866d7 	.word	0x341866d7
34186998:	3418699d 	.word	0x3418699d
3418699c:	4c7f      	ldr	r4, [pc, #508]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418699e:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341869a2:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
341869a6:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
341869aa:	f000 8334 	beq.w	34187016 <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
341869ae:	f200 8247 	bhi.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
341869b2:	2b00      	cmp	r3, #0
341869b4:	f47f aef8 	bne.w	341867a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341869b8:	f7fc f8a2 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
341869bc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341869be:	f3c3 5302 	ubfx	r3, r3, #20, #3
341869c2:	40d8      	lsrs	r0, r3
341869c4:	bd10      	pop	{r4, pc}
341869c6:	4c75      	ldr	r4, [pc, #468]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341869c8:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
341869cc:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341869d0:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341869d4:	f000 833d 	beq.w	34187052 <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
341869d8:	f200 823d 	bhi.w	34186e56 <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
341869dc:	2b00      	cmp	r3, #0
341869de:	f47f aee3 	bne.w	341867a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341869e2:	f7fc f88d 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
341869e6:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341869e8:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341869ea:	f3c2 5202 	ubfx	r2, r2, #20, #3
341869ee:	40d0      	lsrs	r0, r2
341869f0:	f3c3 4302 	ubfx	r3, r3, #16, #3
341869f4:	40d8      	lsrs	r0, r3
341869f6:	bd10      	pop	{r4, pc}
341869f8:	4a68      	ldr	r2, [pc, #416]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341869fa:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
341869fe:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
34186a02:	f43f ae02 	beq.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186a06:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
34186a0a:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
34186a0e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34186a12:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34186a16:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34186a1a:	f103 0401 	add.w	r4, r3, #1
34186a1e:	f000 8465 	beq.w	341872ec <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
34186a22:	f200 8352 	bhi.w	341870ca <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
34186a26:	2a00      	cmp	r2, #0
34186a28:	f000 844d 	beq.w	341872c6 <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
34186a2c:	f7fe f9a6 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186a30:	fbb0 f0f4 	udiv	r0, r0, r4
34186a34:	bd10      	pop	{r4, pc}
34186a36:	4b59      	ldr	r3, [pc, #356]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a38:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34186a3c:	f003 0307 	and.w	r3, r3, #7
34186a40:	3b01      	subs	r3, #1
34186a42:	2b06      	cmp	r3, #6
34186a44:	f200 85c3 	bhi.w	341875ce <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
34186a48:	a201      	add	r2, pc, #4	@ (adr r2, 34186a50 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
34186a4a:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34186a4e:	bf00      	nop
34186a50:	341867a9 	.word	0x341867a9
34186a54:	34186a99 	.word	0x34186a99
34186a58:	34186ad7 	.word	0x34186ad7
34186a5c:	34186a89 	.word	0x34186a89
34186a60:	34186a71 	.word	0x34186a71
34186a64:	34186a6d 	.word	0x34186a6d
34186a68:	34186b15 	.word	0x34186b15
34186a6c:	4851      	ldr	r0, [pc, #324]	@ (34186bb4 <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
34186a6e:	bd10      	pop	{r4, pc}
34186a70:	4a4a      	ldr	r2, [pc, #296]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a72:	6853      	ldr	r3, [r2, #4]
34186a74:	f013 0308 	ands.w	r3, r3, #8
34186a78:	f000 845d 	beq.w	34187336 <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
34186a7c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186a7e:	484e      	ldr	r0, [pc, #312]	@ (34186bb8 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
34186a80:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186a84:	40d8      	lsrs	r0, r3
34186a86:	bd10      	pop	{r4, pc}
34186a88:	4b44      	ldr	r3, [pc, #272]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a8a:	685b      	ldr	r3, [r3, #4]
34186a8c:	f013 0304 	ands.w	r3, r3, #4
34186a90:	f040 8457 	bne.w	34187342 <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
34186a94:	4618      	mov	r0, r3
34186a96:	bd10      	pop	{r4, pc}
34186a98:	4a40      	ldr	r2, [pc, #256]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a9a:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186a9e:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34186aa2:	f000 843c 	beq.w	3418731e <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
34186aa6:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
34186aaa:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
34186aae:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186ab2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186ab6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186aba:	f100 0401 	add.w	r4, r0, #1
34186abe:	f000 855c 	beq.w	3418757a <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
34186ac2:	f200 8513 	bhi.w	341874ec <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
34186ac6:	2b00      	cmp	r3, #0
34186ac8:	f000 855c 	beq.w	34187584 <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
34186acc:	f7fe f956 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186ad0:	fbb0 f0f4 	udiv	r0, r0, r4
34186ad4:	bd10      	pop	{r4, pc}
34186ad6:	4a31      	ldr	r2, [pc, #196]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186ad8:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186adc:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34186ae0:	f000 841f 	beq.w	34187322 <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
34186ae4:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
34186ae8:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
34186aec:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186af0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186af4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186af8:	f100 0401 	add.w	r4, r0, #1
34186afc:	f000 8521 	beq.w	34187542 <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34186b00:	f200 8504 	bhi.w	3418750c <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
34186b04:	2b00      	cmp	r3, #0
34186b06:	f000 8551 	beq.w	341875ac <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
34186b0a:	f7fe f937 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186b0e:	fbb0 f0f4 	udiv	r0, r0, r4
34186b12:	bd10      	pop	{r4, pc}
34186b14:	f7fb fff4 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186b18:	4b20      	ldr	r3, [pc, #128]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b1a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186b1c:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186b20:	40d8      	lsrs	r0, r3
34186b22:	bd10      	pop	{r4, pc}
34186b24:	4c1d      	ldr	r4, [pc, #116]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b26:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34186b2a:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34186b2e:	2b40      	cmp	r3, #64	@ 0x40
34186b30:	f000 8367 	beq.w	34187202 <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
34186b34:	f200 8118 	bhi.w	34186d68 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
34186b38:	2b20      	cmp	r3, #32
34186b3a:	f000 83b7 	beq.w	341872ac <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
34186b3e:	f200 82cd 	bhi.w	341870dc <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
34186b42:	2b00      	cmp	r3, #0
34186b44:	f000 838b 	beq.w	3418725e <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
34186b48:	f7fe fb46 	bl	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186b4c:	4b13      	ldr	r3, [pc, #76]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b4e:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34186b52:	f3c3 2307 	ubfx	r3, r3, #8, #8
34186b56:	3301      	adds	r3, #1
34186b58:	fbb0 f0f3 	udiv	r0, r0, r3
34186b5c:	bd10      	pop	{r4, pc}
34186b5e:	4817      	ldr	r0, [pc, #92]	@ (34186bbc <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
34186b60:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186b64:	f7ff bbc6 	b.w	341862f4 <RCCEx_GetLPTIMCLKFreq>
34186b68:	4b0c      	ldr	r3, [pc, #48]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b6a:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
34186b6e:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
34186b72:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34186b76:	f000 8210 	beq.w	34186f9a <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
34186b7a:	f200 8120 	bhi.w	34186dbe <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
34186b7e:	2b00      	cmp	r3, #0
34186b80:	f47f ae12 	bne.w	341867a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186b84:	f7fb ffbc 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186b88:	4b04      	ldr	r3, [pc, #16]	@ (34186b9c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b8a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186b8c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186b8e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186b92:	f3c3 4302 	ubfx	r3, r3, #16, #3
34186b96:	40d0      	lsrs	r0, r2
34186b98:	40d8      	lsrs	r0, r3
34186b9a:	bd10      	pop	{r4, pc}
34186b9c:	56028000 	.word	0x56028000
34186ba0:	07000c0c 	.word	0x07000c0c
34186ba4:	0700182c 	.word	0x0700182c
34186ba8:	07000c30 	.word	0x07000c30
34186bac:	07000c20 	.word	0x07000c20
34186bb0:	03000c14 	.word	0x03000c14
34186bb4:	00bb8000 	.word	0x00bb8000
34186bb8:	03d09000 	.word	0x03d09000
34186bbc:	07000c2c 	.word	0x07000c2c
34186bc0:	48c0      	ldr	r0, [pc, #768]	@ (34186ec4 <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
34186bc2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186bc6:	f7ff bb95 	b.w	341862f4 <RCCEx_GetLPTIMCLKFreq>
34186bca:	48bf      	ldr	r0, [pc, #764]	@ (34186ec8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
34186bcc:	f7fe be42 	b.w	34185854 <RCCEx_GetUARTCLKFreq>
34186bd0:	48be      	ldr	r0, [pc, #760]	@ (34186ecc <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
34186bd2:	f7fe bc05 	b.w	341853e0 <RCCEx_GetXSPICLKFreq>
34186bd6:	4abe      	ldr	r2, [pc, #760]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186bd8:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34186bdc:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34186be0:	2b20      	cmp	r3, #32
34186be2:	f000 8254 	beq.w	3418708e <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
34186be6:	f200 811c 	bhi.w	34186e22 <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
34186bea:	2b00      	cmp	r3, #0
34186bec:	f47f addc 	bne.w	341867a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186bf0:	f7fb ff86 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186bf4:	4bb6      	ldr	r3, [pc, #728]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186bf6:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186bf8:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186bfc:	40d8      	lsrs	r0, r3
34186bfe:	bd10      	pop	{r4, pc}
34186c00:	4bb3      	ldr	r3, [pc, #716]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186c02:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34186c06:	f403 7340 	and.w	r3, r3, #768	@ 0x300
34186c0a:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186c0e:	f000 819d 	beq.w	34186f4c <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
34186c12:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186c16:	f000 818a 	beq.w	34186f2e <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
34186c1a:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186c1e:	f040 8184 	bne.w	34186f2a <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
34186c22:	4bab      	ldr	r3, [pc, #684]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186c24:	6858      	ldr	r0, [r3, #4]
34186c26:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186c2a:	03c0      	lsls	r0, r0, #15
34186c2c:	bd10      	pop	{r4, pc}
34186c2e:	48a9      	ldr	r0, [pc, #676]	@ (34186ed4 <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
34186c30:	f7fe bf48 	b.w	34185ac4 <RCCEx_GetSPICLKFreq>
34186c34:	48a8      	ldr	r0, [pc, #672]	@ (34186ed8 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
34186c36:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c3a:	f7ff ba83 	b.w	34186144 <RCCEx_GetI2CCLKFreq>
34186c3e:	48a7      	ldr	r0, [pc, #668]	@ (34186edc <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
34186c40:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c44:	f7ff ba7e 	b.w	34186144 <RCCEx_GetI2CCLKFreq>
34186c48:	48a5      	ldr	r0, [pc, #660]	@ (34186ee0 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
34186c4a:	f7fe be03 	b.w	34185854 <RCCEx_GetUARTCLKFreq>
34186c4e:	48a5      	ldr	r0, [pc, #660]	@ (34186ee4 <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
34186c50:	f7fe bccc 	b.w	341855ec <RCCEx_GetUSARTCLKFreq>
34186c54:	48a4      	ldr	r0, [pc, #656]	@ (34186ee8 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
34186c56:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c5a:	f7ff ba73 	b.w	34186144 <RCCEx_GetI2CCLKFreq>
34186c5e:	48a3      	ldr	r0, [pc, #652]	@ (34186eec <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
34186c60:	f7fe bcc4 	b.w	341855ec <RCCEx_GetUSARTCLKFreq>
34186c64:	f7fe bb48 	b.w	341852f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34186c68:	48a1      	ldr	r0, [pc, #644]	@ (34186ef0 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
34186c6a:	f7fe bf2b 	b.w	34185ac4 <RCCEx_GetSPICLKFreq>
34186c6e:	4a98      	ldr	r2, [pc, #608]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186c70:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
34186c74:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34186c78:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186c7c:	f000 8273 	beq.w	34187166 <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
34186c80:	d860      	bhi.n	34186d44 <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
34186c82:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186c86:	f43f ad8f 	beq.w	341867a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186c8a:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186c8e:	f000 829a 	beq.w	341871c6 <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
34186c92:	2b00      	cmp	r3, #0
34186c94:	f040 8351 	bne.w	3418733a <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
34186c98:	f7fb ff32 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186c9c:	4b8c      	ldr	r3, [pc, #560]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186c9e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186ca0:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186ca2:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186ca6:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186caa:	40d0      	lsrs	r0, r2
34186cac:	40d8      	lsrs	r0, r3
34186cae:	bd10      	pop	{r4, pc}
34186cb0:	4890      	ldr	r0, [pc, #576]	@ (34186ef4 <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
34186cb2:	f7ff b933 	b.w	34185f1c <RCCEx_GetI3CCLKFreq>
34186cb6:	4c86      	ldr	r4, [pc, #536]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186cb8:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34186cbc:	f003 0303 	and.w	r3, r3, #3
34186cc0:	2b02      	cmp	r3, #2
34186cc2:	f000 80dd 	beq.w	34186e80 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
34186cc6:	2b03      	cmp	r3, #3
34186cc8:	f000 80d4 	beq.w	34186e74 <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
34186ccc:	2b01      	cmp	r3, #1
34186cce:	f000 80f5 	beq.w	34186ebc <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
34186cd2:	f7fb ff15 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34186cd6:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186cd8:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186cdc:	40d8      	lsrs	r0, r3
34186cde:	4b7c      	ldr	r3, [pc, #496]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186ce0:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
34186ce4:	f3c3 1303 	ubfx	r3, r3, #4, #4
34186ce8:	3301      	adds	r3, #1
34186cea:	fbb0 f0f3 	udiv	r0, r0, r3
34186cee:	bd10      	pop	{r4, pc}
34186cf0:	4a77      	ldr	r2, [pc, #476]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186cf2:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34186cf6:	03d9      	lsls	r1, r3, #15
34186cf8:	f57f ae06 	bpl.w	34186908 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
34186cfc:	6850      	ldr	r0, [r2, #4]
34186cfe:	f010 0010 	ands.w	r0, r0, #16
34186d02:	d01c      	beq.n	34186d3e <HAL_RCCEx_GetPeriphCLKFreq+0x846>
34186d04:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34186d06:	065b      	lsls	r3, r3, #25
34186d08:	f100 822b 	bmi.w	34187162 <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
34186d0c:	487a      	ldr	r0, [pc, #488]	@ (34186ef8 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186d0e:	4770      	bx	lr
34186d10:	487a      	ldr	r0, [pc, #488]	@ (34186efc <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
34186d12:	f7fe bb65 	b.w	341853e0 <RCCEx_GetXSPICLKFreq>
34186d16:	487a      	ldr	r0, [pc, #488]	@ (34186f00 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
34186d18:	f7fe bed4 	b.w	34185ac4 <RCCEx_GetSPICLKFreq>
34186d1c:	4879      	ldr	r0, [pc, #484]	@ (34186f04 <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
34186d1e:	f7ff b83d 	b.w	34185d9c <RCCEx_GetSAICLKFreq>
34186d22:	4879      	ldr	r0, [pc, #484]	@ (34186f08 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
34186d24:	f7fe bd96 	b.w	34185854 <RCCEx_GetUARTCLKFreq>
34186d28:	4878      	ldr	r0, [pc, #480]	@ (34186f0c <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
34186d2a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d2e:	f7ff bae1 	b.w	341862f4 <RCCEx_GetLPTIMCLKFreq>
34186d32:	4877      	ldr	r0, [pc, #476]	@ (34186f10 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
34186d34:	f7fe bc5a 	b.w	341855ec <RCCEx_GetUSARTCLKFreq>
34186d38:	4876      	ldr	r0, [pc, #472]	@ (34186f14 <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
34186d3a:	f7fe bc57 	b.w	341855ec <RCCEx_GetUSARTCLKFreq>
34186d3e:	4770      	bx	lr
34186d40:	2000      	movs	r0, #0
34186d42:	4770      	bx	lr
34186d44:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
34186d48:	f000 8236 	beq.w	341871b8 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
34186d4c:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
34186d50:	f000 8227 	beq.w	341871a2 <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
34186d54:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
34186d58:	f040 82eb 	bne.w	34187332 <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
34186d5c:	4b5c      	ldr	r3, [pc, #368]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d5e:	6858      	ldr	r0, [r3, #4]
34186d60:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186d64:	03c0      	lsls	r0, r0, #15
34186d66:	bd10      	pop	{r4, pc}
34186d68:	2b60      	cmp	r3, #96	@ 0x60
34186d6a:	f000 8276 	beq.w	3418725a <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
34186d6e:	2b70      	cmp	r3, #112	@ 0x70
34186d70:	f000 826c 	beq.w	3418724c <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
34186d74:	2b50      	cmp	r3, #80	@ 0x50
34186d76:	f040 82ce 	bne.w	34187316 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34186d7a:	6860      	ldr	r0, [r4, #4]
34186d7c:	f010 0008 	ands.w	r0, r0, #8
34186d80:	f43f aee4 	beq.w	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186d84:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186d86:	4864      	ldr	r0, [pc, #400]	@ (34186f18 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186d88:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186d8c:	40d8      	lsrs	r0, r3
34186d8e:	e6dd      	b.n	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186d90:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
34186d94:	f000 8295 	beq.w	341872c2 <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
34186d98:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
34186d9c:	f000 8278 	beq.w	34187290 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
34186da0:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
34186da4:	f040 82d7 	bne.w	34187356 <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
34186da8:	6863      	ldr	r3, [r4, #4]
34186daa:	f013 0308 	ands.w	r3, r3, #8
34186dae:	f000 82d0 	beq.w	34187352 <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
34186db2:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186db4:	4858      	ldr	r0, [pc, #352]	@ (34186f18 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186db6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186dba:	40d8      	lsrs	r0, r3
34186dbc:	bd10      	pop	{r4, pc}
34186dbe:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
34186dc2:	f040 8291 	bne.w	341872e8 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
34186dc6:	4a42      	ldr	r2, [pc, #264]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186dc8:	6853      	ldr	r3, [r2, #4]
34186dca:	f013 0308 	ands.w	r3, r3, #8
34186dce:	f000 8289 	beq.w	341872e4 <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
34186dd2:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186dd4:	4850      	ldr	r0, [pc, #320]	@ (34186f18 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186dd6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186dda:	40d8      	lsrs	r0, r3
34186ddc:	bd10      	pop	{r4, pc}
34186dde:	2b30      	cmp	r3, #48	@ 0x30
34186de0:	f040 8293 	bne.w	3418730a <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
34186de4:	4a3a      	ldr	r2, [pc, #232]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186de6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186dea:	f013 0308 	ands.w	r3, r3, #8
34186dee:	f000 828a 	beq.w	34187306 <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
34186df2:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
34186df6:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
34186dfa:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186dfe:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186e02:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186e06:	f100 0401 	add.w	r4, r0, #1
34186e0a:	f000 832d 	beq.w	34187468 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
34186e0e:	f200 82d3 	bhi.w	341873b8 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
34186e12:	2b00      	cmp	r3, #0
34186e14:	f000 8348 	beq.w	341874a8 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
34186e18:	f7fd ffb0 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186e1c:	fbb0 f0f4 	udiv	r0, r0, r4
34186e20:	bd10      	pop	{r4, pc}
34186e22:	2b30      	cmp	r3, #48	@ 0x30
34186e24:	f040 8269 	bne.w	341872fa <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
34186e28:	4a29      	ldr	r2, [pc, #164]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186e2a:	6853      	ldr	r3, [r2, #4]
34186e2c:	f013 0308 	ands.w	r3, r3, #8
34186e30:	f000 8261 	beq.w	341872f6 <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
34186e34:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186e36:	4838      	ldr	r0, [pc, #224]	@ (34186f18 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186e38:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186e3c:	40d8      	lsrs	r0, r3
34186e3e:	bd10      	pop	{r4, pc}
34186e40:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
34186e44:	f040 825d 	bne.w	34187302 <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
34186e48:	6863      	ldr	r3, [r4, #4]
34186e4a:	f013 0310 	ands.w	r3, r3, #16
34186e4e:	f040 8256 	bne.w	341872fe <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
34186e52:	4618      	mov	r0, r3
34186e54:	bd10      	pop	{r4, pc}
34186e56:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34186e5a:	f040 8241 	bne.w	341872e0 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
34186e5e:	6863      	ldr	r3, [r4, #4]
34186e60:	f013 0308 	ands.w	r3, r3, #8
34186e64:	f000 823a 	beq.w	341872dc <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
34186e68:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186e6a:	482b      	ldr	r0, [pc, #172]	@ (34186f18 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186e6c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186e70:	40d8      	lsrs	r0, r3
34186e72:	bd10      	pop	{r4, pc}
34186e74:	6860      	ldr	r0, [r4, #4]
34186e76:	f010 0010 	ands.w	r0, r0, #16
34186e7a:	bf18      	it	ne
34186e7c:	481e      	ldrne	r0, [pc, #120]	@ (34186ef8 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186e7e:	e72e      	b.n	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186e80:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186e84:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
34186e88:	f43f af29 	beq.w	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186e8c:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
34186e90:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
34186e94:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186e98:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186e9c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186ea0:	f100 0401 	add.w	r4, r0, #1
34186ea4:	f000 82b8 	beq.w	34187418 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
34186ea8:	f200 8259 	bhi.w	3418735e <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
34186eac:	2b00      	cmp	r3, #0
34186eae:	f000 82ae 	beq.w	3418740e <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
34186eb2:	f7fd ff63 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186eb6:	fbb0 f0f4 	udiv	r0, r0, r4
34186eba:	e710      	b.n	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186ebc:	f7fe f98c 	bl	341851d8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186ec0:	e70d      	b.n	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186ec2:	bf00      	nop
34186ec4:	0700102c 	.word	0x0700102c
34186ec8:	07001030 	.word	0x07001030
34186ecc:	03000414 	.word	0x03000414
34186ed0:	56028000 	.word	0x56028000
34186ed4:	07000420 	.word	0x07000420
34186ed8:	0700000c 	.word	0x0700000c
34186edc:	0700040c 	.word	0x0700040c
34186ee0:	07000034 	.word	0x07000034
34186ee4:	07000030 	.word	0x07000030
34186ee8:	0700080c 	.word	0x0700080c
34186eec:	07000830 	.word	0x07000830
34186ef0:	07000820 	.word	0x07000820
34186ef4:	0700100c 	.word	0x0700100c
34186ef8:	02dc6c00 	.word	0x02dc6c00
34186efc:	03000014 	.word	0x03000014
34186f00:	07001020 	.word	0x07001020
34186f04:	07001818 	.word	0x07001818
34186f08:	07001c30 	.word	0x07001c30
34186f0c:	0700142c 	.word	0x0700142c
34186f10:	07000430 	.word	0x07000430
34186f14:	07000434 	.word	0x07000434
34186f18:	03d09000 	.word	0x03d09000
34186f1c:	6860      	ldr	r0, [r4, #4]
34186f1e:	f010 0010 	ands.w	r0, r0, #16
34186f22:	f43f ab72 	beq.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f26:	48d1      	ldr	r0, [pc, #836]	@ (3418726c <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34186f28:	bd10      	pop	{r4, pc}
34186f2a:	2000      	movs	r0, #0
34186f2c:	bd10      	pop	{r4, pc}
34186f2e:	4ad0      	ldr	r2, [pc, #832]	@ (34187270 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186f30:	6850      	ldr	r0, [r2, #4]
34186f32:	f010 0010 	ands.w	r0, r0, #16
34186f36:	f43f ab68 	beq.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f3a:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34186f3e:	48cb      	ldr	r0, [pc, #812]	@ (3418726c <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34186f40:	f3c3 3305 	ubfx	r3, r3, #12, #6
34186f44:	3301      	adds	r3, #1
34186f46:	fbb0 f0f3 	udiv	r0, r0, r3
34186f4a:	bd10      	pop	{r4, pc}
34186f4c:	4bc8      	ldr	r3, [pc, #800]	@ (34187270 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186f4e:	685b      	ldr	r3, [r3, #4]
34186f50:	f013 0f01 	tst.w	r3, #1
34186f54:	bf14      	ite	ne
34186f56:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186f5a:	2000      	moveq	r0, #0
34186f5c:	bd10      	pop	{r4, pc}
34186f5e:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186f62:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34186f66:	f43f ab50 	beq.w	3418660a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f6a:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
34186f6e:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
34186f72:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186f76:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186f7a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186f7e:	f100 0401 	add.w	r4, r0, #1
34186f82:	f000 823f 	beq.w	34187404 <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
34186f86:	f200 81f3 	bhi.w	34187370 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
34186f8a:	2b00      	cmp	r3, #0
34186f8c:	f000 8249 	beq.w	34187422 <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
34186f90:	f7fd fef4 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186f94:	fbb0 f0f4 	udiv	r0, r0, r4
34186f98:	bd10      	pop	{r4, pc}
34186f9a:	4ab5      	ldr	r2, [pc, #724]	@ (34187270 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186f9c:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186fa0:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
34186fa4:	f000 8196 	beq.w	341872d4 <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
34186fa8:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
34186fac:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
34186fb0:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186fb4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186fb8:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186fbc:	f100 0401 	add.w	r4, r0, #1
34186fc0:	f000 8239 	beq.w	34187436 <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
34186fc4:	f200 81dd 	bhi.w	34187382 <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
34186fc8:	2b00      	cmp	r3, #0
34186fca:	f000 8243 	beq.w	34187454 <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
34186fce:	f7fd fed5 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34186fd2:	fbb0 f0f4 	udiv	r0, r0, r4
34186fd6:	bd10      	pop	{r4, pc}
34186fd8:	4aa5      	ldr	r2, [pc, #660]	@ (34187270 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186fda:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186fde:	f013 0304 	ands.w	r3, r3, #4
34186fe2:	f000 8179 	beq.w	341872d8 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
34186fe6:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
34186fea:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
34186fee:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186ff2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186ff6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186ffa:	f100 0401 	add.w	r4, r0, #1
34186ffe:	f000 821f 	beq.w	34187440 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
34187002:	f200 81f4 	bhi.w	341873ee <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
34187006:	2b00      	cmp	r3, #0
34187008:	f000 8253 	beq.w	341874b2 <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
3418700c:	f7fd feb6 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34187010:	fbb0 f0f4 	udiv	r0, r0, r4
34187014:	bd10      	pop	{r4, pc}
34187016:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418701a:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
3418701e:	f000 8176 	beq.w	3418730e <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
34187022:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
34187026:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
3418702a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418702e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187032:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187036:	f100 0401 	add.w	r4, r0, #1
3418703a:	f000 81f7 	beq.w	3418742c <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
3418703e:	f200 81a9 	bhi.w	34187394 <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
34187042:	2b00      	cmp	r3, #0
34187044:	f000 820b 	beq.w	3418745e <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
34187048:	f7fd fe98 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
3418704c:	fbb0 f0f4 	udiv	r0, r0, r4
34187050:	bd10      	pop	{r4, pc}
34187052:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187056:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
3418705a:	f000 8139 	beq.w	341872d0 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
3418705e:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
34187062:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
34187066:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418706a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418706e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187072:	f100 0401 	add.w	r4, r0, #1
34187076:	f000 820d 	beq.w	34187494 <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
3418707a:	f200 8194 	bhi.w	341873a6 <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
3418707e:	2b00      	cmp	r3, #0
34187080:	f000 820d 	beq.w	3418749e <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
34187084:	f7fd fe7a 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34187088:	fbb0 f0f4 	udiv	r0, r0, r4
3418708c:	bd10      	pop	{r4, pc}
3418708e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187092:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
34187096:	f000 813c 	beq.w	34187312 <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
3418709a:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
3418709e:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
341870a2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341870a6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341870aa:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341870ae:	f100 0401 	add.w	r4, r0, #1
341870b2:	f000 81de 	beq.w	34187472 <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
341870b6:	f200 8191 	bhi.w	341873dc <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
341870ba:	2b00      	cmp	r3, #0
341870bc:	f000 81c5 	beq.w	3418744a <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
341870c0:	f7fd fe5c 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
341870c4:	fbb0 f0f4 	udiv	r0, r0, r4
341870c8:	bd10      	pop	{r4, pc}
341870ca:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
341870ce:	f040 8144 	bne.w	3418735a <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
341870d2:	f7fd ffc7 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341870d6:	fbb0 f0f4 	udiv	r0, r0, r4
341870da:	bd10      	pop	{r4, pc}
341870dc:	2b30      	cmp	r3, #48	@ 0x30
341870de:	f040 811a 	bne.w	34187316 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341870e2:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341870e6:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
341870ea:	f43f ad2f 	beq.w	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341870ee:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
341870f2:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
341870f6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341870fa:	f3c0 4007 	ubfx	r0, r0, #16, #8
341870fe:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187102:	f100 0401 	add.w	r4, r0, #1
34187106:	f000 81bf 	beq.w	34187488 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
3418710a:	f200 815e 	bhi.w	341873ca <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
3418710e:	2b00      	cmp	r3, #0
34187110:	f000 81b4 	beq.w	3418747c <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
34187114:	f7fd fe32 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34187118:	fbb0 f0f4 	udiv	r0, r0, r4
3418711c:	e516      	b.n	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418711e:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
34187122:	f040 816d 	bne.w	34187400 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
34187126:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418712a:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
3418712e:	f000 810c 	beq.w	3418734a <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
34187132:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
34187136:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
3418713a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418713e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187142:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187146:	f100 0401 	add.w	r4, r0, #1
3418714a:	f000 820c 	beq.w	34187566 <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
3418714e:	f200 81bd 	bhi.w	341874cc <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
34187152:	2b00      	cmp	r3, #0
34187154:	f000 81e4 	beq.w	34187520 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
34187158:	f7fd fe10 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
3418715c:	fbb0 f0f4 	udiv	r0, r0, r4
34187160:	bd10      	pop	{r4, pc}
34187162:	4844      	ldr	r0, [pc, #272]	@ (34187274 <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
34187164:	4770      	bx	lr
34187166:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418716a:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
3418716e:	f000 80dc 	beq.w	3418732a <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
34187172:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
34187176:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
3418717a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418717e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187182:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187186:	f100 0401 	add.w	r4, r0, #1
3418718a:	f000 81e3 	beq.w	34187554 <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
3418718e:	f200 81a5 	bhi.w	341874dc <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
34187192:	2b00      	cmp	r3, #0
34187194:	f000 8200 	beq.w	34187598 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
34187198:	f7fd fdf0 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
3418719c:	fbb0 f0f4 	udiv	r0, r0, r4
341871a0:	bd10      	pop	{r4, pc}
341871a2:	6853      	ldr	r3, [r2, #4]
341871a4:	0718      	lsls	r0, r3, #28
341871a6:	f140 80c2 	bpl.w	3418732e <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
341871aa:	4b31      	ldr	r3, [pc, #196]	@ (34187270 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341871ac:	4832      	ldr	r0, [pc, #200]	@ (34187278 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
341871ae:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341871b0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341871b4:	40d8      	lsrs	r0, r3
341871b6:	bd10      	pop	{r4, pc}
341871b8:	6853      	ldr	r3, [r2, #4]
341871ba:	f013 0304 	ands.w	r3, r3, #4
341871be:	f040 80be 	bne.w	3418733e <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
341871c2:	4618      	mov	r0, r3
341871c4:	bd10      	pop	{r4, pc}
341871c6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341871ca:	05dc      	lsls	r4, r3, #23
341871cc:	f140 80a5 	bpl.w	3418731a <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
341871d0:	4b27      	ldr	r3, [pc, #156]	@ (34187270 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341871d2:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341871d6:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341871da:	f3c0 4007 	ubfx	r0, r0, #16, #8
341871de:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341871e2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341871e6:	f100 0401 	add.w	r4, r0, #1
341871ea:	f000 81c1 	beq.w	34187570 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
341871ee:	f200 8185 	bhi.w	341874fc <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
341871f2:	2b00      	cmp	r3, #0
341871f4:	f000 81d5 	beq.w	341875a2 <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
341871f8:	f7fd fdc0 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
341871fc:	fbb0 f0f4 	udiv	r0, r0, r4
34187200:	bd10      	pop	{r4, pc}
34187202:	6860      	ldr	r0, [r4, #4]
34187204:	f010 0004 	ands.w	r0, r0, #4
34187208:	f43f aca0 	beq.w	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418720c:	481b      	ldr	r0, [pc, #108]	@ (3418727c <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
3418720e:	e49d      	b.n	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187210:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187214:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34187218:	f000 8095 	beq.w	34187346 <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
3418721c:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187220:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187224:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187228:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418722c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187230:	f100 0401 	add.w	r4, r0, #1
34187234:	f000 8180 	beq.w	34187538 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
34187238:	f200 8140 	bhi.w	341874bc <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
3418723c:	2b00      	cmp	r3, #0
3418723e:	f000 8176 	beq.w	3418752e <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
34187242:	f7fd fd9b 	bl	34184d7c <HAL_RCCEx_GetPLL2CLKFreq>
34187246:	fbb0 f0f4 	udiv	r0, r0, r4
3418724a:	bd10      	pop	{r4, pc}
3418724c:	f7fb fc58 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34187250:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187252:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187256:	40d8      	lsrs	r0, r3
34187258:	e478      	b.n	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418725a:	4809      	ldr	r0, [pc, #36]	@ (34187280 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
3418725c:	e476      	b.n	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418725e:	f7fb fc4f 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34187262:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187264:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187268:	40d8      	lsrs	r0, r3
3418726a:	e46f      	b.n	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418726c:	02dc6c00 	.word	0x02dc6c00
34187270:	56028000 	.word	0x56028000
34187274:	016e3600 	.word	0x016e3600
34187278:	03d09000 	.word	0x03d09000
3418727c:	003d0900 	.word	0x003d0900
34187280:	00bb8000 	.word	0x00bb8000
34187284:	6863      	ldr	r3, [r4, #4]
34187286:	f013 0304 	ands.w	r3, r3, #4
3418728a:	d160      	bne.n	3418734e <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
3418728c:	4618      	mov	r0, r3
3418728e:	bd10      	pop	{r4, pc}
34187290:	f7fb fc36 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
34187294:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187296:	f3c3 6301 	ubfx	r3, r3, #24, #2
3418729a:	40d8      	lsrs	r0, r3
3418729c:	bd10      	pop	{r4, pc}
3418729e:	f7fb fc2f 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
341872a2:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341872a4:	f3c3 5302 	ubfx	r3, r3, #20, #3
341872a8:	40d8      	lsrs	r0, r3
341872aa:	bd10      	pop	{r4, pc}
341872ac:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341872b0:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341872b4:	f43f ac4a 	beq.w	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341872b8:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
341872bc:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
341872c0:	e719      	b.n	341870f6 <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
341872c2:	48c7      	ldr	r0, [pc, #796]	@ (341875e0 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
341872c4:	bd10      	pop	{r4, pc}
341872c6:	f7fd fc9f 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341872ca:	fbb0 f0f4 	udiv	r0, r0, r4
341872ce:	bd10      	pop	{r4, pc}
341872d0:	4618      	mov	r0, r3
341872d2:	bd10      	pop	{r4, pc}
341872d4:	4618      	mov	r0, r3
341872d6:	bd10      	pop	{r4, pc}
341872d8:	4618      	mov	r0, r3
341872da:	bd10      	pop	{r4, pc}
341872dc:	4618      	mov	r0, r3
341872de:	bd10      	pop	{r4, pc}
341872e0:	2000      	movs	r0, #0
341872e2:	bd10      	pop	{r4, pc}
341872e4:	4618      	mov	r0, r3
341872e6:	bd10      	pop	{r4, pc}
341872e8:	2000      	movs	r0, #0
341872ea:	bd10      	pop	{r4, pc}
341872ec:	f7fd fe00 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
341872f0:	fbb0 f0f4 	udiv	r0, r0, r4
341872f4:	bd10      	pop	{r4, pc}
341872f6:	4618      	mov	r0, r3
341872f8:	bd10      	pop	{r4, pc}
341872fa:	2000      	movs	r0, #0
341872fc:	bd10      	pop	{r4, pc}
341872fe:	48b9      	ldr	r0, [pc, #740]	@ (341875e4 <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
34187300:	bd10      	pop	{r4, pc}
34187302:	2000      	movs	r0, #0
34187304:	bd10      	pop	{r4, pc}
34187306:	4618      	mov	r0, r3
34187308:	bd10      	pop	{r4, pc}
3418730a:	2000      	movs	r0, #0
3418730c:	bd10      	pop	{r4, pc}
3418730e:	4618      	mov	r0, r3
34187310:	bd10      	pop	{r4, pc}
34187312:	4618      	mov	r0, r3
34187314:	bd10      	pop	{r4, pc}
34187316:	2000      	movs	r0, #0
34187318:	e418      	b.n	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418731a:	2000      	movs	r0, #0
3418731c:	bd10      	pop	{r4, pc}
3418731e:	4618      	mov	r0, r3
34187320:	bd10      	pop	{r4, pc}
34187322:	4618      	mov	r0, r3
34187324:	bd10      	pop	{r4, pc}
34187326:	2000      	movs	r0, #0
34187328:	bd10      	pop	{r4, pc}
3418732a:	4618      	mov	r0, r3
3418732c:	bd10      	pop	{r4, pc}
3418732e:	2000      	movs	r0, #0
34187330:	bd10      	pop	{r4, pc}
34187332:	2000      	movs	r0, #0
34187334:	bd10      	pop	{r4, pc}
34187336:	4618      	mov	r0, r3
34187338:	bd10      	pop	{r4, pc}
3418733a:	2000      	movs	r0, #0
3418733c:	bd10      	pop	{r4, pc}
3418733e:	48aa      	ldr	r0, [pc, #680]	@ (341875e8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187340:	bd10      	pop	{r4, pc}
34187342:	48a9      	ldr	r0, [pc, #676]	@ (341875e8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187344:	bd10      	pop	{r4, pc}
34187346:	4618      	mov	r0, r3
34187348:	bd10      	pop	{r4, pc}
3418734a:	4618      	mov	r0, r3
3418734c:	bd10      	pop	{r4, pc}
3418734e:	48a6      	ldr	r0, [pc, #664]	@ (341875e8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187350:	bd10      	pop	{r4, pc}
34187352:	4618      	mov	r0, r3
34187354:	bd10      	pop	{r4, pc}
34187356:	2000      	movs	r0, #0
34187358:	bd10      	pop	{r4, pc}
3418735a:	2000      	movs	r0, #0
3418735c:	bd10      	pop	{r4, pc}
3418735e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187362:	f040 8114 	bne.w	3418758e <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
34187366:	f7fd fe7d 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
3418736a:	fbb0 f0f4 	udiv	r0, r0, r4
3418736e:	e4b6      	b.n	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187370:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187374:	f040 810e 	bne.w	34187594 <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
34187378:	f7fd fe74 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
3418737c:	fbb0 f0f4 	udiv	r0, r0, r4
34187380:	bd10      	pop	{r4, pc}
34187382:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187386:	f040 80ea 	bne.w	3418755e <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
3418738a:	f7fd fe6b 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
3418738e:	fbb0 f0f4 	udiv	r0, r0, r4
34187392:	bd10      	pop	{r4, pc}
34187394:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187398:	f040 80c0 	bne.w	3418751c <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
3418739c:	f7fd fe62 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341873a0:	fbb0 f0f4 	udiv	r0, r0, r4
341873a4:	bd10      	pop	{r4, pc}
341873a6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341873aa:	f040 80da 	bne.w	34187562 <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
341873ae:	f7fd fe59 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341873b2:	fbb0 f0f4 	udiv	r0, r0, r4
341873b6:	bd10      	pop	{r4, pc}
341873b8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341873bc:	f040 80c8 	bne.w	34187550 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
341873c0:	f7fd fe50 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341873c4:	fbb0 f0f4 	udiv	r0, r0, r4
341873c8:	bd10      	pop	{r4, pc}
341873ca:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341873ce:	d1a2      	bne.n	34187316 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341873d0:	f7fd fe48 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341873d4:	fbb0 f0f4 	udiv	r0, r0, r4
341873d8:	f7ff bbb8 	b.w	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341873dc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341873e0:	f040 80a3 	bne.w	3418752a <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
341873e4:	f7fd fe3e 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341873e8:	fbb0 f0f4 	udiv	r0, r0, r4
341873ec:	bd10      	pop	{r4, pc}
341873ee:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341873f2:	f040 80ab 	bne.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
341873f6:	f7fd fe35 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341873fa:	fbb0 f0f4 	udiv	r0, r0, r4
341873fe:	bd10      	pop	{r4, pc}
34187400:	2000      	movs	r0, #0
34187402:	bd10      	pop	{r4, pc}
34187404:	f7fd fd74 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187408:	fbb0 f0f4 	udiv	r0, r0, r4
3418740c:	bd10      	pop	{r4, pc}
3418740e:	f7fd fbfb 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187412:	fbb0 f0f4 	udiv	r0, r0, r4
34187416:	e462      	b.n	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187418:	f7fd fd6a 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
3418741c:	fbb0 f0f4 	udiv	r0, r0, r4
34187420:	e45d      	b.n	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187422:	f7fd fbf1 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187426:	fbb0 f0f4 	udiv	r0, r0, r4
3418742a:	bd10      	pop	{r4, pc}
3418742c:	f7fd fd60 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187430:	fbb0 f0f4 	udiv	r0, r0, r4
34187434:	bd10      	pop	{r4, pc}
34187436:	f7fd fd5b 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
3418743a:	fbb0 f0f4 	udiv	r0, r0, r4
3418743e:	bd10      	pop	{r4, pc}
34187440:	f7fd fd56 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187444:	fbb0 f0f4 	udiv	r0, r0, r4
34187448:	bd10      	pop	{r4, pc}
3418744a:	f7fd fbdd 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
3418744e:	fbb0 f0f4 	udiv	r0, r0, r4
34187452:	bd10      	pop	{r4, pc}
34187454:	f7fd fbd8 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187458:	fbb0 f0f4 	udiv	r0, r0, r4
3418745c:	bd10      	pop	{r4, pc}
3418745e:	f7fd fbd3 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187462:	fbb0 f0f4 	udiv	r0, r0, r4
34187466:	bd10      	pop	{r4, pc}
34187468:	f7fd fd42 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
3418746c:	fbb0 f0f4 	udiv	r0, r0, r4
34187470:	bd10      	pop	{r4, pc}
34187472:	f7fd fd3d 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187476:	fbb0 f0f4 	udiv	r0, r0, r4
3418747a:	bd10      	pop	{r4, pc}
3418747c:	f7fd fbc4 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187480:	fbb0 f0f4 	udiv	r0, r0, r4
34187484:	f7ff bb62 	b.w	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187488:	f7fd fd32 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
3418748c:	fbb0 f0f4 	udiv	r0, r0, r4
34187490:	f7ff bb5c 	b.w	34186b4c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187494:	f7fd fd2c 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187498:	fbb0 f0f4 	udiv	r0, r0, r4
3418749c:	bd10      	pop	{r4, pc}
3418749e:	f7fd fbb3 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341874a2:	fbb0 f0f4 	udiv	r0, r0, r4
341874a6:	bd10      	pop	{r4, pc}
341874a8:	f7fd fbae 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341874ac:	fbb0 f0f4 	udiv	r0, r0, r4
341874b0:	bd10      	pop	{r4, pc}
341874b2:	f7fd fba9 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341874b6:	fbb0 f0f4 	udiv	r0, r0, r4
341874ba:	bd10      	pop	{r4, pc}
341874bc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874c0:	d17f      	bne.n	341875c2 <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
341874c2:	f7fd fdcf 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341874c6:	fbb0 f0f4 	udiv	r0, r0, r4
341874ca:	bd10      	pop	{r4, pc}
341874cc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874d0:	d173      	bne.n	341875ba <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
341874d2:	f7fd fdc7 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341874d6:	fbb0 f0f4 	udiv	r0, r0, r4
341874da:	bd10      	pop	{r4, pc}
341874dc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874e0:	d171      	bne.n	341875c6 <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
341874e2:	f7fd fdbf 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341874e6:	fbb0 f0f4 	udiv	r0, r0, r4
341874ea:	bd10      	pop	{r4, pc}
341874ec:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874f0:	d165      	bne.n	341875be <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
341874f2:	f7fd fdb7 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
341874f6:	fbb0 f0f4 	udiv	r0, r0, r4
341874fa:	bd10      	pop	{r4, pc}
341874fc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187500:	d159      	bne.n	341875b6 <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
34187502:	f7fd fdaf 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34187506:	fbb0 f0f4 	udiv	r0, r0, r4
3418750a:	bd10      	pop	{r4, pc}
3418750c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187510:	d15b      	bne.n	341875ca <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
34187512:	f7fd fda7 	bl	34185064 <HAL_RCCEx_GetPLL4CLKFreq>
34187516:	fbb0 f0f4 	udiv	r0, r0, r4
3418751a:	bd10      	pop	{r4, pc}
3418751c:	2000      	movs	r0, #0
3418751e:	bd10      	pop	{r4, pc}
34187520:	f7fd fb72 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187524:	fbb0 f0f4 	udiv	r0, r0, r4
34187528:	bd10      	pop	{r4, pc}
3418752a:	2000      	movs	r0, #0
3418752c:	bd10      	pop	{r4, pc}
3418752e:	f7fd fb6b 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187532:	fbb0 f0f4 	udiv	r0, r0, r4
34187536:	bd10      	pop	{r4, pc}
34187538:	f7fd fcda 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
3418753c:	fbb0 f0f4 	udiv	r0, r0, r4
34187540:	bd10      	pop	{r4, pc}
34187542:	f7fd fcd5 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187546:	fbb0 f0f4 	udiv	r0, r0, r4
3418754a:	bd10      	pop	{r4, pc}
3418754c:	2000      	movs	r0, #0
3418754e:	bd10      	pop	{r4, pc}
34187550:	2000      	movs	r0, #0
34187552:	bd10      	pop	{r4, pc}
34187554:	f7fd fccc 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187558:	fbb0 f0f4 	udiv	r0, r0, r4
3418755c:	bd10      	pop	{r4, pc}
3418755e:	2000      	movs	r0, #0
34187560:	bd10      	pop	{r4, pc}
34187562:	2000      	movs	r0, #0
34187564:	bd10      	pop	{r4, pc}
34187566:	f7fd fcc3 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
3418756a:	fbb0 f0f4 	udiv	r0, r0, r4
3418756e:	bd10      	pop	{r4, pc}
34187570:	f7fd fcbe 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
34187574:	fbb0 f0f4 	udiv	r0, r0, r4
34187578:	bd10      	pop	{r4, pc}
3418757a:	f7fd fcb9 	bl	34184ef0 <HAL_RCCEx_GetPLL3CLKFreq>
3418757e:	fbb0 f0f4 	udiv	r0, r0, r4
34187582:	bd10      	pop	{r4, pc}
34187584:	f7fd fb40 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
34187588:	fbb0 f0f4 	udiv	r0, r0, r4
3418758c:	bd10      	pop	{r4, pc}
3418758e:	2000      	movs	r0, #0
34187590:	f7ff bba5 	b.w	34186cde <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187594:	2000      	movs	r0, #0
34187596:	bd10      	pop	{r4, pc}
34187598:	f7fd fb36 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
3418759c:	fbb0 f0f4 	udiv	r0, r0, r4
341875a0:	bd10      	pop	{r4, pc}
341875a2:	f7fd fb31 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341875a6:	fbb0 f0f4 	udiv	r0, r0, r4
341875aa:	bd10      	pop	{r4, pc}
341875ac:	f7fd fb2c 	bl	34184c08 <HAL_RCCEx_GetPLL1CLKFreq>
341875b0:	fbb0 f0f4 	udiv	r0, r0, r4
341875b4:	bd10      	pop	{r4, pc}
341875b6:	2000      	movs	r0, #0
341875b8:	bd10      	pop	{r4, pc}
341875ba:	2000      	movs	r0, #0
341875bc:	bd10      	pop	{r4, pc}
341875be:	2000      	movs	r0, #0
341875c0:	bd10      	pop	{r4, pc}
341875c2:	2000      	movs	r0, #0
341875c4:	bd10      	pop	{r4, pc}
341875c6:	2000      	movs	r0, #0
341875c8:	bd10      	pop	{r4, pc}
341875ca:	2000      	movs	r0, #0
341875cc:	bd10      	pop	{r4, pc}
341875ce:	f7fb fa97 	bl	34182b00 <HAL_RCC_GetSysClockFreq>
341875d2:	4b06      	ldr	r3, [pc, #24]	@ (341875ec <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
341875d4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341875d6:	f3c3 5302 	ubfx	r3, r3, #20, #3
341875da:	40d8      	lsrs	r0, r3
341875dc:	bd10      	pop	{r4, pc}
341875de:	bf00      	nop
341875e0:	00bb8000 	.word	0x00bb8000
341875e4:	02dc6c00 	.word	0x02dc6c00
341875e8:	003d0900 	.word	0x003d0900
341875ec:	56028000 	.word	0x56028000

341875f0 <HAL_UART_Transmit>:
341875f0:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341875f4:	4698      	mov	r8, r3
341875f6:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
341875fa:	2b20      	cmp	r3, #32
341875fc:	d16d      	bne.n	341876da <HAL_UART_Transmit+0xea>
341875fe:	460f      	mov	r7, r1
34187600:	b109      	cbz	r1, 34187606 <HAL_UART_Transmit+0x16>
34187602:	4616      	mov	r6, r2
34187604:	b912      	cbnz	r2, 3418760c <HAL_UART_Transmit+0x1c>
34187606:	2001      	movs	r0, #1
34187608:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418760c:	2321      	movs	r3, #33	@ 0x21
3418760e:	f04f 0900 	mov.w	r9, #0
34187612:	4604      	mov	r4, r0
34187614:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
34187618:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
3418761c:	f7fa f80c 	bl	34181638 <HAL_GetTick>
34187620:	68a3      	ldr	r3, [r4, #8]
34187622:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
34187626:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
3418762a:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
3418762e:	4605      	mov	r5, r0
34187630:	464e      	mov	r6, r9
34187632:	d055      	beq.n	341876e0 <HAL_UART_Transmit+0xf0>
34187634:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187638:	6823      	ldr	r3, [r4, #0]
3418763a:	b292      	uxth	r2, r2
3418763c:	b342      	cbz	r2, 34187690 <HAL_UART_Transmit+0xa0>
3418763e:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187642:	d03d      	beq.n	341876c0 <HAL_UART_Transmit+0xd0>
34187644:	f1b8 0f00 	cmp.w	r8, #0
34187648:	d057      	beq.n	341876fa <HAL_UART_Transmit+0x10a>
3418764a:	69da      	ldr	r2, [r3, #28]
3418764c:	0612      	lsls	r2, r2, #24
3418764e:	d409      	bmi.n	34187664 <HAL_UART_Transmit+0x74>
34187650:	f7f9 fff2 	bl	34181638 <HAL_GetTick>
34187654:	1b40      	subs	r0, r0, r5
34187656:	4580      	cmp	r8, r0
34187658:	d354      	bcc.n	34187704 <HAL_UART_Transmit+0x114>
3418765a:	6823      	ldr	r3, [r4, #0]
3418765c:	681a      	ldr	r2, [r3, #0]
3418765e:	69da      	ldr	r2, [r3, #28]
34187660:	0612      	lsls	r2, r2, #24
34187662:	d5f5      	bpl.n	34187650 <HAL_UART_Transmit+0x60>
34187664:	2f00      	cmp	r7, #0
34187666:	d032      	beq.n	341876ce <HAL_UART_Transmit+0xde>
34187668:	f817 2b01 	ldrb.w	r2, [r7], #1
3418766c:	629a      	str	r2, [r3, #40]	@ 0x28
3418766e:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
34187672:	f002 0221 	and.w	r2, r2, #33	@ 0x21
34187676:	2a21      	cmp	r2, #33	@ 0x21
34187678:	d1c5      	bne.n	34187606 <HAL_UART_Transmit+0x16>
3418767a:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
3418767e:	3a01      	subs	r2, #1
34187680:	b292      	uxth	r2, r2
34187682:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
34187686:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
3418768a:	b292      	uxth	r2, r2
3418768c:	2a00      	cmp	r2, #0
3418768e:	d1d6      	bne.n	3418763e <HAL_UART_Transmit+0x4e>
34187690:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187694:	d02a      	beq.n	341876ec <HAL_UART_Transmit+0xfc>
34187696:	f1b8 0f00 	cmp.w	r8, #0
3418769a:	d039      	beq.n	34187710 <HAL_UART_Transmit+0x120>
3418769c:	69db      	ldr	r3, [r3, #28]
3418769e:	0659      	lsls	r1, r3, #25
341876a0:	d409      	bmi.n	341876b6 <HAL_UART_Transmit+0xc6>
341876a2:	f7f9 ffc9 	bl	34181638 <HAL_GetTick>
341876a6:	1b43      	subs	r3, r0, r5
341876a8:	4598      	cmp	r8, r3
341876aa:	d32b      	bcc.n	34187704 <HAL_UART_Transmit+0x114>
341876ac:	6823      	ldr	r3, [r4, #0]
341876ae:	681a      	ldr	r2, [r3, #0]
341876b0:	69db      	ldr	r3, [r3, #28]
341876b2:	0659      	lsls	r1, r3, #25
341876b4:	d5f5      	bpl.n	341876a2 <HAL_UART_Transmit+0xb2>
341876b6:	2320      	movs	r3, #32
341876b8:	2000      	movs	r0, #0
341876ba:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341876be:	e7a3      	b.n	34187608 <HAL_UART_Transmit+0x18>
341876c0:	69da      	ldr	r2, [r3, #28]
341876c2:	0610      	lsls	r0, r2, #24
341876c4:	d4ce      	bmi.n	34187664 <HAL_UART_Transmit+0x74>
341876c6:	69da      	ldr	r2, [r3, #28]
341876c8:	0610      	lsls	r0, r2, #24
341876ca:	d5f9      	bpl.n	341876c0 <HAL_UART_Transmit+0xd0>
341876cc:	e7ca      	b.n	34187664 <HAL_UART_Transmit+0x74>
341876ce:	f836 2b02 	ldrh.w	r2, [r6], #2
341876d2:	f3c2 0208 	ubfx	r2, r2, #0, #9
341876d6:	629a      	str	r2, [r3, #40]	@ 0x28
341876d8:	e7c9      	b.n	3418766e <HAL_UART_Transmit+0x7e>
341876da:	2002      	movs	r0, #2
341876dc:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341876e0:	6923      	ldr	r3, [r4, #16]
341876e2:	2b00      	cmp	r3, #0
341876e4:	d1a6      	bne.n	34187634 <HAL_UART_Transmit+0x44>
341876e6:	463e      	mov	r6, r7
341876e8:	461f      	mov	r7, r3
341876ea:	e7a3      	b.n	34187634 <HAL_UART_Transmit+0x44>
341876ec:	69da      	ldr	r2, [r3, #28]
341876ee:	0652      	lsls	r2, r2, #25
341876f0:	d4e1      	bmi.n	341876b6 <HAL_UART_Transmit+0xc6>
341876f2:	69da      	ldr	r2, [r3, #28]
341876f4:	0652      	lsls	r2, r2, #25
341876f6:	d4de      	bmi.n	341876b6 <HAL_UART_Transmit+0xc6>
341876f8:	e7f8      	b.n	341876ec <HAL_UART_Transmit+0xfc>
341876fa:	69da      	ldr	r2, [r3, #28]
341876fc:	0611      	lsls	r1, r2, #24
341876fe:	d4b1      	bmi.n	34187664 <HAL_UART_Transmit+0x74>
34187700:	f7f9 ff9a 	bl	34181638 <HAL_GetTick>
34187704:	2320      	movs	r3, #32
34187706:	2003      	movs	r0, #3
34187708:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418770c:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187710:	69db      	ldr	r3, [r3, #28]
34187712:	065b      	lsls	r3, r3, #25
34187714:	d5f4      	bpl.n	34187700 <HAL_UART_Transmit+0x110>
34187716:	e7ce      	b.n	341876b6 <HAL_UART_Transmit+0xc6>

34187718 <UART_AdvFeatureConfig>:
34187718:	6a83      	ldr	r3, [r0, #40]	@ 0x28
3418771a:	b410      	push	{r4}
3418771c:	071a      	lsls	r2, r3, #28
3418771e:	d506      	bpl.n	3418772e <UART_AdvFeatureConfig+0x16>
34187720:	6801      	ldr	r1, [r0, #0]
34187722:	6b84      	ldr	r4, [r0, #56]	@ 0x38
34187724:	684a      	ldr	r2, [r1, #4]
34187726:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
3418772a:	4322      	orrs	r2, r4
3418772c:	604a      	str	r2, [r1, #4]
3418772e:	07dc      	lsls	r4, r3, #31
34187730:	d506      	bpl.n	34187740 <UART_AdvFeatureConfig+0x28>
34187732:	6801      	ldr	r1, [r0, #0]
34187734:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
34187736:	684a      	ldr	r2, [r1, #4]
34187738:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
3418773c:	4322      	orrs	r2, r4
3418773e:	604a      	str	r2, [r1, #4]
34187740:	0799      	lsls	r1, r3, #30
34187742:	d506      	bpl.n	34187752 <UART_AdvFeatureConfig+0x3a>
34187744:	6801      	ldr	r1, [r0, #0]
34187746:	6b04      	ldr	r4, [r0, #48]	@ 0x30
34187748:	684a      	ldr	r2, [r1, #4]
3418774a:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
3418774e:	4322      	orrs	r2, r4
34187750:	604a      	str	r2, [r1, #4]
34187752:	075a      	lsls	r2, r3, #29
34187754:	d506      	bpl.n	34187764 <UART_AdvFeatureConfig+0x4c>
34187756:	6801      	ldr	r1, [r0, #0]
34187758:	6b44      	ldr	r4, [r0, #52]	@ 0x34
3418775a:	684a      	ldr	r2, [r1, #4]
3418775c:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
34187760:	4322      	orrs	r2, r4
34187762:	604a      	str	r2, [r1, #4]
34187764:	06dc      	lsls	r4, r3, #27
34187766:	d506      	bpl.n	34187776 <UART_AdvFeatureConfig+0x5e>
34187768:	6801      	ldr	r1, [r0, #0]
3418776a:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
3418776c:	688a      	ldr	r2, [r1, #8]
3418776e:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
34187772:	4322      	orrs	r2, r4
34187774:	608a      	str	r2, [r1, #8]
34187776:	0699      	lsls	r1, r3, #26
34187778:	d506      	bpl.n	34187788 <UART_AdvFeatureConfig+0x70>
3418777a:	6801      	ldr	r1, [r0, #0]
3418777c:	6c04      	ldr	r4, [r0, #64]	@ 0x40
3418777e:	688a      	ldr	r2, [r1, #8]
34187780:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
34187784:	4322      	orrs	r2, r4
34187786:	608a      	str	r2, [r1, #8]
34187788:	065a      	lsls	r2, r3, #25
3418778a:	d50a      	bpl.n	341877a2 <UART_AdvFeatureConfig+0x8a>
3418778c:	6801      	ldr	r1, [r0, #0]
3418778e:	6c44      	ldr	r4, [r0, #68]	@ 0x44
34187790:	684a      	ldr	r2, [r1, #4]
34187792:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
34187796:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
3418779a:	ea42 0204 	orr.w	r2, r2, r4
3418779e:	604a      	str	r2, [r1, #4]
341877a0:	d00b      	beq.n	341877ba <UART_AdvFeatureConfig+0xa2>
341877a2:	061b      	lsls	r3, r3, #24
341877a4:	d506      	bpl.n	341877b4 <UART_AdvFeatureConfig+0x9c>
341877a6:	6802      	ldr	r2, [r0, #0]
341877a8:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
341877aa:	6853      	ldr	r3, [r2, #4]
341877ac:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
341877b0:	430b      	orrs	r3, r1
341877b2:	6053      	str	r3, [r2, #4]
341877b4:	f85d 4b04 	ldr.w	r4, [sp], #4
341877b8:	4770      	bx	lr
341877ba:	684a      	ldr	r2, [r1, #4]
341877bc:	6c84      	ldr	r4, [r0, #72]	@ 0x48
341877be:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
341877c2:	4322      	orrs	r2, r4
341877c4:	604a      	str	r2, [r1, #4]
341877c6:	e7ec      	b.n	341877a2 <UART_AdvFeatureConfig+0x8a>

341877c8 <UART_CheckIdleState>:
341877c8:	b538      	push	{r3, r4, r5, lr}
341877ca:	2300      	movs	r3, #0
341877cc:	4604      	mov	r4, r0
341877ce:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
341877d2:	f7f9 ff31 	bl	34181638 <HAL_GetTick>
341877d6:	6821      	ldr	r1, [r4, #0]
341877d8:	4605      	mov	r5, r0
341877da:	680b      	ldr	r3, [r1, #0]
341877dc:	071b      	lsls	r3, r3, #28
341877de:	d40f      	bmi.n	34187800 <UART_CheckIdleState+0x38>
341877e0:	680b      	ldr	r3, [r1, #0]
341877e2:	075a      	lsls	r2, r3, #29
341877e4:	d431      	bmi.n	3418784a <UART_CheckIdleState+0x82>
341877e6:	2300      	movs	r3, #0
341877e8:	2220      	movs	r2, #32
341877ea:	4618      	mov	r0, r3
341877ec:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
341877f0:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
341877f4:	66e3      	str	r3, [r4, #108]	@ 0x6c
341877f6:	6723      	str	r3, [r4, #112]	@ 0x70
341877f8:	2300      	movs	r3, #0
341877fa:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
341877fe:	bd38      	pop	{r3, r4, r5, pc}
34187800:	69cb      	ldr	r3, [r1, #28]
34187802:	0298      	lsls	r0, r3, #10
34187804:	d4ec      	bmi.n	341877e0 <UART_CheckIdleState+0x18>
34187806:	e00b      	b.n	34187820 <UART_CheckIdleState+0x58>
34187808:	681a      	ldr	r2, [r3, #0]
3418780a:	0752      	lsls	r2, r2, #29
3418780c:	d505      	bpl.n	3418781a <UART_CheckIdleState+0x52>
3418780e:	69da      	ldr	r2, [r3, #28]
34187810:	0710      	lsls	r0, r2, #28
34187812:	d44b      	bmi.n	341878ac <UART_CheckIdleState+0xe4>
34187814:	69da      	ldr	r2, [r3, #28]
34187816:	0512      	lsls	r2, r2, #20
34187818:	d476      	bmi.n	34187908 <UART_CheckIdleState+0x140>
3418781a:	69db      	ldr	r3, [r3, #28]
3418781c:	0298      	lsls	r0, r3, #10
3418781e:	d4df      	bmi.n	341877e0 <UART_CheckIdleState+0x18>
34187820:	f7f9 ff0a 	bl	34181638 <HAL_GetTick>
34187824:	6823      	ldr	r3, [r4, #0]
34187826:	1b42      	subs	r2, r0, r5
34187828:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
3418782c:	4619      	mov	r1, r3
3418782e:	d3eb      	bcc.n	34187808 <UART_CheckIdleState+0x40>
34187830:	e853 2f00 	ldrex	r2, [r3]
34187834:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
34187838:	e843 2100 	strex	r1, r2, [r3]
3418783c:	2900      	cmp	r1, #0
3418783e:	d1f7      	bne.n	34187830 <UART_CheckIdleState+0x68>
34187840:	2320      	movs	r3, #32
34187842:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187846:	2003      	movs	r0, #3
34187848:	e7d6      	b.n	341877f8 <UART_CheckIdleState+0x30>
3418784a:	69cb      	ldr	r3, [r1, #28]
3418784c:	025b      	lsls	r3, r3, #9
3418784e:	d4ca      	bmi.n	341877e6 <UART_CheckIdleState+0x1e>
34187850:	e00d      	b.n	3418786e <UART_CheckIdleState+0xa6>
34187852:	681a      	ldr	r2, [r3, #0]
34187854:	0750      	lsls	r0, r2, #29
34187856:	d507      	bpl.n	34187868 <UART_CheckIdleState+0xa0>
34187858:	69da      	ldr	r2, [r3, #28]
3418785a:	0711      	lsls	r1, r2, #28
3418785c:	f100 8082 	bmi.w	34187964 <UART_CheckIdleState+0x19c>
34187860:	69da      	ldr	r2, [r3, #28]
34187862:	0512      	lsls	r2, r2, #20
34187864:	f100 80ac 	bmi.w	341879c0 <UART_CheckIdleState+0x1f8>
34187868:	69db      	ldr	r3, [r3, #28]
3418786a:	025b      	lsls	r3, r3, #9
3418786c:	d4bb      	bmi.n	341877e6 <UART_CheckIdleState+0x1e>
3418786e:	f7f9 fee3 	bl	34181638 <HAL_GetTick>
34187872:	1b43      	subs	r3, r0, r5
34187874:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34187878:	6823      	ldr	r3, [r4, #0]
3418787a:	d3ea      	bcc.n	34187852 <UART_CheckIdleState+0x8a>
3418787c:	e853 2f00 	ldrex	r2, [r3]
34187880:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187884:	e843 2100 	strex	r1, r2, [r3]
34187888:	2900      	cmp	r1, #0
3418788a:	d1f7      	bne.n	3418787c <UART_CheckIdleState+0xb4>
3418788c:	f103 0208 	add.w	r2, r3, #8
34187890:	e852 2f00 	ldrex	r2, [r2]
34187894:	f022 0201 	bic.w	r2, r2, #1
34187898:	f103 0008 	add.w	r0, r3, #8
3418789c:	e840 2100 	strex	r1, r2, [r0]
341878a0:	2900      	cmp	r1, #0
341878a2:	d1f3      	bne.n	3418788c <UART_CheckIdleState+0xc4>
341878a4:	2320      	movs	r3, #32
341878a6:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
341878aa:	e7cc      	b.n	34187846 <UART_CheckIdleState+0x7e>
341878ac:	2208      	movs	r2, #8
341878ae:	621a      	str	r2, [r3, #32]
341878b0:	e853 2f00 	ldrex	r2, [r3]
341878b4:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341878b8:	e843 2100 	strex	r1, r2, [r3]
341878bc:	2900      	cmp	r1, #0
341878be:	d1f7      	bne.n	341878b0 <UART_CheckIdleState+0xe8>
341878c0:	4856      	ldr	r0, [pc, #344]	@ (34187a1c <UART_CheckIdleState+0x254>)
341878c2:	f103 0208 	add.w	r2, r3, #8
341878c6:	e852 2f00 	ldrex	r2, [r2]
341878ca:	4002      	ands	r2, r0
341878cc:	f103 0508 	add.w	r5, r3, #8
341878d0:	e845 2100 	strex	r1, r2, [r5]
341878d4:	2900      	cmp	r1, #0
341878d6:	d1f4      	bne.n	341878c2 <UART_CheckIdleState+0xfa>
341878d8:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341878da:	2a01      	cmp	r2, #1
341878dc:	d00b      	beq.n	341878f6 <UART_CheckIdleState+0x12e>
341878de:	2200      	movs	r2, #0
341878e0:	2020      	movs	r0, #32
341878e2:	2108      	movs	r1, #8
341878e4:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
341878e8:	6762      	str	r2, [r4, #116]	@ 0x74
341878ea:	66e2      	str	r2, [r4, #108]	@ 0x6c
341878ec:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341878f0:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341878f4:	e79c      	b.n	34187830 <UART_CheckIdleState+0x68>
341878f6:	e853 2f00 	ldrex	r2, [r3]
341878fa:	f022 0210 	bic.w	r2, r2, #16
341878fe:	e843 2100 	strex	r1, r2, [r3]
34187902:	2900      	cmp	r1, #0
34187904:	d1f7      	bne.n	341878f6 <UART_CheckIdleState+0x12e>
34187906:	e7ea      	b.n	341878de <UART_CheckIdleState+0x116>
34187908:	f44f 6200 	mov.w	r2, #2048	@ 0x800
3418790c:	621a      	str	r2, [r3, #32]
3418790e:	e853 2f00 	ldrex	r2, [r3]
34187912:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187916:	e843 2100 	strex	r1, r2, [r3]
3418791a:	2900      	cmp	r1, #0
3418791c:	d1f7      	bne.n	3418790e <UART_CheckIdleState+0x146>
3418791e:	483f      	ldr	r0, [pc, #252]	@ (34187a1c <UART_CheckIdleState+0x254>)
34187920:	f103 0208 	add.w	r2, r3, #8
34187924:	e852 2f00 	ldrex	r2, [r2]
34187928:	4002      	ands	r2, r0
3418792a:	f103 0508 	add.w	r5, r3, #8
3418792e:	e845 2100 	strex	r1, r2, [r5]
34187932:	2900      	cmp	r1, #0
34187934:	d1f4      	bne.n	34187920 <UART_CheckIdleState+0x158>
34187936:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187938:	2a01      	cmp	r2, #1
3418793a:	d00a      	beq.n	34187952 <UART_CheckIdleState+0x18a>
3418793c:	2200      	movs	r2, #0
3418793e:	2120      	movs	r1, #32
34187940:	6762      	str	r2, [r4, #116]	@ 0x74
34187942:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34187946:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
3418794a:	66e2      	str	r2, [r4, #108]	@ 0x6c
3418794c:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187950:	e76e      	b.n	34187830 <UART_CheckIdleState+0x68>
34187952:	e853 2f00 	ldrex	r2, [r3]
34187956:	f022 0210 	bic.w	r2, r2, #16
3418795a:	e843 2100 	strex	r1, r2, [r3]
3418795e:	2900      	cmp	r1, #0
34187960:	d1f7      	bne.n	34187952 <UART_CheckIdleState+0x18a>
34187962:	e7eb      	b.n	3418793c <UART_CheckIdleState+0x174>
34187964:	2208      	movs	r2, #8
34187966:	621a      	str	r2, [r3, #32]
34187968:	e853 2f00 	ldrex	r2, [r3]
3418796c:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187970:	e843 2100 	strex	r1, r2, [r3]
34187974:	2900      	cmp	r1, #0
34187976:	d1f7      	bne.n	34187968 <UART_CheckIdleState+0x1a0>
34187978:	4828      	ldr	r0, [pc, #160]	@ (34187a1c <UART_CheckIdleState+0x254>)
3418797a:	f103 0208 	add.w	r2, r3, #8
3418797e:	e852 2f00 	ldrex	r2, [r2]
34187982:	4002      	ands	r2, r0
34187984:	f103 0508 	add.w	r5, r3, #8
34187988:	e845 2100 	strex	r1, r2, [r5]
3418798c:	2900      	cmp	r1, #0
3418798e:	d1f4      	bne.n	3418797a <UART_CheckIdleState+0x1b2>
34187990:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187992:	2a01      	cmp	r2, #1
34187994:	d00b      	beq.n	341879ae <UART_CheckIdleState+0x1e6>
34187996:	2200      	movs	r2, #0
34187998:	2020      	movs	r0, #32
3418799a:	2108      	movs	r1, #8
3418799c:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
341879a0:	6762      	str	r2, [r4, #116]	@ 0x74
341879a2:	66e2      	str	r2, [r4, #108]	@ 0x6c
341879a4:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341879a8:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341879ac:	e766      	b.n	3418787c <UART_CheckIdleState+0xb4>
341879ae:	e853 2f00 	ldrex	r2, [r3]
341879b2:	f022 0210 	bic.w	r2, r2, #16
341879b6:	e843 2100 	strex	r1, r2, [r3]
341879ba:	2900      	cmp	r1, #0
341879bc:	d1f7      	bne.n	341879ae <UART_CheckIdleState+0x1e6>
341879be:	e7ea      	b.n	34187996 <UART_CheckIdleState+0x1ce>
341879c0:	f44f 6200 	mov.w	r2, #2048	@ 0x800
341879c4:	621a      	str	r2, [r3, #32]
341879c6:	e853 2f00 	ldrex	r2, [r3]
341879ca:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341879ce:	e843 2100 	strex	r1, r2, [r3]
341879d2:	2900      	cmp	r1, #0
341879d4:	d1f7      	bne.n	341879c6 <UART_CheckIdleState+0x1fe>
341879d6:	4811      	ldr	r0, [pc, #68]	@ (34187a1c <UART_CheckIdleState+0x254>)
341879d8:	f103 0208 	add.w	r2, r3, #8
341879dc:	e852 2f00 	ldrex	r2, [r2]
341879e0:	4002      	ands	r2, r0
341879e2:	f103 0508 	add.w	r5, r3, #8
341879e6:	e845 2100 	strex	r1, r2, [r5]
341879ea:	2900      	cmp	r1, #0
341879ec:	d1f4      	bne.n	341879d8 <UART_CheckIdleState+0x210>
341879ee:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341879f0:	2a01      	cmp	r2, #1
341879f2:	d00a      	beq.n	34187a0a <UART_CheckIdleState+0x242>
341879f4:	2200      	movs	r2, #0
341879f6:	2120      	movs	r1, #32
341879f8:	6762      	str	r2, [r4, #116]	@ 0x74
341879fa:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
341879fe:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187a02:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187a04:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187a08:	e738      	b.n	3418787c <UART_CheckIdleState+0xb4>
34187a0a:	e853 2f00 	ldrex	r2, [r3]
34187a0e:	f022 0210 	bic.w	r2, r2, #16
34187a12:	e843 2100 	strex	r1, r2, [r3]
34187a16:	2900      	cmp	r1, #0
34187a18:	d1f7      	bne.n	34187a0a <UART_CheckIdleState+0x242>
34187a1a:	e7eb      	b.n	341879f4 <UART_CheckIdleState+0x22c>
34187a1c:	effffffe 	.word	0xeffffffe

34187a20 <HAL_UART_Init>:
34187a20:	2800      	cmp	r0, #0
34187a22:	f000 80e2 	beq.w	34187bea <HAL_UART_Init+0x1ca>
34187a26:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187a2a:	b570      	push	{r4, r5, r6, lr}
34187a2c:	4604      	mov	r4, r0
34187a2e:	2b00      	cmp	r3, #0
34187a30:	d061      	beq.n	34187af6 <HAL_UART_Init+0xd6>
34187a32:	2324      	movs	r3, #36	@ 0x24
34187a34:	6825      	ldr	r5, [r4, #0]
34187a36:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187a3a:	682b      	ldr	r3, [r5, #0]
34187a3c:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34187a3e:	f023 0301 	bic.w	r3, r3, #1
34187a42:	602b      	str	r3, [r5, #0]
34187a44:	2a00      	cmp	r2, #0
34187a46:	d152      	bne.n	34187aee <HAL_UART_Init+0xce>
34187a48:	6926      	ldr	r6, [r4, #16]
34187a4a:	68a3      	ldr	r3, [r4, #8]
34187a4c:	6961      	ldr	r1, [r4, #20]
34187a4e:	4333      	orrs	r3, r6
34187a50:	6828      	ldr	r0, [r5, #0]
34187a52:	69e2      	ldr	r2, [r4, #28]
34187a54:	430b      	orrs	r3, r1
34187a56:	499a      	ldr	r1, [pc, #616]	@ (34187cc0 <HAL_UART_Init+0x2a0>)
34187a58:	4313      	orrs	r3, r2
34187a5a:	4001      	ands	r1, r0
34187a5c:	430b      	orrs	r3, r1
34187a5e:	602b      	str	r3, [r5, #0]
34187a60:	686b      	ldr	r3, [r5, #4]
34187a62:	68e0      	ldr	r0, [r4, #12]
34187a64:	4997      	ldr	r1, [pc, #604]	@ (34187cc4 <HAL_UART_Init+0x2a4>)
34187a66:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
34187a6a:	4303      	orrs	r3, r0
34187a6c:	428d      	cmp	r5, r1
34187a6e:	606b      	str	r3, [r5, #4]
34187a70:	6a66      	ldr	r6, [r4, #36]	@ 0x24
34187a72:	69a3      	ldr	r3, [r4, #24]
34187a74:	f000 8113 	beq.w	34187c9e <HAL_UART_Init+0x27e>
34187a78:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
34187a7c:	428d      	cmp	r5, r1
34187a7e:	f000 80b9 	beq.w	34187bf4 <HAL_UART_Init+0x1d4>
34187a82:	68a9      	ldr	r1, [r5, #8]
34187a84:	6a20      	ldr	r0, [r4, #32]
34187a86:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
34187a8a:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
34187a8e:	4303      	orrs	r3, r0
34187a90:	430b      	orrs	r3, r1
34187a92:	60ab      	str	r3, [r5, #8]
34187a94:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187a96:	498c      	ldr	r1, [pc, #560]	@ (34187cc8 <HAL_UART_Init+0x2a8>)
34187a98:	f023 030f 	bic.w	r3, r3, #15
34187a9c:	4333      	orrs	r3, r6
34187a9e:	428d      	cmp	r5, r1
34187aa0:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187aa2:	d02d      	beq.n	34187b00 <HAL_UART_Init+0xe0>
34187aa4:	4b89      	ldr	r3, [pc, #548]	@ (34187ccc <HAL_UART_Init+0x2ac>)
34187aa6:	429d      	cmp	r5, r3
34187aa8:	d065      	beq.n	34187b76 <HAL_UART_Init+0x156>
34187aaa:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187aae:	429d      	cmp	r5, r3
34187ab0:	f000 8098 	beq.w	34187be4 <HAL_UART_Init+0x1c4>
34187ab4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187ab8:	429d      	cmp	r5, r3
34187aba:	f000 8088 	beq.w	34187bce <HAL_UART_Init+0x1ae>
34187abe:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
34187ac2:	f000 8094 	beq.w	34187bee <HAL_UART_Init+0x1ce>
34187ac6:	4b82      	ldr	r3, [pc, #520]	@ (34187cd0 <HAL_UART_Init+0x2b0>)
34187ac8:	429d      	cmp	r5, r3
34187aca:	f000 80da 	beq.w	34187c82 <HAL_UART_Init+0x262>
34187ace:	4b81      	ldr	r3, [pc, #516]	@ (34187cd4 <HAL_UART_Init+0x2b4>)
34187ad0:	429d      	cmp	r5, r3
34187ad2:	f000 80cc 	beq.w	34187c6e <HAL_UART_Init+0x24e>
34187ad6:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187ada:	429d      	cmp	r5, r3
34187adc:	f000 80d4 	beq.w	34187c88 <HAL_UART_Init+0x268>
34187ae0:	4b7d      	ldr	r3, [pc, #500]	@ (34187cd8 <HAL_UART_Init+0x2b8>)
34187ae2:	429d      	cmp	r5, r3
34187ae4:	f040 80d3 	bne.w	34187c8e <HAL_UART_Init+0x26e>
34187ae8:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
34187aec:	e00a      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187aee:	4620      	mov	r0, r4
34187af0:	f7ff fe12 	bl	34187718 <UART_AdvFeatureConfig>
34187af4:	e7a8      	b.n	34187a48 <HAL_UART_Init+0x28>
34187af6:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
34187afa:	f000 f9dd 	bl	34187eb8 <HAL_UART_MspInit>
34187afe:	e798      	b.n	34187a32 <HAL_UART_Init+0x12>
34187b00:	f44f 7180 	mov.w	r1, #256	@ 0x100
34187b04:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187b08:	f04f 0000 	mov.w	r0, #0
34187b0c:	d03a      	beq.n	34187b84 <HAL_UART_Init+0x164>
34187b0e:	f7fe fcf3 	bl	341864f8 <HAL_RCCEx_GetPeriphCLKFreq>
34187b12:	b1c8      	cbz	r0, 34187b48 <HAL_UART_Init+0x128>
34187b14:	4a71      	ldr	r2, [pc, #452]	@ (34187cdc <HAL_UART_Init+0x2bc>)
34187b16:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187b18:	6863      	ldr	r3, [r4, #4]
34187b1a:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187b1e:	f64f 72ef 	movw	r2, #65519	@ 0xffef
34187b22:	fbb0 f0f1 	udiv	r0, r0, r1
34187b26:	eb00 0053 	add.w	r0, r0, r3, lsr #1
34187b2a:	fbb0 f0f3 	udiv	r0, r0, r3
34187b2e:	f1a0 0310 	sub.w	r3, r0, #16
34187b32:	4293      	cmp	r3, r2
34187b34:	d84e      	bhi.n	34187bd4 <HAL_UART_Init+0x1b4>
34187b36:	2200      	movs	r2, #0
34187b38:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
34187b3c:	6823      	ldr	r3, [r4, #0]
34187b3e:	60d8      	str	r0, [r3, #12]
34187b40:	6762      	str	r2, [r4, #116]	@ 0x74
34187b42:	66a1      	str	r1, [r4, #104]	@ 0x68
34187b44:	67a2      	str	r2, [r4, #120]	@ 0x78
34187b46:	e005      	b.n	34187b54 <HAL_UART_Init+0x134>
34187b48:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187b4c:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187b50:	6823      	ldr	r3, [r4, #0]
34187b52:	66a2      	str	r2, [r4, #104]	@ 0x68
34187b54:	685a      	ldr	r2, [r3, #4]
34187b56:	4620      	mov	r0, r4
34187b58:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34187b5c:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
34187b60:	605a      	str	r2, [r3, #4]
34187b62:	689a      	ldr	r2, [r3, #8]
34187b64:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
34187b68:	609a      	str	r2, [r3, #8]
34187b6a:	681a      	ldr	r2, [r3, #0]
34187b6c:	f042 0201 	orr.w	r2, r2, #1
34187b70:	601a      	str	r2, [r3, #0]
34187b72:	f7ff be29 	b.w	341877c8 <UART_CheckIdleState>
34187b76:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187b7a:	f44f 7100 	mov.w	r1, #512	@ 0x200
34187b7e:	f04f 0000 	mov.w	r0, #0
34187b82:	d1c4      	bne.n	34187b0e <HAL_UART_Init+0xee>
34187b84:	f7fe fcb8 	bl	341864f8 <HAL_RCCEx_GetPeriphCLKFreq>
34187b88:	2800      	cmp	r0, #0
34187b8a:	d0dd      	beq.n	34187b48 <HAL_UART_Init+0x128>
34187b8c:	4a53      	ldr	r2, [pc, #332]	@ (34187cdc <HAL_UART_Init+0x2bc>)
34187b8e:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187b90:	6863      	ldr	r3, [r4, #4]
34187b92:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187b96:	085a      	lsrs	r2, r3, #1
34187b98:	fbb0 f0f1 	udiv	r0, r0, r1
34187b9c:	eb02 0240 	add.w	r2, r2, r0, lsl #1
34187ba0:	fbb2 f2f3 	udiv	r2, r2, r3
34187ba4:	f64f 71ef 	movw	r1, #65519	@ 0xffef
34187ba8:	f1a2 0310 	sub.w	r3, r2, #16
34187bac:	428b      	cmp	r3, r1
34187bae:	d811      	bhi.n	34187bd4 <HAL_UART_Init+0x1b4>
34187bb0:	2000      	movs	r0, #0
34187bb2:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
34187bb6:	f022 010f 	bic.w	r1, r2, #15
34187bba:	6823      	ldr	r3, [r4, #0]
34187bbc:	b289      	uxth	r1, r1
34187bbe:	f3c2 0242 	ubfx	r2, r2, #1, #3
34187bc2:	430a      	orrs	r2, r1
34187bc4:	60da      	str	r2, [r3, #12]
34187bc6:	6760      	str	r0, [r4, #116]	@ 0x74
34187bc8:	66a5      	str	r5, [r4, #104]	@ 0x68
34187bca:	67a0      	str	r0, [r4, #120]	@ 0x78
34187bcc:	e7c2      	b.n	34187b54 <HAL_UART_Init+0x134>
34187bce:	f44f 6100 	mov.w	r1, #2048	@ 0x800
34187bd2:	e797      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187bd4:	2300      	movs	r3, #0
34187bd6:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187bda:	2001      	movs	r0, #1
34187bdc:	6763      	str	r3, [r4, #116]	@ 0x74
34187bde:	66a2      	str	r2, [r4, #104]	@ 0x68
34187be0:	67a3      	str	r3, [r4, #120]	@ 0x78
34187be2:	bd70      	pop	{r4, r5, r6, pc}
34187be4:	f44f 6180 	mov.w	r1, #1024	@ 0x400
34187be8:	e78c      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187bea:	2001      	movs	r0, #1
34187bec:	4770      	bx	lr
34187bee:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
34187bf2:	e787      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187bf4:	2000      	movs	r0, #0
34187bf6:	2100      	movs	r1, #0
34187bf8:	68aa      	ldr	r2, [r5, #8]
34187bfa:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187bfe:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187c02:	431a      	orrs	r2, r3
34187c04:	60aa      	str	r2, [r5, #8]
34187c06:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187c08:	f023 030f 	bic.w	r3, r3, #15
34187c0c:	4333      	orrs	r3, r6
34187c0e:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187c10:	f7fe fc72 	bl	341864f8 <HAL_RCCEx_GetPeriphCLKFreq>
34187c14:	b370      	cbz	r0, 34187c74 <HAL_UART_Init+0x254>
34187c16:	4b31      	ldr	r3, [pc, #196]	@ (34187cdc <HAL_UART_Init+0x2bc>)
34187c18:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34187c1a:	6865      	ldr	r5, [r4, #4]
34187c1c:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
34187c20:	eb05 0345 	add.w	r3, r5, r5, lsl #1
34187c24:	fbb0 f1f2 	udiv	r1, r0, r2
34187c28:	4299      	cmp	r1, r3
34187c2a:	d3d3      	bcc.n	34187bd4 <HAL_UART_Init+0x1b4>
34187c2c:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
34187c30:	d8d0      	bhi.n	34187bd4 <HAL_UART_Init+0x1b4>
34187c32:	2300      	movs	r3, #0
34187c34:	4619      	mov	r1, r3
34187c36:	f7f8 fdab 	bl	34180790 <__aeabi_uldivmod>
34187c3a:	0869      	lsrs	r1, r5, #1
34187c3c:	4603      	mov	r3, r0
34187c3e:	f44f 7680 	mov.w	r6, #256	@ 0x100
34187c42:	4608      	mov	r0, r1
34187c44:	2100      	movs	r1, #0
34187c46:	462a      	mov	r2, r5
34187c48:	fbe3 0106 	umlal	r0, r1, r3, r6
34187c4c:	2300      	movs	r3, #0
34187c4e:	f7f8 fd9f 	bl	34180790 <__aeabi_uldivmod>
34187c52:	4b23      	ldr	r3, [pc, #140]	@ (34187ce0 <HAL_UART_Init+0x2c0>)
34187c54:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
34187c58:	429a      	cmp	r2, r3
34187c5a:	d8bb      	bhi.n	34187bd4 <HAL_UART_Init+0x1b4>
34187c5c:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187c60:	2100      	movs	r1, #0
34187c62:	6823      	ldr	r3, [r4, #0]
34187c64:	60d8      	str	r0, [r3, #12]
34187c66:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
34187c6a:	66a2      	str	r2, [r4, #104]	@ 0x68
34187c6c:	e772      	b.n	34187b54 <HAL_UART_Init+0x134>
34187c6e:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
34187c72:	e747      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187c74:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187c78:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187c7c:	6823      	ldr	r3, [r4, #0]
34187c7e:	66a2      	str	r2, [r4, #104]	@ 0x68
34187c80:	e768      	b.n	34187b54 <HAL_UART_Init+0x134>
34187c82:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
34187c86:	e73d      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187c88:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
34187c8c:	e73a      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187c8e:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
34187c92:	1a69      	subs	r1, r5, r1
34187c94:	fab1 f181 	clz	r1, r1
34187c98:	0949      	lsrs	r1, r1, #5
34187c9a:	0449      	lsls	r1, r1, #17
34187c9c:	e732      	b.n	34187b04 <HAL_UART_Init+0xe4>
34187c9e:	68aa      	ldr	r2, [r5, #8]
34187ca0:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
34187ca4:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187ca8:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187cac:	431a      	orrs	r2, r3
34187cae:	60aa      	str	r2, [r5, #8]
34187cb0:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187cb2:	2100      	movs	r1, #0
34187cb4:	f023 030f 	bic.w	r3, r3, #15
34187cb8:	4333      	orrs	r3, r6
34187cba:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187cbc:	e7a8      	b.n	34187c10 <HAL_UART_Init+0x1f0>
34187cbe:	bf00      	nop
34187cc0:	cfff69f3 	.word	0xcfff69f3
34187cc4:	56000c00 	.word	0x56000c00
34187cc8:	52001000 	.word	0x52001000
34187ccc:	50004400 	.word	0x50004400
34187cd0:	52001400 	.word	0x52001400
34187cd4:	50007800 	.word	0x50007800
34187cd8:	52001800 	.word	0x52001800
34187cdc:	341968c0 	.word	0x341968c0
34187ce0:	000ffcff 	.word	0x000ffcff

34187ce4 <HAL_UARTEx_DisableFifoMode>:
34187ce4:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187ce8:	2a01      	cmp	r2, #1
34187cea:	d017      	beq.n	34187d1c <HAL_UARTEx_DisableFifoMode+0x38>
34187cec:	4603      	mov	r3, r0
34187cee:	2024      	movs	r0, #36	@ 0x24
34187cf0:	2100      	movs	r1, #0
34187cf2:	b430      	push	{r4, r5}
34187cf4:	2520      	movs	r5, #32
34187cf6:	681a      	ldr	r2, [r3, #0]
34187cf8:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187cfc:	6814      	ldr	r4, [r2, #0]
34187cfe:	6810      	ldr	r0, [r2, #0]
34187d00:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
34187d04:	f020 0001 	bic.w	r0, r0, #1
34187d08:	6010      	str	r0, [r2, #0]
34187d0a:	6659      	str	r1, [r3, #100]	@ 0x64
34187d0c:	6014      	str	r4, [r2, #0]
34187d0e:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
34187d12:	4608      	mov	r0, r1
34187d14:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187d18:	bc30      	pop	{r4, r5}
34187d1a:	4770      	bx	lr
34187d1c:	2002      	movs	r0, #2
34187d1e:	4770      	bx	lr

34187d20 <HAL_UARTEx_SetTxFifoThreshold>:
34187d20:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187d24:	2a01      	cmp	r2, #1
34187d26:	d038      	beq.n	34187d9a <HAL_UARTEx_SetTxFifoThreshold+0x7a>
34187d28:	4603      	mov	r3, r0
34187d2a:	2024      	movs	r0, #36	@ 0x24
34187d2c:	681a      	ldr	r2, [r3, #0]
34187d2e:	b570      	push	{r4, r5, r6, lr}
34187d30:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187d34:	6814      	ldr	r4, [r2, #0]
34187d36:	6810      	ldr	r0, [r2, #0]
34187d38:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187d3a:	f020 0001 	bic.w	r0, r0, #1
34187d3e:	6010      	str	r0, [r2, #0]
34187d40:	6890      	ldr	r0, [r2, #8]
34187d42:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
34187d46:	4301      	orrs	r1, r0
34187d48:	6091      	str	r1, [r2, #8]
34187d4a:	b31d      	cbz	r5, 34187d94 <HAL_UARTEx_SetTxFifoThreshold+0x74>
34187d4c:	6891      	ldr	r1, [r2, #8]
34187d4e:	6890      	ldr	r0, [r2, #8]
34187d50:	4e13      	ldr	r6, [pc, #76]	@ (34187da0 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
34187d52:	4d14      	ldr	r5, [pc, #80]	@ (34187da4 <HAL_UARTEx_SetTxFifoThreshold+0x84>)
34187d54:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187d58:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187d5c:	f816 000e 	ldrb.w	r0, [r6, lr]
34187d60:	f816 100c 	ldrb.w	r1, [r6, ip]
34187d64:	f815 600e 	ldrb.w	r6, [r5, lr]
34187d68:	f815 500c 	ldrb.w	r5, [r5, ip]
34187d6c:	0100      	lsls	r0, r0, #4
34187d6e:	0109      	lsls	r1, r1, #4
34187d70:	fbb0 f0f6 	udiv	r0, r0, r6
34187d74:	fbb1 f1f5 	udiv	r1, r1, r5
34187d78:	f04f 0c00 	mov.w	ip, #0
34187d7c:	2520      	movs	r5, #32
34187d7e:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187d82:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187d86:	6014      	str	r4, [r2, #0]
34187d88:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187d8c:	4660      	mov	r0, ip
34187d8e:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187d92:	bd70      	pop	{r4, r5, r6, pc}
34187d94:	2101      	movs	r1, #1
34187d96:	4608      	mov	r0, r1
34187d98:	e7ee      	b.n	34187d78 <HAL_UARTEx_SetTxFifoThreshold+0x58>
34187d9a:	2002      	movs	r0, #2
34187d9c:	4770      	bx	lr
34187d9e:	bf00      	nop
34187da0:	341968e0 	.word	0x341968e0
34187da4:	341968d8 	.word	0x341968d8

34187da8 <HAL_UARTEx_SetRxFifoThreshold>:
34187da8:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187dac:	2a01      	cmp	r2, #1
34187dae:	d038      	beq.n	34187e22 <HAL_UARTEx_SetRxFifoThreshold+0x7a>
34187db0:	4603      	mov	r3, r0
34187db2:	2024      	movs	r0, #36	@ 0x24
34187db4:	681a      	ldr	r2, [r3, #0]
34187db6:	b570      	push	{r4, r5, r6, lr}
34187db8:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187dbc:	6814      	ldr	r4, [r2, #0]
34187dbe:	6810      	ldr	r0, [r2, #0]
34187dc0:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187dc2:	f020 0001 	bic.w	r0, r0, #1
34187dc6:	6010      	str	r0, [r2, #0]
34187dc8:	6890      	ldr	r0, [r2, #8]
34187dca:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
34187dce:	4301      	orrs	r1, r0
34187dd0:	6091      	str	r1, [r2, #8]
34187dd2:	b31d      	cbz	r5, 34187e1c <HAL_UARTEx_SetRxFifoThreshold+0x74>
34187dd4:	6891      	ldr	r1, [r2, #8]
34187dd6:	6890      	ldr	r0, [r2, #8]
34187dd8:	4e13      	ldr	r6, [pc, #76]	@ (34187e28 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
34187dda:	4d14      	ldr	r5, [pc, #80]	@ (34187e2c <HAL_UARTEx_SetRxFifoThreshold+0x84>)
34187ddc:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187de0:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187de4:	f816 000e 	ldrb.w	r0, [r6, lr]
34187de8:	f816 100c 	ldrb.w	r1, [r6, ip]
34187dec:	f815 600e 	ldrb.w	r6, [r5, lr]
34187df0:	f815 500c 	ldrb.w	r5, [r5, ip]
34187df4:	0100      	lsls	r0, r0, #4
34187df6:	0109      	lsls	r1, r1, #4
34187df8:	fbb0 f0f6 	udiv	r0, r0, r6
34187dfc:	fbb1 f1f5 	udiv	r1, r1, r5
34187e00:	f04f 0c00 	mov.w	ip, #0
34187e04:	2520      	movs	r5, #32
34187e06:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187e0a:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187e0e:	6014      	str	r4, [r2, #0]
34187e10:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187e14:	4660      	mov	r0, ip
34187e16:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187e1a:	bd70      	pop	{r4, r5, r6, pc}
34187e1c:	2101      	movs	r1, #1
34187e1e:	4608      	mov	r0, r1
34187e20:	e7ee      	b.n	34187e00 <HAL_UARTEx_SetRxFifoThreshold+0x58>
34187e22:	2002      	movs	r0, #2
34187e24:	4770      	bx	lr
34187e26:	bf00      	nop
34187e28:	341968e0 	.word	0x341968e0
34187e2c:	341968d8 	.word	0x341968d8

34187e30 <BSP_LED_Init>:
34187e30:	2140      	movs	r1, #64	@ 0x40
34187e32:	b5f0      	push	{r4, r5, r6, r7, lr}
34187e34:	4a14      	ldr	r2, [pc, #80]	@ (34187e88 <BSP_LED_Init+0x58>)
34187e36:	b089      	sub	sp, #36	@ 0x24
34187e38:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
34187e3c:	4603      	mov	r3, r0
34187e3e:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
34187e42:	b9d0      	cbnz	r0, 34187e7a <BSP_LED_Init+0x4a>
34187e44:	9200      	str	r2, [sp, #0]
34187e46:	9a00      	ldr	r2, [sp, #0]
34187e48:	2701      	movs	r7, #1
34187e4a:	2400      	movs	r4, #0
34187e4c:	2203      	movs	r2, #3
34187e4e:	480f      	ldr	r0, [pc, #60]	@ (34187e8c <BSP_LED_Init+0x5c>)
34187e50:	490f      	ldr	r1, [pc, #60]	@ (34187e90 <BSP_LED_Init+0x60>)
34187e52:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
34187e56:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
34187e5a:	4628      	mov	r0, r5
34187e5c:	a903      	add	r1, sp, #12
34187e5e:	e9cd 4205 	strd	r4, r2, [sp, #20]
34187e62:	e9cd 6703 	strd	r6, r7, [sp, #12]
34187e66:	f7f9 fc53 	bl	34181710 <HAL_GPIO_Init>
34187e6a:	4628      	mov	r0, r5
34187e6c:	463a      	mov	r2, r7
34187e6e:	4631      	mov	r1, r6
34187e70:	f7f9 fe48 	bl	34181b04 <HAL_GPIO_WritePin>
34187e74:	4620      	mov	r0, r4
34187e76:	b009      	add	sp, #36	@ 0x24
34187e78:	bdf0      	pop	{r4, r5, r6, r7, pc}
34187e7a:	2801      	cmp	r0, #1
34187e7c:	bf0b      	itete	eq
34187e7e:	9201      	streq	r2, [sp, #4]
34187e80:	9202      	strne	r2, [sp, #8]
34187e82:	9a01      	ldreq	r2, [sp, #4]
34187e84:	9a02      	ldrne	r2, [sp, #8]
34187e86:	e7df      	b.n	34187e48 <BSP_LED_Init+0x18>
34187e88:	56028000 	.word	0x56028000
34187e8c:	341968e8 	.word	0x341968e8
34187e90:	341968f4 	.word	0x341968f4

34187e94 <BSP_LED_On>:
34187e94:	b508      	push	{r3, lr}
34187e96:	4905      	ldr	r1, [pc, #20]	@ (34187eac <BSP_LED_On+0x18>)
34187e98:	4b05      	ldr	r3, [pc, #20]	@ (34187eb0 <BSP_LED_On+0x1c>)
34187e9a:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
34187e9e:	2200      	movs	r2, #0
34187ea0:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
34187ea4:	f7f9 fe2e 	bl	34181b04 <HAL_GPIO_WritePin>
34187ea8:	2000      	movs	r0, #0
34187eaa:	bd08      	pop	{r3, pc}
34187eac:	341968f4 	.word	0x341968f4
34187eb0:	341968e8 	.word	0x341968e8

34187eb4 <HAL_MspInit>:
34187eb4:	4770      	bx	lr
34187eb6:	bf00      	nop

34187eb8 <HAL_UART_MspInit>:
34187eb8:	b570      	push	{r4, r5, r6, lr}
34187eba:	2100      	movs	r1, #0
34187ebc:	4604      	mov	r4, r0
34187ebe:	b0ec      	sub	sp, #432	@ 0x1b0
34187ec0:	f44f 72c8 	mov.w	r2, #400	@ 0x190
34187ec4:	a808      	add	r0, sp, #32
34187ec6:	e9cd 1102 	strd	r1, r1, [sp, #8]
34187eca:	e9cd 1104 	strd	r1, r1, [sp, #16]
34187ece:	9106      	str	r1, [sp, #24]
34187ed0:	f001 feae 	bl	34189c30 <memset>
34187ed4:	4b1c      	ldr	r3, [pc, #112]	@ (34187f48 <HAL_UART_MspInit+0x90>)
34187ed6:	6822      	ldr	r2, [r4, #0]
34187ed8:	429a      	cmp	r2, r3
34187eda:	d001      	beq.n	34187ee0 <HAL_UART_MspInit+0x28>
34187edc:	b06c      	add	sp, #432	@ 0x1b0
34187ede:	bd70      	pop	{r4, r5, r6, pc}
34187ee0:	2200      	movs	r2, #0
34187ee2:	f44f 7380 	mov.w	r3, #256	@ 0x100
34187ee6:	4919      	ldr	r1, [pc, #100]	@ (34187f4c <HAL_UART_MspInit+0x94>)
34187ee8:	a808      	add	r0, sp, #32
34187eea:	e9cd 2308 	strd	r2, r3, [sp, #32]
34187eee:	915c      	str	r1, [sp, #368]	@ 0x170
34187ef0:	f7fa fea4 	bl	34182c3c <HAL_RCCEx_PeriphCLKConfig>
34187ef4:	b9d8      	cbnz	r0, 34187f2e <HAL_UART_MspInit+0x76>
34187ef6:	2410      	movs	r4, #16
34187ef8:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 34187f38 <HAL_UART_MspInit+0x80>
34187efc:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 34187f40 <HAL_UART_MspInit+0x88>
34187f00:	2507      	movs	r5, #7
34187f02:	4b13      	ldr	r3, [pc, #76]	@ (34187f50 <HAL_UART_MspInit+0x98>)
34187f04:	a902      	add	r1, sp, #8
34187f06:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
34187f0a:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
34187f0e:	4811      	ldr	r0, [pc, #68]	@ (34187f54 <HAL_UART_MspInit+0x9c>)
34187f10:	9601      	str	r6, [sp, #4]
34187f12:	9e01      	ldr	r6, [sp, #4]
34187f14:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
34187f18:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
34187f1c:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34187f20:	9300      	str	r3, [sp, #0]
34187f22:	9b00      	ldr	r3, [sp, #0]
34187f24:	9506      	str	r5, [sp, #24]
34187f26:	f7f9 fbf3 	bl	34181710 <HAL_GPIO_Init>
34187f2a:	b06c      	add	sp, #432	@ 0x1b0
34187f2c:	bd70      	pop	{r4, r5, r6, pc}
34187f2e:	f7f8 ffb3 	bl	34180e98 <Error_Handler>
34187f32:	e7e0      	b.n	34187ef6 <HAL_UART_MspInit+0x3e>
34187f34:	f3af 8000 	nop.w
34187f38:	00000060 	.word	0x00000060
34187f3c:	00000002 	.word	0x00000002
34187f40:	00000001 	.word	0x00000001
34187f44:	00000003 	.word	0x00000003
34187f48:	52001000 	.word	0x52001000
34187f4c:	07000030 	.word	0x07000030
34187f50:	56028000 	.word	0x56028000
34187f54:	56021000 	.word	0x56021000

34187f58 <NMI_Handler>:
34187f58:	e7fe      	b.n	34187f58 <NMI_Handler>
34187f5a:	bf00      	nop

34187f5c <HardFault_Handler>:
34187f5c:	e7fe      	b.n	34187f5c <HardFault_Handler>
34187f5e:	bf00      	nop

34187f60 <MemManage_Handler>:
34187f60:	e7fe      	b.n	34187f60 <MemManage_Handler>
34187f62:	bf00      	nop

34187f64 <BusFault_Handler>:
34187f64:	e7fe      	b.n	34187f64 <BusFault_Handler>
34187f66:	bf00      	nop

34187f68 <UsageFault_Handler>:
34187f68:	e7fe      	b.n	34187f68 <UsageFault_Handler>
34187f6a:	bf00      	nop

34187f6c <SecureFault_Handler>:
34187f6c:	e7fe      	b.n	34187f6c <SecureFault_Handler>
34187f6e:	bf00      	nop

34187f70 <SVC_Handler>:
34187f70:	4770      	bx	lr
34187f72:	bf00      	nop

34187f74 <DebugMon_Handler>:
34187f74:	4770      	bx	lr
34187f76:	bf00      	nop

34187f78 <PendSV_Handler>:
34187f78:	4770      	bx	lr
34187f7a:	bf00      	nop

34187f7c <SysTick_Handler>:
34187f7c:	f7f9 bb50 	b.w	34181620 <HAL_IncTick>

34187f80 <_getpid>:
34187f80:	2001      	movs	r0, #1
34187f82:	4770      	bx	lr

34187f84 <_kill>:
34187f84:	b508      	push	{r3, lr}
34187f86:	f001 fea5 	bl	34189cd4 <__errno>
34187f8a:	2216      	movs	r2, #22
34187f8c:	4603      	mov	r3, r0
34187f8e:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34187f92:	601a      	str	r2, [r3, #0]
34187f94:	bd08      	pop	{r3, pc}
34187f96:	bf00      	nop

34187f98 <_exit>:
34187f98:	b508      	push	{r3, lr}
34187f9a:	f001 fe9b 	bl	34189cd4 <__errno>
34187f9e:	2316      	movs	r3, #22
34187fa0:	6003      	str	r3, [r0, #0]
34187fa2:	e7fe      	b.n	34187fa2 <_exit+0xa>

34187fa4 <_read>:
34187fa4:	b570      	push	{r4, r5, r6, lr}
34187fa6:	1e16      	subs	r6, r2, #0
34187fa8:	dd07      	ble.n	34187fba <_read+0x16>
34187faa:	460c      	mov	r4, r1
34187fac:	198d      	adds	r5, r1, r6
34187fae:	f3af 8000 	nop.w
34187fb2:	f804 0b01 	strb.w	r0, [r4], #1
34187fb6:	42a5      	cmp	r5, r4
34187fb8:	d1f9      	bne.n	34187fae <_read+0xa>
34187fba:	4630      	mov	r0, r6
34187fbc:	bd70      	pop	{r4, r5, r6, pc}
34187fbe:	bf00      	nop

34187fc0 <_write>:
34187fc0:	b570      	push	{r4, r5, r6, lr}
34187fc2:	1e16      	subs	r6, r2, #0
34187fc4:	dd07      	ble.n	34187fd6 <_write+0x16>
34187fc6:	460c      	mov	r4, r1
34187fc8:	198d      	adds	r5, r1, r6
34187fca:	f814 0b01 	ldrb.w	r0, [r4], #1
34187fce:	f7f8 ff53 	bl	34180e78 <__io_putchar>
34187fd2:	42a5      	cmp	r5, r4
34187fd4:	d1f9      	bne.n	34187fca <_write+0xa>
34187fd6:	4630      	mov	r0, r6
34187fd8:	bd70      	pop	{r4, r5, r6, pc}
34187fda:	bf00      	nop

34187fdc <_close>:
34187fdc:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34187fe0:	4770      	bx	lr
34187fe2:	bf00      	nop

34187fe4 <_fstat>:
34187fe4:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
34187fe8:	2000      	movs	r0, #0
34187fea:	604b      	str	r3, [r1, #4]
34187fec:	4770      	bx	lr
34187fee:	bf00      	nop

34187ff0 <_isatty>:
34187ff0:	2001      	movs	r0, #1
34187ff2:	4770      	bx	lr

34187ff4 <_lseek>:
34187ff4:	2000      	movs	r0, #0
34187ff6:	4770      	bx	lr

34187ff8 <_sbrk>:
34187ff8:	490d      	ldr	r1, [pc, #52]	@ (34188030 <_sbrk+0x38>)
34187ffa:	4603      	mov	r3, r0
34187ffc:	b510      	push	{r4, lr}
34187ffe:	4a0d      	ldr	r2, [pc, #52]	@ (34188034 <_sbrk+0x3c>)
34188000:	4c0d      	ldr	r4, [pc, #52]	@ (34188038 <_sbrk+0x40>)
34188002:	6808      	ldr	r0, [r1, #0]
34188004:	1b12      	subs	r2, r2, r4
34188006:	b120      	cbz	r0, 34188012 <_sbrk+0x1a>
34188008:	4403      	add	r3, r0
3418800a:	4293      	cmp	r3, r2
3418800c:	d807      	bhi.n	3418801e <_sbrk+0x26>
3418800e:	600b      	str	r3, [r1, #0]
34188010:	bd10      	pop	{r4, pc}
34188012:	4c0a      	ldr	r4, [pc, #40]	@ (3418803c <_sbrk+0x44>)
34188014:	4620      	mov	r0, r4
34188016:	4403      	add	r3, r0
34188018:	4293      	cmp	r3, r2
3418801a:	600c      	str	r4, [r1, #0]
3418801c:	d9f7      	bls.n	3418800e <_sbrk+0x16>
3418801e:	f001 fe59 	bl	34189cd4 <__errno>
34188022:	220c      	movs	r2, #12
34188024:	4603      	mov	r3, r0
34188026:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418802a:	601a      	str	r2, [r3, #0]
3418802c:	bd10      	pop	{r4, pc}
3418802e:	bf00      	nop
34188030:	341d6324 	.word	0x341d6324
34188034:	34200000 	.word	0x34200000
34188038:	00002000 	.word	0x00002000
3418803c:	341d6478 	.word	0x341d6478

34188040 <SystemInit>:
34188040:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
34188044:	4b54      	ldr	r3, [pc, #336]	@ (34188198 <SystemInit+0x158>)
34188046:	4c55      	ldr	r4, [pc, #340]	@ (3418819c <SystemInit+0x15c>)
34188048:	2200      	movs	r2, #0
3418804a:	609c      	str	r4, [r3, #8]
3418804c:	2001      	movs	r0, #1
3418804e:	f04f 0e04 	mov.w	lr, #4
34188052:	2705      	movs	r7, #5
34188054:	2606      	movs	r6, #6
34188056:	2407      	movs	r4, #7
34188058:	f04f 0902 	mov.w	r9, #2
3418805c:	f04f 0803 	mov.w	r8, #3
34188060:	f240 2587 	movw	r5, #647	@ 0x287
34188064:	494e      	ldr	r1, [pc, #312]	@ (341881a0 <SystemInit+0x160>)
34188066:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
3418806a:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
3418806e:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
34188072:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
34188076:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
3418807a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418807e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188082:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
34188086:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418808a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418808e:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
34188092:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188096:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418809a:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
3418809e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341880a2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341880a6:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
341880aa:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341880ae:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341880b2:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
341880b6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341880ba:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341880be:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
341880c2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341880c6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341880ca:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
341880ce:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341880d2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341880d6:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
341880da:	4c32      	ldr	r4, [pc, #200]	@ (341881a4 <SystemInit+0x164>)
341880dc:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
341880e0:	689a      	ldr	r2, [r3, #8]
341880e2:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
341880e6:	6122      	str	r2, [r4, #16]
341880e8:	4a2f      	ldr	r2, [pc, #188]	@ (341881a8 <SystemInit+0x168>)
341880ea:	2740      	movs	r7, #64	@ 0x40
341880ec:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
341880f0:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
341880f4:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
341880f8:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
341880fc:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188100:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
34188104:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
34188108:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
3418810c:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
34188110:	6565      	str	r5, [r4, #84]	@ 0x54
34188112:	65e5      	str	r5, [r4, #92]	@ 0x5c
34188114:	6465      	str	r5, [r4, #68]	@ 0x44
34188116:	64e5      	str	r5, [r4, #76]	@ 0x4c
34188118:	6665      	str	r5, [r4, #100]	@ 0x64
3418811a:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
3418811c:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
34188120:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188122:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188124:	f045 0510 	orr.w	r5, r5, #16
34188128:	63d5      	str	r5, [r2, #60]	@ 0x3c
3418812a:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
3418812c:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
34188130:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34188134:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
34188138:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
3418813c:	f042 0210 	orr.w	r2, r2, #16
34188140:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188144:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188148:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
3418814c:	f022 0210 	bic.w	r2, r2, #16
34188150:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188154:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
34188158:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
3418815c:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
34188160:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
34188164:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188168:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
3418816c:	6922      	ldr	r2, [r4, #16]
3418816e:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
34188172:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34188176:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
3418817a:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
3418817e:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
34188182:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
34188186:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
3418818a:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
3418818e:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
34188192:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
34188196:	bf00      	nop
34188198:	e000ed00 	.word	0xe000ed00
3418819c:	34180400 	.word	0x34180400
341881a0:	56028000 	.word	0x56028000
341881a4:	56008000 	.word	0x56008000
341881a8:	56024800 	.word	0x56024800

341881ac <SystemCoreClockUpdate>:
341881ac:	4a71      	ldr	r2, [pc, #452]	@ (34188374 <SystemCoreClockUpdate+0x1c8>)
341881ae:	6a13      	ldr	r3, [r2, #32]
341881b0:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341881b4:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341881b8:	d03a      	beq.n	34188230 <SystemCoreClockUpdate+0x84>
341881ba:	d808      	bhi.n	341881ce <SystemCoreClockUpdate+0x22>
341881bc:	2b00      	cmp	r3, #0
341881be:	d03b      	beq.n	34188238 <SystemCoreClockUpdate+0x8c>
341881c0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341881c2:	0598      	lsls	r0, r3, #22
341881c4:	d444      	bmi.n	34188250 <SystemCoreClockUpdate+0xa4>
341881c6:	4b6c      	ldr	r3, [pc, #432]	@ (34188378 <SystemCoreClockUpdate+0x1cc>)
341881c8:	4a6c      	ldr	r2, [pc, #432]	@ (3418837c <SystemCoreClockUpdate+0x1d0>)
341881ca:	6013      	str	r3, [r2, #0]
341881cc:	4770      	bx	lr
341881ce:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341881d2:	d139      	bne.n	34188248 <SystemCoreClockUpdate+0x9c>
341881d4:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341881d8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341881dc:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341881e0:	d03a      	beq.n	34188258 <SystemCoreClockUpdate+0xac>
341881e2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341881e6:	f000 8089 	beq.w	341882fc <SystemCoreClockUpdate+0x150>
341881ea:	2b00      	cmp	r3, #0
341881ec:	d17b      	bne.n	341882e6 <SystemCoreClockUpdate+0x13a>
341881ee:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
341881f2:	0119      	lsls	r1, r3, #4
341881f4:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341881f8:	f140 808c 	bpl.w	34188314 <SystemCoreClockUpdate+0x168>
341881fc:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188200:	f000 809f 	beq.w	34188342 <SystemCoreClockUpdate+0x196>
34188204:	f200 8092 	bhi.w	3418832c <SystemCoreClockUpdate+0x180>
34188208:	2800      	cmp	r0, #0
3418820a:	f000 8088 	beq.w	3418831e <SystemCoreClockUpdate+0x172>
3418820e:	4b59      	ldr	r3, [pc, #356]	@ (34188374 <SystemCoreClockUpdate+0x1c8>)
34188210:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188212:	059b      	lsls	r3, r3, #22
34188214:	f100 80a3 	bmi.w	3418835e <SystemCoreClockUpdate+0x1b2>
34188218:	4b57      	ldr	r3, [pc, #348]	@ (34188378 <SystemCoreClockUpdate+0x1cc>)
3418821a:	4a56      	ldr	r2, [pc, #344]	@ (34188374 <SystemCoreClockUpdate+0x1c8>)
3418821c:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
34188220:	f3c2 4207 	ubfx	r2, r2, #16, #8
34188224:	3201      	adds	r2, #1
34188226:	fbb3 f3f2 	udiv	r3, r3, r2
3418822a:	4a54      	ldr	r2, [pc, #336]	@ (3418837c <SystemCoreClockUpdate+0x1d0>)
3418822c:	6013      	str	r3, [r2, #0]
3418822e:	4770      	bx	lr
34188230:	4b53      	ldr	r3, [pc, #332]	@ (34188380 <SystemCoreClockUpdate+0x1d4>)
34188232:	4a52      	ldr	r2, [pc, #328]	@ (3418837c <SystemCoreClockUpdate+0x1d0>)
34188234:	6013      	str	r3, [r2, #0]
34188236:	4770      	bx	lr
34188238:	6c92      	ldr	r2, [r2, #72]	@ 0x48
3418823a:	4b52      	ldr	r3, [pc, #328]	@ (34188384 <SystemCoreClockUpdate+0x1d8>)
3418823c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188240:	40d3      	lsrs	r3, r2
34188242:	4a4e      	ldr	r2, [pc, #312]	@ (3418837c <SystemCoreClockUpdate+0x1d0>)
34188244:	6013      	str	r3, [r2, #0]
34188246:	4770      	bx	lr
34188248:	2300      	movs	r3, #0
3418824a:	4a4c      	ldr	r2, [pc, #304]	@ (3418837c <SystemCoreClockUpdate+0x1d0>)
3418824c:	6013      	str	r3, [r2, #0]
3418824e:	4770      	bx	lr
34188250:	4b4d      	ldr	r3, [pc, #308]	@ (34188388 <SystemCoreClockUpdate+0x1dc>)
34188252:	4a4a      	ldr	r2, [pc, #296]	@ (3418837c <SystemCoreClockUpdate+0x1d0>)
34188254:	6013      	str	r3, [r2, #0]
34188256:	4770      	bx	lr
34188258:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
3418825c:	0119      	lsls	r1, r3, #4
3418825e:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188262:	d4cb      	bmi.n	341881fc <SystemCoreClockUpdate+0x50>
34188264:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188268:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
3418826c:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188270:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188274:	ee07 3a90 	vmov	s15, r3
34188278:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
3418827c:	ee06 3a90 	vmov	s13, r3
34188280:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188284:	ee06 3a10 	vmov	s12, r3
34188288:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
3418828c:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188290:	ee05 ca90 	vmov	s11, ip
34188294:	ee07 3a10 	vmov	s14, r3
34188298:	d05e      	beq.n	34188358 <SystemCoreClockUpdate+0x1ac>
3418829a:	d84c      	bhi.n	34188336 <SystemCoreClockUpdate+0x18a>
3418829c:	2800      	cmp	r0, #0
3418829e:	d052      	beq.n	34188346 <SystemCoreClockUpdate+0x19a>
341882a0:	4b34      	ldr	r3, [pc, #208]	@ (34188374 <SystemCoreClockUpdate+0x1c8>)
341882a2:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341882a4:	059a      	lsls	r2, r3, #22
341882a6:	d561      	bpl.n	3418836c <SystemCoreClockUpdate+0x1c0>
341882a8:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188388 <SystemCoreClockUpdate+0x1dc>
341882ac:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
341882b0:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341882b4:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341882b8:	eddf 4a34 	vldr	s9, [pc, #208]	@ 3418838c <SystemCoreClockUpdate+0x1e0>
341882bc:	eee6 7aa4 	vfma.f32	s15, s13, s9
341882c0:	eef8 5ae5 	vcvt.f32.s32	s11, s11
341882c4:	ee67 7a85 	vmul.f32	s15, s15, s10
341882c8:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341882cc:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341882d0:	eec7 6aa5 	vdiv.f32	s13, s15, s11
341882d4:	ee26 7a07 	vmul.f32	s14, s12, s14
341882d8:	eec6 7a87 	vdiv.f32	s15, s13, s14
341882dc:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341882e0:	ee17 3a90 	vmov	r3, s15
341882e4:	e799      	b.n	3418821a <SystemCoreClockUpdate+0x6e>
341882e6:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341882ea:	0119      	lsls	r1, r3, #4
341882ec:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341882f0:	d484      	bmi.n	341881fc <SystemCoreClockUpdate+0x50>
341882f2:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
341882f6:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
341882fa:	e7b7      	b.n	3418826c <SystemCoreClockUpdate+0xc0>
341882fc:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188300:	0119      	lsls	r1, r3, #4
34188302:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188306:	f53f af79 	bmi.w	341881fc <SystemCoreClockUpdate+0x50>
3418830a:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
3418830e:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188312:	e7ab      	b.n	3418826c <SystemCoreClockUpdate+0xc0>
34188314:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188318:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
3418831c:	e7a6      	b.n	3418826c <SystemCoreClockUpdate+0xc0>
3418831e:	4a15      	ldr	r2, [pc, #84]	@ (34188374 <SystemCoreClockUpdate+0x1c8>)
34188320:	4b18      	ldr	r3, [pc, #96]	@ (34188384 <SystemCoreClockUpdate+0x1d8>)
34188322:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188324:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188328:	40d3      	lsrs	r3, r2
3418832a:	e776      	b.n	3418821a <SystemCoreClockUpdate+0x6e>
3418832c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188330:	d11a      	bne.n	34188368 <SystemCoreClockUpdate+0x1bc>
34188332:	4b17      	ldr	r3, [pc, #92]	@ (34188390 <SystemCoreClockUpdate+0x1e4>)
34188334:	e771      	b.n	3418821a <SystemCoreClockUpdate+0x6e>
34188336:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
3418833a:	d112      	bne.n	34188362 <SystemCoreClockUpdate+0x1b6>
3418833c:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188390 <SystemCoreClockUpdate+0x1e4>
34188340:	e7b4      	b.n	341882ac <SystemCoreClockUpdate+0x100>
34188342:	4b0f      	ldr	r3, [pc, #60]	@ (34188380 <SystemCoreClockUpdate+0x1d4>)
34188344:	e769      	b.n	3418821a <SystemCoreClockUpdate+0x6e>
34188346:	4a0b      	ldr	r2, [pc, #44]	@ (34188374 <SystemCoreClockUpdate+0x1c8>)
34188348:	4b0e      	ldr	r3, [pc, #56]	@ (34188384 <SystemCoreClockUpdate+0x1d8>)
3418834a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
3418834c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188350:	40d3      	lsrs	r3, r2
34188352:	ee05 3a10 	vmov	s10, r3
34188356:	e7a9      	b.n	341882ac <SystemCoreClockUpdate+0x100>
34188358:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 34188380 <SystemCoreClockUpdate+0x1d4>
3418835c:	e7a6      	b.n	341882ac <SystemCoreClockUpdate+0x100>
3418835e:	4b0a      	ldr	r3, [pc, #40]	@ (34188388 <SystemCoreClockUpdate+0x1dc>)
34188360:	e75b      	b.n	3418821a <SystemCoreClockUpdate+0x6e>
34188362:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188394 <SystemCoreClockUpdate+0x1e8>
34188366:	e7a3      	b.n	341882b0 <SystemCoreClockUpdate+0x104>
34188368:	2300      	movs	r3, #0
3418836a:	e756      	b.n	3418821a <SystemCoreClockUpdate+0x6e>
3418836c:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188378 <SystemCoreClockUpdate+0x1cc>
34188370:	e79c      	b.n	341882ac <SystemCoreClockUpdate+0x100>
34188372:	bf00      	nop
34188374:	56028000 	.word	0x56028000
34188378:	003d0900 	.word	0x003d0900
3418837c:	341c0008 	.word	0x341c0008
34188380:	02dc6c00 	.word	0x02dc6c00
34188384:	03d09000 	.word	0x03d09000
34188388:	00f42400 	.word	0x00f42400
3418838c:	33800000 	.word	0x33800000
34188390:	00bb8000 	.word	0x00bb8000
34188394:	00000000 	.word	0x00000000

34188398 <__acle_se_SECURE_SystemCoreClockUpdate>:
34188398:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
3418839c:	4a6f      	ldr	r2, [pc, #444]	@ (3418855c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
3418839e:	6a13      	ldr	r3, [r2, #32]
341883a0:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341883a4:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341883a8:	d036      	beq.n	34188418 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
341883aa:	d806      	bhi.n	341883ba <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
341883ac:	2b00      	cmp	r3, #0
341883ae:	d03d      	beq.n	3418842c <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
341883b0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341883b2:	0598      	lsls	r0, r3, #22
341883b4:	d442      	bmi.n	3418843c <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
341883b6:	486a      	ldr	r0, [pc, #424]	@ (34188560 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
341883b8:	e02f      	b.n	3418841a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
341883ba:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341883be:	d13b      	bne.n	34188438 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
341883c0:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341883c4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341883c8:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341883cc:	d038      	beq.n	34188440 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
341883ce:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341883d2:	f000 8087 	beq.w	341884e4 <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
341883d6:	2b00      	cmp	r3, #0
341883d8:	d179      	bne.n	341884ce <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
341883da:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
341883de:	0119      	lsls	r1, r3, #4
341883e0:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341883e4:	f140 808a 	bpl.w	341884fc <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
341883e8:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341883ec:	f000 809d 	beq.w	3418852a <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
341883f0:	f200 8090 	bhi.w	34188514 <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
341883f4:	2800      	cmp	r0, #0
341883f6:	f000 8086 	beq.w	34188506 <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
341883fa:	4b58      	ldr	r3, [pc, #352]	@ (3418855c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341883fc:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341883fe:	059b      	lsls	r3, r3, #22
34188400:	f100 80a1 	bmi.w	34188546 <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
34188404:	4856      	ldr	r0, [pc, #344]	@ (34188560 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188406:	4b55      	ldr	r3, [pc, #340]	@ (3418855c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188408:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
3418840c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34188410:	3301      	adds	r3, #1
34188412:	fbb0 f0f3 	udiv	r0, r0, r3
34188416:	e000      	b.n	3418841a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188418:	4852      	ldr	r0, [pc, #328]	@ (34188564 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
3418841a:	4b53      	ldr	r3, [pc, #332]	@ (34188568 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
3418841c:	6018      	str	r0, [r3, #0]
3418841e:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
34188422:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
34188426:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
3418842a:	4774      	bxns	lr
3418842c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418842e:	484f      	ldr	r0, [pc, #316]	@ (3418856c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188430:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188434:	40d8      	lsrs	r0, r3
34188436:	e7f0      	b.n	3418841a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188438:	2000      	movs	r0, #0
3418843a:	e7ee      	b.n	3418841a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
3418843c:	484c      	ldr	r0, [pc, #304]	@ (34188570 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
3418843e:	e7ec      	b.n	3418841a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188440:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188444:	0119      	lsls	r1, r3, #4
34188446:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
3418844a:	d4cd      	bmi.n	341883e8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
3418844c:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188450:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188454:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188458:	f3c3 230b 	ubfx	r3, r3, #8, #12
3418845c:	ee07 3a90 	vmov	s15, r3
34188460:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188464:	ee06 3a90 	vmov	s13, r3
34188468:	f3c2 63c2 	ubfx	r3, r2, #27, #3
3418846c:	ee06 3a10 	vmov	s12, r3
34188470:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188474:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188478:	ee05 ca90 	vmov	s11, ip
3418847c:	ee07 3a10 	vmov	s14, r3
34188480:	d05e      	beq.n	34188540 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
34188482:	d84c      	bhi.n	3418851e <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
34188484:	2800      	cmp	r0, #0
34188486:	d052      	beq.n	3418852e <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
34188488:	4b34      	ldr	r3, [pc, #208]	@ (3418855c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
3418848a:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
3418848c:	059a      	lsls	r2, r3, #22
3418848e:	d561      	bpl.n	34188554 <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
34188490:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188570 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
34188494:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188498:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418849c:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341884a0:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188574 <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
341884a4:	eee6 7aa4 	vfma.f32	s15, s13, s9
341884a8:	eef8 5ae5 	vcvt.f32.s32	s11, s11
341884ac:	ee67 7a85 	vmul.f32	s15, s15, s10
341884b0:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341884b4:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341884b8:	eec7 6aa5 	vdiv.f32	s13, s15, s11
341884bc:	ee26 7a07 	vmul.f32	s14, s12, s14
341884c0:	eec6 7a87 	vdiv.f32	s15, s13, s14
341884c4:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341884c8:	ee17 0a90 	vmov	r0, s15
341884cc:	e79b      	b.n	34188406 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
341884ce:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341884d2:	0119      	lsls	r1, r3, #4
341884d4:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341884d8:	d486      	bmi.n	341883e8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
341884da:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
341884de:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
341884e2:	e7b7      	b.n	34188454 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341884e4:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
341884e8:	0119      	lsls	r1, r3, #4
341884ea:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341884ee:	f53f af7b 	bmi.w	341883e8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
341884f2:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
341884f6:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
341884fa:	e7ab      	b.n	34188454 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341884fc:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188500:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188504:	e7a6      	b.n	34188454 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188506:	4b15      	ldr	r3, [pc, #84]	@ (3418855c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188508:	4818      	ldr	r0, [pc, #96]	@ (3418856c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
3418850a:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418850c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188510:	40d8      	lsrs	r0, r3
34188512:	e778      	b.n	34188406 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188514:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188518:	d11a      	bne.n	34188550 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
3418851a:	4817      	ldr	r0, [pc, #92]	@ (34188578 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
3418851c:	e773      	b.n	34188406 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418851e:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188522:	d112      	bne.n	3418854a <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
34188524:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188578 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
34188528:	e7b4      	b.n	34188494 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
3418852a:	480e      	ldr	r0, [pc, #56]	@ (34188564 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
3418852c:	e76b      	b.n	34188406 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418852e:	4a0b      	ldr	r2, [pc, #44]	@ (3418855c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188530:	4b0e      	ldr	r3, [pc, #56]	@ (3418856c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188532:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188534:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188538:	40d3      	lsrs	r3, r2
3418853a:	ee05 3a10 	vmov	s10, r3
3418853e:	e7a9      	b.n	34188494 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188540:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 34188564 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
34188544:	e7a6      	b.n	34188494 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188546:	480a      	ldr	r0, [pc, #40]	@ (34188570 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188548:	e75d      	b.n	34188406 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418854a:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 3418857c <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
3418854e:	e7a3      	b.n	34188498 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188550:	2000      	movs	r0, #0
34188552:	e758      	b.n	34188406 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188554:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188560 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188558:	e79c      	b.n	34188494 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
3418855a:	bf00      	nop
3418855c:	56028000 	.word	0x56028000
34188560:	003d0900 	.word	0x003d0900
34188564:	02dc6c00 	.word	0x02dc6c00
34188568:	341c0008 	.word	0x341c0008
3418856c:	03d09000 	.word	0x03d09000
34188570:	00f42400 	.word	0x00f42400
34188574:	33800000 	.word	0x33800000
34188578:	00bb8000 	.word	0x00bb8000
3418857c:	00000000 	.word	0x00000000

34188580 <Reset_Handler>:
34188580:	480f      	ldr	r0, [pc, #60]	@ (341885c0 <LoopForever+0x4>)
34188582:	f380 880a 	msr	MSPLIM, r0
34188586:	480f      	ldr	r0, [pc, #60]	@ (341885c4 <LoopForever+0x8>)
34188588:	4685      	mov	sp, r0
3418858a:	f7ff fd59 	bl	34188040 <SystemInit>
3418858e:	480e      	ldr	r0, [pc, #56]	@ (341885c8 <LoopForever+0xc>)
34188590:	490e      	ldr	r1, [pc, #56]	@ (341885cc <LoopForever+0x10>)
34188592:	4a0f      	ldr	r2, [pc, #60]	@ (341885d0 <LoopForever+0x14>)
34188594:	2300      	movs	r3, #0
34188596:	e002      	b.n	3418859e <LoopCopyDataInit>

34188598 <CopyDataInit>:
34188598:	58d4      	ldr	r4, [r2, r3]
3418859a:	50c4      	str	r4, [r0, r3]
3418859c:	3304      	adds	r3, #4

3418859e <LoopCopyDataInit>:
3418859e:	18c4      	adds	r4, r0, r3
341885a0:	428c      	cmp	r4, r1
341885a2:	d3f9      	bcc.n	34188598 <CopyDataInit>
341885a4:	4a0b      	ldr	r2, [pc, #44]	@ (341885d4 <LoopForever+0x18>)
341885a6:	4c0c      	ldr	r4, [pc, #48]	@ (341885d8 <LoopForever+0x1c>)
341885a8:	2300      	movs	r3, #0
341885aa:	e001      	b.n	341885b0 <LoopFillZerobss>

341885ac <FillZerobss>:
341885ac:	6013      	str	r3, [r2, #0]
341885ae:	3204      	adds	r2, #4

341885b0 <LoopFillZerobss>:
341885b0:	42a2      	cmp	r2, r4
341885b2:	d3fb      	bcc.n	341885ac <FillZerobss>
341885b4:	f001 fb94 	bl	34189ce0 <__libc_init_array>
341885b8:	f7f8 fd0e 	bl	34180fd8 <main>

341885bc <LoopForever>:
341885bc:	e7fe      	b.n	341885bc <LoopForever>
341885be:	0000      	.short	0x0000
341885c0:	341fe000 	.word	0x341fe000
341885c4:	34200000 	.word	0x34200000
341885c8:	341c0000 	.word	0x341c0000
341885cc:	341c01d4 	.word	0x341c01d4
341885d0:	34196d24 	.word	0x34196d24
341885d4:	341c01e0 	.word	0x341c01e0
341885d8:	341d6474 	.word	0x341d6474

341885dc <ADC1_2_IRQHandler>:
341885dc:	e7fe      	b.n	341885dc <ADC1_2_IRQHandler>
	...

341885e0 <arm_mat_mult_f16>:
341885e0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341885e4:	460f      	mov	r7, r1
341885e6:	4605      	mov	r5, r0
341885e8:	ed2d 8b0c 	vpush	{d8-d13}
341885ec:	8801      	ldrh	r1, [r0, #0]
341885ee:	8878      	ldrh	r0, [r7, #2]
341885f0:	6856      	ldr	r6, [r2, #4]
341885f2:	4281      	cmp	r1, r0
341885f4:	f8d7 e004 	ldr.w	lr, [r7, #4]
341885f8:	686b      	ldr	r3, [r5, #4]
341885fa:	886c      	ldrh	r4, [r5, #2]
341885fc:	b099      	sub	sp, #100	@ 0x64
341885fe:	f000 8183 	beq.w	34188908 <arm_mat_mult_f16+0x328>
34188602:	108d      	asrs	r5, r1, #2
34188604:	f000 80ad 	beq.w	34188762 <arm_mat_mult_f16+0x182>
34188608:	f000 0207 	and.w	r2, r0, #7
3418860c:	f012 e801 	vctp.16	r2
34188610:	9211      	str	r2, [sp, #68]	@ 0x44
34188612:	fb04 f200 	mul.w	r2, r4, r0
34188616:	f1c2 0208 	rsb	r2, r2, #8
3418861a:	0052      	lsls	r2, r2, #1
3418861c:	9203      	str	r2, [sp, #12]
3418861e:	ea4f 0b40 	mov.w	fp, r0, lsl #1
34188622:	1e62      	subs	r2, r4, #1
34188624:	fb0b f202 	mul.w	r2, fp, r2
34188628:	9206      	str	r2, [sp, #24]
3418862a:	eb00 0240 	add.w	r2, r0, r0, lsl #1
3418862e:	0052      	lsls	r2, r2, #1
34188630:	9209      	str	r2, [sp, #36]	@ 0x24
34188632:	00e2      	lsls	r2, r4, #3
34188634:	920d      	str	r2, [sp, #52]	@ 0x34
34188636:	00c2      	lsls	r2, r0, #3
34188638:	920e      	str	r2, [sp, #56]	@ 0x38
3418863a:	eb03 0244 	add.w	r2, r3, r4, lsl #1
3418863e:	9201      	str	r2, [sp, #4]
34188640:	0082      	lsls	r2, r0, #2
34188642:	9208      	str	r2, [sp, #32]
34188644:	00a2      	lsls	r2, r4, #2
34188646:	920c      	str	r2, [sp, #48]	@ 0x30
34188648:	eefd 2a10 	vmrs	r2, p0
3418864c:	9507      	str	r5, [sp, #28]
3418864e:	9516      	str	r5, [sp, #88]	@ 0x58
34188650:	4625      	mov	r5, r4
34188652:	4634      	mov	r4, r6
34188654:	b292      	uxth	r2, r2
34188656:	e9cd 2112 	strd	r2, r1, [sp, #72]	@ 0x48
3418865a:	e9cd 0314 	strd	r0, r3, [sp, #80]	@ 0x50
3418865e:	10c7      	asrs	r7, r0, #3
34188660:	9300      	str	r3, [sp, #0]
34188662:	9710      	str	r7, [sp, #64]	@ 0x40
34188664:	eb06 1a07 	add.w	sl, r6, r7, lsl #4
34188668:	f8cd e03c 	str.w	lr, [sp, #60]	@ 0x3c
3418866c:	9617      	str	r6, [sp, #92]	@ 0x5c
3418866e:	9b08      	ldr	r3, [sp, #32]
34188670:	eb0b 0904 	add.w	r9, fp, r4
34188674:	eb04 0803 	add.w	r8, r4, r3
34188678:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418867a:	eb04 0c03 	add.w	ip, r4, r3
3418867e:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34188680:	2b00      	cmp	r3, #0
34188682:	f000 80fc 	beq.w	3418887e <arm_mat_mult_f16+0x29e>
34188686:	4627      	mov	r7, r4
34188688:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418868a:	9a00      	ldr	r2, [sp, #0]
3418868c:	9e0f      	ldr	r6, [sp, #60]	@ 0x3c
3418868e:	441a      	add	r2, r3
34188690:	9204      	str	r2, [sp, #16]
34188692:	9a01      	ldr	r2, [sp, #4]
34188694:	f8cd a02c 	str.w	sl, [sp, #44]	@ 0x2c
34188698:	18d3      	adds	r3, r2, r3
3418869a:	9305      	str	r3, [sp, #20]
3418869c:	f8cd a008 	str.w	sl, [sp, #8]
341886a0:	940a      	str	r4, [sp, #40]	@ 0x28
341886a2:	f240 0300 	movw	r3, #0
341886a6:	eea4 3b30 	vdup.16	q2, r3
341886aa:	ef24 2154 	vmov	q1, q2
341886ae:	ef24 0154 	vmov	q0, q2
341886b2:	ef24 8154 	vmov	q4, q2
341886b6:	b1f5      	cbz	r5, 341886f6 <arm_mat_mult_f16+0x116>
341886b8:	e9dd 0404 	ldrd	r0, r4, [sp, #16]
341886bc:	e9dd 2100 	ldrd	r2, r1, [sp]
341886c0:	4633      	mov	r3, r6
341886c2:	f045 e001 	dls	lr, r5
341886c6:	ed93 7e80 	vldrh.u16	q3, [r3, #0]
341886ca:	f832 ab02 	ldrh.w	sl, [r2], #2
341886ce:	445b      	add	r3, fp
341886d0:	fe37 4e4a 	vfma.f16	q2, q3, sl
341886d4:	f831 ab02 	ldrh.w	sl, [r1], #2
341886d8:	fe37 8e4a 	vfma.f16	q4, q3, sl
341886dc:	f830 ab02 	ldrh.w	sl, [r0], #2
341886e0:	fe37 0e4a 	vfma.f16	q0, q3, sl
341886e4:	f834 ab02 	ldrh.w	sl, [r4], #2
341886e8:	fe37 2e4a 	vfma.f16	q1, q3, sl
341886ec:	f00f c815 	le	lr, 341886c6 <arm_mat_mult_f16+0xe6>
341886f0:	9b06      	ldr	r3, [sp, #24]
341886f2:	445e      	add	r6, fp
341886f4:	441e      	add	r6, r3
341886f6:	eca7 5e88 	vstrh.16	q2, [r7], #16
341886fa:	9b03      	ldr	r3, [sp, #12]
341886fc:	eca9 9e88 	vstrh.16	q4, [r9], #16
34188700:	eca8 1e88 	vstrh.16	q0, [r8], #16
34188704:	ecac 3e88 	vstrh.16	q1, [ip], #16
34188708:	441e      	add	r6, r3
3418870a:	9b02      	ldr	r3, [sp, #8]
3418870c:	429f      	cmp	r7, r3
3418870e:	d1c8      	bne.n	341886a2 <arm_mat_mult_f16+0xc2>
34188710:	469a      	mov	sl, r3
34188712:	e9dd 3409 	ldrd	r3, r4, [sp, #36]	@ 0x24
34188716:	eb0a 0c03 	add.w	ip, sl, r3
3418871a:	9b08      	ldr	r3, [sp, #32]
3418871c:	eb0b 090a 	add.w	r9, fp, sl
34188720:	eb0a 0803 	add.w	r8, sl, r3
34188724:	9b11      	ldr	r3, [sp, #68]	@ 0x44
34188726:	2b00      	cmp	r3, #0
34188728:	d161      	bne.n	341887ee <arm_mat_mult_f16+0x20e>
3418872a:	9b00      	ldr	r3, [sp, #0]
3418872c:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418872e:	4413      	add	r3, r2
34188730:	9300      	str	r3, [sp, #0]
34188732:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34188734:	441c      	add	r4, r3
34188736:	449a      	add	sl, r3
34188738:	9b01      	ldr	r3, [sp, #4]
3418873a:	4413      	add	r3, r2
3418873c:	9301      	str	r3, [sp, #4]
3418873e:	9b07      	ldr	r3, [sp, #28]
34188740:	3b01      	subs	r3, #1
34188742:	9307      	str	r3, [sp, #28]
34188744:	d193      	bne.n	3418866e <arm_mat_mult_f16+0x8e>
34188746:	e9dd 1013 	ldrd	r1, r0, [sp, #76]	@ 0x4c
3418874a:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418874c:	462c      	mov	r4, r5
3418874e:	e9dd 5616 	ldrd	r5, r6, [sp, #88]	@ 0x58
34188752:	9b15      	ldr	r3, [sp, #84]	@ 0x54
34188754:	fb05 6602 	mla	r6, r5, r2, r6
34188758:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418875a:	f8dd e03c 	ldr.w	lr, [sp, #60]	@ 0x3c
3418875e:	fb05 3302 	mla	r3, r5, r2, r3
34188762:	f011 0203 	ands.w	r2, r1, #3
34188766:	d03c      	beq.n	341887e2 <arm_mat_mult_f16+0x202>
34188768:	f000 0107 	and.w	r1, r0, #7
3418876c:	f011 e801 	vctp.16	r1
34188770:	ea4f 0be0 	mov.w	fp, r0, asr #3
34188774:	9103      	str	r1, [sp, #12]
34188776:	0061      	lsls	r1, r4, #1
34188778:	9101      	str	r1, [sp, #4]
3418877a:	ea4f 110b 	mov.w	r1, fp, lsl #4
3418877e:	9102      	str	r1, [sp, #8]
34188780:	eefd 1a10 	vmrs	r1, p0
34188784:	f240 0c00 	movw	ip, #0
34188788:	46f2      	mov	sl, lr
3418878a:	fb04 f800 	mul.w	r8, r4, r0
3418878e:	0045      	lsls	r5, r0, #1
34188790:	f104 39ff 	add.w	r9, r4, #4294967295	@ 0xffffffff
34188794:	fb05 f909 	mul.w	r9, r5, r9
34188798:	f1c8 0808 	rsb	r8, r8, #8
3418879c:	b288      	uxth	r0, r1
3418879e:	ea4f 0848 	mov.w	r8, r8, lsl #1
341887a2:	eb06 170b 	add.w	r7, r6, fp, lsl #4
341887a6:	f8cd b010 	str.w	fp, [sp, #16]
341887aa:	f8ad 0014 	strh.w	r0, [sp, #20]
341887ae:	9902      	ldr	r1, [sp, #8]
341887b0:	1a78      	subs	r0, r7, r1
341887b2:	9904      	ldr	r1, [sp, #16]
341887b4:	2900      	cmp	r1, #0
341887b6:	f000 80a4 	beq.w	34188902 <arm_mat_mult_f16+0x322>
341887ba:	46d3      	mov	fp, sl
341887bc:	eea6 cb30 	vdup.16	q3, ip
341887c0:	2c00      	cmp	r4, #0
341887c2:	d15f      	bne.n	34188884 <arm_mat_mult_f16+0x2a4>
341887c4:	eca0 7e88 	vstrh.16	q3, [r0], #16
341887c8:	4287      	cmp	r7, r0
341887ca:	4639      	mov	r1, r7
341887cc:	f10b 0b10 	add.w	fp, fp, #16
341887d0:	d1f4      	bne.n	341887bc <arm_mat_mult_f16+0x1dc>
341887d2:	9803      	ldr	r0, [sp, #12]
341887d4:	2800      	cmp	r0, #0
341887d6:	d172      	bne.n	341888be <arm_mat_mult_f16+0x2de>
341887d8:	9901      	ldr	r1, [sp, #4]
341887da:	3a01      	subs	r2, #1
341887dc:	440b      	add	r3, r1
341887de:	442f      	add	r7, r5
341887e0:	d1e5      	bne.n	341887ae <arm_mat_mult_f16+0x1ce>
341887e2:	2000      	movs	r0, #0
341887e4:	b019      	add	sp, #100	@ 0x64
341887e6:	ecbd 8b0c 	vpop	{d8-d13}
341887ea:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341887ee:	f240 0300 	movw	r3, #0
341887f2:	eea4 3b30 	vdup.16	q2, r3
341887f6:	9f01      	ldr	r7, [sp, #4]
341887f8:	980c      	ldr	r0, [sp, #48]	@ 0x30
341887fa:	9b00      	ldr	r3, [sp, #0]
341887fc:	463a      	mov	r2, r7
341887fe:	1819      	adds	r1, r3, r0
34188800:	ef24 2154 	vmov	q1, q2
34188804:	ef24 0154 	vmov	q0, q2
34188808:	ef24 8154 	vmov	q4, q2
3418880c:	1838      	adds	r0, r7, r0
3418880e:	b325      	cbz	r5, 3418885a <arm_mat_mult_f16+0x27a>
34188810:	f045 e001 	dls	lr, r5
34188814:	eefd 7a10 	vmrs	r7, p0
34188818:	9404      	str	r4, [sp, #16]
3418881a:	f8bd 4048 	ldrh.w	r4, [sp, #72]	@ 0x48
3418881e:	9502      	str	r5, [sp, #8]
34188820:	eeed 4a10 	vmsr	p0, r4
34188824:	fe71 0f4d 	vpst
34188828:	ed96 7e80 	vldrht.u16	q3, [r6, #0]
3418882c:	f833 5b02 	ldrh.w	r5, [r3], #2
34188830:	445e      	add	r6, fp
34188832:	fe37 4e45 	vfma.f16	q2, q3, r5
34188836:	f832 5b02 	ldrh.w	r5, [r2], #2
3418883a:	fe37 8e45 	vfma.f16	q4, q3, r5
3418883e:	f831 5b02 	ldrh.w	r5, [r1], #2
34188842:	fe37 0e45 	vfma.f16	q0, q3, r5
34188846:	f830 5b02 	ldrh.w	r5, [r0], #2
3418884a:	fe37 2e45 	vfma.f16	q1, q3, r5
3418884e:	f00f c819 	le	lr, 34188820 <arm_mat_mult_f16+0x240>
34188852:	eeed 7a10 	vmsr	p0, r7
34188856:	9d02      	ldr	r5, [sp, #8]
34188858:	9c04      	ldr	r4, [sp, #16]
3418885a:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418885c:	fe71 0f4d 	vpst
34188860:	ed83 5e80 	vstrht.16	q2, [r3, #0]
34188864:	fe71 0f4d 	vpst
34188868:	ed89 9e80 	vstrht.16	q4, [r9, #0]
3418886c:	fe71 0f4d 	vpst
34188870:	ed88 1e80 	vstrht.16	q0, [r8, #0]
34188874:	fe71 0f4d 	vpst
34188878:	ed8c 3e80 	vstrht.16	q1, [ip, #0]
3418887c:	e755      	b.n	3418872a <arm_mat_mult_f16+0x14a>
3418887e:	9e0f      	ldr	r6, [sp, #60]	@ 0x3c
34188880:	940b      	str	r4, [sp, #44]	@ 0x2c
34188882:	e74f      	b.n	34188724 <arm_mat_mult_f16+0x144>
34188884:	9200      	str	r2, [sp, #0]
34188886:	465a      	mov	r2, fp
34188888:	4619      	mov	r1, r3
3418888a:	f044 e001 	dls	lr, r4
3418888e:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
34188892:	f831 6b02 	ldrh.w	r6, [r1], #2
34188896:	442a      	add	r2, r5
34188898:	fe35 6e46 	vfma.f16	q3, q2, r6
3418889c:	f00f c809 	le	lr, 3418888e <arm_mat_mult_f16+0x2ae>
341888a0:	eca0 7e88 	vstrh.16	q3, [r0], #16
341888a4:	44ab      	add	fp, r5
341888a6:	44cb      	add	fp, r9
341888a8:	42b8      	cmp	r0, r7
341888aa:	4639      	mov	r1, r7
341888ac:	44c3      	add	fp, r8
341888ae:	d002      	beq.n	341888b6 <arm_mat_mult_f16+0x2d6>
341888b0:	eea6 cb30 	vdup.16	q3, ip
341888b4:	e7e7      	b.n	34188886 <arm_mat_mult_f16+0x2a6>
341888b6:	9803      	ldr	r0, [sp, #12]
341888b8:	9a00      	ldr	r2, [sp, #0]
341888ba:	2800      	cmp	r0, #0
341888bc:	d08c      	beq.n	341887d8 <arm_mat_mult_f16+0x1f8>
341888be:	eea6 cb30 	vdup.16	q3, ip
341888c2:	b1cc      	cbz	r4, 341888f8 <arm_mat_mult_f16+0x318>
341888c4:	9706      	str	r7, [sp, #24]
341888c6:	461e      	mov	r6, r3
341888c8:	eefd 7a10 	vmrs	r7, p0
341888cc:	f044 e001 	dls	lr, r4
341888d0:	9400      	str	r4, [sp, #0]
341888d2:	f8bd 4014 	ldrh.w	r4, [sp, #20]
341888d6:	eeed 4a10 	vmsr	p0, r4
341888da:	fe71 0f4d 	vpst
341888de:	ed9b 5e80 	vldrht.u16	q2, [fp, #0]
341888e2:	f836 0b02 	ldrh.w	r0, [r6], #2
341888e6:	44ab      	add	fp, r5
341888e8:	fe35 6e40 	vfma.f16	q3, q2, r0
341888ec:	f00f c80d 	le	lr, 341888d6 <arm_mat_mult_f16+0x2f6>
341888f0:	eeed 7a10 	vmsr	p0, r7
341888f4:	9c00      	ldr	r4, [sp, #0]
341888f6:	9f06      	ldr	r7, [sp, #24]
341888f8:	fe71 0f4d 	vpst
341888fc:	ed81 7e80 	vstrht.16	q3, [r1, #0]
34188900:	e76a      	b.n	341887d8 <arm_mat_mult_f16+0x1f8>
34188902:	4601      	mov	r1, r0
34188904:	46d3      	mov	fp, sl
34188906:	e764      	b.n	341887d2 <arm_mat_mult_f16+0x1f2>
34188908:	42a1      	cmp	r1, r4
3418890a:	f47f ae7a 	bne.w	34188602 <arm_mat_mult_f16+0x22>
3418890e:	2902      	cmp	r1, #2
34188910:	d050      	beq.n	341889b4 <arm_mat_mult_f16+0x3d4>
34188912:	2903      	cmp	r1, #3
34188914:	d06d      	beq.n	341889f2 <arm_mat_mult_f16+0x412>
34188916:	2904      	cmp	r1, #4
34188918:	f47f ae73 	bne.w	34188602 <arm_mat_mult_f16+0x22>
3418891c:	4852      	ldr	r0, [pc, #328]	@ (34188a68 <arm_mat_mult_f16+0x488>)
3418891e:	4c53      	ldr	r4, [pc, #332]	@ (34188a6c <arm_mat_mult_f16+0x48c>)
34188920:	2208      	movs	r2, #8
34188922:	ed90 5e80 	vldrh.u16	q2, [r0, #0]
34188926:	ed94 7e80 	vldrh.u16	q3, [r4, #0]
3418892a:	fc93 0e95 	vldrh.u16	q0, [r3, q2, uxtw #1]
3418892e:	fc9e 2e97 	vldrh.u16	q1, [lr, q3, uxtw #1]
34188932:	2407      	movs	r4, #7
34188934:	ee15 4f42 	vadd.i16	q2, q2, r2
34188938:	ff10 0d52 	vmul.f16	q0, q0, q1
3418893c:	fc93 ae95 	vldrh.u16	q5, [r3, q2, uxtw #1]
34188940:	ee15 9f44 	vsub.i16	q4, q2, r4
34188944:	ee17 6f41 	vadd.i16	q3, q3, r1
34188948:	fc93 ce99 	vldrh.u16	q6, [r3, q4, uxtw #1]
3418894c:	ff1a 2d52 	vmul.f16	q1, q5, q1
34188950:	ef20 4150 	vmov	q2, q0
34188954:	ee19 af42 	vadd.i16	q5, q4, r2
34188958:	fc9e 8e97 	vldrh.u16	q4, [lr, q3, uxtw #1]
3418895c:	ee1b 1f44 	vsub.i16	q0, q5, r4
34188960:	ef1c 4c58 	vfma.f16	q2, q6, q4
34188964:	ee17 6f41 	vadd.i16	q3, q3, r1
34188968:	fc93 ce9b 	vldrh.u16	q6, [r3, q5, uxtw #1]
3418896c:	ee11 af42 	vadd.i16	q5, q0, r2
34188970:	ef1c 2c58 	vfma.f16	q1, q6, q4
34188974:	fc9e 8e97 	vldrh.u16	q4, [lr, q3, uxtw #1]
34188978:	fc93 ce91 	vldrh.u16	q6, [r3, q0, uxtw #1]
3418897c:	ee17 6f41 	vadd.i16	q3, q3, r1
34188980:	ef1c 4c58 	vfma.f16	q2, q6, q4
34188984:	fc9e 0e97 	vldrh.u16	q0, [lr, q3, uxtw #1]
34188988:	fc93 ce9b 	vldrh.u16	q6, [r3, q5, uxtw #1]
3418898c:	ee1b 7f44 	vsub.i16	q3, q5, r4
34188990:	ef1c 2c58 	vfma.f16	q1, q6, q4
34188994:	fc93 8e97 	vldrh.u16	q4, [r3, q3, uxtw #1]
34188998:	ee17 6f42 	vadd.i16	q3, q3, r2
3418899c:	4630      	mov	r0, r6
3418899e:	ef18 4c50 	vfma.f16	q2, q4, q0
341889a2:	fc93 8e97 	vldrh.u16	q4, [r3, q3, uxtw #1]
341889a6:	eca0 5e88 	vstrh.16	q2, [r0], #16
341889aa:	ef18 2c50 	vfma.f16	q1, q4, q0
341889ae:	ed80 3e80 	vstrh.16	q1, [r0, #0]
341889b2:	e716      	b.n	341887e2 <arm_mat_mult_f16+0x202>
341889b4:	482e      	ldr	r0, [pc, #184]	@ (34188a70 <arm_mat_mult_f16+0x490>)
341889b6:	4a2f      	ldr	r2, [pc, #188]	@ (34188a74 <arm_mat_mult_f16+0x494>)
341889b8:	ed90 3e80 	vldrh.u16	q1, [r0, #0]
341889bc:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
341889c0:	2001      	movs	r0, #1
341889c2:	fc9e 0e95 	vldrh.u16	q0, [lr, q2, uxtw #1]
341889c6:	fc93 6e93 	vldrh.u16	q3, [r3, q1, uxtw #1]
341889ca:	ee15 4f41 	vadd.i16	q2, q2, r1
341889ce:	ee13 2f40 	vadd.i16	q1, q1, r0
341889d2:	ff16 6d50 	vmul.f16	q3, q3, q0
341889d6:	2204      	movs	r2, #4
341889d8:	fc93 0e93 	vldrh.u16	q0, [r3, q1, uxtw #1]
341889dc:	fc9e 2e95 	vldrh.u16	q1, [lr, q2, uxtw #1]
341889e0:	f012 e801 	vctp.16	r2
341889e4:	ef10 6c52 	vfma.f16	q3, q0, q1
341889e8:	fe71 0f4d 	vpst
341889ec:	ed86 7e80 	vstrht.16	q3, [r6, #0]
341889f0:	e6f7      	b.n	341887e2 <arm_mat_mult_f16+0x202>
341889f2:	4a21      	ldr	r2, [pc, #132]	@ (34188a78 <arm_mat_mult_f16+0x498>)
341889f4:	ed92 3e80 	vldrh.u16	q1, [r2, #0]
341889f8:	4a20      	ldr	r2, [pc, #128]	@ (34188a7c <arm_mat_mult_f16+0x49c>)
341889fa:	fc93 6e93 	vldrh.u16	q3, [r3, q1, uxtw #1]
341889fe:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
34188a02:	2201      	movs	r2, #1
34188a04:	ee13 2f42 	vadd.i16	q1, q1, r2
34188a08:	fc9e 0e95 	vldrh.u16	q0, [lr, q2, uxtw #1]
34188a0c:	fc93 8e93 	vldrh.u16	q4, [r3, q1, uxtw #1]
34188a10:	ee15 4f41 	vadd.i16	q2, q2, r1
34188a14:	ee13 2f42 	vadd.i16	q1, q1, r2
34188a18:	ff16 6d50 	vmul.f16	q3, q3, q0
34188a1c:	fc93 0e93 	vldrh.u16	q0, [r3, q1, uxtw #1]
34188a20:	fc9e 2e95 	vldrh.u16	q1, [lr, q2, uxtw #1]
34188a24:	ee15 4f41 	vadd.i16	q2, q2, r1
34188a28:	ef18 6c52 	vfma.f16	q3, q4, q1
34188a2c:	fc9e 2e95 	vldrh.u16	q1, [lr, q2, uxtw #1]
34188a30:	ef10 6c52 	vfma.f16	q3, q0, q1
34188a34:	ed86 7e80 	vstrh.16	q3, [r6, #0]
34188a38:	687b      	ldr	r3, [r7, #4]
34188a3a:	686a      	ldr	r2, [r5, #4]
34188a3c:	ed93 7905 	vldr.16	s14, [r3, #10]
34188a40:	edd2 7907 	vldr.16	s15, [r2, #14]
34188a44:	edd2 5906 	vldr.16	s11, [r2, #12]
34188a48:	ee67 7987 	vmul.f16	s15, s15, s14
34188a4c:	ed93 6902 	vldr.16	s12, [r3, #4]
34188a50:	edd2 6908 	vldr.16	s13, [r2, #16]
34188a54:	ed93 7908 	vldr.16	s14, [r3, #16]
34188a58:	eee5 7986 	vfma.f16	s15, s11, s12
34188a5c:	eee6 7987 	vfma.f16	s15, s13, s14
34188a60:	edc6 7908 	vstr.16	s15, [r6, #16]
34188a64:	e6bd      	b.n	341887e2 <arm_mat_mult_f16+0x202>
34188a66:	bf00      	nop
34188a68:	34196910 	.word	0x34196910
34188a6c:	34196900 	.word	0x34196900
34188a70:	34196950 	.word	0x34196950
34188a74:	34196940 	.word	0x34196940
34188a78:	34196930 	.word	0x34196930
34188a7c:	34196920 	.word	0x34196920

34188a80 <arm_mat_mult_f32>:
34188a80:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34188a84:	460e      	mov	r6, r1
34188a86:	ed2d 8b08 	vpush	{d8-d11}
34188a8a:	6853      	ldr	r3, [r2, #4]
34188a8c:	6872      	ldr	r2, [r6, #4]
34188a8e:	b099      	sub	sp, #100	@ 0x64
34188a90:	8805      	ldrh	r5, [r0, #0]
34188a92:	920b      	str	r2, [sp, #44]	@ 0x2c
34188a94:	8872      	ldrh	r2, [r6, #2]
34188a96:	4619      	mov	r1, r3
34188a98:	9312      	str	r3, [sp, #72]	@ 0x48
34188a9a:	6843      	ldr	r3, [r0, #4]
34188a9c:	4295      	cmp	r5, r2
34188a9e:	469c      	mov	ip, r3
34188aa0:	8844      	ldrh	r4, [r0, #2]
34188aa2:	f000 8190 	beq.w	34188dc6 <arm_mat_mult_f32+0x346>
34188aa6:	10ae      	asrs	r6, r5, #2
34188aa8:	f000 80b1 	beq.w	34188c0e <arm_mat_mult_f32+0x18e>
34188aac:	f002 0103 	and.w	r1, r2, #3
34188ab0:	f021 e801 	vctp.32	r1
34188ab4:	9111      	str	r1, [sp, #68]	@ 0x44
34188ab6:	fb04 f102 	mul.w	r1, r4, r2
34188aba:	9812      	ldr	r0, [sp, #72]	@ 0x48
34188abc:	f1c1 0104 	rsb	r1, r1, #4
34188ac0:	0089      	lsls	r1, r1, #2
34188ac2:	9000      	str	r0, [sp, #0]
34188ac4:	9103      	str	r1, [sp, #12]
34188ac6:	1e60      	subs	r0, r4, #1
34188ac8:	0091      	lsls	r1, r2, #2
34188aca:	fb01 f700 	mul.w	r7, r1, r0
34188ace:	1090      	asrs	r0, r2, #2
34188ad0:	9010      	str	r0, [sp, #64]	@ 0x40
34188ad2:	eb02 0042 	add.w	r0, r2, r2, lsl #1
34188ad6:	9706      	str	r7, [sp, #24]
34188ad8:	0087      	lsls	r7, r0, #2
34188ada:	970a      	str	r7, [sp, #40]	@ 0x28
34188adc:	9812      	ldr	r0, [sp, #72]	@ 0x48
34188ade:	0117      	lsls	r7, r2, #4
34188ae0:	970e      	str	r7, [sp, #56]	@ 0x38
34188ae2:	1097      	asrs	r7, r2, #2
34188ae4:	eb00 1007 	add.w	r0, r0, r7, lsl #4
34188ae8:	9007      	str	r0, [sp, #28]
34188aea:	eb03 0084 	add.w	r0, r3, r4, lsl #2
34188aee:	9001      	str	r0, [sp, #4]
34188af0:	00d0      	lsls	r0, r2, #3
34188af2:	9009      	str	r0, [sp, #36]	@ 0x24
34188af4:	00e0      	lsls	r0, r4, #3
34188af6:	900d      	str	r0, [sp, #52]	@ 0x34
34188af8:	eefd 0a10 	vmrs	r0, p0
34188afc:	9608      	str	r6, [sp, #32]
34188afe:	9616      	str	r6, [sp, #88]	@ 0x58
34188b00:	4626      	mov	r6, r4
34188b02:	e9cd 5214 	strd	r5, r2, [sp, #80]	@ 0x50
34188b06:	ea4f 1c04 	mov.w	ip, r4, lsl #4
34188b0a:	fa1f fb80 	uxth.w	fp, r0
34188b0e:	9d00      	ldr	r5, [sp, #0]
34188b10:	9302      	str	r3, [sp, #8]
34188b12:	f8cd c03c 	str.w	ip, [sp, #60]	@ 0x3c
34188b16:	9317      	str	r3, [sp, #92]	@ 0x5c
34188b18:	f8ad b04e 	strh.w	fp, [sp, #78]	@ 0x4e
34188b1c:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34188b1e:	eb01 0a05 	add.w	sl, r1, r5
34188b22:	eb05 0903 	add.w	r9, r5, r3
34188b26:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34188b28:	eb05 0803 	add.w	r8, r5, r3
34188b2c:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34188b2e:	2b00      	cmp	r3, #0
34188b30:	f000 80ef 	beq.w	34188d12 <arm_mat_mult_f32+0x292>
34188b34:	46ab      	mov	fp, r5
34188b36:	469c      	mov	ip, r3
34188b38:	9a02      	ldr	r2, [sp, #8]
34188b3a:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34188b3c:	9f0b      	ldr	r7, [sp, #44]	@ 0x2c
34188b3e:	441a      	add	r2, r3
34188b40:	9204      	str	r2, [sp, #16]
34188b42:	9a01      	ldr	r2, [sp, #4]
34188b44:	950c      	str	r5, [sp, #48]	@ 0x30
34188b46:	18d3      	adds	r3, r2, r3
34188b48:	9305      	str	r3, [sp, #20]
34188b4a:	2300      	movs	r3, #0
34188b4c:	eea4 3b10 	vdup.32	q2, r3
34188b50:	ef24 2154 	vmov	q1, q2
34188b54:	ef24 0154 	vmov	q0, q2
34188b58:	ef24 8154 	vmov	q4, q2
34188b5c:	b306      	cbz	r6, 34188ba0 <arm_mat_mult_f32+0x120>
34188b5e:	e9dd 4504 	ldrd	r4, r5, [sp, #16]
34188b62:	e9dd 0201 	ldrd	r0, r2, [sp, #4]
34188b66:	463b      	mov	r3, r7
34188b68:	f046 e001 	dls	lr, r6
34188b6c:	9600      	str	r6, [sp, #0]
34188b6e:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
34188b72:	f852 6b04 	ldr.w	r6, [r2], #4
34188b76:	440b      	add	r3, r1
34188b78:	ee37 4e46 	vfma.f32	q2, q3, r6
34188b7c:	f850 6b04 	ldr.w	r6, [r0], #4
34188b80:	ee37 8e46 	vfma.f32	q4, q3, r6
34188b84:	f854 6b04 	ldr.w	r6, [r4], #4
34188b88:	ee37 0e46 	vfma.f32	q0, q3, r6
34188b8c:	f855 6b04 	ldr.w	r6, [r5], #4
34188b90:	ee37 2e46 	vfma.f32	q1, q3, r6
34188b94:	f00f c815 	le	lr, 34188b6e <arm_mat_mult_f32+0xee>
34188b98:	9b06      	ldr	r3, [sp, #24]
34188b9a:	440f      	add	r7, r1
34188b9c:	9e00      	ldr	r6, [sp, #0]
34188b9e:	441f      	add	r7, r3
34188ba0:	ecab 5f04 	vstrw.32	q2, [fp], #16
34188ba4:	9b03      	ldr	r3, [sp, #12]
34188ba6:	f1bc 0c01 	subs.w	ip, ip, #1
34188baa:	ecaa 9f04 	vstrw.32	q4, [sl], #16
34188bae:	441f      	add	r7, r3
34188bb0:	eca9 1f04 	vstrw.32	q0, [r9], #16
34188bb4:	eca8 3f04 	vstrw.32	q1, [r8], #16
34188bb8:	d1c7      	bne.n	34188b4a <arm_mat_mult_f32+0xca>
34188bba:	9b07      	ldr	r3, [sp, #28]
34188bbc:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
34188bbe:	469c      	mov	ip, r3
34188bc0:	eb03 0802 	add.w	r8, r3, r2
34188bc4:	9a09      	ldr	r2, [sp, #36]	@ 0x24
34188bc6:	9d0c      	ldr	r5, [sp, #48]	@ 0x30
34188bc8:	eb03 0902 	add.w	r9, r3, r2
34188bcc:	eb01 0a03 	add.w	sl, r1, r3
34188bd0:	9b11      	ldr	r3, [sp, #68]	@ 0x44
34188bd2:	2b00      	cmp	r3, #0
34188bd4:	d158      	bne.n	34188c88 <arm_mat_mult_f32+0x208>
34188bd6:	9b02      	ldr	r3, [sp, #8]
34188bd8:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
34188bda:	9807      	ldr	r0, [sp, #28]
34188bdc:	4413      	add	r3, r2
34188bde:	9302      	str	r3, [sp, #8]
34188be0:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34188be2:	4418      	add	r0, r3
34188be4:	441d      	add	r5, r3
34188be6:	9b01      	ldr	r3, [sp, #4]
34188be8:	9007      	str	r0, [sp, #28]
34188bea:	4413      	add	r3, r2
34188bec:	9301      	str	r3, [sp, #4]
34188bee:	9b08      	ldr	r3, [sp, #32]
34188bf0:	3b01      	subs	r3, #1
34188bf2:	9308      	str	r3, [sp, #32]
34188bf4:	d192      	bne.n	34188b1c <arm_mat_mult_f32+0x9c>
34188bf6:	4694      	mov	ip, r2
34188bf8:	e9dd 5214 	ldrd	r5, r2, [sp, #80]	@ 0x50
34188bfc:	9912      	ldr	r1, [sp, #72]	@ 0x48
34188bfe:	980e      	ldr	r0, [sp, #56]	@ 0x38
34188c00:	4634      	mov	r4, r6
34188c02:	e9dd 6316 	ldrd	r6, r3, [sp, #88]	@ 0x58
34188c06:	fb06 1100 	mla	r1, r6, r0, r1
34188c0a:	fb06 3c0c 	mla	ip, r6, ip, r3
34188c0e:	f015 0503 	ands.w	r5, r5, #3
34188c12:	d033      	beq.n	34188c7c <arm_mat_mult_f32+0x1fc>
34188c14:	fb04 f902 	mul.w	r9, r4, r2
34188c18:	1093      	asrs	r3, r2, #2
34188c1a:	0090      	lsls	r0, r2, #2
34188c1c:	f002 0203 	and.w	r2, r2, #3
34188c20:	f1c9 0904 	rsb	r9, r9, #4
34188c24:	9202      	str	r2, [sp, #8]
34188c26:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
34188c2a:	00a2      	lsls	r2, r4, #2
34188c2c:	9203      	str	r2, [sp, #12]
34188c2e:	46ab      	mov	fp, r5
34188c30:	462a      	mov	r2, r5
34188c32:	fb00 fa0a 	mul.w	sl, r0, sl
34188c36:	ea4f 0989 	mov.w	r9, r9, lsl #2
34188c3a:	011e      	lsls	r6, r3, #4
34188c3c:	2b00      	cmp	r3, #0
34188c3e:	f000 80cd 	beq.w	34188ddc <arm_mat_mult_f32+0x35c>
34188c42:	f04f 0800 	mov.w	r8, #0
34188c46:	461a      	mov	r2, r3
34188c48:	465f      	mov	r7, fp
34188c4a:	9604      	str	r6, [sp, #16]
34188c4c:	4693      	mov	fp, r2
34188c4e:	460b      	mov	r3, r1
34188c50:	4616      	mov	r6, r2
34188c52:	9d0b      	ldr	r5, [sp, #44]	@ 0x2c
34188c54:	eea6 8b10 	vdup.32	q3, r8
34188c58:	2c00      	cmp	r4, #0
34188c5a:	d15d      	bne.n	34188d18 <arm_mat_mult_f32+0x298>
34188c5c:	3e01      	subs	r6, #1
34188c5e:	eca3 7f04 	vstrw.32	q3, [r3], #16
34188c62:	f105 0510 	add.w	r5, r5, #16
34188c66:	f10b 3bff 	add.w	fp, fp, #4294967295	@ 0xffffffff
34188c6a:	d1f3      	bne.n	34188c54 <arm_mat_mult_f32+0x1d4>
34188c6c:	9b02      	ldr	r3, [sp, #8]
34188c6e:	2b00      	cmp	r3, #0
34188c70:	d171      	bne.n	34188d56 <arm_mat_mult_f32+0x2d6>
34188c72:	9b03      	ldr	r3, [sp, #12]
34188c74:	3f01      	subs	r7, #1
34188c76:	449c      	add	ip, r3
34188c78:	4401      	add	r1, r0
34188c7a:	d1e7      	bne.n	34188c4c <arm_mat_mult_f32+0x1cc>
34188c7c:	2000      	movs	r0, #0
34188c7e:	b019      	add	sp, #100	@ 0x64
34188c80:	ecbd 8b08 	vpop	{d8-d11}
34188c84:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34188c88:	2300      	movs	r3, #0
34188c8a:	eea4 3b10 	vdup.32	q2, r3
34188c8e:	e9dd 2301 	ldrd	r2, r3, [sp, #4]
34188c92:	9c0d      	ldr	r4, [sp, #52]	@ 0x34
34188c94:	ef24 2154 	vmov	q1, q2
34188c98:	1918      	adds	r0, r3, r4
34188c9a:	ef24 0154 	vmov	q0, q2
34188c9e:	ef24 8154 	vmov	q4, q2
34188ca2:	1914      	adds	r4, r2, r4
34188ca4:	b326      	cbz	r6, 34188cf0 <arm_mat_mult_f32+0x270>
34188ca6:	f046 e001 	dls	lr, r6
34188caa:	eefd ba10 	vmrs	fp, p0
34188cae:	9504      	str	r5, [sp, #16]
34188cb0:	f8bd 504e 	ldrh.w	r5, [sp, #78]	@ 0x4e
34188cb4:	9600      	str	r6, [sp, #0]
34188cb6:	eeed 5a10 	vmsr	p0, r5
34188cba:	fe71 0f4d 	vpst
34188cbe:	ed97 7f00 	vldrwt.u32	q3, [r7, #0]
34188cc2:	f853 6b04 	ldr.w	r6, [r3], #4
34188cc6:	440f      	add	r7, r1
34188cc8:	ee37 4e46 	vfma.f32	q2, q3, r6
34188ccc:	f852 6b04 	ldr.w	r6, [r2], #4
34188cd0:	ee37 8e46 	vfma.f32	q4, q3, r6
34188cd4:	f850 6b04 	ldr.w	r6, [r0], #4
34188cd8:	ee37 0e46 	vfma.f32	q0, q3, r6
34188cdc:	f854 6b04 	ldr.w	r6, [r4], #4
34188ce0:	ee37 2e46 	vfma.f32	q1, q3, r6
34188ce4:	f00f c819 	le	lr, 34188cb6 <arm_mat_mult_f32+0x236>
34188ce8:	eeed ba10 	vmsr	p0, fp
34188cec:	9e00      	ldr	r6, [sp, #0]
34188cee:	9d04      	ldr	r5, [sp, #16]
34188cf0:	fe71 0f4d 	vpst
34188cf4:	ed8c 5f00 	vstrwt.32	q2, [ip, #0]
34188cf8:	fe71 0f4d 	vpst
34188cfc:	ed8a 9f00 	vstrwt.32	q4, [sl, #0]
34188d00:	fe71 0f4d 	vpst
34188d04:	ed89 1f00 	vstrwt.32	q0, [r9, #0]
34188d08:	fe71 0f4d 	vpst
34188d0c:	ed88 3f00 	vstrwt.32	q1, [r8, #0]
34188d10:	e761      	b.n	34188bd6 <arm_mat_mult_f32+0x156>
34188d12:	46ac      	mov	ip, r5
34188d14:	9f0b      	ldr	r7, [sp, #44]	@ 0x2c
34188d16:	e75b      	b.n	34188bd0 <arm_mat_mult_f32+0x150>
34188d18:	e9cd 2100 	strd	r2, r1, [sp]
34188d1c:	462a      	mov	r2, r5
34188d1e:	4661      	mov	r1, ip
34188d20:	f044 e001 	dls	lr, r4
34188d24:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34188d28:	f851 6b04 	ldr.w	r6, [r1], #4
34188d2c:	4402      	add	r2, r0
34188d2e:	ee35 6e46 	vfma.f32	q3, q2, r6
34188d32:	f00f c809 	le	lr, 34188d24 <arm_mat_mult_f32+0x2a4>
34188d36:	4405      	add	r5, r0
34188d38:	4455      	add	r5, sl
34188d3a:	f1bb 0b01 	subs.w	fp, fp, #1
34188d3e:	eca3 7f04 	vstrw.32	q3, [r3], #16
34188d42:	444d      	add	r5, r9
34188d44:	d002      	beq.n	34188d4c <arm_mat_mult_f32+0x2cc>
34188d46:	eea6 8b10 	vdup.32	q3, r8
34188d4a:	e7e7      	b.n	34188d1c <arm_mat_mult_f32+0x29c>
34188d4c:	9b02      	ldr	r3, [sp, #8]
34188d4e:	e9dd 2100 	ldrd	r2, r1, [sp]
34188d52:	2b00      	cmp	r3, #0
34188d54:	d08d      	beq.n	34188c72 <arm_mat_mult_f32+0x1f2>
34188d56:	4613      	mov	r3, r2
34188d58:	9e04      	ldr	r6, [sp, #16]
34188d5a:	46bb      	mov	fp, r7
34188d5c:	198f      	adds	r7, r1, r6
34188d5e:	9a02      	ldr	r2, [sp, #8]
34188d60:	f022 e801 	vctp.32	r2
34188d64:	eefd 8a10 	vmrs	r8, p0
34188d68:	fa1f f288 	uxth.w	r2, r8
34188d6c:	9201      	str	r2, [sp, #4]
34188d6e:	2200      	movs	r2, #0
34188d70:	eea6 2b10 	vdup.32	q3, r2
34188d74:	b1a4      	cbz	r4, 34188da0 <arm_mat_mult_f32+0x320>
34188d76:	9a01      	ldr	r2, [sp, #4]
34188d78:	f044 e001 	dls	lr, r4
34188d7c:	eeed 2a10 	vmsr	p0, r2
34188d80:	4662      	mov	r2, ip
34188d82:	f8cd c000 	str.w	ip, [sp]
34188d86:	9404      	str	r4, [sp, #16]
34188d88:	fe71 0f4d 	vpst
34188d8c:	ed95 5f00 	vldrwt.u32	q2, [r5, #0]
34188d90:	f852 4b04 	ldr.w	r4, [r2], #4
34188d94:	4405      	add	r5, r0
34188d96:	ee35 6e44 	vfma.f32	q3, q2, r4
34188d9a:	f00f c80b 	le	lr, 34188d88 <arm_mat_mult_f32+0x308>
34188d9e:	9c04      	ldr	r4, [sp, #16]
34188da0:	eeed 8a10 	vmsr	p0, r8
34188da4:	9a03      	ldr	r2, [sp, #12]
34188da6:	f1bb 0b01 	subs.w	fp, fp, #1
34188daa:	fe71 0f4d 	vpst
34188dae:	ed87 7f00 	vstrwt.32	q3, [r7, #0]
34188db2:	4494      	add	ip, r2
34188db4:	4401      	add	r1, r0
34188db6:	f43f af61 	beq.w	34188c7c <arm_mat_mult_f32+0x1fc>
34188dba:	2b00      	cmp	r3, #0
34188dbc:	f47f af41 	bne.w	34188c42 <arm_mat_mult_f32+0x1c2>
34188dc0:	460f      	mov	r7, r1
34188dc2:	9d0b      	ldr	r5, [sp, #44]	@ 0x2c
34188dc4:	e7d3      	b.n	34188d6e <arm_mat_mult_f32+0x2ee>
34188dc6:	42a5      	cmp	r5, r4
34188dc8:	f47f ae6d 	bne.w	34188aa6 <arm_mat_mult_f32+0x26>
34188dcc:	1e6e      	subs	r6, r5, #1
34188dce:	2e03      	cmp	r6, #3
34188dd0:	f63f ae69 	bhi.w	34188aa6 <arm_mat_mult_f32+0x26>
34188dd4:	e8df f006 	tbb	[pc, r6]
34188dd8:	096aacc9 	.word	0x096aacc9
34188ddc:	9d02      	ldr	r5, [sp, #8]
34188dde:	2d00      	cmp	r5, #0
34188de0:	f040 80ce 	bne.w	34188f80 <arm_mat_mult_f32+0x500>
34188de4:	3a01      	subs	r2, #1
34188de6:	d1fd      	bne.n	34188de4 <arm_mat_mult_f32+0x364>
34188de8:	e748      	b.n	34188c7c <arm_mat_mult_f32+0x1fc>
34188dea:	edd3 5a0a 	vldr	s11, [r3, #40]	@ 0x28
34188dee:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34188df0:	681c      	ldr	r4, [r3, #0]
34188df2:	f102 0030 	add.w	r0, r2, #48	@ 0x30
34188df6:	ed92 3f08 	vldrw.u32	q1, [r2, #32]
34188dfa:	9002      	str	r0, [sp, #8]
34188dfc:	ecb2 7f04 	vldrw.u32	q3, [r2], #16
34188e00:	edcd 5a00 	vstr	s11, [sp]
34188e04:	edd3 5a0e 	vldr	s11, [r3, #56]	@ 0x38
34188e08:	edcd 5a01 	vstr	s11, [sp, #4]
34188e0c:	edd3 5a03 	vldr	s11, [r3, #12]
34188e10:	edcd 5a03 	vstr	s11, [sp, #12]
34188e14:	edd3 5a07 	vldr	s11, [r3, #28]
34188e18:	edcd 5a04 	vstr	s11, [sp, #16]
34188e1c:	ee37 8e64 	vmul.f32	q4, q3, r4
34188e20:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34188e24:	6919      	ldr	r1, [r3, #16]
34188e26:	f8d3 a004 	ldr.w	sl, [r3, #4]
34188e2a:	f8d3 c020 	ldr.w	ip, [r3, #32]
34188e2e:	6b1f      	ldr	r7, [r3, #48]	@ 0x30
34188e30:	ee37 0e61 	vmul.f32	q0, q3, r1
34188e34:	ee35 8e4a 	vfma.f32	q4, q2, sl
34188e38:	ee37 ae6c 	vmul.f32	q5, q3, ip
34188e3c:	ee37 6e67 	vmul.f32	q3, q3, r7
34188e40:	6b5d      	ldr	r5, [r3, #52]	@ 0x34
34188e42:	f8d3 8008 	ldr.w	r8, [r3, #8]
34188e46:	9a02      	ldr	r2, [sp, #8]
34188e48:	f8d3 9014 	ldr.w	r9, [r3, #20]
34188e4c:	6a5e      	ldr	r6, [r3, #36]	@ 0x24
34188e4e:	ee35 6e45 	vfma.f32	q3, q2, r5
34188e52:	ee35 0e49 	vfma.f32	q0, q2, r9
34188e56:	ee35 ae46 	vfma.f32	q5, q2, r6
34188e5a:	ee33 8e48 	vfma.f32	q4, q1, r8
34188e5e:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34188e62:	9a03      	ldr	r2, [sp, #12]
34188e64:	9d00      	ldr	r5, [sp, #0]
34188e66:	ee35 8e42 	vfma.f32	q4, q2, r2
34188e6a:	f8d3 e018 	ldr.w	lr, [r3, #24]
34188e6e:	ee33 ae45 	vfma.f32	q5, q1, r5
34188e72:	9d01      	ldr	r5, [sp, #4]
34188e74:	ee33 0e4e 	vfma.f32	q0, q1, lr
34188e78:	ee33 6e45 	vfma.f32	q3, q1, r5
34188e7c:	6adc      	ldr	r4, [r3, #44]	@ 0x2c
34188e7e:	f8d3 b03c 	ldr.w	fp, [r3, #60]	@ 0x3c
34188e82:	9b12      	ldr	r3, [sp, #72]	@ 0x48
34188e84:	ee35 ae44 	vfma.f32	q5, q2, r4
34188e88:	f103 0020 	add.w	r0, r3, #32
34188e8c:	f103 0130 	add.w	r1, r3, #48	@ 0x30
34188e90:	eca3 9f04 	vstrw.32	q4, [r3], #16
34188e94:	9a04      	ldr	r2, [sp, #16]
34188e96:	ee35 6e4b 	vfma.f32	q3, q2, fp
34188e9a:	ee35 0e42 	vfma.f32	q0, q2, r2
34188e9e:	ed83 1f00 	vstrw.32	q0, [r3, #0]
34188ea2:	ed80 bf00 	vstrw.32	q5, [r0, #0]
34188ea6:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34188eaa:	e6e7      	b.n	34188c7c <arm_mat_mult_f32+0x1fc>
34188eac:	f04f 0903 	mov.w	r9, #3
34188eb0:	f029 e801 	vctp.32	r9
34188eb4:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34188eb6:	f8d3 8000 	ldr.w	r8, [r3]
34188eba:	fe71 0f4d 	vpst
34188ebe:	ed92 3f06 	vldrwt.u32	q1, [r2, #24]
34188ec2:	fe71 0f4d 	vpst
34188ec6:	ecb2 7f03 	vldrwt.u32	q3, [r2], #12
34188eca:	fe71 0f4d 	vpst
34188ece:	ed92 9f00 	vldrwt.u32	q4, [r2, #0]
34188ed2:	ee37 0e68 	vmul.f32	q0, q3, r8
34188ed6:	f8d3 e00c 	ldr.w	lr, [r3, #12]
34188eda:	685f      	ldr	r7, [r3, #4]
34188edc:	ee37 4e6e 	vmul.f32	q2, q3, lr
34188ee0:	ee39 0e47 	vfma.f32	q0, q4, r7
34188ee4:	f8d3 c018 	ldr.w	ip, [r3, #24]
34188ee8:	689c      	ldr	r4, [r3, #8]
34188eea:	691e      	ldr	r6, [r3, #16]
34188eec:	ee37 6e6c 	vmul.f32	q3, q3, ip
34188ef0:	ee39 4e46 	vfma.f32	q2, q4, r6
34188ef4:	ee33 0e44 	vfma.f32	q0, q1, r4
34188ef8:	69dd      	ldr	r5, [r3, #28]
34188efa:	6959      	ldr	r1, [r3, #20]
34188efc:	9812      	ldr	r0, [sp, #72]	@ 0x48
34188efe:	f8d3 b020 	ldr.w	fp, [r3, #32]
34188f02:	ee39 6e45 	vfma.f32	q3, q4, r5
34188f06:	fe71 0f4d 	vpst
34188f0a:	ed80 1f00 	vstrwt.32	q0, [r0, #0]
34188f0e:	ee33 4e41 	vfma.f32	q2, q1, r1
34188f12:	f100 030c 	add.w	r3, r0, #12
34188f16:	ee33 6e4b 	vfma.f32	q3, q1, fp
34188f1a:	fe71 0f4d 	vpst
34188f1e:	ed83 5f00 	vstrwt.32	q2, [r3, #0]
34188f22:	f100 0c18 	add.w	ip, r0, #24
34188f26:	fe71 0f4d 	vpst
34188f2a:	ed8c 7f00 	vstrwt.32	q3, [ip, #0]
34188f2e:	e6a5      	b.n	34188c7c <arm_mat_mult_f32+0x1fc>
34188f30:	4915      	ldr	r1, [pc, #84]	@ (34188f88 <arm_mat_mult_f32+0x508>)
34188f32:	4a16      	ldr	r2, [pc, #88]	@ (34188f8c <arm_mat_mult_f32+0x50c>)
34188f34:	ed91 1f00 	vldrw.u32	q0, [r1, #0]
34188f38:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34188f3c:	4a14      	ldr	r2, [pc, #80]	@ (34188f90 <arm_mat_mult_f32+0x510>)
34188f3e:	4915      	ldr	r1, [pc, #84]	@ (34188f94 <arm_mat_mult_f32+0x514>)
34188f40:	ed92 9f00 	vldrw.u32	q4, [r2, #0]
34188f44:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34188f46:	fc93 6f41 	vldrw.u32	q3, [r3, q0, uxtw #2]
34188f4a:	ed91 3f00 	vldrw.u32	q1, [r1, #0]
34188f4e:	fc92 0f45 	vldrw.u32	q0, [r2, q2, uxtw #2]
34188f52:	fc93 4f43 	vldrw.u32	q2, [r3, q1, uxtw #2]
34188f56:	ff06 6d50 	vmul.f32	q3, q3, q0
34188f5a:	fc92 2f49 	vldrw.u32	q1, [r2, q4, uxtw #2]
34188f5e:	ef04 6c52 	vfma.f32	q3, q2, q1
34188f62:	9b12      	ldr	r3, [sp, #72]	@ 0x48
34188f64:	ed83 7f00 	vstrw.32	q3, [r3, #0]
34188f68:	e688      	b.n	34188c7c <arm_mat_mult_f32+0x1fc>
34188f6a:	edd3 7a00 	vldr	s15, [r3]
34188f6e:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34188f70:	ed93 7a00 	vldr	s14, [r3]
34188f74:	ee67 7a87 	vmul.f32	s15, s15, s14
34188f78:	9b12      	ldr	r3, [sp, #72]	@ 0x48
34188f7a:	edc3 7a00 	vstr	s15, [r3]
34188f7e:	e67d      	b.n	34188c7c <arm_mat_mult_f32+0x1fc>
34188f80:	460f      	mov	r7, r1
34188f82:	9d0b      	ldr	r5, [sp, #44]	@ 0x2c
34188f84:	e6eb      	b.n	34188d5e <arm_mat_mult_f32+0x2de>
34188f86:	bf00      	nop
34188f88:	34196990 	.word	0x34196990
34188f8c:	34196980 	.word	0x34196980
34188f90:	34196960 	.word	0x34196960
34188f94:	34196970 	.word	0x34196970

34188f98 <__cvt>:
34188f98:	b5f0      	push	{r4, r5, r6, r7, lr}
34188f9a:	ed2d 8b02 	vpush	{d8}
34188f9e:	eeb0 8b40 	vmov.f64	d8, d0
34188fa2:	b085      	sub	sp, #20
34188fa4:	4617      	mov	r7, r2
34188fa6:	460c      	mov	r4, r1
34188fa8:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
34188faa:	ee18 2a90 	vmov	r2, s17
34188fae:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34188fb0:	f025 0520 	bic.w	r5, r5, #32
34188fb4:	2a00      	cmp	r2, #0
34188fb6:	bfb6      	itet	lt
34188fb8:	222d      	movlt	r2, #45	@ 0x2d
34188fba:	2200      	movge	r2, #0
34188fbc:	eeb1 8b40 	vneglt.f64	d8, d0
34188fc0:	2d46      	cmp	r5, #70	@ 0x46
34188fc2:	701a      	strb	r2, [r3, #0]
34188fc4:	d004      	beq.n	34188fd0 <__cvt+0x38>
34188fc6:	2d45      	cmp	r5, #69	@ 0x45
34188fc8:	d100      	bne.n	34188fcc <__cvt+0x34>
34188fca:	3401      	adds	r4, #1
34188fcc:	2102      	movs	r1, #2
34188fce:	e000      	b.n	34188fd2 <__cvt+0x3a>
34188fd0:	2103      	movs	r1, #3
34188fd2:	ab03      	add	r3, sp, #12
34188fd4:	eeb0 0b48 	vmov.f64	d0, d8
34188fd8:	4622      	mov	r2, r4
34188fda:	9301      	str	r3, [sp, #4]
34188fdc:	ab02      	add	r3, sp, #8
34188fde:	9300      	str	r3, [sp, #0]
34188fe0:	4633      	mov	r3, r6
34188fe2:	f000 ff4d 	bl	34189e80 <_dtoa_r>
34188fe6:	2d47      	cmp	r5, #71	@ 0x47
34188fe8:	d114      	bne.n	34189014 <__cvt+0x7c>
34188fea:	07fb      	lsls	r3, r7, #31
34188fec:	d50a      	bpl.n	34189004 <__cvt+0x6c>
34188fee:	1902      	adds	r2, r0, r4
34188ff0:	eeb5 8b40 	vcmp.f64	d8, #0.0
34188ff4:	2130      	movs	r1, #48	@ 0x30
34188ff6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188ffa:	bf08      	it	eq
34188ffc:	9203      	streq	r2, [sp, #12]
34188ffe:	9b03      	ldr	r3, [sp, #12]
34189000:	4293      	cmp	r3, r2
34189002:	d319      	bcc.n	34189038 <__cvt+0xa0>
34189004:	9b03      	ldr	r3, [sp, #12]
34189006:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189008:	1a1b      	subs	r3, r3, r0
3418900a:	6013      	str	r3, [r2, #0]
3418900c:	b005      	add	sp, #20
3418900e:	ecbd 8b02 	vpop	{d8}
34189012:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189014:	2d46      	cmp	r5, #70	@ 0x46
34189016:	eb00 0204 	add.w	r2, r0, r4
3418901a:	d1e9      	bne.n	34188ff0 <__cvt+0x58>
3418901c:	7803      	ldrb	r3, [r0, #0]
3418901e:	2b30      	cmp	r3, #48	@ 0x30
34189020:	d107      	bne.n	34189032 <__cvt+0x9a>
34189022:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189026:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418902a:	bf1c      	itt	ne
3418902c:	f1c4 0401 	rsbne	r4, r4, #1
34189030:	6034      	strne	r4, [r6, #0]
34189032:	6833      	ldr	r3, [r6, #0]
34189034:	441a      	add	r2, r3
34189036:	e7db      	b.n	34188ff0 <__cvt+0x58>
34189038:	1c5c      	adds	r4, r3, #1
3418903a:	9403      	str	r4, [sp, #12]
3418903c:	7019      	strb	r1, [r3, #0]
3418903e:	e7de      	b.n	34188ffe <__cvt+0x66>

34189040 <__exponent>:
34189040:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
34189042:	2900      	cmp	r1, #0
34189044:	7002      	strb	r2, [r0, #0]
34189046:	bfba      	itte	lt
34189048:	4249      	neglt	r1, r1
3418904a:	232d      	movlt	r3, #45	@ 0x2d
3418904c:	232b      	movge	r3, #43	@ 0x2b
3418904e:	2909      	cmp	r1, #9
34189050:	7043      	strb	r3, [r0, #1]
34189052:	dd28      	ble.n	341890a6 <__exponent+0x66>
34189054:	f10d 0407 	add.w	r4, sp, #7
34189058:	270a      	movs	r7, #10
3418905a:	4625      	mov	r5, r4
3418905c:	4622      	mov	r2, r4
3418905e:	3c01      	subs	r4, #1
34189060:	fbb1 f6f7 	udiv	r6, r1, r7
34189064:	fb07 1316 	mls	r3, r7, r6, r1
34189068:	3330      	adds	r3, #48	@ 0x30
3418906a:	f802 3c01 	strb.w	r3, [r2, #-1]
3418906e:	460b      	mov	r3, r1
34189070:	4631      	mov	r1, r6
34189072:	2b63      	cmp	r3, #99	@ 0x63
34189074:	dcf2      	bgt.n	3418905c <__exponent+0x1c>
34189076:	3130      	adds	r1, #48	@ 0x30
34189078:	1e93      	subs	r3, r2, #2
3418907a:	f804 1c01 	strb.w	r1, [r4, #-1]
3418907e:	1c41      	adds	r1, r0, #1
34189080:	461c      	mov	r4, r3
34189082:	42ab      	cmp	r3, r5
34189084:	d30a      	bcc.n	3418909c <__exponent+0x5c>
34189086:	f10d 0309 	add.w	r3, sp, #9
3418908a:	1a9b      	subs	r3, r3, r2
3418908c:	1c82      	adds	r2, r0, #2
3418908e:	42a5      	cmp	r5, r4
34189090:	bf38      	it	cc
34189092:	2300      	movcc	r3, #0
34189094:	4413      	add	r3, r2
34189096:	1a18      	subs	r0, r3, r0
34189098:	b003      	add	sp, #12
3418909a:	bdf0      	pop	{r4, r5, r6, r7, pc}
3418909c:	f813 6b01 	ldrb.w	r6, [r3], #1
341890a0:	f801 6f01 	strb.w	r6, [r1, #1]!
341890a4:	e7ed      	b.n	34189082 <__exponent+0x42>
341890a6:	2330      	movs	r3, #48	@ 0x30
341890a8:	3130      	adds	r1, #48	@ 0x30
341890aa:	7083      	strb	r3, [r0, #2]
341890ac:	1d03      	adds	r3, r0, #4
341890ae:	70c1      	strb	r1, [r0, #3]
341890b0:	e7f1      	b.n	34189096 <__exponent+0x56>
341890b2:	0000      	movs	r0, r0
341890b4:	0000      	movs	r0, r0
	...

341890b8 <_printf_float>:
341890b8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341890bc:	b08d      	sub	sp, #52	@ 0x34
341890be:	460c      	mov	r4, r1
341890c0:	4616      	mov	r6, r2
341890c2:	461f      	mov	r7, r3
341890c4:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
341890c8:	4605      	mov	r5, r0
341890ca:	f000 fdb9 	bl	34189c40 <_localeconv_r>
341890ce:	f8d0 b000 	ldr.w	fp, [r0]
341890d2:	4658      	mov	r0, fp
341890d4:	f7f7 fd1c 	bl	34180b10 <strlen>
341890d8:	2300      	movs	r3, #0
341890da:	f894 9018 	ldrb.w	r9, [r4, #24]
341890de:	930a      	str	r3, [sp, #40]	@ 0x28
341890e0:	f8d8 3000 	ldr.w	r3, [r8]
341890e4:	6822      	ldr	r2, [r4, #0]
341890e6:	3307      	adds	r3, #7
341890e8:	9005      	str	r0, [sp, #20]
341890ea:	f023 0307 	bic.w	r3, r3, #7
341890ee:	ecb3 0b02 	vldmia	r3!, {d0}
341890f2:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 34189358 <_printf_float+0x2a0>
341890f6:	eeb0 6bc0 	vabs.f64	d6, d0
341890fa:	f8c8 3000 	str.w	r3, [r8]
341890fe:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
34189102:	eeb4 6b47 	vcmp.f64	d6, d7
34189106:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418910a:	dd24      	ble.n	34189156 <_printf_float+0x9e>
3418910c:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
34189110:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189114:	d502      	bpl.n	3418911c <_printf_float+0x64>
34189116:	232d      	movs	r3, #45	@ 0x2d
34189118:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418911c:	4990      	ldr	r1, [pc, #576]	@ (34189360 <_printf_float+0x2a8>)
3418911e:	4b91      	ldr	r3, [pc, #580]	@ (34189364 <_printf_float+0x2ac>)
34189120:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
34189124:	bf8c      	ite	hi
34189126:	4688      	movhi	r8, r1
34189128:	4698      	movls	r8, r3
3418912a:	f022 0204 	bic.w	r2, r2, #4
3418912e:	2303      	movs	r3, #3
34189130:	f04f 0a00 	mov.w	sl, #0
34189134:	6022      	str	r2, [r4, #0]
34189136:	6123      	str	r3, [r4, #16]
34189138:	4633      	mov	r3, r6
3418913a:	aa0b      	add	r2, sp, #44	@ 0x2c
3418913c:	4621      	mov	r1, r4
3418913e:	4628      	mov	r0, r5
34189140:	9700      	str	r7, [sp, #0]
34189142:	f000 f9d3 	bl	341894ec <_printf_common>
34189146:	3001      	adds	r0, #1
34189148:	f040 8089 	bne.w	3418925e <_printf_float+0x1a6>
3418914c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189150:	b00d      	add	sp, #52	@ 0x34
34189152:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189156:	eeb4 0b40 	vcmp.f64	d0, d0
3418915a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418915e:	d709      	bvc.n	34189174 <_printf_float+0xbc>
34189160:	ee10 3a90 	vmov	r3, s1
34189164:	4980      	ldr	r1, [pc, #512]	@ (34189368 <_printf_float+0x2b0>)
34189166:	2b00      	cmp	r3, #0
34189168:	bfbc      	itt	lt
3418916a:	232d      	movlt	r3, #45	@ 0x2d
3418916c:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
34189170:	4b7e      	ldr	r3, [pc, #504]	@ (3418936c <_printf_float+0x2b4>)
34189172:	e7d5      	b.n	34189120 <_printf_float+0x68>
34189174:	6863      	ldr	r3, [r4, #4]
34189176:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
3418917a:	1c59      	adds	r1, r3, #1
3418917c:	d139      	bne.n	341891f2 <_printf_float+0x13a>
3418917e:	2306      	movs	r3, #6
34189180:	6063      	str	r3, [r4, #4]
34189182:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
34189186:	2300      	movs	r3, #0
34189188:	4628      	mov	r0, r5
3418918a:	6022      	str	r2, [r4, #0]
3418918c:	9303      	str	r3, [sp, #12]
3418918e:	ab0a      	add	r3, sp, #40	@ 0x28
34189190:	e9cd 9301 	strd	r9, r3, [sp, #4]
34189194:	ab09      	add	r3, sp, #36	@ 0x24
34189196:	9300      	str	r3, [sp, #0]
34189198:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
3418919c:	6861      	ldr	r1, [r4, #4]
3418919e:	f7ff fefb 	bl	34188f98 <__cvt>
341891a2:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
341891a6:	4680      	mov	r8, r0
341891a8:	9909      	ldr	r1, [sp, #36]	@ 0x24
341891aa:	d129      	bne.n	34189200 <_printf_float+0x148>
341891ac:	1cc8      	adds	r0, r1, #3
341891ae:	db02      	blt.n	341891b6 <_printf_float+0xfe>
341891b0:	6863      	ldr	r3, [r4, #4]
341891b2:	428b      	cmp	r3, r1
341891b4:	da41      	bge.n	3418923a <_printf_float+0x182>
341891b6:	f1a9 0902 	sub.w	r9, r9, #2
341891ba:	fa5f f989 	uxtb.w	r9, r9
341891be:	3901      	subs	r1, #1
341891c0:	464a      	mov	r2, r9
341891c2:	f104 0050 	add.w	r0, r4, #80	@ 0x50
341891c6:	9109      	str	r1, [sp, #36]	@ 0x24
341891c8:	f7ff ff3a 	bl	34189040 <__exponent>
341891cc:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
341891ce:	4682      	mov	sl, r0
341891d0:	1813      	adds	r3, r2, r0
341891d2:	2a01      	cmp	r2, #1
341891d4:	6123      	str	r3, [r4, #16]
341891d6:	dc02      	bgt.n	341891de <_printf_float+0x126>
341891d8:	6822      	ldr	r2, [r4, #0]
341891da:	07d2      	lsls	r2, r2, #31
341891dc:	d501      	bpl.n	341891e2 <_printf_float+0x12a>
341891de:	3301      	adds	r3, #1
341891e0:	6123      	str	r3, [r4, #16]
341891e2:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
341891e6:	2b00      	cmp	r3, #0
341891e8:	d0a6      	beq.n	34189138 <_printf_float+0x80>
341891ea:	232d      	movs	r3, #45	@ 0x2d
341891ec:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
341891f0:	e7a2      	b.n	34189138 <_printf_float+0x80>
341891f2:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
341891f6:	d1c4      	bne.n	34189182 <_printf_float+0xca>
341891f8:	2b00      	cmp	r3, #0
341891fa:	d1c2      	bne.n	34189182 <_printf_float+0xca>
341891fc:	2301      	movs	r3, #1
341891fe:	e7bf      	b.n	34189180 <_printf_float+0xc8>
34189200:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189204:	d9db      	bls.n	341891be <_printf_float+0x106>
34189206:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
3418920a:	d118      	bne.n	3418923e <_printf_float+0x186>
3418920c:	2900      	cmp	r1, #0
3418920e:	6863      	ldr	r3, [r4, #4]
34189210:	dd0b      	ble.n	3418922a <_printf_float+0x172>
34189212:	6121      	str	r1, [r4, #16]
34189214:	b913      	cbnz	r3, 3418921c <_printf_float+0x164>
34189216:	6822      	ldr	r2, [r4, #0]
34189218:	07d0      	lsls	r0, r2, #31
3418921a:	d502      	bpl.n	34189222 <_printf_float+0x16a>
3418921c:	3301      	adds	r3, #1
3418921e:	440b      	add	r3, r1
34189220:	6123      	str	r3, [r4, #16]
34189222:	f04f 0a00 	mov.w	sl, #0
34189226:	65a1      	str	r1, [r4, #88]	@ 0x58
34189228:	e7db      	b.n	341891e2 <_printf_float+0x12a>
3418922a:	b913      	cbnz	r3, 34189232 <_printf_float+0x17a>
3418922c:	6822      	ldr	r2, [r4, #0]
3418922e:	07d2      	lsls	r2, r2, #31
34189230:	d501      	bpl.n	34189236 <_printf_float+0x17e>
34189232:	3302      	adds	r3, #2
34189234:	e7f4      	b.n	34189220 <_printf_float+0x168>
34189236:	2301      	movs	r3, #1
34189238:	e7f2      	b.n	34189220 <_printf_float+0x168>
3418923a:	f04f 0967 	mov.w	r9, #103	@ 0x67
3418923e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189240:	428b      	cmp	r3, r1
34189242:	dc05      	bgt.n	34189250 <_printf_float+0x198>
34189244:	6823      	ldr	r3, [r4, #0]
34189246:	6121      	str	r1, [r4, #16]
34189248:	07d8      	lsls	r0, r3, #31
3418924a:	d5ea      	bpl.n	34189222 <_printf_float+0x16a>
3418924c:	1c4b      	adds	r3, r1, #1
3418924e:	e7e7      	b.n	34189220 <_printf_float+0x168>
34189250:	2900      	cmp	r1, #0
34189252:	bfd4      	ite	le
34189254:	f1c1 0202 	rsble	r2, r1, #2
34189258:	2201      	movgt	r2, #1
3418925a:	4413      	add	r3, r2
3418925c:	e7e0      	b.n	34189220 <_printf_float+0x168>
3418925e:	6823      	ldr	r3, [r4, #0]
34189260:	055a      	lsls	r2, r3, #21
34189262:	d407      	bmi.n	34189274 <_printf_float+0x1bc>
34189264:	6923      	ldr	r3, [r4, #16]
34189266:	4642      	mov	r2, r8
34189268:	4631      	mov	r1, r6
3418926a:	4628      	mov	r0, r5
3418926c:	47b8      	blx	r7
3418926e:	3001      	adds	r0, #1
34189270:	d12a      	bne.n	341892c8 <_printf_float+0x210>
34189272:	e76b      	b.n	3418914c <_printf_float+0x94>
34189274:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189278:	f240 80e2 	bls.w	34189440 <_printf_float+0x388>
3418927c:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
34189280:	eeb5 7b40 	vcmp.f64	d7, #0.0
34189284:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189288:	d133      	bne.n	341892f2 <_printf_float+0x23a>
3418928a:	2301      	movs	r3, #1
3418928c:	4a38      	ldr	r2, [pc, #224]	@ (34189370 <_printf_float+0x2b8>)
3418928e:	4631      	mov	r1, r6
34189290:	4628      	mov	r0, r5
34189292:	47b8      	blx	r7
34189294:	3001      	adds	r0, #1
34189296:	f43f af59 	beq.w	3418914c <_printf_float+0x94>
3418929a:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
3418929e:	4543      	cmp	r3, r8
341892a0:	db02      	blt.n	341892a8 <_printf_float+0x1f0>
341892a2:	6823      	ldr	r3, [r4, #0]
341892a4:	07d8      	lsls	r0, r3, #31
341892a6:	d50f      	bpl.n	341892c8 <_printf_float+0x210>
341892a8:	9b05      	ldr	r3, [sp, #20]
341892aa:	465a      	mov	r2, fp
341892ac:	4631      	mov	r1, r6
341892ae:	4628      	mov	r0, r5
341892b0:	47b8      	blx	r7
341892b2:	3001      	adds	r0, #1
341892b4:	f43f af4a 	beq.w	3418914c <_printf_float+0x94>
341892b8:	f04f 0900 	mov.w	r9, #0
341892bc:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
341892c0:	f104 0a1a 	add.w	sl, r4, #26
341892c4:	45c8      	cmp	r8, r9
341892c6:	dc09      	bgt.n	341892dc <_printf_float+0x224>
341892c8:	6823      	ldr	r3, [r4, #0]
341892ca:	079b      	lsls	r3, r3, #30
341892cc:	f100 8109 	bmi.w	341894e2 <_printf_float+0x42a>
341892d0:	68e0      	ldr	r0, [r4, #12]
341892d2:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
341892d4:	4298      	cmp	r0, r3
341892d6:	bfb8      	it	lt
341892d8:	4618      	movlt	r0, r3
341892da:	e739      	b.n	34189150 <_printf_float+0x98>
341892dc:	2301      	movs	r3, #1
341892de:	4652      	mov	r2, sl
341892e0:	4631      	mov	r1, r6
341892e2:	4628      	mov	r0, r5
341892e4:	47b8      	blx	r7
341892e6:	3001      	adds	r0, #1
341892e8:	f43f af30 	beq.w	3418914c <_printf_float+0x94>
341892ec:	f109 0901 	add.w	r9, r9, #1
341892f0:	e7e8      	b.n	341892c4 <_printf_float+0x20c>
341892f2:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341892f4:	2b00      	cmp	r3, #0
341892f6:	dc3d      	bgt.n	34189374 <_printf_float+0x2bc>
341892f8:	2301      	movs	r3, #1
341892fa:	4a1d      	ldr	r2, [pc, #116]	@ (34189370 <_printf_float+0x2b8>)
341892fc:	4631      	mov	r1, r6
341892fe:	4628      	mov	r0, r5
34189300:	47b8      	blx	r7
34189302:	3001      	adds	r0, #1
34189304:	f43f af22 	beq.w	3418914c <_printf_float+0x94>
34189308:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
3418930c:	ea59 0303 	orrs.w	r3, r9, r3
34189310:	d102      	bne.n	34189318 <_printf_float+0x260>
34189312:	6823      	ldr	r3, [r4, #0]
34189314:	07d9      	lsls	r1, r3, #31
34189316:	d5d7      	bpl.n	341892c8 <_printf_float+0x210>
34189318:	9b05      	ldr	r3, [sp, #20]
3418931a:	465a      	mov	r2, fp
3418931c:	4631      	mov	r1, r6
3418931e:	4628      	mov	r0, r5
34189320:	47b8      	blx	r7
34189322:	3001      	adds	r0, #1
34189324:	f43f af12 	beq.w	3418914c <_printf_float+0x94>
34189328:	f04f 0a00 	mov.w	sl, #0
3418932c:	f104 0b1a 	add.w	fp, r4, #26
34189330:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189332:	425b      	negs	r3, r3
34189334:	4553      	cmp	r3, sl
34189336:	dc01      	bgt.n	3418933c <_printf_float+0x284>
34189338:	464b      	mov	r3, r9
3418933a:	e794      	b.n	34189266 <_printf_float+0x1ae>
3418933c:	2301      	movs	r3, #1
3418933e:	465a      	mov	r2, fp
34189340:	4631      	mov	r1, r6
34189342:	4628      	mov	r0, r5
34189344:	47b8      	blx	r7
34189346:	3001      	adds	r0, #1
34189348:	f43f af00 	beq.w	3418914c <_printf_float+0x94>
3418934c:	f10a 0a01 	add.w	sl, sl, #1
34189350:	e7ee      	b.n	34189330 <_printf_float+0x278>
34189352:	bf00      	nop
34189354:	f3af 8000 	nop.w
34189358:	ffffffff 	.word	0xffffffff
3418935c:	7fefffff 	.word	0x7fefffff
34189360:	341969a4 	.word	0x341969a4
34189364:	341969a0 	.word	0x341969a0
34189368:	341969ac 	.word	0x341969ac
3418936c:	341969a8 	.word	0x341969a8
34189370:	341969b0 	.word	0x341969b0
34189374:	6da3      	ldr	r3, [r4, #88]	@ 0x58
34189376:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
3418937a:	4553      	cmp	r3, sl
3418937c:	bfa8      	it	ge
3418937e:	4653      	movge	r3, sl
34189380:	2b00      	cmp	r3, #0
34189382:	4699      	mov	r9, r3
34189384:	dc37      	bgt.n	341893f6 <_printf_float+0x33e>
34189386:	2300      	movs	r3, #0
34189388:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
3418938c:	f104 021a 	add.w	r2, r4, #26
34189390:	9307      	str	r3, [sp, #28]
34189392:	6da3      	ldr	r3, [r4, #88]	@ 0x58
34189394:	9907      	ldr	r1, [sp, #28]
34189396:	9306      	str	r3, [sp, #24]
34189398:	eba3 0309 	sub.w	r3, r3, r9
3418939c:	428b      	cmp	r3, r1
3418939e:	dc31      	bgt.n	34189404 <_printf_float+0x34c>
341893a0:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341893a2:	459a      	cmp	sl, r3
341893a4:	dc3b      	bgt.n	3418941e <_printf_float+0x366>
341893a6:	6823      	ldr	r3, [r4, #0]
341893a8:	07da      	lsls	r2, r3, #31
341893aa:	d438      	bmi.n	3418941e <_printf_float+0x366>
341893ac:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341893ae:	ebaa 0903 	sub.w	r9, sl, r3
341893b2:	9b06      	ldr	r3, [sp, #24]
341893b4:	ebaa 0303 	sub.w	r3, sl, r3
341893b8:	4599      	cmp	r9, r3
341893ba:	bfa8      	it	ge
341893bc:	4699      	movge	r9, r3
341893be:	f1b9 0f00 	cmp.w	r9, #0
341893c2:	dc34      	bgt.n	3418942e <_printf_float+0x376>
341893c4:	f04f 0800 	mov.w	r8, #0
341893c8:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
341893cc:	f104 0b1a 	add.w	fp, r4, #26
341893d0:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341893d2:	ebaa 0303 	sub.w	r3, sl, r3
341893d6:	eba3 0309 	sub.w	r3, r3, r9
341893da:	4543      	cmp	r3, r8
341893dc:	f77f af74 	ble.w	341892c8 <_printf_float+0x210>
341893e0:	2301      	movs	r3, #1
341893e2:	465a      	mov	r2, fp
341893e4:	4631      	mov	r1, r6
341893e6:	4628      	mov	r0, r5
341893e8:	47b8      	blx	r7
341893ea:	3001      	adds	r0, #1
341893ec:	f43f aeae 	beq.w	3418914c <_printf_float+0x94>
341893f0:	f108 0801 	add.w	r8, r8, #1
341893f4:	e7ec      	b.n	341893d0 <_printf_float+0x318>
341893f6:	4642      	mov	r2, r8
341893f8:	4631      	mov	r1, r6
341893fa:	4628      	mov	r0, r5
341893fc:	47b8      	blx	r7
341893fe:	3001      	adds	r0, #1
34189400:	d1c1      	bne.n	34189386 <_printf_float+0x2ce>
34189402:	e6a3      	b.n	3418914c <_printf_float+0x94>
34189404:	2301      	movs	r3, #1
34189406:	4631      	mov	r1, r6
34189408:	4628      	mov	r0, r5
3418940a:	9206      	str	r2, [sp, #24]
3418940c:	47b8      	blx	r7
3418940e:	3001      	adds	r0, #1
34189410:	f43f ae9c 	beq.w	3418914c <_printf_float+0x94>
34189414:	9b07      	ldr	r3, [sp, #28]
34189416:	9a06      	ldr	r2, [sp, #24]
34189418:	3301      	adds	r3, #1
3418941a:	9307      	str	r3, [sp, #28]
3418941c:	e7b9      	b.n	34189392 <_printf_float+0x2da>
3418941e:	9b05      	ldr	r3, [sp, #20]
34189420:	465a      	mov	r2, fp
34189422:	4631      	mov	r1, r6
34189424:	4628      	mov	r0, r5
34189426:	47b8      	blx	r7
34189428:	3001      	adds	r0, #1
3418942a:	d1bf      	bne.n	341893ac <_printf_float+0x2f4>
3418942c:	e68e      	b.n	3418914c <_printf_float+0x94>
3418942e:	9a06      	ldr	r2, [sp, #24]
34189430:	464b      	mov	r3, r9
34189432:	4631      	mov	r1, r6
34189434:	4628      	mov	r0, r5
34189436:	4442      	add	r2, r8
34189438:	47b8      	blx	r7
3418943a:	3001      	adds	r0, #1
3418943c:	d1c2      	bne.n	341893c4 <_printf_float+0x30c>
3418943e:	e685      	b.n	3418914c <_printf_float+0x94>
34189440:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
34189444:	f1b9 0f01 	cmp.w	r9, #1
34189448:	dc01      	bgt.n	3418944e <_printf_float+0x396>
3418944a:	07db      	lsls	r3, r3, #31
3418944c:	d536      	bpl.n	341894bc <_printf_float+0x404>
3418944e:	2301      	movs	r3, #1
34189450:	4642      	mov	r2, r8
34189452:	4631      	mov	r1, r6
34189454:	4628      	mov	r0, r5
34189456:	47b8      	blx	r7
34189458:	3001      	adds	r0, #1
3418945a:	f43f ae77 	beq.w	3418914c <_printf_float+0x94>
3418945e:	9b05      	ldr	r3, [sp, #20]
34189460:	465a      	mov	r2, fp
34189462:	4631      	mov	r1, r6
34189464:	4628      	mov	r0, r5
34189466:	47b8      	blx	r7
34189468:	3001      	adds	r0, #1
3418946a:	f43f ae6f 	beq.w	3418914c <_printf_float+0x94>
3418946e:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
34189472:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
34189476:	eeb5 7b40 	vcmp.f64	d7, #0.0
3418947a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418947e:	d018      	beq.n	341894b2 <_printf_float+0x3fa>
34189480:	464b      	mov	r3, r9
34189482:	f108 0201 	add.w	r2, r8, #1
34189486:	4631      	mov	r1, r6
34189488:	4628      	mov	r0, r5
3418948a:	47b8      	blx	r7
3418948c:	3001      	adds	r0, #1
3418948e:	d10c      	bne.n	341894aa <_printf_float+0x3f2>
34189490:	e65c      	b.n	3418914c <_printf_float+0x94>
34189492:	2301      	movs	r3, #1
34189494:	465a      	mov	r2, fp
34189496:	4631      	mov	r1, r6
34189498:	4628      	mov	r0, r5
3418949a:	47b8      	blx	r7
3418949c:	3001      	adds	r0, #1
3418949e:	f43f ae55 	beq.w	3418914c <_printf_float+0x94>
341894a2:	f108 0801 	add.w	r8, r8, #1
341894a6:	45c8      	cmp	r8, r9
341894a8:	dbf3      	blt.n	34189492 <_printf_float+0x3da>
341894aa:	4653      	mov	r3, sl
341894ac:	f104 0250 	add.w	r2, r4, #80	@ 0x50
341894b0:	e6da      	b.n	34189268 <_printf_float+0x1b0>
341894b2:	f04f 0800 	mov.w	r8, #0
341894b6:	f104 0b1a 	add.w	fp, r4, #26
341894ba:	e7f4      	b.n	341894a6 <_printf_float+0x3ee>
341894bc:	2301      	movs	r3, #1
341894be:	4642      	mov	r2, r8
341894c0:	e7e1      	b.n	34189486 <_printf_float+0x3ce>
341894c2:	2301      	movs	r3, #1
341894c4:	464a      	mov	r2, r9
341894c6:	4631      	mov	r1, r6
341894c8:	4628      	mov	r0, r5
341894ca:	47b8      	blx	r7
341894cc:	3001      	adds	r0, #1
341894ce:	f43f ae3d 	beq.w	3418914c <_printf_float+0x94>
341894d2:	f108 0801 	add.w	r8, r8, #1
341894d6:	68e3      	ldr	r3, [r4, #12]
341894d8:	990b      	ldr	r1, [sp, #44]	@ 0x2c
341894da:	1a5b      	subs	r3, r3, r1
341894dc:	4543      	cmp	r3, r8
341894de:	dcf0      	bgt.n	341894c2 <_printf_float+0x40a>
341894e0:	e6f6      	b.n	341892d0 <_printf_float+0x218>
341894e2:	f04f 0800 	mov.w	r8, #0
341894e6:	f104 0919 	add.w	r9, r4, #25
341894ea:	e7f4      	b.n	341894d6 <_printf_float+0x41e>

341894ec <_printf_common>:
341894ec:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
341894f0:	4616      	mov	r6, r2
341894f2:	4698      	mov	r8, r3
341894f4:	688a      	ldr	r2, [r1, #8]
341894f6:	4607      	mov	r7, r0
341894f8:	690b      	ldr	r3, [r1, #16]
341894fa:	460c      	mov	r4, r1
341894fc:	f8dd 9020 	ldr.w	r9, [sp, #32]
34189500:	4293      	cmp	r3, r2
34189502:	bfb8      	it	lt
34189504:	4613      	movlt	r3, r2
34189506:	6033      	str	r3, [r6, #0]
34189508:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
3418950c:	b10a      	cbz	r2, 34189512 <_printf_common+0x26>
3418950e:	3301      	adds	r3, #1
34189510:	6033      	str	r3, [r6, #0]
34189512:	6823      	ldr	r3, [r4, #0]
34189514:	0699      	lsls	r1, r3, #26
34189516:	bf42      	ittt	mi
34189518:	6833      	ldrmi	r3, [r6, #0]
3418951a:	3302      	addmi	r3, #2
3418951c:	6033      	strmi	r3, [r6, #0]
3418951e:	6825      	ldr	r5, [r4, #0]
34189520:	f015 0506 	ands.w	r5, r5, #6
34189524:	d106      	bne.n	34189534 <_printf_common+0x48>
34189526:	f104 0a19 	add.w	sl, r4, #25
3418952a:	68e3      	ldr	r3, [r4, #12]
3418952c:	6832      	ldr	r2, [r6, #0]
3418952e:	1a9b      	subs	r3, r3, r2
34189530:	42ab      	cmp	r3, r5
34189532:	dc2b      	bgt.n	3418958c <_printf_common+0xa0>
34189534:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
34189538:	6822      	ldr	r2, [r4, #0]
3418953a:	3b00      	subs	r3, #0
3418953c:	bf18      	it	ne
3418953e:	2301      	movne	r3, #1
34189540:	0692      	lsls	r2, r2, #26
34189542:	d430      	bmi.n	341895a6 <_printf_common+0xba>
34189544:	f104 0243 	add.w	r2, r4, #67	@ 0x43
34189548:	4641      	mov	r1, r8
3418954a:	4638      	mov	r0, r7
3418954c:	47c8      	blx	r9
3418954e:	3001      	adds	r0, #1
34189550:	d023      	beq.n	3418959a <_printf_common+0xae>
34189552:	6823      	ldr	r3, [r4, #0]
34189554:	341a      	adds	r4, #26
34189556:	f854 2c0a 	ldr.w	r2, [r4, #-10]
3418955a:	f003 0306 	and.w	r3, r3, #6
3418955e:	2b04      	cmp	r3, #4
34189560:	bf0a      	itet	eq
34189562:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
34189566:	2500      	movne	r5, #0
34189568:	6833      	ldreq	r3, [r6, #0]
3418956a:	f04f 0600 	mov.w	r6, #0
3418956e:	bf08      	it	eq
34189570:	1aed      	subeq	r5, r5, r3
34189572:	f854 3c12 	ldr.w	r3, [r4, #-18]
34189576:	bf08      	it	eq
34189578:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
3418957c:	4293      	cmp	r3, r2
3418957e:	bfc4      	itt	gt
34189580:	1a9b      	subgt	r3, r3, r2
34189582:	18ed      	addgt	r5, r5, r3
34189584:	42b5      	cmp	r5, r6
34189586:	d11a      	bne.n	341895be <_printf_common+0xd2>
34189588:	2000      	movs	r0, #0
3418958a:	e008      	b.n	3418959e <_printf_common+0xb2>
3418958c:	2301      	movs	r3, #1
3418958e:	4652      	mov	r2, sl
34189590:	4641      	mov	r1, r8
34189592:	4638      	mov	r0, r7
34189594:	47c8      	blx	r9
34189596:	3001      	adds	r0, #1
34189598:	d103      	bne.n	341895a2 <_printf_common+0xb6>
3418959a:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418959e:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
341895a2:	3501      	adds	r5, #1
341895a4:	e7c1      	b.n	3418952a <_printf_common+0x3e>
341895a6:	18e1      	adds	r1, r4, r3
341895a8:	1c5a      	adds	r2, r3, #1
341895aa:	2030      	movs	r0, #48	@ 0x30
341895ac:	3302      	adds	r3, #2
341895ae:	4422      	add	r2, r4
341895b0:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
341895b4:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
341895b8:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
341895bc:	e7c2      	b.n	34189544 <_printf_common+0x58>
341895be:	2301      	movs	r3, #1
341895c0:	4622      	mov	r2, r4
341895c2:	4641      	mov	r1, r8
341895c4:	4638      	mov	r0, r7
341895c6:	47c8      	blx	r9
341895c8:	3001      	adds	r0, #1
341895ca:	d0e6      	beq.n	3418959a <_printf_common+0xae>
341895cc:	3601      	adds	r6, #1
341895ce:	e7d9      	b.n	34189584 <_printf_common+0x98>

341895d0 <_printf_i>:
341895d0:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
341895d4:	7e0d      	ldrb	r5, [r1, #24]
341895d6:	b085      	sub	sp, #20
341895d8:	4690      	mov	r8, r2
341895da:	4607      	mov	r7, r0
341895dc:	2d78      	cmp	r5, #120	@ 0x78
341895de:	460c      	mov	r4, r1
341895e0:	4699      	mov	r9, r3
341895e2:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
341895e4:	f101 0243 	add.w	r2, r1, #67	@ 0x43
341895e8:	d807      	bhi.n	341895fa <_printf_i+0x2a>
341895ea:	2d62      	cmp	r5, #98	@ 0x62
341895ec:	d80a      	bhi.n	34189604 <_printf_i+0x34>
341895ee:	2d00      	cmp	r5, #0
341895f0:	f000 80d7 	beq.w	341897a2 <_printf_i+0x1d2>
341895f4:	2d58      	cmp	r5, #88	@ 0x58
341895f6:	f000 80bc 	beq.w	34189772 <_printf_i+0x1a2>
341895fa:	f104 0642 	add.w	r6, r4, #66	@ 0x42
341895fe:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
34189602:	e03b      	b.n	3418967c <_printf_i+0xac>
34189604:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
34189608:	2b15      	cmp	r3, #21
3418960a:	d8f6      	bhi.n	341895fa <_printf_i+0x2a>
3418960c:	a101      	add	r1, pc, #4	@ (adr r1, 34189614 <_printf_i+0x44>)
3418960e:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
34189612:	bf00      	nop
34189614:	3418966d 	.word	0x3418966d
34189618:	34189681 	.word	0x34189681
3418961c:	341895fb 	.word	0x341895fb
34189620:	341895fb 	.word	0x341895fb
34189624:	341895fb 	.word	0x341895fb
34189628:	341895fb 	.word	0x341895fb
3418962c:	34189681 	.word	0x34189681
34189630:	341895fb 	.word	0x341895fb
34189634:	341895fb 	.word	0x341895fb
34189638:	341895fb 	.word	0x341895fb
3418963c:	341895fb 	.word	0x341895fb
34189640:	34189789 	.word	0x34189789
34189644:	341896ab 	.word	0x341896ab
34189648:	3418973b 	.word	0x3418973b
3418964c:	341895fb 	.word	0x341895fb
34189650:	341895fb 	.word	0x341895fb
34189654:	341897ab 	.word	0x341897ab
34189658:	341895fb 	.word	0x341895fb
3418965c:	341896ab 	.word	0x341896ab
34189660:	341895fb 	.word	0x341895fb
34189664:	341895fb 	.word	0x341895fb
34189668:	34189743 	.word	0x34189743
3418966c:	6833      	ldr	r3, [r6, #0]
3418966e:	1d1a      	adds	r2, r3, #4
34189670:	681b      	ldr	r3, [r3, #0]
34189672:	6032      	str	r2, [r6, #0]
34189674:	f104 0642 	add.w	r6, r4, #66	@ 0x42
34189678:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
3418967c:	2301      	movs	r3, #1
3418967e:	e0a1      	b.n	341897c4 <_printf_i+0x1f4>
34189680:	6833      	ldr	r3, [r6, #0]
34189682:	6820      	ldr	r0, [r4, #0]
34189684:	1d19      	adds	r1, r3, #4
34189686:	6031      	str	r1, [r6, #0]
34189688:	0606      	lsls	r6, r0, #24
3418968a:	d501      	bpl.n	34189690 <_printf_i+0xc0>
3418968c:	681d      	ldr	r5, [r3, #0]
3418968e:	e003      	b.n	34189698 <_printf_i+0xc8>
34189690:	0645      	lsls	r5, r0, #25
34189692:	d5fb      	bpl.n	3418968c <_printf_i+0xbc>
34189694:	f9b3 5000 	ldrsh.w	r5, [r3]
34189698:	2d00      	cmp	r5, #0
3418969a:	da03      	bge.n	341896a4 <_printf_i+0xd4>
3418969c:	232d      	movs	r3, #45	@ 0x2d
3418969e:	426d      	negs	r5, r5
341896a0:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
341896a4:	485b      	ldr	r0, [pc, #364]	@ (34189814 <_printf_i+0x244>)
341896a6:	230a      	movs	r3, #10
341896a8:	e011      	b.n	341896ce <_printf_i+0xfe>
341896aa:	6821      	ldr	r1, [r4, #0]
341896ac:	6833      	ldr	r3, [r6, #0]
341896ae:	0608      	lsls	r0, r1, #24
341896b0:	f853 5b04 	ldr.w	r5, [r3], #4
341896b4:	d402      	bmi.n	341896bc <_printf_i+0xec>
341896b6:	0649      	lsls	r1, r1, #25
341896b8:	bf48      	it	mi
341896ba:	b2ad      	uxthmi	r5, r5
341896bc:	6033      	str	r3, [r6, #0]
341896be:	7e23      	ldrb	r3, [r4, #24]
341896c0:	4854      	ldr	r0, [pc, #336]	@ (34189814 <_printf_i+0x244>)
341896c2:	2b6f      	cmp	r3, #111	@ 0x6f
341896c4:	d15c      	bne.n	34189780 <_printf_i+0x1b0>
341896c6:	2308      	movs	r3, #8
341896c8:	2100      	movs	r1, #0
341896ca:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
341896ce:	6866      	ldr	r6, [r4, #4]
341896d0:	2e00      	cmp	r6, #0
341896d2:	60a6      	str	r6, [r4, #8]
341896d4:	db05      	blt.n	341896e2 <_printf_i+0x112>
341896d6:	6821      	ldr	r1, [r4, #0]
341896d8:	432e      	orrs	r6, r5
341896da:	f021 0104 	bic.w	r1, r1, #4
341896de:	6021      	str	r1, [r4, #0]
341896e0:	d050      	beq.n	34189784 <_printf_i+0x1b4>
341896e2:	4616      	mov	r6, r2
341896e4:	fbb5 f1f3 	udiv	r1, r5, r3
341896e8:	fb03 5c11 	mls	ip, r3, r1, r5
341896ec:	f810 c00c 	ldrb.w	ip, [r0, ip]
341896f0:	f806 cd01 	strb.w	ip, [r6, #-1]!
341896f4:	46ac      	mov	ip, r5
341896f6:	460d      	mov	r5, r1
341896f8:	4563      	cmp	r3, ip
341896fa:	d9f3      	bls.n	341896e4 <_printf_i+0x114>
341896fc:	2b08      	cmp	r3, #8
341896fe:	d10b      	bne.n	34189718 <_printf_i+0x148>
34189700:	6823      	ldr	r3, [r4, #0]
34189702:	07db      	lsls	r3, r3, #31
34189704:	d508      	bpl.n	34189718 <_printf_i+0x148>
34189706:	6923      	ldr	r3, [r4, #16]
34189708:	6861      	ldr	r1, [r4, #4]
3418970a:	4299      	cmp	r1, r3
3418970c:	bfde      	ittt	le
3418970e:	2330      	movle	r3, #48	@ 0x30
34189710:	f806 3c01 	strble.w	r3, [r6, #-1]
34189714:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
34189718:	1b92      	subs	r2, r2, r6
3418971a:	6122      	str	r2, [r4, #16]
3418971c:	4643      	mov	r3, r8
3418971e:	aa03      	add	r2, sp, #12
34189720:	4621      	mov	r1, r4
34189722:	4638      	mov	r0, r7
34189724:	f8cd 9000 	str.w	r9, [sp]
34189728:	f7ff fee0 	bl	341894ec <_printf_common>
3418972c:	3001      	adds	r0, #1
3418972e:	d14e      	bne.n	341897ce <_printf_i+0x1fe>
34189730:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189734:	b005      	add	sp, #20
34189736:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418973a:	6823      	ldr	r3, [r4, #0]
3418973c:	f043 0320 	orr.w	r3, r3, #32
34189740:	6023      	str	r3, [r4, #0]
34189742:	2578      	movs	r5, #120	@ 0x78
34189744:	4834      	ldr	r0, [pc, #208]	@ (34189818 <_printf_i+0x248>)
34189746:	6823      	ldr	r3, [r4, #0]
34189748:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
3418974c:	f013 0f80 	tst.w	r3, #128	@ 0x80
34189750:	6831      	ldr	r1, [r6, #0]
34189752:	f851 5b04 	ldr.w	r5, [r1], #4
34189756:	d103      	bne.n	34189760 <_printf_i+0x190>
34189758:	f013 0f40 	tst.w	r3, #64	@ 0x40
3418975c:	bf18      	it	ne
3418975e:	b2ad      	uxthne	r5, r5
34189760:	6031      	str	r1, [r6, #0]
34189762:	07d9      	lsls	r1, r3, #31
34189764:	bf44      	itt	mi
34189766:	f043 0320 	orrmi.w	r3, r3, #32
3418976a:	6023      	strmi	r3, [r4, #0]
3418976c:	b11d      	cbz	r5, 34189776 <_printf_i+0x1a6>
3418976e:	2310      	movs	r3, #16
34189770:	e7aa      	b.n	341896c8 <_printf_i+0xf8>
34189772:	4828      	ldr	r0, [pc, #160]	@ (34189814 <_printf_i+0x244>)
34189774:	e7e7      	b.n	34189746 <_printf_i+0x176>
34189776:	6823      	ldr	r3, [r4, #0]
34189778:	f023 0320 	bic.w	r3, r3, #32
3418977c:	6023      	str	r3, [r4, #0]
3418977e:	e7f6      	b.n	3418976e <_printf_i+0x19e>
34189780:	230a      	movs	r3, #10
34189782:	e7a1      	b.n	341896c8 <_printf_i+0xf8>
34189784:	4616      	mov	r6, r2
34189786:	e7b9      	b.n	341896fc <_printf_i+0x12c>
34189788:	6833      	ldr	r3, [r6, #0]
3418978a:	6825      	ldr	r5, [r4, #0]
3418978c:	1d18      	adds	r0, r3, #4
3418978e:	6961      	ldr	r1, [r4, #20]
34189790:	6030      	str	r0, [r6, #0]
34189792:	062e      	lsls	r6, r5, #24
34189794:	681b      	ldr	r3, [r3, #0]
34189796:	d501      	bpl.n	3418979c <_printf_i+0x1cc>
34189798:	6019      	str	r1, [r3, #0]
3418979a:	e002      	b.n	341897a2 <_printf_i+0x1d2>
3418979c:	0668      	lsls	r0, r5, #25
3418979e:	d5fb      	bpl.n	34189798 <_printf_i+0x1c8>
341897a0:	8019      	strh	r1, [r3, #0]
341897a2:	2300      	movs	r3, #0
341897a4:	4616      	mov	r6, r2
341897a6:	6123      	str	r3, [r4, #16]
341897a8:	e7b8      	b.n	3418971c <_printf_i+0x14c>
341897aa:	6833      	ldr	r3, [r6, #0]
341897ac:	2100      	movs	r1, #0
341897ae:	1d1a      	adds	r2, r3, #4
341897b0:	6032      	str	r2, [r6, #0]
341897b2:	681e      	ldr	r6, [r3, #0]
341897b4:	6862      	ldr	r2, [r4, #4]
341897b6:	4630      	mov	r0, r6
341897b8:	f000 fab9 	bl	34189d2e <memchr>
341897bc:	b108      	cbz	r0, 341897c2 <_printf_i+0x1f2>
341897be:	1b80      	subs	r0, r0, r6
341897c0:	6060      	str	r0, [r4, #4]
341897c2:	6863      	ldr	r3, [r4, #4]
341897c4:	6123      	str	r3, [r4, #16]
341897c6:	2300      	movs	r3, #0
341897c8:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
341897cc:	e7a6      	b.n	3418971c <_printf_i+0x14c>
341897ce:	6923      	ldr	r3, [r4, #16]
341897d0:	4632      	mov	r2, r6
341897d2:	4641      	mov	r1, r8
341897d4:	4638      	mov	r0, r7
341897d6:	47c8      	blx	r9
341897d8:	3001      	adds	r0, #1
341897da:	d0a9      	beq.n	34189730 <_printf_i+0x160>
341897dc:	6823      	ldr	r3, [r4, #0]
341897de:	079b      	lsls	r3, r3, #30
341897e0:	d413      	bmi.n	3418980a <_printf_i+0x23a>
341897e2:	68e0      	ldr	r0, [r4, #12]
341897e4:	9b03      	ldr	r3, [sp, #12]
341897e6:	4298      	cmp	r0, r3
341897e8:	bfb8      	it	lt
341897ea:	4618      	movlt	r0, r3
341897ec:	e7a2      	b.n	34189734 <_printf_i+0x164>
341897ee:	2301      	movs	r3, #1
341897f0:	4632      	mov	r2, r6
341897f2:	4641      	mov	r1, r8
341897f4:	4638      	mov	r0, r7
341897f6:	47c8      	blx	r9
341897f8:	3001      	adds	r0, #1
341897fa:	d099      	beq.n	34189730 <_printf_i+0x160>
341897fc:	3501      	adds	r5, #1
341897fe:	68e3      	ldr	r3, [r4, #12]
34189800:	9903      	ldr	r1, [sp, #12]
34189802:	1a5b      	subs	r3, r3, r1
34189804:	42ab      	cmp	r3, r5
34189806:	dcf2      	bgt.n	341897ee <_printf_i+0x21e>
34189808:	e7eb      	b.n	341897e2 <_printf_i+0x212>
3418980a:	2500      	movs	r5, #0
3418980c:	f104 0619 	add.w	r6, r4, #25
34189810:	e7f5      	b.n	341897fe <_printf_i+0x22e>
34189812:	bf00      	nop
34189814:	341969b2 	.word	0x341969b2
34189818:	341969c3 	.word	0x341969c3

3418981c <std>:
3418981c:	2300      	movs	r3, #0
3418981e:	b510      	push	{r4, lr}
34189820:	4604      	mov	r4, r0
34189822:	6083      	str	r3, [r0, #8]
34189824:	8181      	strh	r1, [r0, #12]
34189826:	4619      	mov	r1, r3
34189828:	6643      	str	r3, [r0, #100]	@ 0x64
3418982a:	81c2      	strh	r2, [r0, #14]
3418982c:	2208      	movs	r2, #8
3418982e:	6183      	str	r3, [r0, #24]
34189830:	e9c0 3300 	strd	r3, r3, [r0]
34189834:	e9c0 3304 	strd	r3, r3, [r0, #16]
34189838:	305c      	adds	r0, #92	@ 0x5c
3418983a:	f000 f9f9 	bl	34189c30 <memset>
3418983e:	4b0d      	ldr	r3, [pc, #52]	@ (34189874 <std+0x58>)
34189840:	6224      	str	r4, [r4, #32]
34189842:	6263      	str	r3, [r4, #36]	@ 0x24
34189844:	4b0c      	ldr	r3, [pc, #48]	@ (34189878 <std+0x5c>)
34189846:	62a3      	str	r3, [r4, #40]	@ 0x28
34189848:	4b0c      	ldr	r3, [pc, #48]	@ (3418987c <std+0x60>)
3418984a:	62e3      	str	r3, [r4, #44]	@ 0x2c
3418984c:	4b0c      	ldr	r3, [pc, #48]	@ (34189880 <std+0x64>)
3418984e:	6323      	str	r3, [r4, #48]	@ 0x30
34189850:	4b0c      	ldr	r3, [pc, #48]	@ (34189884 <std+0x68>)
34189852:	429c      	cmp	r4, r3
34189854:	d006      	beq.n	34189864 <std+0x48>
34189856:	f103 0268 	add.w	r2, r3, #104	@ 0x68
3418985a:	4294      	cmp	r4, r2
3418985c:	d002      	beq.n	34189864 <std+0x48>
3418985e:	33d0      	adds	r3, #208	@ 0xd0
34189860:	429c      	cmp	r4, r3
34189862:	d105      	bne.n	34189870 <std+0x54>
34189864:	f104 0058 	add.w	r0, r4, #88	@ 0x58
34189868:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418986c:	f000 ba5c 	b.w	34189d28 <__retarget_lock_init_recursive>
34189870:	bd10      	pop	{r4, pc}
34189872:	bf00      	nop
34189874:	34189a85 	.word	0x34189a85
34189878:	34189aa7 	.word	0x34189aa7
3418987c:	34189adf 	.word	0x34189adf
34189880:	34189b05 	.word	0x34189b05
34189884:	341d6328 	.word	0x341d6328

34189888 <stdio_exit_handler>:
34189888:	4a02      	ldr	r2, [pc, #8]	@ (34189894 <stdio_exit_handler+0xc>)
3418988a:	4903      	ldr	r1, [pc, #12]	@ (34189898 <stdio_exit_handler+0x10>)
3418988c:	4803      	ldr	r0, [pc, #12]	@ (3418989c <stdio_exit_handler+0x14>)
3418988e:	f000 b86b 	b.w	34189968 <_fwalk_sglue>
34189892:	bf00      	nop
34189894:	341c000c 	.word	0x341c000c
34189898:	3418b5a9 	.word	0x3418b5a9
3418989c:	341c001c 	.word	0x341c001c

341898a0 <cleanup_stdio>:
341898a0:	6841      	ldr	r1, [r0, #4]
341898a2:	4b0c      	ldr	r3, [pc, #48]	@ (341898d4 <cleanup_stdio+0x34>)
341898a4:	4299      	cmp	r1, r3
341898a6:	b510      	push	{r4, lr}
341898a8:	4604      	mov	r4, r0
341898aa:	d001      	beq.n	341898b0 <cleanup_stdio+0x10>
341898ac:	f001 fe7c 	bl	3418b5a8 <_fflush_r>
341898b0:	68a1      	ldr	r1, [r4, #8]
341898b2:	4b09      	ldr	r3, [pc, #36]	@ (341898d8 <cleanup_stdio+0x38>)
341898b4:	4299      	cmp	r1, r3
341898b6:	d002      	beq.n	341898be <cleanup_stdio+0x1e>
341898b8:	4620      	mov	r0, r4
341898ba:	f001 fe75 	bl	3418b5a8 <_fflush_r>
341898be:	68e1      	ldr	r1, [r4, #12]
341898c0:	4b06      	ldr	r3, [pc, #24]	@ (341898dc <cleanup_stdio+0x3c>)
341898c2:	4299      	cmp	r1, r3
341898c4:	d004      	beq.n	341898d0 <cleanup_stdio+0x30>
341898c6:	4620      	mov	r0, r4
341898c8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341898cc:	f001 be6c 	b.w	3418b5a8 <_fflush_r>
341898d0:	bd10      	pop	{r4, pc}
341898d2:	bf00      	nop
341898d4:	341d6328 	.word	0x341d6328
341898d8:	341d6390 	.word	0x341d6390
341898dc:	341d63f8 	.word	0x341d63f8

341898e0 <global_stdio_init.part.0>:
341898e0:	4b0c      	ldr	r3, [pc, #48]	@ (34189914 <global_stdio_init.part.0+0x34>)
341898e2:	2104      	movs	r1, #4
341898e4:	4a0c      	ldr	r2, [pc, #48]	@ (34189918 <global_stdio_init.part.0+0x38>)
341898e6:	480d      	ldr	r0, [pc, #52]	@ (3418991c <global_stdio_init.part.0+0x3c>)
341898e8:	b510      	push	{r4, lr}
341898ea:	601a      	str	r2, [r3, #0]
341898ec:	2200      	movs	r2, #0
341898ee:	f7ff ff95 	bl	3418981c <std>
341898f2:	4b0a      	ldr	r3, [pc, #40]	@ (3418991c <global_stdio_init.part.0+0x3c>)
341898f4:	2201      	movs	r2, #1
341898f6:	2109      	movs	r1, #9
341898f8:	461c      	mov	r4, r3
341898fa:	f103 0068 	add.w	r0, r3, #104	@ 0x68
341898fe:	f7ff ff8d 	bl	3418981c <std>
34189902:	2202      	movs	r2, #2
34189904:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
34189908:	2112      	movs	r1, #18
3418990a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418990e:	f7ff bf85 	b.w	3418981c <std>
34189912:	bf00      	nop
34189914:	341d6460 	.word	0x341d6460
34189918:	34189889 	.word	0x34189889
3418991c:	341d6328 	.word	0x341d6328

34189920 <__sfp_lock_acquire>:
34189920:	4801      	ldr	r0, [pc, #4]	@ (34189928 <__sfp_lock_acquire+0x8>)
34189922:	f000 ba02 	b.w	34189d2a <__retarget_lock_acquire_recursive>
34189926:	bf00      	nop
34189928:	341d6469 	.word	0x341d6469

3418992c <__sfp_lock_release>:
3418992c:	4801      	ldr	r0, [pc, #4]	@ (34189934 <__sfp_lock_release+0x8>)
3418992e:	f000 b9fd 	b.w	34189d2c <__retarget_lock_release_recursive>
34189932:	bf00      	nop
34189934:	341d6469 	.word	0x341d6469

34189938 <__sinit>:
34189938:	b510      	push	{r4, lr}
3418993a:	4604      	mov	r4, r0
3418993c:	f7ff fff0 	bl	34189920 <__sfp_lock_acquire>
34189940:	6a23      	ldr	r3, [r4, #32]
34189942:	b11b      	cbz	r3, 3418994c <__sinit+0x14>
34189944:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189948:	f7ff bff0 	b.w	3418992c <__sfp_lock_release>
3418994c:	4b04      	ldr	r3, [pc, #16]	@ (34189960 <__sinit+0x28>)
3418994e:	6223      	str	r3, [r4, #32]
34189950:	4b04      	ldr	r3, [pc, #16]	@ (34189964 <__sinit+0x2c>)
34189952:	681b      	ldr	r3, [r3, #0]
34189954:	2b00      	cmp	r3, #0
34189956:	d1f5      	bne.n	34189944 <__sinit+0xc>
34189958:	f7ff ffc2 	bl	341898e0 <global_stdio_init.part.0>
3418995c:	e7f2      	b.n	34189944 <__sinit+0xc>
3418995e:	bf00      	nop
34189960:	341898a1 	.word	0x341898a1
34189964:	341d6460 	.word	0x341d6460

34189968 <_fwalk_sglue>:
34189968:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418996c:	4607      	mov	r7, r0
3418996e:	4688      	mov	r8, r1
34189970:	4614      	mov	r4, r2
34189972:	2600      	movs	r6, #0
34189974:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
34189978:	f1b9 0901 	subs.w	r9, r9, #1
3418997c:	d505      	bpl.n	3418998a <_fwalk_sglue+0x22>
3418997e:	6824      	ldr	r4, [r4, #0]
34189980:	2c00      	cmp	r4, #0
34189982:	d1f7      	bne.n	34189974 <_fwalk_sglue+0xc>
34189984:	4630      	mov	r0, r6
34189986:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418998a:	89ab      	ldrh	r3, [r5, #12]
3418998c:	2b01      	cmp	r3, #1
3418998e:	d907      	bls.n	341899a0 <_fwalk_sglue+0x38>
34189990:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
34189994:	3301      	adds	r3, #1
34189996:	d003      	beq.n	341899a0 <_fwalk_sglue+0x38>
34189998:	4629      	mov	r1, r5
3418999a:	4638      	mov	r0, r7
3418999c:	47c0      	blx	r8
3418999e:	4306      	orrs	r6, r0
341899a0:	3568      	adds	r5, #104	@ 0x68
341899a2:	e7e9      	b.n	34189978 <_fwalk_sglue+0x10>

341899a4 <iprintf>:
341899a4:	b40f      	push	{r0, r1, r2, r3}
341899a6:	b507      	push	{r0, r1, r2, lr}
341899a8:	4906      	ldr	r1, [pc, #24]	@ (341899c4 <iprintf+0x20>)
341899aa:	ab04      	add	r3, sp, #16
341899ac:	6808      	ldr	r0, [r1, #0]
341899ae:	f853 2b04 	ldr.w	r2, [r3], #4
341899b2:	6881      	ldr	r1, [r0, #8]
341899b4:	9301      	str	r3, [sp, #4]
341899b6:	f001 fc63 	bl	3418b280 <_vfiprintf_r>
341899ba:	b003      	add	sp, #12
341899bc:	f85d eb04 	ldr.w	lr, [sp], #4
341899c0:	b004      	add	sp, #16
341899c2:	4770      	bx	lr
341899c4:	341c0018 	.word	0x341c0018

341899c8 <_puts_r>:
341899c8:	6a03      	ldr	r3, [r0, #32]
341899ca:	b570      	push	{r4, r5, r6, lr}
341899cc:	4605      	mov	r5, r0
341899ce:	460e      	mov	r6, r1
341899d0:	6884      	ldr	r4, [r0, #8]
341899d2:	b90b      	cbnz	r3, 341899d8 <_puts_r+0x10>
341899d4:	f7ff ffb0 	bl	34189938 <__sinit>
341899d8:	6e63      	ldr	r3, [r4, #100]	@ 0x64
341899da:	07db      	lsls	r3, r3, #31
341899dc:	d405      	bmi.n	341899ea <_puts_r+0x22>
341899de:	89a3      	ldrh	r3, [r4, #12]
341899e0:	0598      	lsls	r0, r3, #22
341899e2:	d402      	bmi.n	341899ea <_puts_r+0x22>
341899e4:	6da0      	ldr	r0, [r4, #88]	@ 0x58
341899e6:	f000 f9a0 	bl	34189d2a <__retarget_lock_acquire_recursive>
341899ea:	89a3      	ldrh	r3, [r4, #12]
341899ec:	0719      	lsls	r1, r3, #28
341899ee:	d502      	bpl.n	341899f6 <_puts_r+0x2e>
341899f0:	6923      	ldr	r3, [r4, #16]
341899f2:	2b00      	cmp	r3, #0
341899f4:	d135      	bne.n	34189a62 <_puts_r+0x9a>
341899f6:	4621      	mov	r1, r4
341899f8:	4628      	mov	r0, r5
341899fa:	f000 f8c5 	bl	34189b88 <__swsetup_r>
341899fe:	b380      	cbz	r0, 34189a62 <_puts_r+0x9a>
34189a00:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
34189a04:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189a06:	07da      	lsls	r2, r3, #31
34189a08:	d405      	bmi.n	34189a16 <_puts_r+0x4e>
34189a0a:	89a3      	ldrh	r3, [r4, #12]
34189a0c:	059b      	lsls	r3, r3, #22
34189a0e:	d402      	bmi.n	34189a16 <_puts_r+0x4e>
34189a10:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189a12:	f000 f98b 	bl	34189d2c <__retarget_lock_release_recursive>
34189a16:	4628      	mov	r0, r5
34189a18:	bd70      	pop	{r4, r5, r6, pc}
34189a1a:	2b00      	cmp	r3, #0
34189a1c:	da04      	bge.n	34189a28 <_puts_r+0x60>
34189a1e:	69a2      	ldr	r2, [r4, #24]
34189a20:	4293      	cmp	r3, r2
34189a22:	db17      	blt.n	34189a54 <_puts_r+0x8c>
34189a24:	290a      	cmp	r1, #10
34189a26:	d015      	beq.n	34189a54 <_puts_r+0x8c>
34189a28:	6823      	ldr	r3, [r4, #0]
34189a2a:	1c5a      	adds	r2, r3, #1
34189a2c:	6022      	str	r2, [r4, #0]
34189a2e:	7019      	strb	r1, [r3, #0]
34189a30:	68a3      	ldr	r3, [r4, #8]
34189a32:	f816 1f01 	ldrb.w	r1, [r6, #1]!
34189a36:	3b01      	subs	r3, #1
34189a38:	60a3      	str	r3, [r4, #8]
34189a3a:	2900      	cmp	r1, #0
34189a3c:	d1ed      	bne.n	34189a1a <_puts_r+0x52>
34189a3e:	2b00      	cmp	r3, #0
34189a40:	da11      	bge.n	34189a66 <_puts_r+0x9e>
34189a42:	4622      	mov	r2, r4
34189a44:	210a      	movs	r1, #10
34189a46:	4628      	mov	r0, r5
34189a48:	f000 f860 	bl	34189b0c <__swbuf_r>
34189a4c:	3001      	adds	r0, #1
34189a4e:	d0d7      	beq.n	34189a00 <_puts_r+0x38>
34189a50:	250a      	movs	r5, #10
34189a52:	e7d7      	b.n	34189a04 <_puts_r+0x3c>
34189a54:	4622      	mov	r2, r4
34189a56:	4628      	mov	r0, r5
34189a58:	f000 f858 	bl	34189b0c <__swbuf_r>
34189a5c:	3001      	adds	r0, #1
34189a5e:	d1e7      	bne.n	34189a30 <_puts_r+0x68>
34189a60:	e7ce      	b.n	34189a00 <_puts_r+0x38>
34189a62:	3e01      	subs	r6, #1
34189a64:	e7e4      	b.n	34189a30 <_puts_r+0x68>
34189a66:	6823      	ldr	r3, [r4, #0]
34189a68:	1c5a      	adds	r2, r3, #1
34189a6a:	6022      	str	r2, [r4, #0]
34189a6c:	220a      	movs	r2, #10
34189a6e:	701a      	strb	r2, [r3, #0]
34189a70:	e7ee      	b.n	34189a50 <_puts_r+0x88>
	...

34189a74 <puts>:
34189a74:	4b02      	ldr	r3, [pc, #8]	@ (34189a80 <puts+0xc>)
34189a76:	4601      	mov	r1, r0
34189a78:	6818      	ldr	r0, [r3, #0]
34189a7a:	f7ff bfa5 	b.w	341899c8 <_puts_r>
34189a7e:	bf00      	nop
34189a80:	341c0018 	.word	0x341c0018

34189a84 <__sread>:
34189a84:	b510      	push	{r4, lr}
34189a86:	460c      	mov	r4, r1
34189a88:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189a8c:	f000 f8fe 	bl	34189c8c <_read_r>
34189a90:	2800      	cmp	r0, #0
34189a92:	bfab      	itete	ge
34189a94:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
34189a96:	89a3      	ldrhlt	r3, [r4, #12]
34189a98:	181b      	addge	r3, r3, r0
34189a9a:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
34189a9e:	bfac      	ite	ge
34189aa0:	6563      	strge	r3, [r4, #84]	@ 0x54
34189aa2:	81a3      	strhlt	r3, [r4, #12]
34189aa4:	bd10      	pop	{r4, pc}

34189aa6 <__swrite>:
34189aa6:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34189aaa:	461f      	mov	r7, r3
34189aac:	898b      	ldrh	r3, [r1, #12]
34189aae:	4605      	mov	r5, r0
34189ab0:	460c      	mov	r4, r1
34189ab2:	05db      	lsls	r3, r3, #23
34189ab4:	4616      	mov	r6, r2
34189ab6:	d505      	bpl.n	34189ac4 <__swrite+0x1e>
34189ab8:	2302      	movs	r3, #2
34189aba:	2200      	movs	r2, #0
34189abc:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189ac0:	f000 f8d2 	bl	34189c68 <_lseek_r>
34189ac4:	89a3      	ldrh	r3, [r4, #12]
34189ac6:	4632      	mov	r2, r6
34189ac8:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
34189acc:	4628      	mov	r0, r5
34189ace:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
34189ad2:	81a3      	strh	r3, [r4, #12]
34189ad4:	463b      	mov	r3, r7
34189ad6:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
34189ada:	f000 b8e9 	b.w	34189cb0 <_write_r>

34189ade <__sseek>:
34189ade:	b510      	push	{r4, lr}
34189ae0:	460c      	mov	r4, r1
34189ae2:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189ae6:	f000 f8bf 	bl	34189c68 <_lseek_r>
34189aea:	1c42      	adds	r2, r0, #1
34189aec:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189af0:	bf15      	itete	ne
34189af2:	6560      	strne	r0, [r4, #84]	@ 0x54
34189af4:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
34189af8:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
34189afc:	81a3      	strheq	r3, [r4, #12]
34189afe:	bf18      	it	ne
34189b00:	81a3      	strhne	r3, [r4, #12]
34189b02:	bd10      	pop	{r4, pc}

34189b04 <__sclose>:
34189b04:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189b08:	f000 b89e 	b.w	34189c48 <_close_r>

34189b0c <__swbuf_r>:
34189b0c:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
34189b0e:	460e      	mov	r6, r1
34189b10:	4614      	mov	r4, r2
34189b12:	4605      	mov	r5, r0
34189b14:	b118      	cbz	r0, 34189b1e <__swbuf_r+0x12>
34189b16:	6a03      	ldr	r3, [r0, #32]
34189b18:	b90b      	cbnz	r3, 34189b1e <__swbuf_r+0x12>
34189b1a:	f7ff ff0d 	bl	34189938 <__sinit>
34189b1e:	69a3      	ldr	r3, [r4, #24]
34189b20:	60a3      	str	r3, [r4, #8]
34189b22:	89a3      	ldrh	r3, [r4, #12]
34189b24:	071a      	lsls	r2, r3, #28
34189b26:	d501      	bpl.n	34189b2c <__swbuf_r+0x20>
34189b28:	6923      	ldr	r3, [r4, #16]
34189b2a:	b943      	cbnz	r3, 34189b3e <__swbuf_r+0x32>
34189b2c:	4621      	mov	r1, r4
34189b2e:	4628      	mov	r0, r5
34189b30:	f000 f82a 	bl	34189b88 <__swsetup_r>
34189b34:	b118      	cbz	r0, 34189b3e <__swbuf_r+0x32>
34189b36:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
34189b3a:	4638      	mov	r0, r7
34189b3c:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
34189b3e:	6823      	ldr	r3, [r4, #0]
34189b40:	b2f6      	uxtb	r6, r6
34189b42:	6922      	ldr	r2, [r4, #16]
34189b44:	4637      	mov	r7, r6
34189b46:	1a98      	subs	r0, r3, r2
34189b48:	6963      	ldr	r3, [r4, #20]
34189b4a:	4283      	cmp	r3, r0
34189b4c:	dc05      	bgt.n	34189b5a <__swbuf_r+0x4e>
34189b4e:	4621      	mov	r1, r4
34189b50:	4628      	mov	r0, r5
34189b52:	f001 fd29 	bl	3418b5a8 <_fflush_r>
34189b56:	2800      	cmp	r0, #0
34189b58:	d1ed      	bne.n	34189b36 <__swbuf_r+0x2a>
34189b5a:	68a3      	ldr	r3, [r4, #8]
34189b5c:	3b01      	subs	r3, #1
34189b5e:	60a3      	str	r3, [r4, #8]
34189b60:	6823      	ldr	r3, [r4, #0]
34189b62:	1c5a      	adds	r2, r3, #1
34189b64:	6022      	str	r2, [r4, #0]
34189b66:	701e      	strb	r6, [r3, #0]
34189b68:	1c43      	adds	r3, r0, #1
34189b6a:	6962      	ldr	r2, [r4, #20]
34189b6c:	429a      	cmp	r2, r3
34189b6e:	d004      	beq.n	34189b7a <__swbuf_r+0x6e>
34189b70:	89a3      	ldrh	r3, [r4, #12]
34189b72:	07db      	lsls	r3, r3, #31
34189b74:	d5e1      	bpl.n	34189b3a <__swbuf_r+0x2e>
34189b76:	2e0a      	cmp	r6, #10
34189b78:	d1df      	bne.n	34189b3a <__swbuf_r+0x2e>
34189b7a:	4621      	mov	r1, r4
34189b7c:	4628      	mov	r0, r5
34189b7e:	f001 fd13 	bl	3418b5a8 <_fflush_r>
34189b82:	2800      	cmp	r0, #0
34189b84:	d0d9      	beq.n	34189b3a <__swbuf_r+0x2e>
34189b86:	e7d6      	b.n	34189b36 <__swbuf_r+0x2a>

34189b88 <__swsetup_r>:
34189b88:	b538      	push	{r3, r4, r5, lr}
34189b8a:	4b28      	ldr	r3, [pc, #160]	@ (34189c2c <__swsetup_r+0xa4>)
34189b8c:	4605      	mov	r5, r0
34189b8e:	460c      	mov	r4, r1
34189b90:	6818      	ldr	r0, [r3, #0]
34189b92:	b118      	cbz	r0, 34189b9c <__swsetup_r+0x14>
34189b94:	6a03      	ldr	r3, [r0, #32]
34189b96:	b90b      	cbnz	r3, 34189b9c <__swsetup_r+0x14>
34189b98:	f7ff fece 	bl	34189938 <__sinit>
34189b9c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189ba0:	071a      	lsls	r2, r3, #28
34189ba2:	d421      	bmi.n	34189be8 <__swsetup_r+0x60>
34189ba4:	06d8      	lsls	r0, r3, #27
34189ba6:	d407      	bmi.n	34189bb8 <__swsetup_r+0x30>
34189ba8:	2209      	movs	r2, #9
34189baa:	602a      	str	r2, [r5, #0]
34189bac:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
34189bb0:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189bb4:	81a3      	strh	r3, [r4, #12]
34189bb6:	e030      	b.n	34189c1a <__swsetup_r+0x92>
34189bb8:	0759      	lsls	r1, r3, #29
34189bba:	d512      	bpl.n	34189be2 <__swsetup_r+0x5a>
34189bbc:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34189bbe:	b141      	cbz	r1, 34189bd2 <__swsetup_r+0x4a>
34189bc0:	f104 0344 	add.w	r3, r4, #68	@ 0x44
34189bc4:	4299      	cmp	r1, r3
34189bc6:	d002      	beq.n	34189bce <__swsetup_r+0x46>
34189bc8:	4628      	mov	r0, r5
34189bca:	f000 fea3 	bl	3418a914 <_free_r>
34189bce:	2300      	movs	r3, #0
34189bd0:	6363      	str	r3, [r4, #52]	@ 0x34
34189bd2:	2200      	movs	r2, #0
34189bd4:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189bd8:	6062      	str	r2, [r4, #4]
34189bda:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
34189bde:	6922      	ldr	r2, [r4, #16]
34189be0:	6022      	str	r2, [r4, #0]
34189be2:	f043 0308 	orr.w	r3, r3, #8
34189be6:	81a3      	strh	r3, [r4, #12]
34189be8:	6922      	ldr	r2, [r4, #16]
34189bea:	b93a      	cbnz	r2, 34189bfc <__swsetup_r+0x74>
34189bec:	059a      	lsls	r2, r3, #22
34189bee:	d501      	bpl.n	34189bf4 <__swsetup_r+0x6c>
34189bf0:	0618      	lsls	r0, r3, #24
34189bf2:	d503      	bpl.n	34189bfc <__swsetup_r+0x74>
34189bf4:	4621      	mov	r1, r4
34189bf6:	4628      	mov	r0, r5
34189bf8:	f001 fd22 	bl	3418b640 <__smakebuf_r>
34189bfc:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189c00:	f013 0201 	ands.w	r2, r3, #1
34189c04:	d00a      	beq.n	34189c1c <__swsetup_r+0x94>
34189c06:	2200      	movs	r2, #0
34189c08:	60a2      	str	r2, [r4, #8]
34189c0a:	6962      	ldr	r2, [r4, #20]
34189c0c:	4252      	negs	r2, r2
34189c0e:	61a2      	str	r2, [r4, #24]
34189c10:	6922      	ldr	r2, [r4, #16]
34189c12:	b942      	cbnz	r2, 34189c26 <__swsetup_r+0x9e>
34189c14:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
34189c18:	d1c8      	bne.n	34189bac <__swsetup_r+0x24>
34189c1a:	bd38      	pop	{r3, r4, r5, pc}
34189c1c:	0799      	lsls	r1, r3, #30
34189c1e:	bf58      	it	pl
34189c20:	6962      	ldrpl	r2, [r4, #20]
34189c22:	60a2      	str	r2, [r4, #8]
34189c24:	e7f4      	b.n	34189c10 <__swsetup_r+0x88>
34189c26:	2000      	movs	r0, #0
34189c28:	e7f7      	b.n	34189c1a <__swsetup_r+0x92>
34189c2a:	bf00      	nop
34189c2c:	341c0018 	.word	0x341c0018

34189c30 <memset>:
34189c30:	4402      	add	r2, r0
34189c32:	4603      	mov	r3, r0
34189c34:	4293      	cmp	r3, r2
34189c36:	d100      	bne.n	34189c3a <memset+0xa>
34189c38:	4770      	bx	lr
34189c3a:	f803 1b01 	strb.w	r1, [r3], #1
34189c3e:	e7f9      	b.n	34189c34 <memset+0x4>

34189c40 <_localeconv_r>:
34189c40:	4800      	ldr	r0, [pc, #0]	@ (34189c44 <_localeconv_r+0x4>)
34189c42:	4770      	bx	lr
34189c44:	341c0158 	.word	0x341c0158

34189c48 <_close_r>:
34189c48:	b538      	push	{r3, r4, r5, lr}
34189c4a:	2300      	movs	r3, #0
34189c4c:	4d05      	ldr	r5, [pc, #20]	@ (34189c64 <_close_r+0x1c>)
34189c4e:	4604      	mov	r4, r0
34189c50:	4608      	mov	r0, r1
34189c52:	602b      	str	r3, [r5, #0]
34189c54:	f7fe f9c2 	bl	34187fdc <_close>
34189c58:	1c43      	adds	r3, r0, #1
34189c5a:	d102      	bne.n	34189c62 <_close_r+0x1a>
34189c5c:	682b      	ldr	r3, [r5, #0]
34189c5e:	b103      	cbz	r3, 34189c62 <_close_r+0x1a>
34189c60:	6023      	str	r3, [r4, #0]
34189c62:	bd38      	pop	{r3, r4, r5, pc}
34189c64:	341d6464 	.word	0x341d6464

34189c68 <_lseek_r>:
34189c68:	b538      	push	{r3, r4, r5, lr}
34189c6a:	4604      	mov	r4, r0
34189c6c:	4d06      	ldr	r5, [pc, #24]	@ (34189c88 <_lseek_r+0x20>)
34189c6e:	4608      	mov	r0, r1
34189c70:	4611      	mov	r1, r2
34189c72:	2200      	movs	r2, #0
34189c74:	602a      	str	r2, [r5, #0]
34189c76:	461a      	mov	r2, r3
34189c78:	f7fe f9bc 	bl	34187ff4 <_lseek>
34189c7c:	1c43      	adds	r3, r0, #1
34189c7e:	d102      	bne.n	34189c86 <_lseek_r+0x1e>
34189c80:	682b      	ldr	r3, [r5, #0]
34189c82:	b103      	cbz	r3, 34189c86 <_lseek_r+0x1e>
34189c84:	6023      	str	r3, [r4, #0]
34189c86:	bd38      	pop	{r3, r4, r5, pc}
34189c88:	341d6464 	.word	0x341d6464

34189c8c <_read_r>:
34189c8c:	b538      	push	{r3, r4, r5, lr}
34189c8e:	4604      	mov	r4, r0
34189c90:	4d06      	ldr	r5, [pc, #24]	@ (34189cac <_read_r+0x20>)
34189c92:	4608      	mov	r0, r1
34189c94:	4611      	mov	r1, r2
34189c96:	2200      	movs	r2, #0
34189c98:	602a      	str	r2, [r5, #0]
34189c9a:	461a      	mov	r2, r3
34189c9c:	f7fe f982 	bl	34187fa4 <_read>
34189ca0:	1c43      	adds	r3, r0, #1
34189ca2:	d102      	bne.n	34189caa <_read_r+0x1e>
34189ca4:	682b      	ldr	r3, [r5, #0]
34189ca6:	b103      	cbz	r3, 34189caa <_read_r+0x1e>
34189ca8:	6023      	str	r3, [r4, #0]
34189caa:	bd38      	pop	{r3, r4, r5, pc}
34189cac:	341d6464 	.word	0x341d6464

34189cb0 <_write_r>:
34189cb0:	b538      	push	{r3, r4, r5, lr}
34189cb2:	4604      	mov	r4, r0
34189cb4:	4d06      	ldr	r5, [pc, #24]	@ (34189cd0 <_write_r+0x20>)
34189cb6:	4608      	mov	r0, r1
34189cb8:	4611      	mov	r1, r2
34189cba:	2200      	movs	r2, #0
34189cbc:	602a      	str	r2, [r5, #0]
34189cbe:	461a      	mov	r2, r3
34189cc0:	f7fe f97e 	bl	34187fc0 <_write>
34189cc4:	1c43      	adds	r3, r0, #1
34189cc6:	d102      	bne.n	34189cce <_write_r+0x1e>
34189cc8:	682b      	ldr	r3, [r5, #0]
34189cca:	b103      	cbz	r3, 34189cce <_write_r+0x1e>
34189ccc:	6023      	str	r3, [r4, #0]
34189cce:	bd38      	pop	{r3, r4, r5, pc}
34189cd0:	341d6464 	.word	0x341d6464

34189cd4 <__errno>:
34189cd4:	4b01      	ldr	r3, [pc, #4]	@ (34189cdc <__errno+0x8>)
34189cd6:	6818      	ldr	r0, [r3, #0]
34189cd8:	4770      	bx	lr
34189cda:	bf00      	nop
34189cdc:	341c0018 	.word	0x341c0018

34189ce0 <__libc_init_array>:
34189ce0:	b570      	push	{r4, r5, r6, lr}
34189ce2:	4b0d      	ldr	r3, [pc, #52]	@ (34189d18 <__libc_init_array+0x38>)
34189ce4:	2600      	movs	r6, #0
34189ce6:	4d0d      	ldr	r5, [pc, #52]	@ (34189d1c <__libc_init_array+0x3c>)
34189ce8:	1b5b      	subs	r3, r3, r5
34189cea:	109c      	asrs	r4, r3, #2
34189cec:	42a6      	cmp	r6, r4
34189cee:	d109      	bne.n	34189d04 <__libc_init_array+0x24>
34189cf0:	4d0b      	ldr	r5, [pc, #44]	@ (34189d20 <__libc_init_array+0x40>)
34189cf2:	f001 fdc1 	bl	3418b878 <_init>
34189cf6:	4b0b      	ldr	r3, [pc, #44]	@ (34189d24 <__libc_init_array+0x44>)
34189cf8:	2600      	movs	r6, #0
34189cfa:	1b5b      	subs	r3, r3, r5
34189cfc:	109c      	asrs	r4, r3, #2
34189cfe:	42a6      	cmp	r6, r4
34189d00:	d105      	bne.n	34189d0e <__libc_init_array+0x2e>
34189d02:	bd70      	pop	{r4, r5, r6, pc}
34189d04:	f855 3b04 	ldr.w	r3, [r5], #4
34189d08:	3601      	adds	r6, #1
34189d0a:	4798      	blx	r3
34189d0c:	e7ee      	b.n	34189cec <__libc_init_array+0xc>
34189d0e:	f855 3b04 	ldr.w	r3, [r5], #4
34189d12:	3601      	adds	r6, #1
34189d14:	4798      	blx	r3
34189d16:	e7f2      	b.n	34189cfe <__libc_init_array+0x1e>
34189d18:	34196d1c 	.word	0x34196d1c
34189d1c:	34196d1c 	.word	0x34196d1c
34189d20:	34196d1c 	.word	0x34196d1c
34189d24:	34196d20 	.word	0x34196d20

34189d28 <__retarget_lock_init_recursive>:
34189d28:	4770      	bx	lr

34189d2a <__retarget_lock_acquire_recursive>:
34189d2a:	4770      	bx	lr

34189d2c <__retarget_lock_release_recursive>:
34189d2c:	4770      	bx	lr

34189d2e <memchr>:
34189d2e:	b2c9      	uxtb	r1, r1
34189d30:	4603      	mov	r3, r0
34189d32:	4402      	add	r2, r0
34189d34:	b510      	push	{r4, lr}
34189d36:	4293      	cmp	r3, r2
34189d38:	4618      	mov	r0, r3
34189d3a:	d101      	bne.n	34189d40 <memchr+0x12>
34189d3c:	2000      	movs	r0, #0
34189d3e:	e003      	b.n	34189d48 <memchr+0x1a>
34189d40:	7804      	ldrb	r4, [r0, #0]
34189d42:	3301      	adds	r3, #1
34189d44:	428c      	cmp	r4, r1
34189d46:	d1f6      	bne.n	34189d36 <memchr+0x8>
34189d48:	bd10      	pop	{r4, pc}

34189d4a <memcpy>:
34189d4a:	440a      	add	r2, r1
34189d4c:	1e43      	subs	r3, r0, #1
34189d4e:	4291      	cmp	r1, r2
34189d50:	d100      	bne.n	34189d54 <memcpy+0xa>
34189d52:	4770      	bx	lr
34189d54:	b510      	push	{r4, lr}
34189d56:	f811 4b01 	ldrb.w	r4, [r1], #1
34189d5a:	4291      	cmp	r1, r2
34189d5c:	f803 4f01 	strb.w	r4, [r3, #1]!
34189d60:	d1f9      	bne.n	34189d56 <memcpy+0xc>
34189d62:	bd10      	pop	{r4, pc}

34189d64 <quorem>:
34189d64:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189d68:	6903      	ldr	r3, [r0, #16]
34189d6a:	4607      	mov	r7, r0
34189d6c:	690c      	ldr	r4, [r1, #16]
34189d6e:	42a3      	cmp	r3, r4
34189d70:	f2c0 8083 	blt.w	34189e7a <quorem+0x116>
34189d74:	3c01      	subs	r4, #1
34189d76:	f100 0514 	add.w	r5, r0, #20
34189d7a:	f101 0814 	add.w	r8, r1, #20
34189d7e:	00a3      	lsls	r3, r4, #2
34189d80:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
34189d84:	eb08 0984 	add.w	r9, r8, r4, lsl #2
34189d88:	9300      	str	r3, [sp, #0]
34189d8a:	eb05 0384 	add.w	r3, r5, r4, lsl #2
34189d8e:	9301      	str	r3, [sp, #4]
34189d90:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
34189d94:	3301      	adds	r3, #1
34189d96:	429a      	cmp	r2, r3
34189d98:	fbb2 f6f3 	udiv	r6, r2, r3
34189d9c:	d331      	bcc.n	34189e02 <quorem+0x9e>
34189d9e:	f04f 0a00 	mov.w	sl, #0
34189da2:	46c4      	mov	ip, r8
34189da4:	46ae      	mov	lr, r5
34189da6:	46d3      	mov	fp, sl
34189da8:	f85c 3b04 	ldr.w	r3, [ip], #4
34189dac:	b298      	uxth	r0, r3
34189dae:	45e1      	cmp	r9, ip
34189db0:	ea4f 4313 	mov.w	r3, r3, lsr #16
34189db4:	fb06 a000 	mla	r0, r6, r0, sl
34189db8:	ea4f 4210 	mov.w	r2, r0, lsr #16
34189dbc:	b280      	uxth	r0, r0
34189dbe:	fb06 2303 	mla	r3, r6, r3, r2
34189dc2:	f8de 2000 	ldr.w	r2, [lr]
34189dc6:	b292      	uxth	r2, r2
34189dc8:	ea4f 4a13 	mov.w	sl, r3, lsr #16
34189dcc:	eba2 0200 	sub.w	r2, r2, r0
34189dd0:	b29b      	uxth	r3, r3
34189dd2:	f8de 0000 	ldr.w	r0, [lr]
34189dd6:	445a      	add	r2, fp
34189dd8:	ebc3 4322 	rsb	r3, r3, r2, asr #16
34189ddc:	b292      	uxth	r2, r2
34189dde:	eb03 4310 	add.w	r3, r3, r0, lsr #16
34189de2:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
34189de6:	ea4f 4b23 	mov.w	fp, r3, asr #16
34189dea:	f84e 2b04 	str.w	r2, [lr], #4
34189dee:	d2db      	bcs.n	34189da8 <quorem+0x44>
34189df0:	9b00      	ldr	r3, [sp, #0]
34189df2:	58eb      	ldr	r3, [r5, r3]
34189df4:	b92b      	cbnz	r3, 34189e02 <quorem+0x9e>
34189df6:	9b01      	ldr	r3, [sp, #4]
34189df8:	3b04      	subs	r3, #4
34189dfa:	429d      	cmp	r5, r3
34189dfc:	461a      	mov	r2, r3
34189dfe:	d330      	bcc.n	34189e62 <quorem+0xfe>
34189e00:	613c      	str	r4, [r7, #16]
34189e02:	4638      	mov	r0, r7
34189e04:	f001 f902 	bl	3418b00c <__mcmp>
34189e08:	2800      	cmp	r0, #0
34189e0a:	db26      	blt.n	34189e5a <quorem+0xf6>
34189e0c:	4629      	mov	r1, r5
34189e0e:	2000      	movs	r0, #0
34189e10:	f858 2b04 	ldr.w	r2, [r8], #4
34189e14:	f8d1 c000 	ldr.w	ip, [r1]
34189e18:	fa1f fe82 	uxth.w	lr, r2
34189e1c:	45c1      	cmp	r9, r8
34189e1e:	fa1f f38c 	uxth.w	r3, ip
34189e22:	ea4f 4212 	mov.w	r2, r2, lsr #16
34189e26:	eba3 030e 	sub.w	r3, r3, lr
34189e2a:	4403      	add	r3, r0
34189e2c:	ebc2 4223 	rsb	r2, r2, r3, asr #16
34189e30:	b29b      	uxth	r3, r3
34189e32:	eb02 421c 	add.w	r2, r2, ip, lsr #16
34189e36:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34189e3a:	ea4f 4022 	mov.w	r0, r2, asr #16
34189e3e:	f841 3b04 	str.w	r3, [r1], #4
34189e42:	d2e5      	bcs.n	34189e10 <quorem+0xac>
34189e44:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
34189e48:	eb05 0384 	add.w	r3, r5, r4, lsl #2
34189e4c:	b922      	cbnz	r2, 34189e58 <quorem+0xf4>
34189e4e:	3b04      	subs	r3, #4
34189e50:	429d      	cmp	r5, r3
34189e52:	461a      	mov	r2, r3
34189e54:	d30b      	bcc.n	34189e6e <quorem+0x10a>
34189e56:	613c      	str	r4, [r7, #16]
34189e58:	3601      	adds	r6, #1
34189e5a:	4630      	mov	r0, r6
34189e5c:	b003      	add	sp, #12
34189e5e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189e62:	6812      	ldr	r2, [r2, #0]
34189e64:	3b04      	subs	r3, #4
34189e66:	2a00      	cmp	r2, #0
34189e68:	d1ca      	bne.n	34189e00 <quorem+0x9c>
34189e6a:	3c01      	subs	r4, #1
34189e6c:	e7c5      	b.n	34189dfa <quorem+0x96>
34189e6e:	6812      	ldr	r2, [r2, #0]
34189e70:	3b04      	subs	r3, #4
34189e72:	2a00      	cmp	r2, #0
34189e74:	d1ef      	bne.n	34189e56 <quorem+0xf2>
34189e76:	3c01      	subs	r4, #1
34189e78:	e7ea      	b.n	34189e50 <quorem+0xec>
34189e7a:	2000      	movs	r0, #0
34189e7c:	e7ee      	b.n	34189e5c <quorem+0xf8>
	...

34189e80 <_dtoa_r>:
34189e80:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189e84:	ed2d 8b02 	vpush	{d8}
34189e88:	b091      	sub	sp, #68	@ 0x44
34189e8a:	4681      	mov	r9, r0
34189e8c:	9207      	str	r2, [sp, #28]
34189e8e:	69c2      	ldr	r2, [r0, #28]
34189e90:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
34189e92:	9105      	str	r1, [sp, #20]
34189e94:	930d      	str	r3, [sp, #52]	@ 0x34
34189e96:	ec55 4b10 	vmov	r4, r5, d0
34189e9a:	ed8d 0b08 	vstr	d0, [sp, #32]
34189e9e:	b982      	cbnz	r2, 34189ec2 <_dtoa_r+0x42>
34189ea0:	2010      	movs	r0, #16
34189ea2:	f000 fd81 	bl	3418a9a8 <malloc>
34189ea6:	4602      	mov	r2, r0
34189ea8:	f8c9 001c 	str.w	r0, [r9, #28]
34189eac:	b920      	cbnz	r0, 34189eb8 <_dtoa_r+0x38>
34189eae:	4b9e      	ldr	r3, [pc, #632]	@ (3418a128 <_dtoa_r+0x2a8>)
34189eb0:	21ef      	movs	r1, #239	@ 0xef
34189eb2:	489e      	ldr	r0, [pc, #632]	@ (3418a12c <_dtoa_r+0x2ac>)
34189eb4:	f001 fc30 	bl	3418b718 <__assert_func>
34189eb8:	2300      	movs	r3, #0
34189eba:	e9c0 3301 	strd	r3, r3, [r0, #4]
34189ebe:	6003      	str	r3, [r0, #0]
34189ec0:	60c3      	str	r3, [r0, #12]
34189ec2:	6811      	ldr	r1, [r2, #0]
34189ec4:	b159      	cbz	r1, 34189ede <_dtoa_r+0x5e>
34189ec6:	6852      	ldr	r2, [r2, #4]
34189ec8:	2301      	movs	r3, #1
34189eca:	4648      	mov	r0, r9
34189ecc:	4093      	lsls	r3, r2
34189ece:	604a      	str	r2, [r1, #4]
34189ed0:	608b      	str	r3, [r1, #8]
34189ed2:	f000 fe5d 	bl	3418ab90 <_Bfree>
34189ed6:	f8d9 301c 	ldr.w	r3, [r9, #28]
34189eda:	2200      	movs	r2, #0
34189edc:	601a      	str	r2, [r3, #0]
34189ede:	1e2f      	subs	r7, r5, #0
34189ee0:	bfb7      	itett	lt
34189ee2:	2301      	movlt	r3, #1
34189ee4:	2300      	movge	r3, #0
34189ee6:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
34189eea:	6033      	strlt	r3, [r6, #0]
34189eec:	bfa8      	it	ge
34189eee:	6033      	strge	r3, [r6, #0]
34189ef0:	4b8f      	ldr	r3, [pc, #572]	@ (3418a130 <_dtoa_r+0x2b0>)
34189ef2:	bfb8      	it	lt
34189ef4:	9709      	strlt	r7, [sp, #36]	@ 0x24
34189ef6:	43bb      	bics	r3, r7
34189ef8:	d110      	bne.n	34189f1c <_dtoa_r+0x9c>
34189efa:	f3c7 0713 	ubfx	r7, r7, #0, #20
34189efe:	f242 730f 	movw	r3, #9999	@ 0x270f
34189f02:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
34189f04:	4327      	orrs	r7, r4
34189f06:	6013      	str	r3, [r2, #0]
34189f08:	f000 84d3 	beq.w	3418a8b2 <_dtoa_r+0xa32>
34189f0c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
34189f0e:	4f89      	ldr	r7, [pc, #548]	@ (3418a134 <_dtoa_r+0x2b4>)
34189f10:	2b00      	cmp	r3, #0
34189f12:	f000 84d5 	beq.w	3418a8c0 <_dtoa_r+0xa40>
34189f16:	1cfb      	adds	r3, r7, #3
34189f18:	f000 bcd0 	b.w	3418a8bc <_dtoa_r+0xa3c>
34189f1c:	ed9d 8b08 	vldr	d8, [sp, #32]
34189f20:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189f24:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189f28:	d10a      	bne.n	34189f40 <_dtoa_r+0xc0>
34189f2a:	2301      	movs	r3, #1
34189f2c:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
34189f2e:	6013      	str	r3, [r2, #0]
34189f30:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
34189f32:	b113      	cbz	r3, 34189f3a <_dtoa_r+0xba>
34189f34:	4b80      	ldr	r3, [pc, #512]	@ (3418a138 <_dtoa_r+0x2b8>)
34189f36:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
34189f38:	6013      	str	r3, [r2, #0]
34189f3a:	4f80      	ldr	r7, [pc, #512]	@ (3418a13c <_dtoa_r+0x2bc>)
34189f3c:	f000 bcc0 	b.w	3418a8c0 <_dtoa_r+0xa40>
34189f40:	aa0e      	add	r2, sp, #56	@ 0x38
34189f42:	eeb0 0b48 	vmov.f64	d0, d8
34189f46:	a90f      	add	r1, sp, #60	@ 0x3c
34189f48:	4648      	mov	r0, r9
34189f4a:	f001 f917 	bl	3418b17c <__d2b>
34189f4e:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189f50:	0d3b      	lsrs	r3, r7, #20
34189f52:	9001      	str	r0, [sp, #4]
34189f54:	d046      	beq.n	34189fe4 <_dtoa_r+0x164>
34189f56:	ee18 1a90 	vmov	r1, s17
34189f5a:	eeb0 7b48 	vmov.f64	d7, d8
34189f5e:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
34189f62:	2000      	movs	r0, #0
34189f64:	f3c1 0113 	ubfx	r1, r1, #0, #20
34189f68:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
34189f6c:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
34189f70:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
34189f74:	ee07 1a90 	vmov	s15, r1
34189f78:	900b      	str	r0, [sp, #44]	@ 0x2c
34189f7a:	ee37 7b46 	vsub.f64	d7, d7, d6
34189f7e:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 3418a110 <_dtoa_r+0x290>
34189f82:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 3418a118 <_dtoa_r+0x298>
34189f86:	eea7 6b05 	vfma.f64	d6, d7, d5
34189f8a:	ee07 3a90 	vmov	s15, r3
34189f8e:	eeb8 4be7 	vcvt.f64.s32	d4, s15
34189f92:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 3418a120 <_dtoa_r+0x2a0>
34189f96:	eeb0 7b46 	vmov.f64	d7, d6
34189f9a:	eea4 7b05 	vfma.f64	d7, d4, d5
34189f9e:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
34189fa2:	eefd 6bc7 	vcvt.s32.f64	s13, d7
34189fa6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189faa:	ee16 8a90 	vmov	r8, s13
34189fae:	d508      	bpl.n	34189fc2 <_dtoa_r+0x142>
34189fb0:	eeb8 6be6 	vcvt.f64.s32	d6, s13
34189fb4:	eeb4 6b47 	vcmp.f64	d6, d7
34189fb8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189fbc:	bf18      	it	ne
34189fbe:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
34189fc2:	f1b8 0f16 	cmp.w	r8, #22
34189fc6:	d82d      	bhi.n	3418a024 <_dtoa_r+0x1a4>
34189fc8:	495d      	ldr	r1, [pc, #372]	@ (3418a140 <_dtoa_r+0x2c0>)
34189fca:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
34189fce:	ed91 7b00 	vldr	d7, [r1]
34189fd2:	eeb4 8bc7 	vcmpe.f64	d8, d7
34189fd6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189fda:	d501      	bpl.n	34189fe0 <_dtoa_r+0x160>
34189fdc:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189fe0:	2100      	movs	r1, #0
34189fe2:	e020      	b.n	3418a026 <_dtoa_r+0x1a6>
34189fe4:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
34189fe6:	2001      	movs	r0, #1
34189fe8:	4413      	add	r3, r2
34189fea:	f203 4132 	addw	r1, r3, #1074	@ 0x432
34189fee:	2920      	cmp	r1, #32
34189ff0:	bfc9      	itett	gt
34189ff2:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
34189ff6:	f1c1 0120 	rsble	r1, r1, #32
34189ffa:	408f      	lslgt	r7, r1
34189ffc:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
3418a000:	bfd8      	it	le
3418a002:	fa04 f101 	lslle.w	r1, r4, r1
3418a006:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
3418a00a:	bfc4      	itt	gt
3418a00c:	fa24 f101 	lsrgt.w	r1, r4, r1
3418a010:	4339      	orrgt	r1, r7
3418a012:	ee07 1a90 	vmov	s15, r1
3418a016:	eeb8 7b67 	vcvt.f64.u32	d7, s15
3418a01a:	ee17 1a90 	vmov	r1, s15
3418a01e:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
3418a022:	e7a5      	b.n	34189f70 <_dtoa_r+0xf0>
3418a024:	2101      	movs	r1, #1
3418a026:	1ad2      	subs	r2, r2, r3
3418a028:	910c      	str	r1, [sp, #48]	@ 0x30
3418a02a:	1e53      	subs	r3, r2, #1
3418a02c:	9304      	str	r3, [sp, #16]
3418a02e:	bf49      	itett	mi
3418a030:	f1c2 0301 	rsbmi	r3, r2, #1
3418a034:	2300      	movpl	r3, #0
3418a036:	9302      	strmi	r3, [sp, #8]
3418a038:	2300      	movmi	r3, #0
3418a03a:	bf54      	ite	pl
3418a03c:	9302      	strpl	r3, [sp, #8]
3418a03e:	9304      	strmi	r3, [sp, #16]
3418a040:	f1b8 0f00 	cmp.w	r8, #0
3418a044:	db16      	blt.n	3418a074 <_dtoa_r+0x1f4>
3418a046:	9b04      	ldr	r3, [sp, #16]
3418a048:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
3418a04c:	4443      	add	r3, r8
3418a04e:	9304      	str	r3, [sp, #16]
3418a050:	2300      	movs	r3, #0
3418a052:	9a05      	ldr	r2, [sp, #20]
3418a054:	2a09      	cmp	r2, #9
3418a056:	d843      	bhi.n	3418a0e0 <_dtoa_r+0x260>
3418a058:	2a05      	cmp	r2, #5
3418a05a:	bfc5      	ittet	gt
3418a05c:	3a04      	subgt	r2, #4
3418a05e:	2400      	movgt	r4, #0
3418a060:	2401      	movle	r4, #1
3418a062:	9205      	strgt	r2, [sp, #20]
3418a064:	9a05      	ldr	r2, [sp, #20]
3418a066:	3a02      	subs	r2, #2
3418a068:	2a03      	cmp	r2, #3
3418a06a:	d844      	bhi.n	3418a0f6 <_dtoa_r+0x276>
3418a06c:	e8df f002 	tbb	[pc, r2]
3418a070:	0b173634 	.word	0x0b173634
3418a074:	9b02      	ldr	r3, [sp, #8]
3418a076:	2200      	movs	r2, #0
3418a078:	eba3 0308 	sub.w	r3, r3, r8
3418a07c:	920a      	str	r2, [sp, #40]	@ 0x28
3418a07e:	9302      	str	r3, [sp, #8]
3418a080:	f1c8 0300 	rsb	r3, r8, #0
3418a084:	e7e5      	b.n	3418a052 <_dtoa_r+0x1d2>
3418a086:	2201      	movs	r2, #1
3418a088:	9206      	str	r2, [sp, #24]
3418a08a:	9a07      	ldr	r2, [sp, #28]
3418a08c:	eb08 0b02 	add.w	fp, r8, r2
3418a090:	f10b 0a01 	add.w	sl, fp, #1
3418a094:	4652      	mov	r2, sl
3418a096:	2a01      	cmp	r2, #1
3418a098:	bfb8      	it	lt
3418a09a:	2201      	movlt	r2, #1
3418a09c:	e006      	b.n	3418a0ac <_dtoa_r+0x22c>
3418a09e:	2201      	movs	r2, #1
3418a0a0:	9206      	str	r2, [sp, #24]
3418a0a2:	9a07      	ldr	r2, [sp, #28]
3418a0a4:	2a00      	cmp	r2, #0
3418a0a6:	dd29      	ble.n	3418a0fc <_dtoa_r+0x27c>
3418a0a8:	4693      	mov	fp, r2
3418a0aa:	4692      	mov	sl, r2
3418a0ac:	f8d9 501c 	ldr.w	r5, [r9, #28]
3418a0b0:	2100      	movs	r1, #0
3418a0b2:	2004      	movs	r0, #4
3418a0b4:	f100 0614 	add.w	r6, r0, #20
3418a0b8:	4296      	cmp	r6, r2
3418a0ba:	d926      	bls.n	3418a10a <_dtoa_r+0x28a>
3418a0bc:	4648      	mov	r0, r9
3418a0be:	6069      	str	r1, [r5, #4]
3418a0c0:	9303      	str	r3, [sp, #12]
3418a0c2:	f000 fd27 	bl	3418ab14 <_Balloc>
3418a0c6:	9b03      	ldr	r3, [sp, #12]
3418a0c8:	4607      	mov	r7, r0
3418a0ca:	2800      	cmp	r0, #0
3418a0cc:	d13c      	bne.n	3418a148 <_dtoa_r+0x2c8>
3418a0ce:	4b1d      	ldr	r3, [pc, #116]	@ (3418a144 <_dtoa_r+0x2c4>)
3418a0d0:	4602      	mov	r2, r0
3418a0d2:	f240 11af 	movw	r1, #431	@ 0x1af
3418a0d6:	e6ec      	b.n	34189eb2 <_dtoa_r+0x32>
3418a0d8:	2200      	movs	r2, #0
3418a0da:	e7e1      	b.n	3418a0a0 <_dtoa_r+0x220>
3418a0dc:	2200      	movs	r2, #0
3418a0de:	e7d3      	b.n	3418a088 <_dtoa_r+0x208>
3418a0e0:	2401      	movs	r4, #1
3418a0e2:	2200      	movs	r2, #0
3418a0e4:	e9cd 2405 	strd	r2, r4, [sp, #20]
3418a0e8:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
3418a0ec:	2100      	movs	r1, #0
3418a0ee:	2212      	movs	r2, #18
3418a0f0:	46da      	mov	sl, fp
3418a0f2:	9107      	str	r1, [sp, #28]
3418a0f4:	e7da      	b.n	3418a0ac <_dtoa_r+0x22c>
3418a0f6:	2201      	movs	r2, #1
3418a0f8:	9206      	str	r2, [sp, #24]
3418a0fa:	e7f5      	b.n	3418a0e8 <_dtoa_r+0x268>
3418a0fc:	f04f 0b01 	mov.w	fp, #1
3418a100:	46da      	mov	sl, fp
3418a102:	465a      	mov	r2, fp
3418a104:	f8cd b01c 	str.w	fp, [sp, #28]
3418a108:	e7d0      	b.n	3418a0ac <_dtoa_r+0x22c>
3418a10a:	3101      	adds	r1, #1
3418a10c:	0040      	lsls	r0, r0, #1
3418a10e:	e7d1      	b.n	3418a0b4 <_dtoa_r+0x234>
3418a110:	636f4361 	.word	0x636f4361
3418a114:	3fd287a7 	.word	0x3fd287a7
3418a118:	8b60c8b3 	.word	0x8b60c8b3
3418a11c:	3fc68a28 	.word	0x3fc68a28
3418a120:	509f79fb 	.word	0x509f79fb
3418a124:	3fd34413 	.word	0x3fd34413
3418a128:	341969e1 	.word	0x341969e1
3418a12c:	341969f8 	.word	0x341969f8
3418a130:	7ff00000 	.word	0x7ff00000
3418a134:	341969dd 	.word	0x341969dd
3418a138:	341969b1 	.word	0x341969b1
3418a13c:	341969b0 	.word	0x341969b0
3418a140:	34196b48 	.word	0x34196b48
3418a144:	34196a50 	.word	0x34196a50
3418a148:	f8d9 201c 	ldr.w	r2, [r9, #28]
3418a14c:	f1ba 0f0e 	cmp.w	sl, #14
3418a150:	6010      	str	r0, [r2, #0]
3418a152:	d860      	bhi.n	3418a216 <_dtoa_r+0x396>
3418a154:	2c00      	cmp	r4, #0
3418a156:	d05e      	beq.n	3418a216 <_dtoa_r+0x396>
3418a158:	f1b8 0f00 	cmp.w	r8, #0
3418a15c:	f340 80a5 	ble.w	3418a2aa <_dtoa_r+0x42a>
3418a160:	f008 010f 	and.w	r1, r8, #15
3418a164:	4abd      	ldr	r2, [pc, #756]	@ (3418a45c <_dtoa_r+0x5dc>)
3418a166:	f418 7f80 	tst.w	r8, #256	@ 0x100
3418a16a:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
3418a16e:	ea4f 1128 	mov.w	r1, r8, asr #4
3418a172:	ed92 6b00 	vldr	d6, [r2]
3418a176:	f000 808a 	beq.w	3418a28e <_dtoa_r+0x40e>
3418a17a:	4ab9      	ldr	r2, [pc, #740]	@ (3418a460 <_dtoa_r+0x5e0>)
3418a17c:	f001 010f 	and.w	r1, r1, #15
3418a180:	ed92 7b08 	vldr	d7, [r2, #32]
3418a184:	2203      	movs	r2, #3
3418a186:	ee88 5b07 	vdiv.f64	d5, d8, d7
3418a18a:	48b5      	ldr	r0, [pc, #724]	@ (3418a460 <_dtoa_r+0x5e0>)
3418a18c:	2900      	cmp	r1, #0
3418a18e:	f040 8082 	bne.w	3418a296 <_dtoa_r+0x416>
3418a192:	ee85 7b06 	vdiv.f64	d7, d5, d6
3418a196:	990c      	ldr	r1, [sp, #48]	@ 0x30
3418a198:	2900      	cmp	r1, #0
3418a19a:	f000 80ac 	beq.w	3418a2f6 <_dtoa_r+0x476>
3418a19e:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
3418a1a2:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a1a6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a1aa:	f140 80a4 	bpl.w	3418a2f6 <_dtoa_r+0x476>
3418a1ae:	f1ba 0f00 	cmp.w	sl, #0
3418a1b2:	f000 80a0 	beq.w	3418a2f6 <_dtoa_r+0x476>
3418a1b6:	f1bb 0f00 	cmp.w	fp, #0
3418a1ba:	dd2c      	ble.n	3418a216 <_dtoa_r+0x396>
3418a1bc:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
3418a1c0:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
3418a1c4:	3201      	adds	r2, #1
3418a1c6:	465e      	mov	r6, fp
3418a1c8:	9103      	str	r1, [sp, #12]
3418a1ca:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a1ce:	ee06 2a90 	vmov	s13, r2
3418a1d2:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
3418a1d6:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a1da:	eea6 5b07 	vfma.f64	d5, d6, d7
3418a1de:	ee15 2a90 	vmov	r2, s11
3418a1e2:	ec51 0b15 	vmov	r0, r1, d5
3418a1e6:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
3418a1ea:	ec41 0b16 	vmov	d6, r0, r1
3418a1ee:	2e00      	cmp	r6, #0
3418a1f0:	f040 8085 	bne.w	3418a2fe <_dtoa_r+0x47e>
3418a1f4:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
3418a1f8:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a1fc:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a200:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a204:	f300 8263 	bgt.w	3418a6ce <_dtoa_r+0x84e>
3418a208:	eeb1 6b46 	vneg.f64	d6, d6
3418a20c:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a210:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a214:	d41f      	bmi.n	3418a256 <_dtoa_r+0x3d6>
3418a216:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
3418a218:	2a00      	cmp	r2, #0
3418a21a:	f2c0 8123 	blt.w	3418a464 <_dtoa_r+0x5e4>
3418a21e:	f1b8 0f0e 	cmp.w	r8, #14
3418a222:	f300 811f 	bgt.w	3418a464 <_dtoa_r+0x5e4>
3418a226:	4b8d      	ldr	r3, [pc, #564]	@ (3418a45c <_dtoa_r+0x5dc>)
3418a228:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
3418a22c:	ed93 7b00 	vldr	d7, [r3]
3418a230:	9b07      	ldr	r3, [sp, #28]
3418a232:	2b00      	cmp	r3, #0
3418a234:	f280 80c5 	bge.w	3418a3c2 <_dtoa_r+0x542>
3418a238:	f1ba 0f00 	cmp.w	sl, #0
3418a23c:	f300 80c1 	bgt.w	3418a3c2 <_dtoa_r+0x542>
3418a240:	d109      	bne.n	3418a256 <_dtoa_r+0x3d6>
3418a242:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
3418a246:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a24a:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a24e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a252:	f200 8239 	bhi.w	3418a6c8 <_dtoa_r+0x848>
3418a256:	2600      	movs	r6, #0
3418a258:	4634      	mov	r4, r6
3418a25a:	9b07      	ldr	r3, [sp, #28]
3418a25c:	463d      	mov	r5, r7
3418a25e:	43db      	mvns	r3, r3
3418a260:	9303      	str	r3, [sp, #12]
3418a262:	46a0      	mov	r8, r4
3418a264:	2400      	movs	r4, #0
3418a266:	4631      	mov	r1, r6
3418a268:	4648      	mov	r0, r9
3418a26a:	f000 fc91 	bl	3418ab90 <_Bfree>
3418a26e:	f1b8 0f00 	cmp.w	r8, #0
3418a272:	f000 80a0 	beq.w	3418a3b6 <_dtoa_r+0x536>
3418a276:	b12c      	cbz	r4, 3418a284 <_dtoa_r+0x404>
3418a278:	4544      	cmp	r4, r8
3418a27a:	d003      	beq.n	3418a284 <_dtoa_r+0x404>
3418a27c:	4621      	mov	r1, r4
3418a27e:	4648      	mov	r0, r9
3418a280:	f000 fc86 	bl	3418ab90 <_Bfree>
3418a284:	4641      	mov	r1, r8
3418a286:	4648      	mov	r0, r9
3418a288:	f000 fc82 	bl	3418ab90 <_Bfree>
3418a28c:	e093      	b.n	3418a3b6 <_dtoa_r+0x536>
3418a28e:	eeb0 5b48 	vmov.f64	d5, d8
3418a292:	2202      	movs	r2, #2
3418a294:	e779      	b.n	3418a18a <_dtoa_r+0x30a>
3418a296:	07ce      	lsls	r6, r1, #31
3418a298:	d504      	bpl.n	3418a2a4 <_dtoa_r+0x424>
3418a29a:	3201      	adds	r2, #1
3418a29c:	ed90 7b00 	vldr	d7, [r0]
3418a2a0:	ee26 6b07 	vmul.f64	d6, d6, d7
3418a2a4:	1049      	asrs	r1, r1, #1
3418a2a6:	3008      	adds	r0, #8
3418a2a8:	e770      	b.n	3418a18c <_dtoa_r+0x30c>
3418a2aa:	d020      	beq.n	3418a2ee <_dtoa_r+0x46e>
3418a2ac:	f1c8 0100 	rsb	r1, r8, #0
3418a2b0:	4a6a      	ldr	r2, [pc, #424]	@ (3418a45c <_dtoa_r+0x5dc>)
3418a2b2:	2400      	movs	r4, #0
3418a2b4:	f001 000f 	and.w	r0, r1, #15
3418a2b8:	1109      	asrs	r1, r1, #4
3418a2ba:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
3418a2be:	4868      	ldr	r0, [pc, #416]	@ (3418a460 <_dtoa_r+0x5e0>)
3418a2c0:	ed92 7b00 	vldr	d7, [r2]
3418a2c4:	2202      	movs	r2, #2
3418a2c6:	ee28 7b07 	vmul.f64	d7, d8, d7
3418a2ca:	eeb0 6b47 	vmov.f64	d6, d7
3418a2ce:	b919      	cbnz	r1, 3418a2d8 <_dtoa_r+0x458>
3418a2d0:	2c00      	cmp	r4, #0
3418a2d2:	fe07 7b06 	vseleq.f64	d7, d7, d6
3418a2d6:	e75e      	b.n	3418a196 <_dtoa_r+0x316>
3418a2d8:	07cd      	lsls	r5, r1, #31
3418a2da:	d505      	bpl.n	3418a2e8 <_dtoa_r+0x468>
3418a2dc:	3201      	adds	r2, #1
3418a2de:	2401      	movs	r4, #1
3418a2e0:	ed90 5b00 	vldr	d5, [r0]
3418a2e4:	ee26 6b05 	vmul.f64	d6, d6, d5
3418a2e8:	1049      	asrs	r1, r1, #1
3418a2ea:	3008      	adds	r0, #8
3418a2ec:	e7ef      	b.n	3418a2ce <_dtoa_r+0x44e>
3418a2ee:	eeb0 7b48 	vmov.f64	d7, d8
3418a2f2:	2202      	movs	r2, #2
3418a2f4:	e74f      	b.n	3418a196 <_dtoa_r+0x316>
3418a2f6:	4656      	mov	r6, sl
3418a2f8:	f8cd 800c 	str.w	r8, [sp, #12]
3418a2fc:	e767      	b.n	3418a1ce <_dtoa_r+0x34e>
3418a2fe:	4a57      	ldr	r2, [pc, #348]	@ (3418a45c <_dtoa_r+0x5dc>)
3418a300:	19b9      	adds	r1, r7, r6
3418a302:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
3418a306:	ed12 4b02 	vldr	d4, [r2, #-8]
3418a30a:	9a06      	ldr	r2, [sp, #24]
3418a30c:	b34a      	cbz	r2, 3418a362 <_dtoa_r+0x4e2>
3418a30e:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
3418a312:	463d      	mov	r5, r7
3418a314:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
3418a318:	ee83 5b04 	vdiv.f64	d5, d3, d4
3418a31c:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a320:	ee35 6b46 	vsub.f64	d6, d5, d6
3418a324:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a328:	eeb8 5be4 	vcvt.f64.s32	d5, s9
3418a32c:	ee14 2a90 	vmov	r2, s9
3418a330:	3230      	adds	r2, #48	@ 0x30
3418a332:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a336:	f805 2b01 	strb.w	r2, [r5], #1
3418a33a:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a33e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a342:	d438      	bmi.n	3418a3b6 <_dtoa_r+0x536>
3418a344:	ee32 5b47 	vsub.f64	d5, d2, d7
3418a348:	eeb4 5bc6 	vcmpe.f64	d5, d6
3418a34c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a350:	d46c      	bmi.n	3418a42c <_dtoa_r+0x5ac>
3418a352:	428d      	cmp	r5, r1
3418a354:	f43f af5f 	beq.w	3418a216 <_dtoa_r+0x396>
3418a358:	ee26 6b03 	vmul.f64	d6, d6, d3
3418a35c:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a360:	e7e0      	b.n	3418a324 <_dtoa_r+0x4a4>
3418a362:	ee24 5b06 	vmul.f64	d5, d4, d6
3418a366:	4638      	mov	r0, r7
3418a368:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a36c:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a370:	ee14 2a90 	vmov	r2, s9
3418a374:	eeb8 6be4 	vcvt.f64.s32	d6, s9
3418a378:	3230      	adds	r2, #48	@ 0x30
3418a37a:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a37e:	f800 2b01 	strb.w	r2, [r0], #1
3418a382:	4288      	cmp	r0, r1
3418a384:	d11a      	bne.n	3418a3bc <_dtoa_r+0x53c>
3418a386:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
3418a38a:	19bd      	adds	r5, r7, r6
3418a38c:	ee35 4b06 	vadd.f64	d4, d5, d6
3418a390:	eeb4 7bc4 	vcmpe.f64	d7, d4
3418a394:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a398:	dc48      	bgt.n	3418a42c <_dtoa_r+0x5ac>
3418a39a:	ee36 6b45 	vsub.f64	d6, d6, d5
3418a39e:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a3a2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a3a6:	f57f af36 	bpl.w	3418a216 <_dtoa_r+0x396>
3418a3aa:	462b      	mov	r3, r5
3418a3ac:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
3418a3b0:	2a30      	cmp	r2, #48	@ 0x30
3418a3b2:	d0fa      	beq.n	3418a3aa <_dtoa_r+0x52a>
3418a3b4:	461d      	mov	r5, r3
3418a3b6:	f8dd 800c 	ldr.w	r8, [sp, #12]
3418a3ba:	e025      	b.n	3418a408 <_dtoa_r+0x588>
3418a3bc:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a3c0:	e7d4      	b.n	3418a36c <_dtoa_r+0x4ec>
3418a3c2:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418a3c6:	463d      	mov	r5, r7
3418a3c8:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418a3cc:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418a3d0:	ee16 3a10 	vmov	r3, s12
3418a3d4:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418a3d8:	3330      	adds	r3, #48	@ 0x30
3418a3da:	eea4 8b47 	vfms.f64	d8, d4, d7
3418a3de:	f805 3b01 	strb.w	r3, [r5], #1
3418a3e2:	1beb      	subs	r3, r5, r7
3418a3e4:	459a      	cmp	sl, r3
3418a3e6:	d130      	bne.n	3418a44a <_dtoa_r+0x5ca>
3418a3e8:	ee38 8b08 	vadd.f64	d8, d8, d8
3418a3ec:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a3f0:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a3f4:	dc18      	bgt.n	3418a428 <_dtoa_r+0x5a8>
3418a3f6:	eeb4 8b47 	vcmp.f64	d8, d7
3418a3fa:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a3fe:	d103      	bne.n	3418a408 <_dtoa_r+0x588>
3418a400:	ee16 3a10 	vmov	r3, s12
3418a404:	07db      	lsls	r3, r3, #31
3418a406:	d40f      	bmi.n	3418a428 <_dtoa_r+0x5a8>
3418a408:	9901      	ldr	r1, [sp, #4]
3418a40a:	4648      	mov	r0, r9
3418a40c:	f000 fbc0 	bl	3418ab90 <_Bfree>
3418a410:	2300      	movs	r3, #0
3418a412:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a414:	702b      	strb	r3, [r5, #0]
3418a416:	f108 0301 	add.w	r3, r8, #1
3418a41a:	6013      	str	r3, [r2, #0]
3418a41c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a41e:	2b00      	cmp	r3, #0
3418a420:	f000 824e 	beq.w	3418a8c0 <_dtoa_r+0xa40>
3418a424:	601d      	str	r5, [r3, #0]
3418a426:	e24b      	b.n	3418a8c0 <_dtoa_r+0xa40>
3418a428:	f8cd 800c 	str.w	r8, [sp, #12]
3418a42c:	462b      	mov	r3, r5
3418a42e:	461d      	mov	r5, r3
3418a430:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418a434:	2a39      	cmp	r2, #57	@ 0x39
3418a436:	d105      	bne.n	3418a444 <_dtoa_r+0x5c4>
3418a438:	429f      	cmp	r7, r3
3418a43a:	d1f8      	bne.n	3418a42e <_dtoa_r+0x5ae>
3418a43c:	9a03      	ldr	r2, [sp, #12]
3418a43e:	3201      	adds	r2, #1
3418a440:	9203      	str	r2, [sp, #12]
3418a442:	2230      	movs	r2, #48	@ 0x30
3418a444:	3201      	adds	r2, #1
3418a446:	701a      	strb	r2, [r3, #0]
3418a448:	e7b5      	b.n	3418a3b6 <_dtoa_r+0x536>
3418a44a:	ee28 8b05 	vmul.f64	d8, d8, d5
3418a44e:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a452:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a456:	d1b7      	bne.n	3418a3c8 <_dtoa_r+0x548>
3418a458:	e7d6      	b.n	3418a408 <_dtoa_r+0x588>
3418a45a:	bf00      	nop
3418a45c:	34196b48 	.word	0x34196b48
3418a460:	34196b20 	.word	0x34196b20
3418a464:	9906      	ldr	r1, [sp, #24]
3418a466:	2900      	cmp	r1, #0
3418a468:	f000 80ea 	beq.w	3418a640 <_dtoa_r+0x7c0>
3418a46c:	9905      	ldr	r1, [sp, #20]
3418a46e:	2901      	cmp	r1, #1
3418a470:	f300 80cc 	bgt.w	3418a60c <_dtoa_r+0x78c>
3418a474:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418a476:	2900      	cmp	r1, #0
3418a478:	f000 80c4 	beq.w	3418a604 <_dtoa_r+0x784>
3418a47c:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418a480:	461e      	mov	r6, r3
3418a482:	9d02      	ldr	r5, [sp, #8]
3418a484:	9303      	str	r3, [sp, #12]
3418a486:	2101      	movs	r1, #1
3418a488:	9b02      	ldr	r3, [sp, #8]
3418a48a:	4648      	mov	r0, r9
3418a48c:	4413      	add	r3, r2
3418a48e:	9302      	str	r3, [sp, #8]
3418a490:	9b04      	ldr	r3, [sp, #16]
3418a492:	4413      	add	r3, r2
3418a494:	9304      	str	r3, [sp, #16]
3418a496:	f000 fc31 	bl	3418acfc <__i2b>
3418a49a:	9b03      	ldr	r3, [sp, #12]
3418a49c:	4604      	mov	r4, r0
3418a49e:	b165      	cbz	r5, 3418a4ba <_dtoa_r+0x63a>
3418a4a0:	9a04      	ldr	r2, [sp, #16]
3418a4a2:	2a00      	cmp	r2, #0
3418a4a4:	dd09      	ble.n	3418a4ba <_dtoa_r+0x63a>
3418a4a6:	42aa      	cmp	r2, r5
3418a4a8:	9902      	ldr	r1, [sp, #8]
3418a4aa:	bfa8      	it	ge
3418a4ac:	462a      	movge	r2, r5
3418a4ae:	1a89      	subs	r1, r1, r2
3418a4b0:	1aad      	subs	r5, r5, r2
3418a4b2:	9102      	str	r1, [sp, #8]
3418a4b4:	9904      	ldr	r1, [sp, #16]
3418a4b6:	1a8a      	subs	r2, r1, r2
3418a4b8:	9204      	str	r2, [sp, #16]
3418a4ba:	b30b      	cbz	r3, 3418a500 <_dtoa_r+0x680>
3418a4bc:	9a06      	ldr	r2, [sp, #24]
3418a4be:	2a00      	cmp	r2, #0
3418a4c0:	f000 80c5 	beq.w	3418a64e <_dtoa_r+0x7ce>
3418a4c4:	2e00      	cmp	r6, #0
3418a4c6:	f000 80bf 	beq.w	3418a648 <_dtoa_r+0x7c8>
3418a4ca:	4621      	mov	r1, r4
3418a4cc:	4632      	mov	r2, r6
3418a4ce:	4648      	mov	r0, r9
3418a4d0:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a4d2:	f000 fcd3 	bl	3418ae7c <__pow5mult>
3418a4d6:	9a01      	ldr	r2, [sp, #4]
3418a4d8:	4601      	mov	r1, r0
3418a4da:	4604      	mov	r4, r0
3418a4dc:	4648      	mov	r0, r9
3418a4de:	f000 fc23 	bl	3418ad28 <__multiply>
3418a4e2:	9901      	ldr	r1, [sp, #4]
3418a4e4:	9003      	str	r0, [sp, #12]
3418a4e6:	4648      	mov	r0, r9
3418a4e8:	f000 fb52 	bl	3418ab90 <_Bfree>
3418a4ec:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a4ee:	1b9b      	subs	r3, r3, r6
3418a4f0:	f000 80b0 	beq.w	3418a654 <_dtoa_r+0x7d4>
3418a4f4:	461a      	mov	r2, r3
3418a4f6:	9903      	ldr	r1, [sp, #12]
3418a4f8:	4648      	mov	r0, r9
3418a4fa:	f000 fcbf 	bl	3418ae7c <__pow5mult>
3418a4fe:	9001      	str	r0, [sp, #4]
3418a500:	2101      	movs	r1, #1
3418a502:	4648      	mov	r0, r9
3418a504:	f000 fbfa 	bl	3418acfc <__i2b>
3418a508:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a50a:	4606      	mov	r6, r0
3418a50c:	2b00      	cmp	r3, #0
3418a50e:	f000 81dd 	beq.w	3418a8cc <_dtoa_r+0xa4c>
3418a512:	461a      	mov	r2, r3
3418a514:	4601      	mov	r1, r0
3418a516:	4648      	mov	r0, r9
3418a518:	f000 fcb0 	bl	3418ae7c <__pow5mult>
3418a51c:	9b05      	ldr	r3, [sp, #20]
3418a51e:	4606      	mov	r6, r0
3418a520:	2b01      	cmp	r3, #1
3418a522:	f300 80a0 	bgt.w	3418a666 <_dtoa_r+0x7e6>
3418a526:	9b08      	ldr	r3, [sp, #32]
3418a528:	2b00      	cmp	r3, #0
3418a52a:	f040 8096 	bne.w	3418a65a <_dtoa_r+0x7da>
3418a52e:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a530:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418a534:	2a00      	cmp	r2, #0
3418a536:	f040 8092 	bne.w	3418a65e <_dtoa_r+0x7de>
3418a53a:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418a53e:	0d12      	lsrs	r2, r2, #20
3418a540:	0512      	lsls	r2, r2, #20
3418a542:	2a00      	cmp	r2, #0
3418a544:	f000 808d 	beq.w	3418a662 <_dtoa_r+0x7e2>
3418a548:	9b02      	ldr	r3, [sp, #8]
3418a54a:	3301      	adds	r3, #1
3418a54c:	9302      	str	r3, [sp, #8]
3418a54e:	9b04      	ldr	r3, [sp, #16]
3418a550:	3301      	adds	r3, #1
3418a552:	9304      	str	r3, [sp, #16]
3418a554:	2301      	movs	r3, #1
3418a556:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a558:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a55a:	2b00      	cmp	r3, #0
3418a55c:	f000 81bc 	beq.w	3418a8d8 <_dtoa_r+0xa58>
3418a560:	6932      	ldr	r2, [r6, #16]
3418a562:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418a566:	6910      	ldr	r0, [r2, #16]
3418a568:	f000 fb7c 	bl	3418ac64 <__hi0bits>
3418a56c:	f1c0 0020 	rsb	r0, r0, #32
3418a570:	9b04      	ldr	r3, [sp, #16]
3418a572:	4418      	add	r0, r3
3418a574:	f010 001f 	ands.w	r0, r0, #31
3418a578:	f000 8081 	beq.w	3418a67e <_dtoa_r+0x7fe>
3418a57c:	f1c0 0220 	rsb	r2, r0, #32
3418a580:	2a04      	cmp	r2, #4
3418a582:	dd73      	ble.n	3418a66c <_dtoa_r+0x7ec>
3418a584:	f1c0 001c 	rsb	r0, r0, #28
3418a588:	9b02      	ldr	r3, [sp, #8]
3418a58a:	4403      	add	r3, r0
3418a58c:	4405      	add	r5, r0
3418a58e:	9302      	str	r3, [sp, #8]
3418a590:	9b04      	ldr	r3, [sp, #16]
3418a592:	4403      	add	r3, r0
3418a594:	9304      	str	r3, [sp, #16]
3418a596:	9b02      	ldr	r3, [sp, #8]
3418a598:	2b00      	cmp	r3, #0
3418a59a:	dd05      	ble.n	3418a5a8 <_dtoa_r+0x728>
3418a59c:	461a      	mov	r2, r3
3418a59e:	9901      	ldr	r1, [sp, #4]
3418a5a0:	4648      	mov	r0, r9
3418a5a2:	f000 fcc7 	bl	3418af34 <__lshift>
3418a5a6:	9001      	str	r0, [sp, #4]
3418a5a8:	9b04      	ldr	r3, [sp, #16]
3418a5aa:	2b00      	cmp	r3, #0
3418a5ac:	dd05      	ble.n	3418a5ba <_dtoa_r+0x73a>
3418a5ae:	4631      	mov	r1, r6
3418a5b0:	461a      	mov	r2, r3
3418a5b2:	4648      	mov	r0, r9
3418a5b4:	f000 fcbe 	bl	3418af34 <__lshift>
3418a5b8:	4606      	mov	r6, r0
3418a5ba:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418a5bc:	2b00      	cmp	r3, #0
3418a5be:	d060      	beq.n	3418a682 <_dtoa_r+0x802>
3418a5c0:	4631      	mov	r1, r6
3418a5c2:	9801      	ldr	r0, [sp, #4]
3418a5c4:	f000 fd22 	bl	3418b00c <__mcmp>
3418a5c8:	2800      	cmp	r0, #0
3418a5ca:	da5a      	bge.n	3418a682 <_dtoa_r+0x802>
3418a5cc:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418a5d0:	220a      	movs	r2, #10
3418a5d2:	9901      	ldr	r1, [sp, #4]
3418a5d4:	4648      	mov	r0, r9
3418a5d6:	9303      	str	r3, [sp, #12]
3418a5d8:	2300      	movs	r3, #0
3418a5da:	f000 fafb 	bl	3418abd4 <__multadd>
3418a5de:	9b06      	ldr	r3, [sp, #24]
3418a5e0:	9001      	str	r0, [sp, #4]
3418a5e2:	2b00      	cmp	r3, #0
3418a5e4:	f000 817a 	beq.w	3418a8dc <_dtoa_r+0xa5c>
3418a5e8:	4621      	mov	r1, r4
3418a5ea:	2300      	movs	r3, #0
3418a5ec:	220a      	movs	r2, #10
3418a5ee:	4648      	mov	r0, r9
3418a5f0:	f000 faf0 	bl	3418abd4 <__multadd>
3418a5f4:	f1bb 0f00 	cmp.w	fp, #0
3418a5f8:	4604      	mov	r4, r0
3418a5fa:	dc6e      	bgt.n	3418a6da <_dtoa_r+0x85a>
3418a5fc:	9b05      	ldr	r3, [sp, #20]
3418a5fe:	2b02      	cmp	r3, #2
3418a600:	dc48      	bgt.n	3418a694 <_dtoa_r+0x814>
3418a602:	e06a      	b.n	3418a6da <_dtoa_r+0x85a>
3418a604:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a606:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418a60a:	e739      	b.n	3418a480 <_dtoa_r+0x600>
3418a60c:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418a610:	42b3      	cmp	r3, r6
3418a612:	db07      	blt.n	3418a624 <_dtoa_r+0x7a4>
3418a614:	f1ba 0f00 	cmp.w	sl, #0
3418a618:	eba3 0606 	sub.w	r6, r3, r6
3418a61c:	db0b      	blt.n	3418a636 <_dtoa_r+0x7b6>
3418a61e:	9d02      	ldr	r5, [sp, #8]
3418a620:	4652      	mov	r2, sl
3418a622:	e72f      	b.n	3418a484 <_dtoa_r+0x604>
3418a624:	1af2      	subs	r2, r6, r3
3418a626:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a628:	9d02      	ldr	r5, [sp, #8]
3418a62a:	4413      	add	r3, r2
3418a62c:	4652      	mov	r2, sl
3418a62e:	930a      	str	r3, [sp, #40]	@ 0x28
3418a630:	4633      	mov	r3, r6
3418a632:	2600      	movs	r6, #0
3418a634:	e726      	b.n	3418a484 <_dtoa_r+0x604>
3418a636:	9a02      	ldr	r2, [sp, #8]
3418a638:	eba2 050a 	sub.w	r5, r2, sl
3418a63c:	2200      	movs	r2, #0
3418a63e:	e721      	b.n	3418a484 <_dtoa_r+0x604>
3418a640:	461e      	mov	r6, r3
3418a642:	9d02      	ldr	r5, [sp, #8]
3418a644:	9c06      	ldr	r4, [sp, #24]
3418a646:	e72a      	b.n	3418a49e <_dtoa_r+0x61e>
3418a648:	9a01      	ldr	r2, [sp, #4]
3418a64a:	9203      	str	r2, [sp, #12]
3418a64c:	e752      	b.n	3418a4f4 <_dtoa_r+0x674>
3418a64e:	461a      	mov	r2, r3
3418a650:	9901      	ldr	r1, [sp, #4]
3418a652:	e751      	b.n	3418a4f8 <_dtoa_r+0x678>
3418a654:	9b03      	ldr	r3, [sp, #12]
3418a656:	9301      	str	r3, [sp, #4]
3418a658:	e752      	b.n	3418a500 <_dtoa_r+0x680>
3418a65a:	2300      	movs	r3, #0
3418a65c:	e77b      	b.n	3418a556 <_dtoa_r+0x6d6>
3418a65e:	9b08      	ldr	r3, [sp, #32]
3418a660:	e779      	b.n	3418a556 <_dtoa_r+0x6d6>
3418a662:	920b      	str	r2, [sp, #44]	@ 0x2c
3418a664:	e778      	b.n	3418a558 <_dtoa_r+0x6d8>
3418a666:	2300      	movs	r3, #0
3418a668:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a66a:	e779      	b.n	3418a560 <_dtoa_r+0x6e0>
3418a66c:	d093      	beq.n	3418a596 <_dtoa_r+0x716>
3418a66e:	321c      	adds	r2, #28
3418a670:	9b02      	ldr	r3, [sp, #8]
3418a672:	4413      	add	r3, r2
3418a674:	4415      	add	r5, r2
3418a676:	9302      	str	r3, [sp, #8]
3418a678:	9b04      	ldr	r3, [sp, #16]
3418a67a:	4413      	add	r3, r2
3418a67c:	e78a      	b.n	3418a594 <_dtoa_r+0x714>
3418a67e:	4602      	mov	r2, r0
3418a680:	e7f5      	b.n	3418a66e <_dtoa_r+0x7ee>
3418a682:	f1ba 0f00 	cmp.w	sl, #0
3418a686:	46d3      	mov	fp, sl
3418a688:	f8cd 800c 	str.w	r8, [sp, #12]
3418a68c:	dc21      	bgt.n	3418a6d2 <_dtoa_r+0x852>
3418a68e:	9b05      	ldr	r3, [sp, #20]
3418a690:	2b02      	cmp	r3, #2
3418a692:	dd1e      	ble.n	3418a6d2 <_dtoa_r+0x852>
3418a694:	f1bb 0f00 	cmp.w	fp, #0
3418a698:	f47f addf 	bne.w	3418a25a <_dtoa_r+0x3da>
3418a69c:	4631      	mov	r1, r6
3418a69e:	465b      	mov	r3, fp
3418a6a0:	2205      	movs	r2, #5
3418a6a2:	4648      	mov	r0, r9
3418a6a4:	f000 fa96 	bl	3418abd4 <__multadd>
3418a6a8:	4601      	mov	r1, r0
3418a6aa:	4606      	mov	r6, r0
3418a6ac:	9801      	ldr	r0, [sp, #4]
3418a6ae:	f000 fcad 	bl	3418b00c <__mcmp>
3418a6b2:	2800      	cmp	r0, #0
3418a6b4:	f77f add1 	ble.w	3418a25a <_dtoa_r+0x3da>
3418a6b8:	2331      	movs	r3, #49	@ 0x31
3418a6ba:	463d      	mov	r5, r7
3418a6bc:	f805 3b01 	strb.w	r3, [r5], #1
3418a6c0:	9b03      	ldr	r3, [sp, #12]
3418a6c2:	3301      	adds	r3, #1
3418a6c4:	9303      	str	r3, [sp, #12]
3418a6c6:	e5cc      	b.n	3418a262 <_dtoa_r+0x3e2>
3418a6c8:	4656      	mov	r6, sl
3418a6ca:	f8cd 800c 	str.w	r8, [sp, #12]
3418a6ce:	4634      	mov	r4, r6
3418a6d0:	e7f2      	b.n	3418a6b8 <_dtoa_r+0x838>
3418a6d2:	9b06      	ldr	r3, [sp, #24]
3418a6d4:	2b00      	cmp	r3, #0
3418a6d6:	f000 8105 	beq.w	3418a8e4 <_dtoa_r+0xa64>
3418a6da:	2d00      	cmp	r5, #0
3418a6dc:	dd05      	ble.n	3418a6ea <_dtoa_r+0x86a>
3418a6de:	4621      	mov	r1, r4
3418a6e0:	462a      	mov	r2, r5
3418a6e2:	4648      	mov	r0, r9
3418a6e4:	f000 fc26 	bl	3418af34 <__lshift>
3418a6e8:	4604      	mov	r4, r0
3418a6ea:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a6ec:	2b00      	cmp	r3, #0
3418a6ee:	d057      	beq.n	3418a7a0 <_dtoa_r+0x920>
3418a6f0:	6861      	ldr	r1, [r4, #4]
3418a6f2:	4648      	mov	r0, r9
3418a6f4:	f000 fa0e 	bl	3418ab14 <_Balloc>
3418a6f8:	4605      	mov	r5, r0
3418a6fa:	b928      	cbnz	r0, 3418a708 <_dtoa_r+0x888>
3418a6fc:	4b83      	ldr	r3, [pc, #524]	@ (3418a90c <_dtoa_r+0xa8c>)
3418a6fe:	4602      	mov	r2, r0
3418a700:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418a704:	f7ff bbd5 	b.w	34189eb2 <_dtoa_r+0x32>
3418a708:	6922      	ldr	r2, [r4, #16]
3418a70a:	f104 010c 	add.w	r1, r4, #12
3418a70e:	300c      	adds	r0, #12
3418a710:	3202      	adds	r2, #2
3418a712:	0092      	lsls	r2, r2, #2
3418a714:	f7ff fb19 	bl	34189d4a <memcpy>
3418a718:	2201      	movs	r2, #1
3418a71a:	4629      	mov	r1, r5
3418a71c:	4648      	mov	r0, r9
3418a71e:	f000 fc09 	bl	3418af34 <__lshift>
3418a722:	4680      	mov	r8, r0
3418a724:	1c7b      	adds	r3, r7, #1
3418a726:	9302      	str	r3, [sp, #8]
3418a728:	eb07 030b 	add.w	r3, r7, fp
3418a72c:	930a      	str	r3, [sp, #40]	@ 0x28
3418a72e:	9b08      	ldr	r3, [sp, #32]
3418a730:	f003 0301 	and.w	r3, r3, #1
3418a734:	9307      	str	r3, [sp, #28]
3418a736:	9b02      	ldr	r3, [sp, #8]
3418a738:	4631      	mov	r1, r6
3418a73a:	9801      	ldr	r0, [sp, #4]
3418a73c:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418a740:	f7ff fb10 	bl	34189d64 <quorem>
3418a744:	4621      	mov	r1, r4
3418a746:	9004      	str	r0, [sp, #16]
3418a748:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418a74c:	9801      	ldr	r0, [sp, #4]
3418a74e:	f000 fc5d 	bl	3418b00c <__mcmp>
3418a752:	4642      	mov	r2, r8
3418a754:	9006      	str	r0, [sp, #24]
3418a756:	4631      	mov	r1, r6
3418a758:	4648      	mov	r0, r9
3418a75a:	f000 fc73 	bl	3418b044 <__mdiff>
3418a75e:	68c2      	ldr	r2, [r0, #12]
3418a760:	4605      	mov	r5, r0
3418a762:	b9fa      	cbnz	r2, 3418a7a4 <_dtoa_r+0x924>
3418a764:	4601      	mov	r1, r0
3418a766:	9801      	ldr	r0, [sp, #4]
3418a768:	f000 fc50 	bl	3418b00c <__mcmp>
3418a76c:	4602      	mov	r2, r0
3418a76e:	4629      	mov	r1, r5
3418a770:	4648      	mov	r0, r9
3418a772:	9208      	str	r2, [sp, #32]
3418a774:	f000 fa0c 	bl	3418ab90 <_Bfree>
3418a778:	9b05      	ldr	r3, [sp, #20]
3418a77a:	9a08      	ldr	r2, [sp, #32]
3418a77c:	9d02      	ldr	r5, [sp, #8]
3418a77e:	ea42 0103 	orr.w	r1, r2, r3
3418a782:	9b07      	ldr	r3, [sp, #28]
3418a784:	4319      	orrs	r1, r3
3418a786:	d10f      	bne.n	3418a7a8 <_dtoa_r+0x928>
3418a788:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a78c:	d028      	beq.n	3418a7e0 <_dtoa_r+0x960>
3418a78e:	9b06      	ldr	r3, [sp, #24]
3418a790:	2b00      	cmp	r3, #0
3418a792:	dd02      	ble.n	3418a79a <_dtoa_r+0x91a>
3418a794:	9b04      	ldr	r3, [sp, #16]
3418a796:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418a79a:	f88b a000 	strb.w	sl, [fp]
3418a79e:	e562      	b.n	3418a266 <_dtoa_r+0x3e6>
3418a7a0:	46a0      	mov	r8, r4
3418a7a2:	e7bf      	b.n	3418a724 <_dtoa_r+0x8a4>
3418a7a4:	2201      	movs	r2, #1
3418a7a6:	e7e2      	b.n	3418a76e <_dtoa_r+0x8ee>
3418a7a8:	9b06      	ldr	r3, [sp, #24]
3418a7aa:	2b00      	cmp	r3, #0
3418a7ac:	db04      	blt.n	3418a7b8 <_dtoa_r+0x938>
3418a7ae:	9905      	ldr	r1, [sp, #20]
3418a7b0:	430b      	orrs	r3, r1
3418a7b2:	9907      	ldr	r1, [sp, #28]
3418a7b4:	430b      	orrs	r3, r1
3418a7b6:	d120      	bne.n	3418a7fa <_dtoa_r+0x97a>
3418a7b8:	2a00      	cmp	r2, #0
3418a7ba:	ddee      	ble.n	3418a79a <_dtoa_r+0x91a>
3418a7bc:	2201      	movs	r2, #1
3418a7be:	9901      	ldr	r1, [sp, #4]
3418a7c0:	4648      	mov	r0, r9
3418a7c2:	f000 fbb7 	bl	3418af34 <__lshift>
3418a7c6:	4631      	mov	r1, r6
3418a7c8:	9001      	str	r0, [sp, #4]
3418a7ca:	f000 fc1f 	bl	3418b00c <__mcmp>
3418a7ce:	2800      	cmp	r0, #0
3418a7d0:	dc03      	bgt.n	3418a7da <_dtoa_r+0x95a>
3418a7d2:	d1e2      	bne.n	3418a79a <_dtoa_r+0x91a>
3418a7d4:	f01a 0f01 	tst.w	sl, #1
3418a7d8:	d0df      	beq.n	3418a79a <_dtoa_r+0x91a>
3418a7da:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a7de:	d1d9      	bne.n	3418a794 <_dtoa_r+0x914>
3418a7e0:	2339      	movs	r3, #57	@ 0x39
3418a7e2:	f88b 3000 	strb.w	r3, [fp]
3418a7e6:	462b      	mov	r3, r5
3418a7e8:	461d      	mov	r5, r3
3418a7ea:	3b01      	subs	r3, #1
3418a7ec:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418a7f0:	2a39      	cmp	r2, #57	@ 0x39
3418a7f2:	d056      	beq.n	3418a8a2 <_dtoa_r+0xa22>
3418a7f4:	3201      	adds	r2, #1
3418a7f6:	701a      	strb	r2, [r3, #0]
3418a7f8:	e535      	b.n	3418a266 <_dtoa_r+0x3e6>
3418a7fa:	2a00      	cmp	r2, #0
3418a7fc:	dd07      	ble.n	3418a80e <_dtoa_r+0x98e>
3418a7fe:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a802:	d0ed      	beq.n	3418a7e0 <_dtoa_r+0x960>
3418a804:	f10a 0301 	add.w	r3, sl, #1
3418a808:	f88b 3000 	strb.w	r3, [fp]
3418a80c:	e52b      	b.n	3418a266 <_dtoa_r+0x3e6>
3418a80e:	9b02      	ldr	r3, [sp, #8]
3418a810:	9a02      	ldr	r2, [sp, #8]
3418a812:	f803 ac01 	strb.w	sl, [r3, #-1]
3418a816:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a818:	4293      	cmp	r3, r2
3418a81a:	d02c      	beq.n	3418a876 <_dtoa_r+0x9f6>
3418a81c:	2300      	movs	r3, #0
3418a81e:	220a      	movs	r2, #10
3418a820:	9901      	ldr	r1, [sp, #4]
3418a822:	4648      	mov	r0, r9
3418a824:	f000 f9d6 	bl	3418abd4 <__multadd>
3418a828:	4544      	cmp	r4, r8
3418a82a:	9001      	str	r0, [sp, #4]
3418a82c:	f04f 0300 	mov.w	r3, #0
3418a830:	f04f 020a 	mov.w	r2, #10
3418a834:	4621      	mov	r1, r4
3418a836:	4648      	mov	r0, r9
3418a838:	d107      	bne.n	3418a84a <_dtoa_r+0x9ca>
3418a83a:	f000 f9cb 	bl	3418abd4 <__multadd>
3418a83e:	4604      	mov	r4, r0
3418a840:	4680      	mov	r8, r0
3418a842:	9b02      	ldr	r3, [sp, #8]
3418a844:	3301      	adds	r3, #1
3418a846:	9302      	str	r3, [sp, #8]
3418a848:	e775      	b.n	3418a736 <_dtoa_r+0x8b6>
3418a84a:	f000 f9c3 	bl	3418abd4 <__multadd>
3418a84e:	4641      	mov	r1, r8
3418a850:	4604      	mov	r4, r0
3418a852:	2300      	movs	r3, #0
3418a854:	220a      	movs	r2, #10
3418a856:	4648      	mov	r0, r9
3418a858:	f000 f9bc 	bl	3418abd4 <__multadd>
3418a85c:	4680      	mov	r8, r0
3418a85e:	e7f0      	b.n	3418a842 <_dtoa_r+0x9c2>
3418a860:	f1bb 0f00 	cmp.w	fp, #0
3418a864:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418a868:	f107 0201 	add.w	r2, r7, #1
3418a86c:	46a0      	mov	r8, r4
3418a86e:	bfd8      	it	le
3418a870:	2500      	movle	r5, #0
3418a872:	2400      	movs	r4, #0
3418a874:	4415      	add	r5, r2
3418a876:	2201      	movs	r2, #1
3418a878:	9901      	ldr	r1, [sp, #4]
3418a87a:	4648      	mov	r0, r9
3418a87c:	f000 fb5a 	bl	3418af34 <__lshift>
3418a880:	4631      	mov	r1, r6
3418a882:	9001      	str	r0, [sp, #4]
3418a884:	f000 fbc2 	bl	3418b00c <__mcmp>
3418a888:	2800      	cmp	r0, #0
3418a88a:	dcac      	bgt.n	3418a7e6 <_dtoa_r+0x966>
3418a88c:	d102      	bne.n	3418a894 <_dtoa_r+0xa14>
3418a88e:	f01a 0f01 	tst.w	sl, #1
3418a892:	d1a8      	bne.n	3418a7e6 <_dtoa_r+0x966>
3418a894:	462b      	mov	r3, r5
3418a896:	461d      	mov	r5, r3
3418a898:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418a89c:	2a30      	cmp	r2, #48	@ 0x30
3418a89e:	d0fa      	beq.n	3418a896 <_dtoa_r+0xa16>
3418a8a0:	e4e1      	b.n	3418a266 <_dtoa_r+0x3e6>
3418a8a2:	429f      	cmp	r7, r3
3418a8a4:	d1a0      	bne.n	3418a7e8 <_dtoa_r+0x968>
3418a8a6:	9b03      	ldr	r3, [sp, #12]
3418a8a8:	3301      	adds	r3, #1
3418a8aa:	9303      	str	r3, [sp, #12]
3418a8ac:	2331      	movs	r3, #49	@ 0x31
3418a8ae:	703b      	strb	r3, [r7, #0]
3418a8b0:	e4d9      	b.n	3418a266 <_dtoa_r+0x3e6>
3418a8b2:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a8b4:	4f16      	ldr	r7, [pc, #88]	@ (3418a910 <_dtoa_r+0xa90>)
3418a8b6:	b11b      	cbz	r3, 3418a8c0 <_dtoa_r+0xa40>
3418a8b8:	f107 0308 	add.w	r3, r7, #8
3418a8bc:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418a8be:	6013      	str	r3, [r2, #0]
3418a8c0:	4638      	mov	r0, r7
3418a8c2:	b011      	add	sp, #68	@ 0x44
3418a8c4:	ecbd 8b02 	vpop	{d8}
3418a8c8:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418a8cc:	9b05      	ldr	r3, [sp, #20]
3418a8ce:	2b01      	cmp	r3, #1
3418a8d0:	f77f ae29 	ble.w	3418a526 <_dtoa_r+0x6a6>
3418a8d4:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a8d6:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a8d8:	2001      	movs	r0, #1
3418a8da:	e649      	b.n	3418a570 <_dtoa_r+0x6f0>
3418a8dc:	f1bb 0f00 	cmp.w	fp, #0
3418a8e0:	f77f aed5 	ble.w	3418a68e <_dtoa_r+0x80e>
3418a8e4:	463d      	mov	r5, r7
3418a8e6:	4631      	mov	r1, r6
3418a8e8:	9801      	ldr	r0, [sp, #4]
3418a8ea:	f7ff fa3b 	bl	34189d64 <quorem>
3418a8ee:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418a8f2:	f805 ab01 	strb.w	sl, [r5], #1
3418a8f6:	1bea      	subs	r2, r5, r7
3418a8f8:	4593      	cmp	fp, r2
3418a8fa:	ddb1      	ble.n	3418a860 <_dtoa_r+0x9e0>
3418a8fc:	2300      	movs	r3, #0
3418a8fe:	220a      	movs	r2, #10
3418a900:	9901      	ldr	r1, [sp, #4]
3418a902:	4648      	mov	r0, r9
3418a904:	f000 f966 	bl	3418abd4 <__multadd>
3418a908:	9001      	str	r0, [sp, #4]
3418a90a:	e7ec      	b.n	3418a8e6 <_dtoa_r+0xa66>
3418a90c:	34196a50 	.word	0x34196a50
3418a910:	341969d4 	.word	0x341969d4

3418a914 <_free_r>:
3418a914:	b538      	push	{r3, r4, r5, lr}
3418a916:	4605      	mov	r5, r0
3418a918:	2900      	cmp	r1, #0
3418a91a:	d041      	beq.n	3418a9a0 <_free_r+0x8c>
3418a91c:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418a920:	1f0c      	subs	r4, r1, #4
3418a922:	2b00      	cmp	r3, #0
3418a924:	bfb8      	it	lt
3418a926:	18e4      	addlt	r4, r4, r3
3418a928:	f000 f8e8 	bl	3418aafc <__malloc_lock>
3418a92c:	4a1d      	ldr	r2, [pc, #116]	@ (3418a9a4 <_free_r+0x90>)
3418a92e:	6813      	ldr	r3, [r2, #0]
3418a930:	b933      	cbnz	r3, 3418a940 <_free_r+0x2c>
3418a932:	6063      	str	r3, [r4, #4]
3418a934:	6014      	str	r4, [r2, #0]
3418a936:	4628      	mov	r0, r5
3418a938:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418a93c:	f000 b8e4 	b.w	3418ab08 <__malloc_unlock>
3418a940:	42a3      	cmp	r3, r4
3418a942:	d908      	bls.n	3418a956 <_free_r+0x42>
3418a944:	6820      	ldr	r0, [r4, #0]
3418a946:	1821      	adds	r1, r4, r0
3418a948:	428b      	cmp	r3, r1
3418a94a:	bf01      	itttt	eq
3418a94c:	6819      	ldreq	r1, [r3, #0]
3418a94e:	685b      	ldreq	r3, [r3, #4]
3418a950:	1809      	addeq	r1, r1, r0
3418a952:	6021      	streq	r1, [r4, #0]
3418a954:	e7ed      	b.n	3418a932 <_free_r+0x1e>
3418a956:	461a      	mov	r2, r3
3418a958:	685b      	ldr	r3, [r3, #4]
3418a95a:	b10b      	cbz	r3, 3418a960 <_free_r+0x4c>
3418a95c:	42a3      	cmp	r3, r4
3418a95e:	d9fa      	bls.n	3418a956 <_free_r+0x42>
3418a960:	6811      	ldr	r1, [r2, #0]
3418a962:	1850      	adds	r0, r2, r1
3418a964:	42a0      	cmp	r0, r4
3418a966:	d10b      	bne.n	3418a980 <_free_r+0x6c>
3418a968:	6820      	ldr	r0, [r4, #0]
3418a96a:	4401      	add	r1, r0
3418a96c:	1850      	adds	r0, r2, r1
3418a96e:	6011      	str	r1, [r2, #0]
3418a970:	4283      	cmp	r3, r0
3418a972:	d1e0      	bne.n	3418a936 <_free_r+0x22>
3418a974:	6818      	ldr	r0, [r3, #0]
3418a976:	685b      	ldr	r3, [r3, #4]
3418a978:	4408      	add	r0, r1
3418a97a:	6053      	str	r3, [r2, #4]
3418a97c:	6010      	str	r0, [r2, #0]
3418a97e:	e7da      	b.n	3418a936 <_free_r+0x22>
3418a980:	d902      	bls.n	3418a988 <_free_r+0x74>
3418a982:	230c      	movs	r3, #12
3418a984:	602b      	str	r3, [r5, #0]
3418a986:	e7d6      	b.n	3418a936 <_free_r+0x22>
3418a988:	6820      	ldr	r0, [r4, #0]
3418a98a:	1821      	adds	r1, r4, r0
3418a98c:	428b      	cmp	r3, r1
3418a98e:	bf02      	ittt	eq
3418a990:	6819      	ldreq	r1, [r3, #0]
3418a992:	685b      	ldreq	r3, [r3, #4]
3418a994:	1809      	addeq	r1, r1, r0
3418a996:	6063      	str	r3, [r4, #4]
3418a998:	bf08      	it	eq
3418a99a:	6021      	streq	r1, [r4, #0]
3418a99c:	6054      	str	r4, [r2, #4]
3418a99e:	e7ca      	b.n	3418a936 <_free_r+0x22>
3418a9a0:	bd38      	pop	{r3, r4, r5, pc}
3418a9a2:	bf00      	nop
3418a9a4:	341d6470 	.word	0x341d6470

3418a9a8 <malloc>:
3418a9a8:	4b02      	ldr	r3, [pc, #8]	@ (3418a9b4 <malloc+0xc>)
3418a9aa:	4601      	mov	r1, r0
3418a9ac:	6818      	ldr	r0, [r3, #0]
3418a9ae:	f000 b825 	b.w	3418a9fc <_malloc_r>
3418a9b2:	bf00      	nop
3418a9b4:	341c0018 	.word	0x341c0018

3418a9b8 <sbrk_aligned>:
3418a9b8:	b570      	push	{r4, r5, r6, lr}
3418a9ba:	4e0f      	ldr	r6, [pc, #60]	@ (3418a9f8 <sbrk_aligned+0x40>)
3418a9bc:	460c      	mov	r4, r1
3418a9be:	4605      	mov	r5, r0
3418a9c0:	6831      	ldr	r1, [r6, #0]
3418a9c2:	b911      	cbnz	r1, 3418a9ca <sbrk_aligned+0x12>
3418a9c4:	f000 fe98 	bl	3418b6f8 <_sbrk_r>
3418a9c8:	6030      	str	r0, [r6, #0]
3418a9ca:	4621      	mov	r1, r4
3418a9cc:	4628      	mov	r0, r5
3418a9ce:	f000 fe93 	bl	3418b6f8 <_sbrk_r>
3418a9d2:	1c43      	adds	r3, r0, #1
3418a9d4:	d103      	bne.n	3418a9de <sbrk_aligned+0x26>
3418a9d6:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418a9da:	4620      	mov	r0, r4
3418a9dc:	bd70      	pop	{r4, r5, r6, pc}
3418a9de:	1cc4      	adds	r4, r0, #3
3418a9e0:	f024 0403 	bic.w	r4, r4, #3
3418a9e4:	42a0      	cmp	r0, r4
3418a9e6:	d0f8      	beq.n	3418a9da <sbrk_aligned+0x22>
3418a9e8:	1a21      	subs	r1, r4, r0
3418a9ea:	4628      	mov	r0, r5
3418a9ec:	f000 fe84 	bl	3418b6f8 <_sbrk_r>
3418a9f0:	3001      	adds	r0, #1
3418a9f2:	d1f2      	bne.n	3418a9da <sbrk_aligned+0x22>
3418a9f4:	e7ef      	b.n	3418a9d6 <sbrk_aligned+0x1e>
3418a9f6:	bf00      	nop
3418a9f8:	341d646c 	.word	0x341d646c

3418a9fc <_malloc_r>:
3418a9fc:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418aa00:	1ccd      	adds	r5, r1, #3
3418aa02:	4606      	mov	r6, r0
3418aa04:	f025 0503 	bic.w	r5, r5, #3
3418aa08:	3508      	adds	r5, #8
3418aa0a:	2d0c      	cmp	r5, #12
3418aa0c:	bf38      	it	cc
3418aa0e:	250c      	movcc	r5, #12
3418aa10:	2d00      	cmp	r5, #0
3418aa12:	db01      	blt.n	3418aa18 <_malloc_r+0x1c>
3418aa14:	42a9      	cmp	r1, r5
3418aa16:	d904      	bls.n	3418aa22 <_malloc_r+0x26>
3418aa18:	230c      	movs	r3, #12
3418aa1a:	6033      	str	r3, [r6, #0]
3418aa1c:	2000      	movs	r0, #0
3418aa1e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418aa22:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418aaf8 <_malloc_r+0xfc>
3418aa26:	f000 f869 	bl	3418aafc <__malloc_lock>
3418aa2a:	f8d8 3000 	ldr.w	r3, [r8]
3418aa2e:	461c      	mov	r4, r3
3418aa30:	bb44      	cbnz	r4, 3418aa84 <_malloc_r+0x88>
3418aa32:	4629      	mov	r1, r5
3418aa34:	4630      	mov	r0, r6
3418aa36:	f7ff ffbf 	bl	3418a9b8 <sbrk_aligned>
3418aa3a:	1c43      	adds	r3, r0, #1
3418aa3c:	4604      	mov	r4, r0
3418aa3e:	d158      	bne.n	3418aaf2 <_malloc_r+0xf6>
3418aa40:	f8d8 4000 	ldr.w	r4, [r8]
3418aa44:	4627      	mov	r7, r4
3418aa46:	2f00      	cmp	r7, #0
3418aa48:	d143      	bne.n	3418aad2 <_malloc_r+0xd6>
3418aa4a:	2c00      	cmp	r4, #0
3418aa4c:	d04b      	beq.n	3418aae6 <_malloc_r+0xea>
3418aa4e:	6823      	ldr	r3, [r4, #0]
3418aa50:	4639      	mov	r1, r7
3418aa52:	4630      	mov	r0, r6
3418aa54:	eb04 0903 	add.w	r9, r4, r3
3418aa58:	f000 fe4e 	bl	3418b6f8 <_sbrk_r>
3418aa5c:	4581      	cmp	r9, r0
3418aa5e:	d142      	bne.n	3418aae6 <_malloc_r+0xea>
3418aa60:	6821      	ldr	r1, [r4, #0]
3418aa62:	4630      	mov	r0, r6
3418aa64:	1a6d      	subs	r5, r5, r1
3418aa66:	4629      	mov	r1, r5
3418aa68:	f7ff ffa6 	bl	3418a9b8 <sbrk_aligned>
3418aa6c:	3001      	adds	r0, #1
3418aa6e:	d03a      	beq.n	3418aae6 <_malloc_r+0xea>
3418aa70:	6823      	ldr	r3, [r4, #0]
3418aa72:	442b      	add	r3, r5
3418aa74:	6023      	str	r3, [r4, #0]
3418aa76:	f8d8 3000 	ldr.w	r3, [r8]
3418aa7a:	685a      	ldr	r2, [r3, #4]
3418aa7c:	bb62      	cbnz	r2, 3418aad8 <_malloc_r+0xdc>
3418aa7e:	f8c8 7000 	str.w	r7, [r8]
3418aa82:	e00f      	b.n	3418aaa4 <_malloc_r+0xa8>
3418aa84:	6822      	ldr	r2, [r4, #0]
3418aa86:	1b52      	subs	r2, r2, r5
3418aa88:	d420      	bmi.n	3418aacc <_malloc_r+0xd0>
3418aa8a:	2a0b      	cmp	r2, #11
3418aa8c:	d917      	bls.n	3418aabe <_malloc_r+0xc2>
3418aa8e:	1961      	adds	r1, r4, r5
3418aa90:	42a3      	cmp	r3, r4
3418aa92:	6025      	str	r5, [r4, #0]
3418aa94:	bf18      	it	ne
3418aa96:	6059      	strne	r1, [r3, #4]
3418aa98:	6863      	ldr	r3, [r4, #4]
3418aa9a:	bf08      	it	eq
3418aa9c:	f8c8 1000 	streq.w	r1, [r8]
3418aaa0:	5162      	str	r2, [r4, r5]
3418aaa2:	604b      	str	r3, [r1, #4]
3418aaa4:	4630      	mov	r0, r6
3418aaa6:	f000 f82f 	bl	3418ab08 <__malloc_unlock>
3418aaaa:	f104 000b 	add.w	r0, r4, #11
3418aaae:	1d23      	adds	r3, r4, #4
3418aab0:	f020 0007 	bic.w	r0, r0, #7
3418aab4:	1ac2      	subs	r2, r0, r3
3418aab6:	bf1c      	itt	ne
3418aab8:	1a1b      	subne	r3, r3, r0
3418aaba:	50a3      	strne	r3, [r4, r2]
3418aabc:	e7af      	b.n	3418aa1e <_malloc_r+0x22>
3418aabe:	6862      	ldr	r2, [r4, #4]
3418aac0:	42a3      	cmp	r3, r4
3418aac2:	bf0c      	ite	eq
3418aac4:	f8c8 2000 	streq.w	r2, [r8]
3418aac8:	605a      	strne	r2, [r3, #4]
3418aaca:	e7eb      	b.n	3418aaa4 <_malloc_r+0xa8>
3418aacc:	4623      	mov	r3, r4
3418aace:	6864      	ldr	r4, [r4, #4]
3418aad0:	e7ae      	b.n	3418aa30 <_malloc_r+0x34>
3418aad2:	463c      	mov	r4, r7
3418aad4:	687f      	ldr	r7, [r7, #4]
3418aad6:	e7b6      	b.n	3418aa46 <_malloc_r+0x4a>
3418aad8:	461a      	mov	r2, r3
3418aada:	685b      	ldr	r3, [r3, #4]
3418aadc:	42a3      	cmp	r3, r4
3418aade:	d1fb      	bne.n	3418aad8 <_malloc_r+0xdc>
3418aae0:	2300      	movs	r3, #0
3418aae2:	6053      	str	r3, [r2, #4]
3418aae4:	e7de      	b.n	3418aaa4 <_malloc_r+0xa8>
3418aae6:	230c      	movs	r3, #12
3418aae8:	4630      	mov	r0, r6
3418aaea:	6033      	str	r3, [r6, #0]
3418aaec:	f000 f80c 	bl	3418ab08 <__malloc_unlock>
3418aaf0:	e794      	b.n	3418aa1c <_malloc_r+0x20>
3418aaf2:	6005      	str	r5, [r0, #0]
3418aaf4:	e7d6      	b.n	3418aaa4 <_malloc_r+0xa8>
3418aaf6:	bf00      	nop
3418aaf8:	341d6470 	.word	0x341d6470

3418aafc <__malloc_lock>:
3418aafc:	4801      	ldr	r0, [pc, #4]	@ (3418ab04 <__malloc_lock+0x8>)
3418aafe:	f7ff b914 	b.w	34189d2a <__retarget_lock_acquire_recursive>
3418ab02:	bf00      	nop
3418ab04:	341d6468 	.word	0x341d6468

3418ab08 <__malloc_unlock>:
3418ab08:	4801      	ldr	r0, [pc, #4]	@ (3418ab10 <__malloc_unlock+0x8>)
3418ab0a:	f7ff b90f 	b.w	34189d2c <__retarget_lock_release_recursive>
3418ab0e:	bf00      	nop
3418ab10:	341d6468 	.word	0x341d6468

3418ab14 <_Balloc>:
3418ab14:	b570      	push	{r4, r5, r6, lr}
3418ab16:	69c4      	ldr	r4, [r0, #28]
3418ab18:	4605      	mov	r5, r0
3418ab1a:	460e      	mov	r6, r1
3418ab1c:	b984      	cbnz	r4, 3418ab40 <_Balloc+0x2c>
3418ab1e:	2010      	movs	r0, #16
3418ab20:	f7ff ff42 	bl	3418a9a8 <malloc>
3418ab24:	4604      	mov	r4, r0
3418ab26:	61e8      	str	r0, [r5, #28]
3418ab28:	b928      	cbnz	r0, 3418ab36 <_Balloc+0x22>
3418ab2a:	4602      	mov	r2, r0
3418ab2c:	4b16      	ldr	r3, [pc, #88]	@ (3418ab88 <_Balloc+0x74>)
3418ab2e:	216b      	movs	r1, #107	@ 0x6b
3418ab30:	4816      	ldr	r0, [pc, #88]	@ (3418ab8c <_Balloc+0x78>)
3418ab32:	f000 fdf1 	bl	3418b718 <__assert_func>
3418ab36:	2300      	movs	r3, #0
3418ab38:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418ab3c:	6003      	str	r3, [r0, #0]
3418ab3e:	60c3      	str	r3, [r0, #12]
3418ab40:	68e3      	ldr	r3, [r4, #12]
3418ab42:	b953      	cbnz	r3, 3418ab5a <_Balloc+0x46>
3418ab44:	2221      	movs	r2, #33	@ 0x21
3418ab46:	2104      	movs	r1, #4
3418ab48:	4628      	mov	r0, r5
3418ab4a:	f000 fe03 	bl	3418b754 <_calloc_r>
3418ab4e:	69eb      	ldr	r3, [r5, #28]
3418ab50:	60e0      	str	r0, [r4, #12]
3418ab52:	68db      	ldr	r3, [r3, #12]
3418ab54:	b90b      	cbnz	r3, 3418ab5a <_Balloc+0x46>
3418ab56:	2000      	movs	r0, #0
3418ab58:	bd70      	pop	{r4, r5, r6, pc}
3418ab5a:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418ab5e:	b130      	cbz	r0, 3418ab6e <_Balloc+0x5a>
3418ab60:	6802      	ldr	r2, [r0, #0]
3418ab62:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418ab66:	2300      	movs	r3, #0
3418ab68:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418ab6c:	e7f4      	b.n	3418ab58 <_Balloc+0x44>
3418ab6e:	2101      	movs	r1, #1
3418ab70:	4628      	mov	r0, r5
3418ab72:	fa01 f406 	lsl.w	r4, r1, r6
3418ab76:	1d62      	adds	r2, r4, #5
3418ab78:	0092      	lsls	r2, r2, #2
3418ab7a:	f000 fdeb 	bl	3418b754 <_calloc_r>
3418ab7e:	2800      	cmp	r0, #0
3418ab80:	d0e9      	beq.n	3418ab56 <_Balloc+0x42>
3418ab82:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418ab86:	e7ee      	b.n	3418ab66 <_Balloc+0x52>
3418ab88:	341969e1 	.word	0x341969e1
3418ab8c:	34196a61 	.word	0x34196a61

3418ab90 <_Bfree>:
3418ab90:	b570      	push	{r4, r5, r6, lr}
3418ab92:	69c6      	ldr	r6, [r0, #28]
3418ab94:	4605      	mov	r5, r0
3418ab96:	460c      	mov	r4, r1
3418ab98:	b976      	cbnz	r6, 3418abb8 <_Bfree+0x28>
3418ab9a:	2010      	movs	r0, #16
3418ab9c:	f7ff ff04 	bl	3418a9a8 <malloc>
3418aba0:	4602      	mov	r2, r0
3418aba2:	61e8      	str	r0, [r5, #28]
3418aba4:	b920      	cbnz	r0, 3418abb0 <_Bfree+0x20>
3418aba6:	4b09      	ldr	r3, [pc, #36]	@ (3418abcc <_Bfree+0x3c>)
3418aba8:	218f      	movs	r1, #143	@ 0x8f
3418abaa:	4809      	ldr	r0, [pc, #36]	@ (3418abd0 <_Bfree+0x40>)
3418abac:	f000 fdb4 	bl	3418b718 <__assert_func>
3418abb0:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418abb4:	6006      	str	r6, [r0, #0]
3418abb6:	60c6      	str	r6, [r0, #12]
3418abb8:	b13c      	cbz	r4, 3418abca <_Bfree+0x3a>
3418abba:	69eb      	ldr	r3, [r5, #28]
3418abbc:	6862      	ldr	r2, [r4, #4]
3418abbe:	68db      	ldr	r3, [r3, #12]
3418abc0:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418abc4:	6021      	str	r1, [r4, #0]
3418abc6:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418abca:	bd70      	pop	{r4, r5, r6, pc}
3418abcc:	341969e1 	.word	0x341969e1
3418abd0:	34196a61 	.word	0x34196a61

3418abd4 <__multadd>:
3418abd4:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418abd8:	f101 0c14 	add.w	ip, r1, #20
3418abdc:	4607      	mov	r7, r0
3418abde:	460c      	mov	r4, r1
3418abe0:	461e      	mov	r6, r3
3418abe2:	690d      	ldr	r5, [r1, #16]
3418abe4:	2000      	movs	r0, #0
3418abe6:	f8dc 3000 	ldr.w	r3, [ip]
3418abea:	3001      	adds	r0, #1
3418abec:	b299      	uxth	r1, r3
3418abee:	4285      	cmp	r5, r0
3418abf0:	fb02 6101 	mla	r1, r2, r1, r6
3418abf4:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418abf8:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418abfc:	b289      	uxth	r1, r1
3418abfe:	fb02 3306 	mla	r3, r2, r6, r3
3418ac02:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418ac06:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418ac0a:	f84c 1b04 	str.w	r1, [ip], #4
3418ac0e:	dcea      	bgt.n	3418abe6 <__multadd+0x12>
3418ac10:	b30e      	cbz	r6, 3418ac56 <__multadd+0x82>
3418ac12:	68a3      	ldr	r3, [r4, #8]
3418ac14:	42ab      	cmp	r3, r5
3418ac16:	dc19      	bgt.n	3418ac4c <__multadd+0x78>
3418ac18:	6861      	ldr	r1, [r4, #4]
3418ac1a:	4638      	mov	r0, r7
3418ac1c:	3101      	adds	r1, #1
3418ac1e:	f7ff ff79 	bl	3418ab14 <_Balloc>
3418ac22:	4680      	mov	r8, r0
3418ac24:	b928      	cbnz	r0, 3418ac32 <__multadd+0x5e>
3418ac26:	4602      	mov	r2, r0
3418ac28:	4b0c      	ldr	r3, [pc, #48]	@ (3418ac5c <__multadd+0x88>)
3418ac2a:	21ba      	movs	r1, #186	@ 0xba
3418ac2c:	480c      	ldr	r0, [pc, #48]	@ (3418ac60 <__multadd+0x8c>)
3418ac2e:	f000 fd73 	bl	3418b718 <__assert_func>
3418ac32:	6922      	ldr	r2, [r4, #16]
3418ac34:	f104 010c 	add.w	r1, r4, #12
3418ac38:	300c      	adds	r0, #12
3418ac3a:	3202      	adds	r2, #2
3418ac3c:	0092      	lsls	r2, r2, #2
3418ac3e:	f7ff f884 	bl	34189d4a <memcpy>
3418ac42:	4621      	mov	r1, r4
3418ac44:	4644      	mov	r4, r8
3418ac46:	4638      	mov	r0, r7
3418ac48:	f7ff ffa2 	bl	3418ab90 <_Bfree>
3418ac4c:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418ac50:	3501      	adds	r5, #1
3418ac52:	615e      	str	r6, [r3, #20]
3418ac54:	6125      	str	r5, [r4, #16]
3418ac56:	4620      	mov	r0, r4
3418ac58:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418ac5c:	34196a50 	.word	0x34196a50
3418ac60:	34196a61 	.word	0x34196a61

3418ac64 <__hi0bits>:
3418ac64:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418ac68:	4603      	mov	r3, r0
3418ac6a:	bf36      	itet	cc
3418ac6c:	0403      	lslcc	r3, r0, #16
3418ac6e:	2000      	movcs	r0, #0
3418ac70:	2010      	movcc	r0, #16
3418ac72:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418ac76:	bf3c      	itt	cc
3418ac78:	021b      	lslcc	r3, r3, #8
3418ac7a:	3008      	addcc	r0, #8
3418ac7c:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418ac80:	bf3c      	itt	cc
3418ac82:	011b      	lslcc	r3, r3, #4
3418ac84:	3004      	addcc	r0, #4
3418ac86:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418ac8a:	bf3c      	itt	cc
3418ac8c:	009b      	lslcc	r3, r3, #2
3418ac8e:	3002      	addcc	r0, #2
3418ac90:	2b00      	cmp	r3, #0
3418ac92:	db05      	blt.n	3418aca0 <__hi0bits+0x3c>
3418ac94:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418ac98:	f100 0001 	add.w	r0, r0, #1
3418ac9c:	bf08      	it	eq
3418ac9e:	2020      	moveq	r0, #32
3418aca0:	4770      	bx	lr

3418aca2 <__lo0bits>:
3418aca2:	6803      	ldr	r3, [r0, #0]
3418aca4:	4602      	mov	r2, r0
3418aca6:	f013 0007 	ands.w	r0, r3, #7
3418acaa:	d00b      	beq.n	3418acc4 <__lo0bits+0x22>
3418acac:	07d9      	lsls	r1, r3, #31
3418acae:	d421      	bmi.n	3418acf4 <__lo0bits+0x52>
3418acb0:	0798      	lsls	r0, r3, #30
3418acb2:	bf47      	ittee	mi
3418acb4:	085b      	lsrmi	r3, r3, #1
3418acb6:	2001      	movmi	r0, #1
3418acb8:	089b      	lsrpl	r3, r3, #2
3418acba:	2002      	movpl	r0, #2
3418acbc:	bf4c      	ite	mi
3418acbe:	6013      	strmi	r3, [r2, #0]
3418acc0:	6013      	strpl	r3, [r2, #0]
3418acc2:	4770      	bx	lr
3418acc4:	b299      	uxth	r1, r3
3418acc6:	b909      	cbnz	r1, 3418accc <__lo0bits+0x2a>
3418acc8:	0c1b      	lsrs	r3, r3, #16
3418acca:	2010      	movs	r0, #16
3418accc:	b2d9      	uxtb	r1, r3
3418acce:	b909      	cbnz	r1, 3418acd4 <__lo0bits+0x32>
3418acd0:	3008      	adds	r0, #8
3418acd2:	0a1b      	lsrs	r3, r3, #8
3418acd4:	0719      	lsls	r1, r3, #28
3418acd6:	bf04      	itt	eq
3418acd8:	091b      	lsreq	r3, r3, #4
3418acda:	3004      	addeq	r0, #4
3418acdc:	0799      	lsls	r1, r3, #30
3418acde:	bf04      	itt	eq
3418ace0:	089b      	lsreq	r3, r3, #2
3418ace2:	3002      	addeq	r0, #2
3418ace4:	07d9      	lsls	r1, r3, #31
3418ace6:	d403      	bmi.n	3418acf0 <__lo0bits+0x4e>
3418ace8:	085b      	lsrs	r3, r3, #1
3418acea:	f100 0001 	add.w	r0, r0, #1
3418acee:	d003      	beq.n	3418acf8 <__lo0bits+0x56>
3418acf0:	6013      	str	r3, [r2, #0]
3418acf2:	4770      	bx	lr
3418acf4:	2000      	movs	r0, #0
3418acf6:	4770      	bx	lr
3418acf8:	2020      	movs	r0, #32
3418acfa:	4770      	bx	lr

3418acfc <__i2b>:
3418acfc:	b510      	push	{r4, lr}
3418acfe:	460c      	mov	r4, r1
3418ad00:	2101      	movs	r1, #1
3418ad02:	f7ff ff07 	bl	3418ab14 <_Balloc>
3418ad06:	4602      	mov	r2, r0
3418ad08:	b928      	cbnz	r0, 3418ad16 <__i2b+0x1a>
3418ad0a:	4b05      	ldr	r3, [pc, #20]	@ (3418ad20 <__i2b+0x24>)
3418ad0c:	f240 1145 	movw	r1, #325	@ 0x145
3418ad10:	4804      	ldr	r0, [pc, #16]	@ (3418ad24 <__i2b+0x28>)
3418ad12:	f000 fd01 	bl	3418b718 <__assert_func>
3418ad16:	2301      	movs	r3, #1
3418ad18:	6144      	str	r4, [r0, #20]
3418ad1a:	6103      	str	r3, [r0, #16]
3418ad1c:	bd10      	pop	{r4, pc}
3418ad1e:	bf00      	nop
3418ad20:	34196a50 	.word	0x34196a50
3418ad24:	34196a61 	.word	0x34196a61

3418ad28 <__multiply>:
3418ad28:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418ad2c:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418ad30:	b085      	sub	sp, #20
3418ad32:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418ad36:	4688      	mov	r8, r1
3418ad38:	4614      	mov	r4, r2
3418ad3a:	45d1      	cmp	r9, sl
3418ad3c:	db04      	blt.n	3418ad48 <__multiply+0x20>
3418ad3e:	4653      	mov	r3, sl
3418ad40:	460c      	mov	r4, r1
3418ad42:	46ca      	mov	sl, r9
3418ad44:	4690      	mov	r8, r2
3418ad46:	4699      	mov	r9, r3
3418ad48:	eb0a 0609 	add.w	r6, sl, r9
3418ad4c:	68a3      	ldr	r3, [r4, #8]
3418ad4e:	6861      	ldr	r1, [r4, #4]
3418ad50:	42b3      	cmp	r3, r6
3418ad52:	bfb8      	it	lt
3418ad54:	3101      	addlt	r1, #1
3418ad56:	f7ff fedd 	bl	3418ab14 <_Balloc>
3418ad5a:	b930      	cbnz	r0, 3418ad6a <__multiply+0x42>
3418ad5c:	4602      	mov	r2, r0
3418ad5e:	4b45      	ldr	r3, [pc, #276]	@ (3418ae74 <__multiply+0x14c>)
3418ad60:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418ad64:	4844      	ldr	r0, [pc, #272]	@ (3418ae78 <__multiply+0x150>)
3418ad66:	f000 fcd7 	bl	3418b718 <__assert_func>
3418ad6a:	f100 0514 	add.w	r5, r0, #20
3418ad6e:	2200      	movs	r2, #0
3418ad70:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418ad74:	462b      	mov	r3, r5
3418ad76:	42bb      	cmp	r3, r7
3418ad78:	d31f      	bcc.n	3418adba <__multiply+0x92>
3418ad7a:	f104 0c14 	add.w	ip, r4, #20
3418ad7e:	f108 0114 	add.w	r1, r8, #20
3418ad82:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418ad86:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418ad8a:	9202      	str	r2, [sp, #8]
3418ad8c:	1b1a      	subs	r2, r3, r4
3418ad8e:	3415      	adds	r4, #21
3418ad90:	3a15      	subs	r2, #21
3418ad92:	f022 0203 	bic.w	r2, r2, #3
3418ad96:	429c      	cmp	r4, r3
3418ad98:	bf88      	it	hi
3418ad9a:	2200      	movhi	r2, #0
3418ad9c:	9201      	str	r2, [sp, #4]
3418ad9e:	9a02      	ldr	r2, [sp, #8]
3418ada0:	9103      	str	r1, [sp, #12]
3418ada2:	428a      	cmp	r2, r1
3418ada4:	d80c      	bhi.n	3418adc0 <__multiply+0x98>
3418ada6:	2e00      	cmp	r6, #0
3418ada8:	dd03      	ble.n	3418adb2 <__multiply+0x8a>
3418adaa:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418adae:	2b00      	cmp	r3, #0
3418adb0:	d05d      	beq.n	3418ae6e <__multiply+0x146>
3418adb2:	6106      	str	r6, [r0, #16]
3418adb4:	b005      	add	sp, #20
3418adb6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418adba:	f843 2b04 	str.w	r2, [r3], #4
3418adbe:	e7da      	b.n	3418ad76 <__multiply+0x4e>
3418adc0:	f8b1 a000 	ldrh.w	sl, [r1]
3418adc4:	f1ba 0f00 	cmp.w	sl, #0
3418adc8:	d024      	beq.n	3418ae14 <__multiply+0xec>
3418adca:	46e0      	mov	r8, ip
3418adcc:	46a9      	mov	r9, r5
3418adce:	f04f 0e00 	mov.w	lr, #0
3418add2:	f858 2b04 	ldr.w	r2, [r8], #4
3418add6:	f8d9 4000 	ldr.w	r4, [r9]
3418adda:	fa1f fb82 	uxth.w	fp, r2
3418adde:	4543      	cmp	r3, r8
3418ade0:	b2a4      	uxth	r4, r4
3418ade2:	fb0a 440b 	mla	r4, sl, fp, r4
3418ade6:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418adea:	f8d9 2000 	ldr.w	r2, [r9]
3418adee:	4474      	add	r4, lr
3418adf0:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418adf4:	fb0a e20b 	mla	r2, sl, fp, lr
3418adf8:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418adfc:	b2a4      	uxth	r4, r4
3418adfe:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418ae02:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418ae06:	f849 4b04 	str.w	r4, [r9], #4
3418ae0a:	d8e2      	bhi.n	3418add2 <__multiply+0xaa>
3418ae0c:	9a01      	ldr	r2, [sp, #4]
3418ae0e:	18aa      	adds	r2, r5, r2
3418ae10:	f8c2 e004 	str.w	lr, [r2, #4]
3418ae14:	9a03      	ldr	r2, [sp, #12]
3418ae16:	3104      	adds	r1, #4
3418ae18:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418ae1c:	f1b8 0f00 	cmp.w	r8, #0
3418ae20:	d023      	beq.n	3418ae6a <__multiply+0x142>
3418ae22:	682a      	ldr	r2, [r5, #0]
3418ae24:	46e6      	mov	lr, ip
3418ae26:	46aa      	mov	sl, r5
3418ae28:	f04f 0b00 	mov.w	fp, #0
3418ae2c:	4691      	mov	r9, r2
3418ae2e:	f8be 4000 	ldrh.w	r4, [lr]
3418ae32:	b292      	uxth	r2, r2
3418ae34:	fb08 b404 	mla	r4, r8, r4, fp
3418ae38:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418ae3c:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418ae40:	f84a 2b04 	str.w	r2, [sl], #4
3418ae44:	f85e 2b04 	ldr.w	r2, [lr], #4
3418ae48:	f8da 9000 	ldr.w	r9, [sl]
3418ae4c:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418ae50:	4573      	cmp	r3, lr
3418ae52:	fa1f f289 	uxth.w	r2, r9
3418ae56:	fb08 220b 	mla	r2, r8, fp, r2
3418ae5a:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418ae5e:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418ae62:	d8e4      	bhi.n	3418ae2e <__multiply+0x106>
3418ae64:	9c01      	ldr	r4, [sp, #4]
3418ae66:	192c      	adds	r4, r5, r4
3418ae68:	6062      	str	r2, [r4, #4]
3418ae6a:	3504      	adds	r5, #4
3418ae6c:	e797      	b.n	3418ad9e <__multiply+0x76>
3418ae6e:	3e01      	subs	r6, #1
3418ae70:	e799      	b.n	3418ada6 <__multiply+0x7e>
3418ae72:	bf00      	nop
3418ae74:	34196a50 	.word	0x34196a50
3418ae78:	34196a61 	.word	0x34196a61

3418ae7c <__pow5mult>:
3418ae7c:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418ae80:	4617      	mov	r7, r2
3418ae82:	f012 0203 	ands.w	r2, r2, #3
3418ae86:	4680      	mov	r8, r0
3418ae88:	460d      	mov	r5, r1
3418ae8a:	d007      	beq.n	3418ae9c <__pow5mult+0x20>
3418ae8c:	3a01      	subs	r2, #1
3418ae8e:	4c26      	ldr	r4, [pc, #152]	@ (3418af28 <__pow5mult+0xac>)
3418ae90:	2300      	movs	r3, #0
3418ae92:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418ae96:	f7ff fe9d 	bl	3418abd4 <__multadd>
3418ae9a:	4605      	mov	r5, r0
3418ae9c:	10bf      	asrs	r7, r7, #2
3418ae9e:	d03f      	beq.n	3418af20 <__pow5mult+0xa4>
3418aea0:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418aea4:	b994      	cbnz	r4, 3418aecc <__pow5mult+0x50>
3418aea6:	2010      	movs	r0, #16
3418aea8:	f7ff fd7e 	bl	3418a9a8 <malloc>
3418aeac:	4604      	mov	r4, r0
3418aeae:	f8c8 001c 	str.w	r0, [r8, #28]
3418aeb2:	b930      	cbnz	r0, 3418aec2 <__pow5mult+0x46>
3418aeb4:	4602      	mov	r2, r0
3418aeb6:	4b1d      	ldr	r3, [pc, #116]	@ (3418af2c <__pow5mult+0xb0>)
3418aeb8:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418aebc:	481c      	ldr	r0, [pc, #112]	@ (3418af30 <__pow5mult+0xb4>)
3418aebe:	f000 fc2b 	bl	3418b718 <__assert_func>
3418aec2:	2300      	movs	r3, #0
3418aec4:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418aec8:	6003      	str	r3, [r0, #0]
3418aeca:	60c3      	str	r3, [r0, #12]
3418aecc:	68a6      	ldr	r6, [r4, #8]
3418aece:	b946      	cbnz	r6, 3418aee2 <__pow5mult+0x66>
3418aed0:	f240 2171 	movw	r1, #625	@ 0x271
3418aed4:	4640      	mov	r0, r8
3418aed6:	f7ff ff11 	bl	3418acfc <__i2b>
3418aeda:	2300      	movs	r3, #0
3418aedc:	4606      	mov	r6, r0
3418aede:	60a0      	str	r0, [r4, #8]
3418aee0:	6003      	str	r3, [r0, #0]
3418aee2:	462c      	mov	r4, r5
3418aee4:	f04f 0900 	mov.w	r9, #0
3418aee8:	f007 0301 	and.w	r3, r7, #1
3418aeec:	107f      	asrs	r7, r7, #1
3418aeee:	b153      	cbz	r3, 3418af06 <__pow5mult+0x8a>
3418aef0:	4629      	mov	r1, r5
3418aef2:	4632      	mov	r2, r6
3418aef4:	4640      	mov	r0, r8
3418aef6:	f7ff ff17 	bl	3418ad28 <__multiply>
3418aefa:	4621      	mov	r1, r4
3418aefc:	4605      	mov	r5, r0
3418aefe:	4640      	mov	r0, r8
3418af00:	f7ff fe46 	bl	3418ab90 <_Bfree>
3418af04:	b167      	cbz	r7, 3418af20 <__pow5mult+0xa4>
3418af06:	6830      	ldr	r0, [r6, #0]
3418af08:	b938      	cbnz	r0, 3418af1a <__pow5mult+0x9e>
3418af0a:	4632      	mov	r2, r6
3418af0c:	4631      	mov	r1, r6
3418af0e:	4640      	mov	r0, r8
3418af10:	f7ff ff0a 	bl	3418ad28 <__multiply>
3418af14:	6030      	str	r0, [r6, #0]
3418af16:	f8c0 9000 	str.w	r9, [r0]
3418af1a:	4606      	mov	r6, r0
3418af1c:	462c      	mov	r4, r5
3418af1e:	e7e3      	b.n	3418aee8 <__pow5mult+0x6c>
3418af20:	4628      	mov	r0, r5
3418af22:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418af26:	bf00      	nop
3418af28:	34196b14 	.word	0x34196b14
3418af2c:	341969e1 	.word	0x341969e1
3418af30:	34196a61 	.word	0x34196a61

3418af34 <__lshift>:
3418af34:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418af38:	460c      	mov	r4, r1
3418af3a:	4607      	mov	r7, r0
3418af3c:	4615      	mov	r5, r2
3418af3e:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418af42:	6923      	ldr	r3, [r4, #16]
3418af44:	6849      	ldr	r1, [r1, #4]
3418af46:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418af4a:	68a3      	ldr	r3, [r4, #8]
3418af4c:	f108 0901 	add.w	r9, r8, #1
3418af50:	454b      	cmp	r3, r9
3418af52:	db0b      	blt.n	3418af6c <__lshift+0x38>
3418af54:	4638      	mov	r0, r7
3418af56:	f7ff fddd 	bl	3418ab14 <_Balloc>
3418af5a:	4606      	mov	r6, r0
3418af5c:	b948      	cbnz	r0, 3418af72 <__lshift+0x3e>
3418af5e:	4602      	mov	r2, r0
3418af60:	4b28      	ldr	r3, [pc, #160]	@ (3418b004 <__lshift+0xd0>)
3418af62:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418af66:	4828      	ldr	r0, [pc, #160]	@ (3418b008 <__lshift+0xd4>)
3418af68:	f000 fbd6 	bl	3418b718 <__assert_func>
3418af6c:	3101      	adds	r1, #1
3418af6e:	005b      	lsls	r3, r3, #1
3418af70:	e7ee      	b.n	3418af50 <__lshift+0x1c>
3418af72:	2300      	movs	r3, #0
3418af74:	f100 0c14 	add.w	ip, r0, #20
3418af78:	f100 0210 	add.w	r2, r0, #16
3418af7c:	4619      	mov	r1, r3
3418af7e:	4553      	cmp	r3, sl
3418af80:	db34      	blt.n	3418afec <__lshift+0xb8>
3418af82:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418af86:	f104 0314 	add.w	r3, r4, #20
3418af8a:	6922      	ldr	r2, [r4, #16]
3418af8c:	f015 0e1f 	ands.w	lr, r5, #31
3418af90:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418af94:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418af98:	4661      	mov	r1, ip
3418af9a:	d02b      	beq.n	3418aff4 <__lshift+0xc0>
3418af9c:	f1ce 0a20 	rsb	sl, lr, #32
3418afa0:	2500      	movs	r5, #0
3418afa2:	6818      	ldr	r0, [r3, #0]
3418afa4:	468b      	mov	fp, r1
3418afa6:	3104      	adds	r1, #4
3418afa8:	fa00 f00e 	lsl.w	r0, r0, lr
3418afac:	4328      	orrs	r0, r5
3418afae:	f8cb 0000 	str.w	r0, [fp]
3418afb2:	f853 5b04 	ldr.w	r5, [r3], #4
3418afb6:	429a      	cmp	r2, r3
3418afb8:	fa25 f50a 	lsr.w	r5, r5, sl
3418afbc:	d8f1      	bhi.n	3418afa2 <__lshift+0x6e>
3418afbe:	1b13      	subs	r3, r2, r4
3418afc0:	f104 0115 	add.w	r1, r4, #21
3418afc4:	3b15      	subs	r3, #21
3418afc6:	f023 0303 	bic.w	r3, r3, #3
3418afca:	428a      	cmp	r2, r1
3418afcc:	bf38      	it	cc
3418afce:	2300      	movcc	r3, #0
3418afd0:	449c      	add	ip, r3
3418afd2:	f8cc 5004 	str.w	r5, [ip, #4]
3418afd6:	b905      	cbnz	r5, 3418afda <__lshift+0xa6>
3418afd8:	46c1      	mov	r9, r8
3418afda:	4638      	mov	r0, r7
3418afdc:	4621      	mov	r1, r4
3418afde:	f8c6 9010 	str.w	r9, [r6, #16]
3418afe2:	f7ff fdd5 	bl	3418ab90 <_Bfree>
3418afe6:	4630      	mov	r0, r6
3418afe8:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418afec:	3301      	adds	r3, #1
3418afee:	f842 1f04 	str.w	r1, [r2, #4]!
3418aff2:	e7c4      	b.n	3418af7e <__lshift+0x4a>
3418aff4:	f853 5b04 	ldr.w	r5, [r3], #4
3418aff8:	3104      	adds	r1, #4
3418affa:	429a      	cmp	r2, r3
3418affc:	f841 5c04 	str.w	r5, [r1, #-4]
3418b000:	d8f8      	bhi.n	3418aff4 <__lshift+0xc0>
3418b002:	e7e9      	b.n	3418afd8 <__lshift+0xa4>
3418b004:	34196a50 	.word	0x34196a50
3418b008:	34196a61 	.word	0x34196a61

3418b00c <__mcmp>:
3418b00c:	4603      	mov	r3, r0
3418b00e:	690a      	ldr	r2, [r1, #16]
3418b010:	6900      	ldr	r0, [r0, #16]
3418b012:	1a80      	subs	r0, r0, r2
3418b014:	b530      	push	{r4, r5, lr}
3418b016:	d10e      	bne.n	3418b036 <__mcmp+0x2a>
3418b018:	3314      	adds	r3, #20
3418b01a:	3114      	adds	r1, #20
3418b01c:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418b020:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418b024:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418b028:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418b02c:	4295      	cmp	r5, r2
3418b02e:	d003      	beq.n	3418b038 <__mcmp+0x2c>
3418b030:	d205      	bcs.n	3418b03e <__mcmp+0x32>
3418b032:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b036:	bd30      	pop	{r4, r5, pc}
3418b038:	42a3      	cmp	r3, r4
3418b03a:	d3f3      	bcc.n	3418b024 <__mcmp+0x18>
3418b03c:	e7fb      	b.n	3418b036 <__mcmp+0x2a>
3418b03e:	2001      	movs	r0, #1
3418b040:	e7f9      	b.n	3418b036 <__mcmp+0x2a>
	...

3418b044 <__mdiff>:
3418b044:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b048:	468a      	mov	sl, r1
3418b04a:	4606      	mov	r6, r0
3418b04c:	4611      	mov	r1, r2
3418b04e:	4614      	mov	r4, r2
3418b050:	4650      	mov	r0, sl
3418b052:	f7ff ffdb 	bl	3418b00c <__mcmp>
3418b056:	1e05      	subs	r5, r0, #0
3418b058:	d112      	bne.n	3418b080 <__mdiff+0x3c>
3418b05a:	4629      	mov	r1, r5
3418b05c:	4630      	mov	r0, r6
3418b05e:	f7ff fd59 	bl	3418ab14 <_Balloc>
3418b062:	4602      	mov	r2, r0
3418b064:	b928      	cbnz	r0, 3418b072 <__mdiff+0x2e>
3418b066:	4b43      	ldr	r3, [pc, #268]	@ (3418b174 <__mdiff+0x130>)
3418b068:	f240 2137 	movw	r1, #567	@ 0x237
3418b06c:	4842      	ldr	r0, [pc, #264]	@ (3418b178 <__mdiff+0x134>)
3418b06e:	f000 fb53 	bl	3418b718 <__assert_func>
3418b072:	2301      	movs	r3, #1
3418b074:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418b078:	4610      	mov	r0, r2
3418b07a:	b003      	add	sp, #12
3418b07c:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b080:	bfbc      	itt	lt
3418b082:	4653      	movlt	r3, sl
3418b084:	46a2      	movlt	sl, r4
3418b086:	4630      	mov	r0, r6
3418b088:	bfb8      	it	lt
3418b08a:	2501      	movlt	r5, #1
3418b08c:	f8da 1004 	ldr.w	r1, [sl, #4]
3418b090:	bfb4      	ite	lt
3418b092:	461c      	movlt	r4, r3
3418b094:	2500      	movge	r5, #0
3418b096:	f7ff fd3d 	bl	3418ab14 <_Balloc>
3418b09a:	4602      	mov	r2, r0
3418b09c:	b918      	cbnz	r0, 3418b0a6 <__mdiff+0x62>
3418b09e:	4b35      	ldr	r3, [pc, #212]	@ (3418b174 <__mdiff+0x130>)
3418b0a0:	f240 2145 	movw	r1, #581	@ 0x245
3418b0a4:	e7e2      	b.n	3418b06c <__mdiff+0x28>
3418b0a6:	f8da 7010 	ldr.w	r7, [sl, #16]
3418b0aa:	f10a 0914 	add.w	r9, sl, #20
3418b0ae:	f104 0e14 	add.w	lr, r4, #20
3418b0b2:	6926      	ldr	r6, [r4, #16]
3418b0b4:	60c5      	str	r5, [r0, #12]
3418b0b6:	f100 0514 	add.w	r5, r0, #20
3418b0ba:	f10a 0310 	add.w	r3, sl, #16
3418b0be:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418b0c2:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418b0c6:	46ab      	mov	fp, r5
3418b0c8:	f04f 0c00 	mov.w	ip, #0
3418b0cc:	9301      	str	r3, [sp, #4]
3418b0ce:	9b01      	ldr	r3, [sp, #4]
3418b0d0:	f85e 0b04 	ldr.w	r0, [lr], #4
3418b0d4:	f853 af04 	ldr.w	sl, [r3, #4]!
3418b0d8:	4576      	cmp	r6, lr
3418b0da:	9301      	str	r3, [sp, #4]
3418b0dc:	fa1f f38a 	uxth.w	r3, sl
3418b0e0:	4619      	mov	r1, r3
3418b0e2:	b283      	uxth	r3, r0
3418b0e4:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418b0e8:	eba1 0303 	sub.w	r3, r1, r3
3418b0ec:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418b0f0:	4463      	add	r3, ip
3418b0f2:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418b0f6:	b29b      	uxth	r3, r3
3418b0f8:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418b0fc:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418b100:	f84b 3b04 	str.w	r3, [fp], #4
3418b104:	d8e3      	bhi.n	3418b0ce <__mdiff+0x8a>
3418b106:	1b33      	subs	r3, r6, r4
3418b108:	3415      	adds	r4, #21
3418b10a:	3b15      	subs	r3, #21
3418b10c:	f023 0303 	bic.w	r3, r3, #3
3418b110:	42a6      	cmp	r6, r4
3418b112:	bf38      	it	cc
3418b114:	2300      	movcc	r3, #0
3418b116:	18e8      	adds	r0, r5, r3
3418b118:	444b      	add	r3, r9
3418b11a:	eba5 0509 	sub.w	r5, r5, r9
3418b11e:	1d1c      	adds	r4, r3, #4
3418b120:	3004      	adds	r0, #4
3418b122:	4626      	mov	r6, r4
3418b124:	4546      	cmp	r6, r8
3418b126:	eb06 0e05 	add.w	lr, r6, r5
3418b12a:	d30e      	bcc.n	3418b14a <__mdiff+0x106>
3418b12c:	f108 0103 	add.w	r1, r8, #3
3418b130:	3301      	adds	r3, #1
3418b132:	1b09      	subs	r1, r1, r4
3418b134:	f021 0103 	bic.w	r1, r1, #3
3418b138:	4598      	cmp	r8, r3
3418b13a:	bf38      	it	cc
3418b13c:	2100      	movcc	r1, #0
3418b13e:	4401      	add	r1, r0
3418b140:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418b144:	b1a3      	cbz	r3, 3418b170 <__mdiff+0x12c>
3418b146:	6117      	str	r7, [r2, #16]
3418b148:	e796      	b.n	3418b078 <__mdiff+0x34>
3418b14a:	f856 1b04 	ldr.w	r1, [r6], #4
3418b14e:	46e2      	mov	sl, ip
3418b150:	fa1f fc81 	uxth.w	ip, r1
3418b154:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418b158:	4451      	add	r1, sl
3418b15a:	44d4      	add	ip, sl
3418b15c:	b289      	uxth	r1, r1
3418b15e:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418b162:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418b166:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418b16a:	f8ce 1000 	str.w	r1, [lr]
3418b16e:	e7d9      	b.n	3418b124 <__mdiff+0xe0>
3418b170:	3f01      	subs	r7, #1
3418b172:	e7e5      	b.n	3418b140 <__mdiff+0xfc>
3418b174:	34196a50 	.word	0x34196a50
3418b178:	34196a61 	.word	0x34196a61

3418b17c <__d2b>:
3418b17c:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418b180:	460f      	mov	r7, r1
3418b182:	2101      	movs	r1, #1
3418b184:	4616      	mov	r6, r2
3418b186:	ec59 8b10 	vmov	r8, r9, d0
3418b18a:	f7ff fcc3 	bl	3418ab14 <_Balloc>
3418b18e:	4604      	mov	r4, r0
3418b190:	b930      	cbnz	r0, 3418b1a0 <__d2b+0x24>
3418b192:	4602      	mov	r2, r0
3418b194:	4b23      	ldr	r3, [pc, #140]	@ (3418b224 <__d2b+0xa8>)
3418b196:	f240 310f 	movw	r1, #783	@ 0x30f
3418b19a:	4823      	ldr	r0, [pc, #140]	@ (3418b228 <__d2b+0xac>)
3418b19c:	f000 fabc 	bl	3418b718 <__assert_func>
3418b1a0:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418b1a4:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418b1a8:	b10d      	cbz	r5, 3418b1ae <__d2b+0x32>
3418b1aa:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418b1ae:	9301      	str	r3, [sp, #4]
3418b1b0:	f1b8 0300 	subs.w	r3, r8, #0
3418b1b4:	d023      	beq.n	3418b1fe <__d2b+0x82>
3418b1b6:	4668      	mov	r0, sp
3418b1b8:	9300      	str	r3, [sp, #0]
3418b1ba:	f7ff fd72 	bl	3418aca2 <__lo0bits>
3418b1be:	9900      	ldr	r1, [sp, #0]
3418b1c0:	b1d8      	cbz	r0, 3418b1fa <__d2b+0x7e>
3418b1c2:	9a01      	ldr	r2, [sp, #4]
3418b1c4:	f1c0 0320 	rsb	r3, r0, #32
3418b1c8:	fa02 f303 	lsl.w	r3, r2, r3
3418b1cc:	40c2      	lsrs	r2, r0
3418b1ce:	430b      	orrs	r3, r1
3418b1d0:	9201      	str	r2, [sp, #4]
3418b1d2:	6163      	str	r3, [r4, #20]
3418b1d4:	9b01      	ldr	r3, [sp, #4]
3418b1d6:	2b00      	cmp	r3, #0
3418b1d8:	61a3      	str	r3, [r4, #24]
3418b1da:	bf0c      	ite	eq
3418b1dc:	2201      	moveq	r2, #1
3418b1de:	2202      	movne	r2, #2
3418b1e0:	6122      	str	r2, [r4, #16]
3418b1e2:	b1a5      	cbz	r5, 3418b20e <__d2b+0x92>
3418b1e4:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418b1e8:	4405      	add	r5, r0
3418b1ea:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418b1ee:	603d      	str	r5, [r7, #0]
3418b1f0:	6030      	str	r0, [r6, #0]
3418b1f2:	4620      	mov	r0, r4
3418b1f4:	b003      	add	sp, #12
3418b1f6:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418b1fa:	6161      	str	r1, [r4, #20]
3418b1fc:	e7ea      	b.n	3418b1d4 <__d2b+0x58>
3418b1fe:	a801      	add	r0, sp, #4
3418b200:	f7ff fd4f 	bl	3418aca2 <__lo0bits>
3418b204:	9b01      	ldr	r3, [sp, #4]
3418b206:	3020      	adds	r0, #32
3418b208:	2201      	movs	r2, #1
3418b20a:	6163      	str	r3, [r4, #20]
3418b20c:	e7e8      	b.n	3418b1e0 <__d2b+0x64>
3418b20e:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418b212:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418b216:	6038      	str	r0, [r7, #0]
3418b218:	6918      	ldr	r0, [r3, #16]
3418b21a:	f7ff fd23 	bl	3418ac64 <__hi0bits>
3418b21e:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418b222:	e7e5      	b.n	3418b1f0 <__d2b+0x74>
3418b224:	34196a50 	.word	0x34196a50
3418b228:	34196a61 	.word	0x34196a61

3418b22c <__sfputc_r>:
3418b22c:	6893      	ldr	r3, [r2, #8]
3418b22e:	3b01      	subs	r3, #1
3418b230:	2b00      	cmp	r3, #0
3418b232:	b410      	push	{r4}
3418b234:	6093      	str	r3, [r2, #8]
3418b236:	da08      	bge.n	3418b24a <__sfputc_r+0x1e>
3418b238:	6994      	ldr	r4, [r2, #24]
3418b23a:	42a3      	cmp	r3, r4
3418b23c:	db01      	blt.n	3418b242 <__sfputc_r+0x16>
3418b23e:	290a      	cmp	r1, #10
3418b240:	d103      	bne.n	3418b24a <__sfputc_r+0x1e>
3418b242:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b246:	f7fe bc61 	b.w	34189b0c <__swbuf_r>
3418b24a:	6813      	ldr	r3, [r2, #0]
3418b24c:	1c58      	adds	r0, r3, #1
3418b24e:	6010      	str	r0, [r2, #0]
3418b250:	4608      	mov	r0, r1
3418b252:	7019      	strb	r1, [r3, #0]
3418b254:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b258:	4770      	bx	lr

3418b25a <__sfputs_r>:
3418b25a:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b25c:	4606      	mov	r6, r0
3418b25e:	460f      	mov	r7, r1
3418b260:	4614      	mov	r4, r2
3418b262:	18d5      	adds	r5, r2, r3
3418b264:	42ac      	cmp	r4, r5
3418b266:	d101      	bne.n	3418b26c <__sfputs_r+0x12>
3418b268:	2000      	movs	r0, #0
3418b26a:	e007      	b.n	3418b27c <__sfputs_r+0x22>
3418b26c:	463a      	mov	r2, r7
3418b26e:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b272:	4630      	mov	r0, r6
3418b274:	f7ff ffda 	bl	3418b22c <__sfputc_r>
3418b278:	1c43      	adds	r3, r0, #1
3418b27a:	d1f3      	bne.n	3418b264 <__sfputs_r+0xa>
3418b27c:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418b280 <_vfiprintf_r>:
3418b280:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418b284:	460d      	mov	r5, r1
3418b286:	b09c      	sub	sp, #112	@ 0x70
3418b288:	4614      	mov	r4, r2
3418b28a:	461f      	mov	r7, r3
3418b28c:	4606      	mov	r6, r0
3418b28e:	b118      	cbz	r0, 3418b298 <_vfiprintf_r+0x18>
3418b290:	6a03      	ldr	r3, [r0, #32]
3418b292:	b90b      	cbnz	r3, 3418b298 <_vfiprintf_r+0x18>
3418b294:	f7fe fb50 	bl	34189938 <__sinit>
3418b298:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b29a:	07d9      	lsls	r1, r3, #31
3418b29c:	d405      	bmi.n	3418b2aa <_vfiprintf_r+0x2a>
3418b29e:	89ab      	ldrh	r3, [r5, #12]
3418b2a0:	059a      	lsls	r2, r3, #22
3418b2a2:	d402      	bmi.n	3418b2aa <_vfiprintf_r+0x2a>
3418b2a4:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b2a6:	f7fe fd40 	bl	34189d2a <__retarget_lock_acquire_recursive>
3418b2aa:	89ab      	ldrh	r3, [r5, #12]
3418b2ac:	071b      	lsls	r3, r3, #28
3418b2ae:	d501      	bpl.n	3418b2b4 <_vfiprintf_r+0x34>
3418b2b0:	692b      	ldr	r3, [r5, #16]
3418b2b2:	b99b      	cbnz	r3, 3418b2dc <_vfiprintf_r+0x5c>
3418b2b4:	4629      	mov	r1, r5
3418b2b6:	4630      	mov	r0, r6
3418b2b8:	f7fe fc66 	bl	34189b88 <__swsetup_r>
3418b2bc:	b170      	cbz	r0, 3418b2dc <_vfiprintf_r+0x5c>
3418b2be:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b2c0:	07dc      	lsls	r4, r3, #31
3418b2c2:	d504      	bpl.n	3418b2ce <_vfiprintf_r+0x4e>
3418b2c4:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b2c8:	b01c      	add	sp, #112	@ 0x70
3418b2ca:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418b2ce:	89ab      	ldrh	r3, [r5, #12]
3418b2d0:	0598      	lsls	r0, r3, #22
3418b2d2:	d4f7      	bmi.n	3418b2c4 <_vfiprintf_r+0x44>
3418b2d4:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b2d6:	f7fe fd29 	bl	34189d2c <__retarget_lock_release_recursive>
3418b2da:	e7f3      	b.n	3418b2c4 <_vfiprintf_r+0x44>
3418b2dc:	2300      	movs	r3, #0
3418b2de:	9703      	str	r7, [sp, #12]
3418b2e0:	f04f 0801 	mov.w	r8, #1
3418b2e4:	4f6b      	ldr	r7, [pc, #428]	@ (3418b494 <_vfiprintf_r+0x214>)
3418b2e6:	9309      	str	r3, [sp, #36]	@ 0x24
3418b2e8:	2320      	movs	r3, #32
3418b2ea:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418b2ee:	2330      	movs	r3, #48	@ 0x30
3418b2f0:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418b2f4:	4623      	mov	r3, r4
3418b2f6:	4699      	mov	r9, r3
3418b2f8:	f813 2b01 	ldrb.w	r2, [r3], #1
3418b2fc:	b10a      	cbz	r2, 3418b302 <_vfiprintf_r+0x82>
3418b2fe:	2a25      	cmp	r2, #37	@ 0x25
3418b300:	d1f9      	bne.n	3418b2f6 <_vfiprintf_r+0x76>
3418b302:	ebb9 0a04 	subs.w	sl, r9, r4
3418b306:	d00b      	beq.n	3418b320 <_vfiprintf_r+0xa0>
3418b308:	4653      	mov	r3, sl
3418b30a:	4622      	mov	r2, r4
3418b30c:	4629      	mov	r1, r5
3418b30e:	4630      	mov	r0, r6
3418b310:	f7ff ffa3 	bl	3418b25a <__sfputs_r>
3418b314:	3001      	adds	r0, #1
3418b316:	f000 80a4 	beq.w	3418b462 <_vfiprintf_r+0x1e2>
3418b31a:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418b31c:	4452      	add	r2, sl
3418b31e:	9209      	str	r2, [sp, #36]	@ 0x24
3418b320:	f899 3000 	ldrb.w	r3, [r9]
3418b324:	2b00      	cmp	r3, #0
3418b326:	f000 809c 	beq.w	3418b462 <_vfiprintf_r+0x1e2>
3418b32a:	2300      	movs	r3, #0
3418b32c:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418b330:	f109 0901 	add.w	r9, r9, #1
3418b334:	9304      	str	r3, [sp, #16]
3418b336:	9307      	str	r3, [sp, #28]
3418b338:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418b33c:	931a      	str	r3, [sp, #104]	@ 0x68
3418b33e:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418b342:	464c      	mov	r4, r9
3418b344:	2205      	movs	r2, #5
3418b346:	4853      	ldr	r0, [pc, #332]	@ (3418b494 <_vfiprintf_r+0x214>)
3418b348:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b34c:	f7fe fcef 	bl	34189d2e <memchr>
3418b350:	9b04      	ldr	r3, [sp, #16]
3418b352:	b9d0      	cbnz	r0, 3418b38a <_vfiprintf_r+0x10a>
3418b354:	06d9      	lsls	r1, r3, #27
3418b356:	bf44      	itt	mi
3418b358:	2220      	movmi	r2, #32
3418b35a:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b35e:	071a      	lsls	r2, r3, #28
3418b360:	bf44      	itt	mi
3418b362:	222b      	movmi	r2, #43	@ 0x2b
3418b364:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b368:	f899 2000 	ldrb.w	r2, [r9]
3418b36c:	2a2a      	cmp	r2, #42	@ 0x2a
3418b36e:	d013      	beq.n	3418b398 <_vfiprintf_r+0x118>
3418b370:	9a07      	ldr	r2, [sp, #28]
3418b372:	464c      	mov	r4, r9
3418b374:	2000      	movs	r0, #0
3418b376:	f04f 0c0a 	mov.w	ip, #10
3418b37a:	4621      	mov	r1, r4
3418b37c:	f811 3b01 	ldrb.w	r3, [r1], #1
3418b380:	3b30      	subs	r3, #48	@ 0x30
3418b382:	2b09      	cmp	r3, #9
3418b384:	d949      	bls.n	3418b41a <_vfiprintf_r+0x19a>
3418b386:	b968      	cbnz	r0, 3418b3a4 <_vfiprintf_r+0x124>
3418b388:	e013      	b.n	3418b3b2 <_vfiprintf_r+0x132>
3418b38a:	1bc0      	subs	r0, r0, r7
3418b38c:	46a1      	mov	r9, r4
3418b38e:	fa08 f000 	lsl.w	r0, r8, r0
3418b392:	4318      	orrs	r0, r3
3418b394:	9004      	str	r0, [sp, #16]
3418b396:	e7d4      	b.n	3418b342 <_vfiprintf_r+0xc2>
3418b398:	9a03      	ldr	r2, [sp, #12]
3418b39a:	1d11      	adds	r1, r2, #4
3418b39c:	6812      	ldr	r2, [r2, #0]
3418b39e:	2a00      	cmp	r2, #0
3418b3a0:	9103      	str	r1, [sp, #12]
3418b3a2:	db01      	blt.n	3418b3a8 <_vfiprintf_r+0x128>
3418b3a4:	9207      	str	r2, [sp, #28]
3418b3a6:	e004      	b.n	3418b3b2 <_vfiprintf_r+0x132>
3418b3a8:	4252      	negs	r2, r2
3418b3aa:	f043 0302 	orr.w	r3, r3, #2
3418b3ae:	9207      	str	r2, [sp, #28]
3418b3b0:	9304      	str	r3, [sp, #16]
3418b3b2:	7823      	ldrb	r3, [r4, #0]
3418b3b4:	2b2e      	cmp	r3, #46	@ 0x2e
3418b3b6:	d10a      	bne.n	3418b3ce <_vfiprintf_r+0x14e>
3418b3b8:	7863      	ldrb	r3, [r4, #1]
3418b3ba:	2b2a      	cmp	r3, #42	@ 0x2a
3418b3bc:	d132      	bne.n	3418b424 <_vfiprintf_r+0x1a4>
3418b3be:	9b03      	ldr	r3, [sp, #12]
3418b3c0:	3402      	adds	r4, #2
3418b3c2:	1d1a      	adds	r2, r3, #4
3418b3c4:	681b      	ldr	r3, [r3, #0]
3418b3c6:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418b3ca:	9203      	str	r2, [sp, #12]
3418b3cc:	9305      	str	r3, [sp, #20]
3418b3ce:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418b4a4 <_vfiprintf_r+0x224>
3418b3d2:	2203      	movs	r2, #3
3418b3d4:	7821      	ldrb	r1, [r4, #0]
3418b3d6:	4648      	mov	r0, r9
3418b3d8:	f7fe fca9 	bl	34189d2e <memchr>
3418b3dc:	b138      	cbz	r0, 3418b3ee <_vfiprintf_r+0x16e>
3418b3de:	eba0 0009 	sub.w	r0, r0, r9
3418b3e2:	2240      	movs	r2, #64	@ 0x40
3418b3e4:	9b04      	ldr	r3, [sp, #16]
3418b3e6:	3401      	adds	r4, #1
3418b3e8:	4082      	lsls	r2, r0
3418b3ea:	4313      	orrs	r3, r2
3418b3ec:	9304      	str	r3, [sp, #16]
3418b3ee:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b3f2:	2206      	movs	r2, #6
3418b3f4:	4828      	ldr	r0, [pc, #160]	@ (3418b498 <_vfiprintf_r+0x218>)
3418b3f6:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418b3fa:	f7fe fc98 	bl	34189d2e <memchr>
3418b3fe:	2800      	cmp	r0, #0
3418b400:	d03e      	beq.n	3418b480 <_vfiprintf_r+0x200>
3418b402:	4826      	ldr	r0, [pc, #152]	@ (3418b49c <_vfiprintf_r+0x21c>)
3418b404:	bb18      	cbnz	r0, 3418b44e <_vfiprintf_r+0x1ce>
3418b406:	9b03      	ldr	r3, [sp, #12]
3418b408:	3307      	adds	r3, #7
3418b40a:	f023 0307 	bic.w	r3, r3, #7
3418b40e:	3308      	adds	r3, #8
3418b410:	9303      	str	r3, [sp, #12]
3418b412:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b414:	4403      	add	r3, r0
3418b416:	9309      	str	r3, [sp, #36]	@ 0x24
3418b418:	e76c      	b.n	3418b2f4 <_vfiprintf_r+0x74>
3418b41a:	fb0c 3202 	mla	r2, ip, r2, r3
3418b41e:	460c      	mov	r4, r1
3418b420:	2001      	movs	r0, #1
3418b422:	e7aa      	b.n	3418b37a <_vfiprintf_r+0xfa>
3418b424:	2300      	movs	r3, #0
3418b426:	3401      	adds	r4, #1
3418b428:	f04f 0c0a 	mov.w	ip, #10
3418b42c:	4619      	mov	r1, r3
3418b42e:	9305      	str	r3, [sp, #20]
3418b430:	4620      	mov	r0, r4
3418b432:	f810 2b01 	ldrb.w	r2, [r0], #1
3418b436:	3a30      	subs	r2, #48	@ 0x30
3418b438:	2a09      	cmp	r2, #9
3418b43a:	d903      	bls.n	3418b444 <_vfiprintf_r+0x1c4>
3418b43c:	2b00      	cmp	r3, #0
3418b43e:	d0c6      	beq.n	3418b3ce <_vfiprintf_r+0x14e>
3418b440:	9105      	str	r1, [sp, #20]
3418b442:	e7c4      	b.n	3418b3ce <_vfiprintf_r+0x14e>
3418b444:	fb0c 2101 	mla	r1, ip, r1, r2
3418b448:	4604      	mov	r4, r0
3418b44a:	2301      	movs	r3, #1
3418b44c:	e7f0      	b.n	3418b430 <_vfiprintf_r+0x1b0>
3418b44e:	ab03      	add	r3, sp, #12
3418b450:	462a      	mov	r2, r5
3418b452:	a904      	add	r1, sp, #16
3418b454:	4630      	mov	r0, r6
3418b456:	9300      	str	r3, [sp, #0]
3418b458:	4b11      	ldr	r3, [pc, #68]	@ (3418b4a0 <_vfiprintf_r+0x220>)
3418b45a:	f7fd fe2d 	bl	341890b8 <_printf_float>
3418b45e:	1c43      	adds	r3, r0, #1
3418b460:	d1d7      	bne.n	3418b412 <_vfiprintf_r+0x192>
3418b462:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b464:	07d9      	lsls	r1, r3, #31
3418b466:	d405      	bmi.n	3418b474 <_vfiprintf_r+0x1f4>
3418b468:	89ab      	ldrh	r3, [r5, #12]
3418b46a:	059a      	lsls	r2, r3, #22
3418b46c:	d402      	bmi.n	3418b474 <_vfiprintf_r+0x1f4>
3418b46e:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b470:	f7fe fc5c 	bl	34189d2c <__retarget_lock_release_recursive>
3418b474:	89ab      	ldrh	r3, [r5, #12]
3418b476:	065b      	lsls	r3, r3, #25
3418b478:	f53f af24 	bmi.w	3418b2c4 <_vfiprintf_r+0x44>
3418b47c:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418b47e:	e723      	b.n	3418b2c8 <_vfiprintf_r+0x48>
3418b480:	ab03      	add	r3, sp, #12
3418b482:	462a      	mov	r2, r5
3418b484:	a904      	add	r1, sp, #16
3418b486:	4630      	mov	r0, r6
3418b488:	9300      	str	r3, [sp, #0]
3418b48a:	4b05      	ldr	r3, [pc, #20]	@ (3418b4a0 <_vfiprintf_r+0x220>)
3418b48c:	f7fe f8a0 	bl	341895d0 <_printf_i>
3418b490:	e7e5      	b.n	3418b45e <_vfiprintf_r+0x1de>
3418b492:	bf00      	nop
3418b494:	34196aba 	.word	0x34196aba
3418b498:	34196ac4 	.word	0x34196ac4
3418b49c:	341890b9 	.word	0x341890b9
3418b4a0:	3418b25b 	.word	0x3418b25b
3418b4a4:	34196ac0 	.word	0x34196ac0

3418b4a8 <__sflush_r>:
3418b4a8:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418b4ac:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b4b0:	0716      	lsls	r6, r2, #28
3418b4b2:	4605      	mov	r5, r0
3418b4b4:	460c      	mov	r4, r1
3418b4b6:	d451      	bmi.n	3418b55c <__sflush_r+0xb4>
3418b4b8:	684b      	ldr	r3, [r1, #4]
3418b4ba:	2b00      	cmp	r3, #0
3418b4bc:	dc02      	bgt.n	3418b4c4 <__sflush_r+0x1c>
3418b4be:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418b4c0:	2b00      	cmp	r3, #0
3418b4c2:	dd49      	ble.n	3418b558 <__sflush_r+0xb0>
3418b4c4:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b4c6:	2e00      	cmp	r6, #0
3418b4c8:	d046      	beq.n	3418b558 <__sflush_r+0xb0>
3418b4ca:	2300      	movs	r3, #0
3418b4cc:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418b4d0:	682f      	ldr	r7, [r5, #0]
3418b4d2:	602b      	str	r3, [r5, #0]
3418b4d4:	d031      	beq.n	3418b53a <__sflush_r+0x92>
3418b4d6:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418b4d8:	89a3      	ldrh	r3, [r4, #12]
3418b4da:	0759      	lsls	r1, r3, #29
3418b4dc:	d505      	bpl.n	3418b4ea <__sflush_r+0x42>
3418b4de:	6863      	ldr	r3, [r4, #4]
3418b4e0:	1ad2      	subs	r2, r2, r3
3418b4e2:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418b4e4:	b10b      	cbz	r3, 3418b4ea <__sflush_r+0x42>
3418b4e6:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418b4e8:	1ad2      	subs	r2, r2, r3
3418b4ea:	2300      	movs	r3, #0
3418b4ec:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b4ee:	6a21      	ldr	r1, [r4, #32]
3418b4f0:	4628      	mov	r0, r5
3418b4f2:	47b0      	blx	r6
3418b4f4:	1c42      	adds	r2, r0, #1
3418b4f6:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b4fa:	d106      	bne.n	3418b50a <__sflush_r+0x62>
3418b4fc:	6829      	ldr	r1, [r5, #0]
3418b4fe:	291d      	cmp	r1, #29
3418b500:	d845      	bhi.n	3418b58e <__sflush_r+0xe6>
3418b502:	4a28      	ldr	r2, [pc, #160]	@ (3418b5a4 <__sflush_r+0xfc>)
3418b504:	40ca      	lsrs	r2, r1
3418b506:	07d6      	lsls	r6, r2, #31
3418b508:	d541      	bpl.n	3418b58e <__sflush_r+0xe6>
3418b50a:	2200      	movs	r2, #0
3418b50c:	04d9      	lsls	r1, r3, #19
3418b50e:	6062      	str	r2, [r4, #4]
3418b510:	6922      	ldr	r2, [r4, #16]
3418b512:	6022      	str	r2, [r4, #0]
3418b514:	d504      	bpl.n	3418b520 <__sflush_r+0x78>
3418b516:	1c42      	adds	r2, r0, #1
3418b518:	d101      	bne.n	3418b51e <__sflush_r+0x76>
3418b51a:	682b      	ldr	r3, [r5, #0]
3418b51c:	b903      	cbnz	r3, 3418b520 <__sflush_r+0x78>
3418b51e:	6560      	str	r0, [r4, #84]	@ 0x54
3418b520:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418b522:	602f      	str	r7, [r5, #0]
3418b524:	b1c1      	cbz	r1, 3418b558 <__sflush_r+0xb0>
3418b526:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418b52a:	4299      	cmp	r1, r3
3418b52c:	d002      	beq.n	3418b534 <__sflush_r+0x8c>
3418b52e:	4628      	mov	r0, r5
3418b530:	f7ff f9f0 	bl	3418a914 <_free_r>
3418b534:	2300      	movs	r3, #0
3418b536:	6363      	str	r3, [r4, #52]	@ 0x34
3418b538:	e00e      	b.n	3418b558 <__sflush_r+0xb0>
3418b53a:	2301      	movs	r3, #1
3418b53c:	6a21      	ldr	r1, [r4, #32]
3418b53e:	4628      	mov	r0, r5
3418b540:	47b0      	blx	r6
3418b542:	4602      	mov	r2, r0
3418b544:	1c50      	adds	r0, r2, #1
3418b546:	d1c7      	bne.n	3418b4d8 <__sflush_r+0x30>
3418b548:	682b      	ldr	r3, [r5, #0]
3418b54a:	2b00      	cmp	r3, #0
3418b54c:	d0c4      	beq.n	3418b4d8 <__sflush_r+0x30>
3418b54e:	2b1d      	cmp	r3, #29
3418b550:	d001      	beq.n	3418b556 <__sflush_r+0xae>
3418b552:	2b16      	cmp	r3, #22
3418b554:	d119      	bne.n	3418b58a <__sflush_r+0xe2>
3418b556:	602f      	str	r7, [r5, #0]
3418b558:	2000      	movs	r0, #0
3418b55a:	e01d      	b.n	3418b598 <__sflush_r+0xf0>
3418b55c:	690f      	ldr	r7, [r1, #16]
3418b55e:	2f00      	cmp	r7, #0
3418b560:	d0fa      	beq.n	3418b558 <__sflush_r+0xb0>
3418b562:	0793      	lsls	r3, r2, #30
3418b564:	680e      	ldr	r6, [r1, #0]
3418b566:	600f      	str	r7, [r1, #0]
3418b568:	bf0c      	ite	eq
3418b56a:	694b      	ldreq	r3, [r1, #20]
3418b56c:	2300      	movne	r3, #0
3418b56e:	eba6 0807 	sub.w	r8, r6, r7
3418b572:	608b      	str	r3, [r1, #8]
3418b574:	f1b8 0f00 	cmp.w	r8, #0
3418b578:	ddee      	ble.n	3418b558 <__sflush_r+0xb0>
3418b57a:	4643      	mov	r3, r8
3418b57c:	463a      	mov	r2, r7
3418b57e:	6a21      	ldr	r1, [r4, #32]
3418b580:	4628      	mov	r0, r5
3418b582:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418b584:	47b0      	blx	r6
3418b586:	2800      	cmp	r0, #0
3418b588:	dc08      	bgt.n	3418b59c <__sflush_r+0xf4>
3418b58a:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b58e:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418b592:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b596:	81a3      	strh	r3, [r4, #12]
3418b598:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b59c:	4407      	add	r7, r0
3418b59e:	eba8 0800 	sub.w	r8, r8, r0
3418b5a2:	e7e7      	b.n	3418b574 <__sflush_r+0xcc>
3418b5a4:	20400001 	.word	0x20400001

3418b5a8 <_fflush_r>:
3418b5a8:	b538      	push	{r3, r4, r5, lr}
3418b5aa:	690b      	ldr	r3, [r1, #16]
3418b5ac:	4605      	mov	r5, r0
3418b5ae:	460c      	mov	r4, r1
3418b5b0:	b913      	cbnz	r3, 3418b5b8 <_fflush_r+0x10>
3418b5b2:	2500      	movs	r5, #0
3418b5b4:	4628      	mov	r0, r5
3418b5b6:	bd38      	pop	{r3, r4, r5, pc}
3418b5b8:	b118      	cbz	r0, 3418b5c2 <_fflush_r+0x1a>
3418b5ba:	6a03      	ldr	r3, [r0, #32]
3418b5bc:	b90b      	cbnz	r3, 3418b5c2 <_fflush_r+0x1a>
3418b5be:	f7fe f9bb 	bl	34189938 <__sinit>
3418b5c2:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b5c6:	2b00      	cmp	r3, #0
3418b5c8:	d0f3      	beq.n	3418b5b2 <_fflush_r+0xa>
3418b5ca:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418b5cc:	07d0      	lsls	r0, r2, #31
3418b5ce:	d404      	bmi.n	3418b5da <_fflush_r+0x32>
3418b5d0:	0599      	lsls	r1, r3, #22
3418b5d2:	d402      	bmi.n	3418b5da <_fflush_r+0x32>
3418b5d4:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b5d6:	f7fe fba8 	bl	34189d2a <__retarget_lock_acquire_recursive>
3418b5da:	4628      	mov	r0, r5
3418b5dc:	4621      	mov	r1, r4
3418b5de:	f7ff ff63 	bl	3418b4a8 <__sflush_r>
3418b5e2:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418b5e4:	4605      	mov	r5, r0
3418b5e6:	07da      	lsls	r2, r3, #31
3418b5e8:	d4e4      	bmi.n	3418b5b4 <_fflush_r+0xc>
3418b5ea:	89a3      	ldrh	r3, [r4, #12]
3418b5ec:	059b      	lsls	r3, r3, #22
3418b5ee:	d4e1      	bmi.n	3418b5b4 <_fflush_r+0xc>
3418b5f0:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b5f2:	f7fe fb9b 	bl	34189d2c <__retarget_lock_release_recursive>
3418b5f6:	e7dd      	b.n	3418b5b4 <_fflush_r+0xc>

3418b5f8 <__swhatbuf_r>:
3418b5f8:	b570      	push	{r4, r5, r6, lr}
3418b5fa:	460c      	mov	r4, r1
3418b5fc:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418b600:	b096      	sub	sp, #88	@ 0x58
3418b602:	4615      	mov	r5, r2
3418b604:	2900      	cmp	r1, #0
3418b606:	461e      	mov	r6, r3
3418b608:	da0a      	bge.n	3418b620 <__swhatbuf_r+0x28>
3418b60a:	89a1      	ldrh	r1, [r4, #12]
3418b60c:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418b610:	d113      	bne.n	3418b63a <__swhatbuf_r+0x42>
3418b612:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418b616:	2000      	movs	r0, #0
3418b618:	6031      	str	r1, [r6, #0]
3418b61a:	602a      	str	r2, [r5, #0]
3418b61c:	b016      	add	sp, #88	@ 0x58
3418b61e:	bd70      	pop	{r4, r5, r6, pc}
3418b620:	466a      	mov	r2, sp
3418b622:	f000 f847 	bl	3418b6b4 <_fstat_r>
3418b626:	2800      	cmp	r0, #0
3418b628:	dbef      	blt.n	3418b60a <__swhatbuf_r+0x12>
3418b62a:	9901      	ldr	r1, [sp, #4]
3418b62c:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418b630:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418b634:	4259      	negs	r1, r3
3418b636:	4159      	adcs	r1, r3
3418b638:	e7eb      	b.n	3418b612 <__swhatbuf_r+0x1a>
3418b63a:	2100      	movs	r1, #0
3418b63c:	2240      	movs	r2, #64	@ 0x40
3418b63e:	e7ea      	b.n	3418b616 <__swhatbuf_r+0x1e>

3418b640 <__smakebuf_r>:
3418b640:	898b      	ldrh	r3, [r1, #12]
3418b642:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418b644:	079e      	lsls	r6, r3, #30
3418b646:	4605      	mov	r5, r0
3418b648:	460c      	mov	r4, r1
3418b64a:	d507      	bpl.n	3418b65c <__smakebuf_r+0x1c>
3418b64c:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418b650:	6023      	str	r3, [r4, #0]
3418b652:	6123      	str	r3, [r4, #16]
3418b654:	2301      	movs	r3, #1
3418b656:	6163      	str	r3, [r4, #20]
3418b658:	b002      	add	sp, #8
3418b65a:	bd70      	pop	{r4, r5, r6, pc}
3418b65c:	ab01      	add	r3, sp, #4
3418b65e:	466a      	mov	r2, sp
3418b660:	f7ff ffca 	bl	3418b5f8 <__swhatbuf_r>
3418b664:	9e00      	ldr	r6, [sp, #0]
3418b666:	4628      	mov	r0, r5
3418b668:	4631      	mov	r1, r6
3418b66a:	f7ff f9c7 	bl	3418a9fc <_malloc_r>
3418b66e:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b672:	b938      	cbnz	r0, 3418b684 <__smakebuf_r+0x44>
3418b674:	059a      	lsls	r2, r3, #22
3418b676:	d4ef      	bmi.n	3418b658 <__smakebuf_r+0x18>
3418b678:	f023 0303 	bic.w	r3, r3, #3
3418b67c:	f043 0302 	orr.w	r3, r3, #2
3418b680:	81a3      	strh	r3, [r4, #12]
3418b682:	e7e3      	b.n	3418b64c <__smakebuf_r+0xc>
3418b684:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418b688:	6020      	str	r0, [r4, #0]
3418b68a:	81a3      	strh	r3, [r4, #12]
3418b68c:	9b01      	ldr	r3, [sp, #4]
3418b68e:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418b692:	2b00      	cmp	r3, #0
3418b694:	d0e0      	beq.n	3418b658 <__smakebuf_r+0x18>
3418b696:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418b69a:	4628      	mov	r0, r5
3418b69c:	f000 f81c 	bl	3418b6d8 <_isatty_r>
3418b6a0:	2800      	cmp	r0, #0
3418b6a2:	d0d9      	beq.n	3418b658 <__smakebuf_r+0x18>
3418b6a4:	89a3      	ldrh	r3, [r4, #12]
3418b6a6:	f023 0303 	bic.w	r3, r3, #3
3418b6aa:	f043 0301 	orr.w	r3, r3, #1
3418b6ae:	81a3      	strh	r3, [r4, #12]
3418b6b0:	e7d2      	b.n	3418b658 <__smakebuf_r+0x18>
	...

3418b6b4 <_fstat_r>:
3418b6b4:	b538      	push	{r3, r4, r5, lr}
3418b6b6:	2300      	movs	r3, #0
3418b6b8:	4d06      	ldr	r5, [pc, #24]	@ (3418b6d4 <_fstat_r+0x20>)
3418b6ba:	4604      	mov	r4, r0
3418b6bc:	4608      	mov	r0, r1
3418b6be:	4611      	mov	r1, r2
3418b6c0:	602b      	str	r3, [r5, #0]
3418b6c2:	f7fc fc8f 	bl	34187fe4 <_fstat>
3418b6c6:	1c43      	adds	r3, r0, #1
3418b6c8:	d102      	bne.n	3418b6d0 <_fstat_r+0x1c>
3418b6ca:	682b      	ldr	r3, [r5, #0]
3418b6cc:	b103      	cbz	r3, 3418b6d0 <_fstat_r+0x1c>
3418b6ce:	6023      	str	r3, [r4, #0]
3418b6d0:	bd38      	pop	{r3, r4, r5, pc}
3418b6d2:	bf00      	nop
3418b6d4:	341d6464 	.word	0x341d6464

3418b6d8 <_isatty_r>:
3418b6d8:	b538      	push	{r3, r4, r5, lr}
3418b6da:	2300      	movs	r3, #0
3418b6dc:	4d05      	ldr	r5, [pc, #20]	@ (3418b6f4 <_isatty_r+0x1c>)
3418b6de:	4604      	mov	r4, r0
3418b6e0:	4608      	mov	r0, r1
3418b6e2:	602b      	str	r3, [r5, #0]
3418b6e4:	f7fc fc84 	bl	34187ff0 <_isatty>
3418b6e8:	1c43      	adds	r3, r0, #1
3418b6ea:	d102      	bne.n	3418b6f2 <_isatty_r+0x1a>
3418b6ec:	682b      	ldr	r3, [r5, #0]
3418b6ee:	b103      	cbz	r3, 3418b6f2 <_isatty_r+0x1a>
3418b6f0:	6023      	str	r3, [r4, #0]
3418b6f2:	bd38      	pop	{r3, r4, r5, pc}
3418b6f4:	341d6464 	.word	0x341d6464

3418b6f8 <_sbrk_r>:
3418b6f8:	b538      	push	{r3, r4, r5, lr}
3418b6fa:	2300      	movs	r3, #0
3418b6fc:	4d05      	ldr	r5, [pc, #20]	@ (3418b714 <_sbrk_r+0x1c>)
3418b6fe:	4604      	mov	r4, r0
3418b700:	4608      	mov	r0, r1
3418b702:	602b      	str	r3, [r5, #0]
3418b704:	f7fc fc78 	bl	34187ff8 <_sbrk>
3418b708:	1c43      	adds	r3, r0, #1
3418b70a:	d102      	bne.n	3418b712 <_sbrk_r+0x1a>
3418b70c:	682b      	ldr	r3, [r5, #0]
3418b70e:	b103      	cbz	r3, 3418b712 <_sbrk_r+0x1a>
3418b710:	6023      	str	r3, [r4, #0]
3418b712:	bd38      	pop	{r3, r4, r5, pc}
3418b714:	341d6464 	.word	0x341d6464

3418b718 <__assert_func>:
3418b718:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418b71a:	4614      	mov	r4, r2
3418b71c:	461a      	mov	r2, r3
3418b71e:	4b09      	ldr	r3, [pc, #36]	@ (3418b744 <__assert_func+0x2c>)
3418b720:	4605      	mov	r5, r0
3418b722:	681b      	ldr	r3, [r3, #0]
3418b724:	68d8      	ldr	r0, [r3, #12]
3418b726:	b14c      	cbz	r4, 3418b73c <__assert_func+0x24>
3418b728:	4b07      	ldr	r3, [pc, #28]	@ (3418b748 <__assert_func+0x30>)
3418b72a:	9100      	str	r1, [sp, #0]
3418b72c:	4907      	ldr	r1, [pc, #28]	@ (3418b74c <__assert_func+0x34>)
3418b72e:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418b732:	462b      	mov	r3, r5
3418b734:	f000 f842 	bl	3418b7bc <fiprintf>
3418b738:	f000 f852 	bl	3418b7e0 <abort>
3418b73c:	4b04      	ldr	r3, [pc, #16]	@ (3418b750 <__assert_func+0x38>)
3418b73e:	461c      	mov	r4, r3
3418b740:	e7f3      	b.n	3418b72a <__assert_func+0x12>
3418b742:	bf00      	nop
3418b744:	341c0018 	.word	0x341c0018
3418b748:	34196ad5 	.word	0x34196ad5
3418b74c:	34196ae2 	.word	0x34196ae2
3418b750:	34196b10 	.word	0x34196b10

3418b754 <_calloc_r>:
3418b754:	b570      	push	{r4, r5, r6, lr}
3418b756:	fba1 5402 	umull	r5, r4, r1, r2
3418b75a:	b934      	cbnz	r4, 3418b76a <_calloc_r+0x16>
3418b75c:	4629      	mov	r1, r5
3418b75e:	f7ff f94d 	bl	3418a9fc <_malloc_r>
3418b762:	4606      	mov	r6, r0
3418b764:	b928      	cbnz	r0, 3418b772 <_calloc_r+0x1e>
3418b766:	4630      	mov	r0, r6
3418b768:	bd70      	pop	{r4, r5, r6, pc}
3418b76a:	220c      	movs	r2, #12
3418b76c:	2600      	movs	r6, #0
3418b76e:	6002      	str	r2, [r0, #0]
3418b770:	e7f9      	b.n	3418b766 <_calloc_r+0x12>
3418b772:	462a      	mov	r2, r5
3418b774:	4621      	mov	r1, r4
3418b776:	f7fe fa5b 	bl	34189c30 <memset>
3418b77a:	e7f4      	b.n	3418b766 <_calloc_r+0x12>

3418b77c <__ascii_mbtowc>:
3418b77c:	b082      	sub	sp, #8
3418b77e:	b901      	cbnz	r1, 3418b782 <__ascii_mbtowc+0x6>
3418b780:	a901      	add	r1, sp, #4
3418b782:	b142      	cbz	r2, 3418b796 <__ascii_mbtowc+0x1a>
3418b784:	b14b      	cbz	r3, 3418b79a <__ascii_mbtowc+0x1e>
3418b786:	7813      	ldrb	r3, [r2, #0]
3418b788:	600b      	str	r3, [r1, #0]
3418b78a:	7812      	ldrb	r2, [r2, #0]
3418b78c:	1e10      	subs	r0, r2, #0
3418b78e:	bf18      	it	ne
3418b790:	2001      	movne	r0, #1
3418b792:	b002      	add	sp, #8
3418b794:	4770      	bx	lr
3418b796:	4610      	mov	r0, r2
3418b798:	e7fb      	b.n	3418b792 <__ascii_mbtowc+0x16>
3418b79a:	f06f 0001 	mvn.w	r0, #1
3418b79e:	e7f8      	b.n	3418b792 <__ascii_mbtowc+0x16>

3418b7a0 <__ascii_wctomb>:
3418b7a0:	4603      	mov	r3, r0
3418b7a2:	4608      	mov	r0, r1
3418b7a4:	b141      	cbz	r1, 3418b7b8 <__ascii_wctomb+0x18>
3418b7a6:	2aff      	cmp	r2, #255	@ 0xff
3418b7a8:	d904      	bls.n	3418b7b4 <__ascii_wctomb+0x14>
3418b7aa:	228a      	movs	r2, #138	@ 0x8a
3418b7ac:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b7b0:	601a      	str	r2, [r3, #0]
3418b7b2:	4770      	bx	lr
3418b7b4:	2001      	movs	r0, #1
3418b7b6:	700a      	strb	r2, [r1, #0]
3418b7b8:	4770      	bx	lr
	...

3418b7bc <fiprintf>:
3418b7bc:	b40e      	push	{r1, r2, r3}
3418b7be:	b503      	push	{r0, r1, lr}
3418b7c0:	ab03      	add	r3, sp, #12
3418b7c2:	4601      	mov	r1, r0
3418b7c4:	4805      	ldr	r0, [pc, #20]	@ (3418b7dc <fiprintf+0x20>)
3418b7c6:	f853 2b04 	ldr.w	r2, [r3], #4
3418b7ca:	6800      	ldr	r0, [r0, #0]
3418b7cc:	9301      	str	r3, [sp, #4]
3418b7ce:	f7ff fd57 	bl	3418b280 <_vfiprintf_r>
3418b7d2:	b002      	add	sp, #8
3418b7d4:	f85d eb04 	ldr.w	lr, [sp], #4
3418b7d8:	b003      	add	sp, #12
3418b7da:	4770      	bx	lr
3418b7dc:	341c0018 	.word	0x341c0018

3418b7e0 <abort>:
3418b7e0:	2006      	movs	r0, #6
3418b7e2:	b508      	push	{r3, lr}
3418b7e4:	f000 f82c 	bl	3418b840 <raise>
3418b7e8:	2001      	movs	r0, #1
3418b7ea:	f7fc fbd5 	bl	34187f98 <_exit>

3418b7ee <_raise_r>:
3418b7ee:	291f      	cmp	r1, #31
3418b7f0:	b538      	push	{r3, r4, r5, lr}
3418b7f2:	4605      	mov	r5, r0
3418b7f4:	460c      	mov	r4, r1
3418b7f6:	d904      	bls.n	3418b802 <_raise_r+0x14>
3418b7f8:	2316      	movs	r3, #22
3418b7fa:	6003      	str	r3, [r0, #0]
3418b7fc:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b800:	bd38      	pop	{r3, r4, r5, pc}
3418b802:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418b804:	b112      	cbz	r2, 3418b80c <_raise_r+0x1e>
3418b806:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418b80a:	b94b      	cbnz	r3, 3418b820 <_raise_r+0x32>
3418b80c:	4628      	mov	r0, r5
3418b80e:	f000 f831 	bl	3418b874 <_getpid_r>
3418b812:	4622      	mov	r2, r4
3418b814:	4601      	mov	r1, r0
3418b816:	4628      	mov	r0, r5
3418b818:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418b81c:	f000 b818 	b.w	3418b850 <_kill_r>
3418b820:	2b01      	cmp	r3, #1
3418b822:	d00a      	beq.n	3418b83a <_raise_r+0x4c>
3418b824:	1c59      	adds	r1, r3, #1
3418b826:	d103      	bne.n	3418b830 <_raise_r+0x42>
3418b828:	2316      	movs	r3, #22
3418b82a:	6003      	str	r3, [r0, #0]
3418b82c:	2001      	movs	r0, #1
3418b82e:	e7e7      	b.n	3418b800 <_raise_r+0x12>
3418b830:	2100      	movs	r1, #0
3418b832:	4620      	mov	r0, r4
3418b834:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418b838:	4798      	blx	r3
3418b83a:	2000      	movs	r0, #0
3418b83c:	e7e0      	b.n	3418b800 <_raise_r+0x12>
	...

3418b840 <raise>:
3418b840:	4b02      	ldr	r3, [pc, #8]	@ (3418b84c <raise+0xc>)
3418b842:	4601      	mov	r1, r0
3418b844:	6818      	ldr	r0, [r3, #0]
3418b846:	f7ff bfd2 	b.w	3418b7ee <_raise_r>
3418b84a:	bf00      	nop
3418b84c:	341c0018 	.word	0x341c0018

3418b850 <_kill_r>:
3418b850:	b538      	push	{r3, r4, r5, lr}
3418b852:	2300      	movs	r3, #0
3418b854:	4d06      	ldr	r5, [pc, #24]	@ (3418b870 <_kill_r+0x20>)
3418b856:	4604      	mov	r4, r0
3418b858:	4608      	mov	r0, r1
3418b85a:	4611      	mov	r1, r2
3418b85c:	602b      	str	r3, [r5, #0]
3418b85e:	f7fc fb91 	bl	34187f84 <_kill>
3418b862:	1c43      	adds	r3, r0, #1
3418b864:	d102      	bne.n	3418b86c <_kill_r+0x1c>
3418b866:	682b      	ldr	r3, [r5, #0]
3418b868:	b103      	cbz	r3, 3418b86c <_kill_r+0x1c>
3418b86a:	6023      	str	r3, [r4, #0]
3418b86c:	bd38      	pop	{r3, r4, r5, pc}
3418b86e:	bf00      	nop
3418b870:	341d6464 	.word	0x341d6464

3418b874 <_getpid_r>:
3418b874:	f7fc bb84 	b.w	34187f80 <_getpid>

3418b878 <_init>:
3418b878:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b87a:	bf00      	nop
3418b87c:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418b87e:	bc08      	pop	{r3}
3418b880:	469e      	mov	lr, r3
3418b882:	4770      	bx	lr

3418b884 <_fini>:
3418b884:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b886:	bf00      	nop
3418b888:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418b88a:	bc08      	pop	{r3}
3418b88c:	469e      	mov	lr, r3
3418b88e:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

34196f00 <SECURE_SystemCoreClockUpdate>:
34196f00:	e97f e97f 	sg
34196f04:	f7f1 ba48 	b.w	34188398 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
