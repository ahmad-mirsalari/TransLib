
build_board/CONV.elf:     file format elf32-littlearm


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
34180768:	341c0bd0 	.word	0x341c0bd0
3418076c:	00000000 	.word	0x00000000
34180770:	3418b9f0 	.word	0x3418b9f0

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341c0bd4 	.word	0x341c0bd4
3418078c:	3418b9f0 	.word	0x3418b9f0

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
34180b58:	f008 ffe0 	bl	34189b1c <iprintf>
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
34180c78:	f008 ff50 	bl	34189b1c <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f008 ff42 	bl	34189b1c <iprintf>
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
34180dd4:	f008 fea2 	bl	34189b1c <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f008 fe9b 	bl	34189b1c <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f008 fe8e 	bl	34189b1c <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f008 fe84 	bl	34189b1c <iprintf>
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
34180e48:	3418ba18 	.word	0x3418ba18
34180e4c:	3418ba20 	.word	0x3418ba20
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418ba7c 	.word	0x3418ba7c
34180e5c:	3418ba98 	.word	0x3418ba98
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341c0bf0 	.word	0x341c0bf0
34180e68:	3418ba90 	.word	0x3418ba90
34180e6c:	3418bb4c 	.word	0x3418bb4c
34180e70:	3418bb88 	.word	0x3418bb88
34180e74:	3418bb40 	.word	0x3418bb40

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f006 fc46 	bl	34187718 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341c47f0 	.word	0x341c47f0

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f007 f88e 	bl	34187fbc <BSP_LED_On>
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
34180eb2:	f008 ff79 	bl	34189da8 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f008 ff74 	bl	34189da8 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f000 feb7 	bl	34181c34 <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f000 fecd 	bl	34181c68 <HAL_PWREx_ControlVoltageScaling>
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
34180eea:	f001 f81b 	bl	34181f24 <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f001 fee8 	bl	34182cc8 <HAL_RCC_GetClockConfig>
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
34180f2a:	f000 fffb 	bl	34181f24 <HAL_RCC_OscConfig>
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
34180f5e:	f001 fce9 	bl	34182934 <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f001 fcdd 	bl	34182934 <HAL_RCC_ClockConfig>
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
3418106c:	f000 fb58 	bl	34181720 <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f006 ff6f 	bl	34187f58 <BSP_LED_Init>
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
3418109c:	f000 fdc4 	bl	34181c28 <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f000 fbbf 	bl	34181834 <HAL_GPIO_Init>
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
341810de:	f006 fd33 	bl	34187b48 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f006 feae 	bl	34187e48 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f006 feed 	bl	34187ed0 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f006 fe87 	bl	34187e0c <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f008 fd73 	bl	34189bec <puts>
34181106:	f001 fbc5 	bl	34182894 <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f008 fd05 	bl	34189b1c <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f008 fd68 	bl	34189bec <puts>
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
34181164:	341c47f0 	.word	0x341c47f0
34181168:	52001000 	.word	0x52001000
3418116c:	3418baa8 	.word	0x3418baa8
34181170:	3418bab4 	.word	0x3418bab4
34181174:	3418bacc 	.word	0x3418bacc

34181178 <prepare>:
34181178:	b538      	push	{r3, r4, r5, lr}
3418117a:	4c08      	ldr	r4, [pc, #32]	@ (3418119c <prepare+0x24>)
3418117c:	4d08      	ldr	r5, [pc, #32]	@ (341811a0 <prepare+0x28>)
3418117e:	f44f 7248 	mov.w	r2, #800	@ 0x320
34181182:	4908      	ldr	r1, [pc, #32]	@ (341811a4 <prepare+0x2c>)
34181184:	4808      	ldr	r0, [pc, #32]	@ (341811a8 <prepare+0x30>)
34181186:	f008 fe9c 	bl	34189ec2 <memcpy>
3418118a:	cd0f      	ldmia	r5!, {r0, r1, r2, r3}
3418118c:	c40f      	stmia	r4!, {r0, r1, r2, r3}
3418118e:	cd0f      	ldmia	r5!, {r0, r1, r2, r3}
34181190:	c40f      	stmia	r4!, {r0, r1, r2, r3}
34181192:	cd0f      	ldmia	r5!, {r0, r1, r2, r3}
34181194:	682d      	ldr	r5, [r5, #0]
34181196:	c40f      	stmia	r4!, {r0, r1, r2, r3}
34181198:	8025      	strh	r5, [r4, #0]
3418119a:	bd38      	pop	{r3, r4, r5, pc}
3418119c:	341c5710 	.word	0x341c5710
341811a0:	341c0000 	.word	0x341c0000
341811a4:	341c0034 	.word	0x341c0034
341811a8:	341c5750 	.word	0x341c5750

341811ac <out>:
341811ac:	4b03      	ldr	r3, [pc, #12]	@ (341811bc <out+0x10>)
341811ae:	eb03 0340 	add.w	r3, r3, r0, lsl #1
341811b2:	ed93 0900 	vldr.16	s0, [r3]
341811b6:	eeb2 0a40 	vcvtb.f32.f16	s0, s0
341811ba:	4770      	bx	lr
341811bc:	341c5510 	.word	0x341c5510

341811c0 <run_cmsis>:
341811c0:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
341811c4:	f8df 8080 	ldr.w	r8, [pc, #128]	@ 34181248 <run_cmsis+0x88>
341811c8:	4f1a      	ldr	r7, [pc, #104]	@ (34181234 <run_cmsis+0x74>)
341811ca:	46c1      	mov	r9, r8
341811cc:	b086      	sub	sp, #24
341811ce:	f507 7a48 	add.w	sl, r7, #800	@ 0x320
341811d2:	464e      	mov	r6, r9
341811d4:	463d      	mov	r5, r7
341811d6:	2400      	movs	r4, #0
341811d8:	4631      	mov	r1, r6
341811da:	4628      	mov	r0, r5
341811dc:	2210      	movs	r2, #16
341811de:	3401      	adds	r4, #1
341811e0:	f007 ff6e 	bl	341890c0 <arm_copy_f16>
341811e4:	2c05      	cmp	r4, #5
341811e6:	f105 0502 	add.w	r5, r5, #2
341811ea:	f106 0620 	add.w	r6, r6, #32
341811ee:	d1f3      	bne.n	341811d8 <run_cmsis+0x18>
341811f0:	3728      	adds	r7, #40	@ 0x28
341811f2:	4557      	cmp	r7, sl
341811f4:	f109 09a0 	add.w	r9, r9, #160	@ 0xa0
341811f8:	d1eb      	bne.n	341811d2 <run_cmsis+0x12>
341811fa:	466d      	mov	r5, sp
341811fc:	4b0e      	ldr	r3, [pc, #56]	@ (34181238 <run_cmsis+0x78>)
341811fe:	4c0f      	ldr	r4, [pc, #60]	@ (3418123c <run_cmsis+0x7c>)
34181200:	e893 0003 	ldmia.w	r3, {r0, r1}
34181204:	e9cd 0100 	strd	r0, r1, [sp]
34181208:	f8df 9040 	ldr.w	r9, [pc, #64]	@ 3418124c <run_cmsis+0x8c>
3418120c:	4f0c      	ldr	r7, [pc, #48]	@ (34181240 <run_cmsis+0x80>)
3418120e:	4e0d      	ldr	r6, [pc, #52]	@ (34181244 <run_cmsis+0x84>)
34181210:	e9cd 7802 	strd	r7, r8, [sp, #8]
34181214:	4628      	mov	r0, r5
34181216:	aa04      	add	r2, sp, #16
34181218:	a902      	add	r1, sp, #8
3418121a:	f108 08a0 	add.w	r8, r8, #160	@ 0xa0
3418121e:	e9cd 6404 	strd	r6, r4, [sp, #16]
34181222:	f007 fa71 	bl	34188708 <arm_mat_mult_f16>
34181226:	45c1      	cmp	r9, r8
34181228:	f104 0420 	add.w	r4, r4, #32
3418122c:	d1f0      	bne.n	34181210 <run_cmsis+0x50>
3418122e:	b006      	add	sp, #24
34181230:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181234:	341c5750 	.word	0x341c5750
34181238:	3418ba08 	.word	0x3418ba08
3418123c:	341c5510 	.word	0x341c5510
34181240:	00100019 	.word	0x00100019
34181244:	00100001 	.word	0x00100001
34181248:	341c4890 	.word	0x341c4890
3418124c:	341c5290 	.word	0x341c5290

34181250 <tl_conv_mve_f16>:
34181250:	f240 0300 	movw	r3, #0
34181254:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181258:	ed2d 8b10 	vpush	{d8-d15}
3418125c:	eea6 3b30 	vdup.16	q3, r3
34181260:	b08b      	sub	sp, #44	@ 0x2c
34181262:	f04f 0e00 	mov.w	lr, #0
34181266:	ed8d 7e8c 	vstrh.16	q3, [sp, #24]
3418126a:	9005      	str	r0, [sp, #20]
3418126c:	f101 0520 	add.w	r5, r1, #32
34181270:	9b05      	ldr	r3, [sp, #20]
34181272:	f10e 0e14 	add.w	lr, lr, #20
34181276:	f1a5 0420 	sub.w	r4, r5, #32
3418127a:	4619      	mov	r1, r3
3418127c:	ed93 7e96 	vldrh.u16	q3, [r3, #44]
34181280:	ed93 be82 	vldrh.u16	q5, [r3, #4]
34181284:	ed93 9e83 	vldrh.u16	q4, [r3, #6]
34181288:	ed93 1e84 	vldrh.u16	q0, [r3, #8]
3418128c:	ed93 3e94 	vldrh.u16	q1, [r3, #40]
34181290:	ed93 5e95 	vldrh.u16	q2, [r3, #42]
34181294:	ecb1 fe81 	vldrh.u16	q7, [r1], #2
34181298:	ed8d 7e80 	vstrh.16	q3, [sp, #0]
3418129c:	ed9d 7e8c 	vldrh.u16	q3, [sp, #24]
341812a0:	ed91 de80 	vldrh.u16	q6, [r1, #0]
341812a4:	8811      	ldrh	r1, [r2, #0]
341812a6:	89d0      	ldrh	r0, [r2, #14]
341812a8:	fe3f 6e41 	vfma.f16	q3, q7, r1
341812ac:	8851      	ldrh	r1, [r2, #2]
341812ae:	f103 08a2 	add.w	r8, r3, #162	@ 0xa2
341812b2:	fe3d 6e41 	vfma.f16	q3, q6, r1
341812b6:	8891      	ldrh	r1, [r2, #4]
341812b8:	ed9d de80 	vldrh.u16	q6, [sp, #0]
341812bc:	fe3b 6e41 	vfma.f16	q3, q5, r1
341812c0:	88d1      	ldrh	r1, [r2, #6]
341812c2:	ed93 be97 	vldrh.u16	q5, [r3, #46]
341812c6:	fe39 6e41 	vfma.f16	q3, q4, r1
341812ca:	8911      	ldrh	r1, [r2, #8]
341812cc:	ed93 9e98 	vldrh.u16	q4, [r3, #48]
341812d0:	fe31 6e41 	vfma.f16	q3, q0, r1
341812d4:	8951      	ldrh	r1, [r2, #10]
341812d6:	ed93 1ea8 	vldrh.u16	q0, [r3, #80]
341812da:	fe33 6e41 	vfma.f16	q3, q1, r1
341812de:	8991      	ldrh	r1, [r2, #12]
341812e0:	ed93 3ea9 	vldrh.u16	q1, [r3, #82]
341812e4:	fe35 6e41 	vfma.f16	q3, q2, r1
341812e8:	fe3d 6e40 	vfma.f16	q3, q6, r0
341812ec:	8a10      	ldrh	r0, [r2, #16]
341812ee:	ed93 5eaa 	vldrh.u16	q2, [r3, #84]
341812f2:	fe3b 6e40 	vfma.f16	q3, q5, r0
341812f6:	8a50      	ldrh	r0, [r2, #18]
341812f8:	ed93 deab 	vldrh.u16	q6, [r3, #86]
341812fc:	fe39 6e40 	vfma.f16	q3, q4, r0
34181300:	8a90      	ldrh	r0, [r2, #20]
34181302:	ed93 beac 	vldrh.u16	q5, [r3, #88]
34181306:	fe31 6e40 	vfma.f16	q3, q0, r0
3418130a:	8ad0      	ldrh	r0, [r2, #22]
3418130c:	ed93 9ebc 	vldrh.u16	q4, [r3, #120]
34181310:	fe33 6e40 	vfma.f16	q3, q1, r0
34181314:	ed93 1ebd 	vldrh.u16	q0, [r3, #122]
34181318:	ed93 3ebe 	vldrh.u16	q1, [r3, #124]
3418131c:	8b10      	ldrh	r0, [r2, #24]
3418131e:	8c51      	ldrh	r1, [r2, #34]	@ 0x22
34181320:	fe35 6e40 	vfma.f16	q3, q2, r0
34181324:	8b50      	ldrh	r0, [r2, #26]
34181326:	ed93 5ebf 	vldrh.u16	q2, [r3, #126]
3418132a:	fe3d 6e40 	vfma.f16	q3, q6, r0
3418132e:	8b90      	ldrh	r0, [r2, #28]
34181330:	ed93 dec0 	vldrh.u16	q6, [r3, #128]
34181334:	fe3b 6e40 	vfma.f16	q3, q5, r0
34181338:	8bd0      	ldrh	r0, [r2, #30]
3418133a:	ed93 bed0 	vldrh.u16	q5, [r3, #160]
3418133e:	fe39 6e40 	vfma.f16	q3, q4, r0
34181342:	8c10      	ldrh	r0, [r2, #32]
34181344:	ed98 9e80 	vldrh.u16	q4, [r8, #0]
34181348:	fe31 6e40 	vfma.f16	q3, q0, r0
3418134c:	fe33 6e41 	vfma.f16	q3, q1, r1
34181350:	8c91      	ldrh	r1, [r2, #36]	@ 0x24
34181352:	ed93 1ed2 	vldrh.u16	q0, [r3, #164]
34181356:	fe35 6e41 	vfma.f16	q3, q2, r1
3418135a:	8cd1      	ldrh	r1, [r2, #38]	@ 0x26
3418135c:	ed93 3ed3 	vldrh.u16	q1, [r3, #166]
34181360:	fe3d 6e41 	vfma.f16	q3, q6, r1
34181364:	8d11      	ldrh	r1, [r2, #40]	@ 0x28
34181366:	ed93 5ed4 	vldrh.u16	q2, [r3, #168]
3418136a:	fe3b 6e41 	vfma.f16	q3, q5, r1
3418136e:	8d51      	ldrh	r1, [r2, #42]	@ 0x2a
34181370:	f103 09a6 	add.w	r9, r3, #166	@ 0xa6
34181374:	fe39 6e41 	vfma.f16	q3, q4, r1
34181378:	8d91      	ldrh	r1, [r2, #44]	@ 0x2c
3418137a:	3310      	adds	r3, #16
3418137c:	fe31 6e41 	vfma.f16	q3, q0, r1
34181380:	8dd1      	ldrh	r1, [r2, #46]	@ 0x2e
34181382:	fe33 6e41 	vfma.f16	q3, q1, r1
34181386:	8e11      	ldrh	r1, [r2, #48]	@ 0x30
34181388:	fe35 6e41 	vfma.f16	q3, q2, r1
3418138c:	eca4 7e88 	vstrh.16	q3, [r4], #16
34181390:	42a5      	cmp	r5, r4
34181392:	f47f af72 	bne.w	3418127a <tl_conv_mve_f16+0x2a>
34181396:	9b05      	ldr	r3, [sp, #20]
34181398:	f5be 7fa0 	cmp.w	lr, #320	@ 0x140
3418139c:	f103 0328 	add.w	r3, r3, #40	@ 0x28
341813a0:	9305      	str	r3, [sp, #20]
341813a2:	f105 0520 	add.w	r5, r5, #32
341813a6:	f47f af63 	bne.w	34181270 <tl_conv_mve_f16+0x20>
341813aa:	b00b      	add	sp, #44	@ 0x2c
341813ac:	ecbd 8b10 	vpop	{d8-d15}
341813b0:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}

341813b4 <run_translib>:
341813b4:	4a02      	ldr	r2, [pc, #8]	@ (341813c0 <run_translib+0xc>)
341813b6:	4903      	ldr	r1, [pc, #12]	@ (341813c4 <run_translib+0x10>)
341813b8:	4803      	ldr	r0, [pc, #12]	@ (341813c8 <run_translib+0x14>)
341813ba:	f7ff bf49 	b.w	34181250 <tl_conv_mve_f16>
341813be:	bf00      	nop
341813c0:	341c5710 	.word	0x341c5710
341813c4:	341c5510 	.word	0x341c5510
341813c8:	341c5750 	.word	0x341c5750

341813cc <prepare>:
341813cc:	b508      	push	{r3, lr}
341813ce:	f44f 62c8 	mov.w	r2, #1600	@ 0x640
341813d2:	4905      	ldr	r1, [pc, #20]	@ (341813e8 <prepare+0x1c>)
341813d4:	4805      	ldr	r0, [pc, #20]	@ (341813ec <prepare+0x20>)
341813d6:	f008 fd74 	bl	34189ec2 <memcpy>
341813da:	2264      	movs	r2, #100	@ 0x64
341813dc:	4904      	ldr	r1, [pc, #16]	@ (341813f0 <prepare+0x24>)
341813de:	4805      	ldr	r0, [pc, #20]	@ (341813f4 <prepare+0x28>)
341813e0:	f008 fd6f 	bl	34189ec2 <memcpy>
341813e4:	bd08      	pop	{r3, pc}
341813e6:	bf00      	nop
341813e8:	341c03b8 	.word	0x341c03b8
341813ec:	341c77e0 	.word	0x341c77e0
341813f0:	341c0354 	.word	0x341c0354
341813f4:	341c7770 	.word	0x341c7770

341813f8 <out>:
341813f8:	4b02      	ldr	r3, [pc, #8]	@ (34181404 <out+0xc>)
341813fa:	eb03 0380 	add.w	r3, r3, r0, lsl #2
341813fe:	ed93 0a00 	vldr	s0, [r3]
34181402:	4770      	bx	lr
34181404:	341c7370 	.word	0x341c7370

34181408 <run_cmsis>:
34181408:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418140c:	f8df 8080 	ldr.w	r8, [pc, #128]	@ 34181490 <run_cmsis+0x88>
34181410:	4f1a      	ldr	r7, [pc, #104]	@ (3418147c <run_cmsis+0x74>)
34181412:	46c1      	mov	r9, r8
34181414:	b086      	sub	sp, #24
34181416:	f507 6ac8 	add.w	sl, r7, #1600	@ 0x640
3418141a:	464e      	mov	r6, r9
3418141c:	463d      	mov	r5, r7
3418141e:	2400      	movs	r4, #0
34181420:	4631      	mov	r1, r6
34181422:	4628      	mov	r0, r5
34181424:	2210      	movs	r2, #16
34181426:	3401      	adds	r4, #1
34181428:	f007 fe54 	bl	341890d4 <arm_copy_f32>
3418142c:	2c05      	cmp	r4, #5
3418142e:	f105 0504 	add.w	r5, r5, #4
34181432:	f106 0640 	add.w	r6, r6, #64	@ 0x40
34181436:	d1f3      	bne.n	34181420 <run_cmsis+0x18>
34181438:	3750      	adds	r7, #80	@ 0x50
3418143a:	4557      	cmp	r7, sl
3418143c:	f509 79a0 	add.w	r9, r9, #320	@ 0x140
34181440:	d1eb      	bne.n	3418141a <run_cmsis+0x12>
34181442:	466d      	mov	r5, sp
34181444:	4b0e      	ldr	r3, [pc, #56]	@ (34181480 <run_cmsis+0x78>)
34181446:	4c0f      	ldr	r4, [pc, #60]	@ (34181484 <run_cmsis+0x7c>)
34181448:	e893 0003 	ldmia.w	r3, {r0, r1}
3418144c:	e9cd 0100 	strd	r0, r1, [sp]
34181450:	f8df 9040 	ldr.w	r9, [pc, #64]	@ 34181494 <run_cmsis+0x8c>
34181454:	4f0c      	ldr	r7, [pc, #48]	@ (34181488 <run_cmsis+0x80>)
34181456:	4e0d      	ldr	r6, [pc, #52]	@ (3418148c <run_cmsis+0x84>)
34181458:	e9cd 7802 	strd	r7, r8, [sp, #8]
3418145c:	4628      	mov	r0, r5
3418145e:	aa04      	add	r2, sp, #16
34181460:	a902      	add	r1, sp, #8
34181462:	f508 78a0 	add.w	r8, r8, #320	@ 0x140
34181466:	e9cd 6404 	strd	r6, r4, [sp, #16]
3418146a:	f007 fb9d 	bl	34188ba8 <arm_mat_mult_f32>
3418146e:	45c1      	cmp	r9, r8
34181470:	f104 0440 	add.w	r4, r4, #64	@ 0x40
34181474:	d1f0      	bne.n	34181458 <run_cmsis+0x50>
34181476:	b006      	add	sp, #24
34181478:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418147c:	341c77e0 	.word	0x341c77e0
34181480:	3418ba10 	.word	0x3418ba10
34181484:	341c7370 	.word	0x341c7370
34181488:	00100019 	.word	0x00100019
3418148c:	00100001 	.word	0x00100001
34181490:	341c5a70 	.word	0x341c5a70
34181494:	341c6e70 	.word	0x341c6e70

34181498 <tl_conv_scalar_f32>:
34181498:	b500      	push	{lr}
3418149a:	ed2d 8b10 	vpush	{d8-d15}
3418149e:	edd2 7a00 	vldr	s15, [r2]
341814a2:	b091      	sub	sp, #68	@ 0x44
341814a4:	edcd 7a01 	vstr	s15, [sp, #4]
341814a8:	edd2 7a01 	vldr	s15, [r2, #4]
341814ac:	edcd 7a02 	vstr	s15, [sp, #8]
341814b0:	edd2 7a02 	vldr	s15, [r2, #8]
341814b4:	edcd 7a03 	vstr	s15, [sp, #12]
341814b8:	edd2 7a03 	vldr	s15, [r2, #12]
341814bc:	edcd 7a04 	vstr	s15, [sp, #16]
341814c0:	edd2 7a04 	vldr	s15, [r2, #16]
341814c4:	edcd 7a05 	vstr	s15, [sp, #20]
341814c8:	edd2 7a05 	vldr	s15, [r2, #20]
341814cc:	edcd 7a06 	vstr	s15, [sp, #24]
341814d0:	edd2 7a06 	vldr	s15, [r2, #24]
341814d4:	edcd 7a07 	vstr	s15, [sp, #28]
341814d8:	edd2 7a07 	vldr	s15, [r2, #28]
341814dc:	edcd 7a08 	vstr	s15, [sp, #32]
341814e0:	edd2 7a08 	vldr	s15, [r2, #32]
341814e4:	edcd 7a09 	vstr	s15, [sp, #36]	@ 0x24
341814e8:	edd2 7a09 	vldr	s15, [r2, #36]	@ 0x24
341814ec:	edcd 7a0a 	vstr	s15, [sp, #40]	@ 0x28
341814f0:	edd2 7a0a 	vldr	s15, [r2, #40]	@ 0x28
341814f4:	edcd 7a0b 	vstr	s15, [sp, #44]	@ 0x2c
341814f8:	edd2 7a0b 	vldr	s15, [r2, #44]	@ 0x2c
341814fc:	ed92 fa0c 	vldr	s30, [r2, #48]	@ 0x30
34181500:	edcd 7a0c 	vstr	s15, [sp, #48]	@ 0x30
34181504:	edd2 ea0d 	vldr	s29, [r2, #52]	@ 0x34
34181508:	ed92 ea0e 	vldr	s28, [r2, #56]	@ 0x38
3418150c:	edd2 7a0f 	vldr	s15, [r2, #60]	@ 0x3c
34181510:	edcd 7a0d 	vstr	s15, [sp, #52]	@ 0x34
34181514:	edd2 7a10 	vldr	s15, [r2, #64]	@ 0x40
34181518:	edcd 7a0e 	vstr	s15, [sp, #56]	@ 0x38
3418151c:	edd2 7a11 	vldr	s15, [r2, #68]	@ 0x44
34181520:	edd2 da12 	vldr	s27, [r2, #72]	@ 0x48
34181524:	edcd 7a0f 	vstr	s15, [sp, #60]	@ 0x3c
34181528:	ed92 da13 	vldr	s26, [r2, #76]	@ 0x4c
3418152c:	edd2 ca14 	vldr	s25, [r2, #80]	@ 0x50
34181530:	ed92 ca15 	vldr	s24, [r2, #84]	@ 0x54
34181534:	edd2 ba16 	vldr	s23, [r2, #88]	@ 0x58
34181538:	ed92 ba17 	vldr	s22, [r2, #92]	@ 0x5c
3418153c:	edd2 aa18 	vldr	s21, [r2, #96]	@ 0x60
34181540:	3140      	adds	r1, #64	@ 0x40
34181542:	f500 6ca0 	add.w	ip, r0, #1280	@ 0x500
34181546:	f04f 0e10 	mov.w	lr, #16
3418154a:	ed90 aa51 	vldr	s20, [r0, #324]	@ 0x144
3418154e:	edd0 4a52 	vldr	s9, [r0, #328]	@ 0x148
34181552:	ed90 5a53 	vldr	s10, [r0, #332]	@ 0x14c
34181556:	edd0 9a3d 	vldr	s19, [r0, #244]	@ 0xf4
3418155a:	edd0 5a3e 	vldr	s11, [r0, #248]	@ 0xf8
3418155e:	4603      	mov	r3, r0
34181560:	edd0 2a3f 	vldr	s5, [r0, #252]	@ 0xfc
34181564:	ed90 9a29 	vldr	s18, [r0, #164]	@ 0xa4
34181568:	ed90 6a2a 	vldr	s12, [r0, #168]	@ 0xa8
3418156c:	ed90 3a2b 	vldr	s6, [r0, #172]	@ 0xac
34181570:	edd0 8a15 	vldr	s17, [r0, #84]	@ 0x54
34181574:	f04e e001 	dls	lr, lr
34181578:	edd0 6a16 	vldr	s13, [r0, #88]	@ 0x58
3418157c:	edd0 3a17 	vldr	s7, [r0, #92]	@ 0x5c
34181580:	ed90 8a01 	vldr	s16, [r0, #4]
34181584:	ed90 7a02 	vldr	s14, [r0, #8]
34181588:	ed90 4a03 	vldr	s8, [r0, #12]
3418158c:	f1a1 0240 	sub.w	r2, r1, #64	@ 0x40
34181590:	eeb0 2a45 	vmov.f32	s4, s10
34181594:	eddd 1a01 	vldr	s3, [sp, #4]
34181598:	ecb3 5a01 	vldmia	r3!, {s10}
3418159c:	eddf 7a46 	vldr	s15, [pc, #280]	@ 341816b8 <tl_conv_scalar_f32+0x220>
341815a0:	eee5 7a21 	vfma.f32	s15, s10, s3
341815a4:	ed9d 5a02 	vldr	s10, [sp, #8]
341815a8:	eddd fa03 	vldr	s31, [sp, #12]
341815ac:	eee5 7a08 	vfma.f32	s15, s10, s16
341815b0:	eeef 7a87 	vfma.f32	s15, s31, s14
341815b4:	eddd fa04 	vldr	s31, [sp, #16]
341815b8:	ed93 0a03 	vldr	s0, [r3, #12]
341815bc:	eeef 7a84 	vfma.f32	s15, s31, s8
341815c0:	eeb0 8a47 	vmov.f32	s16, s14
341815c4:	eeb0 7a44 	vmov.f32	s14, s8
341815c8:	ed9d 4a05 	vldr	s8, [sp, #20]
341815cc:	eddd fa06 	vldr	s31, [sp, #24]
341815d0:	eee0 7a04 	vfma.f32	s15, s0, s8
341815d4:	ed93 4a13 	vldr	s8, [r3, #76]	@ 0x4c
341815d8:	eee4 7a2f 	vfma.f32	s15, s8, s31
341815dc:	ed9d 4a07 	vldr	s8, [sp, #28]
341815e0:	eee4 7a28 	vfma.f32	s15, s8, s17
341815e4:	ed9d 4a08 	vldr	s8, [sp, #32]
341815e8:	eee4 7a26 	vfma.f32	s15, s8, s13
341815ec:	ed9d 4a09 	vldr	s8, [sp, #36]	@ 0x24
341815f0:	edd3 0a17 	vldr	s1, [r3, #92]	@ 0x5c
341815f4:	eee4 7a23 	vfma.f32	s15, s8, s7
341815f8:	ed9d 4a0a 	vldr	s8, [sp, #40]	@ 0x28
341815fc:	eef0 8a66 	vmov.f32	s17, s13
34181600:	eee0 7a84 	vfma.f32	s15, s1, s8
34181604:	eef0 6a63 	vmov.f32	s13, s7
34181608:	ed93 4a27 	vldr	s8, [r3, #156]	@ 0x9c
3418160c:	eddd 3a0b 	vldr	s7, [sp, #44]	@ 0x2c
34181610:	eee4 7a23 	vfma.f32	s15, s8, s7
34181614:	ed9d 4a0c 	vldr	s8, [sp, #48]	@ 0x30
34181618:	eee4 7a09 	vfma.f32	s15, s8, s18
3418161c:	eeef 7a06 	vfma.f32	s15, s30, s12
34181620:	ed93 1a2b 	vldr	s2, [r3, #172]	@ 0xac
34181624:	eeee 7a83 	vfma.f32	s15, s29, s6
34181628:	ed93 4a3b 	vldr	s8, [r3, #236]	@ 0xec
3418162c:	eee1 7a0e 	vfma.f32	s15, s2, s28
34181630:	eddd 3a0d 	vldr	s7, [sp, #52]	@ 0x34
34181634:	eee4 7a23 	vfma.f32	s15, s8, s7
34181638:	ed9d 4a0e 	vldr	s8, [sp, #56]	@ 0x38
3418163c:	eee4 7a29 	vfma.f32	s15, s8, s19
34181640:	ed9d 4a0f 	vldr	s8, [sp, #60]	@ 0x3c
34181644:	eee4 7a25 	vfma.f32	s15, s8, s11
34181648:	edd3 1a3f 	vldr	s3, [r3, #252]	@ 0xfc
3418164c:	eeed 7aa2 	vfma.f32	s15, s27, s5
34181650:	ed93 4a4f 	vldr	s8, [r3, #316]	@ 0x13c
34181654:	eee1 7a8d 	vfma.f32	s15, s3, s26
34181658:	eee4 7a2c 	vfma.f32	s15, s8, s25
3418165c:	eeec 7a0a 	vfma.f32	s15, s24, s20
34181660:	eeeb 7aa4 	vfma.f32	s15, s23, s9
34181664:	ed93 5a53 	vldr	s10, [r3, #332]	@ 0x14c
34181668:	eeeb 7a02 	vfma.f32	s15, s22, s4
3418166c:	eee5 7a2a 	vfma.f32	s15, s10, s21
34181670:	eeb0 9a46 	vmov.f32	s18, s12
34181674:	eef0 9a65 	vmov.f32	s19, s11
34181678:	eeb0 aa64 	vmov.f32	s20, s9
3418167c:	eeb0 6a43 	vmov.f32	s12, s6
34181680:	eef0 5a62 	vmov.f32	s11, s5
34181684:	eef0 4a42 	vmov.f32	s9, s4
34181688:	ece2 7a01 	vstmia	r2!, {s15}
3418168c:	f1be 0e01 	subs.w	lr, lr, #1
34181690:	d109      	bne.n	341816a6 <tl_conv_scalar_f32+0x20e>
34181692:	3050      	adds	r0, #80	@ 0x50
34181694:	4584      	cmp	ip, r0
34181696:	f101 0140 	add.w	r1, r1, #64	@ 0x40
3418169a:	f47f af54 	bne.w	34181546 <tl_conv_scalar_f32+0xae>
3418169e:	b011      	add	sp, #68	@ 0x44
341816a0:	ecbd 8b10 	vpop	{d8-d15}
341816a4:	bd00      	pop	{pc}
341816a6:	eeb0 4a40 	vmov.f32	s8, s0
341816aa:	eef0 3a60 	vmov.f32	s7, s1
341816ae:	eeb0 3a41 	vmov.f32	s6, s2
341816b2:	eef0 2a61 	vmov.f32	s5, s3
341816b6:	e76b      	b.n	34181590 <tl_conv_scalar_f32+0xf8>
341816b8:	00000000 	.word	0x00000000

341816bc <run_translib>:
341816bc:	4a02      	ldr	r2, [pc, #8]	@ (341816c8 <run_translib+0xc>)
341816be:	4903      	ldr	r1, [pc, #12]	@ (341816cc <run_translib+0x10>)
341816c0:	4803      	ldr	r0, [pc, #12]	@ (341816d0 <run_translib+0x14>)
341816c2:	f7ff bee9 	b.w	34181498 <tl_conv_scalar_f32>
341816c6:	bf00      	nop
341816c8:	341c7770 	.word	0x341c7770
341816cc:	341c7370 	.word	0x341c7370
341816d0:	341c77e0 	.word	0x341c77e0

341816d4 <HAL_InitTick>:
341816d4:	b538      	push	{r3, r4, r5, lr}
341816d6:	4b0f      	ldr	r3, [pc, #60]	@ (34181714 <HAL_InitTick+0x40>)
341816d8:	781b      	ldrb	r3, [r3, #0]
341816da:	b90b      	cbnz	r3, 341816e0 <HAL_InitTick+0xc>
341816dc:	2001      	movs	r0, #1
341816de:	bd38      	pop	{r3, r4, r5, pc}
341816e0:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
341816e4:	fbb2 f3f3 	udiv	r3, r2, r3
341816e8:	490b      	ldr	r1, [pc, #44]	@ (34181718 <HAL_InitTick+0x44>)
341816ea:	4605      	mov	r5, r0
341816ec:	6808      	ldr	r0, [r1, #0]
341816ee:	fbb0 f0f3 	udiv	r0, r0, r3
341816f2:	f000 f885 	bl	34181800 <HAL_SYSTICK_Config>
341816f6:	4604      	mov	r4, r0
341816f8:	2800      	cmp	r0, #0
341816fa:	d1ef      	bne.n	341816dc <HAL_InitTick+0x8>
341816fc:	2d0f      	cmp	r5, #15
341816fe:	d8ed      	bhi.n	341816dc <HAL_InitTick+0x8>
34181700:	4602      	mov	r2, r0
34181702:	4629      	mov	r1, r5
34181704:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34181708:	f000 f840 	bl	3418178c <HAL_NVIC_SetPriority>
3418170c:	4b03      	ldr	r3, [pc, #12]	@ (3418171c <HAL_InitTick+0x48>)
3418170e:	4620      	mov	r0, r4
34181710:	601d      	str	r5, [r3, #0]
34181712:	bd38      	pop	{r3, r4, r5, pc}
34181714:	341c09f8 	.word	0x341c09f8
34181718:	341c0a00 	.word	0x341c0a00
3418171c:	341c09fc 	.word	0x341c09fc

34181720 <HAL_Init>:
34181720:	2003      	movs	r0, #3
34181722:	b510      	push	{r4, lr}
34181724:	f000 f820 	bl	34181768 <HAL_NVIC_SetPriorityGrouping>
34181728:	f006 fdd4 	bl	341882d4 <SystemCoreClockUpdate>
3418172c:	200f      	movs	r0, #15
3418172e:	f7ff ffd1 	bl	341816d4 <HAL_InitTick>
34181732:	b110      	cbz	r0, 3418173a <HAL_Init+0x1a>
34181734:	2401      	movs	r4, #1
34181736:	4620      	mov	r0, r4
34181738:	bd10      	pop	{r4, pc}
3418173a:	4604      	mov	r4, r0
3418173c:	f006 fc4e 	bl	34187fdc <HAL_MspInit>
34181740:	4620      	mov	r0, r4
34181742:	bd10      	pop	{r4, pc}

34181744 <HAL_IncTick>:
34181744:	4a03      	ldr	r2, [pc, #12]	@ (34181754 <HAL_IncTick+0x10>)
34181746:	4b04      	ldr	r3, [pc, #16]	@ (34181758 <HAL_IncTick+0x14>)
34181748:	6811      	ldr	r1, [r2, #0]
3418174a:	781b      	ldrb	r3, [r3, #0]
3418174c:	440b      	add	r3, r1
3418174e:	6013      	str	r3, [r2, #0]
34181750:	4770      	bx	lr
34181752:	bf00      	nop
34181754:	341c7e20 	.word	0x341c7e20
34181758:	341c09f8 	.word	0x341c09f8

3418175c <HAL_GetTick>:
3418175c:	4b01      	ldr	r3, [pc, #4]	@ (34181764 <HAL_GetTick+0x8>)
3418175e:	6818      	ldr	r0, [r3, #0]
34181760:	4770      	bx	lr
34181762:	bf00      	nop
34181764:	341c7e20 	.word	0x341c7e20

34181768 <HAL_NVIC_SetPriorityGrouping>:
34181768:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
3418176c:	4906      	ldr	r1, [pc, #24]	@ (34181788 <HAL_NVIC_SetPriorityGrouping+0x20>)
3418176e:	0203      	lsls	r3, r0, #8
34181770:	68ca      	ldr	r2, [r1, #12]
34181772:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34181776:	ea02 020c 	and.w	r2, r2, ip
3418177a:	4313      	orrs	r3, r2
3418177c:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
34181780:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181784:	60cb      	str	r3, [r1, #12]
34181786:	4770      	bx	lr
34181788:	e000ed00 	.word	0xe000ed00

3418178c <HAL_NVIC_SetPriority>:
3418178c:	4b1a      	ldr	r3, [pc, #104]	@ (341817f8 <HAL_NVIC_SetPriority+0x6c>)
3418178e:	b510      	push	{r4, lr}
34181790:	68db      	ldr	r3, [r3, #12]
34181792:	f3c3 2302 	ubfx	r3, r3, #8, #3
34181796:	f1c3 0e07 	rsb	lr, r3, #7
3418179a:	f1be 0f04 	cmp.w	lr, #4
3418179e:	f103 0404 	add.w	r4, r3, #4
341817a2:	bf28      	it	cs
341817a4:	f04f 0e04 	movcs.w	lr, #4
341817a8:	2c06      	cmp	r4, #6
341817aa:	d91b      	bls.n	341817e4 <HAL_NVIC_SetPriority+0x58>
341817ac:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
341817b0:	f1a3 0c03 	sub.w	ip, r3, #3
341817b4:	fa04 f30c 	lsl.w	r3, r4, ip
341817b8:	ea22 0203 	bic.w	r2, r2, r3
341817bc:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
341817c0:	fa03 f30e 	lsl.w	r3, r3, lr
341817c4:	ea21 0303 	bic.w	r3, r1, r3
341817c8:	fa03 f30c 	lsl.w	r3, r3, ip
341817cc:	4313      	orrs	r3, r2
341817ce:	011b      	lsls	r3, r3, #4
341817d0:	2800      	cmp	r0, #0
341817d2:	b2db      	uxtb	r3, r3
341817d4:	db09      	blt.n	341817ea <HAL_NVIC_SetPriority+0x5e>
341817d6:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
341817da:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
341817de:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
341817e2:	bd10      	pop	{r4, pc}
341817e4:	2200      	movs	r2, #0
341817e6:	4694      	mov	ip, r2
341817e8:	e7e8      	b.n	341817bc <HAL_NVIC_SetPriority+0x30>
341817ea:	4a04      	ldr	r2, [pc, #16]	@ (341817fc <HAL_NVIC_SetPriority+0x70>)
341817ec:	f000 000f 	and.w	r0, r0, #15
341817f0:	4402      	add	r2, r0
341817f2:	7613      	strb	r3, [r2, #24]
341817f4:	bd10      	pop	{r4, pc}
341817f6:	bf00      	nop
341817f8:	e000ed00 	.word	0xe000ed00
341817fc:	e000ecfc 	.word	0xe000ecfc

34181800 <HAL_SYSTICK_Config>:
34181800:	3801      	subs	r0, #1
34181802:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
34181806:	d301      	bcc.n	3418180c <HAL_SYSTICK_Config+0xc>
34181808:	2001      	movs	r0, #1
3418180a:	4770      	bx	lr
3418180c:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
34181810:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
34181814:	2200      	movs	r2, #0
34181816:	2107      	movs	r1, #7
34181818:	b410      	push	{r4}
3418181a:	4c05      	ldr	r4, [pc, #20]	@ (34181830 <HAL_SYSTICK_Config+0x30>)
3418181c:	6158      	str	r0, [r3, #20]
3418181e:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
34181822:	4610      	mov	r0, r2
34181824:	619a      	str	r2, [r3, #24]
34181826:	f85d 4b04 	ldr.w	r4, [sp], #4
3418182a:	6119      	str	r1, [r3, #16]
3418182c:	4770      	bx	lr
3418182e:	bf00      	nop
34181830:	e000ed00 	.word	0xe000ed00

34181834 <HAL_GPIO_Init>:
34181834:	680b      	ldr	r3, [r1, #0]
34181836:	2b00      	cmp	r3, #0
34181838:	f000 81d1 	beq.w	34181bde <HAL_GPIO_Init+0x3aa>
3418183c:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181840:	4a81      	ldr	r2, [pc, #516]	@ (34181a48 <HAL_GPIO_Init+0x214>)
34181842:	b083      	sub	sp, #12
34181844:	4290      	cmp	r0, r2
34181846:	f04f 0200 	mov.w	r2, #0
3418184a:	f000 80f9 	beq.w	34181a40 <HAL_GPIO_Init+0x20c>
3418184e:	f04f 0b01 	mov.w	fp, #1
34181852:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 34181a54 <HAL_GPIO_Init+0x220>
34181856:	9100      	str	r1, [sp, #0]
34181858:	fa0b fc02 	lsl.w	ip, fp, r2
3418185c:	ea1c 0903 	ands.w	r9, ip, r3
34181860:	f000 80a3 	beq.w	341819aa <HAL_GPIO_Init+0x176>
34181864:	9900      	ldr	r1, [sp, #0]
34181866:	0054      	lsls	r4, r2, #1
34181868:	684d      	ldr	r5, [r1, #4]
3418186a:	2103      	movs	r1, #3
3418186c:	f005 0703 	and.w	r7, r5, #3
34181870:	fa01 f604 	lsl.w	r6, r1, r4
34181874:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
34181878:	9900      	ldr	r1, [sp, #0]
3418187a:	f1be 0f01 	cmp.w	lr, #1
3418187e:	ea6f 0606 	mvn.w	r6, r6
34181882:	f8d1 a008 	ldr.w	sl, [r1, #8]
34181886:	f240 8098 	bls.w	341819ba <HAL_GPIO_Init+0x186>
3418188a:	2f03      	cmp	r7, #3
3418188c:	d102      	bne.n	34181894 <HAL_GPIO_Init+0x60>
3418188e:	f1ba 0f01 	cmp.w	sl, #1
34181892:	d009      	beq.n	341818a8 <HAL_GPIO_Init+0x74>
34181894:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34181898:	fa0a fa04 	lsl.w	sl, sl, r4
3418189c:	ea0c 0c06 	and.w	ip, ip, r6
341818a0:	ea4a 0a0c 	orr.w	sl, sl, ip
341818a4:	f8c0 a00c 	str.w	sl, [r0, #12]
341818a8:	fa07 f404 	lsl.w	r4, r7, r4
341818ac:	6807      	ldr	r7, [r0, #0]
341818ae:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
341818b2:	ea06 0607 	and.w	r6, r6, r7
341818b6:	ea44 0406 	orr.w	r4, r4, r6
341818ba:	6004      	str	r4, [r0, #0]
341818bc:	d075      	beq.n	341819aa <HAL_GPIO_Init+0x176>
341818be:	210f      	movs	r1, #15
341818c0:	f022 0403 	bic.w	r4, r2, #3
341818c4:	f002 0703 	and.w	r7, r2, #3
341818c8:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
341818cc:	00ff      	lsls	r7, r7, #3
341818ce:	fa01 fc07 	lsl.w	ip, r1, r7
341818d2:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
341818d6:	495d      	ldr	r1, [pc, #372]	@ (34181a4c <HAL_GPIO_Init+0x218>)
341818d8:	6e26      	ldr	r6, [r4, #96]	@ 0x60
341818da:	4288      	cmp	r0, r1
341818dc:	ea26 060c 	bic.w	r6, r6, ip
341818e0:	f000 80a8 	beq.w	34181a34 <HAL_GPIO_Init+0x200>
341818e4:	495a      	ldr	r1, [pc, #360]	@ (34181a50 <HAL_GPIO_Init+0x21c>)
341818e6:	4288      	cmp	r0, r1
341818e8:	d033      	beq.n	34181952 <HAL_GPIO_Init+0x11e>
341818ea:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 34181a58 <HAL_GPIO_Init+0x224>
341818ee:	4560      	cmp	r0, ip
341818f0:	f000 816f 	beq.w	34181bd2 <HAL_GPIO_Init+0x39e>
341818f4:	f8df c164 	ldr.w	ip, [pc, #356]	@ 34181a5c <HAL_GPIO_Init+0x228>
341818f8:	4560      	cmp	r0, ip
341818fa:	f000 8171 	beq.w	34181be0 <HAL_GPIO_Init+0x3ac>
341818fe:	f8df c160 	ldr.w	ip, [pc, #352]	@ 34181a60 <HAL_GPIO_Init+0x22c>
34181902:	4560      	cmp	r0, ip
34181904:	f000 815f 	beq.w	34181bc6 <HAL_GPIO_Init+0x392>
34181908:	f8df c158 	ldr.w	ip, [pc, #344]	@ 34181a64 <HAL_GPIO_Init+0x230>
3418190c:	4560      	cmp	r0, ip
3418190e:	f000 8173 	beq.w	34181bf8 <HAL_GPIO_Init+0x3c4>
34181912:	f8df c154 	ldr.w	ip, [pc, #340]	@ 34181a68 <HAL_GPIO_Init+0x234>
34181916:	4560      	cmp	r0, ip
34181918:	f000 8174 	beq.w	34181c04 <HAL_GPIO_Init+0x3d0>
3418191c:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 34181a6c <HAL_GPIO_Init+0x238>
34181920:	4560      	cmp	r0, ip
34181922:	f000 8175 	beq.w	34181c10 <HAL_GPIO_Init+0x3dc>
34181926:	f8df c148 	ldr.w	ip, [pc, #328]	@ 34181a70 <HAL_GPIO_Init+0x23c>
3418192a:	4560      	cmp	r0, ip
3418192c:	f000 815e 	beq.w	34181bec <HAL_GPIO_Init+0x3b8>
34181930:	f8df c140 	ldr.w	ip, [pc, #320]	@ 34181a74 <HAL_GPIO_Init+0x240>
34181934:	4560      	cmp	r0, ip
34181936:	f000 8171 	beq.w	34181c1c <HAL_GPIO_Init+0x3e8>
3418193a:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 34181a78 <HAL_GPIO_Init+0x244>
3418193e:	4560      	cmp	r0, ip
34181940:	bf0c      	ite	eq
34181942:	f04f 0c0b 	moveq.w	ip, #11
34181946:	f04f 0c10 	movne.w	ip, #16
3418194a:	fa0c f707 	lsl.w	r7, ip, r7
3418194e:	433e      	orrs	r6, r7
34181950:	e004      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181952:	f04f 0c02 	mov.w	ip, #2
34181956:	fa0c f707 	lsl.w	r7, ip, r7
3418195a:	433e      	orrs	r6, r7
3418195c:	6626      	str	r6, [r4, #96]	@ 0x60
3418195e:	ea6f 0609 	mvn.w	r6, r9
34181962:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34181966:	03ef      	lsls	r7, r5, #15
34181968:	bf54      	ite	pl
3418196a:	4034      	andpl	r4, r6
3418196c:	ea49 0404 	orrmi.w	r4, r9, r4
34181970:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34181974:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181978:	03a9      	lsls	r1, r5, #14
3418197a:	bf54      	ite	pl
3418197c:	4034      	andpl	r4, r6
3418197e:	ea49 0404 	orrmi.w	r4, r9, r4
34181982:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
34181986:	f8d8 4000 	ldr.w	r4, [r8]
3418198a:	02ef      	lsls	r7, r5, #11
3418198c:	bf54      	ite	pl
3418198e:	4034      	andpl	r4, r6
34181990:	ea49 0404 	orrmi.w	r4, r9, r4
34181994:	f8c8 4000 	str.w	r4, [r8]
34181998:	f8d8 4004 	ldr.w	r4, [r8, #4]
3418199c:	02a9      	lsls	r1, r5, #10
3418199e:	bf54      	ite	pl
341819a0:	4034      	andpl	r4, r6
341819a2:	ea49 0404 	orrmi.w	r4, r9, r4
341819a6:	f8c8 4004 	str.w	r4, [r8, #4]
341819aa:	3201      	adds	r2, #1
341819ac:	fa33 f402 	lsrs.w	r4, r3, r2
341819b0:	f47f af52 	bne.w	34181858 <HAL_GPIO_Init+0x24>
341819b4:	b003      	add	sp, #12
341819b6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341819ba:	f8d0 e008 	ldr.w	lr, [r0, #8]
341819be:	68c9      	ldr	r1, [r1, #12]
341819c0:	ea0e 0e06 	and.w	lr, lr, r6
341819c4:	40a1      	lsls	r1, r4
341819c6:	ea41 0e0e 	orr.w	lr, r1, lr
341819ca:	f8c0 e008 	str.w	lr, [r0, #8]
341819ce:	f8d0 e004 	ldr.w	lr, [r0, #4]
341819d2:	fa0a fa04 	lsl.w	sl, sl, r4
341819d6:	ea2e 0e0c 	bic.w	lr, lr, ip
341819da:	f3c5 1c00 	ubfx	ip, r5, #4, #1
341819de:	fa0c fc02 	lsl.w	ip, ip, r2
341819e2:	ea4c 0c0e 	orr.w	ip, ip, lr
341819e6:	f8c0 c004 	str.w	ip, [r0, #4]
341819ea:	f8d0 c00c 	ldr.w	ip, [r0, #12]
341819ee:	2f02      	cmp	r7, #2
341819f0:	ea0c 0c06 	and.w	ip, ip, r6
341819f4:	ea4a 0a0c 	orr.w	sl, sl, ip
341819f8:	f8c0 a00c 	str.w	sl, [r0, #12]
341819fc:	f47f af54 	bne.w	341818a8 <HAL_GPIO_Init+0x74>
34181a00:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
34181a04:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
34181a08:	f8de 1020 	ldr.w	r1, [lr, #32]
34181a0c:	f002 0c07 	and.w	ip, r2, #7
34181a10:	9101      	str	r1, [sp, #4]
34181a12:	9900      	ldr	r1, [sp, #0]
34181a14:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
34181a18:	6909      	ldr	r1, [r1, #16]
34181a1a:	fa01 fa0c 	lsl.w	sl, r1, ip
34181a1e:	210f      	movs	r1, #15
34181a20:	fa01 fc0c 	lsl.w	ip, r1, ip
34181a24:	9901      	ldr	r1, [sp, #4]
34181a26:	ea21 0c0c 	bic.w	ip, r1, ip
34181a2a:	ea4a 0a0c 	orr.w	sl, sl, ip
34181a2e:	f8ce a020 	str.w	sl, [lr, #32]
34181a32:	e739      	b.n	341818a8 <HAL_GPIO_Init+0x74>
34181a34:	f04f 0c01 	mov.w	ip, #1
34181a38:	fa0c f707 	lsl.w	r7, ip, r7
34181a3c:	433e      	orrs	r6, r7
34181a3e:	e78d      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181a40:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 34181a54 <HAL_GPIO_Init+0x220>
34181a44:	e062      	b.n	34181b0c <HAL_GPIO_Init+0x2d8>
34181a46:	bf00      	nop
34181a48:	56020000 	.word	0x56020000
34181a4c:	56020400 	.word	0x56020400
34181a50:	56020800 	.word	0x56020800
34181a54:	56025000 	.word	0x56025000
34181a58:	56020c00 	.word	0x56020c00
34181a5c:	56021000 	.word	0x56021000
34181a60:	56021400 	.word	0x56021400
34181a64:	56021800 	.word	0x56021800
34181a68:	56021c00 	.word	0x56021c00
34181a6c:	56023400 	.word	0x56023400
34181a70:	56023800 	.word	0x56023800
34181a74:	56023c00 	.word	0x56023c00
34181a78:	56024000 	.word	0x56024000
34181a7c:	2c03      	cmp	r4, #3
34181a7e:	d101      	bne.n	34181a84 <HAL_GPIO_Init+0x250>
34181a80:	2e01      	cmp	r6, #1
34181a82:	d006      	beq.n	34181a92 <HAL_GPIO_Init+0x25e>
34181a84:	68c5      	ldr	r5, [r0, #12]
34181a86:	fa06 f60e 	lsl.w	r6, r6, lr
34181a8a:	ea0c 0505 	and.w	r5, ip, r5
34181a8e:	432e      	orrs	r6, r5
34181a90:	60c6      	str	r6, [r0, #12]
34181a92:	6805      	ldr	r5, [r0, #0]
34181a94:	fa04 f40e 	lsl.w	r4, r4, lr
34181a98:	ea05 050c 	and.w	r5, r5, ip
34181a9c:	432c      	orrs	r4, r5
34181a9e:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
34181aa2:	6004      	str	r4, [r0, #0]
34181aa4:	d02d      	beq.n	34181b02 <HAL_GPIO_Init+0x2ce>
34181aa6:	260f      	movs	r6, #15
34181aa8:	f022 0403 	bic.w	r4, r2, #3
34181aac:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34181ab0:	f002 0503 	and.w	r5, r2, #3
34181ab4:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
34181ab8:	00ed      	lsls	r5, r5, #3
34181aba:	fa06 f505 	lsl.w	r5, r6, r5
34181abe:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34181ac0:	ea26 0505 	bic.w	r5, r6, r5
34181ac4:	6625      	str	r5, [r4, #96]	@ 0x60
34181ac6:	03fe      	lsls	r6, r7, #15
34181ac8:	ea6f 0509 	mvn.w	r5, r9
34181acc:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34181ad0:	d476      	bmi.n	34181bc0 <HAL_GPIO_Init+0x38c>
34181ad2:	402c      	ands	r4, r5
34181ad4:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34181ad8:	03be      	lsls	r6, r7, #14
34181ada:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181ade:	d46c      	bmi.n	34181bba <HAL_GPIO_Init+0x386>
34181ae0:	402c      	ands	r4, r5
34181ae2:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
34181ae6:	02fe      	lsls	r6, r7, #11
34181ae8:	f8d8 4000 	ldr.w	r4, [r8]
34181aec:	d462      	bmi.n	34181bb4 <HAL_GPIO_Init+0x380>
34181aee:	402c      	ands	r4, r5
34181af0:	f8c8 4000 	str.w	r4, [r8]
34181af4:	02be      	lsls	r6, r7, #10
34181af6:	f8d8 4004 	ldr.w	r4, [r8, #4]
34181afa:	d458      	bmi.n	34181bae <HAL_GPIO_Init+0x37a>
34181afc:	402c      	ands	r4, r5
34181afe:	f8c8 4004 	str.w	r4, [r8, #4]
34181b02:	3201      	adds	r2, #1
34181b04:	fa33 f402 	lsrs.w	r4, r3, r2
34181b08:	f43f af54 	beq.w	341819b4 <HAL_GPIO_Init+0x180>
34181b0c:	2401      	movs	r4, #1
34181b0e:	fa04 f502 	lsl.w	r5, r4, r2
34181b12:	ea13 0905 	ands.w	r9, r3, r5
34181b16:	d0f4      	beq.n	34181b02 <HAL_GPIO_Init+0x2ce>
34181b18:	2603      	movs	r6, #3
34181b1a:	684f      	ldr	r7, [r1, #4]
34181b1c:	fa02 fe04 	lsl.w	lr, r2, r4
34181b20:	f007 0403 	and.w	r4, r7, #3
34181b24:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
34181b28:	fa06 fc0e 	lsl.w	ip, r6, lr
34181b2c:	f1ba 0f01 	cmp.w	sl, #1
34181b30:	ea6f 0c0c 	mvn.w	ip, ip
34181b34:	688e      	ldr	r6, [r1, #8]
34181b36:	d8a1      	bhi.n	34181a7c <HAL_GPIO_Init+0x248>
34181b38:	fa06 f60e 	lsl.w	r6, r6, lr
34181b3c:	f8d0 b008 	ldr.w	fp, [r0, #8]
34181b40:	9600      	str	r6, [sp, #0]
34181b42:	68ce      	ldr	r6, [r1, #12]
34181b44:	ea0c 0b0b 	and.w	fp, ip, fp
34181b48:	fa06 fa0e 	lsl.w	sl, r6, lr
34181b4c:	ea4a 0a0b 	orr.w	sl, sl, fp
34181b50:	f8c0 a008 	str.w	sl, [r0, #8]
34181b54:	f8d0 a004 	ldr.w	sl, [r0, #4]
34181b58:	9e00      	ldr	r6, [sp, #0]
34181b5a:	ea2a 0a05 	bic.w	sl, sl, r5
34181b5e:	f3c7 1500 	ubfx	r5, r7, #4, #1
34181b62:	4095      	lsls	r5, r2
34181b64:	ea45 050a 	orr.w	r5, r5, sl
34181b68:	6045      	str	r5, [r0, #4]
34181b6a:	68c5      	ldr	r5, [r0, #12]
34181b6c:	2c02      	cmp	r4, #2
34181b6e:	ea0c 0505 	and.w	r5, ip, r5
34181b72:	ea46 0605 	orr.w	r6, r6, r5
34181b76:	60c6      	str	r6, [r0, #12]
34181b78:	d18b      	bne.n	34181a92 <HAL_GPIO_Init+0x25e>
34181b7a:	690d      	ldr	r5, [r1, #16]
34181b7c:	f002 0a07 	and.w	sl, r2, #7
34181b80:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
34181b84:	fa05 f50a 	lsl.w	r5, r5, sl
34181b88:	9500      	str	r5, [sp, #0]
34181b8a:	250f      	movs	r5, #15
34181b8c:	08d6      	lsrs	r6, r2, #3
34181b8e:	00b6      	lsls	r6, r6, #2
34181b90:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
34181b94:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
34181b98:	f8d6 b020 	ldr.w	fp, [r6, #32]
34181b9c:	fa05 fa0a 	lsl.w	sl, r5, sl
34181ba0:	9d00      	ldr	r5, [sp, #0]
34181ba2:	ea2b 0b0a 	bic.w	fp, fp, sl
34181ba6:	ea45 050b 	orr.w	r5, r5, fp
34181baa:	6235      	str	r5, [r6, #32]
34181bac:	e771      	b.n	34181a92 <HAL_GPIO_Init+0x25e>
34181bae:	ea49 0404 	orr.w	r4, r9, r4
34181bb2:	e7a4      	b.n	34181afe <HAL_GPIO_Init+0x2ca>
34181bb4:	ea44 0409 	orr.w	r4, r4, r9
34181bb8:	e79a      	b.n	34181af0 <HAL_GPIO_Init+0x2bc>
34181bba:	ea44 0409 	orr.w	r4, r4, r9
34181bbe:	e790      	b.n	34181ae2 <HAL_GPIO_Init+0x2ae>
34181bc0:	ea44 0409 	orr.w	r4, r4, r9
34181bc4:	e786      	b.n	34181ad4 <HAL_GPIO_Init+0x2a0>
34181bc6:	f04f 0c05 	mov.w	ip, #5
34181bca:	fa0c f707 	lsl.w	r7, ip, r7
34181bce:	433e      	orrs	r6, r7
34181bd0:	e6c4      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181bd2:	f04f 0c03 	mov.w	ip, #3
34181bd6:	fa0c f707 	lsl.w	r7, ip, r7
34181bda:	433e      	orrs	r6, r7
34181bdc:	e6be      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181bde:	4770      	bx	lr
34181be0:	f04f 0c04 	mov.w	ip, #4
34181be4:	fa0c f707 	lsl.w	r7, ip, r7
34181be8:	433e      	orrs	r6, r7
34181bea:	e6b7      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181bec:	f04f 0c09 	mov.w	ip, #9
34181bf0:	fa0c f707 	lsl.w	r7, ip, r7
34181bf4:	433e      	orrs	r6, r7
34181bf6:	e6b1      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181bf8:	f04f 0c06 	mov.w	ip, #6
34181bfc:	fa0c f707 	lsl.w	r7, ip, r7
34181c00:	433e      	orrs	r6, r7
34181c02:	e6ab      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181c04:	f04f 0c07 	mov.w	ip, #7
34181c08:	fa0c f707 	lsl.w	r7, ip, r7
34181c0c:	433e      	orrs	r6, r7
34181c0e:	e6a5      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181c10:	f04f 0c08 	mov.w	ip, #8
34181c14:	fa0c f707 	lsl.w	r7, ip, r7
34181c18:	433e      	orrs	r6, r7
34181c1a:	e69f      	b.n	3418195c <HAL_GPIO_Init+0x128>
34181c1c:	f04f 0c0a 	mov.w	ip, #10
34181c20:	fa0c f707 	lsl.w	r7, ip, r7
34181c24:	433e      	orrs	r6, r7
34181c26:	e699      	b.n	3418195c <HAL_GPIO_Init+0x128>

34181c28 <HAL_GPIO_WritePin>:
34181c28:	b10a      	cbz	r2, 34181c2e <HAL_GPIO_WritePin+0x6>
34181c2a:	6181      	str	r1, [r0, #24]
34181c2c:	4770      	bx	lr
34181c2e:	6281      	str	r1, [r0, #40]	@ 0x28
34181c30:	4770      	bx	lr
34181c32:	bf00      	nop

34181c34 <HAL_PWREx_ConfigSupply>:
34181c34:	b538      	push	{r3, r4, r5, lr}
34181c36:	4c0b      	ldr	r4, [pc, #44]	@ (34181c64 <HAL_PWREx_ConfigSupply+0x30>)
34181c38:	6823      	ldr	r3, [r4, #0]
34181c3a:	f023 0304 	bic.w	r3, r3, #4
34181c3e:	4303      	orrs	r3, r0
34181c40:	6023      	str	r3, [r4, #0]
34181c42:	f7ff fd8b 	bl	3418175c <HAL_GetTick>
34181c46:	4605      	mov	r5, r0
34181c48:	e005      	b.n	34181c56 <HAL_PWREx_ConfigSupply+0x22>
34181c4a:	f7ff fd87 	bl	3418175c <HAL_GetTick>
34181c4e:	1b40      	subs	r0, r0, r5
34181c50:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181c54:	d804      	bhi.n	34181c60 <HAL_PWREx_ConfigSupply+0x2c>
34181c56:	6a23      	ldr	r3, [r4, #32]
34181c58:	039b      	lsls	r3, r3, #14
34181c5a:	d5f6      	bpl.n	34181c4a <HAL_PWREx_ConfigSupply+0x16>
34181c5c:	2000      	movs	r0, #0
34181c5e:	bd38      	pop	{r3, r4, r5, pc}
34181c60:	2001      	movs	r0, #1
34181c62:	bd38      	pop	{r3, r4, r5, pc}
34181c64:	56024800 	.word	0x56024800

34181c68 <HAL_PWREx_ControlVoltageScaling>:
34181c68:	b538      	push	{r3, r4, r5, lr}
34181c6a:	4c0b      	ldr	r4, [pc, #44]	@ (34181c98 <HAL_PWREx_ControlVoltageScaling+0x30>)
34181c6c:	6a23      	ldr	r3, [r4, #32]
34181c6e:	f023 0301 	bic.w	r3, r3, #1
34181c72:	4303      	orrs	r3, r0
34181c74:	6223      	str	r3, [r4, #32]
34181c76:	f7ff fd71 	bl	3418175c <HAL_GetTick>
34181c7a:	4605      	mov	r5, r0
34181c7c:	e005      	b.n	34181c8a <HAL_PWREx_ControlVoltageScaling+0x22>
34181c7e:	f7ff fd6d 	bl	3418175c <HAL_GetTick>
34181c82:	1b40      	subs	r0, r0, r5
34181c84:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181c88:	d804      	bhi.n	34181c94 <HAL_PWREx_ControlVoltageScaling+0x2c>
34181c8a:	6a23      	ldr	r3, [r4, #32]
34181c8c:	079b      	lsls	r3, r3, #30
34181c8e:	d5f6      	bpl.n	34181c7e <HAL_PWREx_ControlVoltageScaling+0x16>
34181c90:	2000      	movs	r0, #0
34181c92:	bd38      	pop	{r3, r4, r5, pc}
34181c94:	2001      	movs	r0, #1
34181c96:	bd38      	pop	{r3, r4, r5, pc}
34181c98:	56024800 	.word	0x56024800

34181c9c <RCC_IC_CheckPLLSources>:
34181c9c:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34181ca0:	d042      	beq.n	34181d28 <RCC_IC_CheckPLLSources+0x8c>
34181ca2:	d813      	bhi.n	34181ccc <RCC_IC_CheckPLLSources+0x30>
34181ca4:	2800      	cmp	r0, #0
34181ca6:	d048      	beq.n	34181d3a <RCC_IC_CheckPLLSources+0x9e>
34181ca8:	4b2e      	ldr	r3, [pc, #184]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181caa:	685a      	ldr	r2, [r3, #4]
34181cac:	0590      	lsls	r0, r2, #22
34181cae:	d554      	bpl.n	34181d5a <RCC_IC_CheckPLLSources+0xbe>
34181cb0:	2001      	movs	r0, #1
34181cb2:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181cb6:	d017      	beq.n	34181ce8 <RCC_IC_CheckPLLSources+0x4c>
34181cb8:	d81f      	bhi.n	34181cfa <RCC_IC_CheckPLLSources+0x5e>
34181cba:	b361      	cbz	r1, 34181d16 <RCC_IC_CheckPLLSources+0x7a>
34181cbc:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34181cc0:	d127      	bne.n	34181d12 <RCC_IC_CheckPLLSources+0x76>
34181cc2:	4b28      	ldr	r3, [pc, #160]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181cc4:	685a      	ldr	r2, [r3, #4]
34181cc6:	0592      	lsls	r2, r2, #22
34181cc8:	d540      	bpl.n	34181d4c <RCC_IC_CheckPLLSources+0xb0>
34181cca:	4770      	bx	lr
34181ccc:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34181cd0:	d141      	bne.n	34181d56 <RCC_IC_CheckPLLSources+0xba>
34181cd2:	4b24      	ldr	r3, [pc, #144]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181cd4:	685a      	ldr	r2, [r3, #4]
34181cd6:	0510      	lsls	r0, r2, #20
34181cd8:	d4ea      	bmi.n	34181cb0 <RCC_IC_CheckPLLSources+0x14>
34181cda:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
34181cde:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181ce2:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181ce6:	d1e7      	bne.n	34181cb8 <RCC_IC_CheckPLLSources+0x1c>
34181ce8:	4b1e      	ldr	r3, [pc, #120]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181cea:	685a      	ldr	r2, [r3, #4]
34181cec:	0551      	lsls	r1, r2, #21
34181cee:	d4ec      	bmi.n	34181cca <RCC_IC_CheckPLLSources+0x2e>
34181cf0:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
34181cf4:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181cf8:	4770      	bx	lr
34181cfa:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34181cfe:	d108      	bne.n	34181d12 <RCC_IC_CheckPLLSources+0x76>
34181d00:	4b18      	ldr	r3, [pc, #96]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181d02:	685a      	ldr	r2, [r3, #4]
34181d04:	0512      	lsls	r2, r2, #20
34181d06:	bf5c      	itt	pl
34181d08:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
34181d0c:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
34181d10:	4770      	bx	lr
34181d12:	2000      	movs	r0, #0
34181d14:	4770      	bx	lr
34181d16:	4b13      	ldr	r3, [pc, #76]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181d18:	685a      	ldr	r2, [r3, #4]
34181d1a:	05d1      	lsls	r1, r2, #23
34181d1c:	d4d5      	bmi.n	34181cca <RCC_IC_CheckPLLSources+0x2e>
34181d1e:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
34181d22:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181d26:	4770      	bx	lr
34181d28:	4b0e      	ldr	r3, [pc, #56]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181d2a:	685a      	ldr	r2, [r3, #4]
34181d2c:	0552      	lsls	r2, r2, #21
34181d2e:	d4bf      	bmi.n	34181cb0 <RCC_IC_CheckPLLSources+0x14>
34181d30:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
34181d34:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181d38:	e7bb      	b.n	34181cb2 <RCC_IC_CheckPLLSources+0x16>
34181d3a:	4b0a      	ldr	r3, [pc, #40]	@ (34181d64 <RCC_IC_CheckPLLSources+0xc8>)
34181d3c:	685a      	ldr	r2, [r3, #4]
34181d3e:	05d2      	lsls	r2, r2, #23
34181d40:	d4b6      	bmi.n	34181cb0 <RCC_IC_CheckPLLSources+0x14>
34181d42:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
34181d46:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181d4a:	e7b2      	b.n	34181cb2 <RCC_IC_CheckPLLSources+0x16>
34181d4c:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
34181d50:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181d54:	4770      	bx	lr
34181d56:	2000      	movs	r0, #0
34181d58:	e7ab      	b.n	34181cb2 <RCC_IC_CheckPLLSources+0x16>
34181d5a:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
34181d5e:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181d62:	e7a6      	b.n	34181cb2 <RCC_IC_CheckPLLSources+0x16>
34181d64:	56028000 	.word	0x56028000

34181d68 <RCC_PLL_Config>:
34181d68:	680b      	ldr	r3, [r1, #0]
34181d6a:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34181d6e:	2b02      	cmp	r3, #2
34181d70:	460c      	mov	r4, r1
34181d72:	4e66      	ldr	r6, [pc, #408]	@ (34181f0c <RCC_PLL_Config+0x1a4>)
34181d74:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 34181f20 <RCC_PLL_Config+0x1b8>
34181d78:	ea4f 1700 	mov.w	r7, r0, lsl #4
34181d7c:	d007      	beq.n	34181d8e <RCC_PLL_Config+0x26>
34181d7e:	2b03      	cmp	r3, #3
34181d80:	d06b      	beq.n	34181e5a <RCC_PLL_Config+0xf2>
34181d82:	2b01      	cmp	r3, #1
34181d84:	f000 8091 	beq.w	34181eaa <RCC_PLL_Config+0x142>
34181d88:	2000      	movs	r0, #0
34181d8a:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181d8e:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181d92:	4b5f      	ldr	r3, [pc, #380]	@ (34181f10 <RCC_PLL_Config+0x1a8>)
34181d94:	4085      	lsls	r5, r0
34181d96:	601d      	str	r5, [r3, #0]
34181d98:	f7ff fce0 	bl	3418175c <HAL_GetTick>
34181d9c:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 34181f1c <RCC_PLL_Config+0x1b4>
34181da0:	4680      	mov	r8, r0
34181da2:	e005      	b.n	34181db0 <RCC_PLL_Config+0x48>
34181da4:	f7ff fcda 	bl	3418175c <HAL_GetTick>
34181da8:	eba0 0308 	sub.w	r3, r0, r8
34181dac:	2b01      	cmp	r3, #1
34181dae:	d851      	bhi.n	34181e54 <RCC_PLL_Config+0xec>
34181db0:	f8da 3004 	ldr.w	r3, [sl, #4]
34181db4:	ea35 0303 	bics.w	r3, r5, r3
34181db8:	d0f4      	beq.n	34181da4 <RCC_PLL_Config+0x3c>
34181dba:	f857 3009 	ldr.w	r3, [r7, r9]
34181dbe:	4a55      	ldr	r2, [pc, #340]	@ (34181f14 <RCC_PLL_Config+0x1ac>)
34181dc0:	f043 0304 	orr.w	r3, r3, #4
34181dc4:	f847 3009 	str.w	r3, [r7, r9]
34181dc8:	59bb      	ldr	r3, [r7, r6]
34181dca:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181dce:	51bb      	str	r3, [r7, r6]
34181dd0:	6923      	ldr	r3, [r4, #16]
34181dd2:	68a1      	ldr	r1, [r4, #8]
34181dd4:	021b      	lsls	r3, r3, #8
34181dd6:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
34181dda:	6861      	ldr	r1, [r4, #4]
34181ddc:	59b8      	ldr	r0, [r7, r6]
34181dde:	430b      	orrs	r3, r1
34181de0:	494d      	ldr	r1, [pc, #308]	@ (34181f18 <RCC_PLL_Config+0x1b0>)
34181de2:	4001      	ands	r1, r0
34181de4:	430b      	orrs	r3, r1
34181de6:	51bb      	str	r3, [r7, r6]
34181de8:	69a3      	ldr	r3, [r4, #24]
34181dea:	f857 1009 	ldr.w	r1, [r7, r9]
34181dee:	6960      	ldr	r0, [r4, #20]
34181df0:	061b      	lsls	r3, r3, #24
34181df2:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
34181df6:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34181dfa:	430b      	orrs	r3, r1
34181dfc:	f847 3009 	str.w	r3, [r7, r9]
34181e00:	58bb      	ldr	r3, [r7, r2]
34181e02:	68e1      	ldr	r1, [r4, #12]
34181e04:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
34181e08:	430b      	orrs	r3, r1
34181e0a:	50bb      	str	r3, [r7, r2]
34181e0c:	f857 3009 	ldr.w	r3, [r7, r9]
34181e10:	f023 0308 	bic.w	r3, r3, #8
34181e14:	f847 3009 	str.w	r3, [r7, r9]
34181e18:	68e3      	ldr	r3, [r4, #12]
34181e1a:	b12b      	cbz	r3, 34181e28 <RCC_PLL_Config+0xc0>
34181e1c:	f857 3009 	ldr.w	r3, [r7, r9]
34181e20:	f043 030a 	orr.w	r3, r3, #10
34181e24:	f847 3009 	str.w	r3, [r7, r9]
34181e28:	f857 3009 	ldr.w	r3, [r7, r9]
34181e2c:	4e3b      	ldr	r6, [pc, #236]	@ (34181f1c <RCC_PLL_Config+0x1b4>)
34181e2e:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
34181e32:	f043 0301 	orr.w	r3, r3, #1
34181e36:	f847 3009 	str.w	r3, [r7, r9]
34181e3a:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
34181e3e:	f7ff fc8d 	bl	3418175c <HAL_GetTick>
34181e42:	4604      	mov	r4, r0
34181e44:	6873      	ldr	r3, [r6, #4]
34181e46:	421d      	tst	r5, r3
34181e48:	d19e      	bne.n	34181d88 <RCC_PLL_Config+0x20>
34181e4a:	f7ff fc87 	bl	3418175c <HAL_GetTick>
34181e4e:	1b00      	subs	r0, r0, r4
34181e50:	2801      	cmp	r0, #1
34181e52:	d9f7      	bls.n	34181e44 <RCC_PLL_Config+0xdc>
34181e54:	2003      	movs	r0, #3
34181e56:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181e5a:	684b      	ldr	r3, [r1, #4]
34181e5c:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34181e60:	d04e      	beq.n	34181f00 <RCC_PLL_Config+0x198>
34181e62:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181e66:	d046      	beq.n	34181ef6 <RCC_PLL_Config+0x18e>
34181e68:	2b00      	cmp	r3, #0
34181e6a:	d03e      	beq.n	34181eea <RCC_PLL_Config+0x182>
34181e6c:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181e70:	4b27      	ldr	r3, [pc, #156]	@ (34181f10 <RCC_PLL_Config+0x1a8>)
34181e72:	4085      	lsls	r5, r0
34181e74:	601d      	str	r5, [r3, #0]
34181e76:	f7ff fc71 	bl	3418175c <HAL_GetTick>
34181e7a:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 34181f1c <RCC_PLL_Config+0x1b4>
34181e7e:	4680      	mov	r8, r0
34181e80:	e005      	b.n	34181e8e <RCC_PLL_Config+0x126>
34181e82:	f7ff fc6b 	bl	3418175c <HAL_GetTick>
34181e86:	eba0 0308 	sub.w	r3, r0, r8
34181e8a:	2b01      	cmp	r3, #1
34181e8c:	d8e2      	bhi.n	34181e54 <RCC_PLL_Config+0xec>
34181e8e:	f8d9 3004 	ldr.w	r3, [r9, #4]
34181e92:	ea35 0303 	bics.w	r3, r5, r3
34181e96:	d0f4      	beq.n	34181e82 <RCC_PLL_Config+0x11a>
34181e98:	59bb      	ldr	r3, [r7, r6]
34181e9a:	6862      	ldr	r2, [r4, #4]
34181e9c:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
34181ea0:	4313      	orrs	r3, r2
34181ea2:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
34181ea6:	51bb      	str	r3, [r7, r6]
34181ea8:	e76e      	b.n	34181d88 <RCC_PLL_Config+0x20>
34181eaa:	f44f 7480 	mov.w	r4, #256	@ 0x100
34181eae:	f857 3009 	ldr.w	r3, [r7, r9]
34181eb2:	4084      	lsls	r4, r0
34181eb4:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
34181eb8:	f847 3009 	str.w	r3, [r7, r9]
34181ebc:	4b14      	ldr	r3, [pc, #80]	@ (34181f10 <RCC_PLL_Config+0x1a8>)
34181ebe:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 34181f1c <RCC_PLL_Config+0x1b4>
34181ec2:	601c      	str	r4, [r3, #0]
34181ec4:	f7ff fc4a 	bl	3418175c <HAL_GetTick>
34181ec8:	4605      	mov	r5, r0
34181eca:	e004      	b.n	34181ed6 <RCC_PLL_Config+0x16e>
34181ecc:	f7ff fc46 	bl	3418175c <HAL_GetTick>
34181ed0:	1b43      	subs	r3, r0, r5
34181ed2:	2b01      	cmp	r3, #1
34181ed4:	d8be      	bhi.n	34181e54 <RCC_PLL_Config+0xec>
34181ed6:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181eda:	ea34 0303 	bics.w	r3, r4, r3
34181ede:	d0f5      	beq.n	34181ecc <RCC_PLL_Config+0x164>
34181ee0:	59bb      	ldr	r3, [r7, r6]
34181ee2:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181ee6:	51bb      	str	r3, [r7, r6]
34181ee8:	e74e      	b.n	34181d88 <RCC_PLL_Config+0x20>
34181eea:	4b0c      	ldr	r3, [pc, #48]	@ (34181f1c <RCC_PLL_Config+0x1b4>)
34181eec:	685b      	ldr	r3, [r3, #4]
34181eee:	0719      	lsls	r1, r3, #28
34181ef0:	d4bc      	bmi.n	34181e6c <RCC_PLL_Config+0x104>
34181ef2:	2001      	movs	r0, #1
34181ef4:	e749      	b.n	34181d8a <RCC_PLL_Config+0x22>
34181ef6:	4b09      	ldr	r3, [pc, #36]	@ (34181f1c <RCC_PLL_Config+0x1b4>)
34181ef8:	685b      	ldr	r3, [r3, #4]
34181efa:	06db      	lsls	r3, r3, #27
34181efc:	d4b6      	bmi.n	34181e6c <RCC_PLL_Config+0x104>
34181efe:	e7f8      	b.n	34181ef2 <RCC_PLL_Config+0x18a>
34181f00:	4b06      	ldr	r3, [pc, #24]	@ (34181f1c <RCC_PLL_Config+0x1b4>)
34181f02:	685b      	ldr	r3, [r3, #4]
34181f04:	075a      	lsls	r2, r3, #29
34181f06:	d4b1      	bmi.n	34181e6c <RCC_PLL_Config+0x104>
34181f08:	e7f3      	b.n	34181ef2 <RCC_PLL_Config+0x18a>
34181f0a:	bf00      	nop
34181f0c:	56028080 	.word	0x56028080
34181f10:	56029000 	.word	0x56029000
34181f14:	56028084 	.word	0x56028084
34181f18:	8c0000ff 	.word	0x8c0000ff
34181f1c:	56028000 	.word	0x56028000
34181f20:	56028088 	.word	0x56028088

34181f24 <HAL_RCC_OscConfig>:
34181f24:	2800      	cmp	r0, #0
34181f26:	f000 8291 	beq.w	3418244c <HAL_RCC_OscConfig+0x528>
34181f2a:	4b9a      	ldr	r3, [pc, #616]	@ (34182194 <HAL_RCC_OscConfig+0x270>)
34181f2c:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181f30:	6a1d      	ldr	r5, [r3, #32]
34181f32:	6a1e      	ldr	r6, [r3, #32]
34181f34:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
34181f38:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34181f3c:	b083      	sub	sp, #12
34181f3e:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
34181f42:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34181f46:	4604      	mov	r4, r0
34181f48:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
34181f4c:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34181f50:	685b      	ldr	r3, [r3, #4]
34181f52:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
34181f56:	9300      	str	r3, [sp, #0]
34181f58:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
34181f5c:	9301      	str	r3, [sp, #4]
34181f5e:	6803      	ldr	r3, [r0, #0]
34181f60:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
34181f64:	07d9      	lsls	r1, r3, #31
34181f66:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
34181f6a:	d53c      	bpl.n	34181fe6 <HAL_RCC_OscConfig+0xc2>
34181f6c:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34181f70:	f000 80dd 	beq.w	3418212e <HAL_RCC_OscConfig+0x20a>
34181f74:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
34181f78:	f000 80d9 	beq.w	3418212e <HAL_RCC_OscConfig+0x20a>
34181f7c:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
34181f80:	f000 80d1 	beq.w	34182126 <HAL_RCC_OscConfig+0x202>
34181f84:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
34181f88:	f000 8276 	beq.w	34182478 <HAL_RCC_OscConfig+0x554>
34181f8c:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
34181f90:	f000 82f1 	beq.w	34182576 <HAL_RCC_OscConfig+0x652>
34181f94:	9b01      	ldr	r3, [sp, #4]
34181f96:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181f9a:	f000 82f1 	beq.w	34182580 <HAL_RCC_OscConfig+0x65c>
34181f9e:	6863      	ldr	r3, [r4, #4]
34181fa0:	2b10      	cmp	r3, #16
34181fa2:	f000 833e 	beq.w	34182622 <HAL_RCC_OscConfig+0x6fe>
34181fa6:	2b00      	cmp	r3, #0
34181fa8:	f040 827c 	bne.w	341824a4 <HAL_RCC_OscConfig+0x580>
34181fac:	2210      	movs	r2, #16
34181fae:	4b7a      	ldr	r3, [pc, #488]	@ (34182198 <HAL_RCC_OscConfig+0x274>)
34181fb0:	601a      	str	r2, [r3, #0]
34181fb2:	4a78      	ldr	r2, [pc, #480]	@ (34182194 <HAL_RCC_OscConfig+0x270>)
34181fb4:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34181fb6:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
34181fba:	6553      	str	r3, [r2, #84]	@ 0x54
34181fbc:	f7ff fbce 	bl	3418175c <HAL_GetTick>
34181fc0:	6863      	ldr	r3, [r4, #4]
34181fc2:	4681      	mov	r9, r0
34181fc4:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 34182194 <HAL_RCC_OscConfig+0x270>
34181fc8:	2b00      	cmp	r3, #0
34181fca:	f000 8266 	beq.w	3418249a <HAL_RCC_OscConfig+0x576>
34181fce:	e005      	b.n	34181fdc <HAL_RCC_OscConfig+0xb8>
34181fd0:	f7ff fbc4 	bl	3418175c <HAL_GetTick>
34181fd4:	eba0 0009 	sub.w	r0, r0, r9
34181fd8:	2864      	cmp	r0, #100	@ 0x64
34181fda:	d83c      	bhi.n	34182056 <HAL_RCC_OscConfig+0x132>
34181fdc:	f8da 3004 	ldr.w	r3, [sl, #4]
34181fe0:	06db      	lsls	r3, r3, #27
34181fe2:	d5f5      	bpl.n	34181fd0 <HAL_RCC_OscConfig+0xac>
34181fe4:	6823      	ldr	r3, [r4, #0]
34181fe6:	0799      	lsls	r1, r3, #30
34181fe8:	d439      	bmi.n	3418205e <HAL_RCC_OscConfig+0x13a>
34181fea:	06d9      	lsls	r1, r3, #27
34181fec:	d553      	bpl.n	34182096 <HAL_RCC_OscConfig+0x172>
34181fee:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34181ff2:	f000 8189 	beq.w	34182308 <HAL_RCC_OscConfig+0x3e4>
34181ff6:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
34181ffa:	f000 8185 	beq.w	34182308 <HAL_RCC_OscConfig+0x3e4>
34181ffe:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
34182002:	f000 817d 	beq.w	34182300 <HAL_RCC_OscConfig+0x3dc>
34182006:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
3418200a:	f000 830e 	beq.w	3418262a <HAL_RCC_OscConfig+0x706>
3418200e:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
34182012:	f000 8288 	beq.w	34182526 <HAL_RCC_OscConfig+0x602>
34182016:	9a01      	ldr	r2, [sp, #4]
34182018:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
3418201c:	f000 8288 	beq.w	34182530 <HAL_RCC_OscConfig+0x60c>
34182020:	69e3      	ldr	r3, [r4, #28]
34182022:	2b00      	cmp	r3, #0
34182024:	f000 832c 	beq.w	34182680 <HAL_RCC_OscConfig+0x75c>
34182028:	2204      	movs	r2, #4
3418202a:	4f5a      	ldr	r7, [pc, #360]	@ (34182194 <HAL_RCC_OscConfig+0x270>)
3418202c:	6a21      	ldr	r1, [r4, #32]
3418202e:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182030:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
34182034:	430b      	orrs	r3, r1
34182036:	647b      	str	r3, [r7, #68]	@ 0x44
34182038:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
3418203c:	f7ff fb8e 	bl	3418175c <HAL_GetTick>
34182040:	4680      	mov	r8, r0
34182042:	687b      	ldr	r3, [r7, #4]
34182044:	075a      	lsls	r2, r3, #29
34182046:	f100 8329 	bmi.w	3418269c <HAL_RCC_OscConfig+0x778>
3418204a:	f7ff fb87 	bl	3418175c <HAL_GetTick>
3418204e:	eba0 0308 	sub.w	r3, r0, r8
34182052:	2b01      	cmp	r3, #1
34182054:	d9f5      	bls.n	34182042 <HAL_RCC_OscConfig+0x11e>
34182056:	2003      	movs	r0, #3
34182058:	b003      	add	sp, #12
3418205a:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418205e:	b13d      	cbz	r5, 34182070 <HAL_RCC_OscConfig+0x14c>
34182060:	b136      	cbz	r6, 34182070 <HAL_RCC_OscConfig+0x14c>
34182062:	2f00      	cmp	r7, #0
34182064:	f040 81bd 	bne.w	341823e2 <HAL_RCC_OscConfig+0x4be>
34182068:	9a00      	ldr	r2, [sp, #0]
3418206a:	05d2      	lsls	r2, r2, #23
3418206c:	f140 81b9 	bpl.w	341823e2 <HAL_RCC_OscConfig+0x4be>
34182070:	68e2      	ldr	r2, [r4, #12]
34182072:	2a00      	cmp	r2, #0
34182074:	d05d      	beq.n	34182132 <HAL_RCC_OscConfig+0x20e>
34182076:	4947      	ldr	r1, [pc, #284]	@ (34182194 <HAL_RCC_OscConfig+0x270>)
34182078:	6920      	ldr	r0, [r4, #16]
3418207a:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
3418207c:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
34182080:	4302      	orrs	r2, r0
34182082:	648a      	str	r2, [r1, #72]	@ 0x48
34182084:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34182086:	6960      	ldr	r0, [r4, #20]
34182088:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
3418208c:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182090:	648a      	str	r2, [r1, #72]	@ 0x48
34182092:	06d9      	lsls	r1, r3, #27
34182094:	d4ab      	bmi.n	34181fee <HAL_RCC_OscConfig+0xca>
34182096:	071f      	lsls	r7, r3, #28
34182098:	d516      	bpl.n	341820c8 <HAL_RCC_OscConfig+0x1a4>
3418209a:	69a3      	ldr	r3, [r4, #24]
3418209c:	2b00      	cmp	r3, #0
3418209e:	f000 81d7 	beq.w	34182450 <HAL_RCC_OscConfig+0x52c>
341820a2:	2301      	movs	r3, #1
341820a4:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 34182194 <HAL_RCC_OscConfig+0x270>
341820a8:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
341820ac:	f7ff fb56 	bl	3418175c <HAL_GetTick>
341820b0:	4607      	mov	r7, r0
341820b2:	e004      	b.n	341820be <HAL_RCC_OscConfig+0x19a>
341820b4:	f7ff fb52 	bl	3418175c <HAL_GetTick>
341820b8:	1bc0      	subs	r0, r0, r7
341820ba:	2801      	cmp	r0, #1
341820bc:	d8cb      	bhi.n	34182056 <HAL_RCC_OscConfig+0x132>
341820be:	f8d8 3004 	ldr.w	r3, [r8, #4]
341820c2:	07d8      	lsls	r0, r3, #31
341820c4:	d5f6      	bpl.n	341820b4 <HAL_RCC_OscConfig+0x190>
341820c6:	6823      	ldr	r3, [r4, #0]
341820c8:	075a      	lsls	r2, r3, #29
341820ca:	d536      	bpl.n	3418213a <HAL_RCC_OscConfig+0x216>
341820cc:	68a3      	ldr	r3, [r4, #8]
341820ce:	2b02      	cmp	r3, #2
341820d0:	f000 824d 	beq.w	3418256e <HAL_RCC_OscConfig+0x64a>
341820d4:	2b00      	cmp	r3, #0
341820d6:	f000 8168 	beq.w	341823aa <HAL_RCC_OscConfig+0x486>
341820da:	f248 0202 	movw	r2, #32770	@ 0x8002
341820de:	4293      	cmp	r3, r2
341820e0:	f000 82eb 	beq.w	341826ba <HAL_RCC_OscConfig+0x796>
341820e4:	4a2d      	ldr	r2, [pc, #180]	@ (3418219c <HAL_RCC_OscConfig+0x278>)
341820e6:	2102      	movs	r1, #2
341820e8:	4293      	cmp	r3, r2
341820ea:	f000 82f3 	beq.w	341826d4 <HAL_RCC_OscConfig+0x7b0>
341820ee:	4a2a      	ldr	r2, [pc, #168]	@ (34182198 <HAL_RCC_OscConfig+0x274>)
341820f0:	4b28      	ldr	r3, [pc, #160]	@ (34182194 <HAL_RCC_OscConfig+0x270>)
341820f2:	6011      	str	r1, [r2, #0]
341820f4:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341820f6:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
341820fa:	641a      	str	r2, [r3, #64]	@ 0x40
341820fc:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341820fe:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182102:	641a      	str	r2, [r3, #64]	@ 0x40
34182104:	f7ff fb2a 	bl	3418175c <HAL_GetTick>
34182108:	4607      	mov	r7, r0
3418210a:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 34182194 <HAL_RCC_OscConfig+0x270>
3418210e:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182112:	079b      	lsls	r3, r3, #30
34182114:	d411      	bmi.n	3418213a <HAL_RCC_OscConfig+0x216>
34182116:	f7ff fb21 	bl	3418175c <HAL_GetTick>
3418211a:	f241 3388 	movw	r3, #5000	@ 0x1388
3418211e:	1bc0      	subs	r0, r0, r7
34182120:	4298      	cmp	r0, r3
34182122:	d9f4      	bls.n	3418210e <HAL_RCC_OscConfig+0x1ea>
34182124:	e797      	b.n	34182056 <HAL_RCC_OscConfig+0x132>
34182126:	9b00      	ldr	r3, [sp, #0]
34182128:	05da      	lsls	r2, r3, #23
3418212a:	f57f af2b 	bpl.w	34181f84 <HAL_RCC_OscConfig+0x60>
3418212e:	6863      	ldr	r3, [r4, #4]
34182130:	b9a3      	cbnz	r3, 3418215c <HAL_RCC_OscConfig+0x238>
34182132:	2001      	movs	r0, #1
34182134:	b003      	add	sp, #12
34182136:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418213a:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
3418213c:	bb82      	cbnz	r2, 341821a0 <HAL_RCC_OscConfig+0x27c>
3418213e:	6c62      	ldr	r2, [r4, #68]	@ 0x44
34182140:	2a00      	cmp	r2, #0
34182142:	d161      	bne.n	34182208 <HAL_RCC_OscConfig+0x2e4>
34182144:	6e22      	ldr	r2, [r4, #96]	@ 0x60
34182146:	2a00      	cmp	r2, #0
34182148:	f040 809c 	bne.w	34182284 <HAL_RCC_OscConfig+0x360>
3418214c:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
3418214e:	2a00      	cmp	r2, #0
34182150:	f040 80ea 	bne.w	34182328 <HAL_RCC_OscConfig+0x404>
34182154:	2000      	movs	r0, #0
34182156:	b003      	add	sp, #12
34182158:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418215c:	f7ff fafe 	bl	3418175c <HAL_GetTick>
34182160:	f8df a030 	ldr.w	sl, [pc, #48]	@ 34182194 <HAL_RCC_OscConfig+0x270>
34182164:	4681      	mov	r9, r0
34182166:	e006      	b.n	34182176 <HAL_RCC_OscConfig+0x252>
34182168:	f7ff faf8 	bl	3418175c <HAL_GetTick>
3418216c:	eba0 0009 	sub.w	r0, r0, r9
34182170:	2864      	cmp	r0, #100	@ 0x64
34182172:	f63f af70 	bhi.w	34182056 <HAL_RCC_OscConfig+0x132>
34182176:	f8da 3004 	ldr.w	r3, [sl, #4]
3418217a:	06da      	lsls	r2, r3, #27
3418217c:	d5f4      	bpl.n	34182168 <HAL_RCC_OscConfig+0x244>
3418217e:	f7ff faed 	bl	3418175c <HAL_GetTick>
34182182:	4681      	mov	r9, r0
34182184:	f7ff faea 	bl	3418175c <HAL_GetTick>
34182188:	eba0 0009 	sub.w	r0, r0, r9
3418218c:	2801      	cmp	r0, #1
3418218e:	d9f9      	bls.n	34182184 <HAL_RCC_OscConfig+0x260>
34182190:	e728      	b.n	34181fe4 <HAL_RCC_OscConfig+0xc0>
34182192:	bf00      	nop
34182194:	56028000 	.word	0x56028000
34182198:	56029000 	.word	0x56029000
3418219c:	00018002 	.word	0x00018002
341821a0:	4fb8      	ldr	r7, [pc, #736]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
341821a2:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
341821a4:	6b20      	ldr	r0, [r4, #48]	@ 0x30
341821a6:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
341821aa:	021b      	lsls	r3, r3, #8
341821ac:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341821b0:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
341821b2:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341821b6:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341821ba:	4303      	orrs	r3, r0
341821bc:	4299      	cmp	r1, r3
341821be:	f000 81e4 	beq.w	3418258a <HAL_RCC_OscConfig+0x666>
341821c2:	4bb0      	ldr	r3, [pc, #704]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
341821c4:	685b      	ldr	r3, [r3, #4]
341821c6:	4baf      	ldr	r3, [pc, #700]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
341821c8:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341821cc:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
341821d0:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341821d4:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
341821d8:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341821dc:	f000 81ad 	beq.w	3418253a <HAL_RCC_OscConfig+0x616>
341821e0:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341821e4:	d108      	bne.n	341821f8 <HAL_RCC_OscConfig+0x2d4>
341821e6:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
341821ea:	d0a2      	beq.n	34182132 <HAL_RCC_OscConfig+0x20e>
341821ec:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
341821f0:	d09f      	beq.n	34182132 <HAL_RCC_OscConfig+0x20e>
341821f2:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
341821f6:	d09c      	beq.n	34182132 <HAL_RCC_OscConfig+0x20e>
341821f8:	2000      	movs	r0, #0
341821fa:	f104 0128 	add.w	r1, r4, #40	@ 0x28
341821fe:	f7ff fdb3 	bl	34181d68 <RCC_PLL_Config>
34182202:	2800      	cmp	r0, #0
34182204:	d09b      	beq.n	3418213e <HAL_RCC_OscConfig+0x21a>
34182206:	e794      	b.n	34182132 <HAL_RCC_OscConfig+0x20e>
34182208:	4f9e      	ldr	r7, [pc, #632]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
3418220a:	6d63      	ldr	r3, [r4, #84]	@ 0x54
3418220c:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
3418220e:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
34182212:	021b      	lsls	r3, r3, #8
34182214:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182218:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418221a:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
3418221e:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182222:	4303      	orrs	r3, r0
34182224:	4299      	cmp	r1, r3
34182226:	f000 81d6 	beq.w	341825d6 <HAL_RCC_OscConfig+0x6b2>
3418222a:	4b96      	ldr	r3, [pc, #600]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
3418222c:	685b      	ldr	r3, [r3, #4]
3418222e:	4b95      	ldr	r3, [pc, #596]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
34182230:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182234:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182238:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
3418223c:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182240:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182244:	f000 817e 	beq.w	34182544 <HAL_RCC_OscConfig+0x620>
34182248:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
3418224c:	d111      	bne.n	34182272 <HAL_RCC_OscConfig+0x34e>
3418224e:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182252:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182256:	f43f af6c 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
3418225a:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
3418225e:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34182262:	f43f af66 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182266:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418226a:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418226e:	f43f af60 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182272:	2001      	movs	r0, #1
34182274:	f104 0144 	add.w	r1, r4, #68	@ 0x44
34182278:	f7ff fd76 	bl	34181d68 <RCC_PLL_Config>
3418227c:	2800      	cmp	r0, #0
3418227e:	f43f af61 	beq.w	34182144 <HAL_RCC_OscConfig+0x220>
34182282:	e756      	b.n	34182132 <HAL_RCC_OscConfig+0x20e>
34182284:	4f7f      	ldr	r7, [pc, #508]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
34182286:	6f23      	ldr	r3, [r4, #112]	@ 0x70
34182288:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
3418228a:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
3418228e:	021b      	lsls	r3, r3, #8
34182290:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182294:	6e60      	ldr	r0, [r4, #100]	@ 0x64
34182296:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
3418229a:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
3418229e:	4303      	orrs	r3, r0
341822a0:	4299      	cmp	r1, r3
341822a2:	f000 81c7 	beq.w	34182634 <HAL_RCC_OscConfig+0x710>
341822a6:	4b77      	ldr	r3, [pc, #476]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
341822a8:	685b      	ldr	r3, [r3, #4]
341822aa:	4b76      	ldr	r3, [pc, #472]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
341822ac:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341822b0:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
341822b4:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341822b8:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
341822bc:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341822c0:	f000 8147 	beq.w	34182552 <HAL_RCC_OscConfig+0x62e>
341822c4:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341822c8:	d111      	bne.n	341822ee <HAL_RCC_OscConfig+0x3ca>
341822ca:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341822ce:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
341822d2:	f43f af2e 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
341822d6:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
341822da:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341822de:	f43f af28 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
341822e2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341822e6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341822ea:	f43f af22 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
341822ee:	2002      	movs	r0, #2
341822f0:	f104 0160 	add.w	r1, r4, #96	@ 0x60
341822f4:	f7ff fd38 	bl	34181d68 <RCC_PLL_Config>
341822f8:	2800      	cmp	r0, #0
341822fa:	f43f af27 	beq.w	3418214c <HAL_RCC_OscConfig+0x228>
341822fe:	e718      	b.n	34182132 <HAL_RCC_OscConfig+0x20e>
34182300:	9a00      	ldr	r2, [sp, #0]
34182302:	05d2      	lsls	r2, r2, #23
34182304:	f57f ae7f 	bpl.w	34182006 <HAL_RCC_OscConfig+0xe2>
34182308:	69e2      	ldr	r2, [r4, #28]
3418230a:	2a00      	cmp	r2, #0
3418230c:	f43f af11 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182310:	495c      	ldr	r1, [pc, #368]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
34182312:	6a60      	ldr	r0, [r4, #36]	@ 0x24
34182314:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
34182316:	071f      	lsls	r7, r3, #28
34182318:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
3418231c:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182320:	644a      	str	r2, [r1, #68]	@ 0x44
34182322:	f57f aed1 	bpl.w	341820c8 <HAL_RCC_OscConfig+0x1a4>
34182326:	e6b8      	b.n	3418209a <HAL_RCC_OscConfig+0x176>
34182328:	4f56      	ldr	r7, [pc, #344]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
3418232a:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
3418232e:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
34182332:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
34182336:	021b      	lsls	r3, r3, #8
34182338:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
3418233c:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34182340:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182344:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182348:	4303      	orrs	r3, r0
3418234a:	4299      	cmp	r1, r3
3418234c:	f000 80bc 	beq.w	341824c8 <HAL_RCC_OscConfig+0x5a4>
34182350:	4b4c      	ldr	r3, [pc, #304]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
34182352:	685b      	ldr	r3, [r3, #4]
34182354:	4b4b      	ldr	r3, [pc, #300]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
34182356:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
3418235a:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
3418235e:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182362:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182366:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
3418236a:	f000 80f9 	beq.w	34182560 <HAL_RCC_OscConfig+0x63c>
3418236e:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182372:	d111      	bne.n	34182398 <HAL_RCC_OscConfig+0x474>
34182374:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182378:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
3418237c:	f43f aed9 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182380:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182384:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182388:	f43f aed3 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
3418238c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182390:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182394:	f43f aecd 	beq.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182398:	2003      	movs	r0, #3
3418239a:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
3418239e:	f7ff fce3 	bl	34181d68 <RCC_PLL_Config>
341823a2:	3800      	subs	r0, #0
341823a4:	bf18      	it	ne
341823a6:	2001      	movne	r0, #1
341823a8:	e6c4      	b.n	34182134 <HAL_RCC_OscConfig+0x210>
341823aa:	2202      	movs	r2, #2
341823ac:	4b36      	ldr	r3, [pc, #216]	@ (34182488 <HAL_RCC_OscConfig+0x564>)
341823ae:	4f35      	ldr	r7, [pc, #212]	@ (34182484 <HAL_RCC_OscConfig+0x560>)
341823b0:	601a      	str	r2, [r3, #0]
341823b2:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
341823b4:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
341823b8:	643b      	str	r3, [r7, #64]	@ 0x40
341823ba:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
341823bc:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
341823c0:	643b      	str	r3, [r7, #64]	@ 0x40
341823c2:	f7ff f9cb 	bl	3418175c <HAL_GetTick>
341823c6:	4680      	mov	r8, r0
341823c8:	687b      	ldr	r3, [r7, #4]
341823ca:	0798      	lsls	r0, r3, #30
341823cc:	f57f aeb5 	bpl.w	3418213a <HAL_RCC_OscConfig+0x216>
341823d0:	f7ff f9c4 	bl	3418175c <HAL_GetTick>
341823d4:	f241 3388 	movw	r3, #5000	@ 0x1388
341823d8:	eba0 0008 	sub.w	r0, r0, r8
341823dc:	4298      	cmp	r0, r3
341823de:	d9f3      	bls.n	341823c8 <HAL_RCC_OscConfig+0x4a4>
341823e0:	e639      	b.n	34182056 <HAL_RCC_OscConfig+0x132>
341823e2:	f1b8 0f00 	cmp.w	r8, #0
341823e6:	f000 8099 	beq.w	3418251c <HAL_RCC_OscConfig+0x5f8>
341823ea:	f1bb 0f00 	cmp.w	fp, #0
341823ee:	d103      	bne.n	341823f8 <HAL_RCC_OscConfig+0x4d4>
341823f0:	9a00      	ldr	r2, [sp, #0]
341823f2:	0551      	lsls	r1, r2, #21
341823f4:	f53f ae3c 	bmi.w	34182070 <HAL_RCC_OscConfig+0x14c>
341823f8:	9a01      	ldr	r2, [sp, #4]
341823fa:	b91a      	cbnz	r2, 34182404 <HAL_RCC_OscConfig+0x4e0>
341823fc:	9a00      	ldr	r2, [sp, #0]
341823fe:	0512      	lsls	r2, r2, #20
34182400:	f53f ae36 	bmi.w	34182070 <HAL_RCC_OscConfig+0x14c>
34182404:	68e3      	ldr	r3, [r4, #12]
34182406:	2b00      	cmp	r3, #0
34182408:	f000 8170 	beq.w	341826ec <HAL_RCC_OscConfig+0x7c8>
3418240c:	2308      	movs	r3, #8
3418240e:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 34182484 <HAL_RCC_OscConfig+0x560>
34182412:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
34182416:	f7ff f9a1 	bl	3418175c <HAL_GetTick>
3418241a:	4682      	mov	sl, r0
3418241c:	f8d9 3004 	ldr.w	r3, [r9, #4]
34182420:	071b      	lsls	r3, r3, #28
34182422:	f140 8171 	bpl.w	34182708 <HAL_RCC_OscConfig+0x7e4>
34182426:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
3418242a:	6922      	ldr	r2, [r4, #16]
3418242c:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
34182430:	4313      	orrs	r3, r2
34182432:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182436:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
3418243a:	6962      	ldr	r2, [r4, #20]
3418243c:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
34182440:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182444:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182448:	6823      	ldr	r3, [r4, #0]
3418244a:	e5ce      	b.n	34181fea <HAL_RCC_OscConfig+0xc6>
3418244c:	2001      	movs	r0, #1
3418244e:	4770      	bx	lr
34182450:	2201      	movs	r2, #1
34182452:	4b0d      	ldr	r3, [pc, #52]	@ (34182488 <HAL_RCC_OscConfig+0x564>)
34182454:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 34182484 <HAL_RCC_OscConfig+0x560>
34182458:	601a      	str	r2, [r3, #0]
3418245a:	f7ff f97f 	bl	3418175c <HAL_GetTick>
3418245e:	4607      	mov	r7, r0
34182460:	e005      	b.n	3418246e <HAL_RCC_OscConfig+0x54a>
34182462:	f7ff f97b 	bl	3418175c <HAL_GetTick>
34182466:	1bc0      	subs	r0, r0, r7
34182468:	2801      	cmp	r0, #1
3418246a:	f63f adf4 	bhi.w	34182056 <HAL_RCC_OscConfig+0x132>
3418246e:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182472:	07d9      	lsls	r1, r3, #31
34182474:	d4f5      	bmi.n	34182462 <HAL_RCC_OscConfig+0x53e>
34182476:	e626      	b.n	341820c6 <HAL_RCC_OscConfig+0x1a2>
34182478:	9b00      	ldr	r3, [sp, #0]
3418247a:	059b      	lsls	r3, r3, #22
3418247c:	f53f ae57 	bmi.w	3418212e <HAL_RCC_OscConfig+0x20a>
34182480:	e584      	b.n	34181f8c <HAL_RCC_OscConfig+0x68>
34182482:	bf00      	nop
34182484:	56028000 	.word	0x56028000
34182488:	56029000 	.word	0x56029000
3418248c:	f7ff f966 	bl	3418175c <HAL_GetTick>
34182490:	eba0 0009 	sub.w	r0, r0, r9
34182494:	2864      	cmp	r0, #100	@ 0x64
34182496:	f63f adde 	bhi.w	34182056 <HAL_RCC_OscConfig+0x132>
3418249a:	f8da 3004 	ldr.w	r3, [sl, #4]
3418249e:	06d8      	lsls	r0, r3, #27
341824a0:	d4f4      	bmi.n	3418248c <HAL_RCC_OscConfig+0x568>
341824a2:	e59f      	b.n	34181fe4 <HAL_RCC_OscConfig+0xc0>
341824a4:	f248 0210 	movw	r2, #32784	@ 0x8010
341824a8:	4293      	cmp	r3, r2
341824aa:	f000 813c 	beq.w	34182726 <HAL_RCC_OscConfig+0x802>
341824ae:	4aaf      	ldr	r2, [pc, #700]	@ (3418276c <HAL_RCC_OscConfig+0x848>)
341824b0:	4293      	cmp	r3, r2
341824b2:	f47f ad7b 	bne.w	34181fac <HAL_RCC_OscConfig+0x88>
341824b6:	2110      	movs	r1, #16
341824b8:	4bad      	ldr	r3, [pc, #692]	@ (34182770 <HAL_RCC_OscConfig+0x84c>)
341824ba:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
341824bc:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
341824c0:	655a      	str	r2, [r3, #84]	@ 0x54
341824c2:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341824c6:	e579      	b.n	34181fbc <HAL_RCC_OscConfig+0x98>
341824c8:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
341824cc:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
341824d0:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
341824d4:	428b      	cmp	r3, r1
341824d6:	f47f af3b 	bne.w	34182350 <HAL_RCC_OscConfig+0x42c>
341824da:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
341824de:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
341824e2:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
341824e6:	061b      	lsls	r3, r3, #24
341824e8:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341824ec:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341824f0:	4299      	cmp	r1, r3
341824f2:	f47f af2d 	bne.w	34182350 <HAL_RCC_OscConfig+0x42c>
341824f6:	687b      	ldr	r3, [r7, #4]
341824f8:	0518      	lsls	r0, r3, #20
341824fa:	f100 818d 	bmi.w	34182818 <HAL_RCC_OscConfig+0x8f4>
341824fe:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
34182502:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182506:	687b      	ldr	r3, [r7, #4]
34182508:	f040 8166 	bne.w	341827d8 <HAL_RCC_OscConfig+0x8b4>
3418250c:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182510:	f040 81be 	bne.w	34182890 <HAL_RCC_OscConfig+0x96c>
34182514:	2a01      	cmp	r2, #1
34182516:	f43f ae1d 	beq.w	34182154 <HAL_RCC_OscConfig+0x230>
3418251a:	e71b      	b.n	34182354 <HAL_RCC_OscConfig+0x430>
3418251c:	9a00      	ldr	r2, [sp, #0]
3418251e:	0590      	lsls	r0, r2, #22
34182520:	f53f ada6 	bmi.w	34182070 <HAL_RCC_OscConfig+0x14c>
34182524:	e761      	b.n	341823ea <HAL_RCC_OscConfig+0x4c6>
34182526:	9a00      	ldr	r2, [sp, #0]
34182528:	0550      	lsls	r0, r2, #21
3418252a:	f53f aeed 	bmi.w	34182308 <HAL_RCC_OscConfig+0x3e4>
3418252e:	e572      	b.n	34182016 <HAL_RCC_OscConfig+0xf2>
34182530:	9a00      	ldr	r2, [sp, #0]
34182532:	0511      	lsls	r1, r2, #20
34182534:	f57f ad74 	bpl.w	34182020 <HAL_RCC_OscConfig+0xfc>
34182538:	e6e6      	b.n	34182308 <HAL_RCC_OscConfig+0x3e4>
3418253a:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
3418253e:	f47f ae4f 	bne.w	341821e0 <HAL_RCC_OscConfig+0x2bc>
34182542:	e5f6      	b.n	34182132 <HAL_RCC_OscConfig+0x20e>
34182544:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182548:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
3418254c:	f47f ae7c 	bne.w	34182248 <HAL_RCC_OscConfig+0x324>
34182550:	e5ef      	b.n	34182132 <HAL_RCC_OscConfig+0x20e>
34182552:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182556:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
3418255a:	f47f aeb3 	bne.w	341822c4 <HAL_RCC_OscConfig+0x3a0>
3418255e:	e5e8      	b.n	34182132 <HAL_RCC_OscConfig+0x20e>
34182560:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182564:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182568:	f47f af01 	bne.w	3418236e <HAL_RCC_OscConfig+0x44a>
3418256c:	e5e1      	b.n	34182132 <HAL_RCC_OscConfig+0x20e>
3418256e:	4a80      	ldr	r2, [pc, #512]	@ (34182770 <HAL_RCC_OscConfig+0x84c>)
34182570:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182574:	e5c6      	b.n	34182104 <HAL_RCC_OscConfig+0x1e0>
34182576:	9b00      	ldr	r3, [sp, #0]
34182578:	0558      	lsls	r0, r3, #21
3418257a:	f53f add8 	bmi.w	3418212e <HAL_RCC_OscConfig+0x20a>
3418257e:	e509      	b.n	34181f94 <HAL_RCC_OscConfig+0x70>
34182580:	9b00      	ldr	r3, [sp, #0]
34182582:	0519      	lsls	r1, r3, #20
34182584:	f57f ad0b 	bpl.w	34181f9e <HAL_RCC_OscConfig+0x7a>
34182588:	e5d1      	b.n	3418212e <HAL_RCC_OscConfig+0x20a>
3418258a:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
3418258e:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34182590:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182594:	428b      	cmp	r3, r1
34182596:	f47f ae14 	bne.w	341821c2 <HAL_RCC_OscConfig+0x29e>
3418259a:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418259c:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
341825a0:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
341825a2:	061b      	lsls	r3, r3, #24
341825a4:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341825a8:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341825ac:	4299      	cmp	r1, r3
341825ae:	f47f ae08 	bne.w	341821c2 <HAL_RCC_OscConfig+0x29e>
341825b2:	687b      	ldr	r3, [r7, #4]
341825b4:	05d9      	lsls	r1, r3, #23
341825b6:	f100 80f0 	bmi.w	3418279a <HAL_RCC_OscConfig+0x876>
341825ba:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
341825be:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
341825c2:	687b      	ldr	r3, [r7, #4]
341825c4:	f040 80e3 	bne.w	3418278e <HAL_RCC_OscConfig+0x86a>
341825c8:	05d8      	lsls	r0, r3, #23
341825ca:	f100 8149 	bmi.w	34182860 <HAL_RCC_OscConfig+0x93c>
341825ce:	2a01      	cmp	r2, #1
341825d0:	f43f adb5 	beq.w	3418213e <HAL_RCC_OscConfig+0x21a>
341825d4:	e5f7      	b.n	341821c6 <HAL_RCC_OscConfig+0x2a2>
341825d6:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
341825da:	6d21      	ldr	r1, [r4, #80]	@ 0x50
341825dc:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
341825e0:	428b      	cmp	r3, r1
341825e2:	f47f ae22 	bne.w	3418222a <HAL_RCC_OscConfig+0x306>
341825e6:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
341825e8:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
341825ec:	6da0      	ldr	r0, [r4, #88]	@ 0x58
341825ee:	061b      	lsls	r3, r3, #24
341825f0:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341825f4:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341825f8:	4299      	cmp	r1, r3
341825fa:	f47f ae16 	bne.w	3418222a <HAL_RCC_OscConfig+0x306>
341825fe:	687b      	ldr	r3, [r7, #4]
34182600:	059b      	lsls	r3, r3, #22
34182602:	f100 80a4 	bmi.w	3418274e <HAL_RCC_OscConfig+0x82a>
34182606:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
3418260a:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
3418260e:	687b      	ldr	r3, [r7, #4]
34182610:	f040 8096 	bne.w	34182740 <HAL_RCC_OscConfig+0x81c>
34182614:	059f      	lsls	r7, r3, #22
34182616:	f100 811c 	bmi.w	34182852 <HAL_RCC_OscConfig+0x92e>
3418261a:	2a01      	cmp	r2, #1
3418261c:	f43f ad92 	beq.w	34182144 <HAL_RCC_OscConfig+0x220>
34182620:	e605      	b.n	3418222e <HAL_RCC_OscConfig+0x30a>
34182622:	4a53      	ldr	r2, [pc, #332]	@ (34182770 <HAL_RCC_OscConfig+0x84c>)
34182624:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182628:	e4c8      	b.n	34181fbc <HAL_RCC_OscConfig+0x98>
3418262a:	9a00      	ldr	r2, [sp, #0]
3418262c:	0597      	lsls	r7, r2, #22
3418262e:	f53f ae6b 	bmi.w	34182308 <HAL_RCC_OscConfig+0x3e4>
34182632:	e4ec      	b.n	3418200e <HAL_RCC_OscConfig+0xea>
34182634:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
34182638:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
3418263a:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
3418263e:	428b      	cmp	r3, r1
34182640:	f47f ae31 	bne.w	341822a6 <HAL_RCC_OscConfig+0x382>
34182644:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
34182646:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
3418264a:	6f60      	ldr	r0, [r4, #116]	@ 0x74
3418264c:	061b      	lsls	r3, r3, #24
3418264e:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182652:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182656:	4299      	cmp	r1, r3
34182658:	f47f ae25 	bne.w	341822a6 <HAL_RCC_OscConfig+0x382>
3418265c:	687b      	ldr	r3, [r7, #4]
3418265e:	055b      	lsls	r3, r3, #21
34182660:	f100 80c1 	bmi.w	341827e6 <HAL_RCC_OscConfig+0x8c2>
34182664:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182668:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
3418266c:	687b      	ldr	r3, [r7, #4]
3418266e:	f040 80ad 	bne.w	341827cc <HAL_RCC_OscConfig+0x8a8>
34182672:	055f      	lsls	r7, r3, #21
34182674:	f100 80ef 	bmi.w	34182856 <HAL_RCC_OscConfig+0x932>
34182678:	2a01      	cmp	r2, #1
3418267a:	f43f ad67 	beq.w	3418214c <HAL_RCC_OscConfig+0x228>
3418267e:	e614      	b.n	341822aa <HAL_RCC_OscConfig+0x386>
34182680:	2204      	movs	r2, #4
34182682:	4b3c      	ldr	r3, [pc, #240]	@ (34182774 <HAL_RCC_OscConfig+0x850>)
34182684:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 34182770 <HAL_RCC_OscConfig+0x84c>
34182688:	601a      	str	r2, [r3, #0]
3418268a:	f7ff f867 	bl	3418175c <HAL_GetTick>
3418268e:	4607      	mov	r7, r0
34182690:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182694:	075b      	lsls	r3, r3, #29
34182696:	d40a      	bmi.n	341826ae <HAL_RCC_OscConfig+0x78a>
34182698:	6823      	ldr	r3, [r4, #0]
3418269a:	e4fc      	b.n	34182096 <HAL_RCC_OscConfig+0x172>
3418269c:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
3418269e:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341826a0:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
341826a4:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
341826a8:	647b      	str	r3, [r7, #68]	@ 0x44
341826aa:	6823      	ldr	r3, [r4, #0]
341826ac:	e4f3      	b.n	34182096 <HAL_RCC_OscConfig+0x172>
341826ae:	f7ff f855 	bl	3418175c <HAL_GetTick>
341826b2:	1bc3      	subs	r3, r0, r7
341826b4:	2b01      	cmp	r3, #1
341826b6:	d9eb      	bls.n	34182690 <HAL_RCC_OscConfig+0x76c>
341826b8:	e4cd      	b.n	34182056 <HAL_RCC_OscConfig+0x132>
341826ba:	2102      	movs	r1, #2
341826bc:	4b2c      	ldr	r3, [pc, #176]	@ (34182770 <HAL_RCC_OscConfig+0x84c>)
341826be:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341826c0:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341826c4:	641a      	str	r2, [r3, #64]	@ 0x40
341826c6:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341826c8:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
341826cc:	641a      	str	r2, [r3, #64]	@ 0x40
341826ce:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341826d2:	e517      	b.n	34182104 <HAL_RCC_OscConfig+0x1e0>
341826d4:	4b26      	ldr	r3, [pc, #152]	@ (34182770 <HAL_RCC_OscConfig+0x84c>)
341826d6:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341826d8:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341826dc:	641a      	str	r2, [r3, #64]	@ 0x40
341826de:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341826e0:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
341826e4:	641a      	str	r2, [r3, #64]	@ 0x40
341826e6:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341826ea:	e50b      	b.n	34182104 <HAL_RCC_OscConfig+0x1e0>
341826ec:	2208      	movs	r2, #8
341826ee:	4b21      	ldr	r3, [pc, #132]	@ (34182774 <HAL_RCC_OscConfig+0x850>)
341826f0:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 34182770 <HAL_RCC_OscConfig+0x84c>
341826f4:	601a      	str	r2, [r3, #0]
341826f6:	f7ff f831 	bl	3418175c <HAL_GetTick>
341826fa:	4681      	mov	r9, r0
341826fc:	f8da 3004 	ldr.w	r3, [sl, #4]
34182700:	0718      	lsls	r0, r3, #28
34182702:	d409      	bmi.n	34182718 <HAL_RCC_OscConfig+0x7f4>
34182704:	6823      	ldr	r3, [r4, #0]
34182706:	e470      	b.n	34181fea <HAL_RCC_OscConfig+0xc6>
34182708:	f7ff f828 	bl	3418175c <HAL_GetTick>
3418270c:	eba0 030a 	sub.w	r3, r0, sl
34182710:	2b01      	cmp	r3, #1
34182712:	f67f ae83 	bls.w	3418241c <HAL_RCC_OscConfig+0x4f8>
34182716:	e49e      	b.n	34182056 <HAL_RCC_OscConfig+0x132>
34182718:	f7ff f820 	bl	3418175c <HAL_GetTick>
3418271c:	eba0 0309 	sub.w	r3, r0, r9
34182720:	2b01      	cmp	r3, #1
34182722:	d9eb      	bls.n	341826fc <HAL_RCC_OscConfig+0x7d8>
34182724:	e497      	b.n	34182056 <HAL_RCC_OscConfig+0x132>
34182726:	2110      	movs	r1, #16
34182728:	4b11      	ldr	r3, [pc, #68]	@ (34182770 <HAL_RCC_OscConfig+0x84c>)
3418272a:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
3418272c:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182730:	655a      	str	r2, [r3, #84]	@ 0x54
34182732:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182734:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182738:	655a      	str	r2, [r3, #84]	@ 0x54
3418273a:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
3418273e:	e43d      	b.n	34181fbc <HAL_RCC_OscConfig+0x98>
34182740:	0598      	lsls	r0, r3, #22
34182742:	f100 8081 	bmi.w	34182848 <HAL_RCC_OscConfig+0x924>
34182746:	2a03      	cmp	r2, #3
34182748:	f43f acfc 	beq.w	34182144 <HAL_RCC_OscConfig+0x220>
3418274c:	e56f      	b.n	3418222e <HAL_RCC_OscConfig+0x30a>
3418274e:	687b      	ldr	r3, [r7, #4]
34182750:	0599      	lsls	r1, r3, #22
34182752:	f100 808a 	bmi.w	3418286a <HAL_RCC_OscConfig+0x946>
34182756:	2a02      	cmp	r2, #2
34182758:	f47f ad69 	bne.w	3418222e <HAL_RCC_OscConfig+0x30a>
3418275c:	f44f 7300 	mov.w	r3, #512	@ 0x200
34182760:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182764:	f7fe fffa 	bl	3418175c <HAL_GetTick>
34182768:	4680      	mov	r8, r0
3418276a:	e00c      	b.n	34182786 <HAL_RCC_OscConfig+0x862>
3418276c:	00018010 	.word	0x00018010
34182770:	56028000 	.word	0x56028000
34182774:	56029000 	.word	0x56029000
34182778:	f7fe fff0 	bl	3418175c <HAL_GetTick>
3418277c:	eba0 0008 	sub.w	r0, r0, r8
34182780:	2801      	cmp	r0, #1
34182782:	f63f acd6 	bhi.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182786:	687b      	ldr	r3, [r7, #4]
34182788:	059a      	lsls	r2, r3, #22
3418278a:	d5f5      	bpl.n	34182778 <HAL_RCC_OscConfig+0x854>
3418278c:	e4da      	b.n	34182144 <HAL_RCC_OscConfig+0x220>
3418278e:	05d9      	lsls	r1, r3, #23
34182790:	d46d      	bmi.n	3418286e <HAL_RCC_OscConfig+0x94a>
34182792:	2a03      	cmp	r2, #3
34182794:	f43f acd3 	beq.w	3418213e <HAL_RCC_OscConfig+0x21a>
34182798:	e515      	b.n	341821c6 <HAL_RCC_OscConfig+0x2a2>
3418279a:	687b      	ldr	r3, [r7, #4]
3418279c:	05db      	lsls	r3, r3, #23
3418279e:	d468      	bmi.n	34182872 <HAL_RCC_OscConfig+0x94e>
341827a0:	2a02      	cmp	r2, #2
341827a2:	f47f ad10 	bne.w	341821c6 <HAL_RCC_OscConfig+0x2a2>
341827a6:	f44f 7380 	mov.w	r3, #256	@ 0x100
341827aa:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341827ae:	f7fe ffd5 	bl	3418175c <HAL_GetTick>
341827b2:	4680      	mov	r8, r0
341827b4:	e006      	b.n	341827c4 <HAL_RCC_OscConfig+0x8a0>
341827b6:	f7fe ffd1 	bl	3418175c <HAL_GetTick>
341827ba:	eba0 0008 	sub.w	r0, r0, r8
341827be:	2801      	cmp	r0, #1
341827c0:	f63f acb7 	bhi.w	34182132 <HAL_RCC_OscConfig+0x20e>
341827c4:	687b      	ldr	r3, [r7, #4]
341827c6:	05da      	lsls	r2, r3, #23
341827c8:	d5f5      	bpl.n	341827b6 <HAL_RCC_OscConfig+0x892>
341827ca:	e4b8      	b.n	3418213e <HAL_RCC_OscConfig+0x21a>
341827cc:	0558      	lsls	r0, r3, #21
341827ce:	d452      	bmi.n	34182876 <HAL_RCC_OscConfig+0x952>
341827d0:	2a03      	cmp	r2, #3
341827d2:	f43f acbb 	beq.w	3418214c <HAL_RCC_OscConfig+0x228>
341827d6:	e568      	b.n	341822aa <HAL_RCC_OscConfig+0x386>
341827d8:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341827dc:	d14f      	bne.n	3418287e <HAL_RCC_OscConfig+0x95a>
341827de:	2a03      	cmp	r2, #3
341827e0:	f43f acb8 	beq.w	34182154 <HAL_RCC_OscConfig+0x230>
341827e4:	e5b6      	b.n	34182354 <HAL_RCC_OscConfig+0x430>
341827e6:	687b      	ldr	r3, [r7, #4]
341827e8:	0559      	lsls	r1, r3, #21
341827ea:	d446      	bmi.n	3418287a <HAL_RCC_OscConfig+0x956>
341827ec:	2a02      	cmp	r2, #2
341827ee:	f47f ad5c 	bne.w	341822aa <HAL_RCC_OscConfig+0x386>
341827f2:	f44f 6380 	mov.w	r3, #1024	@ 0x400
341827f6:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341827fa:	f7fe ffaf 	bl	3418175c <HAL_GetTick>
341827fe:	4680      	mov	r8, r0
34182800:	e006      	b.n	34182810 <HAL_RCC_OscConfig+0x8ec>
34182802:	f7fe ffab 	bl	3418175c <HAL_GetTick>
34182806:	eba0 0008 	sub.w	r0, r0, r8
3418280a:	2801      	cmp	r0, #1
3418280c:	f63f ac91 	bhi.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182810:	687b      	ldr	r3, [r7, #4]
34182812:	055b      	lsls	r3, r3, #21
34182814:	d5f5      	bpl.n	34182802 <HAL_RCC_OscConfig+0x8de>
34182816:	e499      	b.n	3418214c <HAL_RCC_OscConfig+0x228>
34182818:	687b      	ldr	r3, [r7, #4]
3418281a:	0519      	lsls	r1, r3, #20
3418281c:	d436      	bmi.n	3418288c <HAL_RCC_OscConfig+0x968>
3418281e:	2a02      	cmp	r2, #2
34182820:	f47f ad98 	bne.w	34182354 <HAL_RCC_OscConfig+0x430>
34182824:	f44f 6300 	mov.w	r3, #2048	@ 0x800
34182828:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
3418282c:	f7fe ff96 	bl	3418175c <HAL_GetTick>
34182830:	4604      	mov	r4, r0
34182832:	e005      	b.n	34182840 <HAL_RCC_OscConfig+0x91c>
34182834:	f7fe ff92 	bl	3418175c <HAL_GetTick>
34182838:	1b00      	subs	r0, r0, r4
3418283a:	2801      	cmp	r0, #1
3418283c:	f63f ac79 	bhi.w	34182132 <HAL_RCC_OscConfig+0x20e>
34182840:	687b      	ldr	r3, [r7, #4]
34182842:	051b      	lsls	r3, r3, #20
34182844:	d5f6      	bpl.n	34182834 <HAL_RCC_OscConfig+0x910>
34182846:	e485      	b.n	34182154 <HAL_RCC_OscConfig+0x230>
34182848:	2303      	movs	r3, #3
3418284a:	429a      	cmp	r2, r3
3418284c:	f43f ac7a 	beq.w	34182144 <HAL_RCC_OscConfig+0x220>
34182850:	e4ed      	b.n	3418222e <HAL_RCC_OscConfig+0x30a>
34182852:	2301      	movs	r3, #1
34182854:	e7f9      	b.n	3418284a <HAL_RCC_OscConfig+0x926>
34182856:	2301      	movs	r3, #1
34182858:	429a      	cmp	r2, r3
3418285a:	f43f ac77 	beq.w	3418214c <HAL_RCC_OscConfig+0x228>
3418285e:	e524      	b.n	341822aa <HAL_RCC_OscConfig+0x386>
34182860:	2301      	movs	r3, #1
34182862:	429a      	cmp	r2, r3
34182864:	f43f ac6b 	beq.w	3418213e <HAL_RCC_OscConfig+0x21a>
34182868:	e4ad      	b.n	341821c6 <HAL_RCC_OscConfig+0x2a2>
3418286a:	2302      	movs	r3, #2
3418286c:	e7ed      	b.n	3418284a <HAL_RCC_OscConfig+0x926>
3418286e:	2303      	movs	r3, #3
34182870:	e7f7      	b.n	34182862 <HAL_RCC_OscConfig+0x93e>
34182872:	2302      	movs	r3, #2
34182874:	e7f5      	b.n	34182862 <HAL_RCC_OscConfig+0x93e>
34182876:	2303      	movs	r3, #3
34182878:	e7ee      	b.n	34182858 <HAL_RCC_OscConfig+0x934>
3418287a:	2302      	movs	r3, #2
3418287c:	e7ec      	b.n	34182858 <HAL_RCC_OscConfig+0x934>
3418287e:	2303      	movs	r3, #3
34182880:	429a      	cmp	r2, r3
34182882:	f04f 0000 	mov.w	r0, #0
34182886:	f43f ac55 	beq.w	34182134 <HAL_RCC_OscConfig+0x210>
3418288a:	e563      	b.n	34182354 <HAL_RCC_OscConfig+0x430>
3418288c:	2302      	movs	r3, #2
3418288e:	e7f7      	b.n	34182880 <HAL_RCC_OscConfig+0x95c>
34182890:	2301      	movs	r3, #1
34182892:	e7f5      	b.n	34182880 <HAL_RCC_OscConfig+0x95c>

34182894 <HAL_RCC_GetCpuClockFreq>:
34182894:	4a22      	ldr	r2, [pc, #136]	@ (34182920 <HAL_RCC_GetCpuClockFreq+0x8c>)
34182896:	6a13      	ldr	r3, [r2, #32]
34182898:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
3418289c:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341828a0:	d01e      	beq.n	341828e0 <HAL_RCC_GetCpuClockFreq+0x4c>
341828a2:	d805      	bhi.n	341828b0 <HAL_RCC_GetCpuClockFreq+0x1c>
341828a4:	b1f3      	cbz	r3, 341828e4 <HAL_RCC_GetCpuClockFreq+0x50>
341828a6:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341828a8:	059b      	lsls	r3, r3, #22
341828aa:	d523      	bpl.n	341828f4 <HAL_RCC_GetCpuClockFreq+0x60>
341828ac:	481d      	ldr	r0, [pc, #116]	@ (34182924 <HAL_RCC_GetCpuClockFreq+0x90>)
341828ae:	4770      	bx	lr
341828b0:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341828b4:	d11c      	bne.n	341828f0 <HAL_RCC_GetCpuClockFreq+0x5c>
341828b6:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
341828ba:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341828be:	f3c0 4007 	ubfx	r0, r0, #16, #8
341828c2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341828c6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341828ca:	b510      	push	{r4, lr}
341828cc:	f100 0401 	add.w	r4, r0, #1
341828d0:	d01a      	beq.n	34182908 <HAL_RCC_GetCpuClockFreq+0x74>
341828d2:	d811      	bhi.n	341828f8 <HAL_RCC_GetCpuClockFreq+0x64>
341828d4:	b1fb      	cbz	r3, 34182916 <HAL_RCC_GetCpuClockFreq+0x82>
341828d6:	f002 fae5 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341828da:	fbb0 f0f4 	udiv	r0, r0, r4
341828de:	bd10      	pop	{r4, pc}
341828e0:	4811      	ldr	r0, [pc, #68]	@ (34182928 <HAL_RCC_GetCpuClockFreq+0x94>)
341828e2:	4770      	bx	lr
341828e4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341828e6:	4811      	ldr	r0, [pc, #68]	@ (3418292c <HAL_RCC_GetCpuClockFreq+0x98>)
341828e8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341828ec:	40d8      	lsrs	r0, r3
341828ee:	4770      	bx	lr
341828f0:	2000      	movs	r0, #0
341828f2:	4770      	bx	lr
341828f4:	480e      	ldr	r0, [pc, #56]	@ (34182930 <HAL_RCC_GetCpuClockFreq+0x9c>)
341828f6:	4770      	bx	lr
341828f8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341828fc:	d109      	bne.n	34182912 <HAL_RCC_GetCpuClockFreq+0x7e>
341828fe:	f002 fc45 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34182902:	fbb0 f0f4 	udiv	r0, r0, r4
34182906:	bd10      	pop	{r4, pc}
34182908:	f002 fb86 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
3418290c:	fbb0 f0f4 	udiv	r0, r0, r4
34182910:	bd10      	pop	{r4, pc}
34182912:	2000      	movs	r0, #0
34182914:	bd10      	pop	{r4, pc}
34182916:	f002 fa0b 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
3418291a:	fbb0 f0f4 	udiv	r0, r0, r4
3418291e:	bd10      	pop	{r4, pc}
34182920:	56028000 	.word	0x56028000
34182924:	00f42400 	.word	0x00f42400
34182928:	02dc6c00 	.word	0x02dc6c00
3418292c:	03d09000 	.word	0x03d09000
34182930:	003d0900 	.word	0x003d0900

34182934 <HAL_RCC_ClockConfig>:
34182934:	2800      	cmp	r0, #0
34182936:	f000 811b 	beq.w	34182b70 <HAL_RCC_ClockConfig+0x23c>
3418293a:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418293e:	6803      	ldr	r3, [r0, #0]
34182940:	4604      	mov	r4, r0
34182942:	f013 0108 	ands.w	r1, r3, #8
34182946:	d00b      	beq.n	34182960 <HAL_RCC_ClockConfig+0x2c>
34182948:	4896      	ldr	r0, [pc, #600]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
3418294a:	6925      	ldr	r5, [r4, #16]
3418294c:	6a42      	ldr	r2, [r0, #36]	@ 0x24
3418294e:	f002 0207 	and.w	r2, r2, #7
34182952:	4295      	cmp	r5, r2
34182954:	d904      	bls.n	34182960 <HAL_RCC_ClockConfig+0x2c>
34182956:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34182958:	f022 0207 	bic.w	r2, r2, #7
3418295c:	432a      	orrs	r2, r5
3418295e:	6242      	str	r2, [r0, #36]	@ 0x24
34182960:	f013 0010 	ands.w	r0, r3, #16
34182964:	d00b      	beq.n	3418297e <HAL_RCC_ClockConfig+0x4a>
34182966:	4d8f      	ldr	r5, [pc, #572]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182968:	6966      	ldr	r6, [r4, #20]
3418296a:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
3418296c:	f002 0270 	and.w	r2, r2, #112	@ 0x70
34182970:	4296      	cmp	r6, r2
34182972:	d904      	bls.n	3418297e <HAL_RCC_ClockConfig+0x4a>
34182974:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34182976:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
3418297a:	4332      	orrs	r2, r6
3418297c:	626a      	str	r2, [r5, #36]	@ 0x24
3418297e:	f013 0520 	ands.w	r5, r3, #32
34182982:	d00b      	beq.n	3418299c <HAL_RCC_ClockConfig+0x68>
34182984:	4e87      	ldr	r6, [pc, #540]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182986:	69a7      	ldr	r7, [r4, #24]
34182988:	6a72      	ldr	r2, [r6, #36]	@ 0x24
3418298a:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
3418298e:	4297      	cmp	r7, r2
34182990:	d904      	bls.n	3418299c <HAL_RCC_ClockConfig+0x68>
34182992:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34182994:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
34182998:	433a      	orrs	r2, r7
3418299a:	6272      	str	r2, [r6, #36]	@ 0x24
3418299c:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
341829a0:	d00d      	beq.n	341829be <HAL_RCC_ClockConfig+0x8a>
341829a2:	4f80      	ldr	r7, [pc, #512]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
341829a4:	f8d4 c01c 	ldr.w	ip, [r4, #28]
341829a8:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341829aa:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
341829ae:	4594      	cmp	ip, r2
341829b0:	d905      	bls.n	341829be <HAL_RCC_ClockConfig+0x8a>
341829b2:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341829b4:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
341829b8:	ea42 020c 	orr.w	r2, r2, ip
341829bc:	627a      	str	r2, [r7, #36]	@ 0x24
341829be:	075f      	lsls	r7, r3, #29
341829c0:	d53e      	bpl.n	34182a40 <HAL_RCC_ClockConfig+0x10c>
341829c2:	4f78      	ldr	r7, [pc, #480]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
341829c4:	f8d4 c00c 	ldr.w	ip, [r4, #12]
341829c8:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341829ca:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
341829ce:	4594      	cmp	ip, r2
341829d0:	d905      	bls.n	341829de <HAL_RCC_ClockConfig+0xaa>
341829d2:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341829d4:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
341829d8:	ea42 020c 	orr.w	r2, r2, ip
341829dc:	627a      	str	r2, [r7, #36]	@ 0x24
341829de:	07df      	lsls	r7, r3, #31
341829e0:	d46c      	bmi.n	34182abc <HAL_RCC_ClockConfig+0x188>
341829e2:	079b      	lsls	r3, r3, #30
341829e4:	f140 80a2 	bpl.w	34182b2c <HAL_RCC_ClockConfig+0x1f8>
341829e8:	68a6      	ldr	r6, [r4, #8]
341829ea:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
341829ee:	f000 80ac 	beq.w	34182b4a <HAL_RCC_ClockConfig+0x216>
341829f2:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
341829f6:	f000 80db 	beq.w	34182bb0 <HAL_RCC_ClockConfig+0x27c>
341829fa:	4b6a      	ldr	r3, [pc, #424]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
341829fc:	685b      	ldr	r3, [r3, #4]
341829fe:	2e00      	cmp	r6, #0
34182a00:	f040 80b8 	bne.w	34182b74 <HAL_RCC_ClockConfig+0x240>
34182a04:	0718      	lsls	r0, r3, #28
34182a06:	f140 80a5 	bpl.w	34182b54 <HAL_RCC_ClockConfig+0x220>
34182a0a:	4d66      	ldr	r5, [pc, #408]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182a0c:	f241 3788 	movw	r7, #5000	@ 0x1388
34182a10:	6a2b      	ldr	r3, [r5, #32]
34182a12:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34182a16:	4333      	orrs	r3, r6
34182a18:	622b      	str	r3, [r5, #32]
34182a1a:	f7fe fe9f 	bl	3418175c <HAL_GetTick>
34182a1e:	4606      	mov	r6, r0
34182a20:	e005      	b.n	34182a2e <HAL_RCC_ClockConfig+0xfa>
34182a22:	f7fe fe9b 	bl	3418175c <HAL_GetTick>
34182a26:	1b80      	subs	r0, r0, r6
34182a28:	42b8      	cmp	r0, r7
34182a2a:	f200 8099 	bhi.w	34182b60 <HAL_RCC_ClockConfig+0x22c>
34182a2e:	6a2b      	ldr	r3, [r5, #32]
34182a30:	68a2      	ldr	r2, [r4, #8]
34182a32:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182a36:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34182a3a:	d1f2      	bne.n	34182a22 <HAL_RCC_ClockConfig+0xee>
34182a3c:	6823      	ldr	r3, [r4, #0]
34182a3e:	e06b      	b.n	34182b18 <HAL_RCC_ClockConfig+0x1e4>
34182a40:	07da      	lsls	r2, r3, #31
34182a42:	d43b      	bmi.n	34182abc <HAL_RCC_ClockConfig+0x188>
34182a44:	079b      	lsls	r3, r3, #30
34182a46:	d4cf      	bmi.n	341829e8 <HAL_RCC_ClockConfig+0xb4>
34182a48:	b159      	cbz	r1, 34182a62 <HAL_RCC_ClockConfig+0x12e>
34182a4a:	4a56      	ldr	r2, [pc, #344]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182a4c:	6921      	ldr	r1, [r4, #16]
34182a4e:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a50:	f003 0307 	and.w	r3, r3, #7
34182a54:	4299      	cmp	r1, r3
34182a56:	d204      	bcs.n	34182a62 <HAL_RCC_ClockConfig+0x12e>
34182a58:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a5a:	f023 0307 	bic.w	r3, r3, #7
34182a5e:	430b      	orrs	r3, r1
34182a60:	6253      	str	r3, [r2, #36]	@ 0x24
34182a62:	b158      	cbz	r0, 34182a7c <HAL_RCC_ClockConfig+0x148>
34182a64:	4a4f      	ldr	r2, [pc, #316]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182a66:	6961      	ldr	r1, [r4, #20]
34182a68:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a6a:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34182a6e:	4299      	cmp	r1, r3
34182a70:	d204      	bcs.n	34182a7c <HAL_RCC_ClockConfig+0x148>
34182a72:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a74:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
34182a78:	430b      	orrs	r3, r1
34182a7a:	6253      	str	r3, [r2, #36]	@ 0x24
34182a7c:	b15d      	cbz	r5, 34182a96 <HAL_RCC_ClockConfig+0x162>
34182a7e:	4a49      	ldr	r2, [pc, #292]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182a80:	69a1      	ldr	r1, [r4, #24]
34182a82:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a84:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
34182a88:	4299      	cmp	r1, r3
34182a8a:	d204      	bcs.n	34182a96 <HAL_RCC_ClockConfig+0x162>
34182a8c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a8e:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
34182a92:	430b      	orrs	r3, r1
34182a94:	6253      	str	r3, [r2, #36]	@ 0x24
34182a96:	b15e      	cbz	r6, 34182ab0 <HAL_RCC_ClockConfig+0x17c>
34182a98:	4a42      	ldr	r2, [pc, #264]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182a9a:	69e1      	ldr	r1, [r4, #28]
34182a9c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a9e:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
34182aa2:	4299      	cmp	r1, r3
34182aa4:	d204      	bcs.n	34182ab0 <HAL_RCC_ClockConfig+0x17c>
34182aa6:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182aa8:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
34182aac:	430b      	orrs	r3, r1
34182aae:	6253      	str	r3, [r2, #36]	@ 0x24
34182ab0:	4b3d      	ldr	r3, [pc, #244]	@ (34182ba8 <HAL_RCC_ClockConfig+0x274>)
34182ab2:	6818      	ldr	r0, [r3, #0]
34182ab4:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34182ab8:	f7fe be0c 	b.w	341816d4 <HAL_InitTick>
34182abc:	6866      	ldr	r6, [r4, #4]
34182abe:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
34182ac2:	d050      	beq.n	34182b66 <HAL_RCC_ClockConfig+0x232>
34182ac4:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
34182ac8:	d057      	beq.n	34182b7a <HAL_RCC_ClockConfig+0x246>
34182aca:	4b36      	ldr	r3, [pc, #216]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182acc:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
34182ad0:	685b      	ldr	r3, [r3, #4]
34182ad2:	d042      	beq.n	34182b5a <HAL_RCC_ClockConfig+0x226>
34182ad4:	071f      	lsls	r7, r3, #28
34182ad6:	d53d      	bpl.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182ad8:	4d32      	ldr	r5, [pc, #200]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182ada:	f241 3788 	movw	r7, #5000	@ 0x1388
34182ade:	6a2b      	ldr	r3, [r5, #32]
34182ae0:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
34182ae4:	4333      	orrs	r3, r6
34182ae6:	622b      	str	r3, [r5, #32]
34182ae8:	f7fe fe38 	bl	3418175c <HAL_GetTick>
34182aec:	4606      	mov	r6, r0
34182aee:	e004      	b.n	34182afa <HAL_RCC_ClockConfig+0x1c6>
34182af0:	f7fe fe34 	bl	3418175c <HAL_GetTick>
34182af4:	1b80      	subs	r0, r0, r6
34182af6:	42b8      	cmp	r0, r7
34182af8:	d832      	bhi.n	34182b60 <HAL_RCC_ClockConfig+0x22c>
34182afa:	6a2b      	ldr	r3, [r5, #32]
34182afc:	6862      	ldr	r2, [r4, #4]
34182afe:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34182b02:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34182b06:	d1f3      	bne.n	34182af0 <HAL_RCC_ClockConfig+0x1bc>
34182b08:	f7ff fec4 	bl	34182894 <HAL_RCC_GetCpuClockFreq>
34182b0c:	6823      	ldr	r3, [r4, #0]
34182b0e:	4a27      	ldr	r2, [pc, #156]	@ (34182bac <HAL_RCC_ClockConfig+0x278>)
34182b10:	079e      	lsls	r6, r3, #30
34182b12:	6010      	str	r0, [r2, #0]
34182b14:	f53f af68 	bmi.w	341829e8 <HAL_RCC_ClockConfig+0xb4>
34182b18:	075a      	lsls	r2, r3, #29
34182b1a:	f003 0108 	and.w	r1, r3, #8
34182b1e:	f003 0010 	and.w	r0, r3, #16
34182b22:	f003 0520 	and.w	r5, r3, #32
34182b26:	f003 0640 	and.w	r6, r3, #64	@ 0x40
34182b2a:	d58d      	bpl.n	34182a48 <HAL_RCC_ClockConfig+0x114>
34182b2c:	4a1d      	ldr	r2, [pc, #116]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182b2e:	68e7      	ldr	r7, [r4, #12]
34182b30:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182b32:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
34182b36:	429f      	cmp	r7, r3
34182b38:	d286      	bcs.n	34182a48 <HAL_RCC_ClockConfig+0x114>
34182b3a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182b3c:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
34182b40:	433b      	orrs	r3, r7
34182b42:	6253      	str	r3, [r2, #36]	@ 0x24
34182b44:	2900      	cmp	r1, #0
34182b46:	d08c      	beq.n	34182a62 <HAL_RCC_ClockConfig+0x12e>
34182b48:	e77f      	b.n	34182a4a <HAL_RCC_ClockConfig+0x116>
34182b4a:	4b16      	ldr	r3, [pc, #88]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182b4c:	685b      	ldr	r3, [r3, #4]
34182b4e:	06dd      	lsls	r5, r3, #27
34182b50:	f53f af5b 	bmi.w	34182a0a <HAL_RCC_ClockConfig+0xd6>
34182b54:	2001      	movs	r0, #1
34182b56:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34182b5a:	075b      	lsls	r3, r3, #29
34182b5c:	d4bc      	bmi.n	34182ad8 <HAL_RCC_ClockConfig+0x1a4>
34182b5e:	e7f9      	b.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182b60:	2003      	movs	r0, #3
34182b62:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34182b66:	4b0f      	ldr	r3, [pc, #60]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182b68:	685b      	ldr	r3, [r3, #4]
34182b6a:	06da      	lsls	r2, r3, #27
34182b6c:	d4b4      	bmi.n	34182ad8 <HAL_RCC_ClockConfig+0x1a4>
34182b6e:	e7f1      	b.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182b70:	2001      	movs	r0, #1
34182b72:	4770      	bx	lr
34182b74:	0759      	lsls	r1, r3, #29
34182b76:	d5ed      	bpl.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182b78:	e747      	b.n	34182a0a <HAL_RCC_ClockConfig+0xd6>
34182b7a:	4f0a      	ldr	r7, [pc, #40]	@ (34182ba4 <HAL_RCC_ClockConfig+0x270>)
34182b7c:	6a25      	ldr	r5, [r4, #32]
34182b7e:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
34182b82:	4629      	mov	r1, r5
34182b84:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182b88:	f7ff f888 	bl	34181c9c <RCC_IC_CheckPLLSources>
34182b8c:	2801      	cmp	r0, #1
34182b8e:	d1e1      	bne.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182b90:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34182b92:	3b01      	subs	r3, #1
34182b94:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
34182b98:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
34182b9c:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
34182ba0:	e79a      	b.n	34182ad8 <HAL_RCC_ClockConfig+0x1a4>
34182ba2:	bf00      	nop
34182ba4:	56028000 	.word	0x56028000
34182ba8:	341c09fc 	.word	0x341c09fc
34182bac:	341c0a00 	.word	0x341c0a00
34182bb0:	4d1b      	ldr	r5, [pc, #108]	@ (34182c20 <HAL_RCC_ClockConfig+0x2ec>)
34182bb2:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
34182bb4:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
34182bb8:	4639      	mov	r1, r7
34182bba:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182bbe:	f7ff f86d 	bl	34181c9c <RCC_IC_CheckPLLSources>
34182bc2:	2801      	cmp	r0, #1
34182bc4:	d1c6      	bne.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182bc6:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
34182bca:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
34182bce:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182bd2:	4641      	mov	r1, r8
34182bd4:	f7ff f862 	bl	34181c9c <RCC_IC_CheckPLLSources>
34182bd8:	2801      	cmp	r0, #1
34182bda:	d1bb      	bne.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182bdc:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
34182be0:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
34182be4:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182be8:	4649      	mov	r1, r9
34182bea:	f7ff f857 	bl	34181c9c <RCC_IC_CheckPLLSources>
34182bee:	2801      	cmp	r0, #1
34182bf0:	d1b0      	bne.n	34182b54 <HAL_RCC_ClockConfig+0x220>
34182bf2:	f240 4222 	movw	r2, #1058	@ 0x422
34182bf6:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
34182bf8:	3b01      	subs	r3, #1
34182bfa:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
34182bfe:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
34182c02:	6b63      	ldr	r3, [r4, #52]	@ 0x34
34182c04:	3b01      	subs	r3, #1
34182c06:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
34182c0a:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
34182c0e:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
34182c10:	3b01      	subs	r3, #1
34182c12:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
34182c16:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
34182c1a:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
34182c1e:	e6f4      	b.n	34182a0a <HAL_RCC_ClockConfig+0xd6>
34182c20:	56028000 	.word	0x56028000

34182c24 <HAL_RCC_GetSysClockFreq>:
34182c24:	4a22      	ldr	r2, [pc, #136]	@ (34182cb0 <HAL_RCC_GetSysClockFreq+0x8c>)
34182c26:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
34182c2a:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
34182c2e:	6a13      	ldr	r3, [r2, #32]
34182c30:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182c34:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182c38:	d01a      	beq.n	34182c70 <HAL_RCC_GetSysClockFreq+0x4c>
34182c3a:	d805      	bhi.n	34182c48 <HAL_RCC_GetSysClockFreq+0x24>
34182c3c:	b1d3      	cbz	r3, 34182c74 <HAL_RCC_GetSysClockFreq+0x50>
34182c3e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182c40:	059b      	lsls	r3, r3, #22
34182c42:	d51f      	bpl.n	34182c84 <HAL_RCC_GetSysClockFreq+0x60>
34182c44:	481b      	ldr	r0, [pc, #108]	@ (34182cb4 <HAL_RCC_GetSysClockFreq+0x90>)
34182c46:	4770      	bx	lr
34182c48:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182c4c:	d118      	bne.n	34182c80 <HAL_RCC_GetSysClockFreq+0x5c>
34182c4e:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182c52:	f3c0 4007 	ubfx	r0, r0, #16, #8
34182c56:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182c5a:	b510      	push	{r4, lr}
34182c5c:	f100 0401 	add.w	r4, r0, #1
34182c60:	d01a      	beq.n	34182c98 <HAL_RCC_GetSysClockFreq+0x74>
34182c62:	d811      	bhi.n	34182c88 <HAL_RCC_GetSysClockFreq+0x64>
34182c64:	b1f9      	cbz	r1, 34182ca6 <HAL_RCC_GetSysClockFreq+0x82>
34182c66:	f002 f91d 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34182c6a:	fbb0 f0f4 	udiv	r0, r0, r4
34182c6e:	bd10      	pop	{r4, pc}
34182c70:	4811      	ldr	r0, [pc, #68]	@ (34182cb8 <HAL_RCC_GetSysClockFreq+0x94>)
34182c72:	4770      	bx	lr
34182c74:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34182c76:	4811      	ldr	r0, [pc, #68]	@ (34182cbc <HAL_RCC_GetSysClockFreq+0x98>)
34182c78:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34182c7c:	40d8      	lsrs	r0, r3
34182c7e:	4770      	bx	lr
34182c80:	2000      	movs	r0, #0
34182c82:	4770      	bx	lr
34182c84:	480e      	ldr	r0, [pc, #56]	@ (34182cc0 <HAL_RCC_GetSysClockFreq+0x9c>)
34182c86:	4770      	bx	lr
34182c88:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182c8c:	d109      	bne.n	34182ca2 <HAL_RCC_GetSysClockFreq+0x7e>
34182c8e:	f002 fa7d 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34182c92:	fbb0 f0f4 	udiv	r0, r0, r4
34182c96:	bd10      	pop	{r4, pc}
34182c98:	f002 f9be 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34182c9c:	fbb0 f0f4 	udiv	r0, r0, r4
34182ca0:	bd10      	pop	{r4, pc}
34182ca2:	2000      	movs	r0, #0
34182ca4:	bd10      	pop	{r4, pc}
34182ca6:	f002 f843 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34182caa:	fbb0 f0f4 	udiv	r0, r0, r4
34182cae:	bd10      	pop	{r4, pc}
34182cb0:	56028000 	.word	0x56028000
34182cb4:	00f42400 	.word	0x00f42400
34182cb8:	02dc6c00 	.word	0x02dc6c00
34182cbc:	03d09000 	.word	0x03d09000
34182cc0:	003d0900 	.word	0x003d0900
34182cc4:	00000000 	.word	0x00000000

34182cc8 <HAL_RCC_GetClockConfig>:
34182cc8:	227f      	movs	r2, #127	@ 0x7f
34182cca:	4b25      	ldr	r3, [pc, #148]	@ (34182d60 <HAL_RCC_GetClockConfig+0x98>)
34182ccc:	b410      	push	{r4}
34182cce:	6002      	str	r2, [r0, #0]
34182cd0:	6a1a      	ldr	r2, [r3, #32]
34182cd2:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34182d50 <HAL_RCC_GetClockConfig+0x88>
34182cd6:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34182d58 <HAL_RCC_GetClockConfig+0x90>
34182cda:	0912      	lsrs	r2, r2, #4
34182cdc:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
34182ce0:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
34182ce4:	e9c0 4201 	strd	r4, r2, [r0, #4]
34182ce8:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34182cea:	f85d 4b04 	ldr.w	r4, [sp], #4
34182cee:	eea6 2b10 	vdup.32	q3, r2
34182cf2:	ef06 6154 	vand	q3, q3, q2
34182cf6:	ed80 7f03 	vstrw.32	q3, [r0, #12]
34182cfa:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34182cfe:	61c2      	str	r2, [r0, #28]
34182d00:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
34182d04:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182d08:	3101      	adds	r1, #1
34182d0a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182d0e:	e9c0 2108 	strd	r2, r1, [r0, #32]
34182d12:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182d16:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182d1a:	3101      	adds	r1, #1
34182d1c:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182d20:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
34182d24:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34182d28:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182d2c:	3101      	adds	r1, #1
34182d2e:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182d32:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
34182d36:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182d3a:	f3c3 4207 	ubfx	r2, r3, #16, #8
34182d3e:	3201      	adds	r2, #1
34182d40:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182d44:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
34182d48:	4770      	bx	lr
34182d4a:	bf00      	nop
34182d4c:	f3af 8000 	nop.w
34182d50:	00700000 	.word	0x00700000
34182d54:	00000007 	.word	0x00000007
34182d58:	00000070 	.word	0x00000070
34182d5c:	00007000 	.word	0x00007000
34182d60:	56028000 	.word	0x56028000

34182d64 <HAL_RCCEx_PeriphCLKConfig>:
34182d64:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34182d68:	e9d0 3200 	ldrd	r3, r2, [r0]
34182d6c:	011e      	lsls	r6, r3, #4
34182d6e:	4604      	mov	r4, r0
34182d70:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
34182d74:	d51c      	bpl.n	34182db0 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34182d76:	4915      	ldr	r1, [pc, #84]	@ (34182dcc <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182d78:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
34182d7c:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
34182d80:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
34182d84:	f040 879d 	bne.w	34183cc2 <HAL_RCCEx_PeriphCLKConfig+0xf5e>
34182d88:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
34182d8c:	f001 87b3 	beq.w	34184cf6 <HAL_RCCEx_PeriphCLKConfig+0x1f92>
34182d90:	f400 7640 	and.w	r6, r0, #768	@ 0x300
34182d94:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
34182d98:	f001 80cc 	beq.w	34183f34 <HAL_RCCEx_PeriphCLKConfig+0x11d0>
34182d9c:	f04f 0800 	mov.w	r8, #0
34182da0:	4d0a      	ldr	r5, [pc, #40]	@ (34182dcc <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182da2:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182da6:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
34182daa:	4331      	orrs	r1, r6
34182dac:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182db0:	0759      	lsls	r1, r3, #29
34182db2:	d528      	bpl.n	34182e06 <HAL_RCCEx_PeriphCLKConfig+0xa2>
34182db4:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
34182db8:	1ef1      	subs	r1, r6, #3
34182dba:	2904      	cmp	r1, #4
34182dbc:	d81b      	bhi.n	34182df6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34182dbe:	e8df f011 	tbh	[pc, r1, lsl #1]
34182dc2:	07d3      	.short	0x07d3
34182dc4:	07920007 	.word	0x07920007
34182dc8:	07bc07a7 	.word	0x07bc07a7
34182dcc:	56028000 	.word	0x56028000
34182dd0:	f04f 0c10 	mov.w	ip, #16
34182dd4:	4dbe      	ldr	r5, [pc, #760]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182dd6:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34182dd8:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
34182ddc:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34182dde:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182de2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34182de6:	3f01      	subs	r7, #1
34182de8:	4301      	orrs	r1, r0
34182dea:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34182dee:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
34182df2:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34182df6:	4db6      	ldr	r5, [pc, #728]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182df8:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182dfc:	f021 0107 	bic.w	r1, r1, #7
34182e00:	4331      	orrs	r1, r6
34182e02:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182e06:	0257      	lsls	r7, r2, #9
34182e08:	d51e      	bpl.n	34182e48 <HAL_RCCEx_PeriphCLKConfig+0xe4>
34182e0a:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
34182e0e:	4db1      	ldr	r5, [pc, #708]	@ (341830d4 <HAL_RCCEx_PeriphCLKConfig+0x370>)
34182e10:	42a9      	cmp	r1, r5
34182e12:	f001 813f 	beq.w	34184094 <HAL_RCCEx_PeriphCLKConfig+0x1330>
34182e16:	4db0      	ldr	r5, [pc, #704]	@ (341830d8 <HAL_RCCEx_PeriphCLKConfig+0x374>)
34182e18:	42a9      	cmp	r1, r5
34182e1a:	f001 8684 	beq.w	34184b26 <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
34182e1e:	4daf      	ldr	r5, [pc, #700]	@ (341830dc <HAL_RCCEx_PeriphCLKConfig+0x378>)
34182e20:	42a9      	cmp	r1, r5
34182e22:	f000 87e8 	beq.w	34183df6 <HAL_RCCEx_PeriphCLKConfig+0x1092>
34182e26:	4eae      	ldr	r6, [pc, #696]	@ (341830e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182e28:	b2cf      	uxtb	r7, r1
34182e2a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182e2e:	59bd      	ldr	r5, [r7, r6]
34182e30:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182e34:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e38:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e3c:	ea25 050c 	bic.w	r5, r5, ip
34182e40:	fa01 f10e 	lsl.w	r1, r1, lr
34182e44:	4329      	orrs	r1, r5
34182e46:	51b9      	str	r1, [r7, r6]
34182e48:	0216      	lsls	r6, r2, #8
34182e4a:	d51e      	bpl.n	34182e8a <HAL_RCCEx_PeriphCLKConfig+0x126>
34182e4c:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
34182e50:	4da4      	ldr	r5, [pc, #656]	@ (341830e4 <HAL_RCCEx_PeriphCLKConfig+0x380>)
34182e52:	42a9      	cmp	r1, r5
34182e54:	f001 8133 	beq.w	341840be <HAL_RCCEx_PeriphCLKConfig+0x135a>
34182e58:	4da3      	ldr	r5, [pc, #652]	@ (341830e8 <HAL_RCCEx_PeriphCLKConfig+0x384>)
34182e5a:	42a9      	cmp	r1, r5
34182e5c:	f001 8678 	beq.w	34184b50 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
34182e60:	4da2      	ldr	r5, [pc, #648]	@ (341830ec <HAL_RCCEx_PeriphCLKConfig+0x388>)
34182e62:	42a9      	cmp	r1, r5
34182e64:	f000 87cd 	beq.w	34183e02 <HAL_RCCEx_PeriphCLKConfig+0x109e>
34182e68:	4e9d      	ldr	r6, [pc, #628]	@ (341830e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182e6a:	b2cf      	uxtb	r7, r1
34182e6c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182e70:	59bd      	ldr	r5, [r7, r6]
34182e72:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182e76:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e7a:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e7e:	ea25 050c 	bic.w	r5, r5, ip
34182e82:	fa01 f10e 	lsl.w	r1, r1, lr
34182e86:	4329      	orrs	r1, r5
34182e88:	51b9      	str	r1, [r7, r6]
34182e8a:	01d5      	lsls	r5, r2, #7
34182e8c:	d51e      	bpl.n	34182ecc <HAL_RCCEx_PeriphCLKConfig+0x168>
34182e8e:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
34182e92:	4d97      	ldr	r5, [pc, #604]	@ (341830f0 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
34182e94:	42a9      	cmp	r1, r5
34182e96:	f001 8165 	beq.w	34184164 <HAL_RCCEx_PeriphCLKConfig+0x1400>
34182e9a:	4d96      	ldr	r5, [pc, #600]	@ (341830f4 <HAL_RCCEx_PeriphCLKConfig+0x390>)
34182e9c:	42a9      	cmp	r1, r5
34182e9e:	f001 862d 	beq.w	34184afc <HAL_RCCEx_PeriphCLKConfig+0x1d98>
34182ea2:	4d95      	ldr	r5, [pc, #596]	@ (341830f8 <HAL_RCCEx_PeriphCLKConfig+0x394>)
34182ea4:	42a9      	cmp	r1, r5
34182ea6:	f000 8794 	beq.w	34183dd2 <HAL_RCCEx_PeriphCLKConfig+0x106e>
34182eaa:	4e8d      	ldr	r6, [pc, #564]	@ (341830e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182eac:	b2cf      	uxtb	r7, r1
34182eae:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182eb2:	59bd      	ldr	r5, [r7, r6]
34182eb4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182eb8:	fa0c fc0e 	lsl.w	ip, ip, lr
34182ebc:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182ec0:	ea25 050c 	bic.w	r5, r5, ip
34182ec4:	fa01 f10e 	lsl.w	r1, r1, lr
34182ec8:	4329      	orrs	r1, r5
34182eca:	51b9      	str	r1, [r7, r6]
34182ecc:	0518      	lsls	r0, r3, #20
34182ece:	d512      	bpl.n	34182ef6 <HAL_RCCEx_PeriphCLKConfig+0x192>
34182ed0:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
34182ed4:	2d20      	cmp	r5, #32
34182ed6:	f001 825b 	beq.w	34184390 <HAL_RCCEx_PeriphCLKConfig+0x162c>
34182eda:	2d30      	cmp	r5, #48	@ 0x30
34182edc:	f001 84a6 	beq.w	3418482c <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
34182ee0:	2d10      	cmp	r5, #16
34182ee2:	f000 87a0 	beq.w	34183e26 <HAL_RCCEx_PeriphCLKConfig+0x10c2>
34182ee6:	4e7a      	ldr	r6, [pc, #488]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ee8:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34182eec:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34182ef0:	4329      	orrs	r1, r5
34182ef2:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34182ef6:	0059      	lsls	r1, r3, #1
34182ef8:	d51e      	bpl.n	34182f38 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
34182efa:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
34182efe:	4d7f      	ldr	r5, [pc, #508]	@ (341830fc <HAL_RCCEx_PeriphCLKConfig+0x398>)
34182f00:	42a9      	cmp	r1, r5
34182f02:	f001 811a 	beq.w	3418413a <HAL_RCCEx_PeriphCLKConfig+0x13d6>
34182f06:	4d7e      	ldr	r5, [pc, #504]	@ (34183100 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
34182f08:	42a9      	cmp	r1, r5
34182f0a:	f001 85e2 	beq.w	34184ad2 <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
34182f0e:	4d7d      	ldr	r5, [pc, #500]	@ (34183104 <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
34182f10:	42a9      	cmp	r1, r5
34182f12:	f000 8758 	beq.w	34183dc6 <HAL_RCCEx_PeriphCLKConfig+0x1062>
34182f16:	4e72      	ldr	r6, [pc, #456]	@ (341830e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182f18:	b2cf      	uxtb	r7, r1
34182f1a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182f1e:	59bd      	ldr	r5, [r7, r6]
34182f20:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182f24:	fa0c fc0e 	lsl.w	ip, ip, lr
34182f28:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182f2c:	ea25 050c 	bic.w	r5, r5, ip
34182f30:	fa01 f10e 	lsl.w	r1, r1, lr
34182f34:	4329      	orrs	r1, r5
34182f36:	51b9      	str	r1, [r7, r6]
34182f38:	2b00      	cmp	r3, #0
34182f3a:	da1e      	bge.n	34182f7a <HAL_RCCEx_PeriphCLKConfig+0x216>
34182f3c:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
34182f40:	4d71      	ldr	r5, [pc, #452]	@ (34183108 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
34182f42:	42a9      	cmp	r1, r5
34182f44:	f001 807c 	beq.w	34184040 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
34182f48:	4d70      	ldr	r5, [pc, #448]	@ (3418310c <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
34182f4a:	42a9      	cmp	r1, r5
34182f4c:	f001 867d 	beq.w	34184c4a <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
34182f50:	4d6f      	ldr	r5, [pc, #444]	@ (34183110 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
34182f52:	42a9      	cmp	r1, r5
34182f54:	f000 875b 	beq.w	34183e0e <HAL_RCCEx_PeriphCLKConfig+0x10aa>
34182f58:	4e61      	ldr	r6, [pc, #388]	@ (341830e0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182f5a:	b2cf      	uxtb	r7, r1
34182f5c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182f60:	59bd      	ldr	r5, [r7, r6]
34182f62:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182f66:	fa0c fc0e 	lsl.w	ip, ip, lr
34182f6a:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182f6e:	ea25 050c 	bic.w	r5, r5, ip
34182f72:	fa01 f10e 	lsl.w	r1, r1, lr
34182f76:	4329      	orrs	r1, r5
34182f78:	51b9      	str	r1, [r7, r6]
34182f7a:	07df      	lsls	r7, r3, #31
34182f7c:	d51a      	bpl.n	34182fb4 <HAL_RCCEx_PeriphCLKConfig+0x250>
34182f7e:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
34182f82:	2d20      	cmp	r5, #32
34182f84:	f001 8230 	beq.w	341843e8 <HAL_RCCEx_PeriphCLKConfig+0x1684>
34182f88:	2d30      	cmp	r5, #48	@ 0x30
34182f8a:	f001 84a3 	beq.w	341848d4 <HAL_RCCEx_PeriphCLKConfig+0x1b70>
34182f8e:	2d10      	cmp	r5, #16
34182f90:	f000 8725 	beq.w	34183dde <HAL_RCCEx_PeriphCLKConfig+0x107a>
34182f94:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
34182f98:	4e4d      	ldr	r6, [pc, #308]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f9a:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
34182f9e:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182fa2:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
34182fa6:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
34182faa:	4329      	orrs	r1, r5
34182fac:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
34182fb0:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182fb4:	079e      	lsls	r6, r3, #30
34182fb6:	d512      	bpl.n	34182fde <HAL_RCCEx_PeriphCLKConfig+0x27a>
34182fb8:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
34182fbc:	2d02      	cmp	r5, #2
34182fbe:	f001 81bd 	beq.w	3418433c <HAL_RCCEx_PeriphCLKConfig+0x15d8>
34182fc2:	2d03      	cmp	r5, #3
34182fc4:	f001 8447 	beq.w	34184856 <HAL_RCCEx_PeriphCLKConfig+0x1af2>
34182fc8:	2d01      	cmp	r5, #1
34182fca:	f000 8732 	beq.w	34183e32 <HAL_RCCEx_PeriphCLKConfig+0x10ce>
34182fce:	4e40      	ldr	r6, [pc, #256]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182fd0:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182fd4:	f021 0107 	bic.w	r1, r1, #7
34182fd8:	4329      	orrs	r1, r5
34182fda:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182fde:	071d      	lsls	r5, r3, #28
34182fe0:	d515      	bpl.n	3418300e <HAL_RCCEx_PeriphCLKConfig+0x2aa>
34182fe2:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
34182fe6:	4d3a      	ldr	r5, [pc, #232]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182fe8:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
34182fec:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
34182ff0:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
34182ff4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182ff8:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
34182ffc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183000:	4331      	orrs	r1, r6
34183002:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34183006:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
3418300a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418300e:	06d8      	lsls	r0, r3, #27
34183010:	d514      	bpl.n	3418303c <HAL_RCCEx_PeriphCLKConfig+0x2d8>
34183012:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
34183016:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
3418301a:	f001 80cd 	beq.w	341841b8 <HAL_RCCEx_PeriphCLKConfig+0x1454>
3418301e:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34183022:	d103      	bne.n	3418302c <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34183024:	2640      	movs	r6, #64	@ 0x40
34183026:	492a      	ldr	r1, [pc, #168]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183028:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418302c:	4e28      	ldr	r6, [pc, #160]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418302e:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34183032:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
34183036:	4329      	orrs	r1, r5
34183038:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
3418303c:	0699      	lsls	r1, r3, #26
3418303e:	d514      	bpl.n	3418306a <HAL_RCCEx_PeriphCLKConfig+0x306>
34183040:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
34183044:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
34183048:	f001 80a1 	beq.w	3418418e <HAL_RCCEx_PeriphCLKConfig+0x142a>
3418304c:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34183050:	d103      	bne.n	3418305a <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34183052:	2640      	movs	r6, #64	@ 0x40
34183054:	491e      	ldr	r1, [pc, #120]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183056:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418305a:	4e1d      	ldr	r6, [pc, #116]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418305c:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
34183060:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
34183064:	4329      	orrs	r1, r5
34183066:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
3418306a:	065f      	lsls	r7, r3, #25
3418306c:	d509      	bpl.n	34183082 <HAL_RCCEx_PeriphCLKConfig+0x31e>
3418306e:	4d18      	ldr	r5, [pc, #96]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183070:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
34183074:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183078:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
3418307c:	4331      	orrs	r1, r6
3418307e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34183082:	061e      	lsls	r6, r3, #24
34183084:	d509      	bpl.n	3418309a <HAL_RCCEx_PeriphCLKConfig+0x336>
34183086:	4d12      	ldr	r5, [pc, #72]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183088:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
3418308c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183090:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
34183094:	4331      	orrs	r1, r6
34183096:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
3418309a:	05dd      	lsls	r5, r3, #23
3418309c:	d509      	bpl.n	341830b2 <HAL_RCCEx_PeriphCLKConfig+0x34e>
3418309e:	4d0c      	ldr	r5, [pc, #48]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341830a0:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
341830a4:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
341830a8:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
341830ac:	4331      	orrs	r1, r6
341830ae:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
341830b2:	0598      	lsls	r0, r3, #22
341830b4:	d53b      	bpl.n	3418312e <HAL_RCCEx_PeriphCLKConfig+0x3ca>
341830b6:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
341830ba:	2e02      	cmp	r6, #2
341830bc:	f001 8093 	beq.w	341841e6 <HAL_RCCEx_PeriphCLKConfig+0x1482>
341830c0:	2e01      	cmp	r6, #1
341830c2:	d127      	bne.n	34183114 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341830c4:	2540      	movs	r5, #64	@ 0x40
341830c6:	4902      	ldr	r1, [pc, #8]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341830c8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341830cc:	e022      	b.n	34183114 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341830ce:	bf00      	nop
341830d0:	56028000 	.word	0x56028000
341830d4:	03020014 	.word	0x03020014
341830d8:	03030014 	.word	0x03030014
341830dc:	03010014 	.word	0x03010014
341830e0:	56028144 	.word	0x56028144
341830e4:	03020414 	.word	0x03020414
341830e8:	03030414 	.word	0x03030414
341830ec:	03010414 	.word	0x03010414
341830f0:	03020814 	.word	0x03020814
341830f4:	03030814 	.word	0x03030814
341830f8:	03010814 	.word	0x03010814
341830fc:	0302001c 	.word	0x0302001c
34183100:	0303001c 	.word	0x0303001c
34183104:	0301001c 	.word	0x0301001c
34183108:	0302041c 	.word	0x0302041c
3418310c:	0303041c 	.word	0x0303041c
34183110:	0301041c 	.word	0x0301041c
34183114:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
34183118:	4fb6      	ldr	r7, [pc, #728]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418311a:	1e4d      	subs	r5, r1, #1
3418311c:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
34183120:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
34183124:	4331      	orrs	r1, r6
34183126:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
3418312a:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
3418312e:	0559      	lsls	r1, r3, #21
34183130:	d512      	bpl.n	34183158 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
34183132:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
34183136:	2d02      	cmp	r5, #2
34183138:	f001 813f 	beq.w	341843ba <HAL_RCCEx_PeriphCLKConfig+0x1656>
3418313c:	2d01      	cmp	r5, #1
3418313e:	d103      	bne.n	34183148 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34183140:	2640      	movs	r6, #64	@ 0x40
34183142:	49ac      	ldr	r1, [pc, #688]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183144:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183148:	4eaa      	ldr	r6, [pc, #680]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418314a:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
3418314e:	f021 0103 	bic.w	r1, r1, #3
34183152:	4329      	orrs	r1, r5
34183154:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34183158:	04df      	lsls	r7, r3, #19
3418315a:	d51e      	bpl.n	3418319a <HAL_RCCEx_PeriphCLKConfig+0x436>
3418315c:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
34183160:	4da5      	ldr	r5, [pc, #660]	@ (341833f8 <HAL_RCCEx_PeriphCLKConfig+0x694>)
34183162:	42a9      	cmp	r1, r5
34183164:	f001 806b 	beq.w	3418423e <HAL_RCCEx_PeriphCLKConfig+0x14da>
34183168:	4da4      	ldr	r5, [pc, #656]	@ (341833fc <HAL_RCCEx_PeriphCLKConfig+0x698>)
3418316a:	42a9      	cmp	r1, r5
3418316c:	f001 8487 	beq.w	34184a7e <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
34183170:	4da3      	ldr	r5, [pc, #652]	@ (34183400 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
34183172:	42a9      	cmp	r1, r5
34183174:	f000 860f 	beq.w	34183d96 <HAL_RCCEx_PeriphCLKConfig+0x1032>
34183178:	4ea2      	ldr	r6, [pc, #648]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418317a:	b2cf      	uxtb	r7, r1
3418317c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183180:	59bd      	ldr	r5, [r7, r6]
34183182:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183186:	fa0c fc0e 	lsl.w	ip, ip, lr
3418318a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418318e:	ea25 050c 	bic.w	r5, r5, ip
34183192:	fa01 f10e 	lsl.w	r1, r1, lr
34183196:	4329      	orrs	r1, r5
34183198:	51b9      	str	r1, [r7, r6]
3418319a:	049e      	lsls	r6, r3, #18
3418319c:	d51e      	bpl.n	341831dc <HAL_RCCEx_PeriphCLKConfig+0x478>
3418319e:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
341831a2:	4d99      	ldr	r5, [pc, #612]	@ (34183408 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
341831a4:	42a9      	cmp	r1, r5
341831a6:	f001 8134 	beq.w	34184412 <HAL_RCCEx_PeriphCLKConfig+0x16ae>
341831aa:	4d98      	ldr	r5, [pc, #608]	@ (3418340c <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
341831ac:	42a9      	cmp	r1, r5
341831ae:	f001 83a9 	beq.w	34184904 <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
341831b2:	4d97      	ldr	r5, [pc, #604]	@ (34183410 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
341831b4:	42a9      	cmp	r1, r5
341831b6:	f000 8600 	beq.w	34183dba <HAL_RCCEx_PeriphCLKConfig+0x1056>
341831ba:	4e92      	ldr	r6, [pc, #584]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341831bc:	b2cf      	uxtb	r7, r1
341831be:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341831c2:	59bd      	ldr	r5, [r7, r6]
341831c4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341831c8:	fa0c fc0e 	lsl.w	ip, ip, lr
341831cc:	f3c1 4107 	ubfx	r1, r1, #16, #8
341831d0:	ea25 050c 	bic.w	r5, r5, ip
341831d4:	fa01 f10e 	lsl.w	r1, r1, lr
341831d8:	4329      	orrs	r1, r5
341831da:	51b9      	str	r1, [r7, r6]
341831dc:	045d      	lsls	r5, r3, #17
341831de:	d51e      	bpl.n	3418321e <HAL_RCCEx_PeriphCLKConfig+0x4ba>
341831e0:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
341831e4:	4d8b      	ldr	r5, [pc, #556]	@ (34183414 <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
341831e6:	42a9      	cmp	r1, r5
341831e8:	f001 803e 	beq.w	34184268 <HAL_RCCEx_PeriphCLKConfig+0x1504>
341831ec:	4d8a      	ldr	r5, [pc, #552]	@ (34183418 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
341831ee:	42a9      	cmp	r1, r5
341831f0:	f001 845a 	beq.w	34184aa8 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
341831f4:	4d89      	ldr	r5, [pc, #548]	@ (3418341c <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
341831f6:	42a9      	cmp	r1, r5
341831f8:	f000 85d9 	beq.w	34183dae <HAL_RCCEx_PeriphCLKConfig+0x104a>
341831fc:	4e81      	ldr	r6, [pc, #516]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341831fe:	b2cf      	uxtb	r7, r1
34183200:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183204:	59bd      	ldr	r5, [r7, r6]
34183206:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418320a:	fa0c fc0e 	lsl.w	ip, ip, lr
3418320e:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183212:	ea25 050c 	bic.w	r5, r5, ip
34183216:	fa01 f10e 	lsl.w	r1, r1, lr
3418321a:	4329      	orrs	r1, r5
3418321c:	51b9      	str	r1, [r7, r6]
3418321e:	0418      	lsls	r0, r3, #16
34183220:	d51e      	bpl.n	34183260 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
34183222:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
34183226:	4d7e      	ldr	r5, [pc, #504]	@ (34183420 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
34183228:	42a9      	cmp	r1, r5
3418322a:	f001 8072 	beq.w	34184312 <HAL_RCCEx_PeriphCLKConfig+0x15ae>
3418322e:	4d7d      	ldr	r5, [pc, #500]	@ (34183424 <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
34183230:	42a9      	cmp	r1, r5
34183232:	f001 82e6 	beq.w	34184802 <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
34183236:	4d7c      	ldr	r5, [pc, #496]	@ (34183428 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
34183238:	42a9      	cmp	r1, r5
3418323a:	f000 85ee 	beq.w	34183e1a <HAL_RCCEx_PeriphCLKConfig+0x10b6>
3418323e:	4e71      	ldr	r6, [pc, #452]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183240:	b2cf      	uxtb	r7, r1
34183242:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183246:	59bd      	ldr	r5, [r7, r6]
34183248:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418324c:	fa0c fc0e 	lsl.w	ip, ip, lr
34183250:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183254:	ea25 050c 	bic.w	r5, r5, ip
34183258:	fa01 f10e 	lsl.w	r1, r1, lr
3418325c:	4329      	orrs	r1, r5
3418325e:	51b9      	str	r1, [r7, r6]
34183260:	03d9      	lsls	r1, r3, #15
34183262:	d51e      	bpl.n	341832a2 <HAL_RCCEx_PeriphCLKConfig+0x53e>
34183264:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
34183268:	4d70      	ldr	r5, [pc, #448]	@ (3418342c <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
3418326a:	42a9      	cmp	r1, r5
3418326c:	f000 8750 	beq.w	34184110 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
34183270:	4d6f      	ldr	r5, [pc, #444]	@ (34183430 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
34183272:	42a9      	cmp	r1, r5
34183274:	f001 8481 	beq.w	34184b7a <HAL_RCCEx_PeriphCLKConfig+0x1e16>
34183278:	4d6e      	ldr	r5, [pc, #440]	@ (34183434 <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
3418327a:	42a9      	cmp	r1, r5
3418327c:	f000 8591 	beq.w	34183da2 <HAL_RCCEx_PeriphCLKConfig+0x103e>
34183280:	4e60      	ldr	r6, [pc, #384]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183282:	b2cf      	uxtb	r7, r1
34183284:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183288:	59bd      	ldr	r5, [r7, r6]
3418328a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418328e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183292:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183296:	ea25 050c 	bic.w	r5, r5, ip
3418329a:	fa01 f10e 	lsl.w	r1, r1, lr
3418329e:	4329      	orrs	r1, r5
341832a0:	51b9      	str	r1, [r7, r6]
341832a2:	039f      	lsls	r7, r3, #14
341832a4:	d51e      	bpl.n	341832e4 <HAL_RCCEx_PeriphCLKConfig+0x580>
341832a6:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
341832aa:	4d63      	ldr	r5, [pc, #396]	@ (34183438 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
341832ac:	42a9      	cmp	r1, r5
341832ae:	f000 86dc 	beq.w	3418406a <HAL_RCCEx_PeriphCLKConfig+0x1306>
341832b2:	4d62      	ldr	r5, [pc, #392]	@ (3418343c <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
341832b4:	42a9      	cmp	r1, r5
341832b6:	f001 84df 	beq.w	34184c78 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
341832ba:	4d61      	ldr	r5, [pc, #388]	@ (34183440 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
341832bc:	42a9      	cmp	r1, r5
341832be:	f000 8594 	beq.w	34183dea <HAL_RCCEx_PeriphCLKConfig+0x1086>
341832c2:	4e50      	ldr	r6, [pc, #320]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341832c4:	b2cf      	uxtb	r7, r1
341832c6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341832ca:	59bd      	ldr	r5, [r7, r6]
341832cc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341832d0:	fa0c fc0e 	lsl.w	ip, ip, lr
341832d4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341832d8:	ea25 050c 	bic.w	r5, r5, ip
341832dc:	fa01 f10e 	lsl.w	r1, r1, lr
341832e0:	4329      	orrs	r1, r5
341832e2:	51b9      	str	r1, [r7, r6]
341832e4:	035e      	lsls	r6, r3, #13
341832e6:	d51d      	bpl.n	34183324 <HAL_RCCEx_PeriphCLKConfig+0x5c0>
341832e8:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
341832ec:	4d55      	ldr	r5, [pc, #340]	@ (34183444 <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
341832ee:	42a9      	cmp	r1, r5
341832f0:	f000 8790 	beq.w	34184214 <HAL_RCCEx_PeriphCLKConfig+0x14b0>
341832f4:	4d54      	ldr	r5, [pc, #336]	@ (34183448 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
341832f6:	42a9      	cmp	r1, r5
341832f8:	d103      	bne.n	34183302 <HAL_RCCEx_PeriphCLKConfig+0x59e>
341832fa:	2640      	movs	r6, #64	@ 0x40
341832fc:	4d3d      	ldr	r5, [pc, #244]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341832fe:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183302:	4e40      	ldr	r6, [pc, #256]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183304:	b2cf      	uxtb	r7, r1
34183306:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418330a:	59bd      	ldr	r5, [r7, r6]
3418330c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183310:	fa0c fc0e 	lsl.w	ip, ip, lr
34183314:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183318:	ea25 050c 	bic.w	r5, r5, ip
3418331c:	fa01 f10e 	lsl.w	r1, r1, lr
34183320:	4329      	orrs	r1, r5
34183322:	51b9      	str	r1, [r7, r6]
34183324:	031d      	lsls	r5, r3, #12
34183326:	d51d      	bpl.n	34183364 <HAL_RCCEx_PeriphCLKConfig+0x600>
34183328:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
3418332c:	4d47      	ldr	r5, [pc, #284]	@ (3418344c <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
3418332e:	42a9      	cmp	r1, r5
34183330:	f001 8019 	beq.w	34184366 <HAL_RCCEx_PeriphCLKConfig+0x1602>
34183334:	4d46      	ldr	r5, [pc, #280]	@ (34183450 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
34183336:	42a9      	cmp	r1, r5
34183338:	d103      	bne.n	34183342 <HAL_RCCEx_PeriphCLKConfig+0x5de>
3418333a:	2640      	movs	r6, #64	@ 0x40
3418333c:	4d2d      	ldr	r5, [pc, #180]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418333e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183342:	4e30      	ldr	r6, [pc, #192]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183344:	b2cf      	uxtb	r7, r1
34183346:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418334a:	59bd      	ldr	r5, [r7, r6]
3418334c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183350:	fa0c fc0e 	lsl.w	ip, ip, lr
34183354:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183358:	ea25 050c 	bic.w	r5, r5, ip
3418335c:	fa01 f10e 	lsl.w	r1, r1, lr
34183360:	4329      	orrs	r1, r5
34183362:	51b9      	str	r1, [r7, r6]
34183364:	02d8      	lsls	r0, r3, #11
34183366:	d51d      	bpl.n	341833a4 <HAL_RCCEx_PeriphCLKConfig+0x640>
34183368:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
3418336c:	4d39      	ldr	r5, [pc, #228]	@ (34183454 <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
3418336e:	42a9      	cmp	r1, r5
34183370:	f000 878f 	beq.w	34184292 <HAL_RCCEx_PeriphCLKConfig+0x152e>
34183374:	4d38      	ldr	r5, [pc, #224]	@ (34183458 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
34183376:	42a9      	cmp	r1, r5
34183378:	d103      	bne.n	34183382 <HAL_RCCEx_PeriphCLKConfig+0x61e>
3418337a:	2640      	movs	r6, #64	@ 0x40
3418337c:	4d1d      	ldr	r5, [pc, #116]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418337e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183382:	4e20      	ldr	r6, [pc, #128]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183384:	b2cf      	uxtb	r7, r1
34183386:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418338a:	59bd      	ldr	r5, [r7, r6]
3418338c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183390:	fa0c fc0e 	lsl.w	ip, ip, lr
34183394:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183398:	ea25 050c 	bic.w	r5, r5, ip
3418339c:	fa01 f10e 	lsl.w	r1, r1, lr
341833a0:	4329      	orrs	r1, r5
341833a2:	51b9      	str	r1, [r7, r6]
341833a4:	0299      	lsls	r1, r3, #10
341833a6:	d51d      	bpl.n	341833e4 <HAL_RCCEx_PeriphCLKConfig+0x680>
341833a8:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
341833ac:	4d2b      	ldr	r5, [pc, #172]	@ (3418345c <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
341833ae:	42a9      	cmp	r1, r5
341833b0:	f000 85f4 	beq.w	34183f9c <HAL_RCCEx_PeriphCLKConfig+0x1238>
341833b4:	4d2a      	ldr	r5, [pc, #168]	@ (34183460 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
341833b6:	42a9      	cmp	r1, r5
341833b8:	d103      	bne.n	341833c2 <HAL_RCCEx_PeriphCLKConfig+0x65e>
341833ba:	2640      	movs	r6, #64	@ 0x40
341833bc:	4d0d      	ldr	r5, [pc, #52]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341833be:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341833c2:	4e10      	ldr	r6, [pc, #64]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341833c4:	b2cf      	uxtb	r7, r1
341833c6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341833ca:	59bd      	ldr	r5, [r7, r6]
341833cc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341833d0:	fa0c fc0e 	lsl.w	ip, ip, lr
341833d4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341833d8:	ea25 050c 	bic.w	r5, r5, ip
341833dc:	fa01 f10e 	lsl.w	r1, r1, lr
341833e0:	4329      	orrs	r1, r5
341833e2:	51b9      	str	r1, [r7, r6]
341833e4:	025f      	lsls	r7, r3, #9
341833e6:	d559      	bpl.n	3418349c <HAL_RCCEx_PeriphCLKConfig+0x738>
341833e8:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
341833ec:	4d1d      	ldr	r5, [pc, #116]	@ (34183464 <HAL_RCCEx_PeriphCLKConfig+0x700>)
341833ee:	42a9      	cmp	r1, r5
341833f0:	e03a      	b.n	34183468 <HAL_RCCEx_PeriphCLKConfig+0x704>
341833f2:	bf00      	nop
341833f4:	56028000 	.word	0x56028000
341833f8:	0702000c 	.word	0x0702000c
341833fc:	0703000c 	.word	0x0703000c
34183400:	0701000c 	.word	0x0701000c
34183404:	56028144 	.word	0x56028144
34183408:	0702040c 	.word	0x0702040c
3418340c:	0703040c 	.word	0x0703040c
34183410:	0701040c 	.word	0x0701040c
34183414:	0702080c 	.word	0x0702080c
34183418:	0703080c 	.word	0x0703080c
3418341c:	0701080c 	.word	0x0701080c
34183420:	07020c0c 	.word	0x07020c0c
34183424:	07030c0c 	.word	0x07030c0c
34183428:	07010c0c 	.word	0x07010c0c
3418342c:	0702100c 	.word	0x0702100c
34183430:	0703100c 	.word	0x0703100c
34183434:	0701100c 	.word	0x0701100c
34183438:	0702140c 	.word	0x0702140c
3418343c:	0703140c 	.word	0x0703140c
34183440:	0701140c 	.word	0x0701140c
34183444:	0702082c 	.word	0x0702082c
34183448:	0701082c 	.word	0x0701082c
3418344c:	07020c2c 	.word	0x07020c2c
34183450:	07010c2c 	.word	0x07010c2c
34183454:	0702102c 	.word	0x0702102c
34183458:	0701102c 	.word	0x0701102c
3418345c:	0702142c 	.word	0x0702142c
34183460:	0701142c 	.word	0x0701142c
34183464:	0702182c 	.word	0x0702182c
34183468:	f001 807b 	beq.w	34184562 <HAL_RCCEx_PeriphCLKConfig+0x17fe>
3418346c:	4dbf      	ldr	r5, [pc, #764]	@ (3418376c <HAL_RCCEx_PeriphCLKConfig+0xa08>)
3418346e:	42a9      	cmp	r1, r5
34183470:	d103      	bne.n	3418347a <HAL_RCCEx_PeriphCLKConfig+0x716>
34183472:	2640      	movs	r6, #64	@ 0x40
34183474:	4dbe      	ldr	r5, [pc, #760]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183476:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418347a:	4ebe      	ldr	r6, [pc, #760]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418347c:	b2cf      	uxtb	r7, r1
3418347e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183482:	59bd      	ldr	r5, [r7, r6]
34183484:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183488:	fa0c fc0e 	lsl.w	ip, ip, lr
3418348c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183490:	ea25 050c 	bic.w	r5, r5, ip
34183494:	fa01 f10e 	lsl.w	r1, r1, lr
34183498:	4329      	orrs	r1, r5
3418349a:	51b9      	str	r1, [r7, r6]
3418349c:	021e      	lsls	r6, r3, #8
3418349e:	d515      	bpl.n	341834cc <HAL_RCCEx_PeriphCLKConfig+0x768>
341834a0:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
341834a4:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
341834a8:	f001 80c7 	beq.w	3418463a <HAL_RCCEx_PeriphCLKConfig+0x18d6>
341834ac:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
341834b0:	f001 8291 	beq.w	341849d6 <HAL_RCCEx_PeriphCLKConfig+0x1c72>
341834b4:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
341834b8:	f000 84e8 	beq.w	34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1128>
341834bc:	4eac      	ldr	r6, [pc, #688]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341834be:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
341834c2:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
341834c6:	4329      	orrs	r1, r5
341834c8:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
341834cc:	01dd      	lsls	r5, r3, #7
341834ce:	d514      	bpl.n	341834fa <HAL_RCCEx_PeriphCLKConfig+0x796>
341834d0:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
341834d4:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
341834d8:	f000 86f0 	beq.w	341842bc <HAL_RCCEx_PeriphCLKConfig+0x1558>
341834dc:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
341834e0:	d103      	bne.n	341834ea <HAL_RCCEx_PeriphCLKConfig+0x786>
341834e2:	2640      	movs	r6, #64	@ 0x40
341834e4:	49a2      	ldr	r1, [pc, #648]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341834e6:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341834ea:	4ea1      	ldr	r6, [pc, #644]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341834ec:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
341834f0:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
341834f4:	4329      	orrs	r1, r5
341834f6:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
341834fa:	0198      	lsls	r0, r3, #6
341834fc:	d515      	bpl.n	3418352a <HAL_RCCEx_PeriphCLKConfig+0x7c6>
341834fe:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
34183502:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
34183506:	f001 8017 	beq.w	34184538 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
3418350a:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
3418350e:	f001 8349 	beq.w	34184ba4 <HAL_RCCEx_PeriphCLKConfig+0x1e40>
34183512:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
34183516:	f000 84ae 	beq.w	34183e76 <HAL_RCCEx_PeriphCLKConfig+0x1112>
3418351a:	4e95      	ldr	r6, [pc, #596]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
3418351c:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
34183520:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34183524:	4329      	orrs	r1, r5
34183526:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
3418352a:	0159      	lsls	r1, r3, #5
3418352c:	d512      	bpl.n	34183554 <HAL_RCCEx_PeriphCLKConfig+0x7f0>
3418352e:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
34183532:	2d20      	cmp	r5, #32
34183534:	f001 802c 	beq.w	34184590 <HAL_RCCEx_PeriphCLKConfig+0x182c>
34183538:	2d10      	cmp	r5, #16
3418353a:	d103      	bne.n	34183544 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
3418353c:	2640      	movs	r6, #64	@ 0x40
3418353e:	498c      	ldr	r1, [pc, #560]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183540:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183544:	4e8a      	ldr	r6, [pc, #552]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183546:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
3418354a:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
3418354e:	4329      	orrs	r1, r5
34183550:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
34183554:	00df      	lsls	r7, r3, #3
34183556:	d521      	bpl.n	3418359c <HAL_RCCEx_PeriphCLKConfig+0x838>
34183558:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
3418355c:	4d86      	ldr	r5, [pc, #536]	@ (34183778 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
3418355e:	42a9      	cmp	r1, r5
34183560:	f001 80d2 	beq.w	34184708 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
34183564:	4d85      	ldr	r5, [pc, #532]	@ (3418377c <HAL_RCCEx_PeriphCLKConfig+0xa18>)
34183566:	42a9      	cmp	r1, r5
34183568:	f001 81e1 	beq.w	3418492e <HAL_RCCEx_PeriphCLKConfig+0x1bca>
3418356c:	4d84      	ldr	r5, [pc, #528]	@ (34183780 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
3418356e:	42a9      	cmp	r1, r5
34183570:	f000 8498 	beq.w	34183ea4 <HAL_RCCEx_PeriphCLKConfig+0x1140>
34183574:	4e7f      	ldr	r6, [pc, #508]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183576:	fa5f fe81 	uxtb.w	lr, r1
3418357a:	f3c1 2704 	ubfx	r7, r1, #8, #5
3418357e:	f85e 5006 	ldr.w	r5, [lr, r6]
34183582:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183586:	fa0c fc07 	lsl.w	ip, ip, r7
3418358a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418358e:	ea25 0c0c 	bic.w	ip, r5, ip
34183592:	40b9      	lsls	r1, r7
34183594:	ea4c 0101 	orr.w	r1, ip, r1
34183598:	f84e 1006 	str.w	r1, [lr, r6]
3418359c:	009e      	lsls	r6, r3, #2
3418359e:	d520      	bpl.n	341835e2 <HAL_RCCEx_PeriphCLKConfig+0x87e>
341835a0:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
341835a4:	4977      	ldr	r1, [pc, #476]	@ (34183784 <HAL_RCCEx_PeriphCLKConfig+0xa20>)
341835a6:	428b      	cmp	r3, r1
341835a8:	f000 869f 	beq.w	341842ea <HAL_RCCEx_PeriphCLKConfig+0x1586>
341835ac:	4976      	ldr	r1, [pc, #472]	@ (34183788 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
341835ae:	428b      	cmp	r3, r1
341835b0:	f001 8113 	beq.w	341847da <HAL_RCCEx_PeriphCLKConfig+0x1a76>
341835b4:	4975      	ldr	r1, [pc, #468]	@ (3418378c <HAL_RCCEx_PeriphCLKConfig+0xa28>)
341835b6:	428b      	cmp	r3, r1
341835b8:	f000 8441 	beq.w	34183e3e <HAL_RCCEx_PeriphCLKConfig+0x10da>
341835bc:	4e6d      	ldr	r6, [pc, #436]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341835be:	fa5f fc83 	uxtb.w	ip, r3
341835c2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341835c6:	f85c 1006 	ldr.w	r1, [ip, r6]
341835ca:	0e1d      	lsrs	r5, r3, #24
341835cc:	fa05 f50e 	lsl.w	r5, r5, lr
341835d0:	f3c3 4307 	ubfx	r3, r3, #16, #8
341835d4:	ea21 0105 	bic.w	r1, r1, r5
341835d8:	fa03 f30e 	lsl.w	r3, r3, lr
341835dc:	430b      	orrs	r3, r1
341835de:	f84c 3006 	str.w	r3, [ip, r6]
341835e2:	07d5      	lsls	r5, r2, #31
341835e4:	d512      	bpl.n	3418360c <HAL_RCCEx_PeriphCLKConfig+0x8a8>
341835e6:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
341835ea:	2902      	cmp	r1, #2
341835ec:	f000 84eb 	beq.w	34183fc6 <HAL_RCCEx_PeriphCLKConfig+0x1262>
341835f0:	2903      	cmp	r1, #3
341835f2:	f001 82ec 	beq.w	34184bce <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
341835f6:	2901      	cmp	r1, #1
341835f8:	f000 8437 	beq.w	34183e6a <HAL_RCCEx_PeriphCLKConfig+0x1106>
341835fc:	4d5c      	ldr	r5, [pc, #368]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341835fe:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
34183602:	f023 0307 	bic.w	r3, r3, #7
34183606:	430b      	orrs	r3, r1
34183608:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
3418360c:	0790      	lsls	r0, r2, #30
3418360e:	d520      	bpl.n	34183652 <HAL_RCCEx_PeriphCLKConfig+0x8ee>
34183610:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
34183614:	495e      	ldr	r1, [pc, #376]	@ (34183790 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
34183616:	428b      	cmp	r3, r1
34183618:	f000 87d1 	beq.w	341845be <HAL_RCCEx_PeriphCLKConfig+0x185a>
3418361c:	495d      	ldr	r1, [pc, #372]	@ (34183794 <HAL_RCCEx_PeriphCLKConfig+0xa30>)
3418361e:	428b      	cmp	r3, r1
34183620:	f001 81ee 	beq.w	34184a00 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
34183624:	495c      	ldr	r1, [pc, #368]	@ (34183798 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
34183626:	428b      	cmp	r3, r1
34183628:	f000 8414 	beq.w	34183e54 <HAL_RCCEx_PeriphCLKConfig+0x10f0>
3418362c:	4e51      	ldr	r6, [pc, #324]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418362e:	fa5f fc83 	uxtb.w	ip, r3
34183632:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183636:	f85c 1006 	ldr.w	r1, [ip, r6]
3418363a:	0e1d      	lsrs	r5, r3, #24
3418363c:	fa05 f50e 	lsl.w	r5, r5, lr
34183640:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183644:	ea21 0105 	bic.w	r1, r1, r5
34183648:	fa03 f30e 	lsl.w	r3, r3, lr
3418364c:	430b      	orrs	r3, r1
3418364e:	f84c 3006 	str.w	r3, [ip, r6]
34183652:	0751      	lsls	r1, r2, #29
34183654:	d520      	bpl.n	34183698 <HAL_RCCEx_PeriphCLKConfig+0x934>
34183656:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
3418365a:	4950      	ldr	r1, [pc, #320]	@ (3418379c <HAL_RCCEx_PeriphCLKConfig+0xa38>)
3418365c:	428b      	cmp	r3, r1
3418365e:	f001 8001 	beq.w	34184664 <HAL_RCCEx_PeriphCLKConfig+0x1900>
34183662:	494f      	ldr	r1, [pc, #316]	@ (341837a0 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
34183664:	428b      	cmp	r3, r1
34183666:	f001 8177 	beq.w	34184958 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
3418366a:	494e      	ldr	r1, [pc, #312]	@ (341837a4 <HAL_RCCEx_PeriphCLKConfig+0xa40>)
3418366c:	428b      	cmp	r3, r1
3418366e:	f000 8413 	beq.w	34183e98 <HAL_RCCEx_PeriphCLKConfig+0x1134>
34183672:	4e40      	ldr	r6, [pc, #256]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183674:	fa5f fc83 	uxtb.w	ip, r3
34183678:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418367c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183680:	0e1d      	lsrs	r5, r3, #24
34183682:	fa05 f50e 	lsl.w	r5, r5, lr
34183686:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418368a:	ea21 0105 	bic.w	r1, r1, r5
3418368e:	fa03 f30e 	lsl.w	r3, r3, lr
34183692:	430b      	orrs	r3, r1
34183694:	f84c 3006 	str.w	r3, [ip, r6]
34183698:	0713      	lsls	r3, r2, #28
3418369a:	d520      	bpl.n	341836de <HAL_RCCEx_PeriphCLKConfig+0x97a>
3418369c:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
341836a0:	4941      	ldr	r1, [pc, #260]	@ (341837a8 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
341836a2:	428b      	cmp	r3, r1
341836a4:	f000 84a3 	beq.w	34183fee <HAL_RCCEx_PeriphCLKConfig+0x128a>
341836a8:	4940      	ldr	r1, [pc, #256]	@ (341837ac <HAL_RCCEx_PeriphCLKConfig+0xa48>)
341836aa:	428b      	cmp	r3, r1
341836ac:	f001 82f9 	beq.w	34184ca2 <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
341836b0:	493f      	ldr	r1, [pc, #252]	@ (341837b0 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
341836b2:	428b      	cmp	r3, r1
341836b4:	f000 83c9 	beq.w	34183e4a <HAL_RCCEx_PeriphCLKConfig+0x10e6>
341836b8:	4e2e      	ldr	r6, [pc, #184]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341836ba:	fa5f fc83 	uxtb.w	ip, r3
341836be:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341836c2:	f85c 1006 	ldr.w	r1, [ip, r6]
341836c6:	0e1d      	lsrs	r5, r3, #24
341836c8:	fa05 f50e 	lsl.w	r5, r5, lr
341836cc:	f3c3 4307 	ubfx	r3, r3, #16, #8
341836d0:	ea21 0105 	bic.w	r1, r1, r5
341836d4:	fa03 f30e 	lsl.w	r3, r3, lr
341836d8:	430b      	orrs	r3, r1
341836da:	f84c 3006 	str.w	r3, [ip, r6]
341836de:	06d7      	lsls	r7, r2, #27
341836e0:	d520      	bpl.n	34183724 <HAL_RCCEx_PeriphCLKConfig+0x9c0>
341836e2:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
341836e6:	4933      	ldr	r1, [pc, #204]	@ (341837b4 <HAL_RCCEx_PeriphCLKConfig+0xa50>)
341836e8:	428b      	cmp	r3, r1
341836ea:	f000 8710 	beq.w	3418450e <HAL_RCCEx_PeriphCLKConfig+0x17aa>
341836ee:	4932      	ldr	r1, [pc, #200]	@ (341837b8 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
341836f0:	428b      	cmp	r3, r1
341836f2:	f001 81af 	beq.w	34184a54 <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
341836f6:	4931      	ldr	r1, [pc, #196]	@ (341837bc <HAL_RCCEx_PeriphCLKConfig+0xa58>)
341836f8:	428b      	cmp	r3, r1
341836fa:	f000 83c2 	beq.w	34183e82 <HAL_RCCEx_PeriphCLKConfig+0x111e>
341836fe:	4e1d      	ldr	r6, [pc, #116]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183700:	fa5f fc83 	uxtb.w	ip, r3
34183704:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183708:	f85c 1006 	ldr.w	r1, [ip, r6]
3418370c:	0e1d      	lsrs	r5, r3, #24
3418370e:	fa05 f50e 	lsl.w	r5, r5, lr
34183712:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183716:	ea21 0105 	bic.w	r1, r1, r5
3418371a:	fa03 f30e 	lsl.w	r3, r3, lr
3418371e:	430b      	orrs	r3, r1
34183720:	f84c 3006 	str.w	r3, [ip, r6]
34183724:	0696      	lsls	r6, r2, #26
34183726:	d551      	bpl.n	341837cc <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183728:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
3418372c:	4924      	ldr	r1, [pc, #144]	@ (341837c0 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
3418372e:	428b      	cmp	r3, r1
34183730:	f000 8471 	beq.w	34184016 <HAL_RCCEx_PeriphCLKConfig+0x12b2>
34183734:	4923      	ldr	r1, [pc, #140]	@ (341837c4 <HAL_RCCEx_PeriphCLKConfig+0xa60>)
34183736:	428b      	cmp	r3, r1
34183738:	f001 82c8 	beq.w	34184ccc <HAL_RCCEx_PeriphCLKConfig+0x1f68>
3418373c:	4922      	ldr	r1, [pc, #136]	@ (341837c8 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
3418373e:	428b      	cmp	r3, r1
34183740:	f000 838e 	beq.w	34183e60 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
34183744:	4e0b      	ldr	r6, [pc, #44]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183746:	fa5f fc83 	uxtb.w	ip, r3
3418374a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418374e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183752:	0e1d      	lsrs	r5, r3, #24
34183754:	fa05 f50e 	lsl.w	r5, r5, lr
34183758:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418375c:	ea21 0105 	bic.w	r1, r1, r5
34183760:	fa03 f30e 	lsl.w	r3, r3, lr
34183764:	430b      	orrs	r3, r1
34183766:	f84c 3006 	str.w	r3, [ip, r6]
3418376a:	e02f      	b.n	341837cc <HAL_RCCEx_PeriphCLKConfig+0xa68>
3418376c:	0701182c 	.word	0x0701182c
34183770:	56028000 	.word	0x56028000
34183774:	56028144 	.word	0x56028144
34183778:	07021418 	.word	0x07021418
3418377c:	07031418 	.word	0x07031418
34183780:	07011418 	.word	0x07011418
34183784:	07021818 	.word	0x07021818
34183788:	07031818 	.word	0x07031818
3418378c:	07011818 	.word	0x07011818
34183790:	07020420 	.word	0x07020420
34183794:	07030420 	.word	0x07030420
34183798:	07010420 	.word	0x07010420
3418379c:	07020820 	.word	0x07020820
341837a0:	07030820 	.word	0x07030820
341837a4:	07010820 	.word	0x07010820
341837a8:	07020c20 	.word	0x07020c20
341837ac:	07030c20 	.word	0x07030c20
341837b0:	07010c20 	.word	0x07010c20
341837b4:	07021020 	.word	0x07021020
341837b8:	07031020 	.word	0x07031020
341837bc:	07011020 	.word	0x07011020
341837c0:	07021420 	.word	0x07021420
341837c4:	07031420 	.word	0x07031420
341837c8:	07011420 	.word	0x07011420
341837cc:	0655      	lsls	r5, r2, #25
341837ce:	d520      	bpl.n	34183812 <HAL_RCCEx_PeriphCLKConfig+0xaae>
341837d0:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341837d4:	49c4      	ldr	r1, [pc, #784]	@ (34183ae8 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
341837d6:	428b      	cmp	r3, r1
341837d8:	f000 8782 	beq.w	341846e0 <HAL_RCCEx_PeriphCLKConfig+0x197c>
341837dc:	49c3      	ldr	r1, [pc, #780]	@ (34183aec <HAL_RCCEx_PeriphCLKConfig+0xd88>)
341837de:	428b      	cmp	r3, r1
341837e0:	f000 87a7 	beq.w	34184732 <HAL_RCCEx_PeriphCLKConfig+0x19ce>
341837e4:	49c2      	ldr	r1, [pc, #776]	@ (34183af0 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
341837e6:	428b      	cmp	r3, r1
341837e8:	f000 8362 	beq.w	34183eb0 <HAL_RCCEx_PeriphCLKConfig+0x114c>
341837ec:	4ec1      	ldr	r6, [pc, #772]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341837ee:	fa5f fc83 	uxtb.w	ip, r3
341837f2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341837f6:	f85c 1006 	ldr.w	r1, [ip, r6]
341837fa:	0e1d      	lsrs	r5, r3, #24
341837fc:	fa05 f50e 	lsl.w	r5, r5, lr
34183800:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183804:	ea21 0105 	bic.w	r1, r1, r5
34183808:	fa03 f30e 	lsl.w	r3, r3, lr
3418380c:	430b      	orrs	r3, r1
3418380e:	f84c 3006 	str.w	r3, [ip, r6]
34183812:	05d0      	lsls	r0, r2, #23
34183814:	d520      	bpl.n	34183858 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
34183816:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
3418381a:	49b7      	ldr	r1, [pc, #732]	@ (34183af8 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
3418381c:	428b      	cmp	r3, r1
3418381e:	f000 8735 	beq.w	3418468c <HAL_RCCEx_PeriphCLKConfig+0x1928>
34183822:	49b6      	ldr	r1, [pc, #728]	@ (34183afc <HAL_RCCEx_PeriphCLKConfig+0xd98>)
34183824:	428b      	cmp	r3, r1
34183826:	f000 8799 	beq.w	3418475c <HAL_RCCEx_PeriphCLKConfig+0x19f8>
3418382a:	49b5      	ldr	r1, [pc, #724]	@ (34183b00 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
3418382c:	428b      	cmp	r3, r1
3418382e:	f000 834f 	beq.w	34183ed0 <HAL_RCCEx_PeriphCLKConfig+0x116c>
34183832:	4eb0      	ldr	r6, [pc, #704]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183834:	fa5f fc83 	uxtb.w	ip, r3
34183838:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418383c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183840:	0e1d      	lsrs	r5, r3, #24
34183842:	fa05 f50e 	lsl.w	r5, r5, lr
34183846:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418384a:	ea21 0105 	bic.w	r1, r1, r5
3418384e:	fa03 f30e 	lsl.w	r3, r3, lr
34183852:	430b      	orrs	r3, r1
34183854:	f84c 3006 	str.w	r3, [ip, r6]
34183858:	0591      	lsls	r1, r2, #22
3418385a:	d520      	bpl.n	3418389e <HAL_RCCEx_PeriphCLKConfig+0xb3a>
3418385c:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34183860:	49a8      	ldr	r1, [pc, #672]	@ (34183b04 <HAL_RCCEx_PeriphCLKConfig+0xda0>)
34183862:	428b      	cmp	r3, r1
34183864:	f000 8372 	beq.w	34183f4c <HAL_RCCEx_PeriphCLKConfig+0x11e8>
34183868:	49a7      	ldr	r1, [pc, #668]	@ (34183b08 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
3418386a:	428b      	cmp	r3, r1
3418386c:	f001 809e 	beq.w	341849ac <HAL_RCCEx_PeriphCLKConfig+0x1c48>
34183870:	49a6      	ldr	r1, [pc, #664]	@ (34183b0c <HAL_RCCEx_PeriphCLKConfig+0xda8>)
34183872:	428b      	cmp	r3, r1
34183874:	f000 8340 	beq.w	34183ef8 <HAL_RCCEx_PeriphCLKConfig+0x1194>
34183878:	4e9e      	ldr	r6, [pc, #632]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418387a:	fa5f fc83 	uxtb.w	ip, r3
3418387e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183882:	f85c 1006 	ldr.w	r1, [ip, r6]
34183886:	0e1d      	lsrs	r5, r3, #24
34183888:	fa05 f50e 	lsl.w	r5, r5, lr
3418388c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183890:	ea21 0105 	bic.w	r1, r1, r5
34183894:	fa03 f30e 	lsl.w	r3, r3, lr
34183898:	430b      	orrs	r3, r1
3418389a:	f84c 3006 	str.w	r3, [ip, r6]
3418389e:	0553      	lsls	r3, r2, #21
341838a0:	d520      	bpl.n	341838e4 <HAL_RCCEx_PeriphCLKConfig+0xb80>
341838a2:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
341838a6:	499a      	ldr	r1, [pc, #616]	@ (34183b10 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
341838a8:	428b      	cmp	r3, r1
341838aa:	f000 86b1 	beq.w	34184610 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
341838ae:	4999      	ldr	r1, [pc, #612]	@ (34183b14 <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
341838b0:	428b      	cmp	r3, r1
341838b2:	f000 8768 	beq.w	34184786 <HAL_RCCEx_PeriphCLKConfig+0x1a22>
341838b6:	4998      	ldr	r1, [pc, #608]	@ (34183b18 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
341838b8:	428b      	cmp	r3, r1
341838ba:	f000 8313 	beq.w	34183ee4 <HAL_RCCEx_PeriphCLKConfig+0x1180>
341838be:	4e8d      	ldr	r6, [pc, #564]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341838c0:	fa5f fc83 	uxtb.w	ip, r3
341838c4:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341838c8:	f85c 1006 	ldr.w	r1, [ip, r6]
341838cc:	0e1d      	lsrs	r5, r3, #24
341838ce:	fa05 f50e 	lsl.w	r5, r5, lr
341838d2:	f3c3 4307 	ubfx	r3, r3, #16, #8
341838d6:	ea21 0105 	bic.w	r1, r1, r5
341838da:	fa03 f30e 	lsl.w	r3, r3, lr
341838de:	430b      	orrs	r3, r1
341838e0:	f84c 3006 	str.w	r3, [ip, r6]
341838e4:	0517      	lsls	r7, r2, #20
341838e6:	d520      	bpl.n	3418392a <HAL_RCCEx_PeriphCLKConfig+0xbc6>
341838e8:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
341838ec:	498b      	ldr	r1, [pc, #556]	@ (34183b1c <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
341838ee:	428b      	cmp	r3, r1
341838f0:	f000 85b9 	beq.w	34184466 <HAL_RCCEx_PeriphCLKConfig+0x1702>
341838f4:	498a      	ldr	r1, [pc, #552]	@ (34183b20 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
341838f6:	428b      	cmp	r3, r1
341838f8:	f001 817d 	beq.w	34184bf6 <HAL_RCCEx_PeriphCLKConfig+0x1e92>
341838fc:	4989      	ldr	r1, [pc, #548]	@ (34183b24 <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
341838fe:	428b      	cmp	r3, r1
34183900:	f000 8304 	beq.w	34183f0c <HAL_RCCEx_PeriphCLKConfig+0x11a8>
34183904:	4e7b      	ldr	r6, [pc, #492]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183906:	fa5f fc83 	uxtb.w	ip, r3
3418390a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418390e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183912:	0e1d      	lsrs	r5, r3, #24
34183914:	fa05 f50e 	lsl.w	r5, r5, lr
34183918:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418391c:	ea21 0105 	bic.w	r1, r1, r5
34183920:	fa03 f30e 	lsl.w	r3, r3, lr
34183924:	430b      	orrs	r3, r1
34183926:	f84c 3006 	str.w	r3, [ip, r6]
3418392a:	04d6      	lsls	r6, r2, #19
3418392c:	d520      	bpl.n	34183970 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
3418392e:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
34183932:	497d      	ldr	r1, [pc, #500]	@ (34183b28 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
34183934:	428b      	cmp	r3, r1
34183936:	f000 86be 	beq.w	341846b6 <HAL_RCCEx_PeriphCLKConfig+0x1952>
3418393a:	497c      	ldr	r1, [pc, #496]	@ (34183b2c <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
3418393c:	428b      	cmp	r3, r1
3418393e:	f000 8737 	beq.w	341847b0 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
34183942:	497b      	ldr	r1, [pc, #492]	@ (34183b30 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
34183944:	428b      	cmp	r3, r1
34183946:	f000 82c8 	beq.w	34183eda <HAL_RCCEx_PeriphCLKConfig+0x1176>
3418394a:	4e6a      	ldr	r6, [pc, #424]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418394c:	fa5f fc83 	uxtb.w	ip, r3
34183950:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183954:	f85c 1006 	ldr.w	r1, [ip, r6]
34183958:	0e1d      	lsrs	r5, r3, #24
3418395a:	fa05 f50e 	lsl.w	r5, r5, lr
3418395e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183962:	ea21 0105 	bic.w	r1, r1, r5
34183966:	fa03 f30e 	lsl.w	r3, r3, lr
3418396a:	430b      	orrs	r3, r1
3418396c:	f84c 3006 	str.w	r3, [ip, r6]
34183970:	0495      	lsls	r5, r2, #18
34183972:	d520      	bpl.n	341839b6 <HAL_RCCEx_PeriphCLKConfig+0xc52>
34183974:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
34183978:	496e      	ldr	r1, [pc, #440]	@ (34183b34 <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
3418397a:	428b      	cmp	r3, r1
3418397c:	f000 82fa 	beq.w	34183f74 <HAL_RCCEx_PeriphCLKConfig+0x1210>
34183980:	496d      	ldr	r1, [pc, #436]	@ (34183b38 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
34183982:	428b      	cmp	r3, r1
34183984:	f001 814c 	beq.w	34184c20 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
34183988:	496c      	ldr	r1, [pc, #432]	@ (34183b3c <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
3418398a:	428b      	cmp	r3, r1
3418398c:	f000 82b9 	beq.w	34183f02 <HAL_RCCEx_PeriphCLKConfig+0x119e>
34183990:	4e58      	ldr	r6, [pc, #352]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183992:	fa5f fc83 	uxtb.w	ip, r3
34183996:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418399a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418399e:	0e1d      	lsrs	r5, r3, #24
341839a0:	fa05 f50e 	lsl.w	r5, r5, lr
341839a4:	f3c3 4307 	ubfx	r3, r3, #16, #8
341839a8:	ea21 0105 	bic.w	r1, r1, r5
341839ac:	fa03 f30e 	lsl.w	r3, r3, lr
341839b0:	430b      	orrs	r3, r1
341839b2:	f84c 3006 	str.w	r3, [ip, r6]
341839b6:	0450      	lsls	r0, r2, #17
341839b8:	d520      	bpl.n	341839fc <HAL_RCCEx_PeriphCLKConfig+0xc98>
341839ba:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
341839be:	4960      	ldr	r1, [pc, #384]	@ (34183b40 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
341839c0:	428b      	cmp	r3, r1
341839c2:	f000 8610 	beq.w	341845e6 <HAL_RCCEx_PeriphCLKConfig+0x1882>
341839c6:	495f      	ldr	r1, [pc, #380]	@ (34183b44 <HAL_RCCEx_PeriphCLKConfig+0xde0>)
341839c8:	428b      	cmp	r3, r1
341839ca:	f000 87da 	beq.w	34184982 <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
341839ce:	495e      	ldr	r1, [pc, #376]	@ (34183b48 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
341839d0:	428b      	cmp	r3, r1
341839d2:	f000 828c 	beq.w	34183eee <HAL_RCCEx_PeriphCLKConfig+0x118a>
341839d6:	4e47      	ldr	r6, [pc, #284]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341839d8:	fa5f fc83 	uxtb.w	ip, r3
341839dc:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341839e0:	f85c 1006 	ldr.w	r1, [ip, r6]
341839e4:	0e1d      	lsrs	r5, r3, #24
341839e6:	fa05 f50e 	lsl.w	r5, r5, lr
341839ea:	f3c3 4307 	ubfx	r3, r3, #16, #8
341839ee:	ea21 0105 	bic.w	r1, r1, r5
341839f2:	fa03 f30e 	lsl.w	r3, r3, lr
341839f6:	430b      	orrs	r3, r1
341839f8:	f84c 3006 	str.w	r3, [ip, r6]
341839fc:	0411      	lsls	r1, r2, #16
341839fe:	d520      	bpl.n	34183a42 <HAL_RCCEx_PeriphCLKConfig+0xcde>
34183a00:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
34183a04:	4951      	ldr	r1, [pc, #324]	@ (34183b4c <HAL_RCCEx_PeriphCLKConfig+0xde8>)
34183a06:	428b      	cmp	r3, r1
34183a08:	f000 8518 	beq.w	3418443c <HAL_RCCEx_PeriphCLKConfig+0x16d8>
34183a0c:	4950      	ldr	r1, [pc, #320]	@ (34183b50 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
34183a0e:	428b      	cmp	r3, r1
34183a10:	f000 8736 	beq.w	34184880 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
34183a14:	494f      	ldr	r1, [pc, #316]	@ (34183b54 <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
34183a16:	428b      	cmp	r3, r1
34183a18:	f000 827d 	beq.w	34183f16 <HAL_RCCEx_PeriphCLKConfig+0x11b2>
34183a1c:	4e35      	ldr	r6, [pc, #212]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183a1e:	fa5f fc83 	uxtb.w	ip, r3
34183a22:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183a26:	f85c 1006 	ldr.w	r1, [ip, r6]
34183a2a:	0e1d      	lsrs	r5, r3, #24
34183a2c:	fa05 f50e 	lsl.w	r5, r5, lr
34183a30:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a34:	ea21 0105 	bic.w	r1, r1, r5
34183a38:	fa03 f30e 	lsl.w	r3, r3, lr
34183a3c:	430b      	orrs	r3, r1
34183a3e:	f84c 3006 	str.w	r3, [ip, r6]
34183a42:	03d3      	lsls	r3, r2, #15
34183a44:	d520      	bpl.n	34183a88 <HAL_RCCEx_PeriphCLKConfig+0xd24>
34183a46:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
34183a4a:	4943      	ldr	r1, [pc, #268]	@ (34183b58 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
34183a4c:	428b      	cmp	r3, r1
34183a4e:	f000 834b 	beq.w	341840e8 <HAL_RCCEx_PeriphCLKConfig+0x1384>
34183a52:	4942      	ldr	r1, [pc, #264]	@ (34183b5c <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
34183a54:	428b      	cmp	r3, r1
34183a56:	f000 8728 	beq.w	341848aa <HAL_RCCEx_PeriphCLKConfig+0x1b46>
34183a5a:	4941      	ldr	r1, [pc, #260]	@ (34183b60 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
34183a5c:	428b      	cmp	r3, r1
34183a5e:	f000 825f 	beq.w	34183f20 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
34183a62:	4e24      	ldr	r6, [pc, #144]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183a64:	fa5f fc83 	uxtb.w	ip, r3
34183a68:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183a6c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183a70:	0e1d      	lsrs	r5, r3, #24
34183a72:	fa05 f50e 	lsl.w	r5, r5, lr
34183a76:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a7a:	ea21 0105 	bic.w	r1, r1, r5
34183a7e:	fa03 f30e 	lsl.w	r3, r3, lr
34183a82:	430b      	orrs	r3, r1
34183a84:	f84c 3006 	str.w	r3, [ip, r6]
34183a88:	0397      	lsls	r7, r2, #14
34183a8a:	d520      	bpl.n	34183ace <HAL_RCCEx_PeriphCLKConfig+0xd6a>
34183a8c:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
34183a90:	4934      	ldr	r1, [pc, #208]	@ (34183b64 <HAL_RCCEx_PeriphCLKConfig+0xe00>)
34183a92:	428b      	cmp	r3, r1
34183a94:	f000 84fc 	beq.w	34184490 <HAL_RCCEx_PeriphCLKConfig+0x172c>
34183a98:	4933      	ldr	r1, [pc, #204]	@ (34183b68 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
34183a9a:	428b      	cmp	r3, r1
34183a9c:	f000 87c5 	beq.w	34184a2a <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
34183aa0:	4932      	ldr	r1, [pc, #200]	@ (34183b6c <HAL_RCCEx_PeriphCLKConfig+0xe08>)
34183aa2:	428b      	cmp	r3, r1
34183aa4:	f000 8241 	beq.w	34183f2a <HAL_RCCEx_PeriphCLKConfig+0x11c6>
34183aa8:	4e12      	ldr	r6, [pc, #72]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183aaa:	fa5f fc83 	uxtb.w	ip, r3
34183aae:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183ab2:	f85c 1006 	ldr.w	r1, [ip, r6]
34183ab6:	0e1d      	lsrs	r5, r3, #24
34183ab8:	fa05 f50e 	lsl.w	r5, r5, lr
34183abc:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183ac0:	ea21 0105 	bic.w	r1, r1, r5
34183ac4:	fa03 f30e 	lsl.w	r3, r3, lr
34183ac8:	430b      	orrs	r3, r1
34183aca:	f84c 3006 	str.w	r3, [ip, r6]
34183ace:	0356      	lsls	r6, r2, #13
34183ad0:	d575      	bpl.n	34183bbe <HAL_RCCEx_PeriphCLKConfig+0xe5a>
34183ad2:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34183ad6:	4926      	ldr	r1, [pc, #152]	@ (34183b70 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
34183ad8:	428b      	cmp	r3, r1
34183ada:	f000 84ee 	beq.w	341844ba <HAL_RCCEx_PeriphCLKConfig+0x1756>
34183ade:	4925      	ldr	r1, [pc, #148]	@ (34183b74 <HAL_RCCEx_PeriphCLKConfig+0xe10>)
34183ae0:	428b      	cmp	r3, r1
34183ae2:	d14d      	bne.n	34183b80 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
34183ae4:	e048      	b.n	34183b78 <HAL_RCCEx_PeriphCLKConfig+0xe14>
34183ae6:	bf00      	nop
34183ae8:	07021820 	.word	0x07021820
34183aec:	07031820 	.word	0x07031820
34183af0:	07011820 	.word	0x07011820
34183af4:	56028144 	.word	0x56028144
34183af8:	07020030 	.word	0x07020030
34183afc:	07030030 	.word	0x07030030
34183b00:	07010030 	.word	0x07010030
34183b04:	07020430 	.word	0x07020430
34183b08:	07030430 	.word	0x07030430
34183b0c:	07010430 	.word	0x07010430
34183b10:	07020830 	.word	0x07020830
34183b14:	07030830 	.word	0x07030830
34183b18:	07010830 	.word	0x07010830
34183b1c:	07020c30 	.word	0x07020c30
34183b20:	07030c30 	.word	0x07030c30
34183b24:	07010c30 	.word	0x07010c30
34183b28:	07021030 	.word	0x07021030
34183b2c:	07031030 	.word	0x07031030
34183b30:	07011030 	.word	0x07011030
34183b34:	07021430 	.word	0x07021430
34183b38:	07031430 	.word	0x07031430
34183b3c:	07011430 	.word	0x07011430
34183b40:	07021830 	.word	0x07021830
34183b44:	07031830 	.word	0x07031830
34183b48:	07011830 	.word	0x07011830
34183b4c:	07021c30 	.word	0x07021c30
34183b50:	07031c30 	.word	0x07031c30
34183b54:	07011c30 	.word	0x07011c30
34183b58:	07020034 	.word	0x07020034
34183b5c:	07030034 	.word	0x07030034
34183b60:	07010034 	.word	0x07010034
34183b64:	07020434 	.word	0x07020434
34183b68:	07030434 	.word	0x07030434
34183b6c:	07010434 	.word	0x07010434
34183b70:	03020c14 	.word	0x03020c14
34183b74:	03010c14 	.word	0x03010c14
34183b78:	2540      	movs	r5, #64	@ 0x40
34183b7a:	49d0      	ldr	r1, [pc, #832]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b7c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183b80:	4ecf      	ldr	r6, [pc, #828]	@ (34183ec0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183b82:	fa5f fc83 	uxtb.w	ip, r3
34183b86:	f85c 1006 	ldr.w	r1, [ip, r6]
34183b8a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183b8e:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183b92:	fa05 f50e 	lsl.w	r5, r5, lr
34183b96:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183b9a:	ea21 0105 	bic.w	r1, r1, r5
34183b9e:	fa03 f30e 	lsl.w	r3, r3, lr
34183ba2:	430b      	orrs	r3, r1
34183ba4:	f84c 3006 	str.w	r3, [ip, r6]
34183ba8:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34183bac:	49c3      	ldr	r1, [pc, #780]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183bae:	2b00      	cmp	r3, #0
34183bb0:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183bb2:	bfb4      	ite	lt
34183bb4:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183bb8:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183bbc:	654b      	str	r3, [r1, #84]	@ 0x54
34183bbe:	02d5      	lsls	r5, r2, #11
34183bc0:	d52b      	bpl.n	34183c1a <HAL_RCCEx_PeriphCLKConfig+0xeb6>
34183bc2:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183bc6:	49bf      	ldr	r1, [pc, #764]	@ (34183ec4 <HAL_RCCEx_PeriphCLKConfig+0x1160>)
34183bc8:	428b      	cmp	r3, r1
34183bca:	f000 848b 	beq.w	341844e4 <HAL_RCCEx_PeriphCLKConfig+0x1780>
34183bce:	49be      	ldr	r1, [pc, #760]	@ (34183ec8 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
34183bd0:	428b      	cmp	r3, r1
34183bd2:	d103      	bne.n	34183bdc <HAL_RCCEx_PeriphCLKConfig+0xe78>
34183bd4:	2540      	movs	r5, #64	@ 0x40
34183bd6:	49b9      	ldr	r1, [pc, #740]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183bd8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183bdc:	4eb8      	ldr	r6, [pc, #736]	@ (34183ec0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183bde:	fa5f fc83 	uxtb.w	ip, r3
34183be2:	f85c 1006 	ldr.w	r1, [ip, r6]
34183be6:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183bea:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183bee:	fa05 f50e 	lsl.w	r5, r5, lr
34183bf2:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183bf6:	ea21 0105 	bic.w	r1, r1, r5
34183bfa:	fa03 f30e 	lsl.w	r3, r3, lr
34183bfe:	430b      	orrs	r3, r1
34183c00:	f84c 3006 	str.w	r3, [ip, r6]
34183c04:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183c08:	49ac      	ldr	r1, [pc, #688]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c0a:	2b00      	cmp	r3, #0
34183c0c:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183c0e:	bfb4      	ite	lt
34183c10:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183c14:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183c18:	654b      	str	r3, [r1, #84]	@ 0x54
34183c1a:	0310      	lsls	r0, r2, #12
34183c1c:	d520      	bpl.n	34183c60 <HAL_RCCEx_PeriphCLKConfig+0xefc>
34183c1e:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183c22:	4ea7      	ldr	r6, [pc, #668]	@ (34183ec0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183c24:	fa5f fc83 	uxtb.w	ip, r3
34183c28:	f85c 1006 	ldr.w	r1, [ip, r6]
34183c2c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183c30:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183c34:	fa05 f50e 	lsl.w	r5, r5, lr
34183c38:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183c3c:	ea21 0105 	bic.w	r1, r1, r5
34183c40:	fa03 f30e 	lsl.w	r3, r3, lr
34183c44:	430b      	orrs	r3, r1
34183c46:	f84c 3006 	str.w	r3, [ip, r6]
34183c4a:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183c4e:	499b      	ldr	r1, [pc, #620]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c50:	2b00      	cmp	r3, #0
34183c52:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183c54:	bfb4      	ite	lt
34183c56:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183c5a:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183c5e:	654b      	str	r3, [r1, #84]	@ 0x54
34183c60:	0291      	lsls	r1, r2, #10
34183c62:	d520      	bpl.n	34183ca6 <HAL_RCCEx_PeriphCLKConfig+0xf42>
34183c64:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183c68:	4e95      	ldr	r6, [pc, #596]	@ (34183ec0 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183c6a:	fa5f fc83 	uxtb.w	ip, r3
34183c6e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183c72:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183c76:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183c7a:	fa05 f50e 	lsl.w	r5, r5, lr
34183c7e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183c82:	ea21 0105 	bic.w	r1, r1, r5
34183c86:	fa03 f30e 	lsl.w	r3, r3, lr
34183c8a:	430b      	orrs	r3, r1
34183c8c:	f84c 3006 	str.w	r3, [ip, r6]
34183c90:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183c94:	4989      	ldr	r1, [pc, #548]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c96:	2b00      	cmp	r3, #0
34183c98:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183c9a:	bfb4      	ite	lt
34183c9c:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183ca0:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183ca4:	654b      	str	r3, [r1, #84]	@ 0x54
34183ca6:	0613      	lsls	r3, r2, #24
34183ca8:	d508      	bpl.n	34183cbc <HAL_RCCEx_PeriphCLKConfig+0xf58>
34183caa:	4a84      	ldr	r2, [pc, #528]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cac:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
34183cb0:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183cb2:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34183cb6:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
34183cba:	6253      	str	r3, [r2, #36]	@ 0x24
34183cbc:	4640      	mov	r0, r8
34183cbe:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
34183cc2:	f400 7540 	and.w	r5, r0, #768	@ 0x300
34183cc6:	428d      	cmp	r5, r1
34183cc8:	f43f a85e 	beq.w	34182d88 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183ccc:	497f      	ldr	r1, [pc, #508]	@ (34183ecc <HAL_RCCEx_PeriphCLKConfig+0x1168>)
34183cce:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
34183cd0:	f045 0501 	orr.w	r5, r5, #1
34183cd4:	62cd      	str	r5, [r1, #44]	@ 0x2c
34183cd6:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
34183cd8:	07cd      	lsls	r5, r1, #31
34183cda:	f53f a855 	bmi.w	34182d88 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183cde:	f04f 0801 	mov.w	r8, #1
34183ce2:	f7ff b865 	b.w	34182db0 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34183ce6:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183cea:	4d74      	ldr	r5, [pc, #464]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cec:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183cee:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
34183cf2:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183cf4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183cf8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183cfc:	3f01      	subs	r7, #1
34183cfe:	4301      	orrs	r1, r0
34183d00:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183d04:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
34183d08:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183d0c:	f7ff b873 	b.w	34182df6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183d10:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183d14:	4d69      	ldr	r5, [pc, #420]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d16:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183d18:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34183d1c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183d1e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183d22:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183d26:	3f01      	subs	r7, #1
34183d28:	4301      	orrs	r1, r0
34183d2a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183d2e:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34183d32:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183d36:	f7ff b85e 	b.w	34182df6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183d3a:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34183d3e:	4d5f      	ldr	r5, [pc, #380]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d40:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34183d44:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
34183d48:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34183d4c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183d50:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183d54:	3f01      	subs	r7, #1
34183d56:	4301      	orrs	r1, r0
34183d58:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183d5c:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
34183d60:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183d64:	f7ff b847 	b.w	34182df6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183d68:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34183d6c:	4d53      	ldr	r5, [pc, #332]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d6e:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34183d72:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
34183d76:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34183d7a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183d7e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183d82:	3f01      	subs	r7, #1
34183d84:	4301      	orrs	r1, r0
34183d86:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183d8a:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
34183d8e:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183d92:	f7ff b830 	b.w	34182df6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183d96:	2640      	movs	r6, #64	@ 0x40
34183d98:	4d48      	ldr	r5, [pc, #288]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d9a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d9e:	f7ff b9eb 	b.w	34183178 <HAL_RCCEx_PeriphCLKConfig+0x414>
34183da2:	2640      	movs	r6, #64	@ 0x40
34183da4:	4d45      	ldr	r5, [pc, #276]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183da6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183daa:	f7ff ba69 	b.w	34183280 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34183dae:	2640      	movs	r6, #64	@ 0x40
34183db0:	4d42      	ldr	r5, [pc, #264]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183db2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183db6:	f7ff ba21 	b.w	341831fc <HAL_RCCEx_PeriphCLKConfig+0x498>
34183dba:	2640      	movs	r6, #64	@ 0x40
34183dbc:	4d3f      	ldr	r5, [pc, #252]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dbe:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183dc2:	f7ff b9fa 	b.w	341831ba <HAL_RCCEx_PeriphCLKConfig+0x456>
34183dc6:	2640      	movs	r6, #64	@ 0x40
34183dc8:	4d3c      	ldr	r5, [pc, #240]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dca:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183dce:	f7ff b8a2 	b.w	34182f16 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34183dd2:	2640      	movs	r6, #64	@ 0x40
34183dd4:	4d39      	ldr	r5, [pc, #228]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dd6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183dda:	f7ff b866 	b.w	34182eaa <HAL_RCCEx_PeriphCLKConfig+0x146>
34183dde:	2640      	movs	r6, #64	@ 0x40
34183de0:	4936      	ldr	r1, [pc, #216]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183de2:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183de6:	f7ff b8d5 	b.w	34182f94 <HAL_RCCEx_PeriphCLKConfig+0x230>
34183dea:	2640      	movs	r6, #64	@ 0x40
34183dec:	4d33      	ldr	r5, [pc, #204]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dee:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183df2:	f7ff ba66 	b.w	341832c2 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34183df6:	2640      	movs	r6, #64	@ 0x40
34183df8:	4d30      	ldr	r5, [pc, #192]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dfa:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183dfe:	f7ff b812 	b.w	34182e26 <HAL_RCCEx_PeriphCLKConfig+0xc2>
34183e02:	2640      	movs	r6, #64	@ 0x40
34183e04:	4d2d      	ldr	r5, [pc, #180]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e06:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183e0a:	f7ff b82d 	b.w	34182e68 <HAL_RCCEx_PeriphCLKConfig+0x104>
34183e0e:	2640      	movs	r6, #64	@ 0x40
34183e10:	4d2a      	ldr	r5, [pc, #168]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e12:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183e16:	f7ff b89f 	b.w	34182f58 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34183e1a:	2640      	movs	r6, #64	@ 0x40
34183e1c:	4d27      	ldr	r5, [pc, #156]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e1e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183e22:	f7ff ba0c 	b.w	3418323e <HAL_RCCEx_PeriphCLKConfig+0x4da>
34183e26:	2640      	movs	r6, #64	@ 0x40
34183e28:	4924      	ldr	r1, [pc, #144]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e2a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e2e:	f7ff b85a 	b.w	34182ee6 <HAL_RCCEx_PeriphCLKConfig+0x182>
34183e32:	2640      	movs	r6, #64	@ 0x40
34183e34:	4921      	ldr	r1, [pc, #132]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e36:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e3a:	f7ff b8c8 	b.w	34182fce <HAL_RCCEx_PeriphCLKConfig+0x26a>
34183e3e:	2540      	movs	r5, #64	@ 0x40
34183e40:	491e      	ldr	r1, [pc, #120]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e42:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e46:	f7ff bbb9 	b.w	341835bc <HAL_RCCEx_PeriphCLKConfig+0x858>
34183e4a:	2540      	movs	r5, #64	@ 0x40
34183e4c:	491b      	ldr	r1, [pc, #108]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e4e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e52:	e431      	b.n	341836b8 <HAL_RCCEx_PeriphCLKConfig+0x954>
34183e54:	2540      	movs	r5, #64	@ 0x40
34183e56:	4919      	ldr	r1, [pc, #100]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e58:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e5c:	f7ff bbe6 	b.w	3418362c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34183e60:	2540      	movs	r5, #64	@ 0x40
34183e62:	4916      	ldr	r1, [pc, #88]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e64:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e68:	e46c      	b.n	34183744 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34183e6a:	2540      	movs	r5, #64	@ 0x40
34183e6c:	4b13      	ldr	r3, [pc, #76]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e6e:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
34183e72:	f7ff bbc3 	b.w	341835fc <HAL_RCCEx_PeriphCLKConfig+0x898>
34183e76:	2640      	movs	r6, #64	@ 0x40
34183e78:	4910      	ldr	r1, [pc, #64]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e7a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e7e:	f7ff bb4c 	b.w	3418351a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34183e82:	2540      	movs	r5, #64	@ 0x40
34183e84:	490d      	ldr	r1, [pc, #52]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e86:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e8a:	e438      	b.n	341836fe <HAL_RCCEx_PeriphCLKConfig+0x99a>
34183e8c:	2640      	movs	r6, #64	@ 0x40
34183e8e:	490b      	ldr	r1, [pc, #44]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e90:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e94:	f7ff bb12 	b.w	341834bc <HAL_RCCEx_PeriphCLKConfig+0x758>
34183e98:	2540      	movs	r5, #64	@ 0x40
34183e9a:	4908      	ldr	r1, [pc, #32]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e9c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ea0:	f7ff bbe7 	b.w	34183672 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34183ea4:	2640      	movs	r6, #64	@ 0x40
34183ea6:	4d05      	ldr	r5, [pc, #20]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ea8:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183eac:	f7ff bb62 	b.w	34183574 <HAL_RCCEx_PeriphCLKConfig+0x810>
34183eb0:	2540      	movs	r5, #64	@ 0x40
34183eb2:	4902      	ldr	r1, [pc, #8]	@ (34183ebc <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183eb4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183eb8:	e498      	b.n	341837ec <HAL_RCCEx_PeriphCLKConfig+0xa88>
34183eba:	bf00      	nop
34183ebc:	56028000 	.word	0x56028000
34183ec0:	56028144 	.word	0x56028144
34183ec4:	03021414 	.word	0x03021414
34183ec8:	03011414 	.word	0x03011414
34183ecc:	56024800 	.word	0x56024800
34183ed0:	2540      	movs	r5, #64	@ 0x40
34183ed2:	49cf      	ldr	r1, [pc, #828]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ed4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ed8:	e4ab      	b.n	34183832 <HAL_RCCEx_PeriphCLKConfig+0xace>
34183eda:	2540      	movs	r5, #64	@ 0x40
34183edc:	49cc      	ldr	r1, [pc, #816]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ede:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ee2:	e532      	b.n	3418394a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34183ee4:	2540      	movs	r5, #64	@ 0x40
34183ee6:	49ca      	ldr	r1, [pc, #808]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ee8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183eec:	e4e7      	b.n	341838be <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34183eee:	2540      	movs	r5, #64	@ 0x40
34183ef0:	49c7      	ldr	r1, [pc, #796]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ef2:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ef6:	e56e      	b.n	341839d6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
34183ef8:	2540      	movs	r5, #64	@ 0x40
34183efa:	49c5      	ldr	r1, [pc, #788]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183efc:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183f00:	e4ba      	b.n	34183878 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183f02:	2540      	movs	r5, #64	@ 0x40
34183f04:	49c2      	ldr	r1, [pc, #776]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f06:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183f0a:	e541      	b.n	34183990 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183f0c:	2540      	movs	r5, #64	@ 0x40
34183f0e:	49c0      	ldr	r1, [pc, #768]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f10:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183f14:	e4f6      	b.n	34183904 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34183f16:	2540      	movs	r5, #64	@ 0x40
34183f18:	49bd      	ldr	r1, [pc, #756]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f1a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183f1e:	e57d      	b.n	34183a1c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34183f20:	2540      	movs	r5, #64	@ 0x40
34183f22:	49bb      	ldr	r1, [pc, #748]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f24:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183f28:	e59b      	b.n	34183a62 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34183f2a:	2540      	movs	r5, #64	@ 0x40
34183f2c:	49b8      	ldr	r1, [pc, #736]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f2e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183f32:	e5b9      	b.n	34183aa8 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34183f34:	4db6      	ldr	r5, [pc, #728]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f36:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
34183f3a:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34183f3e:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
34183f42:	4308      	orrs	r0, r1
34183f44:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
34183f48:	f7fe bf28 	b.w	34182d9c <HAL_RCCEx_PeriphCLKConfig+0x38>
34183f4c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183f50:	4daf      	ldr	r5, [pc, #700]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f52:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183f54:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183f58:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183f5a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183f5e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183f62:	3e01      	subs	r6, #1
34183f64:	4301      	orrs	r1, r0
34183f66:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183f6a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183f6e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183f72:	e481      	b.n	34183878 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183f74:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183f78:	4da5      	ldr	r5, [pc, #660]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f7a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183f7c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183f80:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183f82:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183f86:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183f8a:	3e01      	subs	r6, #1
34183f8c:	4301      	orrs	r1, r0
34183f8e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183f92:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183f96:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183f9a:	e4f9      	b.n	34183990 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183f9c:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183fa0:	4e9b      	ldr	r6, [pc, #620]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fa2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183fa4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34183fa8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183faa:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183fae:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183fb2:	3f01      	subs	r7, #1
34183fb4:	4305      	orrs	r5, r0
34183fb6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183fba:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34183fbe:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183fc2:	f7ff b9fe 	b.w	341833c2 <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183fc6:	2740      	movs	r7, #64	@ 0x40
34183fc8:	4d91      	ldr	r5, [pc, #580]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fca:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34183fcc:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
34183fd0:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34183fd2:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34183fd6:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34183fda:	3e01      	subs	r6, #1
34183fdc:	4303      	orrs	r3, r0
34183fde:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34183fe2:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
34183fe6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183fea:	f7ff bb07 	b.w	341835fc <HAL_RCCEx_PeriphCLKConfig+0x898>
34183fee:	2780      	movs	r7, #128	@ 0x80
34183ff0:	4d87      	ldr	r5, [pc, #540]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ff2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34183ff4:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34183ff8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34183ffa:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183ffe:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184002:	3e01      	subs	r6, #1
34184004:	4301      	orrs	r1, r0
34184006:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418400a:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
3418400e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184012:	f7ff bb51 	b.w	341836b8 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184016:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418401a:	4d7d      	ldr	r5, [pc, #500]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418401c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418401e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184022:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184024:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184028:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418402c:	3e01      	subs	r6, #1
3418402e:	4301      	orrs	r1, r0
34184030:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184034:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184038:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418403c:	f7ff bb82 	b.w	34183744 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184040:	f04f 0c08 	mov.w	ip, #8
34184044:	4e72      	ldr	r6, [pc, #456]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184046:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184048:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418404c:	6a20      	ldr	r0, [r4, #32]
3418404e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184052:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184056:	3f01      	subs	r7, #1
34184058:	4305      	orrs	r5, r0
3418405a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418405e:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184062:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184066:	f7fe bf77 	b.w	34182f58 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
3418406a:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418406e:	4e68      	ldr	r6, [pc, #416]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184070:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184072:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184076:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184078:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418407c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184080:	3f01      	subs	r7, #1
34184082:	4305      	orrs	r5, r0
34184084:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184088:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418408c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184090:	f7ff b917 	b.w	341832c2 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184094:	f04f 0c04 	mov.w	ip, #4
34184098:	4e5d      	ldr	r6, [pc, #372]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418409a:	69e7      	ldr	r7, [r4, #28]
3418409c:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341840a0:	69a0      	ldr	r0, [r4, #24]
341840a2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341840a6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341840aa:	3f01      	subs	r7, #1
341840ac:	4305      	orrs	r5, r0
341840ae:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341840b2:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341840b6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341840ba:	f7fe beb4 	b.w	34182e26 <HAL_RCCEx_PeriphCLKConfig+0xc2>
341840be:	f04f 0c04 	mov.w	ip, #4
341840c2:	4e53      	ldr	r6, [pc, #332]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341840c4:	69e7      	ldr	r7, [r4, #28]
341840c6:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341840ca:	69a0      	ldr	r0, [r4, #24]
341840cc:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341840d0:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341840d4:	3f01      	subs	r7, #1
341840d6:	4305      	orrs	r5, r0
341840d8:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341840dc:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341840e0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341840e4:	f7fe bec0 	b.w	34182e68 <HAL_RCCEx_PeriphCLKConfig+0x104>
341840e8:	f44f 7780 	mov.w	r7, #256	@ 0x100
341840ec:	4d48      	ldr	r5, [pc, #288]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341840ee:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341840f0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341840f4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341840f6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341840fa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341840fe:	3e01      	subs	r6, #1
34184100:	4301      	orrs	r1, r0
34184102:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184106:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418410a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418410e:	e4a8      	b.n	34183a62 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34184110:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184114:	4e3e      	ldr	r6, [pc, #248]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184116:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184118:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418411c:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418411e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184122:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184126:	3f01      	subs	r7, #1
34184128:	4305      	orrs	r5, r0
3418412a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418412e:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184132:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184136:	f7ff b8a3 	b.w	34183280 <HAL_RCCEx_PeriphCLKConfig+0x51c>
3418413a:	f04f 0c08 	mov.w	ip, #8
3418413e:	4e34      	ldr	r6, [pc, #208]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184140:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184142:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184146:	6a20      	ldr	r0, [r4, #32]
34184148:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418414c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184150:	3f01      	subs	r7, #1
34184152:	4305      	orrs	r5, r0
34184154:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184158:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418415c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184160:	f7fe bed9 	b.w	34182f16 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184164:	f04f 0c04 	mov.w	ip, #4
34184168:	4e29      	ldr	r6, [pc, #164]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418416a:	69e7      	ldr	r7, [r4, #28]
3418416c:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184170:	69a0      	ldr	r0, [r4, #24]
34184172:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184176:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418417a:	3f01      	subs	r7, #1
3418417c:	4305      	orrs	r5, r0
3418417e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184182:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184186:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418418a:	f7fe be8e 	b.w	34182eaa <HAL_RCCEx_PeriphCLKConfig+0x146>
3418418e:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
34184192:	4e1f      	ldr	r6, [pc, #124]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184194:	6e67      	ldr	r7, [r4, #100]	@ 0x64
34184196:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
3418419a:	6e20      	ldr	r0, [r4, #96]	@ 0x60
3418419c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341841a0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841a4:	3f01      	subs	r7, #1
341841a6:	4301      	orrs	r1, r0
341841a8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341841ac:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
341841b0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341841b4:	f7fe bf51 	b.w	3418305a <HAL_RCCEx_PeriphCLKConfig+0x2f6>
341841b8:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
341841bc:	4e14      	ldr	r6, [pc, #80]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341841be:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
341841c2:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
341841c6:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
341841ca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341841ce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841d2:	3f01      	subs	r7, #1
341841d4:	4301      	orrs	r1, r0
341841d6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341841da:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
341841de:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341841e2:	f7fe bf23 	b.w	3418302c <HAL_RCCEx_PeriphCLKConfig+0x2c8>
341841e6:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
341841ea:	4d09      	ldr	r5, [pc, #36]	@ (34184210 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341841ec:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
341841ee:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
341841f2:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
341841f4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341841f8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841fc:	3f01      	subs	r7, #1
341841fe:	4301      	orrs	r1, r0
34184200:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184204:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
34184208:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418420c:	f7fe bf82 	b.w	34183114 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34184210:	56028000 	.word	0x56028000
34184214:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184218:	4edc      	ldr	r6, [pc, #880]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418421a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418421c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184220:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184222:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184226:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418422a:	3f01      	subs	r7, #1
3418422c:	4305      	orrs	r5, r0
3418422e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184232:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184236:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418423a:	f7ff b862 	b.w	34183302 <HAL_RCCEx_PeriphCLKConfig+0x59e>
3418423e:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184242:	4ed2      	ldr	r6, [pc, #840]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184244:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184246:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418424a:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418424c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184250:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184254:	3f01      	subs	r7, #1
34184256:	4305      	orrs	r5, r0
34184258:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418425c:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184260:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184264:	f7fe bf88 	b.w	34183178 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184268:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418426c:	4ec7      	ldr	r6, [pc, #796]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418426e:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184270:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184274:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184276:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418427a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418427e:	3f01      	subs	r7, #1
34184280:	4305      	orrs	r5, r0
34184282:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184286:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418428a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418428e:	f7fe bfb5 	b.w	341831fc <HAL_RCCEx_PeriphCLKConfig+0x498>
34184292:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184296:	4ebd      	ldr	r6, [pc, #756]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184298:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418429a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418429e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341842a0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341842a4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341842a8:	3f01      	subs	r7, #1
341842aa:	4305      	orrs	r5, r0
341842ac:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341842b0:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341842b4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341842b8:	f7ff b863 	b.w	34183382 <HAL_RCCEx_PeriphCLKConfig+0x61e>
341842bc:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
341842c0:	4eb2      	ldr	r6, [pc, #712]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842c2:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
341842c6:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
341842ca:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
341842ce:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842d2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842d6:	3f01      	subs	r7, #1
341842d8:	4301      	orrs	r1, r0
341842da:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341842de:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
341842e2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341842e6:	f7ff b900 	b.w	341834ea <HAL_RCCEx_PeriphCLKConfig+0x786>
341842ea:	2740      	movs	r7, #64	@ 0x40
341842ec:	4da7      	ldr	r5, [pc, #668]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842ee:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
341842f0:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
341842f4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341842f6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842fa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842fe:	3e01      	subs	r6, #1
34184300:	4301      	orrs	r1, r0
34184302:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184306:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
3418430a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418430e:	f7ff b955 	b.w	341835bc <HAL_RCCEx_PeriphCLKConfig+0x858>
34184312:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184316:	4e9d      	ldr	r6, [pc, #628]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184318:	6d67      	ldr	r7, [r4, #84]	@ 0x54
3418431a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418431e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184320:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184324:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184328:	3f01      	subs	r7, #1
3418432a:	4305      	orrs	r5, r0
3418432c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184330:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184334:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184338:	f7fe bf81 	b.w	3418323e <HAL_RCCEx_PeriphCLKConfig+0x4da>
3418433c:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184340:	4e92      	ldr	r6, [pc, #584]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184342:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184344:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184348:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
3418434a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418434e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184352:	3f01      	subs	r7, #1
34184354:	4301      	orrs	r1, r0
34184356:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418435a:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
3418435e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184362:	f7fe be34 	b.w	34182fce <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184366:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418436a:	4e88      	ldr	r6, [pc, #544]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418436c:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418436e:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184372:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184374:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184378:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418437c:	3f01      	subs	r7, #1
3418437e:	4305      	orrs	r5, r0
34184380:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184384:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184388:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418438c:	f7fe bfd9 	b.w	34183342 <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184390:	f04f 0c04 	mov.w	ip, #4
34184394:	4e7d      	ldr	r6, [pc, #500]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184396:	69e7      	ldr	r7, [r4, #28]
34184398:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
3418439c:	69a0      	ldr	r0, [r4, #24]
3418439e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843a2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843a6:	3f01      	subs	r7, #1
341843a8:	4301      	orrs	r1, r0
341843aa:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341843ae:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
341843b2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341843b6:	f7fe bd96 	b.w	34182ee6 <HAL_RCCEx_PeriphCLKConfig+0x182>
341843ba:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
341843be:	4e73      	ldr	r6, [pc, #460]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843c0:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
341843c4:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
341843c8:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
341843cc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843d0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843d4:	3f01      	subs	r7, #1
341843d6:	4301      	orrs	r1, r0
341843d8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341843dc:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
341843e0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341843e4:	f7fe beb0 	b.w	34183148 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
341843e8:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341843ec:	4e67      	ldr	r6, [pc, #412]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843ee:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341843f0:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
341843f4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341843f6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843fa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843fe:	3f01      	subs	r7, #1
34184400:	4301      	orrs	r1, r0
34184402:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184406:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
3418440a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418440e:	f7fe bdc1 	b.w	34182f94 <HAL_RCCEx_PeriphCLKConfig+0x230>
34184412:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184416:	4e5d      	ldr	r6, [pc, #372]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184418:	6d67      	ldr	r7, [r4, #84]	@ 0x54
3418441a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418441e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184420:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184424:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184428:	3f01      	subs	r7, #1
3418442a:	4305      	orrs	r5, r0
3418442c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184430:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184434:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184438:	f7fe bebf 	b.w	341831ba <HAL_RCCEx_PeriphCLKConfig+0x456>
3418443c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184440:	4d52      	ldr	r5, [pc, #328]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184442:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184444:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184448:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418444a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418444e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184452:	3e01      	subs	r6, #1
34184454:	4301      	orrs	r1, r0
34184456:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418445a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418445e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184462:	f7ff badb 	b.w	34183a1c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184466:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418446a:	4d48      	ldr	r5, [pc, #288]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418446c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418446e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184472:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184474:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184478:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418447c:	3e01      	subs	r6, #1
3418447e:	4301      	orrs	r1, r0
34184480:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184484:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184488:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418448c:	f7ff ba3a 	b.w	34183904 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184490:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184494:	4d3d      	ldr	r5, [pc, #244]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184496:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184498:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418449c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418449e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844a2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844a6:	3e01      	subs	r6, #1
341844a8:	4301      	orrs	r1, r0
341844aa:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844ae:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341844b2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844b6:	f7ff baf7 	b.w	34183aa8 <HAL_RCCEx_PeriphCLKConfig+0xd44>
341844ba:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
341844be:	4d33      	ldr	r5, [pc, #204]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341844c0:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
341844c2:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
341844c6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341844c8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844cc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844d0:	3e01      	subs	r6, #1
341844d2:	4301      	orrs	r1, r0
341844d4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844d8:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
341844dc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844e0:	f7ff bb4e 	b.w	34183b80 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
341844e4:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
341844e8:	4d28      	ldr	r5, [pc, #160]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341844ea:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
341844ec:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
341844f0:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341844f2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844f6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844fa:	3e01      	subs	r6, #1
341844fc:	4301      	orrs	r1, r0
341844fe:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184502:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184506:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418450a:	f7ff bb67 	b.w	34183bdc <HAL_RCCEx_PeriphCLKConfig+0xe78>
3418450e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184512:	4d1e      	ldr	r5, [pc, #120]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184514:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184516:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418451a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418451c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184520:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184524:	3e01      	subs	r6, #1
34184526:	4301      	orrs	r1, r0
34184528:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418452c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184530:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184534:	f7ff b8e3 	b.w	341836fe <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184538:	f04f 0c40 	mov.w	ip, #64	@ 0x40
3418453c:	4e13      	ldr	r6, [pc, #76]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418453e:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184540:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184544:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184546:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418454a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418454e:	3f01      	subs	r7, #1
34184550:	4301      	orrs	r1, r0
34184552:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184556:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
3418455a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418455e:	f7fe bfdc 	b.w	3418351a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184562:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184566:	4e09      	ldr	r6, [pc, #36]	@ (3418458c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184568:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418456a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418456e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184570:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184574:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184578:	3f01      	subs	r7, #1
3418457a:	4305      	orrs	r5, r0
3418457c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184580:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184584:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184588:	f7fe bf77 	b.w	3418347a <HAL_RCCEx_PeriphCLKConfig+0x716>
3418458c:	56028000 	.word	0x56028000
34184590:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184594:	4eda      	ldr	r6, [pc, #872]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184596:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
3418459a:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
3418459e:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
341845a2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845a6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845aa:	3f01      	subs	r7, #1
341845ac:	4301      	orrs	r1, r0
341845ae:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341845b2:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
341845b6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341845ba:	f7fe bfc3 	b.w	34183544 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
341845be:	2780      	movs	r7, #128	@ 0x80
341845c0:	4dcf      	ldr	r5, [pc, #828]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845c2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341845c4:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341845c8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341845ca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845ce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845d2:	3e01      	subs	r6, #1
341845d4:	4301      	orrs	r1, r0
341845d6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845da:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341845de:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341845e2:	f7ff b823 	b.w	3418362c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
341845e6:	f44f 7780 	mov.w	r7, #256	@ 0x100
341845ea:	4dc5      	ldr	r5, [pc, #788]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845ec:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341845ee:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341845f2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341845f4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845f8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845fc:	3e01      	subs	r6, #1
341845fe:	4301      	orrs	r1, r0
34184600:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184604:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184608:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418460c:	f7ff b9e3 	b.w	341839d6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184610:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184614:	4dba      	ldr	r5, [pc, #744]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184616:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184618:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418461c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418461e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184622:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184626:	3e01      	subs	r6, #1
34184628:	4301      	orrs	r1, r0
3418462a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418462e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184632:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184636:	f7ff b942 	b.w	341838be <HAL_RCCEx_PeriphCLKConfig+0xb5a>
3418463a:	f44f 7c80 	mov.w	ip, #256	@ 0x100
3418463e:	4eb0      	ldr	r6, [pc, #704]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184640:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
34184642:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
34184646:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184648:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418464c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184650:	3f01      	subs	r7, #1
34184652:	4301      	orrs	r1, r0
34184654:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184658:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
3418465c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184660:	f7fe bf2c 	b.w	341834bc <HAL_RCCEx_PeriphCLKConfig+0x758>
34184664:	2780      	movs	r7, #128	@ 0x80
34184666:	4da6      	ldr	r5, [pc, #664]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184668:	6c66      	ldr	r6, [r4, #68]	@ 0x44
3418466a:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
3418466e:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184670:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184674:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184678:	3e01      	subs	r6, #1
3418467a:	4301      	orrs	r1, r0
3418467c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184680:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184684:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184688:	f7fe bff3 	b.w	34183672 <HAL_RCCEx_PeriphCLKConfig+0x90e>
3418468c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184690:	4d9b      	ldr	r5, [pc, #620]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184692:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184694:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184698:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418469a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418469e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341846a2:	3e01      	subs	r6, #1
341846a4:	4301      	orrs	r1, r0
341846a6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341846aa:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341846ae:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341846b2:	f7ff b8be 	b.w	34183832 <HAL_RCCEx_PeriphCLKConfig+0xace>
341846b6:	f44f 7780 	mov.w	r7, #256	@ 0x100
341846ba:	4d91      	ldr	r5, [pc, #580]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846bc:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341846be:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341846c2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341846c4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341846c8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341846cc:	3e01      	subs	r6, #1
341846ce:	4301      	orrs	r1, r0
341846d0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341846d4:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341846d8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341846dc:	f7ff b935 	b.w	3418394a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341846e0:	2780      	movs	r7, #128	@ 0x80
341846e2:	4d87      	ldr	r5, [pc, #540]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846e4:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341846e6:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341846ea:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341846ec:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341846f0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341846f4:	3e01      	subs	r6, #1
341846f6:	4301      	orrs	r1, r0
341846f8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341846fc:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184700:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184704:	f7ff b872 	b.w	341837ec <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184708:	f04f 0c40 	mov.w	ip, #64	@ 0x40
3418470c:	4e7c      	ldr	r6, [pc, #496]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418470e:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184710:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
34184714:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184716:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418471a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418471e:	3f01      	subs	r7, #1
34184720:	4305      	orrs	r5, r0
34184722:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184726:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
3418472a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418472e:	f7fe bf21 	b.w	34183574 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184732:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184736:	4d72      	ldr	r5, [pc, #456]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184738:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418473a:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418473e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184740:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184744:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184748:	3e01      	subs	r6, #1
3418474a:	4301      	orrs	r1, r0
3418474c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184750:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184754:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184758:	f7ff b848 	b.w	341837ec <HAL_RCCEx_PeriphCLKConfig+0xa88>
3418475c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184760:	4d67      	ldr	r5, [pc, #412]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184762:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184764:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184768:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418476a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418476e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184772:	3e01      	subs	r6, #1
34184774:	4301      	orrs	r1, r0
34184776:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418477a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418477e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184782:	f7ff b856 	b.w	34183832 <HAL_RCCEx_PeriphCLKConfig+0xace>
34184786:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418478a:	4d5d      	ldr	r5, [pc, #372]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418478c:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418478e:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184792:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184794:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184798:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418479c:	3e01      	subs	r6, #1
3418479e:	4301      	orrs	r1, r0
341847a0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341847a4:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341847a8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847ac:	f7ff b887 	b.w	341838be <HAL_RCCEx_PeriphCLKConfig+0xb5a>
341847b0:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341847b4:	4d52      	ldr	r5, [pc, #328]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341847b6:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341847b8:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341847bc:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341847be:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341847c2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341847c6:	3e01      	subs	r6, #1
341847c8:	4301      	orrs	r1, r0
341847ca:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341847ce:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341847d2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847d6:	f7ff b8b8 	b.w	3418394a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341847da:	2780      	movs	r7, #128	@ 0x80
341847dc:	4d48      	ldr	r5, [pc, #288]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341847de:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341847e0:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341847e4:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341847e6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341847ea:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341847ee:	3e01      	subs	r6, #1
341847f0:	4301      	orrs	r1, r0
341847f2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341847f6:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341847fa:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847fe:	f7fe bedd 	b.w	341835bc <HAL_RCCEx_PeriphCLKConfig+0x858>
34184802:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184806:	4e3e      	ldr	r6, [pc, #248]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184808:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418480a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418480e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184810:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184814:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184818:	3f01      	subs	r7, #1
3418481a:	4305      	orrs	r5, r0
3418481c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184820:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184824:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184828:	f7fe bd09 	b.w	3418323e <HAL_RCCEx_PeriphCLKConfig+0x4da>
3418482c:	f04f 0c08 	mov.w	ip, #8
34184830:	4e33      	ldr	r6, [pc, #204]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184832:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184834:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
34184838:	6a20      	ldr	r0, [r4, #32]
3418483a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418483e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184842:	3f01      	subs	r7, #1
34184844:	4301      	orrs	r1, r0
34184846:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418484a:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
3418484e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184852:	f7fe bb48 	b.w	34182ee6 <HAL_RCCEx_PeriphCLKConfig+0x182>
34184856:	f04f 0c80 	mov.w	ip, #128	@ 0x80
3418485a:	4e29      	ldr	r6, [pc, #164]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418485c:	6c67      	ldr	r7, [r4, #68]	@ 0x44
3418485e:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184862:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184864:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184868:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418486c:	3f01      	subs	r7, #1
3418486e:	4301      	orrs	r1, r0
34184870:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184874:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184878:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418487c:	f7fe bba7 	b.w	34182fce <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184880:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184884:	4d1e      	ldr	r5, [pc, #120]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184886:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184888:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418488c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418488e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184892:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184896:	3e01      	subs	r6, #1
34184898:	4301      	orrs	r1, r0
3418489a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418489e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341848a2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848a6:	f7ff b8b9 	b.w	34183a1c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
341848aa:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341848ae:	4d14      	ldr	r5, [pc, #80]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341848b0:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341848b2:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341848b6:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341848b8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848bc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848c0:	3e01      	subs	r6, #1
341848c2:	4301      	orrs	r1, r0
341848c4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341848c8:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341848cc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848d0:	f7ff b8c7 	b.w	34183a62 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
341848d4:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341848d8:	4e09      	ldr	r6, [pc, #36]	@ (34184900 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341848da:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341848dc:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341848e0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341848e2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848e6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848ea:	3f01      	subs	r7, #1
341848ec:	4301      	orrs	r1, r0
341848ee:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341848f2:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341848f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848fa:	f7fe bb4b 	b.w	34182f94 <HAL_RCCEx_PeriphCLKConfig+0x230>
341848fe:	bf00      	nop
34184900:	56028000 	.word	0x56028000
34184904:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184908:	4eda      	ldr	r6, [pc, #872]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418490a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418490c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184910:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184912:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184916:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418491a:	3f01      	subs	r7, #1
3418491c:	4305      	orrs	r5, r0
3418491e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184922:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184926:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418492a:	f7fe bc46 	b.w	341831ba <HAL_RCCEx_PeriphCLKConfig+0x456>
3418492e:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184932:	4ed0      	ldr	r6, [pc, #832]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184934:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184936:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
3418493a:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418493c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184940:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184944:	3f01      	subs	r7, #1
34184946:	4305      	orrs	r5, r0
34184948:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418494c:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
34184950:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184954:	f7fe be0e 	b.w	34183574 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184958:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418495c:	4dc5      	ldr	r5, [pc, #788]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418495e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184960:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184964:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184966:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418496a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418496e:	3e01      	subs	r6, #1
34184970:	4301      	orrs	r1, r0
34184972:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184976:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418497a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418497e:	f7fe be78 	b.w	34183672 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184982:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184986:	4dbb      	ldr	r5, [pc, #748]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184988:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418498a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418498e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184990:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184994:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184998:	3e01      	subs	r6, #1
3418499a:	4301      	orrs	r1, r0
3418499c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341849a0:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341849a4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341849a8:	f7ff b815 	b.w	341839d6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
341849ac:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341849b0:	4db0      	ldr	r5, [pc, #704]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849b2:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341849b4:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341849b8:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341849ba:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849be:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849c2:	3e01      	subs	r6, #1
341849c4:	4301      	orrs	r1, r0
341849c6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341849ca:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341849ce:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341849d2:	f7fe bf51 	b.w	34183878 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341849d6:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
341849da:	4ea6      	ldr	r6, [pc, #664]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849dc:	6f67      	ldr	r7, [r4, #116]	@ 0x74
341849de:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
341849e2:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341849e4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849e8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849ec:	3f01      	subs	r7, #1
341849ee:	4301      	orrs	r1, r0
341849f0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341849f4:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
341849f8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849fc:	f7fe bd5e 	b.w	341834bc <HAL_RCCEx_PeriphCLKConfig+0x758>
34184a00:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184a04:	4d9b      	ldr	r5, [pc, #620]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a06:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184a08:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184a0c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184a0e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a12:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a16:	3e01      	subs	r6, #1
34184a18:	4301      	orrs	r1, r0
34184a1a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a1e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184a22:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a26:	f7fe be01 	b.w	3418362c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184a2a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184a2e:	4d91      	ldr	r5, [pc, #580]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a30:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184a32:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184a36:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184a38:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a3c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a40:	3e01      	subs	r6, #1
34184a42:	4301      	orrs	r1, r0
34184a44:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a48:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184a4c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a50:	f7ff b82a 	b.w	34183aa8 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184a54:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184a58:	4d86      	ldr	r5, [pc, #536]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a5a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184a5c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184a60:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184a62:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a66:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a6a:	3e01      	subs	r6, #1
34184a6c:	4301      	orrs	r1, r0
34184a6e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a72:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184a76:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a7a:	f7fe be40 	b.w	341836fe <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184a7e:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a82:	4e7c      	ldr	r6, [pc, #496]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a84:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a86:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a8a:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a8c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a90:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a94:	3f01      	subs	r7, #1
34184a96:	4305      	orrs	r5, r0
34184a98:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a9c:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184aa0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184aa4:	f7fe bb68 	b.w	34183178 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184aa8:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184aac:	4e71      	ldr	r6, [pc, #452]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184aae:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184ab0:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184ab4:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184ab6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184aba:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184abe:	3f01      	subs	r7, #1
34184ac0:	4305      	orrs	r5, r0
34184ac2:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184ac6:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184aca:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ace:	f7fe bb95 	b.w	341831fc <HAL_RCCEx_PeriphCLKConfig+0x498>
34184ad2:	f04f 0c10 	mov.w	ip, #16
34184ad6:	4e67      	ldr	r6, [pc, #412]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ad8:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34184ada:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34184ade:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34184ae0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184ae4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184ae8:	3f01      	subs	r7, #1
34184aea:	4305      	orrs	r5, r0
34184aec:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184af0:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34184af4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184af8:	f7fe ba0d 	b.w	34182f16 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184afc:	f04f 0c08 	mov.w	ip, #8
34184b00:	4e5c      	ldr	r6, [pc, #368]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b02:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184b04:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184b08:	6a20      	ldr	r0, [r4, #32]
34184b0a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b0e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b12:	3f01      	subs	r7, #1
34184b14:	4305      	orrs	r5, r0
34184b16:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b1a:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184b1e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b22:	f7fe b9c2 	b.w	34182eaa <HAL_RCCEx_PeriphCLKConfig+0x146>
34184b26:	f04f 0c08 	mov.w	ip, #8
34184b2a:	4e52      	ldr	r6, [pc, #328]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b2c:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184b2e:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184b32:	6a20      	ldr	r0, [r4, #32]
34184b34:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b38:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b3c:	3f01      	subs	r7, #1
34184b3e:	4305      	orrs	r5, r0
34184b40:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b44:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184b48:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b4c:	f7fe b96b 	b.w	34182e26 <HAL_RCCEx_PeriphCLKConfig+0xc2>
34184b50:	f04f 0c08 	mov.w	ip, #8
34184b54:	4e47      	ldr	r6, [pc, #284]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b56:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184b58:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184b5c:	6a20      	ldr	r0, [r4, #32]
34184b5e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b62:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b66:	3f01      	subs	r7, #1
34184b68:	4305      	orrs	r5, r0
34184b6a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b6e:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184b72:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b76:	f7fe b977 	b.w	34182e68 <HAL_RCCEx_PeriphCLKConfig+0x104>
34184b7a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184b7e:	4e3d      	ldr	r6, [pc, #244]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b80:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184b82:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184b86:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184b88:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b8c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b90:	3f01      	subs	r7, #1
34184b92:	4305      	orrs	r5, r0
34184b94:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b98:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184b9c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ba0:	f7fe bb6e 	b.w	34183280 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184ba4:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184ba8:	4e32      	ldr	r6, [pc, #200]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184baa:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184bac:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184bb0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184bb2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bb6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bba:	3f01      	subs	r7, #1
34184bbc:	4301      	orrs	r1, r0
34184bbe:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184bc2:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184bc6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184bca:	f7fe bca6 	b.w	3418351a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184bce:	2780      	movs	r7, #128	@ 0x80
34184bd0:	4d28      	ldr	r5, [pc, #160]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184bd2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184bd4:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
34184bd8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184bda:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34184bde:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34184be2:	3e01      	subs	r6, #1
34184be4:	4303      	orrs	r3, r0
34184be6:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34184bea:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
34184bee:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184bf2:	f7fe bd03 	b.w	341835fc <HAL_RCCEx_PeriphCLKConfig+0x898>
34184bf6:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184bfa:	4d1e      	ldr	r5, [pc, #120]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184bfc:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184bfe:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184c02:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184c04:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c08:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c0c:	3e01      	subs	r6, #1
34184c0e:	4301      	orrs	r1, r0
34184c10:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c14:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184c18:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c1c:	f7fe be72 	b.w	34183904 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184c20:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184c24:	4d13      	ldr	r5, [pc, #76]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184c26:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184c28:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184c2c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184c2e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c32:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c36:	3e01      	subs	r6, #1
34184c38:	4301      	orrs	r1, r0
34184c3a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c3e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184c42:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c46:	f7fe bea3 	b.w	34183990 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34184c4a:	f04f 0c10 	mov.w	ip, #16
34184c4e:	4e09      	ldr	r6, [pc, #36]	@ (34184c74 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184c50:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34184c52:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34184c56:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34184c58:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c5c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c60:	3f01      	subs	r7, #1
34184c62:	4305      	orrs	r5, r0
34184c64:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c68:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34184c6c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c70:	f7fe b972 	b.w	34182f58 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34184c74:	56028000 	.word	0x56028000
34184c78:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184c7c:	4e2b      	ldr	r6, [pc, #172]	@ (34184d2c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184c7e:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184c80:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184c84:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184c86:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c8a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c8e:	3f01      	subs	r7, #1
34184c90:	4305      	orrs	r5, r0
34184c92:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c96:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184c9a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c9e:	f7fe bb10 	b.w	341832c2 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184ca2:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ca6:	4d21      	ldr	r5, [pc, #132]	@ (34184d2c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184ca8:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184caa:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184cae:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184cb0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184cb4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cb8:	3e01      	subs	r6, #1
34184cba:	4301      	orrs	r1, r0
34184cbc:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184cc0:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184cc4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184cc8:	f7fe bcf6 	b.w	341836b8 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184ccc:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184cd0:	4d16      	ldr	r5, [pc, #88]	@ (34184d2c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184cd2:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184cd4:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184cd8:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184cda:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184cde:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ce2:	3e01      	subs	r6, #1
34184ce4:	4301      	orrs	r1, r0
34184ce6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184cea:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184cee:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184cf2:	f7fe bd27 	b.w	34183744 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184cf6:	f7fc fd31 	bl	3418175c <HAL_GetTick>
34184cfa:	4605      	mov	r5, r0
34184cfc:	4e0b      	ldr	r6, [pc, #44]	@ (34184d2c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184cfe:	6873      	ldr	r3, [r6, #4]
34184d00:	0798      	lsls	r0, r3, #30
34184d02:	d505      	bpl.n	34184d10 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
34184d04:	e9d4 3200 	ldrd	r3, r2, [r4]
34184d08:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
34184d0c:	f7fe b840 	b.w	34182d90 <HAL_RCCEx_PeriphCLKConfig+0x2c>
34184d10:	f7fc fd24 	bl	3418175c <HAL_GetTick>
34184d14:	f241 3388 	movw	r3, #5000	@ 0x1388
34184d18:	1b40      	subs	r0, r0, r5
34184d1a:	4298      	cmp	r0, r3
34184d1c:	d9ef      	bls.n	34184cfe <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
34184d1e:	f04f 0801 	mov.w	r8, #1
34184d22:	e9d4 3200 	ldrd	r3, r2, [r4]
34184d26:	f7fe b843 	b.w	34182db0 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34184d2a:	bf00      	nop
34184d2c:	56028000 	.word	0x56028000

34184d30 <HAL_RCCEx_GetPLL1CLKFreq>:
34184d30:	4a55      	ldr	r2, [pc, #340]	@ (34184e88 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184d32:	6853      	ldr	r3, [r2, #4]
34184d34:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
34184d38:	d019      	beq.n	34184d6e <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
34184d3a:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
34184d3e:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184d42:	d02d      	beq.n	34184da0 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
34184d44:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34184d48:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184d4c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184d50:	d02d      	beq.n	34184dae <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
34184d52:	d837      	bhi.n	34184dc4 <HAL_RCCEx_GetPLL1CLKFreq+0x94>
34184d54:	2b00      	cmp	r3, #0
34184d56:	f000 8085 	beq.w	34184e64 <HAL_RCCEx_GetPLL1CLKFreq+0x134>
34184d5a:	6850      	ldr	r0, [r2, #4]
34184d5c:	f010 0004 	ands.w	r0, r0, #4
34184d60:	d024      	beq.n	34184dac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d62:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184d64:	059a      	lsls	r2, r3, #22
34184d66:	f140 808c 	bpl.w	34184e82 <HAL_RCCEx_GetPLL1CLKFreq+0x152>
34184d6a:	4948      	ldr	r1, [pc, #288]	@ (34184e8c <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184d6c:	e02e      	b.n	34184dcc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184d6e:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
34184d72:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184d76:	d012      	beq.n	34184d9e <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
34184d78:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
34184d7c:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184d80:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184d84:	d00d      	beq.n	34184da2 <HAL_RCCEx_GetPLL1CLKFreq+0x72>
34184d86:	d818      	bhi.n	34184dba <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
34184d88:	2900      	cmp	r1, #0
34184d8a:	d061      	beq.n	34184e50 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
34184d8c:	6850      	ldr	r0, [r2, #4]
34184d8e:	f010 0004 	ands.w	r0, r0, #4
34184d92:	d00b      	beq.n	34184dac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d94:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184d96:	059b      	lsls	r3, r3, #22
34184d98:	d471      	bmi.n	34184e7e <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
34184d9a:	483d      	ldr	r0, [pc, #244]	@ (34184e90 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184d9c:	4770      	bx	lr
34184d9e:	4770      	bx	lr
34184da0:	4770      	bx	lr
34184da2:	6850      	ldr	r0, [r2, #4]
34184da4:	f010 0010 	ands.w	r0, r0, #16
34184da8:	d068      	beq.n	34184e7c <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
34184daa:	483a      	ldr	r0, [pc, #232]	@ (34184e94 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184dac:	4770      	bx	lr
34184dae:	6850      	ldr	r0, [r2, #4]
34184db0:	f010 0010 	ands.w	r0, r0, #16
34184db4:	d0fa      	beq.n	34184dac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184db6:	4937      	ldr	r1, [pc, #220]	@ (34184e94 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184db8:	e008      	b.n	34184dcc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184dba:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184dbe:	d15b      	bne.n	34184e78 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184dc0:	4835      	ldr	r0, [pc, #212]	@ (34184e98 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184dc2:	4770      	bx	lr
34184dc4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184dc8:	d156      	bne.n	34184e78 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184dca:	4933      	ldr	r1, [pc, #204]	@ (34184e98 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184dcc:	4b2e      	ldr	r3, [pc, #184]	@ (34184e88 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184dce:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184dd2:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184dd6:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184dda:	4660      	mov	r0, ip
34184ddc:	d0e6      	beq.n	34184dac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184dde:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184de2:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
34184de6:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184dea:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184dee:	ee07 0a10 	vmov	s14, r0
34184df2:	ee07 2a90 	vmov	s15, r2
34184df6:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184dfa:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34184e9c <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
34184dfe:	ee07 1a10 	vmov	s14, r1
34184e02:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184e06:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184e0a:	eee5 7a24 	vfma.f32	s15, s10, s9
34184e0e:	ee06 ca90 	vmov	s13, ip
34184e12:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34184e16:	ee67 7a27 	vmul.f32	s15, s14, s15
34184e1a:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184e1e:	ee06 2a10 	vmov	s12, r2
34184e22:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184e26:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
34184e2a:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184e2e:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184e32:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184e36:	ee06 3a10 	vmov	s12, r3
34184e3a:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184e3e:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184e42:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184e46:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184e4a:	ee17 0a90 	vmov	r0, s15
34184e4e:	4770      	bx	lr
34184e50:	6850      	ldr	r0, [r2, #4]
34184e52:	f010 0008 	ands.w	r0, r0, #8
34184e56:	d0a9      	beq.n	34184dac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184e58:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184e5a:	4811      	ldr	r0, [pc, #68]	@ (34184ea0 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184e5c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184e60:	40d8      	lsrs	r0, r3
34184e62:	4770      	bx	lr
34184e64:	6850      	ldr	r0, [r2, #4]
34184e66:	f010 0008 	ands.w	r0, r0, #8
34184e6a:	d09f      	beq.n	34184dac <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184e6c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184e6e:	490c      	ldr	r1, [pc, #48]	@ (34184ea0 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184e70:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184e74:	40d9      	lsrs	r1, r3
34184e76:	e7a9      	b.n	34184dcc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184e78:	2000      	movs	r0, #0
34184e7a:	4770      	bx	lr
34184e7c:	4770      	bx	lr
34184e7e:	4803      	ldr	r0, [pc, #12]	@ (34184e8c <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184e80:	4770      	bx	lr
34184e82:	4903      	ldr	r1, [pc, #12]	@ (34184e90 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184e84:	e7a2      	b.n	34184dcc <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184e86:	bf00      	nop
34184e88:	56028000 	.word	0x56028000
34184e8c:	00f42400 	.word	0x00f42400
34184e90:	003d0900 	.word	0x003d0900
34184e94:	02dc6c00 	.word	0x02dc6c00
34184e98:	00bb8000 	.word	0x00bb8000
34184e9c:	33800000 	.word	0x33800000
34184ea0:	03d09000 	.word	0x03d09000

34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>:
34184ea4:	4a55      	ldr	r2, [pc, #340]	@ (34184ffc <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184ea6:	6853      	ldr	r3, [r2, #4]
34184ea8:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
34184eac:	d019      	beq.n	34184ee2 <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
34184eae:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
34184eb2:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184eb6:	d02d      	beq.n	34184f14 <HAL_RCCEx_GetPLL2CLKFreq+0x70>
34184eb8:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34184ebc:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184ec0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184ec4:	d02d      	beq.n	34184f22 <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
34184ec6:	d837      	bhi.n	34184f38 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
34184ec8:	2b00      	cmp	r3, #0
34184eca:	f000 8085 	beq.w	34184fd8 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
34184ece:	6850      	ldr	r0, [r2, #4]
34184ed0:	f010 0004 	ands.w	r0, r0, #4
34184ed4:	d024      	beq.n	34184f20 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184ed6:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184ed8:	059a      	lsls	r2, r3, #22
34184eda:	f140 808c 	bpl.w	34184ff6 <HAL_RCCEx_GetPLL2CLKFreq+0x152>
34184ede:	4948      	ldr	r1, [pc, #288]	@ (34185000 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184ee0:	e02e      	b.n	34184f40 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184ee2:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
34184ee6:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184eea:	d012      	beq.n	34184f12 <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
34184eec:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
34184ef0:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184ef4:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184ef8:	d00d      	beq.n	34184f16 <HAL_RCCEx_GetPLL2CLKFreq+0x72>
34184efa:	d818      	bhi.n	34184f2e <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
34184efc:	2900      	cmp	r1, #0
34184efe:	d061      	beq.n	34184fc4 <HAL_RCCEx_GetPLL2CLKFreq+0x120>
34184f00:	6850      	ldr	r0, [r2, #4]
34184f02:	f010 0004 	ands.w	r0, r0, #4
34184f06:	d00b      	beq.n	34184f20 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184f08:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184f0a:	059b      	lsls	r3, r3, #22
34184f0c:	d471      	bmi.n	34184ff2 <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
34184f0e:	483d      	ldr	r0, [pc, #244]	@ (34185004 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184f10:	4770      	bx	lr
34184f12:	4770      	bx	lr
34184f14:	4770      	bx	lr
34184f16:	6850      	ldr	r0, [r2, #4]
34184f18:	f010 0010 	ands.w	r0, r0, #16
34184f1c:	d068      	beq.n	34184ff0 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
34184f1e:	483a      	ldr	r0, [pc, #232]	@ (34185008 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184f20:	4770      	bx	lr
34184f22:	6850      	ldr	r0, [r2, #4]
34184f24:	f010 0010 	ands.w	r0, r0, #16
34184f28:	d0fa      	beq.n	34184f20 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184f2a:	4937      	ldr	r1, [pc, #220]	@ (34185008 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184f2c:	e008      	b.n	34184f40 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184f2e:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184f32:	d15b      	bne.n	34184fec <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184f34:	4835      	ldr	r0, [pc, #212]	@ (3418500c <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184f36:	4770      	bx	lr
34184f38:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184f3c:	d156      	bne.n	34184fec <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184f3e:	4933      	ldr	r1, [pc, #204]	@ (3418500c <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184f40:	4b2e      	ldr	r3, [pc, #184]	@ (34184ffc <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184f42:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184f46:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184f4a:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184f4e:	4660      	mov	r0, ip
34184f50:	d0e6      	beq.n	34184f20 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184f52:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184f56:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
34184f5a:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184f5e:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184f62:	ee07 0a10 	vmov	s14, r0
34184f66:	ee07 2a90 	vmov	s15, r2
34184f6a:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184f6e:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185010 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
34184f72:	ee07 1a10 	vmov	s14, r1
34184f76:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184f7a:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184f7e:	eee5 7a24 	vfma.f32	s15, s10, s9
34184f82:	ee06 ca90 	vmov	s13, ip
34184f86:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
34184f8a:	ee67 7a27 	vmul.f32	s15, s14, s15
34184f8e:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184f92:	ee06 2a10 	vmov	s12, r2
34184f96:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184f9a:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
34184f9e:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184fa2:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184fa6:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184faa:	ee06 3a10 	vmov	s12, r3
34184fae:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184fb2:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184fb6:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184fba:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184fbe:	ee17 0a90 	vmov	r0, s15
34184fc2:	4770      	bx	lr
34184fc4:	6850      	ldr	r0, [r2, #4]
34184fc6:	f010 0008 	ands.w	r0, r0, #8
34184fca:	d0a9      	beq.n	34184f20 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184fcc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184fce:	4811      	ldr	r0, [pc, #68]	@ (34185014 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184fd0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184fd4:	40d8      	lsrs	r0, r3
34184fd6:	4770      	bx	lr
34184fd8:	6850      	ldr	r0, [r2, #4]
34184fda:	f010 0008 	ands.w	r0, r0, #8
34184fde:	d09f      	beq.n	34184f20 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184fe0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184fe2:	490c      	ldr	r1, [pc, #48]	@ (34185014 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184fe4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184fe8:	40d9      	lsrs	r1, r3
34184fea:	e7a9      	b.n	34184f40 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184fec:	2000      	movs	r0, #0
34184fee:	4770      	bx	lr
34184ff0:	4770      	bx	lr
34184ff2:	4803      	ldr	r0, [pc, #12]	@ (34185000 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184ff4:	4770      	bx	lr
34184ff6:	4903      	ldr	r1, [pc, #12]	@ (34185004 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184ff8:	e7a2      	b.n	34184f40 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184ffa:	bf00      	nop
34184ffc:	56028000 	.word	0x56028000
34185000:	00f42400 	.word	0x00f42400
34185004:	003d0900 	.word	0x003d0900
34185008:	02dc6c00 	.word	0x02dc6c00
3418500c:	00bb8000 	.word	0x00bb8000
34185010:	33800000 	.word	0x33800000
34185014:	03d09000 	.word	0x03d09000

34185018 <HAL_RCCEx_GetPLL3CLKFreq>:
34185018:	4a55      	ldr	r2, [pc, #340]	@ (34185170 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
3418501a:	6853      	ldr	r3, [r2, #4]
3418501c:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
34185020:	d019      	beq.n	34185056 <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
34185022:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
34185026:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418502a:	d02d      	beq.n	34185088 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
3418502c:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34185030:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185034:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185038:	d02d      	beq.n	34185096 <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
3418503a:	d837      	bhi.n	341850ac <HAL_RCCEx_GetPLL3CLKFreq+0x94>
3418503c:	2b00      	cmp	r3, #0
3418503e:	f000 8085 	beq.w	3418514c <HAL_RCCEx_GetPLL3CLKFreq+0x134>
34185042:	6850      	ldr	r0, [r2, #4]
34185044:	f010 0004 	ands.w	r0, r0, #4
34185048:	d024      	beq.n	34185094 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418504a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418504c:	059a      	lsls	r2, r3, #22
3418504e:	f140 808c 	bpl.w	3418516a <HAL_RCCEx_GetPLL3CLKFreq+0x152>
34185052:	4948      	ldr	r1, [pc, #288]	@ (34185174 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185054:	e02e      	b.n	341850b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185056:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
3418505a:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
3418505e:	d012      	beq.n	34185086 <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
34185060:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
34185064:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185068:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418506c:	d00d      	beq.n	3418508a <HAL_RCCEx_GetPLL3CLKFreq+0x72>
3418506e:	d818      	bhi.n	341850a2 <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
34185070:	2900      	cmp	r1, #0
34185072:	d061      	beq.n	34185138 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
34185074:	6850      	ldr	r0, [r2, #4]
34185076:	f010 0004 	ands.w	r0, r0, #4
3418507a:	d00b      	beq.n	34185094 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418507c:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418507e:	059b      	lsls	r3, r3, #22
34185080:	d471      	bmi.n	34185166 <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
34185082:	483d      	ldr	r0, [pc, #244]	@ (34185178 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34185084:	4770      	bx	lr
34185086:	4770      	bx	lr
34185088:	4770      	bx	lr
3418508a:	6850      	ldr	r0, [r2, #4]
3418508c:	f010 0010 	ands.w	r0, r0, #16
34185090:	d068      	beq.n	34185164 <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
34185092:	483a      	ldr	r0, [pc, #232]	@ (3418517c <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34185094:	4770      	bx	lr
34185096:	6850      	ldr	r0, [r2, #4]
34185098:	f010 0010 	ands.w	r0, r0, #16
3418509c:	d0fa      	beq.n	34185094 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418509e:	4937      	ldr	r1, [pc, #220]	@ (3418517c <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
341850a0:	e008      	b.n	341850b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
341850a2:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341850a6:	d15b      	bne.n	34185160 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
341850a8:	4835      	ldr	r0, [pc, #212]	@ (34185180 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
341850aa:	4770      	bx	lr
341850ac:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341850b0:	d156      	bne.n	34185160 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
341850b2:	4933      	ldr	r1, [pc, #204]	@ (34185180 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
341850b4:	4b2e      	ldr	r3, [pc, #184]	@ (34185170 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
341850b6:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
341850ba:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341850be:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341850c2:	4660      	mov	r0, ip
341850c4:	d0e6      	beq.n	34185094 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341850c6:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
341850ca:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
341850ce:	f3c2 220b 	ubfx	r2, r2, #8, #12
341850d2:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341850d6:	ee07 0a10 	vmov	s14, r0
341850da:	ee07 2a90 	vmov	s15, r2
341850de:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341850e2:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185184 <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
341850e6:	ee07 1a10 	vmov	s14, r1
341850ea:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341850ee:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341850f2:	eee5 7a24 	vfma.f32	s15, s10, s9
341850f6:	ee06 ca90 	vmov	s13, ip
341850fa:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
341850fe:	ee67 7a27 	vmul.f32	s15, s14, s15
34185102:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185106:	ee06 2a10 	vmov	s12, r2
3418510a:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418510e:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
34185112:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185116:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418511a:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418511e:	ee06 3a10 	vmov	s12, r3
34185122:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185126:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418512a:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418512e:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185132:	ee17 0a90 	vmov	r0, s15
34185136:	4770      	bx	lr
34185138:	6850      	ldr	r0, [r2, #4]
3418513a:	f010 0008 	ands.w	r0, r0, #8
3418513e:	d0a9      	beq.n	34185094 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185140:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185142:	4811      	ldr	r0, [pc, #68]	@ (34185188 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185144:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185148:	40d8      	lsrs	r0, r3
3418514a:	4770      	bx	lr
3418514c:	6850      	ldr	r0, [r2, #4]
3418514e:	f010 0008 	ands.w	r0, r0, #8
34185152:	d09f      	beq.n	34185094 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185154:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185156:	490c      	ldr	r1, [pc, #48]	@ (34185188 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185158:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418515c:	40d9      	lsrs	r1, r3
3418515e:	e7a9      	b.n	341850b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185160:	2000      	movs	r0, #0
34185162:	4770      	bx	lr
34185164:	4770      	bx	lr
34185166:	4803      	ldr	r0, [pc, #12]	@ (34185174 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185168:	4770      	bx	lr
3418516a:	4903      	ldr	r1, [pc, #12]	@ (34185178 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
3418516c:	e7a2      	b.n	341850b4 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
3418516e:	bf00      	nop
34185170:	56028000 	.word	0x56028000
34185174:	00f42400 	.word	0x00f42400
34185178:	003d0900 	.word	0x003d0900
3418517c:	02dc6c00 	.word	0x02dc6c00
34185180:	00bb8000 	.word	0x00bb8000
34185184:	33800000 	.word	0x33800000
34185188:	03d09000 	.word	0x03d09000

3418518c <HAL_RCCEx_GetPLL4CLKFreq>:
3418518c:	4a55      	ldr	r2, [pc, #340]	@ (341852e4 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
3418518e:	6853      	ldr	r3, [r2, #4]
34185190:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34185194:	d019      	beq.n	341851ca <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
34185196:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
3418519a:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418519e:	d02d      	beq.n	341851fc <HAL_RCCEx_GetPLL4CLKFreq+0x70>
341851a0:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341851a4:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
341851a8:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341851ac:	d02d      	beq.n	3418520a <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
341851ae:	d837      	bhi.n	34185220 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
341851b0:	2b00      	cmp	r3, #0
341851b2:	f000 8085 	beq.w	341852c0 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
341851b6:	6850      	ldr	r0, [r2, #4]
341851b8:	f010 0004 	ands.w	r0, r0, #4
341851bc:	d024      	beq.n	34185208 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341851be:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341851c0:	059a      	lsls	r2, r3, #22
341851c2:	f140 808c 	bpl.w	341852de <HAL_RCCEx_GetPLL4CLKFreq+0x152>
341851c6:	4948      	ldr	r1, [pc, #288]	@ (341852e8 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
341851c8:	e02e      	b.n	34185228 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341851ca:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
341851ce:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341851d2:	d012      	beq.n	341851fa <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
341851d4:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
341851d8:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341851dc:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341851e0:	d00d      	beq.n	341851fe <HAL_RCCEx_GetPLL4CLKFreq+0x72>
341851e2:	d818      	bhi.n	34185216 <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
341851e4:	2900      	cmp	r1, #0
341851e6:	d061      	beq.n	341852ac <HAL_RCCEx_GetPLL4CLKFreq+0x120>
341851e8:	6850      	ldr	r0, [r2, #4]
341851ea:	f010 0004 	ands.w	r0, r0, #4
341851ee:	d00b      	beq.n	34185208 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341851f0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341851f2:	059b      	lsls	r3, r3, #22
341851f4:	d471      	bmi.n	341852da <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
341851f6:	483d      	ldr	r0, [pc, #244]	@ (341852ec <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
341851f8:	4770      	bx	lr
341851fa:	4770      	bx	lr
341851fc:	4770      	bx	lr
341851fe:	6850      	ldr	r0, [r2, #4]
34185200:	f010 0010 	ands.w	r0, r0, #16
34185204:	d068      	beq.n	341852d8 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
34185206:	483a      	ldr	r0, [pc, #232]	@ (341852f0 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185208:	4770      	bx	lr
3418520a:	6850      	ldr	r0, [r2, #4]
3418520c:	f010 0010 	ands.w	r0, r0, #16
34185210:	d0fa      	beq.n	34185208 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185212:	4937      	ldr	r1, [pc, #220]	@ (341852f0 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185214:	e008      	b.n	34185228 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185216:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
3418521a:	d15b      	bne.n	341852d4 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
3418521c:	4835      	ldr	r0, [pc, #212]	@ (341852f4 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
3418521e:	4770      	bx	lr
34185220:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185224:	d156      	bne.n	341852d4 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185226:	4933      	ldr	r1, [pc, #204]	@ (341852f4 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185228:	4b2e      	ldr	r3, [pc, #184]	@ (341852e4 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
3418522a:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
3418522e:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185232:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185236:	4660      	mov	r0, ip
34185238:	d0e6      	beq.n	34185208 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
3418523a:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
3418523e:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
34185242:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185246:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
3418524a:	ee07 0a10 	vmov	s14, r0
3418524e:	ee07 2a90 	vmov	s15, r2
34185252:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185256:	eddf 4a28 	vldr	s9, [pc, #160]	@ 341852f8 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
3418525a:	ee07 1a10 	vmov	s14, r1
3418525e:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185262:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185266:	eee5 7a24 	vfma.f32	s15, s10, s9
3418526a:	ee06 ca90 	vmov	s13, ip
3418526e:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
34185272:	ee67 7a27 	vmul.f32	s15, s14, s15
34185276:	f3c2 62c2 	ubfx	r2, r2, #27, #3
3418527a:	ee06 2a10 	vmov	s12, r2
3418527e:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185282:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
34185286:	eef8 5ac6 	vcvt.f32.s32	s11, s12
3418528a:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418528e:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185292:	ee06 3a10 	vmov	s12, r3
34185296:	ee85 7a25 	vdiv.f32	s14, s10, s11
3418529a:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418529e:	eec7 7a06 	vdiv.f32	s15, s14, s12
341852a2:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341852a6:	ee17 0a90 	vmov	r0, s15
341852aa:	4770      	bx	lr
341852ac:	6850      	ldr	r0, [r2, #4]
341852ae:	f010 0008 	ands.w	r0, r0, #8
341852b2:	d0a9      	beq.n	34185208 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341852b4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341852b6:	4811      	ldr	r0, [pc, #68]	@ (341852fc <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
341852b8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341852bc:	40d8      	lsrs	r0, r3
341852be:	4770      	bx	lr
341852c0:	6850      	ldr	r0, [r2, #4]
341852c2:	f010 0008 	ands.w	r0, r0, #8
341852c6:	d09f      	beq.n	34185208 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341852c8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341852ca:	490c      	ldr	r1, [pc, #48]	@ (341852fc <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
341852cc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341852d0:	40d9      	lsrs	r1, r3
341852d2:	e7a9      	b.n	34185228 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341852d4:	2000      	movs	r0, #0
341852d6:	4770      	bx	lr
341852d8:	4770      	bx	lr
341852da:	4803      	ldr	r0, [pc, #12]	@ (341852e8 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
341852dc:	4770      	bx	lr
341852de:	4903      	ldr	r1, [pc, #12]	@ (341852ec <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
341852e0:	e7a2      	b.n	34185228 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341852e2:	bf00      	nop
341852e4:	56028000 	.word	0x56028000
341852e8:	00f42400 	.word	0x00f42400
341852ec:	003d0900 	.word	0x003d0900
341852f0:	02dc6c00 	.word	0x02dc6c00
341852f4:	00bb8000 	.word	0x00bb8000
341852f8:	33800000 	.word	0x33800000
341852fc:	03d09000 	.word	0x03d09000

34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>:
34185300:	4b43      	ldr	r3, [pc, #268]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185302:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
34185306:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
3418530a:	d00d      	beq.n	34185328 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
3418530c:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34185310:	b510      	push	{r4, lr}
34185312:	f003 0307 	and.w	r3, r3, #7
34185316:	3b01      	subs	r3, #1
34185318:	2b06      	cmp	r3, #6
3418531a:	d86c      	bhi.n	341853f6 <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
3418531c:	e8df f003 	tbb	[pc, r3]
34185320:	291e1710 	.word	0x291e1710
34185324:	3f34      	.short	0x3f34
34185326:	05          	.byte	0x05
34185327:	00          	.byte	0x00
34185328:	4770      	bx	lr
3418532a:	4b39      	ldr	r3, [pc, #228]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418532c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185330:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
34185334:	d00a      	beq.n	3418534c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185336:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
3418533a:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
3418533e:	e038      	b.n	341853b2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185340:	4b33      	ldr	r3, [pc, #204]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185342:	6858      	ldr	r0, [r3, #4]
34185344:	f010 0004 	ands.w	r0, r0, #4
34185348:	d000      	beq.n	3418534c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418534a:	4832      	ldr	r0, [pc, #200]	@ (34185414 <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
3418534c:	bd10      	pop	{r4, pc}
3418534e:	4b30      	ldr	r3, [pc, #192]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185350:	6858      	ldr	r0, [r3, #4]
34185352:	f010 0010 	ands.w	r0, r0, #16
34185356:	d0f9      	beq.n	3418534c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185358:	482f      	ldr	r0, [pc, #188]	@ (34185418 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
3418535a:	bd10      	pop	{r4, pc}
3418535c:	4b2c      	ldr	r3, [pc, #176]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418535e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185362:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34185366:	d0f1      	beq.n	3418534c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185368:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
3418536c:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
34185370:	e01f      	b.n	341853b2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185372:	4b27      	ldr	r3, [pc, #156]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185374:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185378:	f010 0010 	ands.w	r0, r0, #16
3418537c:	d0e6      	beq.n	3418534c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418537e:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
34185382:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
34185386:	e014      	b.n	341853b2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185388:	4b21      	ldr	r3, [pc, #132]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418538a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418538e:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185392:	d0db      	beq.n	3418534c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185394:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185398:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
3418539c:	e009      	b.n	341853b2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
3418539e:	4b1c      	ldr	r3, [pc, #112]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341853a0:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341853a4:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
341853a8:	d0d0      	beq.n	3418534c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341853aa:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
341853ae:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
341853b2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341853b6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341853ba:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341853be:	f100 0401 	add.w	r4, r0, #1
341853c2:	d00e      	beq.n	341853e2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
341853c4:	d805      	bhi.n	341853d2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
341853c6:	b18b      	cbz	r3, 341853ec <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
341853c8:	f7ff fd6c 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341853cc:	fbb0 f0f4 	udiv	r0, r0, r4
341853d0:	bd10      	pop	{r4, pc}
341853d2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341853d6:	d113      	bne.n	34185400 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
341853d8:	f7ff fed8 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341853dc:	fbb0 f0f4 	udiv	r0, r0, r4
341853e0:	bd10      	pop	{r4, pc}
341853e2:	f7ff fe19 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341853e6:	fbb0 f0f4 	udiv	r0, r0, r4
341853ea:	bd10      	pop	{r4, pc}
341853ec:	f7ff fca0 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341853f0:	fbb0 f0f4 	udiv	r0, r0, r4
341853f4:	bd10      	pop	{r4, pc}
341853f6:	4a06      	ldr	r2, [pc, #24]	@ (34185410 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341853f8:	6853      	ldr	r3, [r2, #4]
341853fa:	f013 0308 	ands.w	r3, r3, #8
341853fe:	d101      	bne.n	34185404 <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
34185400:	2000      	movs	r0, #0
34185402:	bd10      	pop	{r4, pc}
34185404:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185406:	4805      	ldr	r0, [pc, #20]	@ (3418541c <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
34185408:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418540c:	40d8      	lsrs	r0, r3
3418540e:	bd10      	pop	{r4, pc}
34185410:	56028000 	.word	0x56028000
34185414:	003d0900 	.word	0x003d0900
34185418:	02dc6c00 	.word	0x02dc6c00
3418541c:	03d09000 	.word	0x03d09000

34185420 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
34185420:	4b35      	ldr	r3, [pc, #212]	@ (341854f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185422:	b510      	push	{r4, lr}
34185424:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
34185428:	f003 0307 	and.w	r3, r3, #7
3418542c:	2b06      	cmp	r3, #6
3418542e:	d860      	bhi.n	341854f2 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185430:	e8df f003 	tbb	[pc, r3]
34185434:	30161206 	.word	0x30161206
34185438:	423b      	.short	0x423b
3418543a:	04          	.byte	0x04
3418543b:	00          	.byte	0x00
3418543c:	482f      	ldr	r0, [pc, #188]	@ (341854fc <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
3418543e:	bd10      	pop	{r4, pc}
34185440:	f7fd fbf0 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185444:	4b2c      	ldr	r3, [pc, #176]	@ (341854f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185446:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185448:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418544a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418544e:	f003 0307 	and.w	r3, r3, #7
34185452:	40d0      	lsrs	r0, r2
34185454:	40d8      	lsrs	r0, r3
34185456:	bd10      	pop	{r4, pc}
34185458:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418545c:	f7ff bf50 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185460:	4b25      	ldr	r3, [pc, #148]	@ (341854f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185462:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185466:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
3418546a:	d0e8      	beq.n	3418543e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
3418546c:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185470:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185474:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185478:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418547c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185480:	f100 0401 	add.w	r4, r0, #1
34185484:	d030      	beq.n	341854e8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
34185486:	d827      	bhi.n	341854d8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
34185488:	b30b      	cbz	r3, 341854ce <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
3418548a:	f7ff fd0b 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
3418548e:	fbb0 f0f4 	udiv	r0, r0, r4
34185492:	bd10      	pop	{r4, pc}
34185494:	4b18      	ldr	r3, [pc, #96]	@ (341854f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185496:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418549a:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
3418549e:	d0ce      	beq.n	3418543e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
341854a0:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
341854a4:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
341854a8:	e7e4      	b.n	34185474 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
341854aa:	4b13      	ldr	r3, [pc, #76]	@ (341854f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341854ac:	6858      	ldr	r0, [r3, #4]
341854ae:	f010 0004 	ands.w	r0, r0, #4
341854b2:	d0c4      	beq.n	3418543e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
341854b4:	4812      	ldr	r0, [pc, #72]	@ (34185500 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
341854b6:	bd10      	pop	{r4, pc}
341854b8:	4b0f      	ldr	r3, [pc, #60]	@ (341854f8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341854ba:	6858      	ldr	r0, [r3, #4]
341854bc:	f010 0008 	ands.w	r0, r0, #8
341854c0:	d0bd      	beq.n	3418543e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
341854c2:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341854c4:	480f      	ldr	r0, [pc, #60]	@ (34185504 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
341854c6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341854ca:	40d8      	lsrs	r0, r3
341854cc:	bd10      	pop	{r4, pc}
341854ce:	f7ff fc2f 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341854d2:	fbb0 f0f4 	udiv	r0, r0, r4
341854d6:	bd10      	pop	{r4, pc}
341854d8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341854dc:	d109      	bne.n	341854f2 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
341854de:	f7ff fe55 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341854e2:	fbb0 f0f4 	udiv	r0, r0, r4
341854e6:	bd10      	pop	{r4, pc}
341854e8:	f7ff fd96 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341854ec:	fbb0 f0f4 	udiv	r0, r0, r4
341854f0:	bd10      	pop	{r4, pc}
341854f2:	2000      	movs	r0, #0
341854f4:	bd10      	pop	{r4, pc}
341854f6:	bf00      	nop
341854f8:	56028000 	.word	0x56028000
341854fc:	00bb8000 	.word	0x00bb8000
34185500:	003d0900 	.word	0x003d0900
34185504:	03d09000 	.word	0x03d09000

34185508 <RCCEx_GetXSPICLKFreq>:
34185508:	2303      	movs	r3, #3
3418550a:	4a3e      	ldr	r2, [pc, #248]	@ (34185604 <RCCEx_GetXSPICLKFreq+0xfc>)
3418550c:	b510      	push	{r4, lr}
3418550e:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185512:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185516:	4093      	lsls	r3, r2
34185518:	4023      	ands	r3, r4
3418551a:	493b      	ldr	r1, [pc, #236]	@ (34185608 <RCCEx_GetXSPICLKFreq+0x100>)
3418551c:	40d3      	lsrs	r3, r2
3418551e:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185522:	4288      	cmp	r0, r1
34185524:	d02b      	beq.n	3418557e <RCCEx_GetXSPICLKFreq+0x76>
34185526:	d815      	bhi.n	34185554 <RCCEx_GetXSPICLKFreq+0x4c>
34185528:	4b38      	ldr	r3, [pc, #224]	@ (3418560c <RCCEx_GetXSPICLKFreq+0x104>)
3418552a:	4298      	cmp	r0, r3
3418552c:	d039      	beq.n	341855a2 <RCCEx_GetXSPICLKFreq+0x9a>
3418552e:	d831      	bhi.n	34185594 <RCCEx_GetXSPICLKFreq+0x8c>
34185530:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185534:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185538:	429a      	cmp	r2, r3
3418553a:	d003      	beq.n	34185544 <RCCEx_GetXSPICLKFreq+0x3c>
3418553c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185540:	4298      	cmp	r0, r3
34185542:	d112      	bne.n	3418556a <RCCEx_GetXSPICLKFreq+0x62>
34185544:	f7fd fb6e 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185548:	4b2e      	ldr	r3, [pc, #184]	@ (34185604 <RCCEx_GetXSPICLKFreq+0xfc>)
3418554a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418554c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34185550:	40d8      	lsrs	r0, r3
34185552:	bd10      	pop	{r4, pc}
34185554:	4b2e      	ldr	r3, [pc, #184]	@ (34185610 <RCCEx_GetXSPICLKFreq+0x108>)
34185556:	4298      	cmp	r0, r3
34185558:	d027      	beq.n	341855aa <RCCEx_GetXSPICLKFreq+0xa2>
3418555a:	d908      	bls.n	3418556e <RCCEx_GetXSPICLKFreq+0x66>
3418555c:	4b2d      	ldr	r3, [pc, #180]	@ (34185614 <RCCEx_GetXSPICLKFreq+0x10c>)
3418555e:	4298      	cmp	r0, r3
34185560:	d023      	beq.n	341855aa <RCCEx_GetXSPICLKFreq+0xa2>
34185562:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185566:	4298      	cmp	r0, r3
34185568:	d01f      	beq.n	341855aa <RCCEx_GetXSPICLKFreq+0xa2>
3418556a:	2000      	movs	r0, #0
3418556c:	bd10      	pop	{r4, pc}
3418556e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34185572:	4298      	cmp	r0, r3
34185574:	d003      	beq.n	3418557e <RCCEx_GetXSPICLKFreq+0x76>
34185576:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418557a:	4298      	cmp	r0, r3
3418557c:	d1f5      	bne.n	3418556a <RCCEx_GetXSPICLKFreq+0x62>
3418557e:	4b21      	ldr	r3, [pc, #132]	@ (34185604 <RCCEx_GetXSPICLKFreq+0xfc>)
34185580:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185584:	f010 0004 	ands.w	r0, r0, #4
34185588:	d0e3      	beq.n	34185552 <RCCEx_GetXSPICLKFreq+0x4a>
3418558a:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
3418558e:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
34185592:	e014      	b.n	341855be <RCCEx_GetXSPICLKFreq+0xb6>
34185594:	4b20      	ldr	r3, [pc, #128]	@ (34185618 <RCCEx_GetXSPICLKFreq+0x110>)
34185596:	4298      	cmp	r0, r3
34185598:	d003      	beq.n	341855a2 <RCCEx_GetXSPICLKFreq+0x9a>
3418559a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418559e:	4298      	cmp	r0, r3
341855a0:	d1e3      	bne.n	3418556a <RCCEx_GetXSPICLKFreq+0x62>
341855a2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341855a6:	f7ff beab 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
341855aa:	4b16      	ldr	r3, [pc, #88]	@ (34185604 <RCCEx_GetXSPICLKFreq+0xfc>)
341855ac:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341855b0:	f010 0008 	ands.w	r0, r0, #8
341855b4:	d0cd      	beq.n	34185552 <RCCEx_GetXSPICLKFreq+0x4a>
341855b6:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
341855ba:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
341855be:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341855c2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341855c6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341855ca:	f100 0401 	add.w	r4, r0, #1
341855ce:	d013      	beq.n	341855f8 <RCCEx_GetXSPICLKFreq+0xf0>
341855d0:	d805      	bhi.n	341855de <RCCEx_GetXSPICLKFreq+0xd6>
341855d2:	b163      	cbz	r3, 341855ee <RCCEx_GetXSPICLKFreq+0xe6>
341855d4:	f7ff fc66 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341855d8:	fbb0 f0f4 	udiv	r0, r0, r4
341855dc:	bd10      	pop	{r4, pc}
341855de:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341855e2:	d1c2      	bne.n	3418556a <RCCEx_GetXSPICLKFreq+0x62>
341855e4:	f7ff fdd2 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341855e8:	fbb0 f0f4 	udiv	r0, r0, r4
341855ec:	bd10      	pop	{r4, pc}
341855ee:	f7ff fb9f 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341855f2:	fbb0 f0f4 	udiv	r0, r0, r4
341855f6:	bd10      	pop	{r4, pc}
341855f8:	f7ff fd0e 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341855fc:	fbb0 f0f4 	udiv	r0, r0, r4
34185600:	bd10      	pop	{r4, pc}
34185602:	bf00      	nop
34185604:	56028000 	.word	0x56028000
34185608:	03020014 	.word	0x03020014
3418560c:	03010014 	.word	0x03010014
34185610:	03030014 	.word	0x03030014
34185614:	03030414 	.word	0x03030414
34185618:	03010414 	.word	0x03010414

3418561c <RCCEx_GetOTGPHYCLKFreq>:
3418561c:	2303      	movs	r3, #3
3418561e:	4a36      	ldr	r2, [pc, #216]	@ (341856f8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185620:	b510      	push	{r4, lr}
34185622:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185626:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418562a:	4093      	lsls	r3, r2
3418562c:	4023      	ands	r3, r4
3418562e:	4933      	ldr	r1, [pc, #204]	@ (341856fc <RCCEx_GetOTGPHYCLKFreq+0xe0>)
34185630:	40d3      	lsrs	r3, r2
34185632:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185636:	4288      	cmp	r0, r1
34185638:	d020      	beq.n	3418567c <RCCEx_GetOTGPHYCLKFreq+0x60>
3418563a:	d812      	bhi.n	34185662 <RCCEx_GetOTGPHYCLKFreq+0x46>
3418563c:	4b30      	ldr	r3, [pc, #192]	@ (34185700 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
3418563e:	4298      	cmp	r0, r3
34185640:	d043      	beq.n	341856ca <RCCEx_GetOTGPHYCLKFreq+0xae>
34185642:	d83f      	bhi.n	341856c4 <RCCEx_GetOTGPHYCLKFreq+0xa8>
34185644:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185648:	4298      	cmp	r0, r3
3418564a:	d003      	beq.n	34185654 <RCCEx_GetOTGPHYCLKFreq+0x38>
3418564c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185650:	4298      	cmp	r0, r3
34185652:	d111      	bne.n	34185678 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185654:	4b28      	ldr	r3, [pc, #160]	@ (341856f8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185656:	6858      	ldr	r0, [r3, #4]
34185658:	f010 0010 	ands.w	r0, r0, #16
3418565c:	d000      	beq.n	34185660 <RCCEx_GetOTGPHYCLKFreq+0x44>
3418565e:	4829      	ldr	r0, [pc, #164]	@ (34185704 <RCCEx_GetOTGPHYCLKFreq+0xe8>)
34185660:	bd10      	pop	{r4, pc}
34185662:	4b29      	ldr	r3, [pc, #164]	@ (34185708 <RCCEx_GetOTGPHYCLKFreq+0xec>)
34185664:	4298      	cmp	r0, r3
34185666:	d023      	beq.n	341856b0 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185668:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
3418566c:	4298      	cmp	r0, r3
3418566e:	d01f      	beq.n	341856b0 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185670:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185674:	4298      	cmp	r0, r3
34185676:	d001      	beq.n	3418567c <RCCEx_GetOTGPHYCLKFreq+0x60>
34185678:	2000      	movs	r0, #0
3418567a:	bd10      	pop	{r4, pc}
3418567c:	4b1e      	ldr	r3, [pc, #120]	@ (341856f8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
3418567e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185682:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185686:	d0eb      	beq.n	34185660 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185688:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
3418568c:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185690:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185694:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185698:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418569c:	f100 0401 	add.w	r4, r0, #1
341856a0:	d024      	beq.n	341856ec <RCCEx_GetOTGPHYCLKFreq+0xd0>
341856a2:	d81b      	bhi.n	341856dc <RCCEx_GetOTGPHYCLKFreq+0xc0>
341856a4:	b1ab      	cbz	r3, 341856d2 <RCCEx_GetOTGPHYCLKFreq+0xb6>
341856a6:	f7ff fbfd 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341856aa:	fbb0 f0f4 	udiv	r0, r0, r4
341856ae:	bd10      	pop	{r4, pc}
341856b0:	4b11      	ldr	r3, [pc, #68]	@ (341856f8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
341856b2:	6858      	ldr	r0, [r3, #4]
341856b4:	f010 0010 	ands.w	r0, r0, #16
341856b8:	d0d2      	beq.n	34185660 <RCCEx_GetOTGPHYCLKFreq+0x44>
341856ba:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
341856bc:	065b      	lsls	r3, r3, #25
341856be:	d4ce      	bmi.n	3418565e <RCCEx_GetOTGPHYCLKFreq+0x42>
341856c0:	4812      	ldr	r0, [pc, #72]	@ (3418570c <RCCEx_GetOTGPHYCLKFreq+0xf0>)
341856c2:	bd10      	pop	{r4, pc}
341856c4:	4b12      	ldr	r3, [pc, #72]	@ (34185710 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
341856c6:	4298      	cmp	r0, r3
341856c8:	d1d6      	bne.n	34185678 <RCCEx_GetOTGPHYCLKFreq+0x5c>
341856ca:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341856ce:	f7ff be17 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
341856d2:	f7ff fb2d 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341856d6:	fbb0 f0f4 	udiv	r0, r0, r4
341856da:	bd10      	pop	{r4, pc}
341856dc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341856e0:	d1ca      	bne.n	34185678 <RCCEx_GetOTGPHYCLKFreq+0x5c>
341856e2:	f7ff fd53 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341856e6:	fbb0 f0f4 	udiv	r0, r0, r4
341856ea:	bd10      	pop	{r4, pc}
341856ec:	f7ff fc94 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341856f0:	fbb0 f0f4 	udiv	r0, r0, r4
341856f4:	bd10      	pop	{r4, pc}
341856f6:	bf00      	nop
341856f8:	56028000 	.word	0x56028000
341856fc:	03020c14 	.word	0x03020c14
34185700:	03010c14 	.word	0x03010c14
34185704:	016e3600 	.word	0x016e3600
34185708:	03030c14 	.word	0x03030c14
3418570c:	02dc6c00 	.word	0x02dc6c00
34185710:	03011414 	.word	0x03011414

34185714 <RCCEx_GetUSARTCLKFreq>:
34185714:	2307      	movs	r3, #7
34185716:	4a86      	ldr	r2, [pc, #536]	@ (34185930 <RCCEx_GetUSARTCLKFreq+0x21c>)
34185718:	b510      	push	{r4, lr}
3418571a:	b2c4      	uxtb	r4, r0
3418571c:	58a4      	ldr	r4, [r4, r2]
3418571e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185722:	4093      	lsls	r3, r2
34185724:	4023      	ands	r3, r4
34185726:	4983      	ldr	r1, [pc, #524]	@ (34185934 <RCCEx_GetUSARTCLKFreq+0x220>)
34185728:	40d3      	lsrs	r3, r2
3418572a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418572e:	4288      	cmp	r0, r1
34185730:	d063      	beq.n	341857fa <RCCEx_GetUSARTCLKFreq+0xe6>
34185732:	d91a      	bls.n	3418576a <RCCEx_GetUSARTCLKFreq+0x56>
34185734:	4b80      	ldr	r3, [pc, #512]	@ (34185938 <RCCEx_GetUSARTCLKFreq+0x224>)
34185736:	4298      	cmp	r0, r3
34185738:	f000 8094 	beq.w	34185864 <RCCEx_GetUSARTCLKFreq+0x150>
3418573c:	d834      	bhi.n	341857a8 <RCCEx_GetUSARTCLKFreq+0x94>
3418573e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185742:	4298      	cmp	r0, r3
34185744:	d06e      	beq.n	34185824 <RCCEx_GetUSARTCLKFreq+0x110>
34185746:	d863      	bhi.n	34185810 <RCCEx_GetUSARTCLKFreq+0xfc>
34185748:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
3418574c:	3bfc      	subs	r3, #252	@ 0xfc
3418574e:	4298      	cmp	r0, r3
34185750:	f000 80a4 	beq.w	3418589c <RCCEx_GetUSARTCLKFreq+0x188>
34185754:	f200 809a 	bhi.w	3418588c <RCCEx_GetUSARTCLKFreq+0x178>
34185758:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418575c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185760:	4298      	cmp	r0, r3
34185762:	f000 809b 	beq.w	3418589c <RCCEx_GetUSARTCLKFreq+0x188>
34185766:	2000      	movs	r0, #0
34185768:	bd10      	pop	{r4, pc}
3418576a:	4b74      	ldr	r3, [pc, #464]	@ (3418593c <RCCEx_GetUSARTCLKFreq+0x228>)
3418576c:	4298      	cmp	r0, r3
3418576e:	f000 8081 	beq.w	34185874 <RCCEx_GetUSARTCLKFreq+0x160>
34185772:	d833      	bhi.n	341857dc <RCCEx_GetUSARTCLKFreq+0xc8>
34185774:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185778:	4298      	cmp	r0, r3
3418577a:	d07b      	beq.n	34185874 <RCCEx_GetUSARTCLKFreq+0x160>
3418577c:	f200 80a9 	bhi.w	341858d2 <RCCEx_GetUSARTCLKFreq+0x1be>
34185780:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185784:	4298      	cmp	r0, r3
34185786:	d075      	beq.n	34185874 <RCCEx_GetUSARTCLKFreq+0x160>
34185788:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418578c:	4298      	cmp	r0, r3
3418578e:	d1ea      	bne.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
34185790:	f7fd fa48 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185794:	4b6a      	ldr	r3, [pc, #424]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185796:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185798:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418579a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418579e:	f003 0307 	and.w	r3, r3, #7
341857a2:	40d0      	lsrs	r0, r2
341857a4:	40d8      	lsrs	r0, r3
341857a6:	bd10      	pop	{r4, pc}
341857a8:	4b66      	ldr	r3, [pc, #408]	@ (34185944 <RCCEx_GetUSARTCLKFreq+0x230>)
341857aa:	4298      	cmp	r0, r3
341857ac:	d00b      	beq.n	341857c6 <RCCEx_GetUSARTCLKFreq+0xb2>
341857ae:	d94e      	bls.n	3418584e <RCCEx_GetUSARTCLKFreq+0x13a>
341857b0:	4b65      	ldr	r3, [pc, #404]	@ (34185948 <RCCEx_GetUSARTCLKFreq+0x234>)
341857b2:	4298      	cmp	r0, r3
341857b4:	d007      	beq.n	341857c6 <RCCEx_GetUSARTCLKFreq+0xb2>
341857b6:	f200 80ac 	bhi.w	34185912 <RCCEx_GetUSARTCLKFreq+0x1fe>
341857ba:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341857be:	f020 0004 	bic.w	r0, r0, #4
341857c2:	4298      	cmp	r0, r3
341857c4:	d1cf      	bne.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
341857c6:	4b5e      	ldr	r3, [pc, #376]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x22c>)
341857c8:	6858      	ldr	r0, [r3, #4]
341857ca:	f010 0008 	ands.w	r0, r0, #8
341857ce:	d0cb      	beq.n	34185768 <RCCEx_GetUSARTCLKFreq+0x54>
341857d0:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341857d2:	485e      	ldr	r0, [pc, #376]	@ (3418594c <RCCEx_GetUSARTCLKFreq+0x238>)
341857d4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341857d8:	40d8      	lsrs	r0, r3
341857da:	bd10      	pop	{r4, pc}
341857dc:	4b5c      	ldr	r3, [pc, #368]	@ (34185950 <RCCEx_GetUSARTCLKFreq+0x23c>)
341857de:	4298      	cmp	r0, r3
341857e0:	d031      	beq.n	34185846 <RCCEx_GetUSARTCLKFreq+0x132>
341857e2:	d925      	bls.n	34185830 <RCCEx_GetUSARTCLKFreq+0x11c>
341857e4:	4b5b      	ldr	r3, [pc, #364]	@ (34185954 <RCCEx_GetUSARTCLKFreq+0x240>)
341857e6:	4298      	cmp	r0, r3
341857e8:	d007      	beq.n	341857fa <RCCEx_GetUSARTCLKFreq+0xe6>
341857ea:	f200 8085 	bhi.w	341858f8 <RCCEx_GetUSARTCLKFreq+0x1e4>
341857ee:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
341857f2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341857f6:	4298      	cmp	r0, r3
341857f8:	d1b5      	bne.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
341857fa:	4b51      	ldr	r3, [pc, #324]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x22c>)
341857fc:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185800:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185804:	d0b0      	beq.n	34185768 <RCCEx_GetUSARTCLKFreq+0x54>
34185806:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
3418580a:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
3418580e:	e050      	b.n	341858b2 <RCCEx_GetUSARTCLKFreq+0x19e>
34185810:	4b51      	ldr	r3, [pc, #324]	@ (34185958 <RCCEx_GetUSARTCLKFreq+0x244>)
34185812:	4298      	cmp	r0, r3
34185814:	d006      	beq.n	34185824 <RCCEx_GetUSARTCLKFreq+0x110>
34185816:	d874      	bhi.n	34185902 <RCCEx_GetUSARTCLKFreq+0x1ee>
34185818:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
3418581c:	f020 0004 	bic.w	r0, r0, #4
34185820:	4298      	cmp	r0, r3
34185822:	d1a0      	bne.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
34185824:	4b46      	ldr	r3, [pc, #280]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185826:	6858      	ldr	r0, [r3, #4]
34185828:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418582c:	03c0      	lsls	r0, r0, #15
3418582e:	bd10      	pop	{r4, pc}
34185830:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185834:	4298      	cmp	r0, r3
34185836:	d006      	beq.n	34185846 <RCCEx_GetUSARTCLKFreq+0x132>
34185838:	d870      	bhi.n	3418591c <RCCEx_GetUSARTCLKFreq+0x208>
3418583a:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418583e:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185842:	4298      	cmp	r0, r3
34185844:	d18f      	bne.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
34185846:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418584a:	f7ff bd59 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418584e:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34185852:	4298      	cmp	r0, r3
34185854:	d006      	beq.n	34185864 <RCCEx_GetUSARTCLKFreq+0x150>
34185856:	d858      	bhi.n	3418590a <RCCEx_GetUSARTCLKFreq+0x1f6>
34185858:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
3418585c:	f020 0004 	bic.w	r0, r0, #4
34185860:	4298      	cmp	r0, r3
34185862:	d180      	bne.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
34185864:	4b36      	ldr	r3, [pc, #216]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185866:	6858      	ldr	r0, [r3, #4]
34185868:	f010 0004 	ands.w	r0, r0, #4
3418586c:	f43f af7c 	beq.w	34185768 <RCCEx_GetUSARTCLKFreq+0x54>
34185870:	483a      	ldr	r0, [pc, #232]	@ (3418595c <RCCEx_GetUSARTCLKFreq+0x248>)
34185872:	bd10      	pop	{r4, pc}
34185874:	f7fd f9d6 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185878:	4b31      	ldr	r3, [pc, #196]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418587a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418587c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418587e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185882:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185886:	40d0      	lsrs	r0, r2
34185888:	40d8      	lsrs	r0, r3
3418588a:	bd10      	pop	{r4, pc}
3418588c:	4b34      	ldr	r3, [pc, #208]	@ (34185960 <RCCEx_GetUSARTCLKFreq+0x24c>)
3418588e:	4298      	cmp	r0, r3
34185890:	d004      	beq.n	3418589c <RCCEx_GetUSARTCLKFreq+0x188>
34185892:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
34185896:	4298      	cmp	r0, r3
34185898:	f47f af65 	bne.w	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
3418589c:	4b28      	ldr	r3, [pc, #160]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418589e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341858a2:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341858a6:	f43f af5f 	beq.w	34185768 <RCCEx_GetUSARTCLKFreq+0x54>
341858aa:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341858ae:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341858b2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341858b6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341858ba:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341858be:	f100 0401 	add.w	r4, r0, #1
341858c2:	d02f      	beq.n	34185924 <RCCEx_GetUSARTCLKFreq+0x210>
341858c4:	d80f      	bhi.n	341858e6 <RCCEx_GetUSARTCLKFreq+0x1d2>
341858c6:	b14b      	cbz	r3, 341858dc <RCCEx_GetUSARTCLKFreq+0x1c8>
341858c8:	f7ff faec 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341858cc:	fbb0 f0f4 	udiv	r0, r0, r4
341858d0:	bd10      	pop	{r4, pc}
341858d2:	4b24      	ldr	r3, [pc, #144]	@ (34185964 <RCCEx_GetUSARTCLKFreq+0x250>)
341858d4:	4298      	cmp	r0, r3
341858d6:	f43f af5b 	beq.w	34185790 <RCCEx_GetUSARTCLKFreq+0x7c>
341858da:	e744      	b.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
341858dc:	f7ff fa28 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341858e0:	fbb0 f0f4 	udiv	r0, r0, r4
341858e4:	bd10      	pop	{r4, pc}
341858e6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341858ea:	f47f af3c 	bne.w	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
341858ee:	f7ff fc4d 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341858f2:	fbb0 f0f4 	udiv	r0, r0, r4
341858f6:	bd10      	pop	{r4, pc}
341858f8:	4b1b      	ldr	r3, [pc, #108]	@ (34185968 <RCCEx_GetUSARTCLKFreq+0x254>)
341858fa:	4298      	cmp	r0, r3
341858fc:	f43f af7d 	beq.w	341857fa <RCCEx_GetUSARTCLKFreq+0xe6>
34185900:	e731      	b.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
34185902:	4b1a      	ldr	r3, [pc, #104]	@ (3418596c <RCCEx_GetUSARTCLKFreq+0x258>)
34185904:	4298      	cmp	r0, r3
34185906:	d08d      	beq.n	34185824 <RCCEx_GetUSARTCLKFreq+0x110>
34185908:	e72d      	b.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
3418590a:	4b19      	ldr	r3, [pc, #100]	@ (34185970 <RCCEx_GetUSARTCLKFreq+0x25c>)
3418590c:	4298      	cmp	r0, r3
3418590e:	d0a9      	beq.n	34185864 <RCCEx_GetUSARTCLKFreq+0x150>
34185910:	e729      	b.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
34185912:	4b18      	ldr	r3, [pc, #96]	@ (34185974 <RCCEx_GetUSARTCLKFreq+0x260>)
34185914:	4298      	cmp	r0, r3
34185916:	f43f af56 	beq.w	341857c6 <RCCEx_GetUSARTCLKFreq+0xb2>
3418591a:	e724      	b.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
3418591c:	4b16      	ldr	r3, [pc, #88]	@ (34185978 <RCCEx_GetUSARTCLKFreq+0x264>)
3418591e:	4298      	cmp	r0, r3
34185920:	d091      	beq.n	34185846 <RCCEx_GetUSARTCLKFreq+0x132>
34185922:	e720      	b.n	34185766 <RCCEx_GetUSARTCLKFreq+0x52>
34185924:	f7ff fb78 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34185928:	fbb0 f0f4 	udiv	r0, r0, r4
3418592c:	bd10      	pop	{r4, pc}
3418592e:	bf00      	nop
34185930:	56028144 	.word	0x56028144
34185934:	07021430 	.word	0x07021430
34185938:	07050030 	.word	0x07050030
3418593c:	07001430 	.word	0x07001430
34185940:	56028000 	.word	0x56028000
34185944:	07060030 	.word	0x07060030
34185948:	07060830 	.word	0x07060830
3418594c:	03d09000 	.word	0x03d09000
34185950:	07011430 	.word	0x07011430
34185954:	07020434 	.word	0x07020434
34185958:	07040830 	.word	0x07040830
3418595c:	003d0900 	.word	0x003d0900
34185960:	07030830 	.word	0x07030830
34185964:	07000830 	.word	0x07000830
34185968:	07020830 	.word	0x07020830
3418596c:	07041430 	.word	0x07041430
34185970:	07051430 	.word	0x07051430
34185974:	07061430 	.word	0x07061430
34185978:	07010830 	.word	0x07010830

3418597c <RCCEx_GetUARTCLKFreq>:
3418597c:	2307      	movs	r3, #7
3418597e:	4a88      	ldr	r2, [pc, #544]	@ (34185ba0 <RCCEx_GetUARTCLKFreq+0x224>)
34185980:	b510      	push	{r4, lr}
34185982:	b2c4      	uxtb	r4, r0
34185984:	58a4      	ldr	r4, [r4, r2]
34185986:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418598a:	4093      	lsls	r3, r2
3418598c:	4023      	ands	r3, r4
3418598e:	4985      	ldr	r1, [pc, #532]	@ (34185ba4 <RCCEx_GetUARTCLKFreq+0x228>)
34185990:	40d3      	lsrs	r3, r2
34185992:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185996:	4288      	cmp	r0, r1
34185998:	d073      	beq.n	34185a82 <RCCEx_GetUARTCLKFreq+0x106>
3418599a:	d926      	bls.n	341859ea <RCCEx_GetUARTCLKFreq+0x6e>
3418599c:	4b82      	ldr	r3, [pc, #520]	@ (34185ba8 <RCCEx_GetUARTCLKFreq+0x22c>)
3418599e:	4298      	cmp	r0, r3
341859a0:	f000 80b5 	beq.w	34185b0e <RCCEx_GetUARTCLKFreq+0x192>
341859a4:	d83f      	bhi.n	34185a26 <RCCEx_GetUARTCLKFreq+0xaa>
341859a6:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341859aa:	4298      	cmp	r0, r3
341859ac:	f000 80c2 	beq.w	34185b34 <RCCEx_GetUARTCLKFreq+0x1b8>
341859b0:	f200 80b4 	bhi.w	34185b1c <RCCEx_GetUARTCLKFreq+0x1a0>
341859b4:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
341859b8:	3b04      	subs	r3, #4
341859ba:	4298      	cmp	r0, r3
341859bc:	d00a      	beq.n	341859d4 <RCCEx_GetUARTCLKFreq+0x58>
341859be:	f200 80bf 	bhi.w	34185b40 <RCCEx_GetUARTCLKFreq+0x1c4>
341859c2:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341859c6:	4298      	cmp	r0, r3
341859c8:	d004      	beq.n	341859d4 <RCCEx_GetUARTCLKFreq+0x58>
341859ca:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341859ce:	4298      	cmp	r0, r3
341859d0:	f040 80bc 	bne.w	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
341859d4:	4b75      	ldr	r3, [pc, #468]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x230>)
341859d6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341859da:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341859de:	d021      	beq.n	34185a24 <RCCEx_GetUARTCLKFreq+0xa8>
341859e0:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341859e4:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341859e8:	e055      	b.n	34185a96 <RCCEx_GetUARTCLKFreq+0x11a>
341859ea:	4b71      	ldr	r3, [pc, #452]	@ (34185bb0 <RCCEx_GetUARTCLKFreq+0x234>)
341859ec:	4298      	cmp	r0, r3
341859ee:	d00e      	beq.n	34185a0e <RCCEx_GetUARTCLKFreq+0x92>
341859f0:	d836      	bhi.n	34185a60 <RCCEx_GetUARTCLKFreq+0xe4>
341859f2:	4b70      	ldr	r3, [pc, #448]	@ (34185bb4 <RCCEx_GetUARTCLKFreq+0x238>)
341859f4:	4298      	cmp	r0, r3
341859f6:	d05f      	beq.n	34185ab8 <RCCEx_GetUARTCLKFreq+0x13c>
341859f8:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
341859fc:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
34185a00:	429a      	cmp	r2, r3
34185a02:	d004      	beq.n	34185a0e <RCCEx_GetUARTCLKFreq+0x92>
34185a04:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185a08:	4298      	cmp	r0, r3
34185a0a:	f040 809f 	bne.w	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185a0e:	f7fd f909 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185a12:	4b66      	ldr	r3, [pc, #408]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x230>)
34185a14:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185a16:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185a18:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185a1c:	f003 0307 	and.w	r3, r3, #7
34185a20:	40d0      	lsrs	r0, r2
34185a22:	40d8      	lsrs	r0, r3
34185a24:	bd10      	pop	{r4, pc}
34185a26:	4b64      	ldr	r3, [pc, #400]	@ (34185bb8 <RCCEx_GetUARTCLKFreq+0x23c>)
34185a28:	4298      	cmp	r0, r3
34185a2a:	d00e      	beq.n	34185a4a <RCCEx_GetUARTCLKFreq+0xce>
34185a2c:	d961      	bls.n	34185af2 <RCCEx_GetUARTCLKFreq+0x176>
34185a2e:	4b63      	ldr	r3, [pc, #396]	@ (34185bbc <RCCEx_GetUARTCLKFreq+0x240>)
34185a30:	4298      	cmp	r0, r3
34185a32:	d00a      	beq.n	34185a4a <RCCEx_GetUARTCLKFreq+0xce>
34185a34:	f200 8099 	bhi.w	34185b6a <RCCEx_GetUARTCLKFreq+0x1ee>
34185a38:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185a3c:	4298      	cmp	r0, r3
34185a3e:	d004      	beq.n	34185a4a <RCCEx_GetUARTCLKFreq+0xce>
34185a40:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185a44:	4298      	cmp	r0, r3
34185a46:	f040 8081 	bne.w	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185a4a:	4b58      	ldr	r3, [pc, #352]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x230>)
34185a4c:	6858      	ldr	r0, [r3, #4]
34185a4e:	f010 0008 	ands.w	r0, r0, #8
34185a52:	d0e7      	beq.n	34185a24 <RCCEx_GetUARTCLKFreq+0xa8>
34185a54:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185a56:	485a      	ldr	r0, [pc, #360]	@ (34185bc0 <RCCEx_GetUARTCLKFreq+0x244>)
34185a58:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185a5c:	40d8      	lsrs	r0, r3
34185a5e:	bd10      	pop	{r4, pc}
34185a60:	4b58      	ldr	r3, [pc, #352]	@ (34185bc4 <RCCEx_GetUARTCLKFreq+0x248>)
34185a62:	4298      	cmp	r0, r3
34185a64:	d041      	beq.n	34185aea <RCCEx_GetUARTCLKFreq+0x16e>
34185a66:	d933      	bls.n	34185ad0 <RCCEx_GetUARTCLKFreq+0x154>
34185a68:	4b57      	ldr	r3, [pc, #348]	@ (34185bc8 <RCCEx_GetUARTCLKFreq+0x24c>)
34185a6a:	4298      	cmp	r0, r3
34185a6c:	d009      	beq.n	34185a82 <RCCEx_GetUARTCLKFreq+0x106>
34185a6e:	f200 8085 	bhi.w	34185b7c <RCCEx_GetUARTCLKFreq+0x200>
34185a72:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185a76:	4298      	cmp	r0, r3
34185a78:	d003      	beq.n	34185a82 <RCCEx_GetUARTCLKFreq+0x106>
34185a7a:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185a7e:	4298      	cmp	r0, r3
34185a80:	d164      	bne.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185a82:	4b4a      	ldr	r3, [pc, #296]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x230>)
34185a84:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185a88:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185a8c:	d0ca      	beq.n	34185a24 <RCCEx_GetUARTCLKFreq+0xa8>
34185a8e:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34185a92:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34185a96:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185a9a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185a9e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185aa2:	f100 0401 	add.w	r4, r0, #1
34185aa6:	d076      	beq.n	34185b96 <RCCEx_GetUARTCLKFreq+0x21a>
34185aa8:	d857      	bhi.n	34185b5a <RCCEx_GetUARTCLKFreq+0x1de>
34185aaa:	2b00      	cmp	r3, #0
34185aac:	d050      	beq.n	34185b50 <RCCEx_GetUARTCLKFreq+0x1d4>
34185aae:	f7ff f9f9 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34185ab2:	fbb0 f0f4 	udiv	r0, r0, r4
34185ab6:	bd10      	pop	{r4, pc}
34185ab8:	f7fd f8b4 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185abc:	4b3b      	ldr	r3, [pc, #236]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x230>)
34185abe:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185ac0:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185ac2:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185ac6:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185aca:	40d0      	lsrs	r0, r2
34185acc:	40d8      	lsrs	r0, r3
34185ace:	bd10      	pop	{r4, pc}
34185ad0:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185ad4:	4298      	cmp	r0, r3
34185ad6:	d008      	beq.n	34185aea <RCCEx_GetUARTCLKFreq+0x16e>
34185ad8:	d84c      	bhi.n	34185b74 <RCCEx_GetUARTCLKFreq+0x1f8>
34185ada:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185ade:	4298      	cmp	r0, r3
34185ae0:	d003      	beq.n	34185aea <RCCEx_GetUARTCLKFreq+0x16e>
34185ae2:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185ae6:	4298      	cmp	r0, r3
34185ae8:	d130      	bne.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185aea:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185aee:	f7ff bc07 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185af2:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
34185af6:	3b04      	subs	r3, #4
34185af8:	4298      	cmp	r0, r3
34185afa:	d008      	beq.n	34185b0e <RCCEx_GetUARTCLKFreq+0x192>
34185afc:	d847      	bhi.n	34185b8e <RCCEx_GetUARTCLKFreq+0x212>
34185afe:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185b02:	4298      	cmp	r0, r3
34185b04:	d003      	beq.n	34185b0e <RCCEx_GetUARTCLKFreq+0x192>
34185b06:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185b0a:	4298      	cmp	r0, r3
34185b0c:	d11e      	bne.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b0e:	4b27      	ldr	r3, [pc, #156]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x230>)
34185b10:	6858      	ldr	r0, [r3, #4]
34185b12:	f010 0004 	ands.w	r0, r0, #4
34185b16:	d085      	beq.n	34185a24 <RCCEx_GetUARTCLKFreq+0xa8>
34185b18:	482c      	ldr	r0, [pc, #176]	@ (34185bcc <RCCEx_GetUARTCLKFreq+0x250>)
34185b1a:	bd10      	pop	{r4, pc}
34185b1c:	4b2c      	ldr	r3, [pc, #176]	@ (34185bd0 <RCCEx_GetUARTCLKFreq+0x254>)
34185b1e:	4298      	cmp	r0, r3
34185b20:	d008      	beq.n	34185b34 <RCCEx_GetUARTCLKFreq+0x1b8>
34185b22:	d830      	bhi.n	34185b86 <RCCEx_GetUARTCLKFreq+0x20a>
34185b24:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185b28:	4298      	cmp	r0, r3
34185b2a:	d003      	beq.n	34185b34 <RCCEx_GetUARTCLKFreq+0x1b8>
34185b2c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185b30:	4298      	cmp	r0, r3
34185b32:	d10b      	bne.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b34:	4b1d      	ldr	r3, [pc, #116]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x230>)
34185b36:	6858      	ldr	r0, [r3, #4]
34185b38:	f3c0 0040 	ubfx	r0, r0, #1, #1
34185b3c:	03c0      	lsls	r0, r0, #15
34185b3e:	bd10      	pop	{r4, pc}
34185b40:	4b24      	ldr	r3, [pc, #144]	@ (34185bd4 <RCCEx_GetUARTCLKFreq+0x258>)
34185b42:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185b46:	4298      	cmp	r0, r3
34185b48:	f43f af44 	beq.w	341859d4 <RCCEx_GetUARTCLKFreq+0x58>
34185b4c:	2000      	movs	r0, #0
34185b4e:	bd10      	pop	{r4, pc}
34185b50:	f7ff f8ee 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34185b54:	fbb0 f0f4 	udiv	r0, r0, r4
34185b58:	bd10      	pop	{r4, pc}
34185b5a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185b5e:	d1f5      	bne.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b60:	f7ff fb14 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34185b64:	fbb0 f0f4 	udiv	r0, r0, r4
34185b68:	bd10      	pop	{r4, pc}
34185b6a:	4b1b      	ldr	r3, [pc, #108]	@ (34185bd8 <RCCEx_GetUARTCLKFreq+0x25c>)
34185b6c:	4298      	cmp	r0, r3
34185b6e:	f43f af6c 	beq.w	34185a4a <RCCEx_GetUARTCLKFreq+0xce>
34185b72:	e7eb      	b.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b74:	4b19      	ldr	r3, [pc, #100]	@ (34185bdc <RCCEx_GetUARTCLKFreq+0x260>)
34185b76:	4298      	cmp	r0, r3
34185b78:	d0b7      	beq.n	34185aea <RCCEx_GetUARTCLKFreq+0x16e>
34185b7a:	e7e7      	b.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b7c:	4b18      	ldr	r3, [pc, #96]	@ (34185be0 <RCCEx_GetUARTCLKFreq+0x264>)
34185b7e:	4298      	cmp	r0, r3
34185b80:	f43f af7f 	beq.w	34185a82 <RCCEx_GetUARTCLKFreq+0x106>
34185b84:	e7e2      	b.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b86:	4b17      	ldr	r3, [pc, #92]	@ (34185be4 <RCCEx_GetUARTCLKFreq+0x268>)
34185b88:	4298      	cmp	r0, r3
34185b8a:	d0d3      	beq.n	34185b34 <RCCEx_GetUARTCLKFreq+0x1b8>
34185b8c:	e7de      	b.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b8e:	4b16      	ldr	r3, [pc, #88]	@ (34185be8 <RCCEx_GetUARTCLKFreq+0x26c>)
34185b90:	4298      	cmp	r0, r3
34185b92:	d0bc      	beq.n	34185b0e <RCCEx_GetUARTCLKFreq+0x192>
34185b94:	e7da      	b.n	34185b4c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b96:	f7ff fa3f 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34185b9a:	fbb0 f0f4 	udiv	r0, r0, r4
34185b9e:	bd10      	pop	{r4, pc}
34185ba0:	56028144 	.word	0x56028144
34185ba4:	07021c30 	.word	0x07021c30
34185ba8:	07050034 	.word	0x07050034
34185bac:	56028000 	.word	0x56028000
34185bb0:	07001c30 	.word	0x07001c30
34185bb4:	07000034 	.word	0x07000034
34185bb8:	07060034 	.word	0x07060034
34185bbc:	07061830 	.word	0x07061830
34185bc0:	03d09000 	.word	0x03d09000
34185bc4:	07011c30 	.word	0x07011c30
34185bc8:	07021030 	.word	0x07021030
34185bcc:	003d0900 	.word	0x003d0900
34185bd0:	07041830 	.word	0x07041830
34185bd4:	07031830 	.word	0x07031830
34185bd8:	07061c30 	.word	0x07061c30
34185bdc:	07011830 	.word	0x07011830
34185be0:	07021830 	.word	0x07021830
34185be4:	07041c30 	.word	0x07041c30
34185be8:	07051c30 	.word	0x07051c30

34185bec <RCCEx_GetSPICLKFreq>:
34185bec:	b538      	push	{r3, r4, r5, lr}
34185bee:	2307      	movs	r3, #7
34185bf0:	4ca1      	ldr	r4, [pc, #644]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185bf2:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185bf6:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
34185bfa:	4093      	lsls	r3, r2
34185bfc:	402b      	ands	r3, r5
34185bfe:	499f      	ldr	r1, [pc, #636]	@ (34185e7c <RCCEx_GetSPICLKFreq+0x290>)
34185c00:	40d3      	lsrs	r3, r2
34185c02:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185c06:	4288      	cmp	r0, r1
34185c08:	d060      	beq.n	34185ccc <RCCEx_GetSPICLKFreq+0xe0>
34185c0a:	d81f      	bhi.n	34185c4c <RCCEx_GetSPICLKFreq+0x60>
34185c0c:	4b9c      	ldr	r3, [pc, #624]	@ (34185e80 <RCCEx_GetSPICLKFreq+0x294>)
34185c0e:	4298      	cmp	r0, r3
34185c10:	f000 80a2 	beq.w	34185d58 <RCCEx_GetSPICLKFreq+0x16c>
34185c14:	d97d      	bls.n	34185d12 <RCCEx_GetSPICLKFreq+0x126>
34185c16:	4b9b      	ldr	r3, [pc, #620]	@ (34185e84 <RCCEx_GetSPICLKFreq+0x298>)
34185c18:	4298      	cmp	r0, r3
34185c1a:	f000 80bd 	beq.w	34185d98 <RCCEx_GetSPICLKFreq+0x1ac>
34185c1e:	d860      	bhi.n	34185ce2 <RCCEx_GetSPICLKFreq+0xf6>
34185c20:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34185c24:	4298      	cmp	r0, r3
34185c26:	d00d      	beq.n	34185c44 <RCCEx_GetSPICLKFreq+0x58>
34185c28:	f240 8101 	bls.w	34185e2e <RCCEx_GetSPICLKFreq+0x242>
34185c2c:	4b96      	ldr	r3, [pc, #600]	@ (34185e88 <RCCEx_GetSPICLKFreq+0x29c>)
34185c2e:	4298      	cmp	r0, r3
34185c30:	d008      	beq.n	34185c44 <RCCEx_GetSPICLKFreq+0x58>
34185c32:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185c36:	4298      	cmp	r0, r3
34185c38:	f000 80ae 	beq.w	34185d98 <RCCEx_GetSPICLKFreq+0x1ac>
34185c3c:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185c40:	4298      	cmp	r0, r3
34185c42:	d137      	bne.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185c44:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34185c48:	f7ff bb5a 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185c4c:	4b8f      	ldr	r3, [pc, #572]	@ (34185e8c <RCCEx_GetSPICLKFreq+0x2a0>)
34185c4e:	4298      	cmp	r0, r3
34185c50:	f000 8097 	beq.w	34185d82 <RCCEx_GetSPICLKFreq+0x196>
34185c54:	d81e      	bhi.n	34185c94 <RCCEx_GetSPICLKFreq+0xa8>
34185c56:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
34185c5a:	4298      	cmp	r0, r3
34185c5c:	d036      	beq.n	34185ccc <RCCEx_GetSPICLKFreq+0xe0>
34185c5e:	d92b      	bls.n	34185cb8 <RCCEx_GetSPICLKFreq+0xcc>
34185c60:	4b8b      	ldr	r3, [pc, #556]	@ (34185e90 <RCCEx_GetSPICLKFreq+0x2a4>)
34185c62:	4298      	cmp	r0, r3
34185c64:	d00f      	beq.n	34185c86 <RCCEx_GetSPICLKFreq+0x9a>
34185c66:	f200 80d5 	bhi.w	34185e14 <RCCEx_GetSPICLKFreq+0x228>
34185c6a:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185c6e:	4298      	cmp	r0, r3
34185c70:	d009      	beq.n	34185c86 <RCCEx_GetSPICLKFreq+0x9a>
34185c72:	f200 80fc 	bhi.w	34185e6e <RCCEx_GetSPICLKFreq+0x282>
34185c76:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185c7a:	4298      	cmp	r0, r3
34185c7c:	d003      	beq.n	34185c86 <RCCEx_GetSPICLKFreq+0x9a>
34185c7e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185c82:	4298      	cmp	r0, r3
34185c84:	d116      	bne.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185c86:	4b7c      	ldr	r3, [pc, #496]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185c88:	6858      	ldr	r0, [r3, #4]
34185c8a:	f010 0004 	ands.w	r0, r0, #4
34185c8e:	d000      	beq.n	34185c92 <RCCEx_GetSPICLKFreq+0xa6>
34185c90:	4880      	ldr	r0, [pc, #512]	@ (34185e94 <RCCEx_GetSPICLKFreq+0x2a8>)
34185c92:	bd38      	pop	{r3, r4, r5, pc}
34185c94:	4b80      	ldr	r3, [pc, #512]	@ (34185e98 <RCCEx_GetSPICLKFreq+0x2ac>)
34185c96:	4298      	cmp	r0, r3
34185c98:	d034      	beq.n	34185d04 <RCCEx_GetSPICLKFreq+0x118>
34185c9a:	d830      	bhi.n	34185cfe <RCCEx_GetSPICLKFreq+0x112>
34185c9c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185ca0:	4298      	cmp	r0, r3
34185ca2:	f000 80ac 	beq.w	34185dfe <RCCEx_GetSPICLKFreq+0x212>
34185ca6:	d962      	bls.n	34185d6e <RCCEx_GetSPICLKFreq+0x182>
34185ca8:	4b7c      	ldr	r3, [pc, #496]	@ (34185e9c <RCCEx_GetSPICLKFreq+0x2b0>)
34185caa:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185cae:	4298      	cmp	r0, r3
34185cb0:	f000 80a5 	beq.w	34185dfe <RCCEx_GetSPICLKFreq+0x212>
34185cb4:	2000      	movs	r0, #0
34185cb6:	bd38      	pop	{r3, r4, r5, pc}
34185cb8:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185cbc:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185cc0:	429a      	cmp	r2, r3
34185cc2:	d03f      	beq.n	34185d44 <RCCEx_GetSPICLKFreq+0x158>
34185cc4:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185cc8:	4298      	cmp	r0, r3
34185cca:	d1f3      	bne.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185ccc:	4b6a      	ldr	r3, [pc, #424]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185cce:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185cd2:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185cd6:	d0dc      	beq.n	34185c92 <RCCEx_GetSPICLKFreq+0xa6>
34185cd8:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34185cdc:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34185ce0:	e065      	b.n	34185dae <RCCEx_GetSPICLKFreq+0x1c2>
34185ce2:	4b6f      	ldr	r3, [pc, #444]	@ (34185ea0 <RCCEx_GetSPICLKFreq+0x2b4>)
34185ce4:	4298      	cmp	r0, r3
34185ce6:	d0f1      	beq.n	34185ccc <RCCEx_GetSPICLKFreq+0xe0>
34185ce8:	f200 808b 	bhi.w	34185e02 <RCCEx_GetSPICLKFreq+0x216>
34185cec:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185cf0:	4298      	cmp	r0, r3
34185cf2:	d051      	beq.n	34185d98 <RCCEx_GetSPICLKFreq+0x1ac>
34185cf4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185cf8:	4298      	cmp	r0, r3
34185cfa:	d0e7      	beq.n	34185ccc <RCCEx_GetSPICLKFreq+0xe0>
34185cfc:	e7da      	b.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185cfe:	4b69      	ldr	r3, [pc, #420]	@ (34185ea4 <RCCEx_GetSPICLKFreq+0x2b8>)
34185d00:	4298      	cmp	r0, r3
34185d02:	d177      	bne.n	34185df4 <RCCEx_GetSPICLKFreq+0x208>
34185d04:	4b5c      	ldr	r3, [pc, #368]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185d06:	6858      	ldr	r0, [r3, #4]
34185d08:	f010 0010 	ands.w	r0, r0, #16
34185d0c:	d0c1      	beq.n	34185c92 <RCCEx_GetSPICLKFreq+0xa6>
34185d0e:	4866      	ldr	r0, [pc, #408]	@ (34185ea8 <RCCEx_GetSPICLKFreq+0x2bc>)
34185d10:	bd38      	pop	{r3, r4, r5, pc}
34185d12:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185d16:	4298      	cmp	r0, r3
34185d18:	d008      	beq.n	34185d2c <RCCEx_GetSPICLKFreq+0x140>
34185d1a:	d859      	bhi.n	34185dd0 <RCCEx_GetSPICLKFreq+0x1e4>
34185d1c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185d20:	4298      	cmp	r0, r3
34185d22:	d05b      	beq.n	34185ddc <RCCEx_GetSPICLKFreq+0x1f0>
34185d24:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185d28:	4298      	cmp	r0, r3
34185d2a:	d1c3      	bne.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185d2c:	f7fc ff7a 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185d30:	4b51      	ldr	r3, [pc, #324]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185d32:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185d34:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185d36:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185d3a:	f003 0307 	and.w	r3, r3, #7
34185d3e:	40d0      	lsrs	r0, r2
34185d40:	40d8      	lsrs	r0, r3
34185d42:	bd38      	pop	{r3, r4, r5, pc}
34185d44:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34185d48:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185d4c:	d0a1      	beq.n	34185c92 <RCCEx_GetSPICLKFreq+0xa6>
34185d4e:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
34185d52:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
34185d56:	e02a      	b.n	34185dae <RCCEx_GetSPICLKFreq+0x1c2>
34185d58:	f7fc ff64 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185d5c:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34185d5e:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34185d60:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185d64:	40d0      	lsrs	r0, r2
34185d66:	f3c3 3302 	ubfx	r3, r3, #12, #3
34185d6a:	40d8      	lsrs	r0, r3
34185d6c:	bd38      	pop	{r3, r4, r5, pc}
34185d6e:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34185d72:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185d76:	429a      	cmp	r2, r3
34185d78:	d003      	beq.n	34185d82 <RCCEx_GetSPICLKFreq+0x196>
34185d7a:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185d7e:	4298      	cmp	r0, r3
34185d80:	d198      	bne.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185d82:	4b3d      	ldr	r3, [pc, #244]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185d84:	6858      	ldr	r0, [r3, #4]
34185d86:	f010 0008 	ands.w	r0, r0, #8
34185d8a:	d082      	beq.n	34185c92 <RCCEx_GetSPICLKFreq+0xa6>
34185d8c:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185d8e:	4847      	ldr	r0, [pc, #284]	@ (34185eac <RCCEx_GetSPICLKFreq+0x2c0>)
34185d90:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185d94:	40d8      	lsrs	r0, r3
34185d96:	bd38      	pop	{r3, r4, r5, pc}
34185d98:	4b37      	ldr	r3, [pc, #220]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185d9a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185d9e:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185da2:	f43f af76 	beq.w	34185c92 <RCCEx_GetSPICLKFreq+0xa6>
34185da6:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185daa:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185dae:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185db2:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185db6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185dba:	f100 0401 	add.w	r4, r0, #1
34185dbe:	d04c      	beq.n	34185e5a <RCCEx_GetSPICLKFreq+0x26e>
34185dc0:	d842      	bhi.n	34185e48 <RCCEx_GetSPICLKFreq+0x25c>
34185dc2:	2b00      	cmp	r3, #0
34185dc4:	d04e      	beq.n	34185e64 <RCCEx_GetSPICLKFreq+0x278>
34185dc6:	f7ff f86d 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34185dca:	fbb0 f0f4 	udiv	r0, r0, r4
34185dce:	bd38      	pop	{r3, r4, r5, pc}
34185dd0:	4b37      	ldr	r3, [pc, #220]	@ (34185eb0 <RCCEx_GetSPICLKFreq+0x2c4>)
34185dd2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185dd6:	4298      	cmp	r0, r3
34185dd8:	f47f af6c 	bne.w	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185ddc:	f7fc ff22 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185de0:	4b25      	ldr	r3, [pc, #148]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x28c>)
34185de2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185de4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185de6:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185dea:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185dee:	40d0      	lsrs	r0, r2
34185df0:	40d8      	lsrs	r0, r3
34185df2:	bd38      	pop	{r3, r4, r5, pc}
34185df4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185df8:	4298      	cmp	r0, r3
34185dfa:	f47f af5b 	bne.w	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185dfe:	482d      	ldr	r0, [pc, #180]	@ (34185eb4 <RCCEx_GetSPICLKFreq+0x2c8>)
34185e00:	bd38      	pop	{r3, r4, r5, pc}
34185e02:	4b2d      	ldr	r3, [pc, #180]	@ (34185eb8 <RCCEx_GetSPICLKFreq+0x2cc>)
34185e04:	4298      	cmp	r0, r3
34185e06:	d0c7      	beq.n	34185d98 <RCCEx_GetSPICLKFreq+0x1ac>
34185e08:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185e0c:	4298      	cmp	r0, r3
34185e0e:	f43f af5d 	beq.w	34185ccc <RCCEx_GetSPICLKFreq+0xe0>
34185e12:	e74f      	b.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185e14:	4b29      	ldr	r3, [pc, #164]	@ (34185ebc <RCCEx_GetSPICLKFreq+0x2d0>)
34185e16:	4298      	cmp	r0, r3
34185e18:	d0b3      	beq.n	34185d82 <RCCEx_GetSPICLKFreq+0x196>
34185e1a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e1e:	4298      	cmp	r0, r3
34185e20:	d0af      	beq.n	34185d82 <RCCEx_GetSPICLKFreq+0x196>
34185e22:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185e26:	4298      	cmp	r0, r3
34185e28:	f43f af2d 	beq.w	34185c86 <RCCEx_GetSPICLKFreq+0x9a>
34185e2c:	e742      	b.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185e2e:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185e32:	4298      	cmp	r0, r3
34185e34:	f43f af06 	beq.w	34185c44 <RCCEx_GetSPICLKFreq+0x58>
34185e38:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185e3c:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
34185e40:	4298      	cmp	r0, r3
34185e42:	f47f af37 	bne.w	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185e46:	e6fd      	b.n	34185c44 <RCCEx_GetSPICLKFreq+0x58>
34185e48:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185e4c:	f47f af32 	bne.w	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185e50:	f7ff f99c 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34185e54:	fbb0 f0f4 	udiv	r0, r0, r4
34185e58:	bd38      	pop	{r3, r4, r5, pc}
34185e5a:	f7ff f8dd 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34185e5e:	fbb0 f0f4 	udiv	r0, r0, r4
34185e62:	bd38      	pop	{r3, r4, r5, pc}
34185e64:	f7fe ff64 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34185e68:	fbb0 f0f4 	udiv	r0, r0, r4
34185e6c:	bd38      	pop	{r3, r4, r5, pc}
34185e6e:	4b14      	ldr	r3, [pc, #80]	@ (34185ec0 <RCCEx_GetSPICLKFreq+0x2d4>)
34185e70:	4298      	cmp	r0, r3
34185e72:	f43f af08 	beq.w	34185c86 <RCCEx_GetSPICLKFreq+0x9a>
34185e76:	e71d      	b.n	34185cb4 <RCCEx_GetSPICLKFreq+0xc8>
34185e78:	56028000 	.word	0x56028000
34185e7c:	07030820 	.word	0x07030820
34185e80:	07001820 	.word	0x07001820
34185e84:	07020820 	.word	0x07020820
34185e88:	07011820 	.word	0x07011820
34185e8c:	07050c20 	.word	0x07050c20
34185e90:	07041420 	.word	0x07041420
34185e94:	003d0900 	.word	0x003d0900
34185e98:	07061020 	.word	0x07061020
34185e9c:	07060820 	.word	0x07060820
34185ea0:	07021420 	.word	0x07021420
34185ea4:	07061420 	.word	0x07061420
34185ea8:	02dc6c00 	.word	0x02dc6c00
34185eac:	03d09000 	.word	0x03d09000
34185eb0:	07001020 	.word	0x07001020
34185eb4:	00bb8000 	.word	0x00bb8000
34185eb8:	07021820 	.word	0x07021820
34185ebc:	07050420 	.word	0x07050420
34185ec0:	07041020 	.word	0x07041020

34185ec4 <RCCEx_GetSAICLKFreq>:
34185ec4:	2307      	movs	r3, #7
34185ec6:	4a55      	ldr	r2, [pc, #340]	@ (3418601c <RCCEx_GetSAICLKFreq+0x158>)
34185ec8:	b510      	push	{r4, lr}
34185eca:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
34185ece:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185ed2:	4093      	lsls	r3, r2
34185ed4:	4023      	ands	r3, r4
34185ed6:	4952      	ldr	r1, [pc, #328]	@ (34186020 <RCCEx_GetSAICLKFreq+0x15c>)
34185ed8:	40d3      	lsrs	r3, r2
34185eda:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185ede:	4288      	cmp	r0, r1
34185ee0:	d03a      	beq.n	34185f58 <RCCEx_GetSAICLKFreq+0x94>
34185ee2:	d81c      	bhi.n	34185f1e <RCCEx_GetSAICLKFreq+0x5a>
34185ee4:	4b4f      	ldr	r3, [pc, #316]	@ (34186024 <RCCEx_GetSAICLKFreq+0x160>)
34185ee6:	4298      	cmp	r0, r3
34185ee8:	d04f      	beq.n	34185f8a <RCCEx_GetSAICLKFreq+0xc6>
34185eea:	d843      	bhi.n	34185f74 <RCCEx_GetSAICLKFreq+0xb0>
34185eec:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185ef0:	4298      	cmp	r0, r3
34185ef2:	d03b      	beq.n	34185f6c <RCCEx_GetSAICLKFreq+0xa8>
34185ef4:	d837      	bhi.n	34185f66 <RCCEx_GetSAICLKFreq+0xa2>
34185ef6:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185efa:	4298      	cmp	r0, r3
34185efc:	d003      	beq.n	34185f06 <RCCEx_GetSAICLKFreq+0x42>
34185efe:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f02:	4298      	cmp	r0, r3
34185f04:	d15b      	bne.n	34185fbe <RCCEx_GetSAICLKFreq+0xfa>
34185f06:	f7fc fe8d 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34185f0a:	4b44      	ldr	r3, [pc, #272]	@ (3418601c <RCCEx_GetSAICLKFreq+0x158>)
34185f0c:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185f0e:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185f10:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185f14:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185f18:	40d0      	lsrs	r0, r2
34185f1a:	40d8      	lsrs	r0, r3
34185f1c:	bd10      	pop	{r4, pc}
34185f1e:	4b42      	ldr	r3, [pc, #264]	@ (34186028 <RCCEx_GetSAICLKFreq+0x164>)
34185f20:	4298      	cmp	r0, r3
34185f22:	d00b      	beq.n	34185f3c <RCCEx_GetSAICLKFreq+0x78>
34185f24:	d90c      	bls.n	34185f40 <RCCEx_GetSAICLKFreq+0x7c>
34185f26:	4b41      	ldr	r3, [pc, #260]	@ (3418602c <RCCEx_GetSAICLKFreq+0x168>)
34185f28:	4298      	cmp	r0, r3
34185f2a:	d055      	beq.n	34185fd8 <RCCEx_GetSAICLKFreq+0x114>
34185f2c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f30:	4298      	cmp	r0, r3
34185f32:	d051      	beq.n	34185fd8 <RCCEx_GetSAICLKFreq+0x114>
34185f34:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f38:	4298      	cmp	r0, r3
34185f3a:	d140      	bne.n	34185fbe <RCCEx_GetSAICLKFreq+0xfa>
34185f3c:	483c      	ldr	r0, [pc, #240]	@ (34186030 <RCCEx_GetSAICLKFreq+0x16c>)
34185f3e:	bd10      	pop	{r4, pc}
34185f40:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f44:	4298      	cmp	r0, r3
34185f46:	d04b      	beq.n	34185fe0 <RCCEx_GetSAICLKFreq+0x11c>
34185f48:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f4c:	4298      	cmp	r0, r3
34185f4e:	d047      	beq.n	34185fe0 <RCCEx_GetSAICLKFreq+0x11c>
34185f50:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f54:	4298      	cmp	r0, r3
34185f56:	d132      	bne.n	34185fbe <RCCEx_GetSAICLKFreq+0xfa>
34185f58:	4b30      	ldr	r3, [pc, #192]	@ (3418601c <RCCEx_GetSAICLKFreq+0x158>)
34185f5a:	6858      	ldr	r0, [r3, #4]
34185f5c:	f010 0004 	ands.w	r0, r0, #4
34185f60:	d0dc      	beq.n	34185f1c <RCCEx_GetSAICLKFreq+0x58>
34185f62:	4834      	ldr	r0, [pc, #208]	@ (34186034 <RCCEx_GetSAICLKFreq+0x170>)
34185f64:	bd10      	pop	{r4, pc}
34185f66:	4b34      	ldr	r3, [pc, #208]	@ (34186038 <RCCEx_GetSAICLKFreq+0x174>)
34185f68:	4298      	cmp	r0, r3
34185f6a:	d128      	bne.n	34185fbe <RCCEx_GetSAICLKFreq+0xfa>
34185f6c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185f70:	f7ff b9c6 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185f74:	4b31      	ldr	r3, [pc, #196]	@ (3418603c <RCCEx_GetSAICLKFreq+0x178>)
34185f76:	4298      	cmp	r0, r3
34185f78:	d023      	beq.n	34185fc2 <RCCEx_GetSAICLKFreq+0xfe>
34185f7a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f7e:	4298      	cmp	r0, r3
34185f80:	d01f      	beq.n	34185fc2 <RCCEx_GetSAICLKFreq+0xfe>
34185f82:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f86:	4298      	cmp	r0, r3
34185f88:	d119      	bne.n	34185fbe <RCCEx_GetSAICLKFreq+0xfa>
34185f8a:	4b24      	ldr	r3, [pc, #144]	@ (3418601c <RCCEx_GetSAICLKFreq+0x158>)
34185f8c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185f90:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185f94:	d0c2      	beq.n	34185f1c <RCCEx_GetSAICLKFreq+0x58>
34185f96:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185f9a:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185f9e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185fa2:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185fa6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185faa:	f100 0401 	add.w	r4, r0, #1
34185fae:	d02f      	beq.n	34186010 <RCCEx_GetSAICLKFreq+0x14c>
34185fb0:	d826      	bhi.n	34186000 <RCCEx_GetSAICLKFreq+0x13c>
34185fb2:	b303      	cbz	r3, 34185ff6 <RCCEx_GetSAICLKFreq+0x132>
34185fb4:	f7fe ff76 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34185fb8:	fbb0 f0f4 	udiv	r0, r0, r4
34185fbc:	bd10      	pop	{r4, pc}
34185fbe:	2000      	movs	r0, #0
34185fc0:	bd10      	pop	{r4, pc}
34185fc2:	4b16      	ldr	r3, [pc, #88]	@ (3418601c <RCCEx_GetSAICLKFreq+0x158>)
34185fc4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185fc8:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185fcc:	d0a6      	beq.n	34185f1c <RCCEx_GetSAICLKFreq+0x58>
34185fce:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185fd2:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185fd6:	e7e2      	b.n	34185f9e <RCCEx_GetSAICLKFreq+0xda>
34185fd8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185fdc:	f7ff ba20 	b.w	34185420 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34185fe0:	4b0e      	ldr	r3, [pc, #56]	@ (3418601c <RCCEx_GetSAICLKFreq+0x158>)
34185fe2:	6858      	ldr	r0, [r3, #4]
34185fe4:	f010 0008 	ands.w	r0, r0, #8
34185fe8:	d098      	beq.n	34185f1c <RCCEx_GetSAICLKFreq+0x58>
34185fea:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185fec:	4814      	ldr	r0, [pc, #80]	@ (34186040 <RCCEx_GetSAICLKFreq+0x17c>)
34185fee:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185ff2:	40d8      	lsrs	r0, r3
34185ff4:	bd10      	pop	{r4, pc}
34185ff6:	f7fe fe9b 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34185ffa:	fbb0 f0f4 	udiv	r0, r0, r4
34185ffe:	bd10      	pop	{r4, pc}
34186000:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186004:	d1db      	bne.n	34185fbe <RCCEx_GetSAICLKFreq+0xfa>
34186006:	f7ff f8c1 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
3418600a:	fbb0 f0f4 	udiv	r0, r0, r4
3418600e:	bd10      	pop	{r4, pc}
34186010:	f7ff f802 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34186014:	fbb0 f0f4 	udiv	r0, r0, r4
34186018:	bd10      	pop	{r4, pc}
3418601a:	bf00      	nop
3418601c:	56028000 	.word	0x56028000
34186020:	07041418 	.word	0x07041418
34186024:	07021418 	.word	0x07021418
34186028:	07061418 	.word	0x07061418
3418602c:	07071418 	.word	0x07071418
34186030:	00bb8000 	.word	0x00bb8000
34186034:	003d0900 	.word	0x003d0900
34186038:	07011818 	.word	0x07011818
3418603c:	07031418 	.word	0x07031418
34186040:	03d09000 	.word	0x03d09000

34186044 <RCCEx_GetI3CCLKFreq>:
34186044:	b538      	push	{r3, r4, r5, lr}
34186046:	2307      	movs	r3, #7
34186048:	4a46      	ldr	r2, [pc, #280]	@ (34186164 <RCCEx_GetI3CCLKFreq+0x120>)
3418604a:	f3c0 2104 	ubfx	r1, r0, #8, #5
3418604e:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
34186052:	408b      	lsls	r3, r1
34186054:	402b      	ands	r3, r5
34186056:	4c44      	ldr	r4, [pc, #272]	@ (34186168 <RCCEx_GetI3CCLKFreq+0x124>)
34186058:	40cb      	lsrs	r3, r1
3418605a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418605e:	42a0      	cmp	r0, r4
34186060:	d062      	beq.n	34186128 <RCCEx_GetI3CCLKFreq+0xe4>
34186062:	d81b      	bhi.n	3418609c <RCCEx_GetI3CCLKFreq+0x58>
34186064:	4b41      	ldr	r3, [pc, #260]	@ (3418616c <RCCEx_GetI3CCLKFreq+0x128>)
34186066:	4298      	cmp	r0, r3
34186068:	d05a      	beq.n	34186120 <RCCEx_GetI3CCLKFreq+0xdc>
3418606a:	d831      	bhi.n	341860d0 <RCCEx_GetI3CCLKFreq+0x8c>
3418606c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186070:	4298      	cmp	r0, r3
34186072:	d007      	beq.n	34186084 <RCCEx_GetI3CCLKFreq+0x40>
34186074:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34186078:	4298      	cmp	r0, r3
3418607a:	d051      	beq.n	34186120 <RCCEx_GetI3CCLKFreq+0xdc>
3418607c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186080:	4298      	cmp	r0, r3
34186082:	d114      	bne.n	341860ae <RCCEx_GetI3CCLKFreq+0x6a>
34186084:	f7fc fdce 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186088:	4b36      	ldr	r3, [pc, #216]	@ (34186164 <RCCEx_GetI3CCLKFreq+0x120>)
3418608a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418608c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418608e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186092:	f003 0307 	and.w	r3, r3, #7
34186096:	40d0      	lsrs	r0, r2
34186098:	40d8      	lsrs	r0, r3
3418609a:	bd38      	pop	{r3, r4, r5, pc}
3418609c:	4b34      	ldr	r3, [pc, #208]	@ (34186170 <RCCEx_GetI3CCLKFreq+0x12c>)
3418609e:	4298      	cmp	r0, r3
341860a0:	d00f      	beq.n	341860c2 <RCCEx_GetI3CCLKFreq+0x7e>
341860a2:	d906      	bls.n	341860b2 <RCCEx_GetI3CCLKFreq+0x6e>
341860a4:	4b33      	ldr	r3, [pc, #204]	@ (34186174 <RCCEx_GetI3CCLKFreq+0x130>)
341860a6:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341860aa:	4298      	cmp	r0, r3
341860ac:	d02e      	beq.n	3418610c <RCCEx_GetI3CCLKFreq+0xc8>
341860ae:	2000      	movs	r0, #0
341860b0:	bd38      	pop	{r3, r4, r5, pc}
341860b2:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341860b6:	4298      	cmp	r0, r3
341860b8:	d036      	beq.n	34186128 <RCCEx_GetI3CCLKFreq+0xe4>
341860ba:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
341860be:	4298      	cmp	r0, r3
341860c0:	d1f5      	bne.n	341860ae <RCCEx_GetI3CCLKFreq+0x6a>
341860c2:	4b28      	ldr	r3, [pc, #160]	@ (34186164 <RCCEx_GetI3CCLKFreq+0x120>)
341860c4:	6858      	ldr	r0, [r3, #4]
341860c6:	f010 0004 	ands.w	r0, r0, #4
341860ca:	bf18      	it	ne
341860cc:	482a      	ldrne	r0, [pc, #168]	@ (34186178 <RCCEx_GetI3CCLKFreq+0x134>)
341860ce:	bd38      	pop	{r3, r4, r5, pc}
341860d0:	4b2a      	ldr	r3, [pc, #168]	@ (3418617c <RCCEx_GetI3CCLKFreq+0x138>)
341860d2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341860d6:	4298      	cmp	r0, r3
341860d8:	d1e9      	bne.n	341860ae <RCCEx_GetI3CCLKFreq+0x6a>
341860da:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
341860de:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
341860e2:	d0da      	beq.n	3418609a <RCCEx_GetI3CCLKFreq+0x56>
341860e4:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
341860e8:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
341860ec:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341860f0:	f3c0 4007 	ubfx	r0, r0, #16, #8
341860f4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341860f8:	f100 0401 	add.w	r4, r0, #1
341860fc:	d02c      	beq.n	34186158 <RCCEx_GetI3CCLKFreq+0x114>
341860fe:	d823      	bhi.n	34186148 <RCCEx_GetI3CCLKFreq+0x104>
34186100:	b1eb      	cbz	r3, 3418613e <RCCEx_GetI3CCLKFreq+0xfa>
34186102:	f7fe fecf 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34186106:	fbb0 f0f4 	udiv	r0, r0, r4
3418610a:	bd38      	pop	{r3, r4, r5, pc}
3418610c:	6850      	ldr	r0, [r2, #4]
3418610e:	f010 0008 	ands.w	r0, r0, #8
34186112:	d0c2      	beq.n	3418609a <RCCEx_GetI3CCLKFreq+0x56>
34186114:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186116:	481a      	ldr	r0, [pc, #104]	@ (34186180 <RCCEx_GetI3CCLKFreq+0x13c>)
34186118:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418611c:	40d8      	lsrs	r0, r3
3418611e:	bd38      	pop	{r3, r4, r5, pc}
34186120:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186124:	f7ff b8ec 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186128:	4b0e      	ldr	r3, [pc, #56]	@ (34186164 <RCCEx_GetI3CCLKFreq+0x120>)
3418612a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418612e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186132:	d0b2      	beq.n	3418609a <RCCEx_GetI3CCLKFreq+0x56>
34186134:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186138:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
3418613c:	e7d6      	b.n	341860ec <RCCEx_GetI3CCLKFreq+0xa8>
3418613e:	f7fe fdf7 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34186142:	fbb0 f0f4 	udiv	r0, r0, r4
34186146:	bd38      	pop	{r3, r4, r5, pc}
34186148:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418614c:	d1af      	bne.n	341860ae <RCCEx_GetI3CCLKFreq+0x6a>
3418614e:	f7ff f81d 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34186152:	fbb0 f0f4 	udiv	r0, r0, r4
34186156:	bd38      	pop	{r3, r4, r5, pc}
34186158:	f7fe ff5e 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
3418615c:	fbb0 f0f4 	udiv	r0, r0, r4
34186160:	bd38      	pop	{r3, r4, r5, pc}
34186162:	bf00      	nop
34186164:	56028000 	.word	0x56028000
34186168:	0703100c 	.word	0x0703100c
3418616c:	0701140c 	.word	0x0701140c
34186170:	0704140c 	.word	0x0704140c
34186174:	0705100c 	.word	0x0705100c
34186178:	003d0900 	.word	0x003d0900
3418617c:	0702100c 	.word	0x0702100c
34186180:	03d09000 	.word	0x03d09000

34186184 <RCCEx_GetSDMMCCLKFreq>:
34186184:	b538      	push	{r3, r4, r5, lr}
34186186:	2303      	movs	r3, #3
34186188:	4c33      	ldr	r4, [pc, #204]	@ (34186258 <RCCEx_GetSDMMCCLKFreq+0xd4>)
3418618a:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418618e:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
34186192:	4093      	lsls	r3, r2
34186194:	402b      	ands	r3, r5
34186196:	4931      	ldr	r1, [pc, #196]	@ (3418625c <RCCEx_GetSDMMCCLKFreq+0xd8>)
34186198:	40d3      	lsrs	r3, r2
3418619a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418619e:	4288      	cmp	r0, r1
341861a0:	d015      	beq.n	341861ce <RCCEx_GetSDMMCCLKFreq+0x4a>
341861a2:	d80b      	bhi.n	341861bc <RCCEx_GetSDMMCCLKFreq+0x38>
341861a4:	4b2e      	ldr	r3, [pc, #184]	@ (34186260 <RCCEx_GetSDMMCCLKFreq+0xdc>)
341861a6:	4298      	cmp	r0, r3
341861a8:	d026      	beq.n	341861f8 <RCCEx_GetSDMMCCLKFreq+0x74>
341861aa:	d822      	bhi.n	341861f2 <RCCEx_GetSDMMCCLKFreq+0x6e>
341861ac:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341861b0:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341861b4:	4298      	cmp	r0, r3
341861b6:	d015      	beq.n	341861e4 <RCCEx_GetSDMMCCLKFreq+0x60>
341861b8:	2000      	movs	r0, #0
341861ba:	bd38      	pop	{r3, r4, r5, pc}
341861bc:	4b29      	ldr	r3, [pc, #164]	@ (34186264 <RCCEx_GetSDMMCCLKFreq+0xe0>)
341861be:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341861c2:	429a      	cmp	r2, r3
341861c4:	d01c      	beq.n	34186200 <RCCEx_GetSDMMCCLKFreq+0x7c>
341861c6:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
341861ca:	4298      	cmp	r0, r3
341861cc:	d1f4      	bne.n	341861b8 <RCCEx_GetSDMMCCLKFreq+0x34>
341861ce:	4b22      	ldr	r3, [pc, #136]	@ (34186258 <RCCEx_GetSDMMCCLKFreq+0xd4>)
341861d0:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341861d4:	f010 0008 	ands.w	r0, r0, #8
341861d8:	d0ef      	beq.n	341861ba <RCCEx_GetSDMMCCLKFreq+0x36>
341861da:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
341861de:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
341861e2:	e016      	b.n	34186212 <RCCEx_GetSDMMCCLKFreq+0x8e>
341861e4:	f7fc fd1e 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
341861e8:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341861ea:	f3c3 5302 	ubfx	r3, r3, #20, #3
341861ee:	40d8      	lsrs	r0, r3
341861f0:	bd38      	pop	{r3, r4, r5, pc}
341861f2:	4b1d      	ldr	r3, [pc, #116]	@ (34186268 <RCCEx_GetSDMMCCLKFreq+0xe4>)
341861f4:	4298      	cmp	r0, r3
341861f6:	d1df      	bne.n	341861b8 <RCCEx_GetSDMMCCLKFreq+0x34>
341861f8:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341861fc:	f7ff b880 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186200:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186204:	f010 0010 	ands.w	r0, r0, #16
34186208:	d0d7      	beq.n	341861ba <RCCEx_GetSDMMCCLKFreq+0x36>
3418620a:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
3418620e:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
34186212:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186216:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418621a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418621e:	f100 0401 	add.w	r4, r0, #1
34186222:	d013      	beq.n	3418624c <RCCEx_GetSDMMCCLKFreq+0xc8>
34186224:	d805      	bhi.n	34186232 <RCCEx_GetSDMMCCLKFreq+0xae>
34186226:	b163      	cbz	r3, 34186242 <RCCEx_GetSDMMCCLKFreq+0xbe>
34186228:	f7fe fe3c 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
3418622c:	fbb0 f0f4 	udiv	r0, r0, r4
34186230:	bd38      	pop	{r3, r4, r5, pc}
34186232:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186236:	d1bf      	bne.n	341861b8 <RCCEx_GetSDMMCCLKFreq+0x34>
34186238:	f7fe ffa8 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
3418623c:	fbb0 f0f4 	udiv	r0, r0, r4
34186240:	bd38      	pop	{r3, r4, r5, pc}
34186242:	f7fe fd75 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34186246:	fbb0 f0f4 	udiv	r0, r0, r4
3418624a:	bd38      	pop	{r3, r4, r5, pc}
3418624c:	f7fe fee4 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34186250:	fbb0 f0f4 	udiv	r0, r0, r4
34186254:	bd38      	pop	{r3, r4, r5, pc}
34186256:	bf00      	nop
34186258:	56028000 	.word	0x56028000
3418625c:	0302001c 	.word	0x0302001c
34186260:	0301001c 	.word	0x0301001c
34186264:	0303001c 	.word	0x0303001c
34186268:	0301041c 	.word	0x0301041c

3418626c <RCCEx_GetI2CCLKFreq>:
3418626c:	2307      	movs	r3, #7
3418626e:	4a5f      	ldr	r2, [pc, #380]	@ (341863ec <RCCEx_GetI2CCLKFreq+0x180>)
34186270:	b510      	push	{r4, lr}
34186272:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
34186276:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418627a:	4093      	lsls	r3, r2
3418627c:	4023      	ands	r3, r4
3418627e:	495c      	ldr	r1, [pc, #368]	@ (341863f0 <RCCEx_GetI2CCLKFreq+0x184>)
34186280:	40d3      	lsrs	r3, r2
34186282:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186286:	4288      	cmp	r0, r1
34186288:	d026      	beq.n	341862d8 <RCCEx_GetI2CCLKFreq+0x6c>
3418628a:	d814      	bhi.n	341862b6 <RCCEx_GetI2CCLKFreq+0x4a>
3418628c:	4b59      	ldr	r3, [pc, #356]	@ (341863f4 <RCCEx_GetI2CCLKFreq+0x188>)
3418628e:	4298      	cmp	r0, r3
34186290:	d06f      	beq.n	34186372 <RCCEx_GetI2CCLKFreq+0x106>
34186292:	d843      	bhi.n	3418631c <RCCEx_GetI2CCLKFreq+0xb0>
34186294:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186298:	4298      	cmp	r0, r3
3418629a:	d07a      	beq.n	34186392 <RCCEx_GetI2CCLKFreq+0x126>
3418629c:	d864      	bhi.n	34186368 <RCCEx_GetI2CCLKFreq+0xfc>
3418629e:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341862a2:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341862a6:	429a      	cmp	r2, r3
341862a8:	d073      	beq.n	34186392 <RCCEx_GetI2CCLKFreq+0x126>
341862aa:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
341862ae:	4298      	cmp	r0, r3
341862b0:	d06f      	beq.n	34186392 <RCCEx_GetI2CCLKFreq+0x126>
341862b2:	2000      	movs	r0, #0
341862b4:	bd10      	pop	{r4, pc}
341862b6:	4b50      	ldr	r3, [pc, #320]	@ (341863f8 <RCCEx_GetI2CCLKFreq+0x18c>)
341862b8:	4298      	cmp	r0, r3
341862ba:	d063      	beq.n	34186384 <RCCEx_GetI2CCLKFreq+0x118>
341862bc:	d817      	bhi.n	341862ee <RCCEx_GetI2CCLKFreq+0x82>
341862be:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
341862c2:	4298      	cmp	r0, r3
341862c4:	d008      	beq.n	341862d8 <RCCEx_GetI2CCLKFreq+0x6c>
341862c6:	d858      	bhi.n	3418637a <RCCEx_GetI2CCLKFreq+0x10e>
341862c8:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341862cc:	4298      	cmp	r0, r3
341862ce:	d003      	beq.n	341862d8 <RCCEx_GetI2CCLKFreq+0x6c>
341862d0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341862d4:	4298      	cmp	r0, r3
341862d6:	d1ec      	bne.n	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
341862d8:	4b44      	ldr	r3, [pc, #272]	@ (341863ec <RCCEx_GetI2CCLKFreq+0x180>)
341862da:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341862de:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
341862e2:	d0e7      	beq.n	341862b4 <RCCEx_GetI2CCLKFreq+0x48>
341862e4:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
341862e8:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
341862ec:	e02c      	b.n	34186348 <RCCEx_GetI2CCLKFreq+0xdc>
341862ee:	4b43      	ldr	r3, [pc, #268]	@ (341863fc <RCCEx_GetI2CCLKFreq+0x190>)
341862f0:	4298      	cmp	r0, r3
341862f2:	d008      	beq.n	34186306 <RCCEx_GetI2CCLKFreq+0x9a>
341862f4:	d859      	bhi.n	341863aa <RCCEx_GetI2CCLKFreq+0x13e>
341862f6:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
341862fa:	4298      	cmp	r0, r3
341862fc:	d042      	beq.n	34186384 <RCCEx_GetI2CCLKFreq+0x118>
341862fe:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186302:	4298      	cmp	r0, r3
34186304:	d1d5      	bne.n	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
34186306:	4b39      	ldr	r3, [pc, #228]	@ (341863ec <RCCEx_GetI2CCLKFreq+0x180>)
34186308:	6858      	ldr	r0, [r3, #4]
3418630a:	f010 0008 	ands.w	r0, r0, #8
3418630e:	d0d1      	beq.n	341862b4 <RCCEx_GetI2CCLKFreq+0x48>
34186310:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186312:	483b      	ldr	r0, [pc, #236]	@ (34186400 <RCCEx_GetI2CCLKFreq+0x194>)
34186314:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186318:	40d8      	lsrs	r0, r3
3418631a:	bd10      	pop	{r4, pc}
3418631c:	4b39      	ldr	r3, [pc, #228]	@ (34186404 <RCCEx_GetI2CCLKFreq+0x198>)
3418631e:	4298      	cmp	r0, r3
34186320:	d008      	beq.n	34186334 <RCCEx_GetI2CCLKFreq+0xc8>
34186322:	d849      	bhi.n	341863b8 <RCCEx_GetI2CCLKFreq+0x14c>
34186324:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186328:	4298      	cmp	r0, r3
3418632a:	d022      	beq.n	34186372 <RCCEx_GetI2CCLKFreq+0x106>
3418632c:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186330:	4298      	cmp	r0, r3
34186332:	d1be      	bne.n	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
34186334:	4b2d      	ldr	r3, [pc, #180]	@ (341863ec <RCCEx_GetI2CCLKFreq+0x180>)
34186336:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418633a:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
3418633e:	d0b9      	beq.n	341862b4 <RCCEx_GetI2CCLKFreq+0x48>
34186340:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34186344:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34186348:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418634c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186350:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186354:	f100 0401 	add.w	r4, r0, #1
34186358:	d043      	beq.n	341863e2 <RCCEx_GetI2CCLKFreq+0x176>
3418635a:	d839      	bhi.n	341863d0 <RCCEx_GetI2CCLKFreq+0x164>
3418635c:	b39b      	cbz	r3, 341863c6 <RCCEx_GetI2CCLKFreq+0x15a>
3418635e:	f7fe fda1 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34186362:	fbb0 f0f4 	udiv	r0, r0, r4
34186366:	bd10      	pop	{r4, pc}
34186368:	4b27      	ldr	r3, [pc, #156]	@ (34186408 <RCCEx_GetI2CCLKFreq+0x19c>)
3418636a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418636e:	4298      	cmp	r0, r3
34186370:	d19f      	bne.n	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
34186372:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186376:	f7fe bfc3 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418637a:	4b24      	ldr	r3, [pc, #144]	@ (3418640c <RCCEx_GetI2CCLKFreq+0x1a0>)
3418637c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186380:	4298      	cmp	r0, r3
34186382:	d196      	bne.n	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
34186384:	4b19      	ldr	r3, [pc, #100]	@ (341863ec <RCCEx_GetI2CCLKFreq+0x180>)
34186386:	6858      	ldr	r0, [r3, #4]
34186388:	f010 0004 	ands.w	r0, r0, #4
3418638c:	bf18      	it	ne
3418638e:	4820      	ldrne	r0, [pc, #128]	@ (34186410 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186390:	bd10      	pop	{r4, pc}
34186392:	f7fc fc47 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186396:	4b15      	ldr	r3, [pc, #84]	@ (341863ec <RCCEx_GetI2CCLKFreq+0x180>)
34186398:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418639a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418639c:	f3c2 5202 	ubfx	r2, r2, #20, #3
341863a0:	f003 0307 	and.w	r3, r3, #7
341863a4:	40d0      	lsrs	r0, r2
341863a6:	40d8      	lsrs	r0, r3
341863a8:	bd10      	pop	{r4, pc}
341863aa:	4b1a      	ldr	r3, [pc, #104]	@ (34186414 <RCCEx_GetI2CCLKFreq+0x1a8>)
341863ac:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341863b0:	4298      	cmp	r0, r3
341863b2:	f47f af7e 	bne.w	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
341863b6:	e7a6      	b.n	34186306 <RCCEx_GetI2CCLKFreq+0x9a>
341863b8:	4b17      	ldr	r3, [pc, #92]	@ (34186418 <RCCEx_GetI2CCLKFreq+0x1ac>)
341863ba:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341863be:	4298      	cmp	r0, r3
341863c0:	f47f af77 	bne.w	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
341863c4:	e7b6      	b.n	34186334 <RCCEx_GetI2CCLKFreq+0xc8>
341863c6:	f7fe fcb3 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341863ca:	fbb0 f0f4 	udiv	r0, r0, r4
341863ce:	bd10      	pop	{r4, pc}
341863d0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341863d4:	f47f af6d 	bne.w	341862b2 <RCCEx_GetI2CCLKFreq+0x46>
341863d8:	f7fe fed8 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341863dc:	fbb0 f0f4 	udiv	r0, r0, r4
341863e0:	bd10      	pop	{r4, pc}
341863e2:	f7fe fe19 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341863e6:	fbb0 f0f4 	udiv	r0, r0, r4
341863ea:	bd10      	pop	{r4, pc}
341863ec:	56028000 	.word	0x56028000
341863f0:	0703000c 	.word	0x0703000c
341863f4:	0701080c 	.word	0x0701080c
341863f8:	0704080c 	.word	0x0704080c
341863fc:	0705040c 	.word	0x0705040c
34186400:	03d09000 	.word	0x03d09000
34186404:	0702040c 	.word	0x0702040c
34186408:	0701000c 	.word	0x0701000c
3418640c:	0704000c 	.word	0x0704000c
34186410:	003d0900 	.word	0x003d0900
34186414:	0705080c 	.word	0x0705080c
34186418:	0702080c 	.word	0x0702080c

3418641c <RCCEx_GetLPTIMCLKFreq>:
3418641c:	b538      	push	{r3, r4, r5, lr}
3418641e:	2307      	movs	r3, #7
34186420:	4c73      	ldr	r4, [pc, #460]	@ (341865f0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186422:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186426:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
3418642a:	4093      	lsls	r3, r2
3418642c:	402b      	ands	r3, r5
3418642e:	4971      	ldr	r1, [pc, #452]	@ (341865f4 <RCCEx_GetLPTIMCLKFreq+0x1d8>)
34186430:	40d3      	lsrs	r3, r2
34186432:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186436:	4288      	cmp	r0, r1
34186438:	d02e      	beq.n	34186498 <RCCEx_GetLPTIMCLKFreq+0x7c>
3418643a:	d812      	bhi.n	34186462 <RCCEx_GetLPTIMCLKFreq+0x46>
3418643c:	4b6e      	ldr	r3, [pc, #440]	@ (341865f8 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
3418643e:	4298      	cmp	r0, r3
34186440:	d076      	beq.n	34186530 <RCCEx_GetLPTIMCLKFreq+0x114>
34186442:	d846      	bhi.n	341864d2 <RCCEx_GetLPTIMCLKFreq+0xb6>
34186444:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186448:	4298      	cmp	r0, r3
3418644a:	d17d      	bne.n	34186548 <RCCEx_GetLPTIMCLKFreq+0x12c>
3418644c:	f7fc fbea 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186450:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186452:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186454:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186458:	40d0      	lsrs	r0, r2
3418645a:	f003 0307 	and.w	r3, r3, #7
3418645e:	40d8      	lsrs	r0, r3
34186460:	bd38      	pop	{r3, r4, r5, pc}
34186462:	4b66      	ldr	r3, [pc, #408]	@ (341865fc <RCCEx_GetLPTIMCLKFreq+0x1e0>)
34186464:	4298      	cmp	r0, r3
34186466:	f000 809a 	beq.w	3418659e <RCCEx_GetLPTIMCLKFreq+0x182>
3418646a:	d846      	bhi.n	341864fa <RCCEx_GetLPTIMCLKFreq+0xde>
3418646c:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186470:	4298      	cmp	r0, r3
34186472:	f000 808e 	beq.w	34186592 <RCCEx_GetLPTIMCLKFreq+0x176>
34186476:	f200 8081 	bhi.w	3418657c <RCCEx_GetLPTIMCLKFreq+0x160>
3418647a:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418647e:	4298      	cmp	r0, r3
34186480:	f000 8087 	beq.w	34186592 <RCCEx_GetLPTIMCLKFreq+0x176>
34186484:	f200 809c 	bhi.w	341865c0 <RCCEx_GetLPTIMCLKFreq+0x1a4>
34186488:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
3418648c:	4298      	cmp	r0, r3
3418648e:	d003      	beq.n	34186498 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186490:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186494:	4298      	cmp	r0, r3
34186496:	d13f      	bne.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186498:	4b55      	ldr	r3, [pc, #340]	@ (341865f0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
3418649a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418649e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
341864a2:	d0dd      	beq.n	34186460 <RCCEx_GetLPTIMCLKFreq+0x44>
341864a4:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
341864a8:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
341864ac:	f3c0 4007 	ubfx	r0, r0, #16, #8
341864b0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341864b4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341864b8:	f100 0401 	add.w	r4, r0, #1
341864bc:	f000 8092 	beq.w	341865e4 <RCCEx_GetLPTIMCLKFreq+0x1c8>
341864c0:	d876      	bhi.n	341865b0 <RCCEx_GetLPTIMCLKFreq+0x194>
341864c2:	2b00      	cmp	r3, #0
341864c4:	f000 8089 	beq.w	341865da <RCCEx_GetLPTIMCLKFreq+0x1be>
341864c8:	f7fe fcec 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341864cc:	fbb0 f0f4 	udiv	r0, r0, r4
341864d0:	bd38      	pop	{r3, r4, r5, pc}
341864d2:	4b4b      	ldr	r3, [pc, #300]	@ (34186600 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
341864d4:	4298      	cmp	r0, r3
341864d6:	d00c      	beq.n	341864f2 <RCCEx_GetLPTIMCLKFreq+0xd6>
341864d8:	d920      	bls.n	3418651c <RCCEx_GetLPTIMCLKFreq+0x100>
341864da:	4b4a      	ldr	r3, [pc, #296]	@ (34186604 <RCCEx_GetLPTIMCLKFreq+0x1e8>)
341864dc:	4298      	cmp	r0, r3
341864de:	d0db      	beq.n	34186498 <RCCEx_GetLPTIMCLKFreq+0x7c>
341864e0:	d872      	bhi.n	341865c8 <RCCEx_GetLPTIMCLKFreq+0x1ac>
341864e2:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341864e6:	4298      	cmp	r0, r3
341864e8:	d003      	beq.n	341864f2 <RCCEx_GetLPTIMCLKFreq+0xd6>
341864ea:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341864ee:	4298      	cmp	r0, r3
341864f0:	d112      	bne.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
341864f2:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341864f6:	f7fe bf03 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
341864fa:	4b43      	ldr	r3, [pc, #268]	@ (34186608 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
341864fc:	4298      	cmp	r0, r3
341864fe:	d035      	beq.n	3418656c <RCCEx_GetLPTIMCLKFreq+0x150>
34186500:	d82b      	bhi.n	3418655a <RCCEx_GetLPTIMCLKFreq+0x13e>
34186502:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186506:	4298      	cmp	r0, r3
34186508:	d049      	beq.n	3418659e <RCCEx_GetLPTIMCLKFreq+0x182>
3418650a:	d862      	bhi.n	341865d2 <RCCEx_GetLPTIMCLKFreq+0x1b6>
3418650c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186510:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186514:	4298      	cmp	r0, r3
34186516:	d042      	beq.n	3418659e <RCCEx_GetLPTIMCLKFreq+0x182>
34186518:	2000      	movs	r0, #0
3418651a:	bd38      	pop	{r3, r4, r5, pc}
3418651c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186520:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186524:	429a      	cmp	r2, r3
34186526:	d0e4      	beq.n	341864f2 <RCCEx_GetLPTIMCLKFreq+0xd6>
34186528:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
3418652c:	4298      	cmp	r0, r3
3418652e:	d1f3      	bne.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186530:	f7fc fb78 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186534:	4b2e      	ldr	r3, [pc, #184]	@ (341865f0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186536:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186538:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418653a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418653e:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186542:	40d0      	lsrs	r0, r2
34186544:	40d8      	lsrs	r0, r3
34186546:	bd38      	pop	{r3, r4, r5, pc}
34186548:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418654c:	4298      	cmp	r0, r3
3418654e:	d0ef      	beq.n	34186530 <RCCEx_GetLPTIMCLKFreq+0x114>
34186550:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186554:	4298      	cmp	r0, r3
34186556:	d0eb      	beq.n	34186530 <RCCEx_GetLPTIMCLKFreq+0x114>
34186558:	e7de      	b.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418655a:	4b2c      	ldr	r3, [pc, #176]	@ (3418660c <RCCEx_GetLPTIMCLKFreq+0x1f0>)
3418655c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186560:	429a      	cmp	r2, r3
34186562:	d003      	beq.n	3418656c <RCCEx_GetLPTIMCLKFreq+0x150>
34186564:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186568:	4298      	cmp	r0, r3
3418656a:	d1d5      	bne.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418656c:	f7fc fb5a 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186570:	4b1f      	ldr	r3, [pc, #124]	@ (341865f0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186572:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186574:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186578:	40d8      	lsrs	r0, r3
3418657a:	bd38      	pop	{r3, r4, r5, pc}
3418657c:	4b24      	ldr	r3, [pc, #144]	@ (34186610 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
3418657e:	4298      	cmp	r0, r3
34186580:	d007      	beq.n	34186592 <RCCEx_GetLPTIMCLKFreq+0x176>
34186582:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
34186586:	4298      	cmp	r0, r3
34186588:	d009      	beq.n	3418659e <RCCEx_GetLPTIMCLKFreq+0x182>
3418658a:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
3418658e:	4298      	cmp	r0, r3
34186590:	d1c2      	bne.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186592:	4b17      	ldr	r3, [pc, #92]	@ (341865f0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186594:	6858      	ldr	r0, [r3, #4]
34186596:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418659a:	03c0      	lsls	r0, r0, #15
3418659c:	bd38      	pop	{r3, r4, r5, pc}
3418659e:	4b14      	ldr	r3, [pc, #80]	@ (341865f0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
341865a0:	685b      	ldr	r3, [r3, #4]
341865a2:	f013 0f01 	tst.w	r3, #1
341865a6:	bf14      	ite	ne
341865a8:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
341865ac:	2000      	moveq	r0, #0
341865ae:	bd38      	pop	{r3, r4, r5, pc}
341865b0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341865b4:	d1b0      	bne.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
341865b6:	f7fe fde9 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341865ba:	fbb0 f0f4 	udiv	r0, r0, r4
341865be:	bd38      	pop	{r3, r4, r5, pc}
341865c0:	4b14      	ldr	r3, [pc, #80]	@ (34186614 <RCCEx_GetLPTIMCLKFreq+0x1f8>)
341865c2:	4298      	cmp	r0, r3
341865c4:	d0e5      	beq.n	34186592 <RCCEx_GetLPTIMCLKFreq+0x176>
341865c6:	e7a7      	b.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
341865c8:	4b13      	ldr	r3, [pc, #76]	@ (34186618 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
341865ca:	4298      	cmp	r0, r3
341865cc:	f43f af64 	beq.w	34186498 <RCCEx_GetLPTIMCLKFreq+0x7c>
341865d0:	e7a2      	b.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
341865d2:	4b12      	ldr	r3, [pc, #72]	@ (3418661c <RCCEx_GetLPTIMCLKFreq+0x200>)
341865d4:	4298      	cmp	r0, r3
341865d6:	d0c9      	beq.n	3418656c <RCCEx_GetLPTIMCLKFreq+0x150>
341865d8:	e79e      	b.n	34186518 <RCCEx_GetLPTIMCLKFreq+0xfc>
341865da:	f7fe fba9 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341865de:	fbb0 f0f4 	udiv	r0, r0, r4
341865e2:	bd38      	pop	{r3, r4, r5, pc}
341865e4:	f7fe fd18 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341865e8:	fbb0 f0f4 	udiv	r0, r0, r4
341865ec:	bd38      	pop	{r3, r4, r5, pc}
341865ee:	bf00      	nop
341865f0:	56028000 	.word	0x56028000
341865f4:	0702102c 	.word	0x0702102c
341865f8:	0700142c 	.word	0x0700142c
341865fc:	07040c2c 	.word	0x07040c2c
34186600:	0701102c 	.word	0x0701102c
34186604:	0702082c 	.word	0x0702082c
34186608:	07050c2c 	.word	0x07050c2c
3418660c:	0705102c 	.word	0x0705102c
34186610:	0703182c 	.word	0x0703182c
34186614:	07030c2c 	.word	0x07030c2c
34186618:	07020c2c 	.word	0x07020c2c
3418661c:	0705082c 	.word	0x0705082c

34186620 <HAL_RCCEx_GetPeriphCLKFreq>:
34186620:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
34186624:	430b      	orrs	r3, r1
34186626:	f000 840d 	beq.w	34186e44 <HAL_RCCEx_GetPeriphCLKFreq+0x824>
3418662a:	4bc2      	ldr	r3, [pc, #776]	@ (34186934 <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
3418662c:	4298      	cmp	r0, r3
3418662e:	f171 0300 	sbcs.w	r3, r1, #0
34186632:	d333      	bcc.n	3418669c <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
34186634:	2300      	movs	r3, #0
34186636:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
3418663a:	4291      	cmp	r1, r2
3418663c:	bf08      	it	eq
3418663e:	4298      	cmpeq	r0, r3
34186640:	f000 8357 	beq.w	34186cf2 <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
34186644:	4283      	cmp	r3, r0
34186646:	418a      	sbcs	r2, r1
34186648:	d374      	bcc.n	34186734 <HAL_RCCEx_GetPeriphCLKFreq+0x114>
3418664a:	2210      	movs	r2, #16
3418664c:	4291      	cmp	r1, r2
3418664e:	bf08      	it	eq
34186650:	4298      	cmpeq	r0, r3
34186652:	f000 83f4 	beq.w	34186e3e <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
34186656:	4283      	cmp	r3, r0
34186658:	418a      	sbcs	r2, r1
3418665a:	f080 80d2 	bcs.w	34186802 <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
3418665e:	f44f 7200 	mov.w	r2, #512	@ 0x200
34186662:	4291      	cmp	r1, r2
34186664:	bf08      	it	eq
34186666:	4298      	cmpeq	r0, r3
34186668:	f000 83f7 	beq.w	34186e5a <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
3418666c:	4283      	cmp	r3, r0
3418666e:	418a      	sbcs	r2, r1
34186670:	f0c0 81b6 	bcc.w	341869e0 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
34186674:	2940      	cmp	r1, #64	@ 0x40
34186676:	bf08      	it	eq
34186678:	4298      	cmpeq	r0, r3
3418667a:	f000 814d 	beq.w	34186918 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
3418667e:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
34186682:	bf08      	it	eq
34186684:	4298      	cmpeq	r0, r3
34186686:	f000 8376 	beq.w	34186d76 <HAL_RCCEx_GetPeriphCLKFreq+0x756>
3418668a:	2300      	movs	r3, #0
3418668c:	2920      	cmp	r1, #32
3418668e:	bf08      	it	eq
34186690:	4298      	cmpeq	r0, r3
34186692:	f040 83e9 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186696:	48a8      	ldr	r0, [pc, #672]	@ (34186938 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186698:	f7ff baa8 	b.w	34185bec <RCCEx_GetSPICLKFreq>
3418669c:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
341866a0:	430b      	orrs	r3, r1
341866a2:	f000 8399 	beq.w	34186dd8 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
341866a6:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
341866aa:	f171 0300 	sbcs.w	r3, r1, #0
341866ae:	b510      	push	{r4, lr}
341866b0:	d26b      	bcs.n	3418678a <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
341866b2:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
341866b6:	430b      	orrs	r3, r1
341866b8:	f000 8391 	beq.w	34186dde <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
341866bc:	f240 2301 	movw	r3, #513	@ 0x201
341866c0:	4298      	cmp	r0, r3
341866c2:	f171 0300 	sbcs.w	r3, r1, #0
341866c6:	f0c0 808a 	bcc.w	341867de <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
341866ca:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
341866ce:	430b      	orrs	r3, r1
341866d0:	f000 8349 	beq.w	34186d66 <HAL_RCCEx_GetPeriphCLKFreq+0x746>
341866d4:	f242 0301 	movw	r3, #8193	@ 0x2001
341866d8:	4298      	cmp	r0, r3
341866da:	f171 0300 	sbcs.w	r3, r1, #0
341866de:	f080 815d 	bcs.w	3418699c <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
341866e2:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
341866e6:	430b      	orrs	r3, r1
341866e8:	f000 8144 	beq.w	34186974 <HAL_RCCEx_GetPeriphCLKFreq+0x354>
341866ec:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
341866f0:	430b      	orrs	r3, r1
341866f2:	f000 8333 	beq.w	34186d5c <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
341866f6:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
341866fa:	4308      	orrs	r0, r1
341866fc:	bf18      	it	ne
341866fe:	2000      	movne	r0, #0
34186700:	d117      	bne.n	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186702:	4c8e      	ldr	r4, [pc, #568]	@ (3418693c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186704:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
34186708:	f003 0303 	and.w	r3, r3, #3
3418670c:	2b02      	cmp	r3, #2
3418670e:	f000 84ba 	beq.w	34187086 <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
34186712:	2b03      	cmp	r3, #3
34186714:	f000 8496 	beq.w	34187044 <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
34186718:	2b01      	cmp	r3, #1
3418671a:	f000 80d9 	beq.w	341868d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418671e:	f7fc fa81 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186722:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186724:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186726:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418672a:	40d0      	lsrs	r0, r2
3418672c:	f003 0307 	and.w	r3, r3, #7
34186730:	40d8      	lsrs	r0, r3
34186732:	bd10      	pop	{r4, pc}
34186734:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
34186738:	4291      	cmp	r1, r2
3418673a:	bf08      	it	eq
3418673c:	4298      	cmpeq	r0, r3
3418673e:	f000 836b 	beq.w	34186e18 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
34186742:	4283      	cmp	r3, r0
34186744:	418a      	sbcs	r2, r1
34186746:	d379      	bcc.n	3418683c <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
34186748:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
3418674c:	4291      	cmp	r1, r2
3418674e:	bf08      	it	eq
34186750:	4298      	cmpeq	r0, r3
34186752:	f000 830d 	beq.w	34186d70 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
34186756:	4283      	cmp	r3, r0
34186758:	418a      	sbcs	r2, r1
3418675a:	f0c0 815d 	bcc.w	34186a18 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
3418675e:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
34186762:	bf08      	it	eq
34186764:	4298      	cmpeq	r0, r3
34186766:	f000 80da 	beq.w	3418691e <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
3418676a:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
3418676e:	bf08      	it	eq
34186770:	4298      	cmpeq	r0, r3
34186772:	f000 836a 	beq.w	34186e4a <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
34186776:	2300      	movs	r3, #0
34186778:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
3418677c:	bf08      	it	eq
3418677e:	4298      	cmpeq	r0, r3
34186780:	f040 8372 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186784:	486e      	ldr	r0, [pc, #440]	@ (34186940 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
34186786:	f7fe bfc5 	b.w	34185714 <RCCEx_GetUSARTCLKFreq>
3418678a:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
3418678e:	430b      	orrs	r3, r1
34186790:	f000 8301 	beq.w	34186d96 <HAL_RCCEx_GetPeriphCLKFreq+0x776>
34186794:	4b6b      	ldr	r3, [pc, #428]	@ (34186944 <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
34186796:	4298      	cmp	r0, r3
34186798:	f171 0300 	sbcs.w	r3, r1, #0
3418679c:	d26e      	bcs.n	3418687c <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
3418679e:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
341867a2:	430b      	orrs	r3, r1
341867a4:	f000 82a0 	beq.w	34186ce8 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
341867a8:	4b67      	ldr	r3, [pc, #412]	@ (34186948 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
341867aa:	4298      	cmp	r0, r3
341867ac:	f171 0300 	sbcs.w	r3, r1, #0
341867b0:	f080 8105 	bcs.w	341869be <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
341867b4:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
341867b8:	430b      	orrs	r3, r1
341867ba:	f000 80b3 	beq.w	34186924 <HAL_RCCEx_GetPeriphCLKFreq+0x304>
341867be:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
341867c2:	430b      	orrs	r3, r1
341867c4:	f000 825f 	beq.w	34186c86 <HAL_RCCEx_GetPeriphCLKFreq+0x666>
341867c8:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
341867cc:	4308      	orrs	r0, r1
341867ce:	bf18      	it	ne
341867d0:	2000      	movne	r0, #0
341867d2:	d1ae      	bne.n	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341867d4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341867d8:	485c      	ldr	r0, [pc, #368]	@ (3418694c <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
341867da:	f7ff bc33 	b.w	34186044 <RCCEx_GetI3CCLKFreq>
341867de:	1e43      	subs	r3, r0, #1
341867e0:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
341867e4:	2b20      	cmp	r3, #32
341867e6:	f172 0200 	sbcs.w	r2, r2, #0
341867ea:	f080 8630 	bcs.w	3418744e <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
341867ee:	3801      	subs	r0, #1
341867f0:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
341867f4:	2b20      	cmp	r3, #32
341867f6:	f171 0100 	sbcs.w	r1, r1, #0
341867fa:	f0c0 811c 	bcc.w	34186a36 <HAL_RCCEx_GetPeriphCLKFreq+0x416>
341867fe:	2000      	movs	r0, #0
34186800:	bd10      	pop	{r4, pc}
34186802:	2202      	movs	r2, #2
34186804:	4291      	cmp	r1, r2
34186806:	bf08      	it	eq
34186808:	4298      	cmpeq	r0, r3
3418680a:	f000 82a4 	beq.w	34186d56 <HAL_RCCEx_GetPeriphCLKFreq+0x736>
3418680e:	4283      	cmp	r3, r0
34186810:	418a      	sbcs	r2, r1
34186812:	f0c0 80f4 	bcc.w	341869fe <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
34186816:	4299      	cmp	r1, r3
34186818:	bf08      	it	eq
3418681a:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
3418681e:	f000 8086 	beq.w	3418692e <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
34186822:	2901      	cmp	r1, #1
34186824:	bf08      	it	eq
34186826:	4298      	cmpeq	r0, r3
34186828:	f000 82b0 	beq.w	34186d8c <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
3418682c:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
34186830:	4308      	orrs	r0, r1
34186832:	f040 8319 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186836:	4846      	ldr	r0, [pc, #280]	@ (34186950 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
34186838:	f7ff bca4 	b.w	34186184 <RCCEx_GetSDMMCCLKFreq>
3418683c:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
34186840:	4291      	cmp	r1, r2
34186842:	bf08      	it	eq
34186844:	4298      	cmpeq	r0, r3
34186846:	f000 82f7 	beq.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
3418684a:	4283      	cmp	r3, r0
3418684c:	418a      	sbcs	r2, r1
3418684e:	d354      	bcc.n	341868fa <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
34186850:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
34186854:	bf08      	it	eq
34186856:	4298      	cmpeq	r0, r3
34186858:	d00d      	beq.n	34186876 <HAL_RCCEx_GetPeriphCLKFreq+0x256>
3418685a:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
3418685e:	bf08      	it	eq
34186860:	4298      	cmpeq	r0, r3
34186862:	f040 8301 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186866:	4a35      	ldr	r2, [pc, #212]	@ (3418693c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186868:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
3418686c:	f3c3 6300 	ubfx	r3, r3, #24, #1
34186870:	2b00      	cmp	r3, #0
34186872:	f040 82d7 	bne.w	34186e24 <HAL_RCCEx_GetPeriphCLKFreq+0x804>
34186876:	4837      	ldr	r0, [pc, #220]	@ (34186954 <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
34186878:	f7fe bed0 	b.w	3418561c <RCCEx_GetOTGPHYCLKFreq>
3418687c:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
34186880:	430b      	orrs	r3, r1
34186882:	f000 823c 	beq.w	34186cfe <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
34186886:	4b34      	ldr	r3, [pc, #208]	@ (34186958 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
34186888:	4298      	cmp	r0, r3
3418688a:	f171 0300 	sbcs.w	r3, r1, #0
3418688e:	d223      	bcs.n	341868d8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
34186890:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
34186894:	430b      	orrs	r3, r1
34186896:	f000 81fb 	beq.w	34186c90 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
3418689a:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
3418689e:	4308      	orrs	r0, r1
341868a0:	bf18      	it	ne
341868a2:	2000      	movne	r0, #0
341868a4:	f47f af45 	bne.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341868a8:	4c24      	ldr	r4, [pc, #144]	@ (3418693c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
341868aa:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
341868ae:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
341868b2:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
341868b6:	f000 8579 	beq.w	341873ac <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
341868ba:	f200 82fd 	bhi.w	34186eb8 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
341868be:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
341868c2:	f000 8539 	beq.w	34187338 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
341868c6:	f200 84be 	bhi.w	34187246 <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
341868ca:	2b00      	cmp	r3, #0
341868cc:	f000 857b 	beq.w	341873c6 <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
341868d0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868d4:	f7fe bd14 	b.w	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
341868d8:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
341868dc:	430b      	orrs	r3, r1
341868de:	f000 8223 	beq.w	34186d28 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
341868e2:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
341868e6:	4308      	orrs	r0, r1
341868e8:	bf18      	it	ne
341868ea:	2000      	movne	r0, #0
341868ec:	f47f af21 	bne.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341868f0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868f4:	4819      	ldr	r0, [pc, #100]	@ (3418695c <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
341868f6:	f7ff bae5 	b.w	34185ec4 <RCCEx_GetSAICLKFreq>
341868fa:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
341868fe:	bf08      	it	eq
34186900:	4298      	cmpeq	r0, r3
34186902:	f000 81f9 	beq.w	34186cf8 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
34186906:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
3418690a:	bf08      	it	eq
3418690c:	4298      	cmpeq	r0, r3
3418690e:	f040 82ab 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186912:	4813      	ldr	r0, [pc, #76]	@ (34186960 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
34186914:	f7fe bdf8 	b.w	34185508 <RCCEx_GetXSPICLKFreq>
34186918:	4812      	ldr	r0, [pc, #72]	@ (34186964 <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
3418691a:	f7ff b967 	b.w	34185bec <RCCEx_GetSPICLKFreq>
3418691e:	4812      	ldr	r0, [pc, #72]	@ (34186968 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
34186920:	f7ff b82c 	b.w	3418597c <RCCEx_GetUARTCLKFreq>
34186924:	4811      	ldr	r0, [pc, #68]	@ (3418696c <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
34186926:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418692a:	f7ff bd77 	b.w	3418641c <RCCEx_GetLPTIMCLKFreq>
3418692e:	4810      	ldr	r0, [pc, #64]	@ (34186970 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
34186930:	f7ff bc28 	b.w	34186184 <RCCEx_GetSDMMCCLKFreq>
34186934:	20000001 	.word	0x20000001
34186938:	07001420 	.word	0x07001420
3418693c:	56028000 	.word	0x56028000
34186940:	07001430 	.word	0x07001430
34186944:	00800001 	.word	0x00800001
34186948:	00100001 	.word	0x00100001
3418694c:	0700140c 	.word	0x0700140c
34186950:	0300001c 	.word	0x0300001c
34186954:	03001414 	.word	0x03001414
34186958:	04000001 	.word	0x04000001
3418695c:	07001418 	.word	0x07001418
34186960:	03000814 	.word	0x03000814
34186964:	07001820 	.word	0x07001820
34186968:	07001830 	.word	0x07001830
3418696c:	0700082c 	.word	0x0700082c
34186970:	0300041c 	.word	0x0300041c
34186974:	4bd3      	ldr	r3, [pc, #844]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186976:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
3418697a:	f003 0330 	and.w	r3, r3, #48	@ 0x30
3418697e:	2b20      	cmp	r3, #32
34186980:	f000 83be 	beq.w	34187100 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
34186984:	f200 82bf 	bhi.w	34186f06 <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
34186988:	2b00      	cmp	r3, #0
3418698a:	d1a1      	bne.n	341868d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418698c:	f7fc f94a 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186990:	4bcc      	ldr	r3, [pc, #816]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186992:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186994:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186998:	40d8      	lsrs	r0, r3
3418699a:	bd10      	pop	{r4, pc}
3418699c:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
341869a0:	430b      	orrs	r3, r1
341869a2:	f000 81eb 	beq.w	34186d7c <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
341869a6:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
341869aa:	4308      	orrs	r0, r1
341869ac:	bf18      	it	ne
341869ae:	2000      	movne	r0, #0
341869b0:	f47f aebf 	bne.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341869b4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341869b8:	48c3      	ldr	r0, [pc, #780]	@ (34186cc8 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
341869ba:	f7ff bc57 	b.w	3418626c <RCCEx_GetI2CCLKFreq>
341869be:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
341869c2:	430b      	orrs	r3, r1
341869c4:	f000 8244 	beq.w	34186e50 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
341869c8:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
341869cc:	4308      	orrs	r0, r1
341869ce:	bf18      	it	ne
341869d0:	2000      	movne	r0, #0
341869d2:	f47f aeae 	bne.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341869d6:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341869da:	48bc      	ldr	r0, [pc, #752]	@ (34186ccc <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
341869dc:	f7ff bd1e 	b.w	3418641c <RCCEx_GetLPTIMCLKFreq>
341869e0:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
341869e4:	bf08      	it	eq
341869e6:	4298      	cmpeq	r0, r3
341869e8:	f000 81cd 	beq.w	34186d86 <HAL_RCCEx_GetPeriphCLKFreq+0x766>
341869ec:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
341869f0:	bf08      	it	eq
341869f2:	4298      	cmpeq	r0, r3
341869f4:	f040 8238 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341869f8:	48b5      	ldr	r0, [pc, #724]	@ (34186cd0 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
341869fa:	f7fe bfbf 	b.w	3418597c <RCCEx_GetUARTCLKFreq>
341869fe:	2904      	cmp	r1, #4
34186a00:	bf08      	it	eq
34186a02:	4298      	cmpeq	r0, r3
34186a04:	f000 81c4 	beq.w	34186d90 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
34186a08:	2908      	cmp	r1, #8
34186a0a:	bf08      	it	eq
34186a0c:	4298      	cmpeq	r0, r3
34186a0e:	f040 822b 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186a12:	48b0      	ldr	r0, [pc, #704]	@ (34186cd4 <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
34186a14:	f7ff b8ea 	b.w	34185bec <RCCEx_GetSPICLKFreq>
34186a18:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
34186a1c:	bf08      	it	eq
34186a1e:	4298      	cmpeq	r0, r3
34186a20:	f000 821e 	beq.w	34186e60 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
34186a24:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
34186a28:	bf08      	it	eq
34186a2a:	4298      	cmpeq	r0, r3
34186a2c:	f040 821c 	bne.w	34186e68 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186a30:	48a9      	ldr	r0, [pc, #676]	@ (34186cd8 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
34186a32:	f7fe bdf3 	b.w	3418561c <RCCEx_GetOTGPHYCLKFreq>
34186a36:	2b1f      	cmp	r3, #31
34186a38:	f63f aee1 	bhi.w	341867fe <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
34186a3c:	a201      	add	r2, pc, #4	@ (adr r2, 34186a44 <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
34186a3e:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34186a42:	bf00      	nop
34186a44:	34186c4d 	.word	0x34186c4d
34186a48:	34186b5f 	.word	0x34186b5f
34186a4c:	341867ff 	.word	0x341867ff
34186a50:	341868d1 	.word	0x341868d1
34186a54:	341867ff 	.word	0x341867ff
34186a58:	341867ff 	.word	0x341867ff
34186a5c:	341867ff 	.word	0x341867ff
34186a60:	34186b21 	.word	0x34186b21
34186a64:	341867ff 	.word	0x341867ff
34186a68:	341867ff 	.word	0x341867ff
34186a6c:	341867ff 	.word	0x341867ff
34186a70:	341867ff 	.word	0x341867ff
34186a74:	341867ff 	.word	0x341867ff
34186a78:	341867ff 	.word	0x341867ff
34186a7c:	341867ff 	.word	0x341867ff
34186a80:	34186aef 	.word	0x34186aef
34186a84:	341867ff 	.word	0x341867ff
34186a88:	341867ff 	.word	0x341867ff
34186a8c:	341867ff 	.word	0x341867ff
34186a90:	341867ff 	.word	0x341867ff
34186a94:	341867ff 	.word	0x341867ff
34186a98:	341867ff 	.word	0x341867ff
34186a9c:	341867ff 	.word	0x341867ff
34186aa0:	341867ff 	.word	0x341867ff
34186aa4:	341867ff 	.word	0x341867ff
34186aa8:	341867ff 	.word	0x341867ff
34186aac:	341867ff 	.word	0x341867ff
34186ab0:	341867ff 	.word	0x341867ff
34186ab4:	341867ff 	.word	0x341867ff
34186ab8:	341867ff 	.word	0x341867ff
34186abc:	341867ff 	.word	0x341867ff
34186ac0:	34186ac5 	.word	0x34186ac5
34186ac4:	4c7f      	ldr	r4, [pc, #508]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186ac6:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34186aca:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
34186ace:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
34186ad2:	f000 8334 	beq.w	3418713e <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
34186ad6:	f200 8247 	bhi.w	34186f68 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
34186ada:	2b00      	cmp	r3, #0
34186adc:	f47f aef8 	bne.w	341868d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186ae0:	f7fc f8a0 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186ae4:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186ae6:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186aea:	40d8      	lsrs	r0, r3
34186aec:	bd10      	pop	{r4, pc}
34186aee:	4c75      	ldr	r4, [pc, #468]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186af0:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34186af4:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34186af8:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34186afc:	f000 833d 	beq.w	3418717a <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
34186b00:	f200 823d 	bhi.w	34186f7e <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
34186b04:	2b00      	cmp	r3, #0
34186b06:	f47f aee3 	bne.w	341868d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186b0a:	f7fc f88b 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186b0e:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186b10:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186b12:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186b16:	40d0      	lsrs	r0, r2
34186b18:	f3c3 4302 	ubfx	r3, r3, #16, #3
34186b1c:	40d8      	lsrs	r0, r3
34186b1e:	bd10      	pop	{r4, pc}
34186b20:	4a68      	ldr	r2, [pc, #416]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b22:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
34186b26:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
34186b2a:	f43f ae02 	beq.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186b2e:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
34186b32:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
34186b36:	f3c3 4307 	ubfx	r3, r3, #16, #8
34186b3a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34186b3e:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34186b42:	f103 0401 	add.w	r4, r3, #1
34186b46:	f000 8465 	beq.w	34187414 <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
34186b4a:	f200 8352 	bhi.w	341871f2 <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
34186b4e:	2a00      	cmp	r2, #0
34186b50:	f000 844d 	beq.w	341873ee <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
34186b54:	f7fe f9a6 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34186b58:	fbb0 f0f4 	udiv	r0, r0, r4
34186b5c:	bd10      	pop	{r4, pc}
34186b5e:	4b59      	ldr	r3, [pc, #356]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b60:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34186b64:	f003 0307 	and.w	r3, r3, #7
34186b68:	3b01      	subs	r3, #1
34186b6a:	2b06      	cmp	r3, #6
34186b6c:	f200 85c3 	bhi.w	341876f6 <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
34186b70:	a201      	add	r2, pc, #4	@ (adr r2, 34186b78 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
34186b72:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34186b76:	bf00      	nop
34186b78:	341868d1 	.word	0x341868d1
34186b7c:	34186bc1 	.word	0x34186bc1
34186b80:	34186bff 	.word	0x34186bff
34186b84:	34186bb1 	.word	0x34186bb1
34186b88:	34186b99 	.word	0x34186b99
34186b8c:	34186b95 	.word	0x34186b95
34186b90:	34186c3d 	.word	0x34186c3d
34186b94:	4851      	ldr	r0, [pc, #324]	@ (34186cdc <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
34186b96:	bd10      	pop	{r4, pc}
34186b98:	4a4a      	ldr	r2, [pc, #296]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b9a:	6853      	ldr	r3, [r2, #4]
34186b9c:	f013 0308 	ands.w	r3, r3, #8
34186ba0:	f000 845d 	beq.w	3418745e <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
34186ba4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186ba6:	484e      	ldr	r0, [pc, #312]	@ (34186ce0 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
34186ba8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186bac:	40d8      	lsrs	r0, r3
34186bae:	bd10      	pop	{r4, pc}
34186bb0:	4b44      	ldr	r3, [pc, #272]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186bb2:	685b      	ldr	r3, [r3, #4]
34186bb4:	f013 0304 	ands.w	r3, r3, #4
34186bb8:	f040 8457 	bne.w	3418746a <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
34186bbc:	4618      	mov	r0, r3
34186bbe:	bd10      	pop	{r4, pc}
34186bc0:	4a40      	ldr	r2, [pc, #256]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186bc2:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186bc6:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34186bca:	f000 843c 	beq.w	34187446 <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
34186bce:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
34186bd2:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
34186bd6:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186bda:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186bde:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186be2:	f100 0401 	add.w	r4, r0, #1
34186be6:	f000 855c 	beq.w	341876a2 <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
34186bea:	f200 8513 	bhi.w	34187614 <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
34186bee:	2b00      	cmp	r3, #0
34186bf0:	f000 855c 	beq.w	341876ac <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
34186bf4:	f7fe f956 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34186bf8:	fbb0 f0f4 	udiv	r0, r0, r4
34186bfc:	bd10      	pop	{r4, pc}
34186bfe:	4a31      	ldr	r2, [pc, #196]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c00:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186c04:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34186c08:	f000 841f 	beq.w	3418744a <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
34186c0c:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
34186c10:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
34186c14:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186c18:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186c1c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186c20:	f100 0401 	add.w	r4, r0, #1
34186c24:	f000 8521 	beq.w	3418766a <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34186c28:	f200 8504 	bhi.w	34187634 <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
34186c2c:	2b00      	cmp	r3, #0
34186c2e:	f000 8551 	beq.w	341876d4 <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
34186c32:	f7fe f937 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34186c36:	fbb0 f0f4 	udiv	r0, r0, r4
34186c3a:	bd10      	pop	{r4, pc}
34186c3c:	f7fb fff2 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186c40:	4b20      	ldr	r3, [pc, #128]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c42:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186c44:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186c48:	40d8      	lsrs	r0, r3
34186c4a:	bd10      	pop	{r4, pc}
34186c4c:	4c1d      	ldr	r4, [pc, #116]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c4e:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34186c52:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34186c56:	2b40      	cmp	r3, #64	@ 0x40
34186c58:	f000 8367 	beq.w	3418732a <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
34186c5c:	f200 8118 	bhi.w	34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
34186c60:	2b20      	cmp	r3, #32
34186c62:	f000 83b7 	beq.w	341873d4 <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
34186c66:	f200 82cd 	bhi.w	34187204 <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
34186c6a:	2b00      	cmp	r3, #0
34186c6c:	f000 838b 	beq.w	34187386 <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
34186c70:	f7fe fb46 	bl	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186c74:	4b13      	ldr	r3, [pc, #76]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c76:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34186c7a:	f3c3 2307 	ubfx	r3, r3, #8, #8
34186c7e:	3301      	adds	r3, #1
34186c80:	fbb0 f0f3 	udiv	r0, r0, r3
34186c84:	bd10      	pop	{r4, pc}
34186c86:	4817      	ldr	r0, [pc, #92]	@ (34186ce4 <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
34186c88:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c8c:	f7ff bbc6 	b.w	3418641c <RCCEx_GetLPTIMCLKFreq>
34186c90:	4b0c      	ldr	r3, [pc, #48]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c92:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
34186c96:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
34186c9a:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34186c9e:	f000 8210 	beq.w	341870c2 <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
34186ca2:	f200 8120 	bhi.w	34186ee6 <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
34186ca6:	2b00      	cmp	r3, #0
34186ca8:	f47f ae12 	bne.w	341868d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186cac:	f7fb ffba 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186cb0:	4b04      	ldr	r3, [pc, #16]	@ (34186cc4 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186cb2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186cb4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186cb6:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186cba:	f3c3 4302 	ubfx	r3, r3, #16, #3
34186cbe:	40d0      	lsrs	r0, r2
34186cc0:	40d8      	lsrs	r0, r3
34186cc2:	bd10      	pop	{r4, pc}
34186cc4:	56028000 	.word	0x56028000
34186cc8:	07000c0c 	.word	0x07000c0c
34186ccc:	0700182c 	.word	0x0700182c
34186cd0:	07000c30 	.word	0x07000c30
34186cd4:	07000c20 	.word	0x07000c20
34186cd8:	03000c14 	.word	0x03000c14
34186cdc:	00bb8000 	.word	0x00bb8000
34186ce0:	03d09000 	.word	0x03d09000
34186ce4:	07000c2c 	.word	0x07000c2c
34186ce8:	48c0      	ldr	r0, [pc, #768]	@ (34186fec <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
34186cea:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186cee:	f7ff bb95 	b.w	3418641c <RCCEx_GetLPTIMCLKFreq>
34186cf2:	48bf      	ldr	r0, [pc, #764]	@ (34186ff0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
34186cf4:	f7fe be42 	b.w	3418597c <RCCEx_GetUARTCLKFreq>
34186cf8:	48be      	ldr	r0, [pc, #760]	@ (34186ff4 <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
34186cfa:	f7fe bc05 	b.w	34185508 <RCCEx_GetXSPICLKFreq>
34186cfe:	4abe      	ldr	r2, [pc, #760]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d00:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34186d04:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34186d08:	2b20      	cmp	r3, #32
34186d0a:	f000 8254 	beq.w	341871b6 <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
34186d0e:	f200 811c 	bhi.w	34186f4a <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
34186d12:	2b00      	cmp	r3, #0
34186d14:	f47f addc 	bne.w	341868d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186d18:	f7fb ff84 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186d1c:	4bb6      	ldr	r3, [pc, #728]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d1e:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186d20:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186d24:	40d8      	lsrs	r0, r3
34186d26:	bd10      	pop	{r4, pc}
34186d28:	4bb3      	ldr	r3, [pc, #716]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d2a:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34186d2e:	f403 7340 	and.w	r3, r3, #768	@ 0x300
34186d32:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186d36:	f000 819d 	beq.w	34187074 <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
34186d3a:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186d3e:	f000 818a 	beq.w	34187056 <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
34186d42:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186d46:	f040 8184 	bne.w	34187052 <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
34186d4a:	4bab      	ldr	r3, [pc, #684]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d4c:	6858      	ldr	r0, [r3, #4]
34186d4e:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186d52:	03c0      	lsls	r0, r0, #15
34186d54:	bd10      	pop	{r4, pc}
34186d56:	48a9      	ldr	r0, [pc, #676]	@ (34186ffc <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
34186d58:	f7fe bf48 	b.w	34185bec <RCCEx_GetSPICLKFreq>
34186d5c:	48a8      	ldr	r0, [pc, #672]	@ (34187000 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
34186d5e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d62:	f7ff ba83 	b.w	3418626c <RCCEx_GetI2CCLKFreq>
34186d66:	48a7      	ldr	r0, [pc, #668]	@ (34187004 <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
34186d68:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d6c:	f7ff ba7e 	b.w	3418626c <RCCEx_GetI2CCLKFreq>
34186d70:	48a5      	ldr	r0, [pc, #660]	@ (34187008 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
34186d72:	f7fe be03 	b.w	3418597c <RCCEx_GetUARTCLKFreq>
34186d76:	48a5      	ldr	r0, [pc, #660]	@ (3418700c <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
34186d78:	f7fe bccc 	b.w	34185714 <RCCEx_GetUSARTCLKFreq>
34186d7c:	48a4      	ldr	r0, [pc, #656]	@ (34187010 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
34186d7e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d82:	f7ff ba73 	b.w	3418626c <RCCEx_GetI2CCLKFreq>
34186d86:	48a3      	ldr	r0, [pc, #652]	@ (34187014 <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
34186d88:	f7fe bcc4 	b.w	34185714 <RCCEx_GetUSARTCLKFreq>
34186d8c:	f7fe bb48 	b.w	34185420 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34186d90:	48a1      	ldr	r0, [pc, #644]	@ (34187018 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
34186d92:	f7fe bf2b 	b.w	34185bec <RCCEx_GetSPICLKFreq>
34186d96:	4a98      	ldr	r2, [pc, #608]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d98:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
34186d9c:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34186da0:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186da4:	f000 8273 	beq.w	3418728e <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
34186da8:	d860      	bhi.n	34186e6c <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
34186daa:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186dae:	f43f ad8f 	beq.w	341868d0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186db2:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186db6:	f000 829a 	beq.w	341872ee <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
34186dba:	2b00      	cmp	r3, #0
34186dbc:	f040 8351 	bne.w	34187462 <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
34186dc0:	f7fb ff30 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186dc4:	4b8c      	ldr	r3, [pc, #560]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186dc6:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186dc8:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186dca:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186dce:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186dd2:	40d0      	lsrs	r0, r2
34186dd4:	40d8      	lsrs	r0, r3
34186dd6:	bd10      	pop	{r4, pc}
34186dd8:	4890      	ldr	r0, [pc, #576]	@ (3418701c <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
34186dda:	f7ff b933 	b.w	34186044 <RCCEx_GetI3CCLKFreq>
34186dde:	4c86      	ldr	r4, [pc, #536]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186de0:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34186de4:	f003 0303 	and.w	r3, r3, #3
34186de8:	2b02      	cmp	r3, #2
34186dea:	f000 80dd 	beq.w	34186fa8 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
34186dee:	2b03      	cmp	r3, #3
34186df0:	f000 80d4 	beq.w	34186f9c <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
34186df4:	2b01      	cmp	r3, #1
34186df6:	f000 80f5 	beq.w	34186fe4 <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
34186dfa:	f7fb ff13 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34186dfe:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186e00:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186e04:	40d8      	lsrs	r0, r3
34186e06:	4b7c      	ldr	r3, [pc, #496]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186e08:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
34186e0c:	f3c3 1303 	ubfx	r3, r3, #4, #4
34186e10:	3301      	adds	r3, #1
34186e12:	fbb0 f0f3 	udiv	r0, r0, r3
34186e16:	bd10      	pop	{r4, pc}
34186e18:	4a77      	ldr	r2, [pc, #476]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186e1a:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34186e1e:	03d9      	lsls	r1, r3, #15
34186e20:	f57f ae06 	bpl.w	34186a30 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
34186e24:	6850      	ldr	r0, [r2, #4]
34186e26:	f010 0010 	ands.w	r0, r0, #16
34186e2a:	d01c      	beq.n	34186e66 <HAL_RCCEx_GetPeriphCLKFreq+0x846>
34186e2c:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34186e2e:	065b      	lsls	r3, r3, #25
34186e30:	f100 822b 	bmi.w	3418728a <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
34186e34:	487a      	ldr	r0, [pc, #488]	@ (34187020 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186e36:	4770      	bx	lr
34186e38:	487a      	ldr	r0, [pc, #488]	@ (34187024 <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
34186e3a:	f7fe bb65 	b.w	34185508 <RCCEx_GetXSPICLKFreq>
34186e3e:	487a      	ldr	r0, [pc, #488]	@ (34187028 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
34186e40:	f7fe bed4 	b.w	34185bec <RCCEx_GetSPICLKFreq>
34186e44:	4879      	ldr	r0, [pc, #484]	@ (3418702c <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
34186e46:	f7ff b83d 	b.w	34185ec4 <RCCEx_GetSAICLKFreq>
34186e4a:	4879      	ldr	r0, [pc, #484]	@ (34187030 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
34186e4c:	f7fe bd96 	b.w	3418597c <RCCEx_GetUARTCLKFreq>
34186e50:	4878      	ldr	r0, [pc, #480]	@ (34187034 <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
34186e52:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186e56:	f7ff bae1 	b.w	3418641c <RCCEx_GetLPTIMCLKFreq>
34186e5a:	4877      	ldr	r0, [pc, #476]	@ (34187038 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
34186e5c:	f7fe bc5a 	b.w	34185714 <RCCEx_GetUSARTCLKFreq>
34186e60:	4876      	ldr	r0, [pc, #472]	@ (3418703c <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
34186e62:	f7fe bc57 	b.w	34185714 <RCCEx_GetUSARTCLKFreq>
34186e66:	4770      	bx	lr
34186e68:	2000      	movs	r0, #0
34186e6a:	4770      	bx	lr
34186e6c:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
34186e70:	f000 8236 	beq.w	341872e0 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
34186e74:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
34186e78:	f000 8227 	beq.w	341872ca <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
34186e7c:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
34186e80:	f040 82eb 	bne.w	3418745a <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
34186e84:	4b5c      	ldr	r3, [pc, #368]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186e86:	6858      	ldr	r0, [r3, #4]
34186e88:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186e8c:	03c0      	lsls	r0, r0, #15
34186e8e:	bd10      	pop	{r4, pc}
34186e90:	2b60      	cmp	r3, #96	@ 0x60
34186e92:	f000 8276 	beq.w	34187382 <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
34186e96:	2b70      	cmp	r3, #112	@ 0x70
34186e98:	f000 826c 	beq.w	34187374 <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
34186e9c:	2b50      	cmp	r3, #80	@ 0x50
34186e9e:	f040 82ce 	bne.w	3418743e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34186ea2:	6860      	ldr	r0, [r4, #4]
34186ea4:	f010 0008 	ands.w	r0, r0, #8
34186ea8:	f43f aee4 	beq.w	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186eac:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186eae:	4864      	ldr	r0, [pc, #400]	@ (34187040 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186eb0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186eb4:	40d8      	lsrs	r0, r3
34186eb6:	e6dd      	b.n	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186eb8:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
34186ebc:	f000 8295 	beq.w	341873ea <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
34186ec0:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
34186ec4:	f000 8278 	beq.w	341873b8 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
34186ec8:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
34186ecc:	f040 82d7 	bne.w	3418747e <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
34186ed0:	6863      	ldr	r3, [r4, #4]
34186ed2:	f013 0308 	ands.w	r3, r3, #8
34186ed6:	f000 82d0 	beq.w	3418747a <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
34186eda:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186edc:	4858      	ldr	r0, [pc, #352]	@ (34187040 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186ede:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186ee2:	40d8      	lsrs	r0, r3
34186ee4:	bd10      	pop	{r4, pc}
34186ee6:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
34186eea:	f040 8291 	bne.w	34187410 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
34186eee:	4a42      	ldr	r2, [pc, #264]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186ef0:	6853      	ldr	r3, [r2, #4]
34186ef2:	f013 0308 	ands.w	r3, r3, #8
34186ef6:	f000 8289 	beq.w	3418740c <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
34186efa:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186efc:	4850      	ldr	r0, [pc, #320]	@ (34187040 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186efe:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186f02:	40d8      	lsrs	r0, r3
34186f04:	bd10      	pop	{r4, pc}
34186f06:	2b30      	cmp	r3, #48	@ 0x30
34186f08:	f040 8293 	bne.w	34187432 <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
34186f0c:	4a3a      	ldr	r2, [pc, #232]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186f0e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186f12:	f013 0308 	ands.w	r3, r3, #8
34186f16:	f000 828a 	beq.w	3418742e <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
34186f1a:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
34186f1e:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
34186f22:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186f26:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186f2a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186f2e:	f100 0401 	add.w	r4, r0, #1
34186f32:	f000 832d 	beq.w	34187590 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
34186f36:	f200 82d3 	bhi.w	341874e0 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
34186f3a:	2b00      	cmp	r3, #0
34186f3c:	f000 8348 	beq.w	341875d0 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
34186f40:	f7fd ffb0 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34186f44:	fbb0 f0f4 	udiv	r0, r0, r4
34186f48:	bd10      	pop	{r4, pc}
34186f4a:	2b30      	cmp	r3, #48	@ 0x30
34186f4c:	f040 8269 	bne.w	34187422 <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
34186f50:	4a29      	ldr	r2, [pc, #164]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186f52:	6853      	ldr	r3, [r2, #4]
34186f54:	f013 0308 	ands.w	r3, r3, #8
34186f58:	f000 8261 	beq.w	3418741e <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
34186f5c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186f5e:	4838      	ldr	r0, [pc, #224]	@ (34187040 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186f60:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186f64:	40d8      	lsrs	r0, r3
34186f66:	bd10      	pop	{r4, pc}
34186f68:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
34186f6c:	f040 825d 	bne.w	3418742a <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
34186f70:	6863      	ldr	r3, [r4, #4]
34186f72:	f013 0310 	ands.w	r3, r3, #16
34186f76:	f040 8256 	bne.w	34187426 <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
34186f7a:	4618      	mov	r0, r3
34186f7c:	bd10      	pop	{r4, pc}
34186f7e:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34186f82:	f040 8241 	bne.w	34187408 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
34186f86:	6863      	ldr	r3, [r4, #4]
34186f88:	f013 0308 	ands.w	r3, r3, #8
34186f8c:	f000 823a 	beq.w	34187404 <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
34186f90:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186f92:	482b      	ldr	r0, [pc, #172]	@ (34187040 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186f94:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186f98:	40d8      	lsrs	r0, r3
34186f9a:	bd10      	pop	{r4, pc}
34186f9c:	6860      	ldr	r0, [r4, #4]
34186f9e:	f010 0010 	ands.w	r0, r0, #16
34186fa2:	bf18      	it	ne
34186fa4:	481e      	ldrne	r0, [pc, #120]	@ (34187020 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186fa6:	e72e      	b.n	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186fa8:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186fac:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
34186fb0:	f43f af29 	beq.w	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186fb4:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
34186fb8:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
34186fbc:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186fc0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186fc4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186fc8:	f100 0401 	add.w	r4, r0, #1
34186fcc:	f000 82b8 	beq.w	34187540 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
34186fd0:	f200 8259 	bhi.w	34187486 <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
34186fd4:	2b00      	cmp	r3, #0
34186fd6:	f000 82ae 	beq.w	34187536 <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
34186fda:	f7fd ff63 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34186fde:	fbb0 f0f4 	udiv	r0, r0, r4
34186fe2:	e710      	b.n	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186fe4:	f7fe f98c 	bl	34185300 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186fe8:	e70d      	b.n	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186fea:	bf00      	nop
34186fec:	0700102c 	.word	0x0700102c
34186ff0:	07001030 	.word	0x07001030
34186ff4:	03000414 	.word	0x03000414
34186ff8:	56028000 	.word	0x56028000
34186ffc:	07000420 	.word	0x07000420
34187000:	0700000c 	.word	0x0700000c
34187004:	0700040c 	.word	0x0700040c
34187008:	07000034 	.word	0x07000034
3418700c:	07000030 	.word	0x07000030
34187010:	0700080c 	.word	0x0700080c
34187014:	07000830 	.word	0x07000830
34187018:	07000820 	.word	0x07000820
3418701c:	0700100c 	.word	0x0700100c
34187020:	02dc6c00 	.word	0x02dc6c00
34187024:	03000014 	.word	0x03000014
34187028:	07001020 	.word	0x07001020
3418702c:	07001818 	.word	0x07001818
34187030:	07001c30 	.word	0x07001c30
34187034:	0700142c 	.word	0x0700142c
34187038:	07000430 	.word	0x07000430
3418703c:	07000434 	.word	0x07000434
34187040:	03d09000 	.word	0x03d09000
34187044:	6860      	ldr	r0, [r4, #4]
34187046:	f010 0010 	ands.w	r0, r0, #16
3418704a:	f43f ab72 	beq.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418704e:	48d1      	ldr	r0, [pc, #836]	@ (34187394 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187050:	bd10      	pop	{r4, pc}
34187052:	2000      	movs	r0, #0
34187054:	bd10      	pop	{r4, pc}
34187056:	4ad0      	ldr	r2, [pc, #832]	@ (34187398 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187058:	6850      	ldr	r0, [r2, #4]
3418705a:	f010 0010 	ands.w	r0, r0, #16
3418705e:	f43f ab68 	beq.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187062:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34187066:	48cb      	ldr	r0, [pc, #812]	@ (34187394 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187068:	f3c3 3305 	ubfx	r3, r3, #12, #6
3418706c:	3301      	adds	r3, #1
3418706e:	fbb0 f0f3 	udiv	r0, r0, r3
34187072:	bd10      	pop	{r4, pc}
34187074:	4bc8      	ldr	r3, [pc, #800]	@ (34187398 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187076:	685b      	ldr	r3, [r3, #4]
34187078:	f013 0f01 	tst.w	r3, #1
3418707c:	bf14      	ite	ne
3418707e:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34187082:	2000      	moveq	r0, #0
34187084:	bd10      	pop	{r4, pc}
34187086:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
3418708a:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
3418708e:	f43f ab50 	beq.w	34186732 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187092:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
34187096:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
3418709a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418709e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341870a2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341870a6:	f100 0401 	add.w	r4, r0, #1
341870aa:	f000 823f 	beq.w	3418752c <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
341870ae:	f200 81f3 	bhi.w	34187498 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
341870b2:	2b00      	cmp	r3, #0
341870b4:	f000 8249 	beq.w	3418754a <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
341870b8:	f7fd fef4 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341870bc:	fbb0 f0f4 	udiv	r0, r0, r4
341870c0:	bd10      	pop	{r4, pc}
341870c2:	4ab5      	ldr	r2, [pc, #724]	@ (34187398 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341870c4:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341870c8:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
341870cc:	f000 8196 	beq.w	341873fc <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
341870d0:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
341870d4:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
341870d8:	f3c0 4007 	ubfx	r0, r0, #16, #8
341870dc:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341870e0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341870e4:	f100 0401 	add.w	r4, r0, #1
341870e8:	f000 8239 	beq.w	3418755e <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
341870ec:	f200 81dd 	bhi.w	341874aa <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
341870f0:	2b00      	cmp	r3, #0
341870f2:	f000 8243 	beq.w	3418757c <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
341870f6:	f7fd fed5 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341870fa:	fbb0 f0f4 	udiv	r0, r0, r4
341870fe:	bd10      	pop	{r4, pc}
34187100:	4aa5      	ldr	r2, [pc, #660]	@ (34187398 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187102:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187106:	f013 0304 	ands.w	r3, r3, #4
3418710a:	f000 8179 	beq.w	34187400 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
3418710e:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
34187112:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
34187116:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418711a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418711e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187122:	f100 0401 	add.w	r4, r0, #1
34187126:	f000 821f 	beq.w	34187568 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
3418712a:	f200 81f4 	bhi.w	34187516 <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
3418712e:	2b00      	cmp	r3, #0
34187130:	f000 8253 	beq.w	341875da <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
34187134:	f7fd feb6 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34187138:	fbb0 f0f4 	udiv	r0, r0, r4
3418713c:	bd10      	pop	{r4, pc}
3418713e:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187142:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34187146:	f000 8176 	beq.w	34187436 <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
3418714a:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
3418714e:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
34187152:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187156:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418715a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418715e:	f100 0401 	add.w	r4, r0, #1
34187162:	f000 81f7 	beq.w	34187554 <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
34187166:	f200 81a9 	bhi.w	341874bc <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
3418716a:	2b00      	cmp	r3, #0
3418716c:	f000 820b 	beq.w	34187586 <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
34187170:	f7fd fe98 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34187174:	fbb0 f0f4 	udiv	r0, r0, r4
34187178:	bd10      	pop	{r4, pc}
3418717a:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418717e:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
34187182:	f000 8139 	beq.w	341873f8 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
34187186:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
3418718a:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
3418718e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187192:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187196:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418719a:	f100 0401 	add.w	r4, r0, #1
3418719e:	f000 820d 	beq.w	341875bc <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
341871a2:	f200 8194 	bhi.w	341874ce <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
341871a6:	2b00      	cmp	r3, #0
341871a8:	f000 820d 	beq.w	341875c6 <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
341871ac:	f7fd fe7a 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341871b0:	fbb0 f0f4 	udiv	r0, r0, r4
341871b4:	bd10      	pop	{r4, pc}
341871b6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341871ba:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
341871be:	f000 813c 	beq.w	3418743a <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
341871c2:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
341871c6:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
341871ca:	f3c0 4007 	ubfx	r0, r0, #16, #8
341871ce:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341871d2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341871d6:	f100 0401 	add.w	r4, r0, #1
341871da:	f000 81de 	beq.w	3418759a <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
341871de:	f200 8191 	bhi.w	34187504 <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
341871e2:	2b00      	cmp	r3, #0
341871e4:	f000 81c5 	beq.w	34187572 <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
341871e8:	f7fd fe5c 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341871ec:	fbb0 f0f4 	udiv	r0, r0, r4
341871f0:	bd10      	pop	{r4, pc}
341871f2:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
341871f6:	f040 8144 	bne.w	34187482 <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
341871fa:	f7fd ffc7 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341871fe:	fbb0 f0f4 	udiv	r0, r0, r4
34187202:	bd10      	pop	{r4, pc}
34187204:	2b30      	cmp	r3, #48	@ 0x30
34187206:	f040 811a 	bne.w	3418743e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
3418720a:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
3418720e:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34187212:	f43f ad2f 	beq.w	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187216:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
3418721a:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
3418721e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187222:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187226:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418722a:	f100 0401 	add.w	r4, r0, #1
3418722e:	f000 81bf 	beq.w	341875b0 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
34187232:	f200 815e 	bhi.w	341874f2 <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
34187236:	2b00      	cmp	r3, #0
34187238:	f000 81b4 	beq.w	341875a4 <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
3418723c:	f7fd fe32 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34187240:	fbb0 f0f4 	udiv	r0, r0, r4
34187244:	e516      	b.n	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187246:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
3418724a:	f040 816d 	bne.w	34187528 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
3418724e:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187252:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187256:	f000 810c 	beq.w	34187472 <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
3418725a:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
3418725e:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187262:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187266:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418726a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418726e:	f100 0401 	add.w	r4, r0, #1
34187272:	f000 820c 	beq.w	3418768e <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
34187276:	f200 81bd 	bhi.w	341875f4 <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
3418727a:	2b00      	cmp	r3, #0
3418727c:	f000 81e4 	beq.w	34187648 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
34187280:	f7fd fe10 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34187284:	fbb0 f0f4 	udiv	r0, r0, r4
34187288:	bd10      	pop	{r4, pc}
3418728a:	4844      	ldr	r0, [pc, #272]	@ (3418739c <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
3418728c:	4770      	bx	lr
3418728e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187292:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
34187296:	f000 80dc 	beq.w	34187452 <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
3418729a:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
3418729e:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
341872a2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341872a6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341872aa:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341872ae:	f100 0401 	add.w	r4, r0, #1
341872b2:	f000 81e3 	beq.w	3418767c <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
341872b6:	f200 81a5 	bhi.w	34187604 <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
341872ba:	2b00      	cmp	r3, #0
341872bc:	f000 8200 	beq.w	341876c0 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
341872c0:	f7fd fdf0 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
341872c4:	fbb0 f0f4 	udiv	r0, r0, r4
341872c8:	bd10      	pop	{r4, pc}
341872ca:	6853      	ldr	r3, [r2, #4]
341872cc:	0718      	lsls	r0, r3, #28
341872ce:	f140 80c2 	bpl.w	34187456 <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
341872d2:	4b31      	ldr	r3, [pc, #196]	@ (34187398 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341872d4:	4832      	ldr	r0, [pc, #200]	@ (341873a0 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
341872d6:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341872d8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341872dc:	40d8      	lsrs	r0, r3
341872de:	bd10      	pop	{r4, pc}
341872e0:	6853      	ldr	r3, [r2, #4]
341872e2:	f013 0304 	ands.w	r3, r3, #4
341872e6:	f040 80be 	bne.w	34187466 <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
341872ea:	4618      	mov	r0, r3
341872ec:	bd10      	pop	{r4, pc}
341872ee:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341872f2:	05dc      	lsls	r4, r3, #23
341872f4:	f140 80a5 	bpl.w	34187442 <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
341872f8:	4b27      	ldr	r3, [pc, #156]	@ (34187398 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341872fa:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341872fe:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34187302:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187306:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418730a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418730e:	f100 0401 	add.w	r4, r0, #1
34187312:	f000 81c1 	beq.w	34187698 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
34187316:	f200 8185 	bhi.w	34187624 <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
3418731a:	2b00      	cmp	r3, #0
3418731c:	f000 81d5 	beq.w	341876ca <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
34187320:	f7fd fdc0 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
34187324:	fbb0 f0f4 	udiv	r0, r0, r4
34187328:	bd10      	pop	{r4, pc}
3418732a:	6860      	ldr	r0, [r4, #4]
3418732c:	f010 0004 	ands.w	r0, r0, #4
34187330:	f43f aca0 	beq.w	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187334:	481b      	ldr	r0, [pc, #108]	@ (341873a4 <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
34187336:	e49d      	b.n	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187338:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418733c:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34187340:	f000 8095 	beq.w	3418746e <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
34187344:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187348:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
3418734c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187350:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187354:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187358:	f100 0401 	add.w	r4, r0, #1
3418735c:	f000 8180 	beq.w	34187660 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
34187360:	f200 8140 	bhi.w	341875e4 <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
34187364:	2b00      	cmp	r3, #0
34187366:	f000 8176 	beq.w	34187656 <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
3418736a:	f7fd fd9b 	bl	34184ea4 <HAL_RCCEx_GetPLL2CLKFreq>
3418736e:	fbb0 f0f4 	udiv	r0, r0, r4
34187372:	bd10      	pop	{r4, pc}
34187374:	f7fb fc56 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
34187378:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418737a:	f3c3 6301 	ubfx	r3, r3, #24, #2
3418737e:	40d8      	lsrs	r0, r3
34187380:	e478      	b.n	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187382:	4809      	ldr	r0, [pc, #36]	@ (341873a8 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
34187384:	e476      	b.n	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187386:	f7fb fc4d 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
3418738a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418738c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187390:	40d8      	lsrs	r0, r3
34187392:	e46f      	b.n	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187394:	02dc6c00 	.word	0x02dc6c00
34187398:	56028000 	.word	0x56028000
3418739c:	016e3600 	.word	0x016e3600
341873a0:	03d09000 	.word	0x03d09000
341873a4:	003d0900 	.word	0x003d0900
341873a8:	00bb8000 	.word	0x00bb8000
341873ac:	6863      	ldr	r3, [r4, #4]
341873ae:	f013 0304 	ands.w	r3, r3, #4
341873b2:	d160      	bne.n	34187476 <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
341873b4:	4618      	mov	r0, r3
341873b6:	bd10      	pop	{r4, pc}
341873b8:	f7fb fc34 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
341873bc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341873be:	f3c3 6301 	ubfx	r3, r3, #24, #2
341873c2:	40d8      	lsrs	r0, r3
341873c4:	bd10      	pop	{r4, pc}
341873c6:	f7fb fc2d 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
341873ca:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341873cc:	f3c3 5302 	ubfx	r3, r3, #20, #3
341873d0:	40d8      	lsrs	r0, r3
341873d2:	bd10      	pop	{r4, pc}
341873d4:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341873d8:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341873dc:	f43f ac4a 	beq.w	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341873e0:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
341873e4:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
341873e8:	e719      	b.n	3418721e <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
341873ea:	48c7      	ldr	r0, [pc, #796]	@ (34187708 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
341873ec:	bd10      	pop	{r4, pc}
341873ee:	f7fd fc9f 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341873f2:	fbb0 f0f4 	udiv	r0, r0, r4
341873f6:	bd10      	pop	{r4, pc}
341873f8:	4618      	mov	r0, r3
341873fa:	bd10      	pop	{r4, pc}
341873fc:	4618      	mov	r0, r3
341873fe:	bd10      	pop	{r4, pc}
34187400:	4618      	mov	r0, r3
34187402:	bd10      	pop	{r4, pc}
34187404:	4618      	mov	r0, r3
34187406:	bd10      	pop	{r4, pc}
34187408:	2000      	movs	r0, #0
3418740a:	bd10      	pop	{r4, pc}
3418740c:	4618      	mov	r0, r3
3418740e:	bd10      	pop	{r4, pc}
34187410:	2000      	movs	r0, #0
34187412:	bd10      	pop	{r4, pc}
34187414:	f7fd fe00 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187418:	fbb0 f0f4 	udiv	r0, r0, r4
3418741c:	bd10      	pop	{r4, pc}
3418741e:	4618      	mov	r0, r3
34187420:	bd10      	pop	{r4, pc}
34187422:	2000      	movs	r0, #0
34187424:	bd10      	pop	{r4, pc}
34187426:	48b9      	ldr	r0, [pc, #740]	@ (3418770c <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
34187428:	bd10      	pop	{r4, pc}
3418742a:	2000      	movs	r0, #0
3418742c:	bd10      	pop	{r4, pc}
3418742e:	4618      	mov	r0, r3
34187430:	bd10      	pop	{r4, pc}
34187432:	2000      	movs	r0, #0
34187434:	bd10      	pop	{r4, pc}
34187436:	4618      	mov	r0, r3
34187438:	bd10      	pop	{r4, pc}
3418743a:	4618      	mov	r0, r3
3418743c:	bd10      	pop	{r4, pc}
3418743e:	2000      	movs	r0, #0
34187440:	e418      	b.n	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187442:	2000      	movs	r0, #0
34187444:	bd10      	pop	{r4, pc}
34187446:	4618      	mov	r0, r3
34187448:	bd10      	pop	{r4, pc}
3418744a:	4618      	mov	r0, r3
3418744c:	bd10      	pop	{r4, pc}
3418744e:	2000      	movs	r0, #0
34187450:	bd10      	pop	{r4, pc}
34187452:	4618      	mov	r0, r3
34187454:	bd10      	pop	{r4, pc}
34187456:	2000      	movs	r0, #0
34187458:	bd10      	pop	{r4, pc}
3418745a:	2000      	movs	r0, #0
3418745c:	bd10      	pop	{r4, pc}
3418745e:	4618      	mov	r0, r3
34187460:	bd10      	pop	{r4, pc}
34187462:	2000      	movs	r0, #0
34187464:	bd10      	pop	{r4, pc}
34187466:	48aa      	ldr	r0, [pc, #680]	@ (34187710 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187468:	bd10      	pop	{r4, pc}
3418746a:	48a9      	ldr	r0, [pc, #676]	@ (34187710 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
3418746c:	bd10      	pop	{r4, pc}
3418746e:	4618      	mov	r0, r3
34187470:	bd10      	pop	{r4, pc}
34187472:	4618      	mov	r0, r3
34187474:	bd10      	pop	{r4, pc}
34187476:	48a6      	ldr	r0, [pc, #664]	@ (34187710 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187478:	bd10      	pop	{r4, pc}
3418747a:	4618      	mov	r0, r3
3418747c:	bd10      	pop	{r4, pc}
3418747e:	2000      	movs	r0, #0
34187480:	bd10      	pop	{r4, pc}
34187482:	2000      	movs	r0, #0
34187484:	bd10      	pop	{r4, pc}
34187486:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418748a:	f040 8114 	bne.w	341876b6 <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
3418748e:	f7fd fe7d 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34187492:	fbb0 f0f4 	udiv	r0, r0, r4
34187496:	e4b6      	b.n	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187498:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418749c:	f040 810e 	bne.w	341876bc <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
341874a0:	f7fd fe74 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341874a4:	fbb0 f0f4 	udiv	r0, r0, r4
341874a8:	bd10      	pop	{r4, pc}
341874aa:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874ae:	f040 80ea 	bne.w	34187686 <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
341874b2:	f7fd fe6b 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341874b6:	fbb0 f0f4 	udiv	r0, r0, r4
341874ba:	bd10      	pop	{r4, pc}
341874bc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874c0:	f040 80c0 	bne.w	34187644 <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
341874c4:	f7fd fe62 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341874c8:	fbb0 f0f4 	udiv	r0, r0, r4
341874cc:	bd10      	pop	{r4, pc}
341874ce:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874d2:	f040 80da 	bne.w	3418768a <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
341874d6:	f7fd fe59 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341874da:	fbb0 f0f4 	udiv	r0, r0, r4
341874de:	bd10      	pop	{r4, pc}
341874e0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874e4:	f040 80c8 	bne.w	34187678 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
341874e8:	f7fd fe50 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341874ec:	fbb0 f0f4 	udiv	r0, r0, r4
341874f0:	bd10      	pop	{r4, pc}
341874f2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874f6:	d1a2      	bne.n	3418743e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341874f8:	f7fd fe48 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341874fc:	fbb0 f0f4 	udiv	r0, r0, r4
34187500:	f7ff bbb8 	b.w	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187504:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187508:	f040 80a3 	bne.w	34187652 <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
3418750c:	f7fd fe3e 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34187510:	fbb0 f0f4 	udiv	r0, r0, r4
34187514:	bd10      	pop	{r4, pc}
34187516:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418751a:	f040 80ab 	bne.w	34187674 <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
3418751e:	f7fd fe35 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
34187522:	fbb0 f0f4 	udiv	r0, r0, r4
34187526:	bd10      	pop	{r4, pc}
34187528:	2000      	movs	r0, #0
3418752a:	bd10      	pop	{r4, pc}
3418752c:	f7fd fd74 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187530:	fbb0 f0f4 	udiv	r0, r0, r4
34187534:	bd10      	pop	{r4, pc}
34187536:	f7fd fbfb 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
3418753a:	fbb0 f0f4 	udiv	r0, r0, r4
3418753e:	e462      	b.n	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187540:	f7fd fd6a 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187544:	fbb0 f0f4 	udiv	r0, r0, r4
34187548:	e45d      	b.n	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
3418754a:	f7fd fbf1 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
3418754e:	fbb0 f0f4 	udiv	r0, r0, r4
34187552:	bd10      	pop	{r4, pc}
34187554:	f7fd fd60 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187558:	fbb0 f0f4 	udiv	r0, r0, r4
3418755c:	bd10      	pop	{r4, pc}
3418755e:	f7fd fd5b 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187562:	fbb0 f0f4 	udiv	r0, r0, r4
34187566:	bd10      	pop	{r4, pc}
34187568:	f7fd fd56 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
3418756c:	fbb0 f0f4 	udiv	r0, r0, r4
34187570:	bd10      	pop	{r4, pc}
34187572:	f7fd fbdd 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34187576:	fbb0 f0f4 	udiv	r0, r0, r4
3418757a:	bd10      	pop	{r4, pc}
3418757c:	f7fd fbd8 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
34187580:	fbb0 f0f4 	udiv	r0, r0, r4
34187584:	bd10      	pop	{r4, pc}
34187586:	f7fd fbd3 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
3418758a:	fbb0 f0f4 	udiv	r0, r0, r4
3418758e:	bd10      	pop	{r4, pc}
34187590:	f7fd fd42 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187594:	fbb0 f0f4 	udiv	r0, r0, r4
34187598:	bd10      	pop	{r4, pc}
3418759a:	f7fd fd3d 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
3418759e:	fbb0 f0f4 	udiv	r0, r0, r4
341875a2:	bd10      	pop	{r4, pc}
341875a4:	f7fd fbc4 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341875a8:	fbb0 f0f4 	udiv	r0, r0, r4
341875ac:	f7ff bb62 	b.w	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341875b0:	f7fd fd32 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341875b4:	fbb0 f0f4 	udiv	r0, r0, r4
341875b8:	f7ff bb5c 	b.w	34186c74 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341875bc:	f7fd fd2c 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341875c0:	fbb0 f0f4 	udiv	r0, r0, r4
341875c4:	bd10      	pop	{r4, pc}
341875c6:	f7fd fbb3 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341875ca:	fbb0 f0f4 	udiv	r0, r0, r4
341875ce:	bd10      	pop	{r4, pc}
341875d0:	f7fd fbae 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341875d4:	fbb0 f0f4 	udiv	r0, r0, r4
341875d8:	bd10      	pop	{r4, pc}
341875da:	f7fd fba9 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341875de:	fbb0 f0f4 	udiv	r0, r0, r4
341875e2:	bd10      	pop	{r4, pc}
341875e4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341875e8:	d17f      	bne.n	341876ea <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
341875ea:	f7fd fdcf 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341875ee:	fbb0 f0f4 	udiv	r0, r0, r4
341875f2:	bd10      	pop	{r4, pc}
341875f4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341875f8:	d173      	bne.n	341876e2 <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
341875fa:	f7fd fdc7 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
341875fe:	fbb0 f0f4 	udiv	r0, r0, r4
34187602:	bd10      	pop	{r4, pc}
34187604:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187608:	d171      	bne.n	341876ee <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
3418760a:	f7fd fdbf 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
3418760e:	fbb0 f0f4 	udiv	r0, r0, r4
34187612:	bd10      	pop	{r4, pc}
34187614:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187618:	d165      	bne.n	341876e6 <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
3418761a:	f7fd fdb7 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
3418761e:	fbb0 f0f4 	udiv	r0, r0, r4
34187622:	bd10      	pop	{r4, pc}
34187624:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187628:	d159      	bne.n	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
3418762a:	f7fd fdaf 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
3418762e:	fbb0 f0f4 	udiv	r0, r0, r4
34187632:	bd10      	pop	{r4, pc}
34187634:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187638:	d15b      	bne.n	341876f2 <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
3418763a:	f7fd fda7 	bl	3418518c <HAL_RCCEx_GetPLL4CLKFreq>
3418763e:	fbb0 f0f4 	udiv	r0, r0, r4
34187642:	bd10      	pop	{r4, pc}
34187644:	2000      	movs	r0, #0
34187646:	bd10      	pop	{r4, pc}
34187648:	f7fd fb72 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
3418764c:	fbb0 f0f4 	udiv	r0, r0, r4
34187650:	bd10      	pop	{r4, pc}
34187652:	2000      	movs	r0, #0
34187654:	bd10      	pop	{r4, pc}
34187656:	f7fd fb6b 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
3418765a:	fbb0 f0f4 	udiv	r0, r0, r4
3418765e:	bd10      	pop	{r4, pc}
34187660:	f7fd fcda 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187664:	fbb0 f0f4 	udiv	r0, r0, r4
34187668:	bd10      	pop	{r4, pc}
3418766a:	f7fd fcd5 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
3418766e:	fbb0 f0f4 	udiv	r0, r0, r4
34187672:	bd10      	pop	{r4, pc}
34187674:	2000      	movs	r0, #0
34187676:	bd10      	pop	{r4, pc}
34187678:	2000      	movs	r0, #0
3418767a:	bd10      	pop	{r4, pc}
3418767c:	f7fd fccc 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187680:	fbb0 f0f4 	udiv	r0, r0, r4
34187684:	bd10      	pop	{r4, pc}
34187686:	2000      	movs	r0, #0
34187688:	bd10      	pop	{r4, pc}
3418768a:	2000      	movs	r0, #0
3418768c:	bd10      	pop	{r4, pc}
3418768e:	f7fd fcc3 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
34187692:	fbb0 f0f4 	udiv	r0, r0, r4
34187696:	bd10      	pop	{r4, pc}
34187698:	f7fd fcbe 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
3418769c:	fbb0 f0f4 	udiv	r0, r0, r4
341876a0:	bd10      	pop	{r4, pc}
341876a2:	f7fd fcb9 	bl	34185018 <HAL_RCCEx_GetPLL3CLKFreq>
341876a6:	fbb0 f0f4 	udiv	r0, r0, r4
341876aa:	bd10      	pop	{r4, pc}
341876ac:	f7fd fb40 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341876b0:	fbb0 f0f4 	udiv	r0, r0, r4
341876b4:	bd10      	pop	{r4, pc}
341876b6:	2000      	movs	r0, #0
341876b8:	f7ff bba5 	b.w	34186e06 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341876bc:	2000      	movs	r0, #0
341876be:	bd10      	pop	{r4, pc}
341876c0:	f7fd fb36 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341876c4:	fbb0 f0f4 	udiv	r0, r0, r4
341876c8:	bd10      	pop	{r4, pc}
341876ca:	f7fd fb31 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341876ce:	fbb0 f0f4 	udiv	r0, r0, r4
341876d2:	bd10      	pop	{r4, pc}
341876d4:	f7fd fb2c 	bl	34184d30 <HAL_RCCEx_GetPLL1CLKFreq>
341876d8:	fbb0 f0f4 	udiv	r0, r0, r4
341876dc:	bd10      	pop	{r4, pc}
341876de:	2000      	movs	r0, #0
341876e0:	bd10      	pop	{r4, pc}
341876e2:	2000      	movs	r0, #0
341876e4:	bd10      	pop	{r4, pc}
341876e6:	2000      	movs	r0, #0
341876e8:	bd10      	pop	{r4, pc}
341876ea:	2000      	movs	r0, #0
341876ec:	bd10      	pop	{r4, pc}
341876ee:	2000      	movs	r0, #0
341876f0:	bd10      	pop	{r4, pc}
341876f2:	2000      	movs	r0, #0
341876f4:	bd10      	pop	{r4, pc}
341876f6:	f7fb fa95 	bl	34182c24 <HAL_RCC_GetSysClockFreq>
341876fa:	4b06      	ldr	r3, [pc, #24]	@ (34187714 <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
341876fc:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341876fe:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187702:	40d8      	lsrs	r0, r3
34187704:	bd10      	pop	{r4, pc}
34187706:	bf00      	nop
34187708:	00bb8000 	.word	0x00bb8000
3418770c:	02dc6c00 	.word	0x02dc6c00
34187710:	003d0900 	.word	0x003d0900
34187714:	56028000 	.word	0x56028000

34187718 <HAL_UART_Transmit>:
34187718:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418771c:	4698      	mov	r8, r3
3418771e:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187722:	2b20      	cmp	r3, #32
34187724:	d16d      	bne.n	34187802 <HAL_UART_Transmit+0xea>
34187726:	460f      	mov	r7, r1
34187728:	b109      	cbz	r1, 3418772e <HAL_UART_Transmit+0x16>
3418772a:	4616      	mov	r6, r2
3418772c:	b912      	cbnz	r2, 34187734 <HAL_UART_Transmit+0x1c>
3418772e:	2001      	movs	r0, #1
34187730:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187734:	2321      	movs	r3, #33	@ 0x21
34187736:	f04f 0900 	mov.w	r9, #0
3418773a:	4604      	mov	r4, r0
3418773c:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
34187740:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
34187744:	f7fa f80a 	bl	3418175c <HAL_GetTick>
34187748:	68a3      	ldr	r3, [r4, #8]
3418774a:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
3418774e:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
34187752:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
34187756:	4605      	mov	r5, r0
34187758:	464e      	mov	r6, r9
3418775a:	d055      	beq.n	34187808 <HAL_UART_Transmit+0xf0>
3418775c:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187760:	6823      	ldr	r3, [r4, #0]
34187762:	b292      	uxth	r2, r2
34187764:	b342      	cbz	r2, 341877b8 <HAL_UART_Transmit+0xa0>
34187766:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
3418776a:	d03d      	beq.n	341877e8 <HAL_UART_Transmit+0xd0>
3418776c:	f1b8 0f00 	cmp.w	r8, #0
34187770:	d057      	beq.n	34187822 <HAL_UART_Transmit+0x10a>
34187772:	69da      	ldr	r2, [r3, #28]
34187774:	0612      	lsls	r2, r2, #24
34187776:	d409      	bmi.n	3418778c <HAL_UART_Transmit+0x74>
34187778:	f7f9 fff0 	bl	3418175c <HAL_GetTick>
3418777c:	1b40      	subs	r0, r0, r5
3418777e:	4580      	cmp	r8, r0
34187780:	d354      	bcc.n	3418782c <HAL_UART_Transmit+0x114>
34187782:	6823      	ldr	r3, [r4, #0]
34187784:	681a      	ldr	r2, [r3, #0]
34187786:	69da      	ldr	r2, [r3, #28]
34187788:	0612      	lsls	r2, r2, #24
3418778a:	d5f5      	bpl.n	34187778 <HAL_UART_Transmit+0x60>
3418778c:	2f00      	cmp	r7, #0
3418778e:	d032      	beq.n	341877f6 <HAL_UART_Transmit+0xde>
34187790:	f817 2b01 	ldrb.w	r2, [r7], #1
34187794:	629a      	str	r2, [r3, #40]	@ 0x28
34187796:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
3418779a:	f002 0221 	and.w	r2, r2, #33	@ 0x21
3418779e:	2a21      	cmp	r2, #33	@ 0x21
341877a0:	d1c5      	bne.n	3418772e <HAL_UART_Transmit+0x16>
341877a2:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
341877a6:	3a01      	subs	r2, #1
341877a8:	b292      	uxth	r2, r2
341877aa:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
341877ae:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
341877b2:	b292      	uxth	r2, r2
341877b4:	2a00      	cmp	r2, #0
341877b6:	d1d6      	bne.n	34187766 <HAL_UART_Transmit+0x4e>
341877b8:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
341877bc:	d02a      	beq.n	34187814 <HAL_UART_Transmit+0xfc>
341877be:	f1b8 0f00 	cmp.w	r8, #0
341877c2:	d039      	beq.n	34187838 <HAL_UART_Transmit+0x120>
341877c4:	69db      	ldr	r3, [r3, #28]
341877c6:	0659      	lsls	r1, r3, #25
341877c8:	d409      	bmi.n	341877de <HAL_UART_Transmit+0xc6>
341877ca:	f7f9 ffc7 	bl	3418175c <HAL_GetTick>
341877ce:	1b43      	subs	r3, r0, r5
341877d0:	4598      	cmp	r8, r3
341877d2:	d32b      	bcc.n	3418782c <HAL_UART_Transmit+0x114>
341877d4:	6823      	ldr	r3, [r4, #0]
341877d6:	681a      	ldr	r2, [r3, #0]
341877d8:	69db      	ldr	r3, [r3, #28]
341877da:	0659      	lsls	r1, r3, #25
341877dc:	d5f5      	bpl.n	341877ca <HAL_UART_Transmit+0xb2>
341877de:	2320      	movs	r3, #32
341877e0:	2000      	movs	r0, #0
341877e2:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341877e6:	e7a3      	b.n	34187730 <HAL_UART_Transmit+0x18>
341877e8:	69da      	ldr	r2, [r3, #28]
341877ea:	0610      	lsls	r0, r2, #24
341877ec:	d4ce      	bmi.n	3418778c <HAL_UART_Transmit+0x74>
341877ee:	69da      	ldr	r2, [r3, #28]
341877f0:	0610      	lsls	r0, r2, #24
341877f2:	d5f9      	bpl.n	341877e8 <HAL_UART_Transmit+0xd0>
341877f4:	e7ca      	b.n	3418778c <HAL_UART_Transmit+0x74>
341877f6:	f836 2b02 	ldrh.w	r2, [r6], #2
341877fa:	f3c2 0208 	ubfx	r2, r2, #0, #9
341877fe:	629a      	str	r2, [r3, #40]	@ 0x28
34187800:	e7c9      	b.n	34187796 <HAL_UART_Transmit+0x7e>
34187802:	2002      	movs	r0, #2
34187804:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187808:	6923      	ldr	r3, [r4, #16]
3418780a:	2b00      	cmp	r3, #0
3418780c:	d1a6      	bne.n	3418775c <HAL_UART_Transmit+0x44>
3418780e:	463e      	mov	r6, r7
34187810:	461f      	mov	r7, r3
34187812:	e7a3      	b.n	3418775c <HAL_UART_Transmit+0x44>
34187814:	69da      	ldr	r2, [r3, #28]
34187816:	0652      	lsls	r2, r2, #25
34187818:	d4e1      	bmi.n	341877de <HAL_UART_Transmit+0xc6>
3418781a:	69da      	ldr	r2, [r3, #28]
3418781c:	0652      	lsls	r2, r2, #25
3418781e:	d4de      	bmi.n	341877de <HAL_UART_Transmit+0xc6>
34187820:	e7f8      	b.n	34187814 <HAL_UART_Transmit+0xfc>
34187822:	69da      	ldr	r2, [r3, #28]
34187824:	0611      	lsls	r1, r2, #24
34187826:	d4b1      	bmi.n	3418778c <HAL_UART_Transmit+0x74>
34187828:	f7f9 ff98 	bl	3418175c <HAL_GetTick>
3418782c:	2320      	movs	r3, #32
3418782e:	2003      	movs	r0, #3
34187830:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187834:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187838:	69db      	ldr	r3, [r3, #28]
3418783a:	065b      	lsls	r3, r3, #25
3418783c:	d5f4      	bpl.n	34187828 <HAL_UART_Transmit+0x110>
3418783e:	e7ce      	b.n	341877de <HAL_UART_Transmit+0xc6>

34187840 <UART_AdvFeatureConfig>:
34187840:	6a83      	ldr	r3, [r0, #40]	@ 0x28
34187842:	b410      	push	{r4}
34187844:	071a      	lsls	r2, r3, #28
34187846:	d506      	bpl.n	34187856 <UART_AdvFeatureConfig+0x16>
34187848:	6801      	ldr	r1, [r0, #0]
3418784a:	6b84      	ldr	r4, [r0, #56]	@ 0x38
3418784c:	684a      	ldr	r2, [r1, #4]
3418784e:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
34187852:	4322      	orrs	r2, r4
34187854:	604a      	str	r2, [r1, #4]
34187856:	07dc      	lsls	r4, r3, #31
34187858:	d506      	bpl.n	34187868 <UART_AdvFeatureConfig+0x28>
3418785a:	6801      	ldr	r1, [r0, #0]
3418785c:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
3418785e:	684a      	ldr	r2, [r1, #4]
34187860:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
34187864:	4322      	orrs	r2, r4
34187866:	604a      	str	r2, [r1, #4]
34187868:	0799      	lsls	r1, r3, #30
3418786a:	d506      	bpl.n	3418787a <UART_AdvFeatureConfig+0x3a>
3418786c:	6801      	ldr	r1, [r0, #0]
3418786e:	6b04      	ldr	r4, [r0, #48]	@ 0x30
34187870:	684a      	ldr	r2, [r1, #4]
34187872:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34187876:	4322      	orrs	r2, r4
34187878:	604a      	str	r2, [r1, #4]
3418787a:	075a      	lsls	r2, r3, #29
3418787c:	d506      	bpl.n	3418788c <UART_AdvFeatureConfig+0x4c>
3418787e:	6801      	ldr	r1, [r0, #0]
34187880:	6b44      	ldr	r4, [r0, #52]	@ 0x34
34187882:	684a      	ldr	r2, [r1, #4]
34187884:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
34187888:	4322      	orrs	r2, r4
3418788a:	604a      	str	r2, [r1, #4]
3418788c:	06dc      	lsls	r4, r3, #27
3418788e:	d506      	bpl.n	3418789e <UART_AdvFeatureConfig+0x5e>
34187890:	6801      	ldr	r1, [r0, #0]
34187892:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
34187894:	688a      	ldr	r2, [r1, #8]
34187896:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
3418789a:	4322      	orrs	r2, r4
3418789c:	608a      	str	r2, [r1, #8]
3418789e:	0699      	lsls	r1, r3, #26
341878a0:	d506      	bpl.n	341878b0 <UART_AdvFeatureConfig+0x70>
341878a2:	6801      	ldr	r1, [r0, #0]
341878a4:	6c04      	ldr	r4, [r0, #64]	@ 0x40
341878a6:	688a      	ldr	r2, [r1, #8]
341878a8:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
341878ac:	4322      	orrs	r2, r4
341878ae:	608a      	str	r2, [r1, #8]
341878b0:	065a      	lsls	r2, r3, #25
341878b2:	d50a      	bpl.n	341878ca <UART_AdvFeatureConfig+0x8a>
341878b4:	6801      	ldr	r1, [r0, #0]
341878b6:	6c44      	ldr	r4, [r0, #68]	@ 0x44
341878b8:	684a      	ldr	r2, [r1, #4]
341878ba:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
341878be:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
341878c2:	ea42 0204 	orr.w	r2, r2, r4
341878c6:	604a      	str	r2, [r1, #4]
341878c8:	d00b      	beq.n	341878e2 <UART_AdvFeatureConfig+0xa2>
341878ca:	061b      	lsls	r3, r3, #24
341878cc:	d506      	bpl.n	341878dc <UART_AdvFeatureConfig+0x9c>
341878ce:	6802      	ldr	r2, [r0, #0]
341878d0:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
341878d2:	6853      	ldr	r3, [r2, #4]
341878d4:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
341878d8:	430b      	orrs	r3, r1
341878da:	6053      	str	r3, [r2, #4]
341878dc:	f85d 4b04 	ldr.w	r4, [sp], #4
341878e0:	4770      	bx	lr
341878e2:	684a      	ldr	r2, [r1, #4]
341878e4:	6c84      	ldr	r4, [r0, #72]	@ 0x48
341878e6:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
341878ea:	4322      	orrs	r2, r4
341878ec:	604a      	str	r2, [r1, #4]
341878ee:	e7ec      	b.n	341878ca <UART_AdvFeatureConfig+0x8a>

341878f0 <UART_CheckIdleState>:
341878f0:	b538      	push	{r3, r4, r5, lr}
341878f2:	2300      	movs	r3, #0
341878f4:	4604      	mov	r4, r0
341878f6:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
341878fa:	f7f9 ff2f 	bl	3418175c <HAL_GetTick>
341878fe:	6821      	ldr	r1, [r4, #0]
34187900:	4605      	mov	r5, r0
34187902:	680b      	ldr	r3, [r1, #0]
34187904:	071b      	lsls	r3, r3, #28
34187906:	d40f      	bmi.n	34187928 <UART_CheckIdleState+0x38>
34187908:	680b      	ldr	r3, [r1, #0]
3418790a:	075a      	lsls	r2, r3, #29
3418790c:	d431      	bmi.n	34187972 <UART_CheckIdleState+0x82>
3418790e:	2300      	movs	r3, #0
34187910:	2220      	movs	r2, #32
34187912:	4618      	mov	r0, r3
34187914:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
34187918:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
3418791c:	66e3      	str	r3, [r4, #108]	@ 0x6c
3418791e:	6723      	str	r3, [r4, #112]	@ 0x70
34187920:	2300      	movs	r3, #0
34187922:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
34187926:	bd38      	pop	{r3, r4, r5, pc}
34187928:	69cb      	ldr	r3, [r1, #28]
3418792a:	0298      	lsls	r0, r3, #10
3418792c:	d4ec      	bmi.n	34187908 <UART_CheckIdleState+0x18>
3418792e:	e00b      	b.n	34187948 <UART_CheckIdleState+0x58>
34187930:	681a      	ldr	r2, [r3, #0]
34187932:	0752      	lsls	r2, r2, #29
34187934:	d505      	bpl.n	34187942 <UART_CheckIdleState+0x52>
34187936:	69da      	ldr	r2, [r3, #28]
34187938:	0710      	lsls	r0, r2, #28
3418793a:	d44b      	bmi.n	341879d4 <UART_CheckIdleState+0xe4>
3418793c:	69da      	ldr	r2, [r3, #28]
3418793e:	0512      	lsls	r2, r2, #20
34187940:	d476      	bmi.n	34187a30 <UART_CheckIdleState+0x140>
34187942:	69db      	ldr	r3, [r3, #28]
34187944:	0298      	lsls	r0, r3, #10
34187946:	d4df      	bmi.n	34187908 <UART_CheckIdleState+0x18>
34187948:	f7f9 ff08 	bl	3418175c <HAL_GetTick>
3418794c:	6823      	ldr	r3, [r4, #0]
3418794e:	1b42      	subs	r2, r0, r5
34187950:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
34187954:	4619      	mov	r1, r3
34187956:	d3eb      	bcc.n	34187930 <UART_CheckIdleState+0x40>
34187958:	e853 2f00 	ldrex	r2, [r3]
3418795c:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
34187960:	e843 2100 	strex	r1, r2, [r3]
34187964:	2900      	cmp	r1, #0
34187966:	d1f7      	bne.n	34187958 <UART_CheckIdleState+0x68>
34187968:	2320      	movs	r3, #32
3418796a:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418796e:	2003      	movs	r0, #3
34187970:	e7d6      	b.n	34187920 <UART_CheckIdleState+0x30>
34187972:	69cb      	ldr	r3, [r1, #28]
34187974:	025b      	lsls	r3, r3, #9
34187976:	d4ca      	bmi.n	3418790e <UART_CheckIdleState+0x1e>
34187978:	e00d      	b.n	34187996 <UART_CheckIdleState+0xa6>
3418797a:	681a      	ldr	r2, [r3, #0]
3418797c:	0750      	lsls	r0, r2, #29
3418797e:	d507      	bpl.n	34187990 <UART_CheckIdleState+0xa0>
34187980:	69da      	ldr	r2, [r3, #28]
34187982:	0711      	lsls	r1, r2, #28
34187984:	f100 8082 	bmi.w	34187a8c <UART_CheckIdleState+0x19c>
34187988:	69da      	ldr	r2, [r3, #28]
3418798a:	0512      	lsls	r2, r2, #20
3418798c:	f100 80ac 	bmi.w	34187ae8 <UART_CheckIdleState+0x1f8>
34187990:	69db      	ldr	r3, [r3, #28]
34187992:	025b      	lsls	r3, r3, #9
34187994:	d4bb      	bmi.n	3418790e <UART_CheckIdleState+0x1e>
34187996:	f7f9 fee1 	bl	3418175c <HAL_GetTick>
3418799a:	1b43      	subs	r3, r0, r5
3418799c:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
341879a0:	6823      	ldr	r3, [r4, #0]
341879a2:	d3ea      	bcc.n	3418797a <UART_CheckIdleState+0x8a>
341879a4:	e853 2f00 	ldrex	r2, [r3]
341879a8:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341879ac:	e843 2100 	strex	r1, r2, [r3]
341879b0:	2900      	cmp	r1, #0
341879b2:	d1f7      	bne.n	341879a4 <UART_CheckIdleState+0xb4>
341879b4:	f103 0208 	add.w	r2, r3, #8
341879b8:	e852 2f00 	ldrex	r2, [r2]
341879bc:	f022 0201 	bic.w	r2, r2, #1
341879c0:	f103 0008 	add.w	r0, r3, #8
341879c4:	e840 2100 	strex	r1, r2, [r0]
341879c8:	2900      	cmp	r1, #0
341879ca:	d1f3      	bne.n	341879b4 <UART_CheckIdleState+0xc4>
341879cc:	2320      	movs	r3, #32
341879ce:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
341879d2:	e7cc      	b.n	3418796e <UART_CheckIdleState+0x7e>
341879d4:	2208      	movs	r2, #8
341879d6:	621a      	str	r2, [r3, #32]
341879d8:	e853 2f00 	ldrex	r2, [r3]
341879dc:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341879e0:	e843 2100 	strex	r1, r2, [r3]
341879e4:	2900      	cmp	r1, #0
341879e6:	d1f7      	bne.n	341879d8 <UART_CheckIdleState+0xe8>
341879e8:	4856      	ldr	r0, [pc, #344]	@ (34187b44 <UART_CheckIdleState+0x254>)
341879ea:	f103 0208 	add.w	r2, r3, #8
341879ee:	e852 2f00 	ldrex	r2, [r2]
341879f2:	4002      	ands	r2, r0
341879f4:	f103 0508 	add.w	r5, r3, #8
341879f8:	e845 2100 	strex	r1, r2, [r5]
341879fc:	2900      	cmp	r1, #0
341879fe:	d1f4      	bne.n	341879ea <UART_CheckIdleState+0xfa>
34187a00:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187a02:	2a01      	cmp	r2, #1
34187a04:	d00b      	beq.n	34187a1e <UART_CheckIdleState+0x12e>
34187a06:	2200      	movs	r2, #0
34187a08:	2020      	movs	r0, #32
34187a0a:	2108      	movs	r1, #8
34187a0c:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34187a10:	6762      	str	r2, [r4, #116]	@ 0x74
34187a12:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187a14:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187a18:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187a1c:	e79c      	b.n	34187958 <UART_CheckIdleState+0x68>
34187a1e:	e853 2f00 	ldrex	r2, [r3]
34187a22:	f022 0210 	bic.w	r2, r2, #16
34187a26:	e843 2100 	strex	r1, r2, [r3]
34187a2a:	2900      	cmp	r1, #0
34187a2c:	d1f7      	bne.n	34187a1e <UART_CheckIdleState+0x12e>
34187a2e:	e7ea      	b.n	34187a06 <UART_CheckIdleState+0x116>
34187a30:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34187a34:	621a      	str	r2, [r3, #32]
34187a36:	e853 2f00 	ldrex	r2, [r3]
34187a3a:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187a3e:	e843 2100 	strex	r1, r2, [r3]
34187a42:	2900      	cmp	r1, #0
34187a44:	d1f7      	bne.n	34187a36 <UART_CheckIdleState+0x146>
34187a46:	483f      	ldr	r0, [pc, #252]	@ (34187b44 <UART_CheckIdleState+0x254>)
34187a48:	f103 0208 	add.w	r2, r3, #8
34187a4c:	e852 2f00 	ldrex	r2, [r2]
34187a50:	4002      	ands	r2, r0
34187a52:	f103 0508 	add.w	r5, r3, #8
34187a56:	e845 2100 	strex	r1, r2, [r5]
34187a5a:	2900      	cmp	r1, #0
34187a5c:	d1f4      	bne.n	34187a48 <UART_CheckIdleState+0x158>
34187a5e:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187a60:	2a01      	cmp	r2, #1
34187a62:	d00a      	beq.n	34187a7a <UART_CheckIdleState+0x18a>
34187a64:	2200      	movs	r2, #0
34187a66:	2120      	movs	r1, #32
34187a68:	6762      	str	r2, [r4, #116]	@ 0x74
34187a6a:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34187a6e:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187a72:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187a74:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187a78:	e76e      	b.n	34187958 <UART_CheckIdleState+0x68>
34187a7a:	e853 2f00 	ldrex	r2, [r3]
34187a7e:	f022 0210 	bic.w	r2, r2, #16
34187a82:	e843 2100 	strex	r1, r2, [r3]
34187a86:	2900      	cmp	r1, #0
34187a88:	d1f7      	bne.n	34187a7a <UART_CheckIdleState+0x18a>
34187a8a:	e7eb      	b.n	34187a64 <UART_CheckIdleState+0x174>
34187a8c:	2208      	movs	r2, #8
34187a8e:	621a      	str	r2, [r3, #32]
34187a90:	e853 2f00 	ldrex	r2, [r3]
34187a94:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187a98:	e843 2100 	strex	r1, r2, [r3]
34187a9c:	2900      	cmp	r1, #0
34187a9e:	d1f7      	bne.n	34187a90 <UART_CheckIdleState+0x1a0>
34187aa0:	4828      	ldr	r0, [pc, #160]	@ (34187b44 <UART_CheckIdleState+0x254>)
34187aa2:	f103 0208 	add.w	r2, r3, #8
34187aa6:	e852 2f00 	ldrex	r2, [r2]
34187aaa:	4002      	ands	r2, r0
34187aac:	f103 0508 	add.w	r5, r3, #8
34187ab0:	e845 2100 	strex	r1, r2, [r5]
34187ab4:	2900      	cmp	r1, #0
34187ab6:	d1f4      	bne.n	34187aa2 <UART_CheckIdleState+0x1b2>
34187ab8:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187aba:	2a01      	cmp	r2, #1
34187abc:	d00b      	beq.n	34187ad6 <UART_CheckIdleState+0x1e6>
34187abe:	2200      	movs	r2, #0
34187ac0:	2020      	movs	r0, #32
34187ac2:	2108      	movs	r1, #8
34187ac4:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34187ac8:	6762      	str	r2, [r4, #116]	@ 0x74
34187aca:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187acc:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187ad0:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187ad4:	e766      	b.n	341879a4 <UART_CheckIdleState+0xb4>
34187ad6:	e853 2f00 	ldrex	r2, [r3]
34187ada:	f022 0210 	bic.w	r2, r2, #16
34187ade:	e843 2100 	strex	r1, r2, [r3]
34187ae2:	2900      	cmp	r1, #0
34187ae4:	d1f7      	bne.n	34187ad6 <UART_CheckIdleState+0x1e6>
34187ae6:	e7ea      	b.n	34187abe <UART_CheckIdleState+0x1ce>
34187ae8:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34187aec:	621a      	str	r2, [r3, #32]
34187aee:	e853 2f00 	ldrex	r2, [r3]
34187af2:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187af6:	e843 2100 	strex	r1, r2, [r3]
34187afa:	2900      	cmp	r1, #0
34187afc:	d1f7      	bne.n	34187aee <UART_CheckIdleState+0x1fe>
34187afe:	4811      	ldr	r0, [pc, #68]	@ (34187b44 <UART_CheckIdleState+0x254>)
34187b00:	f103 0208 	add.w	r2, r3, #8
34187b04:	e852 2f00 	ldrex	r2, [r2]
34187b08:	4002      	ands	r2, r0
34187b0a:	f103 0508 	add.w	r5, r3, #8
34187b0e:	e845 2100 	strex	r1, r2, [r5]
34187b12:	2900      	cmp	r1, #0
34187b14:	d1f4      	bne.n	34187b00 <UART_CheckIdleState+0x210>
34187b16:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187b18:	2a01      	cmp	r2, #1
34187b1a:	d00a      	beq.n	34187b32 <UART_CheckIdleState+0x242>
34187b1c:	2200      	movs	r2, #0
34187b1e:	2120      	movs	r1, #32
34187b20:	6762      	str	r2, [r4, #116]	@ 0x74
34187b22:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34187b26:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187b2a:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187b2c:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187b30:	e738      	b.n	341879a4 <UART_CheckIdleState+0xb4>
34187b32:	e853 2f00 	ldrex	r2, [r3]
34187b36:	f022 0210 	bic.w	r2, r2, #16
34187b3a:	e843 2100 	strex	r1, r2, [r3]
34187b3e:	2900      	cmp	r1, #0
34187b40:	d1f7      	bne.n	34187b32 <UART_CheckIdleState+0x242>
34187b42:	e7eb      	b.n	34187b1c <UART_CheckIdleState+0x22c>
34187b44:	effffffe 	.word	0xeffffffe

34187b48 <HAL_UART_Init>:
34187b48:	2800      	cmp	r0, #0
34187b4a:	f000 80e2 	beq.w	34187d12 <HAL_UART_Init+0x1ca>
34187b4e:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187b52:	b570      	push	{r4, r5, r6, lr}
34187b54:	4604      	mov	r4, r0
34187b56:	2b00      	cmp	r3, #0
34187b58:	d061      	beq.n	34187c1e <HAL_UART_Init+0xd6>
34187b5a:	2324      	movs	r3, #36	@ 0x24
34187b5c:	6825      	ldr	r5, [r4, #0]
34187b5e:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187b62:	682b      	ldr	r3, [r5, #0]
34187b64:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34187b66:	f023 0301 	bic.w	r3, r3, #1
34187b6a:	602b      	str	r3, [r5, #0]
34187b6c:	2a00      	cmp	r2, #0
34187b6e:	d152      	bne.n	34187c16 <HAL_UART_Init+0xce>
34187b70:	6926      	ldr	r6, [r4, #16]
34187b72:	68a3      	ldr	r3, [r4, #8]
34187b74:	6961      	ldr	r1, [r4, #20]
34187b76:	4333      	orrs	r3, r6
34187b78:	6828      	ldr	r0, [r5, #0]
34187b7a:	69e2      	ldr	r2, [r4, #28]
34187b7c:	430b      	orrs	r3, r1
34187b7e:	499a      	ldr	r1, [pc, #616]	@ (34187de8 <HAL_UART_Init+0x2a0>)
34187b80:	4313      	orrs	r3, r2
34187b82:	4001      	ands	r1, r0
34187b84:	430b      	orrs	r3, r1
34187b86:	602b      	str	r3, [r5, #0]
34187b88:	686b      	ldr	r3, [r5, #4]
34187b8a:	68e0      	ldr	r0, [r4, #12]
34187b8c:	4997      	ldr	r1, [pc, #604]	@ (34187dec <HAL_UART_Init+0x2a4>)
34187b8e:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
34187b92:	4303      	orrs	r3, r0
34187b94:	428d      	cmp	r5, r1
34187b96:	606b      	str	r3, [r5, #4]
34187b98:	6a66      	ldr	r6, [r4, #36]	@ 0x24
34187b9a:	69a3      	ldr	r3, [r4, #24]
34187b9c:	f000 8113 	beq.w	34187dc6 <HAL_UART_Init+0x27e>
34187ba0:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
34187ba4:	428d      	cmp	r5, r1
34187ba6:	f000 80b9 	beq.w	34187d1c <HAL_UART_Init+0x1d4>
34187baa:	68a9      	ldr	r1, [r5, #8]
34187bac:	6a20      	ldr	r0, [r4, #32]
34187bae:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
34187bb2:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
34187bb6:	4303      	orrs	r3, r0
34187bb8:	430b      	orrs	r3, r1
34187bba:	60ab      	str	r3, [r5, #8]
34187bbc:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187bbe:	498c      	ldr	r1, [pc, #560]	@ (34187df0 <HAL_UART_Init+0x2a8>)
34187bc0:	f023 030f 	bic.w	r3, r3, #15
34187bc4:	4333      	orrs	r3, r6
34187bc6:	428d      	cmp	r5, r1
34187bc8:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187bca:	d02d      	beq.n	34187c28 <HAL_UART_Init+0xe0>
34187bcc:	4b89      	ldr	r3, [pc, #548]	@ (34187df4 <HAL_UART_Init+0x2ac>)
34187bce:	429d      	cmp	r5, r3
34187bd0:	d065      	beq.n	34187c9e <HAL_UART_Init+0x156>
34187bd2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187bd6:	429d      	cmp	r5, r3
34187bd8:	f000 8098 	beq.w	34187d0c <HAL_UART_Init+0x1c4>
34187bdc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187be0:	429d      	cmp	r5, r3
34187be2:	f000 8088 	beq.w	34187cf6 <HAL_UART_Init+0x1ae>
34187be6:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
34187bea:	f000 8094 	beq.w	34187d16 <HAL_UART_Init+0x1ce>
34187bee:	4b82      	ldr	r3, [pc, #520]	@ (34187df8 <HAL_UART_Init+0x2b0>)
34187bf0:	429d      	cmp	r5, r3
34187bf2:	f000 80da 	beq.w	34187daa <HAL_UART_Init+0x262>
34187bf6:	4b81      	ldr	r3, [pc, #516]	@ (34187dfc <HAL_UART_Init+0x2b4>)
34187bf8:	429d      	cmp	r5, r3
34187bfa:	f000 80cc 	beq.w	34187d96 <HAL_UART_Init+0x24e>
34187bfe:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187c02:	429d      	cmp	r5, r3
34187c04:	f000 80d4 	beq.w	34187db0 <HAL_UART_Init+0x268>
34187c08:	4b7d      	ldr	r3, [pc, #500]	@ (34187e00 <HAL_UART_Init+0x2b8>)
34187c0a:	429d      	cmp	r5, r3
34187c0c:	f040 80d3 	bne.w	34187db6 <HAL_UART_Init+0x26e>
34187c10:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
34187c14:	e00a      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187c16:	4620      	mov	r0, r4
34187c18:	f7ff fe12 	bl	34187840 <UART_AdvFeatureConfig>
34187c1c:	e7a8      	b.n	34187b70 <HAL_UART_Init+0x28>
34187c1e:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
34187c22:	f000 f9dd 	bl	34187fe0 <HAL_UART_MspInit>
34187c26:	e798      	b.n	34187b5a <HAL_UART_Init+0x12>
34187c28:	f44f 7180 	mov.w	r1, #256	@ 0x100
34187c2c:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187c30:	f04f 0000 	mov.w	r0, #0
34187c34:	d03a      	beq.n	34187cac <HAL_UART_Init+0x164>
34187c36:	f7fe fcf3 	bl	34186620 <HAL_RCCEx_GetPeriphCLKFreq>
34187c3a:	b1c8      	cbz	r0, 34187c70 <HAL_UART_Init+0x128>
34187c3c:	4a71      	ldr	r2, [pc, #452]	@ (34187e04 <HAL_UART_Init+0x2bc>)
34187c3e:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187c40:	6863      	ldr	r3, [r4, #4]
34187c42:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187c46:	f64f 72ef 	movw	r2, #65519	@ 0xffef
34187c4a:	fbb0 f0f1 	udiv	r0, r0, r1
34187c4e:	eb00 0053 	add.w	r0, r0, r3, lsr #1
34187c52:	fbb0 f0f3 	udiv	r0, r0, r3
34187c56:	f1a0 0310 	sub.w	r3, r0, #16
34187c5a:	4293      	cmp	r3, r2
34187c5c:	d84e      	bhi.n	34187cfc <HAL_UART_Init+0x1b4>
34187c5e:	2200      	movs	r2, #0
34187c60:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
34187c64:	6823      	ldr	r3, [r4, #0]
34187c66:	60d8      	str	r0, [r3, #12]
34187c68:	6762      	str	r2, [r4, #116]	@ 0x74
34187c6a:	66a1      	str	r1, [r4, #104]	@ 0x68
34187c6c:	67a2      	str	r2, [r4, #120]	@ 0x78
34187c6e:	e005      	b.n	34187c7c <HAL_UART_Init+0x134>
34187c70:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187c74:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187c78:	6823      	ldr	r3, [r4, #0]
34187c7a:	66a2      	str	r2, [r4, #104]	@ 0x68
34187c7c:	685a      	ldr	r2, [r3, #4]
34187c7e:	4620      	mov	r0, r4
34187c80:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34187c84:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
34187c88:	605a      	str	r2, [r3, #4]
34187c8a:	689a      	ldr	r2, [r3, #8]
34187c8c:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
34187c90:	609a      	str	r2, [r3, #8]
34187c92:	681a      	ldr	r2, [r3, #0]
34187c94:	f042 0201 	orr.w	r2, r2, #1
34187c98:	601a      	str	r2, [r3, #0]
34187c9a:	f7ff be29 	b.w	341878f0 <UART_CheckIdleState>
34187c9e:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187ca2:	f44f 7100 	mov.w	r1, #512	@ 0x200
34187ca6:	f04f 0000 	mov.w	r0, #0
34187caa:	d1c4      	bne.n	34187c36 <HAL_UART_Init+0xee>
34187cac:	f7fe fcb8 	bl	34186620 <HAL_RCCEx_GetPeriphCLKFreq>
34187cb0:	2800      	cmp	r0, #0
34187cb2:	d0dd      	beq.n	34187c70 <HAL_UART_Init+0x128>
34187cb4:	4a53      	ldr	r2, [pc, #332]	@ (34187e04 <HAL_UART_Init+0x2bc>)
34187cb6:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187cb8:	6863      	ldr	r3, [r4, #4]
34187cba:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187cbe:	085a      	lsrs	r2, r3, #1
34187cc0:	fbb0 f0f1 	udiv	r0, r0, r1
34187cc4:	eb02 0240 	add.w	r2, r2, r0, lsl #1
34187cc8:	fbb2 f2f3 	udiv	r2, r2, r3
34187ccc:	f64f 71ef 	movw	r1, #65519	@ 0xffef
34187cd0:	f1a2 0310 	sub.w	r3, r2, #16
34187cd4:	428b      	cmp	r3, r1
34187cd6:	d811      	bhi.n	34187cfc <HAL_UART_Init+0x1b4>
34187cd8:	2000      	movs	r0, #0
34187cda:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
34187cde:	f022 010f 	bic.w	r1, r2, #15
34187ce2:	6823      	ldr	r3, [r4, #0]
34187ce4:	b289      	uxth	r1, r1
34187ce6:	f3c2 0242 	ubfx	r2, r2, #1, #3
34187cea:	430a      	orrs	r2, r1
34187cec:	60da      	str	r2, [r3, #12]
34187cee:	6760      	str	r0, [r4, #116]	@ 0x74
34187cf0:	66a5      	str	r5, [r4, #104]	@ 0x68
34187cf2:	67a0      	str	r0, [r4, #120]	@ 0x78
34187cf4:	e7c2      	b.n	34187c7c <HAL_UART_Init+0x134>
34187cf6:	f44f 6100 	mov.w	r1, #2048	@ 0x800
34187cfa:	e797      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187cfc:	2300      	movs	r3, #0
34187cfe:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187d02:	2001      	movs	r0, #1
34187d04:	6763      	str	r3, [r4, #116]	@ 0x74
34187d06:	66a2      	str	r2, [r4, #104]	@ 0x68
34187d08:	67a3      	str	r3, [r4, #120]	@ 0x78
34187d0a:	bd70      	pop	{r4, r5, r6, pc}
34187d0c:	f44f 6180 	mov.w	r1, #1024	@ 0x400
34187d10:	e78c      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187d12:	2001      	movs	r0, #1
34187d14:	4770      	bx	lr
34187d16:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
34187d1a:	e787      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187d1c:	2000      	movs	r0, #0
34187d1e:	2100      	movs	r1, #0
34187d20:	68aa      	ldr	r2, [r5, #8]
34187d22:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187d26:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187d2a:	431a      	orrs	r2, r3
34187d2c:	60aa      	str	r2, [r5, #8]
34187d2e:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187d30:	f023 030f 	bic.w	r3, r3, #15
34187d34:	4333      	orrs	r3, r6
34187d36:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187d38:	f7fe fc72 	bl	34186620 <HAL_RCCEx_GetPeriphCLKFreq>
34187d3c:	b370      	cbz	r0, 34187d9c <HAL_UART_Init+0x254>
34187d3e:	4b31      	ldr	r3, [pc, #196]	@ (34187e04 <HAL_UART_Init+0x2bc>)
34187d40:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34187d42:	6865      	ldr	r5, [r4, #4]
34187d44:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
34187d48:	eb05 0345 	add.w	r3, r5, r5, lsl #1
34187d4c:	fbb0 f1f2 	udiv	r1, r0, r2
34187d50:	4299      	cmp	r1, r3
34187d52:	d3d3      	bcc.n	34187cfc <HAL_UART_Init+0x1b4>
34187d54:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
34187d58:	d8d0      	bhi.n	34187cfc <HAL_UART_Init+0x1b4>
34187d5a:	2300      	movs	r3, #0
34187d5c:	4619      	mov	r1, r3
34187d5e:	f7f8 fd17 	bl	34180790 <__aeabi_uldivmod>
34187d62:	0869      	lsrs	r1, r5, #1
34187d64:	4603      	mov	r3, r0
34187d66:	f44f 7680 	mov.w	r6, #256	@ 0x100
34187d6a:	4608      	mov	r0, r1
34187d6c:	2100      	movs	r1, #0
34187d6e:	462a      	mov	r2, r5
34187d70:	fbe3 0106 	umlal	r0, r1, r3, r6
34187d74:	2300      	movs	r3, #0
34187d76:	f7f8 fd0b 	bl	34180790 <__aeabi_uldivmod>
34187d7a:	4b23      	ldr	r3, [pc, #140]	@ (34187e08 <HAL_UART_Init+0x2c0>)
34187d7c:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
34187d80:	429a      	cmp	r2, r3
34187d82:	d8bb      	bhi.n	34187cfc <HAL_UART_Init+0x1b4>
34187d84:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187d88:	2100      	movs	r1, #0
34187d8a:	6823      	ldr	r3, [r4, #0]
34187d8c:	60d8      	str	r0, [r3, #12]
34187d8e:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
34187d92:	66a2      	str	r2, [r4, #104]	@ 0x68
34187d94:	e772      	b.n	34187c7c <HAL_UART_Init+0x134>
34187d96:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
34187d9a:	e747      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187d9c:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187da0:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187da4:	6823      	ldr	r3, [r4, #0]
34187da6:	66a2      	str	r2, [r4, #104]	@ 0x68
34187da8:	e768      	b.n	34187c7c <HAL_UART_Init+0x134>
34187daa:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
34187dae:	e73d      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187db0:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
34187db4:	e73a      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187db6:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
34187dba:	1a69      	subs	r1, r5, r1
34187dbc:	fab1 f181 	clz	r1, r1
34187dc0:	0949      	lsrs	r1, r1, #5
34187dc2:	0449      	lsls	r1, r1, #17
34187dc4:	e732      	b.n	34187c2c <HAL_UART_Init+0xe4>
34187dc6:	68aa      	ldr	r2, [r5, #8]
34187dc8:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
34187dcc:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187dd0:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187dd4:	431a      	orrs	r2, r3
34187dd6:	60aa      	str	r2, [r5, #8]
34187dd8:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187dda:	2100      	movs	r1, #0
34187ddc:	f023 030f 	bic.w	r3, r3, #15
34187de0:	4333      	orrs	r3, r6
34187de2:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187de4:	e7a8      	b.n	34187d38 <HAL_UART_Init+0x1f0>
34187de6:	bf00      	nop
34187de8:	cfff69f3 	.word	0xcfff69f3
34187dec:	56000c00 	.word	0x56000c00
34187df0:	52001000 	.word	0x52001000
34187df4:	50004400 	.word	0x50004400
34187df8:	52001400 	.word	0x52001400
34187dfc:	50007800 	.word	0x50007800
34187e00:	52001800 	.word	0x52001800
34187e04:	3418bbc0 	.word	0x3418bbc0
34187e08:	000ffcff 	.word	0x000ffcff

34187e0c <HAL_UARTEx_DisableFifoMode>:
34187e0c:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187e10:	2a01      	cmp	r2, #1
34187e12:	d017      	beq.n	34187e44 <HAL_UARTEx_DisableFifoMode+0x38>
34187e14:	4603      	mov	r3, r0
34187e16:	2024      	movs	r0, #36	@ 0x24
34187e18:	2100      	movs	r1, #0
34187e1a:	b430      	push	{r4, r5}
34187e1c:	2520      	movs	r5, #32
34187e1e:	681a      	ldr	r2, [r3, #0]
34187e20:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187e24:	6814      	ldr	r4, [r2, #0]
34187e26:	6810      	ldr	r0, [r2, #0]
34187e28:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
34187e2c:	f020 0001 	bic.w	r0, r0, #1
34187e30:	6010      	str	r0, [r2, #0]
34187e32:	6659      	str	r1, [r3, #100]	@ 0x64
34187e34:	6014      	str	r4, [r2, #0]
34187e36:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
34187e3a:	4608      	mov	r0, r1
34187e3c:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187e40:	bc30      	pop	{r4, r5}
34187e42:	4770      	bx	lr
34187e44:	2002      	movs	r0, #2
34187e46:	4770      	bx	lr

34187e48 <HAL_UARTEx_SetTxFifoThreshold>:
34187e48:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187e4c:	2a01      	cmp	r2, #1
34187e4e:	d038      	beq.n	34187ec2 <HAL_UARTEx_SetTxFifoThreshold+0x7a>
34187e50:	4603      	mov	r3, r0
34187e52:	2024      	movs	r0, #36	@ 0x24
34187e54:	681a      	ldr	r2, [r3, #0]
34187e56:	b570      	push	{r4, r5, r6, lr}
34187e58:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187e5c:	6814      	ldr	r4, [r2, #0]
34187e5e:	6810      	ldr	r0, [r2, #0]
34187e60:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187e62:	f020 0001 	bic.w	r0, r0, #1
34187e66:	6010      	str	r0, [r2, #0]
34187e68:	6890      	ldr	r0, [r2, #8]
34187e6a:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
34187e6e:	4301      	orrs	r1, r0
34187e70:	6091      	str	r1, [r2, #8]
34187e72:	b31d      	cbz	r5, 34187ebc <HAL_UARTEx_SetTxFifoThreshold+0x74>
34187e74:	6891      	ldr	r1, [r2, #8]
34187e76:	6890      	ldr	r0, [r2, #8]
34187e78:	4e13      	ldr	r6, [pc, #76]	@ (34187ec8 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
34187e7a:	4d14      	ldr	r5, [pc, #80]	@ (34187ecc <HAL_UARTEx_SetTxFifoThreshold+0x84>)
34187e7c:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187e80:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187e84:	f816 000e 	ldrb.w	r0, [r6, lr]
34187e88:	f816 100c 	ldrb.w	r1, [r6, ip]
34187e8c:	f815 600e 	ldrb.w	r6, [r5, lr]
34187e90:	f815 500c 	ldrb.w	r5, [r5, ip]
34187e94:	0100      	lsls	r0, r0, #4
34187e96:	0109      	lsls	r1, r1, #4
34187e98:	fbb0 f0f6 	udiv	r0, r0, r6
34187e9c:	fbb1 f1f5 	udiv	r1, r1, r5
34187ea0:	f04f 0c00 	mov.w	ip, #0
34187ea4:	2520      	movs	r5, #32
34187ea6:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187eaa:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187eae:	6014      	str	r4, [r2, #0]
34187eb0:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187eb4:	4660      	mov	r0, ip
34187eb6:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187eba:	bd70      	pop	{r4, r5, r6, pc}
34187ebc:	2101      	movs	r1, #1
34187ebe:	4608      	mov	r0, r1
34187ec0:	e7ee      	b.n	34187ea0 <HAL_UARTEx_SetTxFifoThreshold+0x58>
34187ec2:	2002      	movs	r0, #2
34187ec4:	4770      	bx	lr
34187ec6:	bf00      	nop
34187ec8:	3418bbe0 	.word	0x3418bbe0
34187ecc:	3418bbd8 	.word	0x3418bbd8

34187ed0 <HAL_UARTEx_SetRxFifoThreshold>:
34187ed0:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187ed4:	2a01      	cmp	r2, #1
34187ed6:	d038      	beq.n	34187f4a <HAL_UARTEx_SetRxFifoThreshold+0x7a>
34187ed8:	4603      	mov	r3, r0
34187eda:	2024      	movs	r0, #36	@ 0x24
34187edc:	681a      	ldr	r2, [r3, #0]
34187ede:	b570      	push	{r4, r5, r6, lr}
34187ee0:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187ee4:	6814      	ldr	r4, [r2, #0]
34187ee6:	6810      	ldr	r0, [r2, #0]
34187ee8:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187eea:	f020 0001 	bic.w	r0, r0, #1
34187eee:	6010      	str	r0, [r2, #0]
34187ef0:	6890      	ldr	r0, [r2, #8]
34187ef2:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
34187ef6:	4301      	orrs	r1, r0
34187ef8:	6091      	str	r1, [r2, #8]
34187efa:	b31d      	cbz	r5, 34187f44 <HAL_UARTEx_SetRxFifoThreshold+0x74>
34187efc:	6891      	ldr	r1, [r2, #8]
34187efe:	6890      	ldr	r0, [r2, #8]
34187f00:	4e13      	ldr	r6, [pc, #76]	@ (34187f50 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
34187f02:	4d14      	ldr	r5, [pc, #80]	@ (34187f54 <HAL_UARTEx_SetRxFifoThreshold+0x84>)
34187f04:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187f08:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187f0c:	f816 000e 	ldrb.w	r0, [r6, lr]
34187f10:	f816 100c 	ldrb.w	r1, [r6, ip]
34187f14:	f815 600e 	ldrb.w	r6, [r5, lr]
34187f18:	f815 500c 	ldrb.w	r5, [r5, ip]
34187f1c:	0100      	lsls	r0, r0, #4
34187f1e:	0109      	lsls	r1, r1, #4
34187f20:	fbb0 f0f6 	udiv	r0, r0, r6
34187f24:	fbb1 f1f5 	udiv	r1, r1, r5
34187f28:	f04f 0c00 	mov.w	ip, #0
34187f2c:	2520      	movs	r5, #32
34187f2e:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187f32:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187f36:	6014      	str	r4, [r2, #0]
34187f38:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187f3c:	4660      	mov	r0, ip
34187f3e:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187f42:	bd70      	pop	{r4, r5, r6, pc}
34187f44:	2101      	movs	r1, #1
34187f46:	4608      	mov	r0, r1
34187f48:	e7ee      	b.n	34187f28 <HAL_UARTEx_SetRxFifoThreshold+0x58>
34187f4a:	2002      	movs	r0, #2
34187f4c:	4770      	bx	lr
34187f4e:	bf00      	nop
34187f50:	3418bbe0 	.word	0x3418bbe0
34187f54:	3418bbd8 	.word	0x3418bbd8

34187f58 <BSP_LED_Init>:
34187f58:	2140      	movs	r1, #64	@ 0x40
34187f5a:	b5f0      	push	{r4, r5, r6, r7, lr}
34187f5c:	4a14      	ldr	r2, [pc, #80]	@ (34187fb0 <BSP_LED_Init+0x58>)
34187f5e:	b089      	sub	sp, #36	@ 0x24
34187f60:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
34187f64:	4603      	mov	r3, r0
34187f66:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
34187f6a:	b9d0      	cbnz	r0, 34187fa2 <BSP_LED_Init+0x4a>
34187f6c:	9200      	str	r2, [sp, #0]
34187f6e:	9a00      	ldr	r2, [sp, #0]
34187f70:	2701      	movs	r7, #1
34187f72:	2400      	movs	r4, #0
34187f74:	2203      	movs	r2, #3
34187f76:	480f      	ldr	r0, [pc, #60]	@ (34187fb4 <BSP_LED_Init+0x5c>)
34187f78:	490f      	ldr	r1, [pc, #60]	@ (34187fb8 <BSP_LED_Init+0x60>)
34187f7a:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
34187f7e:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
34187f82:	4628      	mov	r0, r5
34187f84:	a903      	add	r1, sp, #12
34187f86:	e9cd 4205 	strd	r4, r2, [sp, #20]
34187f8a:	e9cd 6703 	strd	r6, r7, [sp, #12]
34187f8e:	f7f9 fc51 	bl	34181834 <HAL_GPIO_Init>
34187f92:	4628      	mov	r0, r5
34187f94:	463a      	mov	r2, r7
34187f96:	4631      	mov	r1, r6
34187f98:	f7f9 fe46 	bl	34181c28 <HAL_GPIO_WritePin>
34187f9c:	4620      	mov	r0, r4
34187f9e:	b009      	add	sp, #36	@ 0x24
34187fa0:	bdf0      	pop	{r4, r5, r6, r7, pc}
34187fa2:	2801      	cmp	r0, #1
34187fa4:	bf0b      	itete	eq
34187fa6:	9201      	streq	r2, [sp, #4]
34187fa8:	9202      	strne	r2, [sp, #8]
34187faa:	9a01      	ldreq	r2, [sp, #4]
34187fac:	9a02      	ldrne	r2, [sp, #8]
34187fae:	e7df      	b.n	34187f70 <BSP_LED_Init+0x18>
34187fb0:	56028000 	.word	0x56028000
34187fb4:	3418bbe8 	.word	0x3418bbe8
34187fb8:	3418bbf4 	.word	0x3418bbf4

34187fbc <BSP_LED_On>:
34187fbc:	b508      	push	{r3, lr}
34187fbe:	4905      	ldr	r1, [pc, #20]	@ (34187fd4 <BSP_LED_On+0x18>)
34187fc0:	4b05      	ldr	r3, [pc, #20]	@ (34187fd8 <BSP_LED_On+0x1c>)
34187fc2:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
34187fc6:	2200      	movs	r2, #0
34187fc8:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
34187fcc:	f7f9 fe2c 	bl	34181c28 <HAL_GPIO_WritePin>
34187fd0:	2000      	movs	r0, #0
34187fd2:	bd08      	pop	{r3, pc}
34187fd4:	3418bbf4 	.word	0x3418bbf4
34187fd8:	3418bbe8 	.word	0x3418bbe8

34187fdc <HAL_MspInit>:
34187fdc:	4770      	bx	lr
34187fde:	bf00      	nop

34187fe0 <HAL_UART_MspInit>:
34187fe0:	b570      	push	{r4, r5, r6, lr}
34187fe2:	2100      	movs	r1, #0
34187fe4:	4604      	mov	r4, r0
34187fe6:	b0ec      	sub	sp, #432	@ 0x1b0
34187fe8:	f44f 72c8 	mov.w	r2, #400	@ 0x190
34187fec:	a808      	add	r0, sp, #32
34187fee:	e9cd 1102 	strd	r1, r1, [sp, #8]
34187ff2:	e9cd 1104 	strd	r1, r1, [sp, #16]
34187ff6:	9106      	str	r1, [sp, #24]
34187ff8:	f001 fed6 	bl	34189da8 <memset>
34187ffc:	4b1c      	ldr	r3, [pc, #112]	@ (34188070 <HAL_UART_MspInit+0x90>)
34187ffe:	6822      	ldr	r2, [r4, #0]
34188000:	429a      	cmp	r2, r3
34188002:	d001      	beq.n	34188008 <HAL_UART_MspInit+0x28>
34188004:	b06c      	add	sp, #432	@ 0x1b0
34188006:	bd70      	pop	{r4, r5, r6, pc}
34188008:	2200      	movs	r2, #0
3418800a:	f44f 7380 	mov.w	r3, #256	@ 0x100
3418800e:	4919      	ldr	r1, [pc, #100]	@ (34188074 <HAL_UART_MspInit+0x94>)
34188010:	a808      	add	r0, sp, #32
34188012:	e9cd 2308 	strd	r2, r3, [sp, #32]
34188016:	915c      	str	r1, [sp, #368]	@ 0x170
34188018:	f7fa fea4 	bl	34182d64 <HAL_RCCEx_PeriphCLKConfig>
3418801c:	b9d8      	cbnz	r0, 34188056 <HAL_UART_MspInit+0x76>
3418801e:	2410      	movs	r4, #16
34188020:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 34188060 <HAL_UART_MspInit+0x80>
34188024:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 34188068 <HAL_UART_MspInit+0x88>
34188028:	2507      	movs	r5, #7
3418802a:	4b13      	ldr	r3, [pc, #76]	@ (34188078 <HAL_UART_MspInit+0x98>)
3418802c:	a902      	add	r1, sp, #8
3418802e:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
34188032:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
34188036:	4811      	ldr	r0, [pc, #68]	@ (3418807c <HAL_UART_MspInit+0x9c>)
34188038:	9601      	str	r6, [sp, #4]
3418803a:	9e01      	ldr	r6, [sp, #4]
3418803c:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
34188040:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
34188044:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34188048:	9300      	str	r3, [sp, #0]
3418804a:	9b00      	ldr	r3, [sp, #0]
3418804c:	9506      	str	r5, [sp, #24]
3418804e:	f7f9 fbf1 	bl	34181834 <HAL_GPIO_Init>
34188052:	b06c      	add	sp, #432	@ 0x1b0
34188054:	bd70      	pop	{r4, r5, r6, pc}
34188056:	f7f8 ff1f 	bl	34180e98 <Error_Handler>
3418805a:	e7e0      	b.n	3418801e <HAL_UART_MspInit+0x3e>
3418805c:	f3af 8000 	nop.w
34188060:	00000060 	.word	0x00000060
34188064:	00000002 	.word	0x00000002
34188068:	00000001 	.word	0x00000001
3418806c:	00000003 	.word	0x00000003
34188070:	52001000 	.word	0x52001000
34188074:	07000030 	.word	0x07000030
34188078:	56028000 	.word	0x56028000
3418807c:	56021000 	.word	0x56021000

34188080 <NMI_Handler>:
34188080:	e7fe      	b.n	34188080 <NMI_Handler>
34188082:	bf00      	nop

34188084 <HardFault_Handler>:
34188084:	e7fe      	b.n	34188084 <HardFault_Handler>
34188086:	bf00      	nop

34188088 <MemManage_Handler>:
34188088:	e7fe      	b.n	34188088 <MemManage_Handler>
3418808a:	bf00      	nop

3418808c <BusFault_Handler>:
3418808c:	e7fe      	b.n	3418808c <BusFault_Handler>
3418808e:	bf00      	nop

34188090 <UsageFault_Handler>:
34188090:	e7fe      	b.n	34188090 <UsageFault_Handler>
34188092:	bf00      	nop

34188094 <SecureFault_Handler>:
34188094:	e7fe      	b.n	34188094 <SecureFault_Handler>
34188096:	bf00      	nop

34188098 <SVC_Handler>:
34188098:	4770      	bx	lr
3418809a:	bf00      	nop

3418809c <DebugMon_Handler>:
3418809c:	4770      	bx	lr
3418809e:	bf00      	nop

341880a0 <PendSV_Handler>:
341880a0:	4770      	bx	lr
341880a2:	bf00      	nop

341880a4 <SysTick_Handler>:
341880a4:	f7f9 bb4e 	b.w	34181744 <HAL_IncTick>

341880a8 <_getpid>:
341880a8:	2001      	movs	r0, #1
341880aa:	4770      	bx	lr

341880ac <_kill>:
341880ac:	b508      	push	{r3, lr}
341880ae:	f001 fecd 	bl	34189e4c <__errno>
341880b2:	2216      	movs	r2, #22
341880b4:	4603      	mov	r3, r0
341880b6:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341880ba:	601a      	str	r2, [r3, #0]
341880bc:	bd08      	pop	{r3, pc}
341880be:	bf00      	nop

341880c0 <_exit>:
341880c0:	b508      	push	{r3, lr}
341880c2:	f001 fec3 	bl	34189e4c <__errno>
341880c6:	2316      	movs	r3, #22
341880c8:	6003      	str	r3, [r0, #0]
341880ca:	e7fe      	b.n	341880ca <_exit+0xa>

341880cc <_read>:
341880cc:	b570      	push	{r4, r5, r6, lr}
341880ce:	1e16      	subs	r6, r2, #0
341880d0:	dd07      	ble.n	341880e2 <_read+0x16>
341880d2:	460c      	mov	r4, r1
341880d4:	198d      	adds	r5, r1, r6
341880d6:	f3af 8000 	nop.w
341880da:	f804 0b01 	strb.w	r0, [r4], #1
341880de:	42a5      	cmp	r5, r4
341880e0:	d1f9      	bne.n	341880d6 <_read+0xa>
341880e2:	4630      	mov	r0, r6
341880e4:	bd70      	pop	{r4, r5, r6, pc}
341880e6:	bf00      	nop

341880e8 <_write>:
341880e8:	b570      	push	{r4, r5, r6, lr}
341880ea:	1e16      	subs	r6, r2, #0
341880ec:	dd07      	ble.n	341880fe <_write+0x16>
341880ee:	460c      	mov	r4, r1
341880f0:	198d      	adds	r5, r1, r6
341880f2:	f814 0b01 	ldrb.w	r0, [r4], #1
341880f6:	f7f8 febf 	bl	34180e78 <__io_putchar>
341880fa:	42a5      	cmp	r5, r4
341880fc:	d1f9      	bne.n	341880f2 <_write+0xa>
341880fe:	4630      	mov	r0, r6
34188100:	bd70      	pop	{r4, r5, r6, pc}
34188102:	bf00      	nop

34188104 <_close>:
34188104:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188108:	4770      	bx	lr
3418810a:	bf00      	nop

3418810c <_fstat>:
3418810c:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
34188110:	2000      	movs	r0, #0
34188112:	604b      	str	r3, [r1, #4]
34188114:	4770      	bx	lr
34188116:	bf00      	nop

34188118 <_isatty>:
34188118:	2001      	movs	r0, #1
3418811a:	4770      	bx	lr

3418811c <_lseek>:
3418811c:	2000      	movs	r0, #0
3418811e:	4770      	bx	lr

34188120 <_sbrk>:
34188120:	490d      	ldr	r1, [pc, #52]	@ (34188158 <_sbrk+0x38>)
34188122:	4603      	mov	r3, r0
34188124:	b510      	push	{r4, lr}
34188126:	4a0d      	ldr	r2, [pc, #52]	@ (3418815c <_sbrk+0x3c>)
34188128:	4c0d      	ldr	r4, [pc, #52]	@ (34188160 <_sbrk+0x40>)
3418812a:	6808      	ldr	r0, [r1, #0]
3418812c:	1b12      	subs	r2, r2, r4
3418812e:	b120      	cbz	r0, 3418813a <_sbrk+0x1a>
34188130:	4403      	add	r3, r0
34188132:	4293      	cmp	r3, r2
34188134:	d807      	bhi.n	34188146 <_sbrk+0x26>
34188136:	600b      	str	r3, [r1, #0]
34188138:	bd10      	pop	{r4, pc}
3418813a:	4c0a      	ldr	r4, [pc, #40]	@ (34188164 <_sbrk+0x44>)
3418813c:	4620      	mov	r0, r4
3418813e:	4403      	add	r3, r0
34188140:	4293      	cmp	r3, r2
34188142:	600c      	str	r4, [r1, #0]
34188144:	d9f7      	bls.n	34188136 <_sbrk+0x16>
34188146:	f001 fe81 	bl	34189e4c <__errno>
3418814a:	220c      	movs	r2, #12
3418814c:	4603      	mov	r3, r0
3418814e:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188152:	601a      	str	r2, [r3, #0]
34188154:	bd10      	pop	{r4, pc}
34188156:	bf00      	nop
34188158:	341c7e24 	.word	0x341c7e24
3418815c:	34200000 	.word	0x34200000
34188160:	00002000 	.word	0x00002000
34188164:	341c7f78 	.word	0x341c7f78

34188168 <SystemInit>:
34188168:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
3418816c:	4b54      	ldr	r3, [pc, #336]	@ (341882c0 <SystemInit+0x158>)
3418816e:	4c55      	ldr	r4, [pc, #340]	@ (341882c4 <SystemInit+0x15c>)
34188170:	2200      	movs	r2, #0
34188172:	609c      	str	r4, [r3, #8]
34188174:	2001      	movs	r0, #1
34188176:	f04f 0e04 	mov.w	lr, #4
3418817a:	2705      	movs	r7, #5
3418817c:	2606      	movs	r6, #6
3418817e:	2407      	movs	r4, #7
34188180:	f04f 0902 	mov.w	r9, #2
34188184:	f04f 0803 	mov.w	r8, #3
34188188:	f240 2587 	movw	r5, #647	@ 0x287
3418818c:	494e      	ldr	r1, [pc, #312]	@ (341882c8 <SystemInit+0x160>)
3418818e:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
34188192:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
34188196:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
3418819a:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
3418819e:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
341881a2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881a6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881aa:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
341881ae:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881b2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881b6:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
341881ba:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881be:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881c2:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
341881c6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881ca:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881ce:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
341881d2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881d6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881da:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
341881de:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881e2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881e6:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
341881ea:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881ee:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881f2:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
341881f6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881fa:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881fe:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
34188202:	4c32      	ldr	r4, [pc, #200]	@ (341882cc <SystemInit+0x164>)
34188204:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188208:	689a      	ldr	r2, [r3, #8]
3418820a:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
3418820e:	6122      	str	r2, [r4, #16]
34188210:	4a2f      	ldr	r2, [pc, #188]	@ (341882d0 <SystemInit+0x168>)
34188212:	2740      	movs	r7, #64	@ 0x40
34188214:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
34188218:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
3418821c:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
34188220:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
34188224:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188228:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
3418822c:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
34188230:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
34188234:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
34188238:	6565      	str	r5, [r4, #84]	@ 0x54
3418823a:	65e5      	str	r5, [r4, #92]	@ 0x5c
3418823c:	6465      	str	r5, [r4, #68]	@ 0x44
3418823e:	64e5      	str	r5, [r4, #76]	@ 0x4c
34188240:	6665      	str	r5, [r4, #100]	@ 0x64
34188242:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188244:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
34188248:	63d5      	str	r5, [r2, #60]	@ 0x3c
3418824a:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
3418824c:	f045 0510 	orr.w	r5, r5, #16
34188250:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188252:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
34188254:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
34188258:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
3418825c:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
34188260:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188264:	f042 0210 	orr.w	r2, r2, #16
34188268:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
3418826c:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188270:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188274:	f022 0210 	bic.w	r2, r2, #16
34188278:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
3418827c:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
34188280:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
34188284:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
34188288:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
3418828c:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188290:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
34188294:	6922      	ldr	r2, [r4, #16]
34188296:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
3418829a:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
3418829e:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
341882a2:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
341882a6:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
341882aa:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
341882ae:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
341882b2:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
341882b6:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
341882ba:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
341882be:	bf00      	nop
341882c0:	e000ed00 	.word	0xe000ed00
341882c4:	34180400 	.word	0x34180400
341882c8:	56028000 	.word	0x56028000
341882cc:	56008000 	.word	0x56008000
341882d0:	56024800 	.word	0x56024800

341882d4 <SystemCoreClockUpdate>:
341882d4:	4a71      	ldr	r2, [pc, #452]	@ (3418849c <SystemCoreClockUpdate+0x1c8>)
341882d6:	6a13      	ldr	r3, [r2, #32]
341882d8:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341882dc:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341882e0:	d03a      	beq.n	34188358 <SystemCoreClockUpdate+0x84>
341882e2:	d808      	bhi.n	341882f6 <SystemCoreClockUpdate+0x22>
341882e4:	2b00      	cmp	r3, #0
341882e6:	d03b      	beq.n	34188360 <SystemCoreClockUpdate+0x8c>
341882e8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341882ea:	0598      	lsls	r0, r3, #22
341882ec:	d444      	bmi.n	34188378 <SystemCoreClockUpdate+0xa4>
341882ee:	4b6c      	ldr	r3, [pc, #432]	@ (341884a0 <SystemCoreClockUpdate+0x1cc>)
341882f0:	4a6c      	ldr	r2, [pc, #432]	@ (341884a4 <SystemCoreClockUpdate+0x1d0>)
341882f2:	6013      	str	r3, [r2, #0]
341882f4:	4770      	bx	lr
341882f6:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341882fa:	d139      	bne.n	34188370 <SystemCoreClockUpdate+0x9c>
341882fc:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188300:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188304:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188308:	d03a      	beq.n	34188380 <SystemCoreClockUpdate+0xac>
3418830a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418830e:	f000 8089 	beq.w	34188424 <SystemCoreClockUpdate+0x150>
34188312:	2b00      	cmp	r3, #0
34188314:	d17b      	bne.n	3418840e <SystemCoreClockUpdate+0x13a>
34188316:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
3418831a:	0119      	lsls	r1, r3, #4
3418831c:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188320:	f140 808c 	bpl.w	3418843c <SystemCoreClockUpdate+0x168>
34188324:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188328:	f000 809f 	beq.w	3418846a <SystemCoreClockUpdate+0x196>
3418832c:	f200 8092 	bhi.w	34188454 <SystemCoreClockUpdate+0x180>
34188330:	2800      	cmp	r0, #0
34188332:	f000 8088 	beq.w	34188446 <SystemCoreClockUpdate+0x172>
34188336:	4b59      	ldr	r3, [pc, #356]	@ (3418849c <SystemCoreClockUpdate+0x1c8>)
34188338:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
3418833a:	059b      	lsls	r3, r3, #22
3418833c:	f100 80a3 	bmi.w	34188486 <SystemCoreClockUpdate+0x1b2>
34188340:	4b57      	ldr	r3, [pc, #348]	@ (341884a0 <SystemCoreClockUpdate+0x1cc>)
34188342:	4a56      	ldr	r2, [pc, #344]	@ (3418849c <SystemCoreClockUpdate+0x1c8>)
34188344:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
34188348:	f3c2 4207 	ubfx	r2, r2, #16, #8
3418834c:	3201      	adds	r2, #1
3418834e:	fbb3 f3f2 	udiv	r3, r3, r2
34188352:	4a54      	ldr	r2, [pc, #336]	@ (341884a4 <SystemCoreClockUpdate+0x1d0>)
34188354:	6013      	str	r3, [r2, #0]
34188356:	4770      	bx	lr
34188358:	4b53      	ldr	r3, [pc, #332]	@ (341884a8 <SystemCoreClockUpdate+0x1d4>)
3418835a:	4a52      	ldr	r2, [pc, #328]	@ (341884a4 <SystemCoreClockUpdate+0x1d0>)
3418835c:	6013      	str	r3, [r2, #0]
3418835e:	4770      	bx	lr
34188360:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188362:	4b52      	ldr	r3, [pc, #328]	@ (341884ac <SystemCoreClockUpdate+0x1d8>)
34188364:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188368:	40d3      	lsrs	r3, r2
3418836a:	4a4e      	ldr	r2, [pc, #312]	@ (341884a4 <SystemCoreClockUpdate+0x1d0>)
3418836c:	6013      	str	r3, [r2, #0]
3418836e:	4770      	bx	lr
34188370:	2300      	movs	r3, #0
34188372:	4a4c      	ldr	r2, [pc, #304]	@ (341884a4 <SystemCoreClockUpdate+0x1d0>)
34188374:	6013      	str	r3, [r2, #0]
34188376:	4770      	bx	lr
34188378:	4b4d      	ldr	r3, [pc, #308]	@ (341884b0 <SystemCoreClockUpdate+0x1dc>)
3418837a:	4a4a      	ldr	r2, [pc, #296]	@ (341884a4 <SystemCoreClockUpdate+0x1d0>)
3418837c:	6013      	str	r3, [r2, #0]
3418837e:	4770      	bx	lr
34188380:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188384:	0119      	lsls	r1, r3, #4
34188386:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
3418838a:	d4cb      	bmi.n	34188324 <SystemCoreClockUpdate+0x50>
3418838c:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188390:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188394:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188398:	f3c3 230b 	ubfx	r3, r3, #8, #12
3418839c:	ee07 3a90 	vmov	s15, r3
341883a0:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
341883a4:	ee06 3a90 	vmov	s13, r3
341883a8:	f3c2 63c2 	ubfx	r3, r2, #27, #3
341883ac:	ee06 3a10 	vmov	s12, r3
341883b0:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341883b4:	f3c2 6302 	ubfx	r3, r2, #24, #3
341883b8:	ee05 ca90 	vmov	s11, ip
341883bc:	ee07 3a10 	vmov	s14, r3
341883c0:	d05e      	beq.n	34188480 <SystemCoreClockUpdate+0x1ac>
341883c2:	d84c      	bhi.n	3418845e <SystemCoreClockUpdate+0x18a>
341883c4:	2800      	cmp	r0, #0
341883c6:	d052      	beq.n	3418846e <SystemCoreClockUpdate+0x19a>
341883c8:	4b34      	ldr	r3, [pc, #208]	@ (3418849c <SystemCoreClockUpdate+0x1c8>)
341883ca:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341883cc:	059a      	lsls	r2, r3, #22
341883ce:	d561      	bpl.n	34188494 <SystemCoreClockUpdate+0x1c0>
341883d0:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 341884b0 <SystemCoreClockUpdate+0x1dc>
341883d4:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
341883d8:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341883dc:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341883e0:	eddf 4a34 	vldr	s9, [pc, #208]	@ 341884b4 <SystemCoreClockUpdate+0x1e0>
341883e4:	eee6 7aa4 	vfma.f32	s15, s13, s9
341883e8:	eef8 5ae5 	vcvt.f32.s32	s11, s11
341883ec:	ee67 7a85 	vmul.f32	s15, s15, s10
341883f0:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341883f4:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341883f8:	eec7 6aa5 	vdiv.f32	s13, s15, s11
341883fc:	ee26 7a07 	vmul.f32	s14, s12, s14
34188400:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188404:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188408:	ee17 3a90 	vmov	r3, s15
3418840c:	e799      	b.n	34188342 <SystemCoreClockUpdate+0x6e>
3418840e:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188412:	0119      	lsls	r1, r3, #4
34188414:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188418:	d484      	bmi.n	34188324 <SystemCoreClockUpdate+0x50>
3418841a:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
3418841e:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188422:	e7b7      	b.n	34188394 <SystemCoreClockUpdate+0xc0>
34188424:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188428:	0119      	lsls	r1, r3, #4
3418842a:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
3418842e:	f53f af79 	bmi.w	34188324 <SystemCoreClockUpdate+0x50>
34188432:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188436:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
3418843a:	e7ab      	b.n	34188394 <SystemCoreClockUpdate+0xc0>
3418843c:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188440:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188444:	e7a6      	b.n	34188394 <SystemCoreClockUpdate+0xc0>
34188446:	4a15      	ldr	r2, [pc, #84]	@ (3418849c <SystemCoreClockUpdate+0x1c8>)
34188448:	4b18      	ldr	r3, [pc, #96]	@ (341884ac <SystemCoreClockUpdate+0x1d8>)
3418844a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
3418844c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188450:	40d3      	lsrs	r3, r2
34188452:	e776      	b.n	34188342 <SystemCoreClockUpdate+0x6e>
34188454:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188458:	d11a      	bne.n	34188490 <SystemCoreClockUpdate+0x1bc>
3418845a:	4b17      	ldr	r3, [pc, #92]	@ (341884b8 <SystemCoreClockUpdate+0x1e4>)
3418845c:	e771      	b.n	34188342 <SystemCoreClockUpdate+0x6e>
3418845e:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188462:	d112      	bne.n	3418848a <SystemCoreClockUpdate+0x1b6>
34188464:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 341884b8 <SystemCoreClockUpdate+0x1e4>
34188468:	e7b4      	b.n	341883d4 <SystemCoreClockUpdate+0x100>
3418846a:	4b0f      	ldr	r3, [pc, #60]	@ (341884a8 <SystemCoreClockUpdate+0x1d4>)
3418846c:	e769      	b.n	34188342 <SystemCoreClockUpdate+0x6e>
3418846e:	4a0b      	ldr	r2, [pc, #44]	@ (3418849c <SystemCoreClockUpdate+0x1c8>)
34188470:	4b0e      	ldr	r3, [pc, #56]	@ (341884ac <SystemCoreClockUpdate+0x1d8>)
34188472:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188474:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188478:	40d3      	lsrs	r3, r2
3418847a:	ee05 3a10 	vmov	s10, r3
3418847e:	e7a9      	b.n	341883d4 <SystemCoreClockUpdate+0x100>
34188480:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 341884a8 <SystemCoreClockUpdate+0x1d4>
34188484:	e7a6      	b.n	341883d4 <SystemCoreClockUpdate+0x100>
34188486:	4b0a      	ldr	r3, [pc, #40]	@ (341884b0 <SystemCoreClockUpdate+0x1dc>)
34188488:	e75b      	b.n	34188342 <SystemCoreClockUpdate+0x6e>
3418848a:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 341884bc <SystemCoreClockUpdate+0x1e8>
3418848e:	e7a3      	b.n	341883d8 <SystemCoreClockUpdate+0x104>
34188490:	2300      	movs	r3, #0
34188492:	e756      	b.n	34188342 <SystemCoreClockUpdate+0x6e>
34188494:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 341884a0 <SystemCoreClockUpdate+0x1cc>
34188498:	e79c      	b.n	341883d4 <SystemCoreClockUpdate+0x100>
3418849a:	bf00      	nop
3418849c:	56028000 	.word	0x56028000
341884a0:	003d0900 	.word	0x003d0900
341884a4:	341c0a00 	.word	0x341c0a00
341884a8:	02dc6c00 	.word	0x02dc6c00
341884ac:	03d09000 	.word	0x03d09000
341884b0:	00f42400 	.word	0x00f42400
341884b4:	33800000 	.word	0x33800000
341884b8:	00bb8000 	.word	0x00bb8000
341884bc:	00000000 	.word	0x00000000

341884c0 <__acle_se_SECURE_SystemCoreClockUpdate>:
341884c0:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
341884c4:	4a6f      	ldr	r2, [pc, #444]	@ (34188684 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341884c6:	6a13      	ldr	r3, [r2, #32]
341884c8:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341884cc:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341884d0:	d036      	beq.n	34188540 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
341884d2:	d806      	bhi.n	341884e2 <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
341884d4:	2b00      	cmp	r3, #0
341884d6:	d03d      	beq.n	34188554 <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
341884d8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341884da:	0598      	lsls	r0, r3, #22
341884dc:	d442      	bmi.n	34188564 <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
341884de:	486a      	ldr	r0, [pc, #424]	@ (34188688 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
341884e0:	e02f      	b.n	34188542 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
341884e2:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341884e6:	d13b      	bne.n	34188560 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
341884e8:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341884ec:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341884f0:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341884f4:	d038      	beq.n	34188568 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
341884f6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341884fa:	f000 8087 	beq.w	3418860c <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
341884fe:	2b00      	cmp	r3, #0
34188500:	d179      	bne.n	341885f6 <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
34188502:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188506:	0119      	lsls	r1, r3, #4
34188508:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
3418850c:	f140 808a 	bpl.w	34188624 <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
34188510:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188514:	f000 809d 	beq.w	34188652 <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
34188518:	f200 8090 	bhi.w	3418863c <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
3418851c:	2800      	cmp	r0, #0
3418851e:	f000 8086 	beq.w	3418862e <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
34188522:	4b58      	ldr	r3, [pc, #352]	@ (34188684 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188524:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188526:	059b      	lsls	r3, r3, #22
34188528:	f100 80a1 	bmi.w	3418866e <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
3418852c:	4856      	ldr	r0, [pc, #344]	@ (34188688 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
3418852e:	4b55      	ldr	r3, [pc, #340]	@ (34188684 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188530:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
34188534:	f3c3 4307 	ubfx	r3, r3, #16, #8
34188538:	3301      	adds	r3, #1
3418853a:	fbb0 f0f3 	udiv	r0, r0, r3
3418853e:	e000      	b.n	34188542 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188540:	4852      	ldr	r0, [pc, #328]	@ (3418868c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188542:	4b53      	ldr	r3, [pc, #332]	@ (34188690 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
34188544:	6018      	str	r0, [r3, #0]
34188546:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
3418854a:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
3418854e:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
34188552:	4774      	bxns	lr
34188554:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34188556:	484f      	ldr	r0, [pc, #316]	@ (34188694 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188558:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418855c:	40d8      	lsrs	r0, r3
3418855e:	e7f0      	b.n	34188542 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188560:	2000      	movs	r0, #0
34188562:	e7ee      	b.n	34188542 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188564:	484c      	ldr	r0, [pc, #304]	@ (34188698 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188566:	e7ec      	b.n	34188542 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188568:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
3418856c:	0119      	lsls	r1, r3, #4
3418856e:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188572:	d4cd      	bmi.n	34188510 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188574:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188578:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
3418857c:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188580:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188584:	ee07 3a90 	vmov	s15, r3
34188588:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
3418858c:	ee06 3a90 	vmov	s13, r3
34188590:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188594:	ee06 3a10 	vmov	s12, r3
34188598:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
3418859c:	f3c2 6302 	ubfx	r3, r2, #24, #3
341885a0:	ee05 ca90 	vmov	s11, ip
341885a4:	ee07 3a10 	vmov	s14, r3
341885a8:	d05e      	beq.n	34188668 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
341885aa:	d84c      	bhi.n	34188646 <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
341885ac:	2800      	cmp	r0, #0
341885ae:	d052      	beq.n	34188656 <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
341885b0:	4b34      	ldr	r3, [pc, #208]	@ (34188684 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341885b2:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341885b4:	059a      	lsls	r2, r3, #22
341885b6:	d561      	bpl.n	3418867c <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
341885b8:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188698 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
341885bc:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
341885c0:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341885c4:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341885c8:	eddf 4a34 	vldr	s9, [pc, #208]	@ 3418869c <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
341885cc:	eee6 7aa4 	vfma.f32	s15, s13, s9
341885d0:	eef8 5ae5 	vcvt.f32.s32	s11, s11
341885d4:	ee67 7a85 	vmul.f32	s15, s15, s10
341885d8:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341885dc:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341885e0:	eec7 6aa5 	vdiv.f32	s13, s15, s11
341885e4:	ee26 7a07 	vmul.f32	s14, s12, s14
341885e8:	eec6 7a87 	vdiv.f32	s15, s13, s14
341885ec:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341885f0:	ee17 0a90 	vmov	r0, s15
341885f4:	e79b      	b.n	3418852e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
341885f6:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341885fa:	0119      	lsls	r1, r3, #4
341885fc:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188600:	d486      	bmi.n	34188510 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188602:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188606:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
3418860a:	e7b7      	b.n	3418857c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
3418860c:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188610:	0119      	lsls	r1, r3, #4
34188612:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188616:	f53f af7b 	bmi.w	34188510 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
3418861a:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
3418861e:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188622:	e7ab      	b.n	3418857c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188624:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188628:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
3418862c:	e7a6      	b.n	3418857c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
3418862e:	4b15      	ldr	r3, [pc, #84]	@ (34188684 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188630:	4818      	ldr	r0, [pc, #96]	@ (34188694 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188632:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34188634:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188638:	40d8      	lsrs	r0, r3
3418863a:	e778      	b.n	3418852e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418863c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188640:	d11a      	bne.n	34188678 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
34188642:	4817      	ldr	r0, [pc, #92]	@ (341886a0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
34188644:	e773      	b.n	3418852e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188646:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
3418864a:	d112      	bne.n	34188672 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
3418864c:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 341886a0 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
34188650:	e7b4      	b.n	341885bc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188652:	480e      	ldr	r0, [pc, #56]	@ (3418868c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188654:	e76b      	b.n	3418852e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188656:	4a0b      	ldr	r2, [pc, #44]	@ (34188684 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188658:	4b0e      	ldr	r3, [pc, #56]	@ (34188694 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
3418865a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
3418865c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188660:	40d3      	lsrs	r3, r2
34188662:	ee05 3a10 	vmov	s10, r3
34188666:	e7a9      	b.n	341885bc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188668:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 3418868c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
3418866c:	e7a6      	b.n	341885bc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
3418866e:	480a      	ldr	r0, [pc, #40]	@ (34188698 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188670:	e75d      	b.n	3418852e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188672:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 341886a4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
34188676:	e7a3      	b.n	341885c0 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188678:	2000      	movs	r0, #0
3418867a:	e758      	b.n	3418852e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418867c:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188688 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188680:	e79c      	b.n	341885bc <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188682:	bf00      	nop
34188684:	56028000 	.word	0x56028000
34188688:	003d0900 	.word	0x003d0900
3418868c:	02dc6c00 	.word	0x02dc6c00
34188690:	341c0a00 	.word	0x341c0a00
34188694:	03d09000 	.word	0x03d09000
34188698:	00f42400 	.word	0x00f42400
3418869c:	33800000 	.word	0x33800000
341886a0:	00bb8000 	.word	0x00bb8000
341886a4:	00000000 	.word	0x00000000

341886a8 <Reset_Handler>:
341886a8:	480f      	ldr	r0, [pc, #60]	@ (341886e8 <LoopForever+0x4>)
341886aa:	f380 880a 	msr	MSPLIM, r0
341886ae:	480f      	ldr	r0, [pc, #60]	@ (341886ec <LoopForever+0x8>)
341886b0:	4685      	mov	sp, r0
341886b2:	f7ff fd59 	bl	34188168 <SystemInit>
341886b6:	480e      	ldr	r0, [pc, #56]	@ (341886f0 <LoopForever+0xc>)
341886b8:	490e      	ldr	r1, [pc, #56]	@ (341886f4 <LoopForever+0x10>)
341886ba:	4a0f      	ldr	r2, [pc, #60]	@ (341886f8 <LoopForever+0x14>)
341886bc:	2300      	movs	r3, #0
341886be:	e002      	b.n	341886c6 <LoopCopyDataInit>

341886c0 <CopyDataInit>:
341886c0:	58d4      	ldr	r4, [r2, r3]
341886c2:	50c4      	str	r4, [r0, r3]
341886c4:	3304      	adds	r3, #4

341886c6 <LoopCopyDataInit>:
341886c6:	18c4      	adds	r4, r0, r3
341886c8:	428c      	cmp	r4, r1
341886ca:	d3f9      	bcc.n	341886c0 <CopyDataInit>
341886cc:	4a0b      	ldr	r2, [pc, #44]	@ (341886fc <LoopForever+0x18>)
341886ce:	4c0c      	ldr	r4, [pc, #48]	@ (34188700 <LoopForever+0x1c>)
341886d0:	2300      	movs	r3, #0
341886d2:	e001      	b.n	341886d8 <LoopFillZerobss>

341886d4 <FillZerobss>:
341886d4:	6013      	str	r3, [r2, #0]
341886d6:	3204      	adds	r2, #4

341886d8 <LoopFillZerobss>:
341886d8:	42a2      	cmp	r2, r4
341886da:	d3fb      	bcc.n	341886d4 <FillZerobss>
341886dc:	f001 fbbc 	bl	34189e58 <__libc_init_array>
341886e0:	f7f8 fc7a 	bl	34180fd8 <main>

341886e4 <LoopForever>:
341886e4:	e7fe      	b.n	341886e4 <LoopForever>
341886e6:	0000      	.short	0x0000
341886e8:	341fe000 	.word	0x341fe000
341886ec:	34200000 	.word	0x34200000
341886f0:	341c0000 	.word	0x341c0000
341886f4:	341c0bcc 	.word	0x341c0bcc
341886f8:	3418c024 	.word	0x3418c024
341886fc:	341c0bd0 	.word	0x341c0bd0
34188700:	341c7f74 	.word	0x341c7f74

34188704 <ADC1_2_IRQHandler>:
34188704:	e7fe      	b.n	34188704 <ADC1_2_IRQHandler>
	...

34188708 <arm_mat_mult_f16>:
34188708:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418870c:	460f      	mov	r7, r1
3418870e:	4605      	mov	r5, r0
34188710:	ed2d 8b0c 	vpush	{d8-d13}
34188714:	8801      	ldrh	r1, [r0, #0]
34188716:	8878      	ldrh	r0, [r7, #2]
34188718:	6856      	ldr	r6, [r2, #4]
3418871a:	4281      	cmp	r1, r0
3418871c:	f8d7 e004 	ldr.w	lr, [r7, #4]
34188720:	686b      	ldr	r3, [r5, #4]
34188722:	886c      	ldrh	r4, [r5, #2]
34188724:	b099      	sub	sp, #100	@ 0x64
34188726:	f000 8183 	beq.w	34188a30 <arm_mat_mult_f16+0x328>
3418872a:	108d      	asrs	r5, r1, #2
3418872c:	f000 80ad 	beq.w	3418888a <arm_mat_mult_f16+0x182>
34188730:	f000 0207 	and.w	r2, r0, #7
34188734:	f012 e801 	vctp.16	r2
34188738:	9211      	str	r2, [sp, #68]	@ 0x44
3418873a:	fb04 f200 	mul.w	r2, r4, r0
3418873e:	f1c2 0208 	rsb	r2, r2, #8
34188742:	0052      	lsls	r2, r2, #1
34188744:	9203      	str	r2, [sp, #12]
34188746:	ea4f 0b40 	mov.w	fp, r0, lsl #1
3418874a:	1e62      	subs	r2, r4, #1
3418874c:	fb0b f202 	mul.w	r2, fp, r2
34188750:	9206      	str	r2, [sp, #24]
34188752:	eb00 0240 	add.w	r2, r0, r0, lsl #1
34188756:	0052      	lsls	r2, r2, #1
34188758:	9209      	str	r2, [sp, #36]	@ 0x24
3418875a:	00e2      	lsls	r2, r4, #3
3418875c:	920d      	str	r2, [sp, #52]	@ 0x34
3418875e:	00c2      	lsls	r2, r0, #3
34188760:	920e      	str	r2, [sp, #56]	@ 0x38
34188762:	eb03 0244 	add.w	r2, r3, r4, lsl #1
34188766:	9201      	str	r2, [sp, #4]
34188768:	0082      	lsls	r2, r0, #2
3418876a:	9208      	str	r2, [sp, #32]
3418876c:	00a2      	lsls	r2, r4, #2
3418876e:	920c      	str	r2, [sp, #48]	@ 0x30
34188770:	eefd 2a10 	vmrs	r2, p0
34188774:	9507      	str	r5, [sp, #28]
34188776:	9516      	str	r5, [sp, #88]	@ 0x58
34188778:	4625      	mov	r5, r4
3418877a:	4634      	mov	r4, r6
3418877c:	b292      	uxth	r2, r2
3418877e:	e9cd 2112 	strd	r2, r1, [sp, #72]	@ 0x48
34188782:	e9cd 0314 	strd	r0, r3, [sp, #80]	@ 0x50
34188786:	10c7      	asrs	r7, r0, #3
34188788:	9300      	str	r3, [sp, #0]
3418878a:	9710      	str	r7, [sp, #64]	@ 0x40
3418878c:	eb06 1a07 	add.w	sl, r6, r7, lsl #4
34188790:	f8cd e03c 	str.w	lr, [sp, #60]	@ 0x3c
34188794:	9617      	str	r6, [sp, #92]	@ 0x5c
34188796:	9b08      	ldr	r3, [sp, #32]
34188798:	eb0b 0904 	add.w	r9, fp, r4
3418879c:	eb04 0803 	add.w	r8, r4, r3
341887a0:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341887a2:	eb04 0c03 	add.w	ip, r4, r3
341887a6:	9b10      	ldr	r3, [sp, #64]	@ 0x40
341887a8:	2b00      	cmp	r3, #0
341887aa:	f000 80fc 	beq.w	341889a6 <arm_mat_mult_f16+0x29e>
341887ae:	4627      	mov	r7, r4
341887b0:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
341887b2:	9a00      	ldr	r2, [sp, #0]
341887b4:	9e0f      	ldr	r6, [sp, #60]	@ 0x3c
341887b6:	441a      	add	r2, r3
341887b8:	9204      	str	r2, [sp, #16]
341887ba:	9a01      	ldr	r2, [sp, #4]
341887bc:	f8cd a02c 	str.w	sl, [sp, #44]	@ 0x2c
341887c0:	18d3      	adds	r3, r2, r3
341887c2:	9305      	str	r3, [sp, #20]
341887c4:	f8cd a008 	str.w	sl, [sp, #8]
341887c8:	940a      	str	r4, [sp, #40]	@ 0x28
341887ca:	f240 0300 	movw	r3, #0
341887ce:	eea4 3b30 	vdup.16	q2, r3
341887d2:	ef24 2154 	vmov	q1, q2
341887d6:	ef24 0154 	vmov	q0, q2
341887da:	ef24 8154 	vmov	q4, q2
341887de:	b1f5      	cbz	r5, 3418881e <arm_mat_mult_f16+0x116>
341887e0:	e9dd 0404 	ldrd	r0, r4, [sp, #16]
341887e4:	e9dd 2100 	ldrd	r2, r1, [sp]
341887e8:	4633      	mov	r3, r6
341887ea:	f045 e001 	dls	lr, r5
341887ee:	ed93 7e80 	vldrh.u16	q3, [r3, #0]
341887f2:	f832 ab02 	ldrh.w	sl, [r2], #2
341887f6:	445b      	add	r3, fp
341887f8:	fe37 4e4a 	vfma.f16	q2, q3, sl
341887fc:	f831 ab02 	ldrh.w	sl, [r1], #2
34188800:	fe37 8e4a 	vfma.f16	q4, q3, sl
34188804:	f830 ab02 	ldrh.w	sl, [r0], #2
34188808:	fe37 0e4a 	vfma.f16	q0, q3, sl
3418880c:	f834 ab02 	ldrh.w	sl, [r4], #2
34188810:	fe37 2e4a 	vfma.f16	q1, q3, sl
34188814:	f00f c815 	le	lr, 341887ee <arm_mat_mult_f16+0xe6>
34188818:	9b06      	ldr	r3, [sp, #24]
3418881a:	445e      	add	r6, fp
3418881c:	441e      	add	r6, r3
3418881e:	eca7 5e88 	vstrh.16	q2, [r7], #16
34188822:	9b03      	ldr	r3, [sp, #12]
34188824:	eca9 9e88 	vstrh.16	q4, [r9], #16
34188828:	eca8 1e88 	vstrh.16	q0, [r8], #16
3418882c:	ecac 3e88 	vstrh.16	q1, [ip], #16
34188830:	441e      	add	r6, r3
34188832:	9b02      	ldr	r3, [sp, #8]
34188834:	429f      	cmp	r7, r3
34188836:	d1c8      	bne.n	341887ca <arm_mat_mult_f16+0xc2>
34188838:	469a      	mov	sl, r3
3418883a:	e9dd 3409 	ldrd	r3, r4, [sp, #36]	@ 0x24
3418883e:	eb0a 0c03 	add.w	ip, sl, r3
34188842:	9b08      	ldr	r3, [sp, #32]
34188844:	eb0b 090a 	add.w	r9, fp, sl
34188848:	eb0a 0803 	add.w	r8, sl, r3
3418884c:	9b11      	ldr	r3, [sp, #68]	@ 0x44
3418884e:	2b00      	cmp	r3, #0
34188850:	d161      	bne.n	34188916 <arm_mat_mult_f16+0x20e>
34188852:	9b00      	ldr	r3, [sp, #0]
34188854:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
34188856:	4413      	add	r3, r2
34188858:	9300      	str	r3, [sp, #0]
3418885a:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
3418885c:	441c      	add	r4, r3
3418885e:	449a      	add	sl, r3
34188860:	9b01      	ldr	r3, [sp, #4]
34188862:	4413      	add	r3, r2
34188864:	9301      	str	r3, [sp, #4]
34188866:	9b07      	ldr	r3, [sp, #28]
34188868:	3b01      	subs	r3, #1
3418886a:	9307      	str	r3, [sp, #28]
3418886c:	d193      	bne.n	34188796 <arm_mat_mult_f16+0x8e>
3418886e:	e9dd 1013 	ldrd	r1, r0, [sp, #76]	@ 0x4c
34188872:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34188874:	462c      	mov	r4, r5
34188876:	e9dd 5616 	ldrd	r5, r6, [sp, #88]	@ 0x58
3418887a:	9b15      	ldr	r3, [sp, #84]	@ 0x54
3418887c:	fb05 6602 	mla	r6, r5, r2, r6
34188880:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
34188882:	f8dd e03c 	ldr.w	lr, [sp, #60]	@ 0x3c
34188886:	fb05 3302 	mla	r3, r5, r2, r3
3418888a:	f011 0203 	ands.w	r2, r1, #3
3418888e:	d03c      	beq.n	3418890a <arm_mat_mult_f16+0x202>
34188890:	f000 0107 	and.w	r1, r0, #7
34188894:	f011 e801 	vctp.16	r1
34188898:	ea4f 0be0 	mov.w	fp, r0, asr #3
3418889c:	9103      	str	r1, [sp, #12]
3418889e:	0061      	lsls	r1, r4, #1
341888a0:	9101      	str	r1, [sp, #4]
341888a2:	ea4f 110b 	mov.w	r1, fp, lsl #4
341888a6:	9102      	str	r1, [sp, #8]
341888a8:	eefd 1a10 	vmrs	r1, p0
341888ac:	f240 0c00 	movw	ip, #0
341888b0:	46f2      	mov	sl, lr
341888b2:	fb04 f800 	mul.w	r8, r4, r0
341888b6:	0045      	lsls	r5, r0, #1
341888b8:	f104 39ff 	add.w	r9, r4, #4294967295	@ 0xffffffff
341888bc:	fb05 f909 	mul.w	r9, r5, r9
341888c0:	f1c8 0808 	rsb	r8, r8, #8
341888c4:	b288      	uxth	r0, r1
341888c6:	ea4f 0848 	mov.w	r8, r8, lsl #1
341888ca:	eb06 170b 	add.w	r7, r6, fp, lsl #4
341888ce:	f8cd b010 	str.w	fp, [sp, #16]
341888d2:	f8ad 0014 	strh.w	r0, [sp, #20]
341888d6:	9902      	ldr	r1, [sp, #8]
341888d8:	1a78      	subs	r0, r7, r1
341888da:	9904      	ldr	r1, [sp, #16]
341888dc:	2900      	cmp	r1, #0
341888de:	f000 80a4 	beq.w	34188a2a <arm_mat_mult_f16+0x322>
341888e2:	46d3      	mov	fp, sl
341888e4:	eea6 cb30 	vdup.16	q3, ip
341888e8:	2c00      	cmp	r4, #0
341888ea:	d15f      	bne.n	341889ac <arm_mat_mult_f16+0x2a4>
341888ec:	eca0 7e88 	vstrh.16	q3, [r0], #16
341888f0:	4287      	cmp	r7, r0
341888f2:	4639      	mov	r1, r7
341888f4:	f10b 0b10 	add.w	fp, fp, #16
341888f8:	d1f4      	bne.n	341888e4 <arm_mat_mult_f16+0x1dc>
341888fa:	9803      	ldr	r0, [sp, #12]
341888fc:	2800      	cmp	r0, #0
341888fe:	d172      	bne.n	341889e6 <arm_mat_mult_f16+0x2de>
34188900:	9901      	ldr	r1, [sp, #4]
34188902:	3a01      	subs	r2, #1
34188904:	440b      	add	r3, r1
34188906:	442f      	add	r7, r5
34188908:	d1e5      	bne.n	341888d6 <arm_mat_mult_f16+0x1ce>
3418890a:	2000      	movs	r0, #0
3418890c:	b019      	add	sp, #100	@ 0x64
3418890e:	ecbd 8b0c 	vpop	{d8-d13}
34188912:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34188916:	f240 0300 	movw	r3, #0
3418891a:	eea4 3b30 	vdup.16	q2, r3
3418891e:	9f01      	ldr	r7, [sp, #4]
34188920:	980c      	ldr	r0, [sp, #48]	@ 0x30
34188922:	9b00      	ldr	r3, [sp, #0]
34188924:	463a      	mov	r2, r7
34188926:	1819      	adds	r1, r3, r0
34188928:	ef24 2154 	vmov	q1, q2
3418892c:	ef24 0154 	vmov	q0, q2
34188930:	ef24 8154 	vmov	q4, q2
34188934:	1838      	adds	r0, r7, r0
34188936:	b325      	cbz	r5, 34188982 <arm_mat_mult_f16+0x27a>
34188938:	f045 e001 	dls	lr, r5
3418893c:	eefd 7a10 	vmrs	r7, p0
34188940:	9404      	str	r4, [sp, #16]
34188942:	f8bd 4048 	ldrh.w	r4, [sp, #72]	@ 0x48
34188946:	9502      	str	r5, [sp, #8]
34188948:	eeed 4a10 	vmsr	p0, r4
3418894c:	fe71 0f4d 	vpst
34188950:	ed96 7e80 	vldrht.u16	q3, [r6, #0]
34188954:	f833 5b02 	ldrh.w	r5, [r3], #2
34188958:	445e      	add	r6, fp
3418895a:	fe37 4e45 	vfma.f16	q2, q3, r5
3418895e:	f832 5b02 	ldrh.w	r5, [r2], #2
34188962:	fe37 8e45 	vfma.f16	q4, q3, r5
34188966:	f831 5b02 	ldrh.w	r5, [r1], #2
3418896a:	fe37 0e45 	vfma.f16	q0, q3, r5
3418896e:	f830 5b02 	ldrh.w	r5, [r0], #2
34188972:	fe37 2e45 	vfma.f16	q1, q3, r5
34188976:	f00f c819 	le	lr, 34188948 <arm_mat_mult_f16+0x240>
3418897a:	eeed 7a10 	vmsr	p0, r7
3418897e:	9d02      	ldr	r5, [sp, #8]
34188980:	9c04      	ldr	r4, [sp, #16]
34188982:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34188984:	fe71 0f4d 	vpst
34188988:	ed83 5e80 	vstrht.16	q2, [r3, #0]
3418898c:	fe71 0f4d 	vpst
34188990:	ed89 9e80 	vstrht.16	q4, [r9, #0]
34188994:	fe71 0f4d 	vpst
34188998:	ed88 1e80 	vstrht.16	q0, [r8, #0]
3418899c:	fe71 0f4d 	vpst
341889a0:	ed8c 3e80 	vstrht.16	q1, [ip, #0]
341889a4:	e755      	b.n	34188852 <arm_mat_mult_f16+0x14a>
341889a6:	9e0f      	ldr	r6, [sp, #60]	@ 0x3c
341889a8:	940b      	str	r4, [sp, #44]	@ 0x2c
341889aa:	e74f      	b.n	3418884c <arm_mat_mult_f16+0x144>
341889ac:	9200      	str	r2, [sp, #0]
341889ae:	465a      	mov	r2, fp
341889b0:	4619      	mov	r1, r3
341889b2:	f044 e001 	dls	lr, r4
341889b6:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
341889ba:	f831 6b02 	ldrh.w	r6, [r1], #2
341889be:	442a      	add	r2, r5
341889c0:	fe35 6e46 	vfma.f16	q3, q2, r6
341889c4:	f00f c809 	le	lr, 341889b6 <arm_mat_mult_f16+0x2ae>
341889c8:	eca0 7e88 	vstrh.16	q3, [r0], #16
341889cc:	44ab      	add	fp, r5
341889ce:	44cb      	add	fp, r9
341889d0:	42b8      	cmp	r0, r7
341889d2:	4639      	mov	r1, r7
341889d4:	44c3      	add	fp, r8
341889d6:	d002      	beq.n	341889de <arm_mat_mult_f16+0x2d6>
341889d8:	eea6 cb30 	vdup.16	q3, ip
341889dc:	e7e7      	b.n	341889ae <arm_mat_mult_f16+0x2a6>
341889de:	9803      	ldr	r0, [sp, #12]
341889e0:	9a00      	ldr	r2, [sp, #0]
341889e2:	2800      	cmp	r0, #0
341889e4:	d08c      	beq.n	34188900 <arm_mat_mult_f16+0x1f8>
341889e6:	eea6 cb30 	vdup.16	q3, ip
341889ea:	b1cc      	cbz	r4, 34188a20 <arm_mat_mult_f16+0x318>
341889ec:	9706      	str	r7, [sp, #24]
341889ee:	461e      	mov	r6, r3
341889f0:	eefd 7a10 	vmrs	r7, p0
341889f4:	f044 e001 	dls	lr, r4
341889f8:	9400      	str	r4, [sp, #0]
341889fa:	f8bd 4014 	ldrh.w	r4, [sp, #20]
341889fe:	eeed 4a10 	vmsr	p0, r4
34188a02:	fe71 0f4d 	vpst
34188a06:	ed9b 5e80 	vldrht.u16	q2, [fp, #0]
34188a0a:	f836 0b02 	ldrh.w	r0, [r6], #2
34188a0e:	44ab      	add	fp, r5
34188a10:	fe35 6e40 	vfma.f16	q3, q2, r0
34188a14:	f00f c80d 	le	lr, 341889fe <arm_mat_mult_f16+0x2f6>
34188a18:	eeed 7a10 	vmsr	p0, r7
34188a1c:	9c00      	ldr	r4, [sp, #0]
34188a1e:	9f06      	ldr	r7, [sp, #24]
34188a20:	fe71 0f4d 	vpst
34188a24:	ed81 7e80 	vstrht.16	q3, [r1, #0]
34188a28:	e76a      	b.n	34188900 <arm_mat_mult_f16+0x1f8>
34188a2a:	4601      	mov	r1, r0
34188a2c:	46d3      	mov	fp, sl
34188a2e:	e764      	b.n	341888fa <arm_mat_mult_f16+0x1f2>
34188a30:	42a1      	cmp	r1, r4
34188a32:	f47f ae7a 	bne.w	3418872a <arm_mat_mult_f16+0x22>
34188a36:	2902      	cmp	r1, #2
34188a38:	d050      	beq.n	34188adc <arm_mat_mult_f16+0x3d4>
34188a3a:	2903      	cmp	r1, #3
34188a3c:	d06d      	beq.n	34188b1a <arm_mat_mult_f16+0x412>
34188a3e:	2904      	cmp	r1, #4
34188a40:	f47f ae73 	bne.w	3418872a <arm_mat_mult_f16+0x22>
34188a44:	4852      	ldr	r0, [pc, #328]	@ (34188b90 <arm_mat_mult_f16+0x488>)
34188a46:	4c53      	ldr	r4, [pc, #332]	@ (34188b94 <arm_mat_mult_f16+0x48c>)
34188a48:	2208      	movs	r2, #8
34188a4a:	ed90 5e80 	vldrh.u16	q2, [r0, #0]
34188a4e:	ed94 7e80 	vldrh.u16	q3, [r4, #0]
34188a52:	fc93 0e95 	vldrh.u16	q0, [r3, q2, uxtw #1]
34188a56:	fc9e 2e97 	vldrh.u16	q1, [lr, q3, uxtw #1]
34188a5a:	2407      	movs	r4, #7
34188a5c:	ee15 4f42 	vadd.i16	q2, q2, r2
34188a60:	ff10 0d52 	vmul.f16	q0, q0, q1
34188a64:	fc93 ae95 	vldrh.u16	q5, [r3, q2, uxtw #1]
34188a68:	ee15 9f44 	vsub.i16	q4, q2, r4
34188a6c:	ee17 6f41 	vadd.i16	q3, q3, r1
34188a70:	fc93 ce99 	vldrh.u16	q6, [r3, q4, uxtw #1]
34188a74:	ff1a 2d52 	vmul.f16	q1, q5, q1
34188a78:	ef20 4150 	vmov	q2, q0
34188a7c:	ee19 af42 	vadd.i16	q5, q4, r2
34188a80:	fc9e 8e97 	vldrh.u16	q4, [lr, q3, uxtw #1]
34188a84:	ee1b 1f44 	vsub.i16	q0, q5, r4
34188a88:	ef1c 4c58 	vfma.f16	q2, q6, q4
34188a8c:	ee17 6f41 	vadd.i16	q3, q3, r1
34188a90:	fc93 ce9b 	vldrh.u16	q6, [r3, q5, uxtw #1]
34188a94:	ee11 af42 	vadd.i16	q5, q0, r2
34188a98:	ef1c 2c58 	vfma.f16	q1, q6, q4
34188a9c:	fc9e 8e97 	vldrh.u16	q4, [lr, q3, uxtw #1]
34188aa0:	fc93 ce91 	vldrh.u16	q6, [r3, q0, uxtw #1]
34188aa4:	ee17 6f41 	vadd.i16	q3, q3, r1
34188aa8:	ef1c 4c58 	vfma.f16	q2, q6, q4
34188aac:	fc9e 0e97 	vldrh.u16	q0, [lr, q3, uxtw #1]
34188ab0:	fc93 ce9b 	vldrh.u16	q6, [r3, q5, uxtw #1]
34188ab4:	ee1b 7f44 	vsub.i16	q3, q5, r4
34188ab8:	ef1c 2c58 	vfma.f16	q1, q6, q4
34188abc:	fc93 8e97 	vldrh.u16	q4, [r3, q3, uxtw #1]
34188ac0:	ee17 6f42 	vadd.i16	q3, q3, r2
34188ac4:	4630      	mov	r0, r6
34188ac6:	ef18 4c50 	vfma.f16	q2, q4, q0
34188aca:	fc93 8e97 	vldrh.u16	q4, [r3, q3, uxtw #1]
34188ace:	eca0 5e88 	vstrh.16	q2, [r0], #16
34188ad2:	ef18 2c50 	vfma.f16	q1, q4, q0
34188ad6:	ed80 3e80 	vstrh.16	q1, [r0, #0]
34188ada:	e716      	b.n	3418890a <arm_mat_mult_f16+0x202>
34188adc:	482e      	ldr	r0, [pc, #184]	@ (34188b98 <arm_mat_mult_f16+0x490>)
34188ade:	4a2f      	ldr	r2, [pc, #188]	@ (34188b9c <arm_mat_mult_f16+0x494>)
34188ae0:	ed90 3e80 	vldrh.u16	q1, [r0, #0]
34188ae4:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
34188ae8:	2001      	movs	r0, #1
34188aea:	fc9e 0e95 	vldrh.u16	q0, [lr, q2, uxtw #1]
34188aee:	fc93 6e93 	vldrh.u16	q3, [r3, q1, uxtw #1]
34188af2:	ee15 4f41 	vadd.i16	q2, q2, r1
34188af6:	ee13 2f40 	vadd.i16	q1, q1, r0
34188afa:	ff16 6d50 	vmul.f16	q3, q3, q0
34188afe:	2204      	movs	r2, #4
34188b00:	fc93 0e93 	vldrh.u16	q0, [r3, q1, uxtw #1]
34188b04:	fc9e 2e95 	vldrh.u16	q1, [lr, q2, uxtw #1]
34188b08:	f012 e801 	vctp.16	r2
34188b0c:	ef10 6c52 	vfma.f16	q3, q0, q1
34188b10:	fe71 0f4d 	vpst
34188b14:	ed86 7e80 	vstrht.16	q3, [r6, #0]
34188b18:	e6f7      	b.n	3418890a <arm_mat_mult_f16+0x202>
34188b1a:	4a21      	ldr	r2, [pc, #132]	@ (34188ba0 <arm_mat_mult_f16+0x498>)
34188b1c:	ed92 3e80 	vldrh.u16	q1, [r2, #0]
34188b20:	4a20      	ldr	r2, [pc, #128]	@ (34188ba4 <arm_mat_mult_f16+0x49c>)
34188b22:	fc93 6e93 	vldrh.u16	q3, [r3, q1, uxtw #1]
34188b26:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
34188b2a:	2201      	movs	r2, #1
34188b2c:	ee13 2f42 	vadd.i16	q1, q1, r2
34188b30:	fc9e 0e95 	vldrh.u16	q0, [lr, q2, uxtw #1]
34188b34:	fc93 8e93 	vldrh.u16	q4, [r3, q1, uxtw #1]
34188b38:	ee15 4f41 	vadd.i16	q2, q2, r1
34188b3c:	ee13 2f42 	vadd.i16	q1, q1, r2
34188b40:	ff16 6d50 	vmul.f16	q3, q3, q0
34188b44:	fc93 0e93 	vldrh.u16	q0, [r3, q1, uxtw #1]
34188b48:	fc9e 2e95 	vldrh.u16	q1, [lr, q2, uxtw #1]
34188b4c:	ee15 4f41 	vadd.i16	q2, q2, r1
34188b50:	ef18 6c52 	vfma.f16	q3, q4, q1
34188b54:	fc9e 2e95 	vldrh.u16	q1, [lr, q2, uxtw #1]
34188b58:	ef10 6c52 	vfma.f16	q3, q0, q1
34188b5c:	ed86 7e80 	vstrh.16	q3, [r6, #0]
34188b60:	687b      	ldr	r3, [r7, #4]
34188b62:	686a      	ldr	r2, [r5, #4]
34188b64:	ed93 7905 	vldr.16	s14, [r3, #10]
34188b68:	edd2 7907 	vldr.16	s15, [r2, #14]
34188b6c:	edd2 5906 	vldr.16	s11, [r2, #12]
34188b70:	ee67 7987 	vmul.f16	s15, s15, s14
34188b74:	ed93 6902 	vldr.16	s12, [r3, #4]
34188b78:	edd2 6908 	vldr.16	s13, [r2, #16]
34188b7c:	ed93 7908 	vldr.16	s14, [r3, #16]
34188b80:	eee5 7986 	vfma.f16	s15, s11, s12
34188b84:	eee6 7987 	vfma.f16	s15, s13, s14
34188b88:	edc6 7908 	vstr.16	s15, [r6, #16]
34188b8c:	e6bd      	b.n	3418890a <arm_mat_mult_f16+0x202>
34188b8e:	bf00      	nop
34188b90:	3418bc10 	.word	0x3418bc10
34188b94:	3418bc00 	.word	0x3418bc00
34188b98:	3418bc50 	.word	0x3418bc50
34188b9c:	3418bc40 	.word	0x3418bc40
34188ba0:	3418bc30 	.word	0x3418bc30
34188ba4:	3418bc20 	.word	0x3418bc20

34188ba8 <arm_mat_mult_f32>:
34188ba8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34188bac:	460e      	mov	r6, r1
34188bae:	ed2d 8b08 	vpush	{d8-d11}
34188bb2:	6853      	ldr	r3, [r2, #4]
34188bb4:	6872      	ldr	r2, [r6, #4]
34188bb6:	b099      	sub	sp, #100	@ 0x64
34188bb8:	8805      	ldrh	r5, [r0, #0]
34188bba:	920b      	str	r2, [sp, #44]	@ 0x2c
34188bbc:	8872      	ldrh	r2, [r6, #2]
34188bbe:	4619      	mov	r1, r3
34188bc0:	9312      	str	r3, [sp, #72]	@ 0x48
34188bc2:	6843      	ldr	r3, [r0, #4]
34188bc4:	4295      	cmp	r5, r2
34188bc6:	469c      	mov	ip, r3
34188bc8:	8844      	ldrh	r4, [r0, #2]
34188bca:	f000 8190 	beq.w	34188eee <arm_mat_mult_f32+0x346>
34188bce:	10ae      	asrs	r6, r5, #2
34188bd0:	f000 80b1 	beq.w	34188d36 <arm_mat_mult_f32+0x18e>
34188bd4:	f002 0103 	and.w	r1, r2, #3
34188bd8:	f021 e801 	vctp.32	r1
34188bdc:	9111      	str	r1, [sp, #68]	@ 0x44
34188bde:	fb04 f102 	mul.w	r1, r4, r2
34188be2:	9812      	ldr	r0, [sp, #72]	@ 0x48
34188be4:	f1c1 0104 	rsb	r1, r1, #4
34188be8:	0089      	lsls	r1, r1, #2
34188bea:	9000      	str	r0, [sp, #0]
34188bec:	9103      	str	r1, [sp, #12]
34188bee:	1e60      	subs	r0, r4, #1
34188bf0:	0091      	lsls	r1, r2, #2
34188bf2:	fb01 f700 	mul.w	r7, r1, r0
34188bf6:	1090      	asrs	r0, r2, #2
34188bf8:	9010      	str	r0, [sp, #64]	@ 0x40
34188bfa:	eb02 0042 	add.w	r0, r2, r2, lsl #1
34188bfe:	9706      	str	r7, [sp, #24]
34188c00:	0087      	lsls	r7, r0, #2
34188c02:	970a      	str	r7, [sp, #40]	@ 0x28
34188c04:	9812      	ldr	r0, [sp, #72]	@ 0x48
34188c06:	0117      	lsls	r7, r2, #4
34188c08:	970e      	str	r7, [sp, #56]	@ 0x38
34188c0a:	1097      	asrs	r7, r2, #2
34188c0c:	eb00 1007 	add.w	r0, r0, r7, lsl #4
34188c10:	9007      	str	r0, [sp, #28]
34188c12:	eb03 0084 	add.w	r0, r3, r4, lsl #2
34188c16:	9001      	str	r0, [sp, #4]
34188c18:	00d0      	lsls	r0, r2, #3
34188c1a:	9009      	str	r0, [sp, #36]	@ 0x24
34188c1c:	00e0      	lsls	r0, r4, #3
34188c1e:	900d      	str	r0, [sp, #52]	@ 0x34
34188c20:	eefd 0a10 	vmrs	r0, p0
34188c24:	9608      	str	r6, [sp, #32]
34188c26:	9616      	str	r6, [sp, #88]	@ 0x58
34188c28:	4626      	mov	r6, r4
34188c2a:	e9cd 5214 	strd	r5, r2, [sp, #80]	@ 0x50
34188c2e:	ea4f 1c04 	mov.w	ip, r4, lsl #4
34188c32:	fa1f fb80 	uxth.w	fp, r0
34188c36:	9d00      	ldr	r5, [sp, #0]
34188c38:	9302      	str	r3, [sp, #8]
34188c3a:	f8cd c03c 	str.w	ip, [sp, #60]	@ 0x3c
34188c3e:	9317      	str	r3, [sp, #92]	@ 0x5c
34188c40:	f8ad b04e 	strh.w	fp, [sp, #78]	@ 0x4e
34188c44:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34188c46:	eb01 0a05 	add.w	sl, r1, r5
34188c4a:	eb05 0903 	add.w	r9, r5, r3
34188c4e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34188c50:	eb05 0803 	add.w	r8, r5, r3
34188c54:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34188c56:	2b00      	cmp	r3, #0
34188c58:	f000 80ef 	beq.w	34188e3a <arm_mat_mult_f32+0x292>
34188c5c:	46ab      	mov	fp, r5
34188c5e:	469c      	mov	ip, r3
34188c60:	9a02      	ldr	r2, [sp, #8]
34188c62:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34188c64:	9f0b      	ldr	r7, [sp, #44]	@ 0x2c
34188c66:	441a      	add	r2, r3
34188c68:	9204      	str	r2, [sp, #16]
34188c6a:	9a01      	ldr	r2, [sp, #4]
34188c6c:	950c      	str	r5, [sp, #48]	@ 0x30
34188c6e:	18d3      	adds	r3, r2, r3
34188c70:	9305      	str	r3, [sp, #20]
34188c72:	2300      	movs	r3, #0
34188c74:	eea4 3b10 	vdup.32	q2, r3
34188c78:	ef24 2154 	vmov	q1, q2
34188c7c:	ef24 0154 	vmov	q0, q2
34188c80:	ef24 8154 	vmov	q4, q2
34188c84:	b306      	cbz	r6, 34188cc8 <arm_mat_mult_f32+0x120>
34188c86:	e9dd 4504 	ldrd	r4, r5, [sp, #16]
34188c8a:	e9dd 0201 	ldrd	r0, r2, [sp, #4]
34188c8e:	463b      	mov	r3, r7
34188c90:	f046 e001 	dls	lr, r6
34188c94:	9600      	str	r6, [sp, #0]
34188c96:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
34188c9a:	f852 6b04 	ldr.w	r6, [r2], #4
34188c9e:	440b      	add	r3, r1
34188ca0:	ee37 4e46 	vfma.f32	q2, q3, r6
34188ca4:	f850 6b04 	ldr.w	r6, [r0], #4
34188ca8:	ee37 8e46 	vfma.f32	q4, q3, r6
34188cac:	f854 6b04 	ldr.w	r6, [r4], #4
34188cb0:	ee37 0e46 	vfma.f32	q0, q3, r6
34188cb4:	f855 6b04 	ldr.w	r6, [r5], #4
34188cb8:	ee37 2e46 	vfma.f32	q1, q3, r6
34188cbc:	f00f c815 	le	lr, 34188c96 <arm_mat_mult_f32+0xee>
34188cc0:	9b06      	ldr	r3, [sp, #24]
34188cc2:	440f      	add	r7, r1
34188cc4:	9e00      	ldr	r6, [sp, #0]
34188cc6:	441f      	add	r7, r3
34188cc8:	ecab 5f04 	vstrw.32	q2, [fp], #16
34188ccc:	9b03      	ldr	r3, [sp, #12]
34188cce:	f1bc 0c01 	subs.w	ip, ip, #1
34188cd2:	ecaa 9f04 	vstrw.32	q4, [sl], #16
34188cd6:	441f      	add	r7, r3
34188cd8:	eca9 1f04 	vstrw.32	q0, [r9], #16
34188cdc:	eca8 3f04 	vstrw.32	q1, [r8], #16
34188ce0:	d1c7      	bne.n	34188c72 <arm_mat_mult_f32+0xca>
34188ce2:	9b07      	ldr	r3, [sp, #28]
34188ce4:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
34188ce6:	469c      	mov	ip, r3
34188ce8:	eb03 0802 	add.w	r8, r3, r2
34188cec:	9a09      	ldr	r2, [sp, #36]	@ 0x24
34188cee:	9d0c      	ldr	r5, [sp, #48]	@ 0x30
34188cf0:	eb03 0902 	add.w	r9, r3, r2
34188cf4:	eb01 0a03 	add.w	sl, r1, r3
34188cf8:	9b11      	ldr	r3, [sp, #68]	@ 0x44
34188cfa:	2b00      	cmp	r3, #0
34188cfc:	d158      	bne.n	34188db0 <arm_mat_mult_f32+0x208>
34188cfe:	9b02      	ldr	r3, [sp, #8]
34188d00:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
34188d02:	9807      	ldr	r0, [sp, #28]
34188d04:	4413      	add	r3, r2
34188d06:	9302      	str	r3, [sp, #8]
34188d08:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34188d0a:	4418      	add	r0, r3
34188d0c:	441d      	add	r5, r3
34188d0e:	9b01      	ldr	r3, [sp, #4]
34188d10:	9007      	str	r0, [sp, #28]
34188d12:	4413      	add	r3, r2
34188d14:	9301      	str	r3, [sp, #4]
34188d16:	9b08      	ldr	r3, [sp, #32]
34188d18:	3b01      	subs	r3, #1
34188d1a:	9308      	str	r3, [sp, #32]
34188d1c:	d192      	bne.n	34188c44 <arm_mat_mult_f32+0x9c>
34188d1e:	4694      	mov	ip, r2
34188d20:	e9dd 5214 	ldrd	r5, r2, [sp, #80]	@ 0x50
34188d24:	9912      	ldr	r1, [sp, #72]	@ 0x48
34188d26:	980e      	ldr	r0, [sp, #56]	@ 0x38
34188d28:	4634      	mov	r4, r6
34188d2a:	e9dd 6316 	ldrd	r6, r3, [sp, #88]	@ 0x58
34188d2e:	fb06 1100 	mla	r1, r6, r0, r1
34188d32:	fb06 3c0c 	mla	ip, r6, ip, r3
34188d36:	f015 0503 	ands.w	r5, r5, #3
34188d3a:	d033      	beq.n	34188da4 <arm_mat_mult_f32+0x1fc>
34188d3c:	fb04 f902 	mul.w	r9, r4, r2
34188d40:	1093      	asrs	r3, r2, #2
34188d42:	0090      	lsls	r0, r2, #2
34188d44:	f002 0203 	and.w	r2, r2, #3
34188d48:	f1c9 0904 	rsb	r9, r9, #4
34188d4c:	9202      	str	r2, [sp, #8]
34188d4e:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
34188d52:	00a2      	lsls	r2, r4, #2
34188d54:	9203      	str	r2, [sp, #12]
34188d56:	46ab      	mov	fp, r5
34188d58:	462a      	mov	r2, r5
34188d5a:	fb00 fa0a 	mul.w	sl, r0, sl
34188d5e:	ea4f 0989 	mov.w	r9, r9, lsl #2
34188d62:	011e      	lsls	r6, r3, #4
34188d64:	2b00      	cmp	r3, #0
34188d66:	f000 80cd 	beq.w	34188f04 <arm_mat_mult_f32+0x35c>
34188d6a:	f04f 0800 	mov.w	r8, #0
34188d6e:	461a      	mov	r2, r3
34188d70:	465f      	mov	r7, fp
34188d72:	9604      	str	r6, [sp, #16]
34188d74:	4693      	mov	fp, r2
34188d76:	460b      	mov	r3, r1
34188d78:	4616      	mov	r6, r2
34188d7a:	9d0b      	ldr	r5, [sp, #44]	@ 0x2c
34188d7c:	eea6 8b10 	vdup.32	q3, r8
34188d80:	2c00      	cmp	r4, #0
34188d82:	d15d      	bne.n	34188e40 <arm_mat_mult_f32+0x298>
34188d84:	3e01      	subs	r6, #1
34188d86:	eca3 7f04 	vstrw.32	q3, [r3], #16
34188d8a:	f105 0510 	add.w	r5, r5, #16
34188d8e:	f10b 3bff 	add.w	fp, fp, #4294967295	@ 0xffffffff
34188d92:	d1f3      	bne.n	34188d7c <arm_mat_mult_f32+0x1d4>
34188d94:	9b02      	ldr	r3, [sp, #8]
34188d96:	2b00      	cmp	r3, #0
34188d98:	d171      	bne.n	34188e7e <arm_mat_mult_f32+0x2d6>
34188d9a:	9b03      	ldr	r3, [sp, #12]
34188d9c:	3f01      	subs	r7, #1
34188d9e:	449c      	add	ip, r3
34188da0:	4401      	add	r1, r0
34188da2:	d1e7      	bne.n	34188d74 <arm_mat_mult_f32+0x1cc>
34188da4:	2000      	movs	r0, #0
34188da6:	b019      	add	sp, #100	@ 0x64
34188da8:	ecbd 8b08 	vpop	{d8-d11}
34188dac:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34188db0:	2300      	movs	r3, #0
34188db2:	eea4 3b10 	vdup.32	q2, r3
34188db6:	e9dd 2301 	ldrd	r2, r3, [sp, #4]
34188dba:	9c0d      	ldr	r4, [sp, #52]	@ 0x34
34188dbc:	ef24 2154 	vmov	q1, q2
34188dc0:	1918      	adds	r0, r3, r4
34188dc2:	ef24 0154 	vmov	q0, q2
34188dc6:	ef24 8154 	vmov	q4, q2
34188dca:	1914      	adds	r4, r2, r4
34188dcc:	b326      	cbz	r6, 34188e18 <arm_mat_mult_f32+0x270>
34188dce:	f046 e001 	dls	lr, r6
34188dd2:	eefd ba10 	vmrs	fp, p0
34188dd6:	9504      	str	r5, [sp, #16]
34188dd8:	f8bd 504e 	ldrh.w	r5, [sp, #78]	@ 0x4e
34188ddc:	9600      	str	r6, [sp, #0]
34188dde:	eeed 5a10 	vmsr	p0, r5
34188de2:	fe71 0f4d 	vpst
34188de6:	ed97 7f00 	vldrwt.u32	q3, [r7, #0]
34188dea:	f853 6b04 	ldr.w	r6, [r3], #4
34188dee:	440f      	add	r7, r1
34188df0:	ee37 4e46 	vfma.f32	q2, q3, r6
34188df4:	f852 6b04 	ldr.w	r6, [r2], #4
34188df8:	ee37 8e46 	vfma.f32	q4, q3, r6
34188dfc:	f850 6b04 	ldr.w	r6, [r0], #4
34188e00:	ee37 0e46 	vfma.f32	q0, q3, r6
34188e04:	f854 6b04 	ldr.w	r6, [r4], #4
34188e08:	ee37 2e46 	vfma.f32	q1, q3, r6
34188e0c:	f00f c819 	le	lr, 34188dde <arm_mat_mult_f32+0x236>
34188e10:	eeed ba10 	vmsr	p0, fp
34188e14:	9e00      	ldr	r6, [sp, #0]
34188e16:	9d04      	ldr	r5, [sp, #16]
34188e18:	fe71 0f4d 	vpst
34188e1c:	ed8c 5f00 	vstrwt.32	q2, [ip, #0]
34188e20:	fe71 0f4d 	vpst
34188e24:	ed8a 9f00 	vstrwt.32	q4, [sl, #0]
34188e28:	fe71 0f4d 	vpst
34188e2c:	ed89 1f00 	vstrwt.32	q0, [r9, #0]
34188e30:	fe71 0f4d 	vpst
34188e34:	ed88 3f00 	vstrwt.32	q1, [r8, #0]
34188e38:	e761      	b.n	34188cfe <arm_mat_mult_f32+0x156>
34188e3a:	46ac      	mov	ip, r5
34188e3c:	9f0b      	ldr	r7, [sp, #44]	@ 0x2c
34188e3e:	e75b      	b.n	34188cf8 <arm_mat_mult_f32+0x150>
34188e40:	e9cd 2100 	strd	r2, r1, [sp]
34188e44:	462a      	mov	r2, r5
34188e46:	4661      	mov	r1, ip
34188e48:	f044 e001 	dls	lr, r4
34188e4c:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34188e50:	f851 6b04 	ldr.w	r6, [r1], #4
34188e54:	4402      	add	r2, r0
34188e56:	ee35 6e46 	vfma.f32	q3, q2, r6
34188e5a:	f00f c809 	le	lr, 34188e4c <arm_mat_mult_f32+0x2a4>
34188e5e:	4405      	add	r5, r0
34188e60:	4455      	add	r5, sl
34188e62:	f1bb 0b01 	subs.w	fp, fp, #1
34188e66:	eca3 7f04 	vstrw.32	q3, [r3], #16
34188e6a:	444d      	add	r5, r9
34188e6c:	d002      	beq.n	34188e74 <arm_mat_mult_f32+0x2cc>
34188e6e:	eea6 8b10 	vdup.32	q3, r8
34188e72:	e7e7      	b.n	34188e44 <arm_mat_mult_f32+0x29c>
34188e74:	9b02      	ldr	r3, [sp, #8]
34188e76:	e9dd 2100 	ldrd	r2, r1, [sp]
34188e7a:	2b00      	cmp	r3, #0
34188e7c:	d08d      	beq.n	34188d9a <arm_mat_mult_f32+0x1f2>
34188e7e:	4613      	mov	r3, r2
34188e80:	9e04      	ldr	r6, [sp, #16]
34188e82:	46bb      	mov	fp, r7
34188e84:	198f      	adds	r7, r1, r6
34188e86:	9a02      	ldr	r2, [sp, #8]
34188e88:	f022 e801 	vctp.32	r2
34188e8c:	eefd 8a10 	vmrs	r8, p0
34188e90:	fa1f f288 	uxth.w	r2, r8
34188e94:	9201      	str	r2, [sp, #4]
34188e96:	2200      	movs	r2, #0
34188e98:	eea6 2b10 	vdup.32	q3, r2
34188e9c:	b1a4      	cbz	r4, 34188ec8 <arm_mat_mult_f32+0x320>
34188e9e:	9a01      	ldr	r2, [sp, #4]
34188ea0:	f044 e001 	dls	lr, r4
34188ea4:	eeed 2a10 	vmsr	p0, r2
34188ea8:	4662      	mov	r2, ip
34188eaa:	f8cd c000 	str.w	ip, [sp]
34188eae:	9404      	str	r4, [sp, #16]
34188eb0:	fe71 0f4d 	vpst
34188eb4:	ed95 5f00 	vldrwt.u32	q2, [r5, #0]
34188eb8:	f852 4b04 	ldr.w	r4, [r2], #4
34188ebc:	4405      	add	r5, r0
34188ebe:	ee35 6e44 	vfma.f32	q3, q2, r4
34188ec2:	f00f c80b 	le	lr, 34188eb0 <arm_mat_mult_f32+0x308>
34188ec6:	9c04      	ldr	r4, [sp, #16]
34188ec8:	eeed 8a10 	vmsr	p0, r8
34188ecc:	9a03      	ldr	r2, [sp, #12]
34188ece:	f1bb 0b01 	subs.w	fp, fp, #1
34188ed2:	fe71 0f4d 	vpst
34188ed6:	ed87 7f00 	vstrwt.32	q3, [r7, #0]
34188eda:	4494      	add	ip, r2
34188edc:	4401      	add	r1, r0
34188ede:	f43f af61 	beq.w	34188da4 <arm_mat_mult_f32+0x1fc>
34188ee2:	2b00      	cmp	r3, #0
34188ee4:	f47f af41 	bne.w	34188d6a <arm_mat_mult_f32+0x1c2>
34188ee8:	460f      	mov	r7, r1
34188eea:	9d0b      	ldr	r5, [sp, #44]	@ 0x2c
34188eec:	e7d3      	b.n	34188e96 <arm_mat_mult_f32+0x2ee>
34188eee:	42a5      	cmp	r5, r4
34188ef0:	f47f ae6d 	bne.w	34188bce <arm_mat_mult_f32+0x26>
34188ef4:	1e6e      	subs	r6, r5, #1
34188ef6:	2e03      	cmp	r6, #3
34188ef8:	f63f ae69 	bhi.w	34188bce <arm_mat_mult_f32+0x26>
34188efc:	e8df f006 	tbb	[pc, r6]
34188f00:	096aacc9 	.word	0x096aacc9
34188f04:	9d02      	ldr	r5, [sp, #8]
34188f06:	2d00      	cmp	r5, #0
34188f08:	f040 80ce 	bne.w	341890a8 <arm_mat_mult_f32+0x500>
34188f0c:	3a01      	subs	r2, #1
34188f0e:	d1fd      	bne.n	34188f0c <arm_mat_mult_f32+0x364>
34188f10:	e748      	b.n	34188da4 <arm_mat_mult_f32+0x1fc>
34188f12:	edd3 5a0a 	vldr	s11, [r3, #40]	@ 0x28
34188f16:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34188f18:	681c      	ldr	r4, [r3, #0]
34188f1a:	f102 0030 	add.w	r0, r2, #48	@ 0x30
34188f1e:	ed92 3f08 	vldrw.u32	q1, [r2, #32]
34188f22:	9002      	str	r0, [sp, #8]
34188f24:	ecb2 7f04 	vldrw.u32	q3, [r2], #16
34188f28:	edcd 5a00 	vstr	s11, [sp]
34188f2c:	edd3 5a0e 	vldr	s11, [r3, #56]	@ 0x38
34188f30:	edcd 5a01 	vstr	s11, [sp, #4]
34188f34:	edd3 5a03 	vldr	s11, [r3, #12]
34188f38:	edcd 5a03 	vstr	s11, [sp, #12]
34188f3c:	edd3 5a07 	vldr	s11, [r3, #28]
34188f40:	edcd 5a04 	vstr	s11, [sp, #16]
34188f44:	ee37 8e64 	vmul.f32	q4, q3, r4
34188f48:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34188f4c:	6919      	ldr	r1, [r3, #16]
34188f4e:	f8d3 a004 	ldr.w	sl, [r3, #4]
34188f52:	f8d3 c020 	ldr.w	ip, [r3, #32]
34188f56:	6b1f      	ldr	r7, [r3, #48]	@ 0x30
34188f58:	ee37 0e61 	vmul.f32	q0, q3, r1
34188f5c:	ee35 8e4a 	vfma.f32	q4, q2, sl
34188f60:	ee37 ae6c 	vmul.f32	q5, q3, ip
34188f64:	ee37 6e67 	vmul.f32	q3, q3, r7
34188f68:	6b5d      	ldr	r5, [r3, #52]	@ 0x34
34188f6a:	f8d3 8008 	ldr.w	r8, [r3, #8]
34188f6e:	9a02      	ldr	r2, [sp, #8]
34188f70:	f8d3 9014 	ldr.w	r9, [r3, #20]
34188f74:	6a5e      	ldr	r6, [r3, #36]	@ 0x24
34188f76:	ee35 6e45 	vfma.f32	q3, q2, r5
34188f7a:	ee35 0e49 	vfma.f32	q0, q2, r9
34188f7e:	ee35 ae46 	vfma.f32	q5, q2, r6
34188f82:	ee33 8e48 	vfma.f32	q4, q1, r8
34188f86:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34188f8a:	9a03      	ldr	r2, [sp, #12]
34188f8c:	9d00      	ldr	r5, [sp, #0]
34188f8e:	ee35 8e42 	vfma.f32	q4, q2, r2
34188f92:	f8d3 e018 	ldr.w	lr, [r3, #24]
34188f96:	ee33 ae45 	vfma.f32	q5, q1, r5
34188f9a:	9d01      	ldr	r5, [sp, #4]
34188f9c:	ee33 0e4e 	vfma.f32	q0, q1, lr
34188fa0:	ee33 6e45 	vfma.f32	q3, q1, r5
34188fa4:	6adc      	ldr	r4, [r3, #44]	@ 0x2c
34188fa6:	f8d3 b03c 	ldr.w	fp, [r3, #60]	@ 0x3c
34188faa:	9b12      	ldr	r3, [sp, #72]	@ 0x48
34188fac:	ee35 ae44 	vfma.f32	q5, q2, r4
34188fb0:	f103 0020 	add.w	r0, r3, #32
34188fb4:	f103 0130 	add.w	r1, r3, #48	@ 0x30
34188fb8:	eca3 9f04 	vstrw.32	q4, [r3], #16
34188fbc:	9a04      	ldr	r2, [sp, #16]
34188fbe:	ee35 6e4b 	vfma.f32	q3, q2, fp
34188fc2:	ee35 0e42 	vfma.f32	q0, q2, r2
34188fc6:	ed83 1f00 	vstrw.32	q0, [r3, #0]
34188fca:	ed80 bf00 	vstrw.32	q5, [r0, #0]
34188fce:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34188fd2:	e6e7      	b.n	34188da4 <arm_mat_mult_f32+0x1fc>
34188fd4:	f04f 0903 	mov.w	r9, #3
34188fd8:	f029 e801 	vctp.32	r9
34188fdc:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34188fde:	f8d3 8000 	ldr.w	r8, [r3]
34188fe2:	fe71 0f4d 	vpst
34188fe6:	ed92 3f06 	vldrwt.u32	q1, [r2, #24]
34188fea:	fe71 0f4d 	vpst
34188fee:	ecb2 7f03 	vldrwt.u32	q3, [r2], #12
34188ff2:	fe71 0f4d 	vpst
34188ff6:	ed92 9f00 	vldrwt.u32	q4, [r2, #0]
34188ffa:	ee37 0e68 	vmul.f32	q0, q3, r8
34188ffe:	f8d3 e00c 	ldr.w	lr, [r3, #12]
34189002:	685f      	ldr	r7, [r3, #4]
34189004:	ee37 4e6e 	vmul.f32	q2, q3, lr
34189008:	ee39 0e47 	vfma.f32	q0, q4, r7
3418900c:	f8d3 c018 	ldr.w	ip, [r3, #24]
34189010:	689c      	ldr	r4, [r3, #8]
34189012:	691e      	ldr	r6, [r3, #16]
34189014:	ee37 6e6c 	vmul.f32	q3, q3, ip
34189018:	ee39 4e46 	vfma.f32	q2, q4, r6
3418901c:	ee33 0e44 	vfma.f32	q0, q1, r4
34189020:	69dd      	ldr	r5, [r3, #28]
34189022:	6959      	ldr	r1, [r3, #20]
34189024:	9812      	ldr	r0, [sp, #72]	@ 0x48
34189026:	f8d3 b020 	ldr.w	fp, [r3, #32]
3418902a:	ee39 6e45 	vfma.f32	q3, q4, r5
3418902e:	fe71 0f4d 	vpst
34189032:	ed80 1f00 	vstrwt.32	q0, [r0, #0]
34189036:	ee33 4e41 	vfma.f32	q2, q1, r1
3418903a:	f100 030c 	add.w	r3, r0, #12
3418903e:	ee33 6e4b 	vfma.f32	q3, q1, fp
34189042:	fe71 0f4d 	vpst
34189046:	ed83 5f00 	vstrwt.32	q2, [r3, #0]
3418904a:	f100 0c18 	add.w	ip, r0, #24
3418904e:	fe71 0f4d 	vpst
34189052:	ed8c 7f00 	vstrwt.32	q3, [ip, #0]
34189056:	e6a5      	b.n	34188da4 <arm_mat_mult_f32+0x1fc>
34189058:	4915      	ldr	r1, [pc, #84]	@ (341890b0 <arm_mat_mult_f32+0x508>)
3418905a:	4a16      	ldr	r2, [pc, #88]	@ (341890b4 <arm_mat_mult_f32+0x50c>)
3418905c:	ed91 1f00 	vldrw.u32	q0, [r1, #0]
34189060:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34189064:	4a14      	ldr	r2, [pc, #80]	@ (341890b8 <arm_mat_mult_f32+0x510>)
34189066:	4915      	ldr	r1, [pc, #84]	@ (341890bc <arm_mat_mult_f32+0x514>)
34189068:	ed92 9f00 	vldrw.u32	q4, [r2, #0]
3418906c:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
3418906e:	fc93 6f41 	vldrw.u32	q3, [r3, q0, uxtw #2]
34189072:	ed91 3f00 	vldrw.u32	q1, [r1, #0]
34189076:	fc92 0f45 	vldrw.u32	q0, [r2, q2, uxtw #2]
3418907a:	fc93 4f43 	vldrw.u32	q2, [r3, q1, uxtw #2]
3418907e:	ff06 6d50 	vmul.f32	q3, q3, q0
34189082:	fc92 2f49 	vldrw.u32	q1, [r2, q4, uxtw #2]
34189086:	ef04 6c52 	vfma.f32	q3, q2, q1
3418908a:	9b12      	ldr	r3, [sp, #72]	@ 0x48
3418908c:	ed83 7f00 	vstrw.32	q3, [r3, #0]
34189090:	e688      	b.n	34188da4 <arm_mat_mult_f32+0x1fc>
34189092:	edd3 7a00 	vldr	s15, [r3]
34189096:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189098:	ed93 7a00 	vldr	s14, [r3]
3418909c:	ee67 7a87 	vmul.f32	s15, s15, s14
341890a0:	9b12      	ldr	r3, [sp, #72]	@ 0x48
341890a2:	edc3 7a00 	vstr	s15, [r3]
341890a6:	e67d      	b.n	34188da4 <arm_mat_mult_f32+0x1fc>
341890a8:	460f      	mov	r7, r1
341890aa:	9d0b      	ldr	r5, [sp, #44]	@ 0x2c
341890ac:	e6eb      	b.n	34188e86 <arm_mat_mult_f32+0x2de>
341890ae:	bf00      	nop
341890b0:	3418bc90 	.word	0x3418bc90
341890b4:	3418bc80 	.word	0x3418bc80
341890b8:	3418bc60 	.word	0x3418bc60
341890bc:	3418bc70 	.word	0x3418bc70

341890c0 <arm_copy_f16>:
341890c0:	b500      	push	{lr}
341890c2:	f012 e001 	dlstp.16	lr, r2
341890c6:	ecb0 7e88 	vldrh.u16	q3, [r0], #16
341890ca:	eca1 7e88 	vstrh.16	q3, [r1], #16
341890ce:	f01f c007 	letp	lr, 341890c6 <arm_copy_f16+0x6>
341890d2:	bd00      	pop	{pc}

341890d4 <arm_copy_f32>:
341890d4:	b510      	push	{r4, lr}
341890d6:	0894      	lsrs	r4, r2, #2
341890d8:	d00d      	beq.n	341890f6 <arm_copy_f32+0x22>
341890da:	468c      	mov	ip, r1
341890dc:	4603      	mov	r3, r0
341890de:	f044 e001 	dls	lr, r4
341890e2:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
341890e6:	ecac 7f04 	vstrw.32	q3, [ip], #16
341890ea:	f00f c007 	le	lr, 341890e2 <arm_copy_f32+0xe>
341890ee:	eb01 1104 	add.w	r1, r1, r4, lsl #4
341890f2:	eb00 1004 	add.w	r0, r0, r4, lsl #4
341890f6:	f012 0203 	ands.w	r2, r2, #3
341890fa:	d009      	beq.n	34189110 <arm_copy_f32+0x3c>
341890fc:	6803      	ldr	r3, [r0, #0]
341890fe:	2a01      	cmp	r2, #1
34189100:	600b      	str	r3, [r1, #0]
34189102:	d005      	beq.n	34189110 <arm_copy_f32+0x3c>
34189104:	6843      	ldr	r3, [r0, #4]
34189106:	2a02      	cmp	r2, #2
34189108:	604b      	str	r3, [r1, #4]
3418910a:	bf1c      	itt	ne
3418910c:	6883      	ldrne	r3, [r0, #8]
3418910e:	608b      	strne	r3, [r1, #8]
34189110:	bd10      	pop	{r4, pc}
34189112:	bf00      	nop

34189114 <__cvt>:
34189114:	b5f0      	push	{r4, r5, r6, r7, lr}
34189116:	ed2d 8b02 	vpush	{d8}
3418911a:	eeb0 8b40 	vmov.f64	d8, d0
3418911e:	b085      	sub	sp, #20
34189120:	4617      	mov	r7, r2
34189122:	460c      	mov	r4, r1
34189124:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
34189126:	ee18 2a90 	vmov	r2, s17
3418912a:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
3418912c:	f025 0520 	bic.w	r5, r5, #32
34189130:	2a00      	cmp	r2, #0
34189132:	bfb6      	itet	lt
34189134:	222d      	movlt	r2, #45	@ 0x2d
34189136:	2200      	movge	r2, #0
34189138:	eeb1 8b40 	vneglt.f64	d8, d0
3418913c:	2d46      	cmp	r5, #70	@ 0x46
3418913e:	701a      	strb	r2, [r3, #0]
34189140:	d004      	beq.n	3418914c <__cvt+0x38>
34189142:	2d45      	cmp	r5, #69	@ 0x45
34189144:	d100      	bne.n	34189148 <__cvt+0x34>
34189146:	3401      	adds	r4, #1
34189148:	2102      	movs	r1, #2
3418914a:	e000      	b.n	3418914e <__cvt+0x3a>
3418914c:	2103      	movs	r1, #3
3418914e:	ab03      	add	r3, sp, #12
34189150:	eeb0 0b48 	vmov.f64	d0, d8
34189154:	4622      	mov	r2, r4
34189156:	9301      	str	r3, [sp, #4]
34189158:	ab02      	add	r3, sp, #8
3418915a:	9300      	str	r3, [sp, #0]
3418915c:	4633      	mov	r3, r6
3418915e:	f000 ff4b 	bl	34189ff8 <_dtoa_r>
34189162:	2d47      	cmp	r5, #71	@ 0x47
34189164:	d114      	bne.n	34189190 <__cvt+0x7c>
34189166:	07fb      	lsls	r3, r7, #31
34189168:	d50a      	bpl.n	34189180 <__cvt+0x6c>
3418916a:	1902      	adds	r2, r0, r4
3418916c:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189170:	2130      	movs	r1, #48	@ 0x30
34189172:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189176:	bf08      	it	eq
34189178:	9203      	streq	r2, [sp, #12]
3418917a:	9b03      	ldr	r3, [sp, #12]
3418917c:	4293      	cmp	r3, r2
3418917e:	d319      	bcc.n	341891b4 <__cvt+0xa0>
34189180:	9b03      	ldr	r3, [sp, #12]
34189182:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189184:	1a1b      	subs	r3, r3, r0
34189186:	6013      	str	r3, [r2, #0]
34189188:	b005      	add	sp, #20
3418918a:	ecbd 8b02 	vpop	{d8}
3418918e:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189190:	2d46      	cmp	r5, #70	@ 0x46
34189192:	eb00 0204 	add.w	r2, r0, r4
34189196:	d1e9      	bne.n	3418916c <__cvt+0x58>
34189198:	7803      	ldrb	r3, [r0, #0]
3418919a:	2b30      	cmp	r3, #48	@ 0x30
3418919c:	d107      	bne.n	341891ae <__cvt+0x9a>
3418919e:	eeb5 8b40 	vcmp.f64	d8, #0.0
341891a2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341891a6:	bf1c      	itt	ne
341891a8:	f1c4 0401 	rsbne	r4, r4, #1
341891ac:	6034      	strne	r4, [r6, #0]
341891ae:	6833      	ldr	r3, [r6, #0]
341891b0:	441a      	add	r2, r3
341891b2:	e7db      	b.n	3418916c <__cvt+0x58>
341891b4:	1c5c      	adds	r4, r3, #1
341891b6:	9403      	str	r4, [sp, #12]
341891b8:	7019      	strb	r1, [r3, #0]
341891ba:	e7de      	b.n	3418917a <__cvt+0x66>

341891bc <__exponent>:
341891bc:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
341891be:	2900      	cmp	r1, #0
341891c0:	7002      	strb	r2, [r0, #0]
341891c2:	bfba      	itte	lt
341891c4:	4249      	neglt	r1, r1
341891c6:	232d      	movlt	r3, #45	@ 0x2d
341891c8:	232b      	movge	r3, #43	@ 0x2b
341891ca:	2909      	cmp	r1, #9
341891cc:	7043      	strb	r3, [r0, #1]
341891ce:	dd28      	ble.n	34189222 <__exponent+0x66>
341891d0:	f10d 0407 	add.w	r4, sp, #7
341891d4:	270a      	movs	r7, #10
341891d6:	4625      	mov	r5, r4
341891d8:	4622      	mov	r2, r4
341891da:	3c01      	subs	r4, #1
341891dc:	fbb1 f6f7 	udiv	r6, r1, r7
341891e0:	fb07 1316 	mls	r3, r7, r6, r1
341891e4:	3330      	adds	r3, #48	@ 0x30
341891e6:	f802 3c01 	strb.w	r3, [r2, #-1]
341891ea:	460b      	mov	r3, r1
341891ec:	4631      	mov	r1, r6
341891ee:	2b63      	cmp	r3, #99	@ 0x63
341891f0:	dcf2      	bgt.n	341891d8 <__exponent+0x1c>
341891f2:	3130      	adds	r1, #48	@ 0x30
341891f4:	1e93      	subs	r3, r2, #2
341891f6:	f804 1c01 	strb.w	r1, [r4, #-1]
341891fa:	1c41      	adds	r1, r0, #1
341891fc:	461c      	mov	r4, r3
341891fe:	42ab      	cmp	r3, r5
34189200:	d30a      	bcc.n	34189218 <__exponent+0x5c>
34189202:	f10d 0309 	add.w	r3, sp, #9
34189206:	1a9b      	subs	r3, r3, r2
34189208:	1c82      	adds	r2, r0, #2
3418920a:	42a5      	cmp	r5, r4
3418920c:	bf38      	it	cc
3418920e:	2300      	movcc	r3, #0
34189210:	4413      	add	r3, r2
34189212:	1a18      	subs	r0, r3, r0
34189214:	b003      	add	sp, #12
34189216:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189218:	f813 6b01 	ldrb.w	r6, [r3], #1
3418921c:	f801 6f01 	strb.w	r6, [r1, #1]!
34189220:	e7ed      	b.n	341891fe <__exponent+0x42>
34189222:	2330      	movs	r3, #48	@ 0x30
34189224:	3130      	adds	r1, #48	@ 0x30
34189226:	7083      	strb	r3, [r0, #2]
34189228:	1d03      	adds	r3, r0, #4
3418922a:	70c1      	strb	r1, [r0, #3]
3418922c:	e7f1      	b.n	34189212 <__exponent+0x56>
	...

34189230 <_printf_float>:
34189230:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189234:	b08d      	sub	sp, #52	@ 0x34
34189236:	460c      	mov	r4, r1
34189238:	4616      	mov	r6, r2
3418923a:	461f      	mov	r7, r3
3418923c:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
34189240:	4605      	mov	r5, r0
34189242:	f000 fdb9 	bl	34189db8 <_localeconv_r>
34189246:	f8d0 b000 	ldr.w	fp, [r0]
3418924a:	4658      	mov	r0, fp
3418924c:	f7f7 fc60 	bl	34180b10 <strlen>
34189250:	2300      	movs	r3, #0
34189252:	f894 9018 	ldrb.w	r9, [r4, #24]
34189256:	930a      	str	r3, [sp, #40]	@ 0x28
34189258:	f8d8 3000 	ldr.w	r3, [r8]
3418925c:	6822      	ldr	r2, [r4, #0]
3418925e:	3307      	adds	r3, #7
34189260:	9005      	str	r0, [sp, #20]
34189262:	f023 0307 	bic.w	r3, r3, #7
34189266:	ecb3 0b02 	vldmia	r3!, {d0}
3418926a:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 341894d0 <_printf_float+0x2a0>
3418926e:	eeb0 6bc0 	vabs.f64	d6, d0
34189272:	f8c8 3000 	str.w	r3, [r8]
34189276:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
3418927a:	eeb4 6b47 	vcmp.f64	d6, d7
3418927e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189282:	dd24      	ble.n	341892ce <_printf_float+0x9e>
34189284:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
34189288:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418928c:	d502      	bpl.n	34189294 <_printf_float+0x64>
3418928e:	232d      	movs	r3, #45	@ 0x2d
34189290:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189294:	4990      	ldr	r1, [pc, #576]	@ (341894d8 <_printf_float+0x2a8>)
34189296:	4b91      	ldr	r3, [pc, #580]	@ (341894dc <_printf_float+0x2ac>)
34189298:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
3418929c:	bf8c      	ite	hi
3418929e:	4688      	movhi	r8, r1
341892a0:	4698      	movls	r8, r3
341892a2:	f022 0204 	bic.w	r2, r2, #4
341892a6:	2303      	movs	r3, #3
341892a8:	f04f 0a00 	mov.w	sl, #0
341892ac:	6022      	str	r2, [r4, #0]
341892ae:	6123      	str	r3, [r4, #16]
341892b0:	4633      	mov	r3, r6
341892b2:	aa0b      	add	r2, sp, #44	@ 0x2c
341892b4:	4621      	mov	r1, r4
341892b6:	4628      	mov	r0, r5
341892b8:	9700      	str	r7, [sp, #0]
341892ba:	f000 f9d3 	bl	34189664 <_printf_common>
341892be:	3001      	adds	r0, #1
341892c0:	f040 8089 	bne.w	341893d6 <_printf_float+0x1a6>
341892c4:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341892c8:	b00d      	add	sp, #52	@ 0x34
341892ca:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341892ce:	eeb4 0b40 	vcmp.f64	d0, d0
341892d2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341892d6:	d709      	bvc.n	341892ec <_printf_float+0xbc>
341892d8:	ee10 3a90 	vmov	r3, s1
341892dc:	4980      	ldr	r1, [pc, #512]	@ (341894e0 <_printf_float+0x2b0>)
341892de:	2b00      	cmp	r3, #0
341892e0:	bfbc      	itt	lt
341892e2:	232d      	movlt	r3, #45	@ 0x2d
341892e4:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
341892e8:	4b7e      	ldr	r3, [pc, #504]	@ (341894e4 <_printf_float+0x2b4>)
341892ea:	e7d5      	b.n	34189298 <_printf_float+0x68>
341892ec:	6863      	ldr	r3, [r4, #4]
341892ee:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
341892f2:	1c59      	adds	r1, r3, #1
341892f4:	d139      	bne.n	3418936a <_printf_float+0x13a>
341892f6:	2306      	movs	r3, #6
341892f8:	6063      	str	r3, [r4, #4]
341892fa:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
341892fe:	2300      	movs	r3, #0
34189300:	4628      	mov	r0, r5
34189302:	6022      	str	r2, [r4, #0]
34189304:	9303      	str	r3, [sp, #12]
34189306:	ab0a      	add	r3, sp, #40	@ 0x28
34189308:	e9cd 9301 	strd	r9, r3, [sp, #4]
3418930c:	ab09      	add	r3, sp, #36	@ 0x24
3418930e:	9300      	str	r3, [sp, #0]
34189310:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
34189314:	6861      	ldr	r1, [r4, #4]
34189316:	f7ff fefd 	bl	34189114 <__cvt>
3418931a:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
3418931e:	4680      	mov	r8, r0
34189320:	9909      	ldr	r1, [sp, #36]	@ 0x24
34189322:	d129      	bne.n	34189378 <_printf_float+0x148>
34189324:	1cc8      	adds	r0, r1, #3
34189326:	db02      	blt.n	3418932e <_printf_float+0xfe>
34189328:	6863      	ldr	r3, [r4, #4]
3418932a:	428b      	cmp	r3, r1
3418932c:	da41      	bge.n	341893b2 <_printf_float+0x182>
3418932e:	f1a9 0902 	sub.w	r9, r9, #2
34189332:	fa5f f989 	uxtb.w	r9, r9
34189336:	3901      	subs	r1, #1
34189338:	464a      	mov	r2, r9
3418933a:	f104 0050 	add.w	r0, r4, #80	@ 0x50
3418933e:	9109      	str	r1, [sp, #36]	@ 0x24
34189340:	f7ff ff3c 	bl	341891bc <__exponent>
34189344:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
34189346:	4682      	mov	sl, r0
34189348:	1813      	adds	r3, r2, r0
3418934a:	2a01      	cmp	r2, #1
3418934c:	6123      	str	r3, [r4, #16]
3418934e:	dc02      	bgt.n	34189356 <_printf_float+0x126>
34189350:	6822      	ldr	r2, [r4, #0]
34189352:	07d2      	lsls	r2, r2, #31
34189354:	d501      	bpl.n	3418935a <_printf_float+0x12a>
34189356:	3301      	adds	r3, #1
34189358:	6123      	str	r3, [r4, #16]
3418935a:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
3418935e:	2b00      	cmp	r3, #0
34189360:	d0a6      	beq.n	341892b0 <_printf_float+0x80>
34189362:	232d      	movs	r3, #45	@ 0x2d
34189364:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189368:	e7a2      	b.n	341892b0 <_printf_float+0x80>
3418936a:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
3418936e:	d1c4      	bne.n	341892fa <_printf_float+0xca>
34189370:	2b00      	cmp	r3, #0
34189372:	d1c2      	bne.n	341892fa <_printf_float+0xca>
34189374:	2301      	movs	r3, #1
34189376:	e7bf      	b.n	341892f8 <_printf_float+0xc8>
34189378:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
3418937c:	d9db      	bls.n	34189336 <_printf_float+0x106>
3418937e:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
34189382:	d118      	bne.n	341893b6 <_printf_float+0x186>
34189384:	2900      	cmp	r1, #0
34189386:	6863      	ldr	r3, [r4, #4]
34189388:	dd0b      	ble.n	341893a2 <_printf_float+0x172>
3418938a:	6121      	str	r1, [r4, #16]
3418938c:	b913      	cbnz	r3, 34189394 <_printf_float+0x164>
3418938e:	6822      	ldr	r2, [r4, #0]
34189390:	07d0      	lsls	r0, r2, #31
34189392:	d502      	bpl.n	3418939a <_printf_float+0x16a>
34189394:	3301      	adds	r3, #1
34189396:	440b      	add	r3, r1
34189398:	6123      	str	r3, [r4, #16]
3418939a:	f04f 0a00 	mov.w	sl, #0
3418939e:	65a1      	str	r1, [r4, #88]	@ 0x58
341893a0:	e7db      	b.n	3418935a <_printf_float+0x12a>
341893a2:	b913      	cbnz	r3, 341893aa <_printf_float+0x17a>
341893a4:	6822      	ldr	r2, [r4, #0]
341893a6:	07d2      	lsls	r2, r2, #31
341893a8:	d501      	bpl.n	341893ae <_printf_float+0x17e>
341893aa:	3302      	adds	r3, #2
341893ac:	e7f4      	b.n	34189398 <_printf_float+0x168>
341893ae:	2301      	movs	r3, #1
341893b0:	e7f2      	b.n	34189398 <_printf_float+0x168>
341893b2:	f04f 0967 	mov.w	r9, #103	@ 0x67
341893b6:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
341893b8:	428b      	cmp	r3, r1
341893ba:	dc05      	bgt.n	341893c8 <_printf_float+0x198>
341893bc:	6823      	ldr	r3, [r4, #0]
341893be:	6121      	str	r1, [r4, #16]
341893c0:	07d8      	lsls	r0, r3, #31
341893c2:	d5ea      	bpl.n	3418939a <_printf_float+0x16a>
341893c4:	1c4b      	adds	r3, r1, #1
341893c6:	e7e7      	b.n	34189398 <_printf_float+0x168>
341893c8:	2900      	cmp	r1, #0
341893ca:	bfd4      	ite	le
341893cc:	f1c1 0202 	rsble	r2, r1, #2
341893d0:	2201      	movgt	r2, #1
341893d2:	4413      	add	r3, r2
341893d4:	e7e0      	b.n	34189398 <_printf_float+0x168>
341893d6:	6823      	ldr	r3, [r4, #0]
341893d8:	055a      	lsls	r2, r3, #21
341893da:	d407      	bmi.n	341893ec <_printf_float+0x1bc>
341893dc:	6923      	ldr	r3, [r4, #16]
341893de:	4642      	mov	r2, r8
341893e0:	4631      	mov	r1, r6
341893e2:	4628      	mov	r0, r5
341893e4:	47b8      	blx	r7
341893e6:	3001      	adds	r0, #1
341893e8:	d12a      	bne.n	34189440 <_printf_float+0x210>
341893ea:	e76b      	b.n	341892c4 <_printf_float+0x94>
341893ec:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
341893f0:	f240 80e2 	bls.w	341895b8 <_printf_float+0x388>
341893f4:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
341893f8:	eeb5 7b40 	vcmp.f64	d7, #0.0
341893fc:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189400:	d133      	bne.n	3418946a <_printf_float+0x23a>
34189402:	2301      	movs	r3, #1
34189404:	4a38      	ldr	r2, [pc, #224]	@ (341894e8 <_printf_float+0x2b8>)
34189406:	4631      	mov	r1, r6
34189408:	4628      	mov	r0, r5
3418940a:	47b8      	blx	r7
3418940c:	3001      	adds	r0, #1
3418940e:	f43f af59 	beq.w	341892c4 <_printf_float+0x94>
34189412:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
34189416:	4543      	cmp	r3, r8
34189418:	db02      	blt.n	34189420 <_printf_float+0x1f0>
3418941a:	6823      	ldr	r3, [r4, #0]
3418941c:	07d8      	lsls	r0, r3, #31
3418941e:	d50f      	bpl.n	34189440 <_printf_float+0x210>
34189420:	9b05      	ldr	r3, [sp, #20]
34189422:	465a      	mov	r2, fp
34189424:	4631      	mov	r1, r6
34189426:	4628      	mov	r0, r5
34189428:	47b8      	blx	r7
3418942a:	3001      	adds	r0, #1
3418942c:	f43f af4a 	beq.w	341892c4 <_printf_float+0x94>
34189430:	f04f 0900 	mov.w	r9, #0
34189434:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189438:	f104 0a1a 	add.w	sl, r4, #26
3418943c:	45c8      	cmp	r8, r9
3418943e:	dc09      	bgt.n	34189454 <_printf_float+0x224>
34189440:	6823      	ldr	r3, [r4, #0]
34189442:	079b      	lsls	r3, r3, #30
34189444:	f100 8109 	bmi.w	3418965a <_printf_float+0x42a>
34189448:	68e0      	ldr	r0, [r4, #12]
3418944a:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418944c:	4298      	cmp	r0, r3
3418944e:	bfb8      	it	lt
34189450:	4618      	movlt	r0, r3
34189452:	e739      	b.n	341892c8 <_printf_float+0x98>
34189454:	2301      	movs	r3, #1
34189456:	4652      	mov	r2, sl
34189458:	4631      	mov	r1, r6
3418945a:	4628      	mov	r0, r5
3418945c:	47b8      	blx	r7
3418945e:	3001      	adds	r0, #1
34189460:	f43f af30 	beq.w	341892c4 <_printf_float+0x94>
34189464:	f109 0901 	add.w	r9, r9, #1
34189468:	e7e8      	b.n	3418943c <_printf_float+0x20c>
3418946a:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418946c:	2b00      	cmp	r3, #0
3418946e:	dc3d      	bgt.n	341894ec <_printf_float+0x2bc>
34189470:	2301      	movs	r3, #1
34189472:	4a1d      	ldr	r2, [pc, #116]	@ (341894e8 <_printf_float+0x2b8>)
34189474:	4631      	mov	r1, r6
34189476:	4628      	mov	r0, r5
34189478:	47b8      	blx	r7
3418947a:	3001      	adds	r0, #1
3418947c:	f43f af22 	beq.w	341892c4 <_printf_float+0x94>
34189480:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
34189484:	ea59 0303 	orrs.w	r3, r9, r3
34189488:	d102      	bne.n	34189490 <_printf_float+0x260>
3418948a:	6823      	ldr	r3, [r4, #0]
3418948c:	07d9      	lsls	r1, r3, #31
3418948e:	d5d7      	bpl.n	34189440 <_printf_float+0x210>
34189490:	9b05      	ldr	r3, [sp, #20]
34189492:	465a      	mov	r2, fp
34189494:	4631      	mov	r1, r6
34189496:	4628      	mov	r0, r5
34189498:	47b8      	blx	r7
3418949a:	3001      	adds	r0, #1
3418949c:	f43f af12 	beq.w	341892c4 <_printf_float+0x94>
341894a0:	f04f 0a00 	mov.w	sl, #0
341894a4:	f104 0b1a 	add.w	fp, r4, #26
341894a8:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341894aa:	425b      	negs	r3, r3
341894ac:	4553      	cmp	r3, sl
341894ae:	dc01      	bgt.n	341894b4 <_printf_float+0x284>
341894b0:	464b      	mov	r3, r9
341894b2:	e794      	b.n	341893de <_printf_float+0x1ae>
341894b4:	2301      	movs	r3, #1
341894b6:	465a      	mov	r2, fp
341894b8:	4631      	mov	r1, r6
341894ba:	4628      	mov	r0, r5
341894bc:	47b8      	blx	r7
341894be:	3001      	adds	r0, #1
341894c0:	f43f af00 	beq.w	341892c4 <_printf_float+0x94>
341894c4:	f10a 0a01 	add.w	sl, sl, #1
341894c8:	e7ee      	b.n	341894a8 <_printf_float+0x278>
341894ca:	bf00      	nop
341894cc:	f3af 8000 	nop.w
341894d0:	ffffffff 	.word	0xffffffff
341894d4:	7fefffff 	.word	0x7fefffff
341894d8:	3418bca4 	.word	0x3418bca4
341894dc:	3418bca0 	.word	0x3418bca0
341894e0:	3418bcac 	.word	0x3418bcac
341894e4:	3418bca8 	.word	0x3418bca8
341894e8:	3418bcb0 	.word	0x3418bcb0
341894ec:	6da3      	ldr	r3, [r4, #88]	@ 0x58
341894ee:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
341894f2:	4553      	cmp	r3, sl
341894f4:	bfa8      	it	ge
341894f6:	4653      	movge	r3, sl
341894f8:	2b00      	cmp	r3, #0
341894fa:	4699      	mov	r9, r3
341894fc:	dc37      	bgt.n	3418956e <_printf_float+0x33e>
341894fe:	2300      	movs	r3, #0
34189500:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
34189504:	f104 021a 	add.w	r2, r4, #26
34189508:	9307      	str	r3, [sp, #28]
3418950a:	6da3      	ldr	r3, [r4, #88]	@ 0x58
3418950c:	9907      	ldr	r1, [sp, #28]
3418950e:	9306      	str	r3, [sp, #24]
34189510:	eba3 0309 	sub.w	r3, r3, r9
34189514:	428b      	cmp	r3, r1
34189516:	dc31      	bgt.n	3418957c <_printf_float+0x34c>
34189518:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418951a:	459a      	cmp	sl, r3
3418951c:	dc3b      	bgt.n	34189596 <_printf_float+0x366>
3418951e:	6823      	ldr	r3, [r4, #0]
34189520:	07da      	lsls	r2, r3, #31
34189522:	d438      	bmi.n	34189596 <_printf_float+0x366>
34189524:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189526:	ebaa 0903 	sub.w	r9, sl, r3
3418952a:	9b06      	ldr	r3, [sp, #24]
3418952c:	ebaa 0303 	sub.w	r3, sl, r3
34189530:	4599      	cmp	r9, r3
34189532:	bfa8      	it	ge
34189534:	4699      	movge	r9, r3
34189536:	f1b9 0f00 	cmp.w	r9, #0
3418953a:	dc34      	bgt.n	341895a6 <_printf_float+0x376>
3418953c:	f04f 0800 	mov.w	r8, #0
34189540:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
34189544:	f104 0b1a 	add.w	fp, r4, #26
34189548:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418954a:	ebaa 0303 	sub.w	r3, sl, r3
3418954e:	eba3 0309 	sub.w	r3, r3, r9
34189552:	4543      	cmp	r3, r8
34189554:	f77f af74 	ble.w	34189440 <_printf_float+0x210>
34189558:	2301      	movs	r3, #1
3418955a:	465a      	mov	r2, fp
3418955c:	4631      	mov	r1, r6
3418955e:	4628      	mov	r0, r5
34189560:	47b8      	blx	r7
34189562:	3001      	adds	r0, #1
34189564:	f43f aeae 	beq.w	341892c4 <_printf_float+0x94>
34189568:	f108 0801 	add.w	r8, r8, #1
3418956c:	e7ec      	b.n	34189548 <_printf_float+0x318>
3418956e:	4642      	mov	r2, r8
34189570:	4631      	mov	r1, r6
34189572:	4628      	mov	r0, r5
34189574:	47b8      	blx	r7
34189576:	3001      	adds	r0, #1
34189578:	d1c1      	bne.n	341894fe <_printf_float+0x2ce>
3418957a:	e6a3      	b.n	341892c4 <_printf_float+0x94>
3418957c:	2301      	movs	r3, #1
3418957e:	4631      	mov	r1, r6
34189580:	4628      	mov	r0, r5
34189582:	9206      	str	r2, [sp, #24]
34189584:	47b8      	blx	r7
34189586:	3001      	adds	r0, #1
34189588:	f43f ae9c 	beq.w	341892c4 <_printf_float+0x94>
3418958c:	9b07      	ldr	r3, [sp, #28]
3418958e:	9a06      	ldr	r2, [sp, #24]
34189590:	3301      	adds	r3, #1
34189592:	9307      	str	r3, [sp, #28]
34189594:	e7b9      	b.n	3418950a <_printf_float+0x2da>
34189596:	9b05      	ldr	r3, [sp, #20]
34189598:	465a      	mov	r2, fp
3418959a:	4631      	mov	r1, r6
3418959c:	4628      	mov	r0, r5
3418959e:	47b8      	blx	r7
341895a0:	3001      	adds	r0, #1
341895a2:	d1bf      	bne.n	34189524 <_printf_float+0x2f4>
341895a4:	e68e      	b.n	341892c4 <_printf_float+0x94>
341895a6:	9a06      	ldr	r2, [sp, #24]
341895a8:	464b      	mov	r3, r9
341895aa:	4631      	mov	r1, r6
341895ac:	4628      	mov	r0, r5
341895ae:	4442      	add	r2, r8
341895b0:	47b8      	blx	r7
341895b2:	3001      	adds	r0, #1
341895b4:	d1c2      	bne.n	3418953c <_printf_float+0x30c>
341895b6:	e685      	b.n	341892c4 <_printf_float+0x94>
341895b8:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
341895bc:	f1b9 0f01 	cmp.w	r9, #1
341895c0:	dc01      	bgt.n	341895c6 <_printf_float+0x396>
341895c2:	07db      	lsls	r3, r3, #31
341895c4:	d536      	bpl.n	34189634 <_printf_float+0x404>
341895c6:	2301      	movs	r3, #1
341895c8:	4642      	mov	r2, r8
341895ca:	4631      	mov	r1, r6
341895cc:	4628      	mov	r0, r5
341895ce:	47b8      	blx	r7
341895d0:	3001      	adds	r0, #1
341895d2:	f43f ae77 	beq.w	341892c4 <_printf_float+0x94>
341895d6:	9b05      	ldr	r3, [sp, #20]
341895d8:	465a      	mov	r2, fp
341895da:	4631      	mov	r1, r6
341895dc:	4628      	mov	r0, r5
341895de:	47b8      	blx	r7
341895e0:	3001      	adds	r0, #1
341895e2:	f43f ae6f 	beq.w	341892c4 <_printf_float+0x94>
341895e6:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
341895ea:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
341895ee:	eeb5 7b40 	vcmp.f64	d7, #0.0
341895f2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341895f6:	d018      	beq.n	3418962a <_printf_float+0x3fa>
341895f8:	464b      	mov	r3, r9
341895fa:	f108 0201 	add.w	r2, r8, #1
341895fe:	4631      	mov	r1, r6
34189600:	4628      	mov	r0, r5
34189602:	47b8      	blx	r7
34189604:	3001      	adds	r0, #1
34189606:	d10c      	bne.n	34189622 <_printf_float+0x3f2>
34189608:	e65c      	b.n	341892c4 <_printf_float+0x94>
3418960a:	2301      	movs	r3, #1
3418960c:	465a      	mov	r2, fp
3418960e:	4631      	mov	r1, r6
34189610:	4628      	mov	r0, r5
34189612:	47b8      	blx	r7
34189614:	3001      	adds	r0, #1
34189616:	f43f ae55 	beq.w	341892c4 <_printf_float+0x94>
3418961a:	f108 0801 	add.w	r8, r8, #1
3418961e:	45c8      	cmp	r8, r9
34189620:	dbf3      	blt.n	3418960a <_printf_float+0x3da>
34189622:	4653      	mov	r3, sl
34189624:	f104 0250 	add.w	r2, r4, #80	@ 0x50
34189628:	e6da      	b.n	341893e0 <_printf_float+0x1b0>
3418962a:	f04f 0800 	mov.w	r8, #0
3418962e:	f104 0b1a 	add.w	fp, r4, #26
34189632:	e7f4      	b.n	3418961e <_printf_float+0x3ee>
34189634:	2301      	movs	r3, #1
34189636:	4642      	mov	r2, r8
34189638:	e7e1      	b.n	341895fe <_printf_float+0x3ce>
3418963a:	2301      	movs	r3, #1
3418963c:	464a      	mov	r2, r9
3418963e:	4631      	mov	r1, r6
34189640:	4628      	mov	r0, r5
34189642:	47b8      	blx	r7
34189644:	3001      	adds	r0, #1
34189646:	f43f ae3d 	beq.w	341892c4 <_printf_float+0x94>
3418964a:	f108 0801 	add.w	r8, r8, #1
3418964e:	68e3      	ldr	r3, [r4, #12]
34189650:	990b      	ldr	r1, [sp, #44]	@ 0x2c
34189652:	1a5b      	subs	r3, r3, r1
34189654:	4543      	cmp	r3, r8
34189656:	dcf0      	bgt.n	3418963a <_printf_float+0x40a>
34189658:	e6f6      	b.n	34189448 <_printf_float+0x218>
3418965a:	f04f 0800 	mov.w	r8, #0
3418965e:	f104 0919 	add.w	r9, r4, #25
34189662:	e7f4      	b.n	3418964e <_printf_float+0x41e>

34189664 <_printf_common>:
34189664:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34189668:	4616      	mov	r6, r2
3418966a:	4698      	mov	r8, r3
3418966c:	688a      	ldr	r2, [r1, #8]
3418966e:	4607      	mov	r7, r0
34189670:	690b      	ldr	r3, [r1, #16]
34189672:	460c      	mov	r4, r1
34189674:	f8dd 9020 	ldr.w	r9, [sp, #32]
34189678:	4293      	cmp	r3, r2
3418967a:	bfb8      	it	lt
3418967c:	4613      	movlt	r3, r2
3418967e:	6033      	str	r3, [r6, #0]
34189680:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
34189684:	b10a      	cbz	r2, 3418968a <_printf_common+0x26>
34189686:	3301      	adds	r3, #1
34189688:	6033      	str	r3, [r6, #0]
3418968a:	6823      	ldr	r3, [r4, #0]
3418968c:	0699      	lsls	r1, r3, #26
3418968e:	bf42      	ittt	mi
34189690:	6833      	ldrmi	r3, [r6, #0]
34189692:	3302      	addmi	r3, #2
34189694:	6033      	strmi	r3, [r6, #0]
34189696:	6825      	ldr	r5, [r4, #0]
34189698:	f015 0506 	ands.w	r5, r5, #6
3418969c:	d106      	bne.n	341896ac <_printf_common+0x48>
3418969e:	f104 0a19 	add.w	sl, r4, #25
341896a2:	68e3      	ldr	r3, [r4, #12]
341896a4:	6832      	ldr	r2, [r6, #0]
341896a6:	1a9b      	subs	r3, r3, r2
341896a8:	42ab      	cmp	r3, r5
341896aa:	dc2b      	bgt.n	34189704 <_printf_common+0xa0>
341896ac:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
341896b0:	6822      	ldr	r2, [r4, #0]
341896b2:	3b00      	subs	r3, #0
341896b4:	bf18      	it	ne
341896b6:	2301      	movne	r3, #1
341896b8:	0692      	lsls	r2, r2, #26
341896ba:	d430      	bmi.n	3418971e <_printf_common+0xba>
341896bc:	f104 0243 	add.w	r2, r4, #67	@ 0x43
341896c0:	4641      	mov	r1, r8
341896c2:	4638      	mov	r0, r7
341896c4:	47c8      	blx	r9
341896c6:	3001      	adds	r0, #1
341896c8:	d023      	beq.n	34189712 <_printf_common+0xae>
341896ca:	6823      	ldr	r3, [r4, #0]
341896cc:	341a      	adds	r4, #26
341896ce:	f854 2c0a 	ldr.w	r2, [r4, #-10]
341896d2:	f003 0306 	and.w	r3, r3, #6
341896d6:	2b04      	cmp	r3, #4
341896d8:	bf0a      	itet	eq
341896da:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
341896de:	2500      	movne	r5, #0
341896e0:	6833      	ldreq	r3, [r6, #0]
341896e2:	f04f 0600 	mov.w	r6, #0
341896e6:	bf08      	it	eq
341896e8:	1aed      	subeq	r5, r5, r3
341896ea:	f854 3c12 	ldr.w	r3, [r4, #-18]
341896ee:	bf08      	it	eq
341896f0:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
341896f4:	4293      	cmp	r3, r2
341896f6:	bfc4      	itt	gt
341896f8:	1a9b      	subgt	r3, r3, r2
341896fa:	18ed      	addgt	r5, r5, r3
341896fc:	42b5      	cmp	r5, r6
341896fe:	d11a      	bne.n	34189736 <_printf_common+0xd2>
34189700:	2000      	movs	r0, #0
34189702:	e008      	b.n	34189716 <_printf_common+0xb2>
34189704:	2301      	movs	r3, #1
34189706:	4652      	mov	r2, sl
34189708:	4641      	mov	r1, r8
3418970a:	4638      	mov	r0, r7
3418970c:	47c8      	blx	r9
3418970e:	3001      	adds	r0, #1
34189710:	d103      	bne.n	3418971a <_printf_common+0xb6>
34189712:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189716:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418971a:	3501      	adds	r5, #1
3418971c:	e7c1      	b.n	341896a2 <_printf_common+0x3e>
3418971e:	18e1      	adds	r1, r4, r3
34189720:	1c5a      	adds	r2, r3, #1
34189722:	2030      	movs	r0, #48	@ 0x30
34189724:	3302      	adds	r3, #2
34189726:	4422      	add	r2, r4
34189728:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
3418972c:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
34189730:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
34189734:	e7c2      	b.n	341896bc <_printf_common+0x58>
34189736:	2301      	movs	r3, #1
34189738:	4622      	mov	r2, r4
3418973a:	4641      	mov	r1, r8
3418973c:	4638      	mov	r0, r7
3418973e:	47c8      	blx	r9
34189740:	3001      	adds	r0, #1
34189742:	d0e6      	beq.n	34189712 <_printf_common+0xae>
34189744:	3601      	adds	r6, #1
34189746:	e7d9      	b.n	341896fc <_printf_common+0x98>

34189748 <_printf_i>:
34189748:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
3418974c:	7e0d      	ldrb	r5, [r1, #24]
3418974e:	b085      	sub	sp, #20
34189750:	4690      	mov	r8, r2
34189752:	4607      	mov	r7, r0
34189754:	2d78      	cmp	r5, #120	@ 0x78
34189756:	460c      	mov	r4, r1
34189758:	4699      	mov	r9, r3
3418975a:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
3418975c:	f101 0243 	add.w	r2, r1, #67	@ 0x43
34189760:	d807      	bhi.n	34189772 <_printf_i+0x2a>
34189762:	2d62      	cmp	r5, #98	@ 0x62
34189764:	d80a      	bhi.n	3418977c <_printf_i+0x34>
34189766:	2d00      	cmp	r5, #0
34189768:	f000 80d7 	beq.w	3418991a <_printf_i+0x1d2>
3418976c:	2d58      	cmp	r5, #88	@ 0x58
3418976e:	f000 80bc 	beq.w	341898ea <_printf_i+0x1a2>
34189772:	f104 0642 	add.w	r6, r4, #66	@ 0x42
34189776:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
3418977a:	e03b      	b.n	341897f4 <_printf_i+0xac>
3418977c:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
34189780:	2b15      	cmp	r3, #21
34189782:	d8f6      	bhi.n	34189772 <_printf_i+0x2a>
34189784:	a101      	add	r1, pc, #4	@ (adr r1, 3418978c <_printf_i+0x44>)
34189786:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
3418978a:	bf00      	nop
3418978c:	341897e5 	.word	0x341897e5
34189790:	341897f9 	.word	0x341897f9
34189794:	34189773 	.word	0x34189773
34189798:	34189773 	.word	0x34189773
3418979c:	34189773 	.word	0x34189773
341897a0:	34189773 	.word	0x34189773
341897a4:	341897f9 	.word	0x341897f9
341897a8:	34189773 	.word	0x34189773
341897ac:	34189773 	.word	0x34189773
341897b0:	34189773 	.word	0x34189773
341897b4:	34189773 	.word	0x34189773
341897b8:	34189901 	.word	0x34189901
341897bc:	34189823 	.word	0x34189823
341897c0:	341898b3 	.word	0x341898b3
341897c4:	34189773 	.word	0x34189773
341897c8:	34189773 	.word	0x34189773
341897cc:	34189923 	.word	0x34189923
341897d0:	34189773 	.word	0x34189773
341897d4:	34189823 	.word	0x34189823
341897d8:	34189773 	.word	0x34189773
341897dc:	34189773 	.word	0x34189773
341897e0:	341898bb 	.word	0x341898bb
341897e4:	6833      	ldr	r3, [r6, #0]
341897e6:	1d1a      	adds	r2, r3, #4
341897e8:	681b      	ldr	r3, [r3, #0]
341897ea:	6032      	str	r2, [r6, #0]
341897ec:	f104 0642 	add.w	r6, r4, #66	@ 0x42
341897f0:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
341897f4:	2301      	movs	r3, #1
341897f6:	e0a1      	b.n	3418993c <_printf_i+0x1f4>
341897f8:	6833      	ldr	r3, [r6, #0]
341897fa:	6820      	ldr	r0, [r4, #0]
341897fc:	1d19      	adds	r1, r3, #4
341897fe:	6031      	str	r1, [r6, #0]
34189800:	0606      	lsls	r6, r0, #24
34189802:	d501      	bpl.n	34189808 <_printf_i+0xc0>
34189804:	681d      	ldr	r5, [r3, #0]
34189806:	e003      	b.n	34189810 <_printf_i+0xc8>
34189808:	0645      	lsls	r5, r0, #25
3418980a:	d5fb      	bpl.n	34189804 <_printf_i+0xbc>
3418980c:	f9b3 5000 	ldrsh.w	r5, [r3]
34189810:	2d00      	cmp	r5, #0
34189812:	da03      	bge.n	3418981c <_printf_i+0xd4>
34189814:	232d      	movs	r3, #45	@ 0x2d
34189816:	426d      	negs	r5, r5
34189818:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418981c:	485b      	ldr	r0, [pc, #364]	@ (3418998c <_printf_i+0x244>)
3418981e:	230a      	movs	r3, #10
34189820:	e011      	b.n	34189846 <_printf_i+0xfe>
34189822:	6821      	ldr	r1, [r4, #0]
34189824:	6833      	ldr	r3, [r6, #0]
34189826:	0608      	lsls	r0, r1, #24
34189828:	f853 5b04 	ldr.w	r5, [r3], #4
3418982c:	d402      	bmi.n	34189834 <_printf_i+0xec>
3418982e:	0649      	lsls	r1, r1, #25
34189830:	bf48      	it	mi
34189832:	b2ad      	uxthmi	r5, r5
34189834:	6033      	str	r3, [r6, #0]
34189836:	7e23      	ldrb	r3, [r4, #24]
34189838:	4854      	ldr	r0, [pc, #336]	@ (3418998c <_printf_i+0x244>)
3418983a:	2b6f      	cmp	r3, #111	@ 0x6f
3418983c:	d15c      	bne.n	341898f8 <_printf_i+0x1b0>
3418983e:	2308      	movs	r3, #8
34189840:	2100      	movs	r1, #0
34189842:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
34189846:	6866      	ldr	r6, [r4, #4]
34189848:	2e00      	cmp	r6, #0
3418984a:	60a6      	str	r6, [r4, #8]
3418984c:	db05      	blt.n	3418985a <_printf_i+0x112>
3418984e:	6821      	ldr	r1, [r4, #0]
34189850:	432e      	orrs	r6, r5
34189852:	f021 0104 	bic.w	r1, r1, #4
34189856:	6021      	str	r1, [r4, #0]
34189858:	d050      	beq.n	341898fc <_printf_i+0x1b4>
3418985a:	4616      	mov	r6, r2
3418985c:	fbb5 f1f3 	udiv	r1, r5, r3
34189860:	fb03 5c11 	mls	ip, r3, r1, r5
34189864:	f810 c00c 	ldrb.w	ip, [r0, ip]
34189868:	f806 cd01 	strb.w	ip, [r6, #-1]!
3418986c:	46ac      	mov	ip, r5
3418986e:	460d      	mov	r5, r1
34189870:	4563      	cmp	r3, ip
34189872:	d9f3      	bls.n	3418985c <_printf_i+0x114>
34189874:	2b08      	cmp	r3, #8
34189876:	d10b      	bne.n	34189890 <_printf_i+0x148>
34189878:	6823      	ldr	r3, [r4, #0]
3418987a:	07db      	lsls	r3, r3, #31
3418987c:	d508      	bpl.n	34189890 <_printf_i+0x148>
3418987e:	6923      	ldr	r3, [r4, #16]
34189880:	6861      	ldr	r1, [r4, #4]
34189882:	4299      	cmp	r1, r3
34189884:	bfde      	ittt	le
34189886:	2330      	movle	r3, #48	@ 0x30
34189888:	f806 3c01 	strble.w	r3, [r6, #-1]
3418988c:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
34189890:	1b92      	subs	r2, r2, r6
34189892:	6122      	str	r2, [r4, #16]
34189894:	4643      	mov	r3, r8
34189896:	aa03      	add	r2, sp, #12
34189898:	4621      	mov	r1, r4
3418989a:	4638      	mov	r0, r7
3418989c:	f8cd 9000 	str.w	r9, [sp]
341898a0:	f7ff fee0 	bl	34189664 <_printf_common>
341898a4:	3001      	adds	r0, #1
341898a6:	d14e      	bne.n	34189946 <_printf_i+0x1fe>
341898a8:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341898ac:	b005      	add	sp, #20
341898ae:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
341898b2:	6823      	ldr	r3, [r4, #0]
341898b4:	f043 0320 	orr.w	r3, r3, #32
341898b8:	6023      	str	r3, [r4, #0]
341898ba:	2578      	movs	r5, #120	@ 0x78
341898bc:	4834      	ldr	r0, [pc, #208]	@ (34189990 <_printf_i+0x248>)
341898be:	6823      	ldr	r3, [r4, #0]
341898c0:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
341898c4:	f013 0f80 	tst.w	r3, #128	@ 0x80
341898c8:	6831      	ldr	r1, [r6, #0]
341898ca:	f851 5b04 	ldr.w	r5, [r1], #4
341898ce:	d103      	bne.n	341898d8 <_printf_i+0x190>
341898d0:	f013 0f40 	tst.w	r3, #64	@ 0x40
341898d4:	bf18      	it	ne
341898d6:	b2ad      	uxthne	r5, r5
341898d8:	6031      	str	r1, [r6, #0]
341898da:	07d9      	lsls	r1, r3, #31
341898dc:	bf44      	itt	mi
341898de:	f043 0320 	orrmi.w	r3, r3, #32
341898e2:	6023      	strmi	r3, [r4, #0]
341898e4:	b11d      	cbz	r5, 341898ee <_printf_i+0x1a6>
341898e6:	2310      	movs	r3, #16
341898e8:	e7aa      	b.n	34189840 <_printf_i+0xf8>
341898ea:	4828      	ldr	r0, [pc, #160]	@ (3418998c <_printf_i+0x244>)
341898ec:	e7e7      	b.n	341898be <_printf_i+0x176>
341898ee:	6823      	ldr	r3, [r4, #0]
341898f0:	f023 0320 	bic.w	r3, r3, #32
341898f4:	6023      	str	r3, [r4, #0]
341898f6:	e7f6      	b.n	341898e6 <_printf_i+0x19e>
341898f8:	230a      	movs	r3, #10
341898fa:	e7a1      	b.n	34189840 <_printf_i+0xf8>
341898fc:	4616      	mov	r6, r2
341898fe:	e7b9      	b.n	34189874 <_printf_i+0x12c>
34189900:	6833      	ldr	r3, [r6, #0]
34189902:	6825      	ldr	r5, [r4, #0]
34189904:	1d18      	adds	r0, r3, #4
34189906:	6961      	ldr	r1, [r4, #20]
34189908:	6030      	str	r0, [r6, #0]
3418990a:	062e      	lsls	r6, r5, #24
3418990c:	681b      	ldr	r3, [r3, #0]
3418990e:	d501      	bpl.n	34189914 <_printf_i+0x1cc>
34189910:	6019      	str	r1, [r3, #0]
34189912:	e002      	b.n	3418991a <_printf_i+0x1d2>
34189914:	0668      	lsls	r0, r5, #25
34189916:	d5fb      	bpl.n	34189910 <_printf_i+0x1c8>
34189918:	8019      	strh	r1, [r3, #0]
3418991a:	2300      	movs	r3, #0
3418991c:	4616      	mov	r6, r2
3418991e:	6123      	str	r3, [r4, #16]
34189920:	e7b8      	b.n	34189894 <_printf_i+0x14c>
34189922:	6833      	ldr	r3, [r6, #0]
34189924:	2100      	movs	r1, #0
34189926:	1d1a      	adds	r2, r3, #4
34189928:	6032      	str	r2, [r6, #0]
3418992a:	681e      	ldr	r6, [r3, #0]
3418992c:	6862      	ldr	r2, [r4, #4]
3418992e:	4630      	mov	r0, r6
34189930:	f000 fab9 	bl	34189ea6 <memchr>
34189934:	b108      	cbz	r0, 3418993a <_printf_i+0x1f2>
34189936:	1b80      	subs	r0, r0, r6
34189938:	6060      	str	r0, [r4, #4]
3418993a:	6863      	ldr	r3, [r4, #4]
3418993c:	6123      	str	r3, [r4, #16]
3418993e:	2300      	movs	r3, #0
34189940:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189944:	e7a6      	b.n	34189894 <_printf_i+0x14c>
34189946:	6923      	ldr	r3, [r4, #16]
34189948:	4632      	mov	r2, r6
3418994a:	4641      	mov	r1, r8
3418994c:	4638      	mov	r0, r7
3418994e:	47c8      	blx	r9
34189950:	3001      	adds	r0, #1
34189952:	d0a9      	beq.n	341898a8 <_printf_i+0x160>
34189954:	6823      	ldr	r3, [r4, #0]
34189956:	079b      	lsls	r3, r3, #30
34189958:	d413      	bmi.n	34189982 <_printf_i+0x23a>
3418995a:	68e0      	ldr	r0, [r4, #12]
3418995c:	9b03      	ldr	r3, [sp, #12]
3418995e:	4298      	cmp	r0, r3
34189960:	bfb8      	it	lt
34189962:	4618      	movlt	r0, r3
34189964:	e7a2      	b.n	341898ac <_printf_i+0x164>
34189966:	2301      	movs	r3, #1
34189968:	4632      	mov	r2, r6
3418996a:	4641      	mov	r1, r8
3418996c:	4638      	mov	r0, r7
3418996e:	47c8      	blx	r9
34189970:	3001      	adds	r0, #1
34189972:	d099      	beq.n	341898a8 <_printf_i+0x160>
34189974:	3501      	adds	r5, #1
34189976:	68e3      	ldr	r3, [r4, #12]
34189978:	9903      	ldr	r1, [sp, #12]
3418997a:	1a5b      	subs	r3, r3, r1
3418997c:	42ab      	cmp	r3, r5
3418997e:	dcf2      	bgt.n	34189966 <_printf_i+0x21e>
34189980:	e7eb      	b.n	3418995a <_printf_i+0x212>
34189982:	2500      	movs	r5, #0
34189984:	f104 0619 	add.w	r6, r4, #25
34189988:	e7f5      	b.n	34189976 <_printf_i+0x22e>
3418998a:	bf00      	nop
3418998c:	3418bcb2 	.word	0x3418bcb2
34189990:	3418bcc3 	.word	0x3418bcc3

34189994 <std>:
34189994:	2300      	movs	r3, #0
34189996:	b510      	push	{r4, lr}
34189998:	4604      	mov	r4, r0
3418999a:	6083      	str	r3, [r0, #8]
3418999c:	8181      	strh	r1, [r0, #12]
3418999e:	4619      	mov	r1, r3
341899a0:	6643      	str	r3, [r0, #100]	@ 0x64
341899a2:	81c2      	strh	r2, [r0, #14]
341899a4:	2208      	movs	r2, #8
341899a6:	6183      	str	r3, [r0, #24]
341899a8:	e9c0 3300 	strd	r3, r3, [r0]
341899ac:	e9c0 3304 	strd	r3, r3, [r0, #16]
341899b0:	305c      	adds	r0, #92	@ 0x5c
341899b2:	f000 f9f9 	bl	34189da8 <memset>
341899b6:	4b0d      	ldr	r3, [pc, #52]	@ (341899ec <std+0x58>)
341899b8:	6224      	str	r4, [r4, #32]
341899ba:	6263      	str	r3, [r4, #36]	@ 0x24
341899bc:	4b0c      	ldr	r3, [pc, #48]	@ (341899f0 <std+0x5c>)
341899be:	62a3      	str	r3, [r4, #40]	@ 0x28
341899c0:	4b0c      	ldr	r3, [pc, #48]	@ (341899f4 <std+0x60>)
341899c2:	62e3      	str	r3, [r4, #44]	@ 0x2c
341899c4:	4b0c      	ldr	r3, [pc, #48]	@ (341899f8 <std+0x64>)
341899c6:	6323      	str	r3, [r4, #48]	@ 0x30
341899c8:	4b0c      	ldr	r3, [pc, #48]	@ (341899fc <std+0x68>)
341899ca:	429c      	cmp	r4, r3
341899cc:	d006      	beq.n	341899dc <std+0x48>
341899ce:	f103 0268 	add.w	r2, r3, #104	@ 0x68
341899d2:	4294      	cmp	r4, r2
341899d4:	d002      	beq.n	341899dc <std+0x48>
341899d6:	33d0      	adds	r3, #208	@ 0xd0
341899d8:	429c      	cmp	r4, r3
341899da:	d105      	bne.n	341899e8 <std+0x54>
341899dc:	f104 0058 	add.w	r0, r4, #88	@ 0x58
341899e0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341899e4:	f000 ba5c 	b.w	34189ea0 <__retarget_lock_init_recursive>
341899e8:	bd10      	pop	{r4, pc}
341899ea:	bf00      	nop
341899ec:	34189bfd 	.word	0x34189bfd
341899f0:	34189c1f 	.word	0x34189c1f
341899f4:	34189c57 	.word	0x34189c57
341899f8:	34189c7d 	.word	0x34189c7d
341899fc:	341c7e28 	.word	0x341c7e28

34189a00 <stdio_exit_handler>:
34189a00:	4a02      	ldr	r2, [pc, #8]	@ (34189a0c <stdio_exit_handler+0xc>)
34189a02:	4903      	ldr	r1, [pc, #12]	@ (34189a10 <stdio_exit_handler+0x10>)
34189a04:	4803      	ldr	r0, [pc, #12]	@ (34189a14 <stdio_exit_handler+0x14>)
34189a06:	f000 b86b 	b.w	34189ae0 <_fwalk_sglue>
34189a0a:	bf00      	nop
34189a0c:	341c0a04 	.word	0x341c0a04
34189a10:	3418b721 	.word	0x3418b721
34189a14:	341c0a14 	.word	0x341c0a14

34189a18 <cleanup_stdio>:
34189a18:	6841      	ldr	r1, [r0, #4]
34189a1a:	4b0c      	ldr	r3, [pc, #48]	@ (34189a4c <cleanup_stdio+0x34>)
34189a1c:	4299      	cmp	r1, r3
34189a1e:	b510      	push	{r4, lr}
34189a20:	4604      	mov	r4, r0
34189a22:	d001      	beq.n	34189a28 <cleanup_stdio+0x10>
34189a24:	f001 fe7c 	bl	3418b720 <_fflush_r>
34189a28:	68a1      	ldr	r1, [r4, #8]
34189a2a:	4b09      	ldr	r3, [pc, #36]	@ (34189a50 <cleanup_stdio+0x38>)
34189a2c:	4299      	cmp	r1, r3
34189a2e:	d002      	beq.n	34189a36 <cleanup_stdio+0x1e>
34189a30:	4620      	mov	r0, r4
34189a32:	f001 fe75 	bl	3418b720 <_fflush_r>
34189a36:	68e1      	ldr	r1, [r4, #12]
34189a38:	4b06      	ldr	r3, [pc, #24]	@ (34189a54 <cleanup_stdio+0x3c>)
34189a3a:	4299      	cmp	r1, r3
34189a3c:	d004      	beq.n	34189a48 <cleanup_stdio+0x30>
34189a3e:	4620      	mov	r0, r4
34189a40:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189a44:	f001 be6c 	b.w	3418b720 <_fflush_r>
34189a48:	bd10      	pop	{r4, pc}
34189a4a:	bf00      	nop
34189a4c:	341c7e28 	.word	0x341c7e28
34189a50:	341c7e90 	.word	0x341c7e90
34189a54:	341c7ef8 	.word	0x341c7ef8

34189a58 <global_stdio_init.part.0>:
34189a58:	4b0c      	ldr	r3, [pc, #48]	@ (34189a8c <global_stdio_init.part.0+0x34>)
34189a5a:	2104      	movs	r1, #4
34189a5c:	4a0c      	ldr	r2, [pc, #48]	@ (34189a90 <global_stdio_init.part.0+0x38>)
34189a5e:	480d      	ldr	r0, [pc, #52]	@ (34189a94 <global_stdio_init.part.0+0x3c>)
34189a60:	b510      	push	{r4, lr}
34189a62:	601a      	str	r2, [r3, #0]
34189a64:	2200      	movs	r2, #0
34189a66:	f7ff ff95 	bl	34189994 <std>
34189a6a:	4b0a      	ldr	r3, [pc, #40]	@ (34189a94 <global_stdio_init.part.0+0x3c>)
34189a6c:	2201      	movs	r2, #1
34189a6e:	2109      	movs	r1, #9
34189a70:	461c      	mov	r4, r3
34189a72:	f103 0068 	add.w	r0, r3, #104	@ 0x68
34189a76:	f7ff ff8d 	bl	34189994 <std>
34189a7a:	2202      	movs	r2, #2
34189a7c:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
34189a80:	2112      	movs	r1, #18
34189a82:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189a86:	f7ff bf85 	b.w	34189994 <std>
34189a8a:	bf00      	nop
34189a8c:	341c7f60 	.word	0x341c7f60
34189a90:	34189a01 	.word	0x34189a01
34189a94:	341c7e28 	.word	0x341c7e28

34189a98 <__sfp_lock_acquire>:
34189a98:	4801      	ldr	r0, [pc, #4]	@ (34189aa0 <__sfp_lock_acquire+0x8>)
34189a9a:	f000 ba02 	b.w	34189ea2 <__retarget_lock_acquire_recursive>
34189a9e:	bf00      	nop
34189aa0:	341c7f69 	.word	0x341c7f69

34189aa4 <__sfp_lock_release>:
34189aa4:	4801      	ldr	r0, [pc, #4]	@ (34189aac <__sfp_lock_release+0x8>)
34189aa6:	f000 b9fd 	b.w	34189ea4 <__retarget_lock_release_recursive>
34189aaa:	bf00      	nop
34189aac:	341c7f69 	.word	0x341c7f69

34189ab0 <__sinit>:
34189ab0:	b510      	push	{r4, lr}
34189ab2:	4604      	mov	r4, r0
34189ab4:	f7ff fff0 	bl	34189a98 <__sfp_lock_acquire>
34189ab8:	6a23      	ldr	r3, [r4, #32]
34189aba:	b11b      	cbz	r3, 34189ac4 <__sinit+0x14>
34189abc:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189ac0:	f7ff bff0 	b.w	34189aa4 <__sfp_lock_release>
34189ac4:	4b04      	ldr	r3, [pc, #16]	@ (34189ad8 <__sinit+0x28>)
34189ac6:	6223      	str	r3, [r4, #32]
34189ac8:	4b04      	ldr	r3, [pc, #16]	@ (34189adc <__sinit+0x2c>)
34189aca:	681b      	ldr	r3, [r3, #0]
34189acc:	2b00      	cmp	r3, #0
34189ace:	d1f5      	bne.n	34189abc <__sinit+0xc>
34189ad0:	f7ff ffc2 	bl	34189a58 <global_stdio_init.part.0>
34189ad4:	e7f2      	b.n	34189abc <__sinit+0xc>
34189ad6:	bf00      	nop
34189ad8:	34189a19 	.word	0x34189a19
34189adc:	341c7f60 	.word	0x341c7f60

34189ae0 <_fwalk_sglue>:
34189ae0:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34189ae4:	4607      	mov	r7, r0
34189ae6:	4688      	mov	r8, r1
34189ae8:	4614      	mov	r4, r2
34189aea:	2600      	movs	r6, #0
34189aec:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
34189af0:	f1b9 0901 	subs.w	r9, r9, #1
34189af4:	d505      	bpl.n	34189b02 <_fwalk_sglue+0x22>
34189af6:	6824      	ldr	r4, [r4, #0]
34189af8:	2c00      	cmp	r4, #0
34189afa:	d1f7      	bne.n	34189aec <_fwalk_sglue+0xc>
34189afc:	4630      	mov	r0, r6
34189afe:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34189b02:	89ab      	ldrh	r3, [r5, #12]
34189b04:	2b01      	cmp	r3, #1
34189b06:	d907      	bls.n	34189b18 <_fwalk_sglue+0x38>
34189b08:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
34189b0c:	3301      	adds	r3, #1
34189b0e:	d003      	beq.n	34189b18 <_fwalk_sglue+0x38>
34189b10:	4629      	mov	r1, r5
34189b12:	4638      	mov	r0, r7
34189b14:	47c0      	blx	r8
34189b16:	4306      	orrs	r6, r0
34189b18:	3568      	adds	r5, #104	@ 0x68
34189b1a:	e7e9      	b.n	34189af0 <_fwalk_sglue+0x10>

34189b1c <iprintf>:
34189b1c:	b40f      	push	{r0, r1, r2, r3}
34189b1e:	b507      	push	{r0, r1, r2, lr}
34189b20:	4906      	ldr	r1, [pc, #24]	@ (34189b3c <iprintf+0x20>)
34189b22:	ab04      	add	r3, sp, #16
34189b24:	6808      	ldr	r0, [r1, #0]
34189b26:	f853 2b04 	ldr.w	r2, [r3], #4
34189b2a:	6881      	ldr	r1, [r0, #8]
34189b2c:	9301      	str	r3, [sp, #4]
34189b2e:	f001 fc63 	bl	3418b3f8 <_vfiprintf_r>
34189b32:	b003      	add	sp, #12
34189b34:	f85d eb04 	ldr.w	lr, [sp], #4
34189b38:	b004      	add	sp, #16
34189b3a:	4770      	bx	lr
34189b3c:	341c0a10 	.word	0x341c0a10

34189b40 <_puts_r>:
34189b40:	6a03      	ldr	r3, [r0, #32]
34189b42:	b570      	push	{r4, r5, r6, lr}
34189b44:	4605      	mov	r5, r0
34189b46:	460e      	mov	r6, r1
34189b48:	6884      	ldr	r4, [r0, #8]
34189b4a:	b90b      	cbnz	r3, 34189b50 <_puts_r+0x10>
34189b4c:	f7ff ffb0 	bl	34189ab0 <__sinit>
34189b50:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189b52:	07db      	lsls	r3, r3, #31
34189b54:	d405      	bmi.n	34189b62 <_puts_r+0x22>
34189b56:	89a3      	ldrh	r3, [r4, #12]
34189b58:	0598      	lsls	r0, r3, #22
34189b5a:	d402      	bmi.n	34189b62 <_puts_r+0x22>
34189b5c:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189b5e:	f000 f9a0 	bl	34189ea2 <__retarget_lock_acquire_recursive>
34189b62:	89a3      	ldrh	r3, [r4, #12]
34189b64:	0719      	lsls	r1, r3, #28
34189b66:	d502      	bpl.n	34189b6e <_puts_r+0x2e>
34189b68:	6923      	ldr	r3, [r4, #16]
34189b6a:	2b00      	cmp	r3, #0
34189b6c:	d135      	bne.n	34189bda <_puts_r+0x9a>
34189b6e:	4621      	mov	r1, r4
34189b70:	4628      	mov	r0, r5
34189b72:	f000 f8c5 	bl	34189d00 <__swsetup_r>
34189b76:	b380      	cbz	r0, 34189bda <_puts_r+0x9a>
34189b78:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
34189b7c:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189b7e:	07da      	lsls	r2, r3, #31
34189b80:	d405      	bmi.n	34189b8e <_puts_r+0x4e>
34189b82:	89a3      	ldrh	r3, [r4, #12]
34189b84:	059b      	lsls	r3, r3, #22
34189b86:	d402      	bmi.n	34189b8e <_puts_r+0x4e>
34189b88:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189b8a:	f000 f98b 	bl	34189ea4 <__retarget_lock_release_recursive>
34189b8e:	4628      	mov	r0, r5
34189b90:	bd70      	pop	{r4, r5, r6, pc}
34189b92:	2b00      	cmp	r3, #0
34189b94:	da04      	bge.n	34189ba0 <_puts_r+0x60>
34189b96:	69a2      	ldr	r2, [r4, #24]
34189b98:	4293      	cmp	r3, r2
34189b9a:	db17      	blt.n	34189bcc <_puts_r+0x8c>
34189b9c:	290a      	cmp	r1, #10
34189b9e:	d015      	beq.n	34189bcc <_puts_r+0x8c>
34189ba0:	6823      	ldr	r3, [r4, #0]
34189ba2:	1c5a      	adds	r2, r3, #1
34189ba4:	6022      	str	r2, [r4, #0]
34189ba6:	7019      	strb	r1, [r3, #0]
34189ba8:	68a3      	ldr	r3, [r4, #8]
34189baa:	f816 1f01 	ldrb.w	r1, [r6, #1]!
34189bae:	3b01      	subs	r3, #1
34189bb0:	60a3      	str	r3, [r4, #8]
34189bb2:	2900      	cmp	r1, #0
34189bb4:	d1ed      	bne.n	34189b92 <_puts_r+0x52>
34189bb6:	2b00      	cmp	r3, #0
34189bb8:	da11      	bge.n	34189bde <_puts_r+0x9e>
34189bba:	4622      	mov	r2, r4
34189bbc:	210a      	movs	r1, #10
34189bbe:	4628      	mov	r0, r5
34189bc0:	f000 f860 	bl	34189c84 <__swbuf_r>
34189bc4:	3001      	adds	r0, #1
34189bc6:	d0d7      	beq.n	34189b78 <_puts_r+0x38>
34189bc8:	250a      	movs	r5, #10
34189bca:	e7d7      	b.n	34189b7c <_puts_r+0x3c>
34189bcc:	4622      	mov	r2, r4
34189bce:	4628      	mov	r0, r5
34189bd0:	f000 f858 	bl	34189c84 <__swbuf_r>
34189bd4:	3001      	adds	r0, #1
34189bd6:	d1e7      	bne.n	34189ba8 <_puts_r+0x68>
34189bd8:	e7ce      	b.n	34189b78 <_puts_r+0x38>
34189bda:	3e01      	subs	r6, #1
34189bdc:	e7e4      	b.n	34189ba8 <_puts_r+0x68>
34189bde:	6823      	ldr	r3, [r4, #0]
34189be0:	1c5a      	adds	r2, r3, #1
34189be2:	6022      	str	r2, [r4, #0]
34189be4:	220a      	movs	r2, #10
34189be6:	701a      	strb	r2, [r3, #0]
34189be8:	e7ee      	b.n	34189bc8 <_puts_r+0x88>
	...

34189bec <puts>:
34189bec:	4b02      	ldr	r3, [pc, #8]	@ (34189bf8 <puts+0xc>)
34189bee:	4601      	mov	r1, r0
34189bf0:	6818      	ldr	r0, [r3, #0]
34189bf2:	f7ff bfa5 	b.w	34189b40 <_puts_r>
34189bf6:	bf00      	nop
34189bf8:	341c0a10 	.word	0x341c0a10

34189bfc <__sread>:
34189bfc:	b510      	push	{r4, lr}
34189bfe:	460c      	mov	r4, r1
34189c00:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189c04:	f000 f8fe 	bl	34189e04 <_read_r>
34189c08:	2800      	cmp	r0, #0
34189c0a:	bfab      	itete	ge
34189c0c:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
34189c0e:	89a3      	ldrhlt	r3, [r4, #12]
34189c10:	181b      	addge	r3, r3, r0
34189c12:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
34189c16:	bfac      	ite	ge
34189c18:	6563      	strge	r3, [r4, #84]	@ 0x54
34189c1a:	81a3      	strhlt	r3, [r4, #12]
34189c1c:	bd10      	pop	{r4, pc}

34189c1e <__swrite>:
34189c1e:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34189c22:	461f      	mov	r7, r3
34189c24:	898b      	ldrh	r3, [r1, #12]
34189c26:	4605      	mov	r5, r0
34189c28:	460c      	mov	r4, r1
34189c2a:	05db      	lsls	r3, r3, #23
34189c2c:	4616      	mov	r6, r2
34189c2e:	d505      	bpl.n	34189c3c <__swrite+0x1e>
34189c30:	2302      	movs	r3, #2
34189c32:	2200      	movs	r2, #0
34189c34:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189c38:	f000 f8d2 	bl	34189de0 <_lseek_r>
34189c3c:	89a3      	ldrh	r3, [r4, #12]
34189c3e:	4632      	mov	r2, r6
34189c40:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
34189c44:	4628      	mov	r0, r5
34189c46:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
34189c4a:	81a3      	strh	r3, [r4, #12]
34189c4c:	463b      	mov	r3, r7
34189c4e:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
34189c52:	f000 b8e9 	b.w	34189e28 <_write_r>

34189c56 <__sseek>:
34189c56:	b510      	push	{r4, lr}
34189c58:	460c      	mov	r4, r1
34189c5a:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189c5e:	f000 f8bf 	bl	34189de0 <_lseek_r>
34189c62:	1c42      	adds	r2, r0, #1
34189c64:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189c68:	bf15      	itete	ne
34189c6a:	6560      	strne	r0, [r4, #84]	@ 0x54
34189c6c:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
34189c70:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
34189c74:	81a3      	strheq	r3, [r4, #12]
34189c76:	bf18      	it	ne
34189c78:	81a3      	strhne	r3, [r4, #12]
34189c7a:	bd10      	pop	{r4, pc}

34189c7c <__sclose>:
34189c7c:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189c80:	f000 b89e 	b.w	34189dc0 <_close_r>

34189c84 <__swbuf_r>:
34189c84:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
34189c86:	460e      	mov	r6, r1
34189c88:	4614      	mov	r4, r2
34189c8a:	4605      	mov	r5, r0
34189c8c:	b118      	cbz	r0, 34189c96 <__swbuf_r+0x12>
34189c8e:	6a03      	ldr	r3, [r0, #32]
34189c90:	b90b      	cbnz	r3, 34189c96 <__swbuf_r+0x12>
34189c92:	f7ff ff0d 	bl	34189ab0 <__sinit>
34189c96:	69a3      	ldr	r3, [r4, #24]
34189c98:	60a3      	str	r3, [r4, #8]
34189c9a:	89a3      	ldrh	r3, [r4, #12]
34189c9c:	071a      	lsls	r2, r3, #28
34189c9e:	d501      	bpl.n	34189ca4 <__swbuf_r+0x20>
34189ca0:	6923      	ldr	r3, [r4, #16]
34189ca2:	b943      	cbnz	r3, 34189cb6 <__swbuf_r+0x32>
34189ca4:	4621      	mov	r1, r4
34189ca6:	4628      	mov	r0, r5
34189ca8:	f000 f82a 	bl	34189d00 <__swsetup_r>
34189cac:	b118      	cbz	r0, 34189cb6 <__swbuf_r+0x32>
34189cae:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
34189cb2:	4638      	mov	r0, r7
34189cb4:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
34189cb6:	6823      	ldr	r3, [r4, #0]
34189cb8:	b2f6      	uxtb	r6, r6
34189cba:	6922      	ldr	r2, [r4, #16]
34189cbc:	4637      	mov	r7, r6
34189cbe:	1a98      	subs	r0, r3, r2
34189cc0:	6963      	ldr	r3, [r4, #20]
34189cc2:	4283      	cmp	r3, r0
34189cc4:	dc05      	bgt.n	34189cd2 <__swbuf_r+0x4e>
34189cc6:	4621      	mov	r1, r4
34189cc8:	4628      	mov	r0, r5
34189cca:	f001 fd29 	bl	3418b720 <_fflush_r>
34189cce:	2800      	cmp	r0, #0
34189cd0:	d1ed      	bne.n	34189cae <__swbuf_r+0x2a>
34189cd2:	68a3      	ldr	r3, [r4, #8]
34189cd4:	3b01      	subs	r3, #1
34189cd6:	60a3      	str	r3, [r4, #8]
34189cd8:	6823      	ldr	r3, [r4, #0]
34189cda:	1c5a      	adds	r2, r3, #1
34189cdc:	6022      	str	r2, [r4, #0]
34189cde:	701e      	strb	r6, [r3, #0]
34189ce0:	1c43      	adds	r3, r0, #1
34189ce2:	6962      	ldr	r2, [r4, #20]
34189ce4:	429a      	cmp	r2, r3
34189ce6:	d004      	beq.n	34189cf2 <__swbuf_r+0x6e>
34189ce8:	89a3      	ldrh	r3, [r4, #12]
34189cea:	07db      	lsls	r3, r3, #31
34189cec:	d5e1      	bpl.n	34189cb2 <__swbuf_r+0x2e>
34189cee:	2e0a      	cmp	r6, #10
34189cf0:	d1df      	bne.n	34189cb2 <__swbuf_r+0x2e>
34189cf2:	4621      	mov	r1, r4
34189cf4:	4628      	mov	r0, r5
34189cf6:	f001 fd13 	bl	3418b720 <_fflush_r>
34189cfa:	2800      	cmp	r0, #0
34189cfc:	d0d9      	beq.n	34189cb2 <__swbuf_r+0x2e>
34189cfe:	e7d6      	b.n	34189cae <__swbuf_r+0x2a>

34189d00 <__swsetup_r>:
34189d00:	b538      	push	{r3, r4, r5, lr}
34189d02:	4b28      	ldr	r3, [pc, #160]	@ (34189da4 <__swsetup_r+0xa4>)
34189d04:	4605      	mov	r5, r0
34189d06:	460c      	mov	r4, r1
34189d08:	6818      	ldr	r0, [r3, #0]
34189d0a:	b118      	cbz	r0, 34189d14 <__swsetup_r+0x14>
34189d0c:	6a03      	ldr	r3, [r0, #32]
34189d0e:	b90b      	cbnz	r3, 34189d14 <__swsetup_r+0x14>
34189d10:	f7ff fece 	bl	34189ab0 <__sinit>
34189d14:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189d18:	071a      	lsls	r2, r3, #28
34189d1a:	d421      	bmi.n	34189d60 <__swsetup_r+0x60>
34189d1c:	06d8      	lsls	r0, r3, #27
34189d1e:	d407      	bmi.n	34189d30 <__swsetup_r+0x30>
34189d20:	2209      	movs	r2, #9
34189d22:	602a      	str	r2, [r5, #0]
34189d24:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
34189d28:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189d2c:	81a3      	strh	r3, [r4, #12]
34189d2e:	e030      	b.n	34189d92 <__swsetup_r+0x92>
34189d30:	0759      	lsls	r1, r3, #29
34189d32:	d512      	bpl.n	34189d5a <__swsetup_r+0x5a>
34189d34:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34189d36:	b141      	cbz	r1, 34189d4a <__swsetup_r+0x4a>
34189d38:	f104 0344 	add.w	r3, r4, #68	@ 0x44
34189d3c:	4299      	cmp	r1, r3
34189d3e:	d002      	beq.n	34189d46 <__swsetup_r+0x46>
34189d40:	4628      	mov	r0, r5
34189d42:	f000 fea3 	bl	3418aa8c <_free_r>
34189d46:	2300      	movs	r3, #0
34189d48:	6363      	str	r3, [r4, #52]	@ 0x34
34189d4a:	2200      	movs	r2, #0
34189d4c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189d50:	6062      	str	r2, [r4, #4]
34189d52:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
34189d56:	6922      	ldr	r2, [r4, #16]
34189d58:	6022      	str	r2, [r4, #0]
34189d5a:	f043 0308 	orr.w	r3, r3, #8
34189d5e:	81a3      	strh	r3, [r4, #12]
34189d60:	6922      	ldr	r2, [r4, #16]
34189d62:	b93a      	cbnz	r2, 34189d74 <__swsetup_r+0x74>
34189d64:	059a      	lsls	r2, r3, #22
34189d66:	d501      	bpl.n	34189d6c <__swsetup_r+0x6c>
34189d68:	0618      	lsls	r0, r3, #24
34189d6a:	d503      	bpl.n	34189d74 <__swsetup_r+0x74>
34189d6c:	4621      	mov	r1, r4
34189d6e:	4628      	mov	r0, r5
34189d70:	f001 fd22 	bl	3418b7b8 <__smakebuf_r>
34189d74:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189d78:	f013 0201 	ands.w	r2, r3, #1
34189d7c:	d00a      	beq.n	34189d94 <__swsetup_r+0x94>
34189d7e:	2200      	movs	r2, #0
34189d80:	60a2      	str	r2, [r4, #8]
34189d82:	6962      	ldr	r2, [r4, #20]
34189d84:	4252      	negs	r2, r2
34189d86:	61a2      	str	r2, [r4, #24]
34189d88:	6922      	ldr	r2, [r4, #16]
34189d8a:	b942      	cbnz	r2, 34189d9e <__swsetup_r+0x9e>
34189d8c:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
34189d90:	d1c8      	bne.n	34189d24 <__swsetup_r+0x24>
34189d92:	bd38      	pop	{r3, r4, r5, pc}
34189d94:	0799      	lsls	r1, r3, #30
34189d96:	bf58      	it	pl
34189d98:	6962      	ldrpl	r2, [r4, #20]
34189d9a:	60a2      	str	r2, [r4, #8]
34189d9c:	e7f4      	b.n	34189d88 <__swsetup_r+0x88>
34189d9e:	2000      	movs	r0, #0
34189da0:	e7f7      	b.n	34189d92 <__swsetup_r+0x92>
34189da2:	bf00      	nop
34189da4:	341c0a10 	.word	0x341c0a10

34189da8 <memset>:
34189da8:	4402      	add	r2, r0
34189daa:	4603      	mov	r3, r0
34189dac:	4293      	cmp	r3, r2
34189dae:	d100      	bne.n	34189db2 <memset+0xa>
34189db0:	4770      	bx	lr
34189db2:	f803 1b01 	strb.w	r1, [r3], #1
34189db6:	e7f9      	b.n	34189dac <memset+0x4>

34189db8 <_localeconv_r>:
34189db8:	4800      	ldr	r0, [pc, #0]	@ (34189dbc <_localeconv_r+0x4>)
34189dba:	4770      	bx	lr
34189dbc:	341c0b50 	.word	0x341c0b50

34189dc0 <_close_r>:
34189dc0:	b538      	push	{r3, r4, r5, lr}
34189dc2:	2300      	movs	r3, #0
34189dc4:	4d05      	ldr	r5, [pc, #20]	@ (34189ddc <_close_r+0x1c>)
34189dc6:	4604      	mov	r4, r0
34189dc8:	4608      	mov	r0, r1
34189dca:	602b      	str	r3, [r5, #0]
34189dcc:	f7fe f99a 	bl	34188104 <_close>
34189dd0:	1c43      	adds	r3, r0, #1
34189dd2:	d102      	bne.n	34189dda <_close_r+0x1a>
34189dd4:	682b      	ldr	r3, [r5, #0]
34189dd6:	b103      	cbz	r3, 34189dda <_close_r+0x1a>
34189dd8:	6023      	str	r3, [r4, #0]
34189dda:	bd38      	pop	{r3, r4, r5, pc}
34189ddc:	341c7f64 	.word	0x341c7f64

34189de0 <_lseek_r>:
34189de0:	b538      	push	{r3, r4, r5, lr}
34189de2:	4604      	mov	r4, r0
34189de4:	4d06      	ldr	r5, [pc, #24]	@ (34189e00 <_lseek_r+0x20>)
34189de6:	4608      	mov	r0, r1
34189de8:	4611      	mov	r1, r2
34189dea:	2200      	movs	r2, #0
34189dec:	602a      	str	r2, [r5, #0]
34189dee:	461a      	mov	r2, r3
34189df0:	f7fe f994 	bl	3418811c <_lseek>
34189df4:	1c43      	adds	r3, r0, #1
34189df6:	d102      	bne.n	34189dfe <_lseek_r+0x1e>
34189df8:	682b      	ldr	r3, [r5, #0]
34189dfa:	b103      	cbz	r3, 34189dfe <_lseek_r+0x1e>
34189dfc:	6023      	str	r3, [r4, #0]
34189dfe:	bd38      	pop	{r3, r4, r5, pc}
34189e00:	341c7f64 	.word	0x341c7f64

34189e04 <_read_r>:
34189e04:	b538      	push	{r3, r4, r5, lr}
34189e06:	4604      	mov	r4, r0
34189e08:	4d06      	ldr	r5, [pc, #24]	@ (34189e24 <_read_r+0x20>)
34189e0a:	4608      	mov	r0, r1
34189e0c:	4611      	mov	r1, r2
34189e0e:	2200      	movs	r2, #0
34189e10:	602a      	str	r2, [r5, #0]
34189e12:	461a      	mov	r2, r3
34189e14:	f7fe f95a 	bl	341880cc <_read>
34189e18:	1c43      	adds	r3, r0, #1
34189e1a:	d102      	bne.n	34189e22 <_read_r+0x1e>
34189e1c:	682b      	ldr	r3, [r5, #0]
34189e1e:	b103      	cbz	r3, 34189e22 <_read_r+0x1e>
34189e20:	6023      	str	r3, [r4, #0]
34189e22:	bd38      	pop	{r3, r4, r5, pc}
34189e24:	341c7f64 	.word	0x341c7f64

34189e28 <_write_r>:
34189e28:	b538      	push	{r3, r4, r5, lr}
34189e2a:	4604      	mov	r4, r0
34189e2c:	4d06      	ldr	r5, [pc, #24]	@ (34189e48 <_write_r+0x20>)
34189e2e:	4608      	mov	r0, r1
34189e30:	4611      	mov	r1, r2
34189e32:	2200      	movs	r2, #0
34189e34:	602a      	str	r2, [r5, #0]
34189e36:	461a      	mov	r2, r3
34189e38:	f7fe f956 	bl	341880e8 <_write>
34189e3c:	1c43      	adds	r3, r0, #1
34189e3e:	d102      	bne.n	34189e46 <_write_r+0x1e>
34189e40:	682b      	ldr	r3, [r5, #0]
34189e42:	b103      	cbz	r3, 34189e46 <_write_r+0x1e>
34189e44:	6023      	str	r3, [r4, #0]
34189e46:	bd38      	pop	{r3, r4, r5, pc}
34189e48:	341c7f64 	.word	0x341c7f64

34189e4c <__errno>:
34189e4c:	4b01      	ldr	r3, [pc, #4]	@ (34189e54 <__errno+0x8>)
34189e4e:	6818      	ldr	r0, [r3, #0]
34189e50:	4770      	bx	lr
34189e52:	bf00      	nop
34189e54:	341c0a10 	.word	0x341c0a10

34189e58 <__libc_init_array>:
34189e58:	b570      	push	{r4, r5, r6, lr}
34189e5a:	4b0d      	ldr	r3, [pc, #52]	@ (34189e90 <__libc_init_array+0x38>)
34189e5c:	2600      	movs	r6, #0
34189e5e:	4d0d      	ldr	r5, [pc, #52]	@ (34189e94 <__libc_init_array+0x3c>)
34189e60:	1b5b      	subs	r3, r3, r5
34189e62:	109c      	asrs	r4, r3, #2
34189e64:	42a6      	cmp	r6, r4
34189e66:	d109      	bne.n	34189e7c <__libc_init_array+0x24>
34189e68:	4d0b      	ldr	r5, [pc, #44]	@ (34189e98 <__libc_init_array+0x40>)
34189e6a:	f001 fdc1 	bl	3418b9f0 <_init>
34189e6e:	4b0b      	ldr	r3, [pc, #44]	@ (34189e9c <__libc_init_array+0x44>)
34189e70:	2600      	movs	r6, #0
34189e72:	1b5b      	subs	r3, r3, r5
34189e74:	109c      	asrs	r4, r3, #2
34189e76:	42a6      	cmp	r6, r4
34189e78:	d105      	bne.n	34189e86 <__libc_init_array+0x2e>
34189e7a:	bd70      	pop	{r4, r5, r6, pc}
34189e7c:	f855 3b04 	ldr.w	r3, [r5], #4
34189e80:	3601      	adds	r6, #1
34189e82:	4798      	blx	r3
34189e84:	e7ee      	b.n	34189e64 <__libc_init_array+0xc>
34189e86:	f855 3b04 	ldr.w	r3, [r5], #4
34189e8a:	3601      	adds	r6, #1
34189e8c:	4798      	blx	r3
34189e8e:	e7f2      	b.n	34189e76 <__libc_init_array+0x1e>
34189e90:	3418c01c 	.word	0x3418c01c
34189e94:	3418c01c 	.word	0x3418c01c
34189e98:	3418c01c 	.word	0x3418c01c
34189e9c:	3418c020 	.word	0x3418c020

34189ea0 <__retarget_lock_init_recursive>:
34189ea0:	4770      	bx	lr

34189ea2 <__retarget_lock_acquire_recursive>:
34189ea2:	4770      	bx	lr

34189ea4 <__retarget_lock_release_recursive>:
34189ea4:	4770      	bx	lr

34189ea6 <memchr>:
34189ea6:	b2c9      	uxtb	r1, r1
34189ea8:	4603      	mov	r3, r0
34189eaa:	4402      	add	r2, r0
34189eac:	b510      	push	{r4, lr}
34189eae:	4293      	cmp	r3, r2
34189eb0:	4618      	mov	r0, r3
34189eb2:	d101      	bne.n	34189eb8 <memchr+0x12>
34189eb4:	2000      	movs	r0, #0
34189eb6:	e003      	b.n	34189ec0 <memchr+0x1a>
34189eb8:	7804      	ldrb	r4, [r0, #0]
34189eba:	3301      	adds	r3, #1
34189ebc:	428c      	cmp	r4, r1
34189ebe:	d1f6      	bne.n	34189eae <memchr+0x8>
34189ec0:	bd10      	pop	{r4, pc}

34189ec2 <memcpy>:
34189ec2:	440a      	add	r2, r1
34189ec4:	1e43      	subs	r3, r0, #1
34189ec6:	4291      	cmp	r1, r2
34189ec8:	d100      	bne.n	34189ecc <memcpy+0xa>
34189eca:	4770      	bx	lr
34189ecc:	b510      	push	{r4, lr}
34189ece:	f811 4b01 	ldrb.w	r4, [r1], #1
34189ed2:	4291      	cmp	r1, r2
34189ed4:	f803 4f01 	strb.w	r4, [r3, #1]!
34189ed8:	d1f9      	bne.n	34189ece <memcpy+0xc>
34189eda:	bd10      	pop	{r4, pc}

34189edc <quorem>:
34189edc:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189ee0:	6903      	ldr	r3, [r0, #16]
34189ee2:	4607      	mov	r7, r0
34189ee4:	690c      	ldr	r4, [r1, #16]
34189ee6:	42a3      	cmp	r3, r4
34189ee8:	f2c0 8083 	blt.w	34189ff2 <quorem+0x116>
34189eec:	3c01      	subs	r4, #1
34189eee:	f100 0514 	add.w	r5, r0, #20
34189ef2:	f101 0814 	add.w	r8, r1, #20
34189ef6:	00a3      	lsls	r3, r4, #2
34189ef8:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
34189efc:	eb08 0984 	add.w	r9, r8, r4, lsl #2
34189f00:	9300      	str	r3, [sp, #0]
34189f02:	eb05 0384 	add.w	r3, r5, r4, lsl #2
34189f06:	9301      	str	r3, [sp, #4]
34189f08:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
34189f0c:	3301      	adds	r3, #1
34189f0e:	429a      	cmp	r2, r3
34189f10:	fbb2 f6f3 	udiv	r6, r2, r3
34189f14:	d331      	bcc.n	34189f7a <quorem+0x9e>
34189f16:	f04f 0a00 	mov.w	sl, #0
34189f1a:	46c4      	mov	ip, r8
34189f1c:	46ae      	mov	lr, r5
34189f1e:	46d3      	mov	fp, sl
34189f20:	f85c 3b04 	ldr.w	r3, [ip], #4
34189f24:	b298      	uxth	r0, r3
34189f26:	45e1      	cmp	r9, ip
34189f28:	ea4f 4313 	mov.w	r3, r3, lsr #16
34189f2c:	fb06 a000 	mla	r0, r6, r0, sl
34189f30:	ea4f 4210 	mov.w	r2, r0, lsr #16
34189f34:	b280      	uxth	r0, r0
34189f36:	fb06 2303 	mla	r3, r6, r3, r2
34189f3a:	f8de 2000 	ldr.w	r2, [lr]
34189f3e:	b292      	uxth	r2, r2
34189f40:	ea4f 4a13 	mov.w	sl, r3, lsr #16
34189f44:	eba2 0200 	sub.w	r2, r2, r0
34189f48:	b29b      	uxth	r3, r3
34189f4a:	f8de 0000 	ldr.w	r0, [lr]
34189f4e:	445a      	add	r2, fp
34189f50:	ebc3 4322 	rsb	r3, r3, r2, asr #16
34189f54:	b292      	uxth	r2, r2
34189f56:	eb03 4310 	add.w	r3, r3, r0, lsr #16
34189f5a:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
34189f5e:	ea4f 4b23 	mov.w	fp, r3, asr #16
34189f62:	f84e 2b04 	str.w	r2, [lr], #4
34189f66:	d2db      	bcs.n	34189f20 <quorem+0x44>
34189f68:	9b00      	ldr	r3, [sp, #0]
34189f6a:	58eb      	ldr	r3, [r5, r3]
34189f6c:	b92b      	cbnz	r3, 34189f7a <quorem+0x9e>
34189f6e:	9b01      	ldr	r3, [sp, #4]
34189f70:	3b04      	subs	r3, #4
34189f72:	429d      	cmp	r5, r3
34189f74:	461a      	mov	r2, r3
34189f76:	d330      	bcc.n	34189fda <quorem+0xfe>
34189f78:	613c      	str	r4, [r7, #16]
34189f7a:	4638      	mov	r0, r7
34189f7c:	f001 f902 	bl	3418b184 <__mcmp>
34189f80:	2800      	cmp	r0, #0
34189f82:	db26      	blt.n	34189fd2 <quorem+0xf6>
34189f84:	4629      	mov	r1, r5
34189f86:	2000      	movs	r0, #0
34189f88:	f858 2b04 	ldr.w	r2, [r8], #4
34189f8c:	f8d1 c000 	ldr.w	ip, [r1]
34189f90:	fa1f fe82 	uxth.w	lr, r2
34189f94:	45c1      	cmp	r9, r8
34189f96:	fa1f f38c 	uxth.w	r3, ip
34189f9a:	ea4f 4212 	mov.w	r2, r2, lsr #16
34189f9e:	eba3 030e 	sub.w	r3, r3, lr
34189fa2:	4403      	add	r3, r0
34189fa4:	ebc2 4223 	rsb	r2, r2, r3, asr #16
34189fa8:	b29b      	uxth	r3, r3
34189faa:	eb02 421c 	add.w	r2, r2, ip, lsr #16
34189fae:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34189fb2:	ea4f 4022 	mov.w	r0, r2, asr #16
34189fb6:	f841 3b04 	str.w	r3, [r1], #4
34189fba:	d2e5      	bcs.n	34189f88 <quorem+0xac>
34189fbc:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
34189fc0:	eb05 0384 	add.w	r3, r5, r4, lsl #2
34189fc4:	b922      	cbnz	r2, 34189fd0 <quorem+0xf4>
34189fc6:	3b04      	subs	r3, #4
34189fc8:	429d      	cmp	r5, r3
34189fca:	461a      	mov	r2, r3
34189fcc:	d30b      	bcc.n	34189fe6 <quorem+0x10a>
34189fce:	613c      	str	r4, [r7, #16]
34189fd0:	3601      	adds	r6, #1
34189fd2:	4630      	mov	r0, r6
34189fd4:	b003      	add	sp, #12
34189fd6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189fda:	6812      	ldr	r2, [r2, #0]
34189fdc:	3b04      	subs	r3, #4
34189fde:	2a00      	cmp	r2, #0
34189fe0:	d1ca      	bne.n	34189f78 <quorem+0x9c>
34189fe2:	3c01      	subs	r4, #1
34189fe4:	e7c5      	b.n	34189f72 <quorem+0x96>
34189fe6:	6812      	ldr	r2, [r2, #0]
34189fe8:	3b04      	subs	r3, #4
34189fea:	2a00      	cmp	r2, #0
34189fec:	d1ef      	bne.n	34189fce <quorem+0xf2>
34189fee:	3c01      	subs	r4, #1
34189ff0:	e7ea      	b.n	34189fc8 <quorem+0xec>
34189ff2:	2000      	movs	r0, #0
34189ff4:	e7ee      	b.n	34189fd4 <quorem+0xf8>
	...

34189ff8 <_dtoa_r>:
34189ff8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189ffc:	ed2d 8b02 	vpush	{d8}
3418a000:	b091      	sub	sp, #68	@ 0x44
3418a002:	4681      	mov	r9, r0
3418a004:	9207      	str	r2, [sp, #28]
3418a006:	69c2      	ldr	r2, [r0, #28]
3418a008:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
3418a00a:	9105      	str	r1, [sp, #20]
3418a00c:	930d      	str	r3, [sp, #52]	@ 0x34
3418a00e:	ec55 4b10 	vmov	r4, r5, d0
3418a012:	ed8d 0b08 	vstr	d0, [sp, #32]
3418a016:	b982      	cbnz	r2, 3418a03a <_dtoa_r+0x42>
3418a018:	2010      	movs	r0, #16
3418a01a:	f000 fd81 	bl	3418ab20 <malloc>
3418a01e:	4602      	mov	r2, r0
3418a020:	f8c9 001c 	str.w	r0, [r9, #28]
3418a024:	b920      	cbnz	r0, 3418a030 <_dtoa_r+0x38>
3418a026:	4b9e      	ldr	r3, [pc, #632]	@ (3418a2a0 <_dtoa_r+0x2a8>)
3418a028:	21ef      	movs	r1, #239	@ 0xef
3418a02a:	489e      	ldr	r0, [pc, #632]	@ (3418a2a4 <_dtoa_r+0x2ac>)
3418a02c:	f001 fc30 	bl	3418b890 <__assert_func>
3418a030:	2300      	movs	r3, #0
3418a032:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418a036:	6003      	str	r3, [r0, #0]
3418a038:	60c3      	str	r3, [r0, #12]
3418a03a:	6811      	ldr	r1, [r2, #0]
3418a03c:	b159      	cbz	r1, 3418a056 <_dtoa_r+0x5e>
3418a03e:	6852      	ldr	r2, [r2, #4]
3418a040:	2301      	movs	r3, #1
3418a042:	4648      	mov	r0, r9
3418a044:	4093      	lsls	r3, r2
3418a046:	604a      	str	r2, [r1, #4]
3418a048:	608b      	str	r3, [r1, #8]
3418a04a:	f000 fe5d 	bl	3418ad08 <_Bfree>
3418a04e:	f8d9 301c 	ldr.w	r3, [r9, #28]
3418a052:	2200      	movs	r2, #0
3418a054:	601a      	str	r2, [r3, #0]
3418a056:	1e2f      	subs	r7, r5, #0
3418a058:	bfb7      	itett	lt
3418a05a:	2301      	movlt	r3, #1
3418a05c:	2300      	movge	r3, #0
3418a05e:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
3418a062:	6033      	strlt	r3, [r6, #0]
3418a064:	bfa8      	it	ge
3418a066:	6033      	strge	r3, [r6, #0]
3418a068:	4b8f      	ldr	r3, [pc, #572]	@ (3418a2a8 <_dtoa_r+0x2b0>)
3418a06a:	bfb8      	it	lt
3418a06c:	9709      	strlt	r7, [sp, #36]	@ 0x24
3418a06e:	43bb      	bics	r3, r7
3418a070:	d110      	bne.n	3418a094 <_dtoa_r+0x9c>
3418a072:	f3c7 0713 	ubfx	r7, r7, #0, #20
3418a076:	f242 730f 	movw	r3, #9999	@ 0x270f
3418a07a:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a07c:	4327      	orrs	r7, r4
3418a07e:	6013      	str	r3, [r2, #0]
3418a080:	f000 84d3 	beq.w	3418aa2a <_dtoa_r+0xa32>
3418a084:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a086:	4f89      	ldr	r7, [pc, #548]	@ (3418a2ac <_dtoa_r+0x2b4>)
3418a088:	2b00      	cmp	r3, #0
3418a08a:	f000 84d5 	beq.w	3418aa38 <_dtoa_r+0xa40>
3418a08e:	1cfb      	adds	r3, r7, #3
3418a090:	f000 bcd0 	b.w	3418aa34 <_dtoa_r+0xa3c>
3418a094:	ed9d 8b08 	vldr	d8, [sp, #32]
3418a098:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a09c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a0a0:	d10a      	bne.n	3418a0b8 <_dtoa_r+0xc0>
3418a0a2:	2301      	movs	r3, #1
3418a0a4:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a0a6:	6013      	str	r3, [r2, #0]
3418a0a8:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a0aa:	b113      	cbz	r3, 3418a0b2 <_dtoa_r+0xba>
3418a0ac:	4b80      	ldr	r3, [pc, #512]	@ (3418a2b0 <_dtoa_r+0x2b8>)
3418a0ae:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418a0b0:	6013      	str	r3, [r2, #0]
3418a0b2:	4f80      	ldr	r7, [pc, #512]	@ (3418a2b4 <_dtoa_r+0x2bc>)
3418a0b4:	f000 bcc0 	b.w	3418aa38 <_dtoa_r+0xa40>
3418a0b8:	aa0e      	add	r2, sp, #56	@ 0x38
3418a0ba:	eeb0 0b48 	vmov.f64	d0, d8
3418a0be:	a90f      	add	r1, sp, #60	@ 0x3c
3418a0c0:	4648      	mov	r0, r9
3418a0c2:	f001 f917 	bl	3418b2f4 <__d2b>
3418a0c6:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a0c8:	0d3b      	lsrs	r3, r7, #20
3418a0ca:	9001      	str	r0, [sp, #4]
3418a0cc:	d046      	beq.n	3418a15c <_dtoa_r+0x164>
3418a0ce:	ee18 1a90 	vmov	r1, s17
3418a0d2:	eeb0 7b48 	vmov.f64	d7, d8
3418a0d6:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
3418a0da:	2000      	movs	r0, #0
3418a0dc:	f3c1 0113 	ubfx	r1, r1, #0, #20
3418a0e0:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
3418a0e4:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
3418a0e8:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
3418a0ec:	ee07 1a90 	vmov	s15, r1
3418a0f0:	900b      	str	r0, [sp, #44]	@ 0x2c
3418a0f2:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a0f6:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 3418a288 <_dtoa_r+0x290>
3418a0fa:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 3418a290 <_dtoa_r+0x298>
3418a0fe:	eea7 6b05 	vfma.f64	d6, d7, d5
3418a102:	ee07 3a90 	vmov	s15, r3
3418a106:	eeb8 4be7 	vcvt.f64.s32	d4, s15
3418a10a:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 3418a298 <_dtoa_r+0x2a0>
3418a10e:	eeb0 7b46 	vmov.f64	d7, d6
3418a112:	eea4 7b05 	vfma.f64	d7, d4, d5
3418a116:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
3418a11a:	eefd 6bc7 	vcvt.s32.f64	s13, d7
3418a11e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a122:	ee16 8a90 	vmov	r8, s13
3418a126:	d508      	bpl.n	3418a13a <_dtoa_r+0x142>
3418a128:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a12c:	eeb4 6b47 	vcmp.f64	d6, d7
3418a130:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a134:	bf18      	it	ne
3418a136:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
3418a13a:	f1b8 0f16 	cmp.w	r8, #22
3418a13e:	d82d      	bhi.n	3418a19c <_dtoa_r+0x1a4>
3418a140:	495d      	ldr	r1, [pc, #372]	@ (3418a2b8 <_dtoa_r+0x2c0>)
3418a142:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
3418a146:	ed91 7b00 	vldr	d7, [r1]
3418a14a:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a14e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a152:	d501      	bpl.n	3418a158 <_dtoa_r+0x160>
3418a154:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
3418a158:	2100      	movs	r1, #0
3418a15a:	e020      	b.n	3418a19e <_dtoa_r+0x1a6>
3418a15c:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418a15e:	2001      	movs	r0, #1
3418a160:	4413      	add	r3, r2
3418a162:	f203 4132 	addw	r1, r3, #1074	@ 0x432
3418a166:	2920      	cmp	r1, #32
3418a168:	bfc9      	itett	gt
3418a16a:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
3418a16e:	f1c1 0120 	rsble	r1, r1, #32
3418a172:	408f      	lslgt	r7, r1
3418a174:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
3418a178:	bfd8      	it	le
3418a17a:	fa04 f101 	lslle.w	r1, r4, r1
3418a17e:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
3418a182:	bfc4      	itt	gt
3418a184:	fa24 f101 	lsrgt.w	r1, r4, r1
3418a188:	4339      	orrgt	r1, r7
3418a18a:	ee07 1a90 	vmov	s15, r1
3418a18e:	eeb8 7b67 	vcvt.f64.u32	d7, s15
3418a192:	ee17 1a90 	vmov	r1, s15
3418a196:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
3418a19a:	e7a5      	b.n	3418a0e8 <_dtoa_r+0xf0>
3418a19c:	2101      	movs	r1, #1
3418a19e:	1ad2      	subs	r2, r2, r3
3418a1a0:	910c      	str	r1, [sp, #48]	@ 0x30
3418a1a2:	1e53      	subs	r3, r2, #1
3418a1a4:	9304      	str	r3, [sp, #16]
3418a1a6:	bf49      	itett	mi
3418a1a8:	f1c2 0301 	rsbmi	r3, r2, #1
3418a1ac:	2300      	movpl	r3, #0
3418a1ae:	9302      	strmi	r3, [sp, #8]
3418a1b0:	2300      	movmi	r3, #0
3418a1b2:	bf54      	ite	pl
3418a1b4:	9302      	strpl	r3, [sp, #8]
3418a1b6:	9304      	strmi	r3, [sp, #16]
3418a1b8:	f1b8 0f00 	cmp.w	r8, #0
3418a1bc:	db16      	blt.n	3418a1ec <_dtoa_r+0x1f4>
3418a1be:	9b04      	ldr	r3, [sp, #16]
3418a1c0:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
3418a1c4:	4443      	add	r3, r8
3418a1c6:	9304      	str	r3, [sp, #16]
3418a1c8:	2300      	movs	r3, #0
3418a1ca:	9a05      	ldr	r2, [sp, #20]
3418a1cc:	2a09      	cmp	r2, #9
3418a1ce:	d843      	bhi.n	3418a258 <_dtoa_r+0x260>
3418a1d0:	2a05      	cmp	r2, #5
3418a1d2:	bfc5      	ittet	gt
3418a1d4:	3a04      	subgt	r2, #4
3418a1d6:	2400      	movgt	r4, #0
3418a1d8:	2401      	movle	r4, #1
3418a1da:	9205      	strgt	r2, [sp, #20]
3418a1dc:	9a05      	ldr	r2, [sp, #20]
3418a1de:	3a02      	subs	r2, #2
3418a1e0:	2a03      	cmp	r2, #3
3418a1e2:	d844      	bhi.n	3418a26e <_dtoa_r+0x276>
3418a1e4:	e8df f002 	tbb	[pc, r2]
3418a1e8:	0b173634 	.word	0x0b173634
3418a1ec:	9b02      	ldr	r3, [sp, #8]
3418a1ee:	2200      	movs	r2, #0
3418a1f0:	eba3 0308 	sub.w	r3, r3, r8
3418a1f4:	920a      	str	r2, [sp, #40]	@ 0x28
3418a1f6:	9302      	str	r3, [sp, #8]
3418a1f8:	f1c8 0300 	rsb	r3, r8, #0
3418a1fc:	e7e5      	b.n	3418a1ca <_dtoa_r+0x1d2>
3418a1fe:	2201      	movs	r2, #1
3418a200:	9206      	str	r2, [sp, #24]
3418a202:	9a07      	ldr	r2, [sp, #28]
3418a204:	eb08 0b02 	add.w	fp, r8, r2
3418a208:	f10b 0a01 	add.w	sl, fp, #1
3418a20c:	4652      	mov	r2, sl
3418a20e:	2a01      	cmp	r2, #1
3418a210:	bfb8      	it	lt
3418a212:	2201      	movlt	r2, #1
3418a214:	e006      	b.n	3418a224 <_dtoa_r+0x22c>
3418a216:	2201      	movs	r2, #1
3418a218:	9206      	str	r2, [sp, #24]
3418a21a:	9a07      	ldr	r2, [sp, #28]
3418a21c:	2a00      	cmp	r2, #0
3418a21e:	dd29      	ble.n	3418a274 <_dtoa_r+0x27c>
3418a220:	4693      	mov	fp, r2
3418a222:	4692      	mov	sl, r2
3418a224:	f8d9 501c 	ldr.w	r5, [r9, #28]
3418a228:	2100      	movs	r1, #0
3418a22a:	2004      	movs	r0, #4
3418a22c:	f100 0614 	add.w	r6, r0, #20
3418a230:	4296      	cmp	r6, r2
3418a232:	d926      	bls.n	3418a282 <_dtoa_r+0x28a>
3418a234:	4648      	mov	r0, r9
3418a236:	6069      	str	r1, [r5, #4]
3418a238:	9303      	str	r3, [sp, #12]
3418a23a:	f000 fd27 	bl	3418ac8c <_Balloc>
3418a23e:	9b03      	ldr	r3, [sp, #12]
3418a240:	4607      	mov	r7, r0
3418a242:	2800      	cmp	r0, #0
3418a244:	d13c      	bne.n	3418a2c0 <_dtoa_r+0x2c8>
3418a246:	4b1d      	ldr	r3, [pc, #116]	@ (3418a2bc <_dtoa_r+0x2c4>)
3418a248:	4602      	mov	r2, r0
3418a24a:	f240 11af 	movw	r1, #431	@ 0x1af
3418a24e:	e6ec      	b.n	3418a02a <_dtoa_r+0x32>
3418a250:	2200      	movs	r2, #0
3418a252:	e7e1      	b.n	3418a218 <_dtoa_r+0x220>
3418a254:	2200      	movs	r2, #0
3418a256:	e7d3      	b.n	3418a200 <_dtoa_r+0x208>
3418a258:	2401      	movs	r4, #1
3418a25a:	2200      	movs	r2, #0
3418a25c:	e9cd 2405 	strd	r2, r4, [sp, #20]
3418a260:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
3418a264:	2100      	movs	r1, #0
3418a266:	2212      	movs	r2, #18
3418a268:	46da      	mov	sl, fp
3418a26a:	9107      	str	r1, [sp, #28]
3418a26c:	e7da      	b.n	3418a224 <_dtoa_r+0x22c>
3418a26e:	2201      	movs	r2, #1
3418a270:	9206      	str	r2, [sp, #24]
3418a272:	e7f5      	b.n	3418a260 <_dtoa_r+0x268>
3418a274:	f04f 0b01 	mov.w	fp, #1
3418a278:	46da      	mov	sl, fp
3418a27a:	465a      	mov	r2, fp
3418a27c:	f8cd b01c 	str.w	fp, [sp, #28]
3418a280:	e7d0      	b.n	3418a224 <_dtoa_r+0x22c>
3418a282:	3101      	adds	r1, #1
3418a284:	0040      	lsls	r0, r0, #1
3418a286:	e7d1      	b.n	3418a22c <_dtoa_r+0x234>
3418a288:	636f4361 	.word	0x636f4361
3418a28c:	3fd287a7 	.word	0x3fd287a7
3418a290:	8b60c8b3 	.word	0x8b60c8b3
3418a294:	3fc68a28 	.word	0x3fc68a28
3418a298:	509f79fb 	.word	0x509f79fb
3418a29c:	3fd34413 	.word	0x3fd34413
3418a2a0:	3418bce1 	.word	0x3418bce1
3418a2a4:	3418bcf8 	.word	0x3418bcf8
3418a2a8:	7ff00000 	.word	0x7ff00000
3418a2ac:	3418bcdd 	.word	0x3418bcdd
3418a2b0:	3418bcb1 	.word	0x3418bcb1
3418a2b4:	3418bcb0 	.word	0x3418bcb0
3418a2b8:	3418be48 	.word	0x3418be48
3418a2bc:	3418bd50 	.word	0x3418bd50
3418a2c0:	f8d9 201c 	ldr.w	r2, [r9, #28]
3418a2c4:	f1ba 0f0e 	cmp.w	sl, #14
3418a2c8:	6010      	str	r0, [r2, #0]
3418a2ca:	d860      	bhi.n	3418a38e <_dtoa_r+0x396>
3418a2cc:	2c00      	cmp	r4, #0
3418a2ce:	d05e      	beq.n	3418a38e <_dtoa_r+0x396>
3418a2d0:	f1b8 0f00 	cmp.w	r8, #0
3418a2d4:	f340 80a5 	ble.w	3418a422 <_dtoa_r+0x42a>
3418a2d8:	f008 010f 	and.w	r1, r8, #15
3418a2dc:	4abd      	ldr	r2, [pc, #756]	@ (3418a5d4 <_dtoa_r+0x5dc>)
3418a2de:	f418 7f80 	tst.w	r8, #256	@ 0x100
3418a2e2:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
3418a2e6:	ea4f 1128 	mov.w	r1, r8, asr #4
3418a2ea:	ed92 6b00 	vldr	d6, [r2]
3418a2ee:	f000 808a 	beq.w	3418a406 <_dtoa_r+0x40e>
3418a2f2:	4ab9      	ldr	r2, [pc, #740]	@ (3418a5d8 <_dtoa_r+0x5e0>)
3418a2f4:	f001 010f 	and.w	r1, r1, #15
3418a2f8:	ed92 7b08 	vldr	d7, [r2, #32]
3418a2fc:	2203      	movs	r2, #3
3418a2fe:	ee88 5b07 	vdiv.f64	d5, d8, d7
3418a302:	48b5      	ldr	r0, [pc, #724]	@ (3418a5d8 <_dtoa_r+0x5e0>)
3418a304:	2900      	cmp	r1, #0
3418a306:	f040 8082 	bne.w	3418a40e <_dtoa_r+0x416>
3418a30a:	ee85 7b06 	vdiv.f64	d7, d5, d6
3418a30e:	990c      	ldr	r1, [sp, #48]	@ 0x30
3418a310:	2900      	cmp	r1, #0
3418a312:	f000 80ac 	beq.w	3418a46e <_dtoa_r+0x476>
3418a316:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
3418a31a:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a31e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a322:	f140 80a4 	bpl.w	3418a46e <_dtoa_r+0x476>
3418a326:	f1ba 0f00 	cmp.w	sl, #0
3418a32a:	f000 80a0 	beq.w	3418a46e <_dtoa_r+0x476>
3418a32e:	f1bb 0f00 	cmp.w	fp, #0
3418a332:	dd2c      	ble.n	3418a38e <_dtoa_r+0x396>
3418a334:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
3418a338:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
3418a33c:	3201      	adds	r2, #1
3418a33e:	465e      	mov	r6, fp
3418a340:	9103      	str	r1, [sp, #12]
3418a342:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a346:	ee06 2a90 	vmov	s13, r2
3418a34a:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
3418a34e:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a352:	eea6 5b07 	vfma.f64	d5, d6, d7
3418a356:	ee15 2a90 	vmov	r2, s11
3418a35a:	ec51 0b15 	vmov	r0, r1, d5
3418a35e:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
3418a362:	ec41 0b16 	vmov	d6, r0, r1
3418a366:	2e00      	cmp	r6, #0
3418a368:	f040 8085 	bne.w	3418a476 <_dtoa_r+0x47e>
3418a36c:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
3418a370:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a374:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a378:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a37c:	f300 8263 	bgt.w	3418a846 <_dtoa_r+0x84e>
3418a380:	eeb1 6b46 	vneg.f64	d6, d6
3418a384:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a388:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a38c:	d41f      	bmi.n	3418a3ce <_dtoa_r+0x3d6>
3418a38e:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
3418a390:	2a00      	cmp	r2, #0
3418a392:	f2c0 8123 	blt.w	3418a5dc <_dtoa_r+0x5e4>
3418a396:	f1b8 0f0e 	cmp.w	r8, #14
3418a39a:	f300 811f 	bgt.w	3418a5dc <_dtoa_r+0x5e4>
3418a39e:	4b8d      	ldr	r3, [pc, #564]	@ (3418a5d4 <_dtoa_r+0x5dc>)
3418a3a0:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
3418a3a4:	ed93 7b00 	vldr	d7, [r3]
3418a3a8:	9b07      	ldr	r3, [sp, #28]
3418a3aa:	2b00      	cmp	r3, #0
3418a3ac:	f280 80c5 	bge.w	3418a53a <_dtoa_r+0x542>
3418a3b0:	f1ba 0f00 	cmp.w	sl, #0
3418a3b4:	f300 80c1 	bgt.w	3418a53a <_dtoa_r+0x542>
3418a3b8:	d109      	bne.n	3418a3ce <_dtoa_r+0x3d6>
3418a3ba:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
3418a3be:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a3c2:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a3c6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a3ca:	f200 8239 	bhi.w	3418a840 <_dtoa_r+0x848>
3418a3ce:	2600      	movs	r6, #0
3418a3d0:	4634      	mov	r4, r6
3418a3d2:	9b07      	ldr	r3, [sp, #28]
3418a3d4:	463d      	mov	r5, r7
3418a3d6:	43db      	mvns	r3, r3
3418a3d8:	9303      	str	r3, [sp, #12]
3418a3da:	46a0      	mov	r8, r4
3418a3dc:	2400      	movs	r4, #0
3418a3de:	4631      	mov	r1, r6
3418a3e0:	4648      	mov	r0, r9
3418a3e2:	f000 fc91 	bl	3418ad08 <_Bfree>
3418a3e6:	f1b8 0f00 	cmp.w	r8, #0
3418a3ea:	f000 80a0 	beq.w	3418a52e <_dtoa_r+0x536>
3418a3ee:	b12c      	cbz	r4, 3418a3fc <_dtoa_r+0x404>
3418a3f0:	4544      	cmp	r4, r8
3418a3f2:	d003      	beq.n	3418a3fc <_dtoa_r+0x404>
3418a3f4:	4621      	mov	r1, r4
3418a3f6:	4648      	mov	r0, r9
3418a3f8:	f000 fc86 	bl	3418ad08 <_Bfree>
3418a3fc:	4641      	mov	r1, r8
3418a3fe:	4648      	mov	r0, r9
3418a400:	f000 fc82 	bl	3418ad08 <_Bfree>
3418a404:	e093      	b.n	3418a52e <_dtoa_r+0x536>
3418a406:	eeb0 5b48 	vmov.f64	d5, d8
3418a40a:	2202      	movs	r2, #2
3418a40c:	e779      	b.n	3418a302 <_dtoa_r+0x30a>
3418a40e:	07ce      	lsls	r6, r1, #31
3418a410:	d504      	bpl.n	3418a41c <_dtoa_r+0x424>
3418a412:	3201      	adds	r2, #1
3418a414:	ed90 7b00 	vldr	d7, [r0]
3418a418:	ee26 6b07 	vmul.f64	d6, d6, d7
3418a41c:	1049      	asrs	r1, r1, #1
3418a41e:	3008      	adds	r0, #8
3418a420:	e770      	b.n	3418a304 <_dtoa_r+0x30c>
3418a422:	d020      	beq.n	3418a466 <_dtoa_r+0x46e>
3418a424:	f1c8 0100 	rsb	r1, r8, #0
3418a428:	4a6a      	ldr	r2, [pc, #424]	@ (3418a5d4 <_dtoa_r+0x5dc>)
3418a42a:	2400      	movs	r4, #0
3418a42c:	f001 000f 	and.w	r0, r1, #15
3418a430:	1109      	asrs	r1, r1, #4
3418a432:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
3418a436:	4868      	ldr	r0, [pc, #416]	@ (3418a5d8 <_dtoa_r+0x5e0>)
3418a438:	ed92 7b00 	vldr	d7, [r2]
3418a43c:	2202      	movs	r2, #2
3418a43e:	ee28 7b07 	vmul.f64	d7, d8, d7
3418a442:	eeb0 6b47 	vmov.f64	d6, d7
3418a446:	b919      	cbnz	r1, 3418a450 <_dtoa_r+0x458>
3418a448:	2c00      	cmp	r4, #0
3418a44a:	fe07 7b06 	vseleq.f64	d7, d7, d6
3418a44e:	e75e      	b.n	3418a30e <_dtoa_r+0x316>
3418a450:	07cd      	lsls	r5, r1, #31
3418a452:	d505      	bpl.n	3418a460 <_dtoa_r+0x468>
3418a454:	3201      	adds	r2, #1
3418a456:	2401      	movs	r4, #1
3418a458:	ed90 5b00 	vldr	d5, [r0]
3418a45c:	ee26 6b05 	vmul.f64	d6, d6, d5
3418a460:	1049      	asrs	r1, r1, #1
3418a462:	3008      	adds	r0, #8
3418a464:	e7ef      	b.n	3418a446 <_dtoa_r+0x44e>
3418a466:	eeb0 7b48 	vmov.f64	d7, d8
3418a46a:	2202      	movs	r2, #2
3418a46c:	e74f      	b.n	3418a30e <_dtoa_r+0x316>
3418a46e:	4656      	mov	r6, sl
3418a470:	f8cd 800c 	str.w	r8, [sp, #12]
3418a474:	e767      	b.n	3418a346 <_dtoa_r+0x34e>
3418a476:	4a57      	ldr	r2, [pc, #348]	@ (3418a5d4 <_dtoa_r+0x5dc>)
3418a478:	19b9      	adds	r1, r7, r6
3418a47a:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
3418a47e:	ed12 4b02 	vldr	d4, [r2, #-8]
3418a482:	9a06      	ldr	r2, [sp, #24]
3418a484:	b34a      	cbz	r2, 3418a4da <_dtoa_r+0x4e2>
3418a486:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
3418a48a:	463d      	mov	r5, r7
3418a48c:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
3418a490:	ee83 5b04 	vdiv.f64	d5, d3, d4
3418a494:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a498:	ee35 6b46 	vsub.f64	d6, d5, d6
3418a49c:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a4a0:	eeb8 5be4 	vcvt.f64.s32	d5, s9
3418a4a4:	ee14 2a90 	vmov	r2, s9
3418a4a8:	3230      	adds	r2, #48	@ 0x30
3418a4aa:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a4ae:	f805 2b01 	strb.w	r2, [r5], #1
3418a4b2:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a4b6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a4ba:	d438      	bmi.n	3418a52e <_dtoa_r+0x536>
3418a4bc:	ee32 5b47 	vsub.f64	d5, d2, d7
3418a4c0:	eeb4 5bc6 	vcmpe.f64	d5, d6
3418a4c4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a4c8:	d46c      	bmi.n	3418a5a4 <_dtoa_r+0x5ac>
3418a4ca:	428d      	cmp	r5, r1
3418a4cc:	f43f af5f 	beq.w	3418a38e <_dtoa_r+0x396>
3418a4d0:	ee26 6b03 	vmul.f64	d6, d6, d3
3418a4d4:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a4d8:	e7e0      	b.n	3418a49c <_dtoa_r+0x4a4>
3418a4da:	ee24 5b06 	vmul.f64	d5, d4, d6
3418a4de:	4638      	mov	r0, r7
3418a4e0:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a4e4:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a4e8:	ee14 2a90 	vmov	r2, s9
3418a4ec:	eeb8 6be4 	vcvt.f64.s32	d6, s9
3418a4f0:	3230      	adds	r2, #48	@ 0x30
3418a4f2:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a4f6:	f800 2b01 	strb.w	r2, [r0], #1
3418a4fa:	4288      	cmp	r0, r1
3418a4fc:	d11a      	bne.n	3418a534 <_dtoa_r+0x53c>
3418a4fe:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
3418a502:	19bd      	adds	r5, r7, r6
3418a504:	ee35 4b06 	vadd.f64	d4, d5, d6
3418a508:	eeb4 7bc4 	vcmpe.f64	d7, d4
3418a50c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a510:	dc48      	bgt.n	3418a5a4 <_dtoa_r+0x5ac>
3418a512:	ee36 6b45 	vsub.f64	d6, d6, d5
3418a516:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a51a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a51e:	f57f af36 	bpl.w	3418a38e <_dtoa_r+0x396>
3418a522:	462b      	mov	r3, r5
3418a524:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
3418a528:	2a30      	cmp	r2, #48	@ 0x30
3418a52a:	d0fa      	beq.n	3418a522 <_dtoa_r+0x52a>
3418a52c:	461d      	mov	r5, r3
3418a52e:	f8dd 800c 	ldr.w	r8, [sp, #12]
3418a532:	e025      	b.n	3418a580 <_dtoa_r+0x588>
3418a534:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a538:	e7d4      	b.n	3418a4e4 <_dtoa_r+0x4ec>
3418a53a:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418a53e:	463d      	mov	r5, r7
3418a540:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418a544:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418a548:	ee16 3a10 	vmov	r3, s12
3418a54c:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418a550:	3330      	adds	r3, #48	@ 0x30
3418a552:	eea4 8b47 	vfms.f64	d8, d4, d7
3418a556:	f805 3b01 	strb.w	r3, [r5], #1
3418a55a:	1beb      	subs	r3, r5, r7
3418a55c:	459a      	cmp	sl, r3
3418a55e:	d130      	bne.n	3418a5c2 <_dtoa_r+0x5ca>
3418a560:	ee38 8b08 	vadd.f64	d8, d8, d8
3418a564:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a568:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a56c:	dc18      	bgt.n	3418a5a0 <_dtoa_r+0x5a8>
3418a56e:	eeb4 8b47 	vcmp.f64	d8, d7
3418a572:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a576:	d103      	bne.n	3418a580 <_dtoa_r+0x588>
3418a578:	ee16 3a10 	vmov	r3, s12
3418a57c:	07db      	lsls	r3, r3, #31
3418a57e:	d40f      	bmi.n	3418a5a0 <_dtoa_r+0x5a8>
3418a580:	9901      	ldr	r1, [sp, #4]
3418a582:	4648      	mov	r0, r9
3418a584:	f000 fbc0 	bl	3418ad08 <_Bfree>
3418a588:	2300      	movs	r3, #0
3418a58a:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a58c:	702b      	strb	r3, [r5, #0]
3418a58e:	f108 0301 	add.w	r3, r8, #1
3418a592:	6013      	str	r3, [r2, #0]
3418a594:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a596:	2b00      	cmp	r3, #0
3418a598:	f000 824e 	beq.w	3418aa38 <_dtoa_r+0xa40>
3418a59c:	601d      	str	r5, [r3, #0]
3418a59e:	e24b      	b.n	3418aa38 <_dtoa_r+0xa40>
3418a5a0:	f8cd 800c 	str.w	r8, [sp, #12]
3418a5a4:	462b      	mov	r3, r5
3418a5a6:	461d      	mov	r5, r3
3418a5a8:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418a5ac:	2a39      	cmp	r2, #57	@ 0x39
3418a5ae:	d105      	bne.n	3418a5bc <_dtoa_r+0x5c4>
3418a5b0:	429f      	cmp	r7, r3
3418a5b2:	d1f8      	bne.n	3418a5a6 <_dtoa_r+0x5ae>
3418a5b4:	9a03      	ldr	r2, [sp, #12]
3418a5b6:	3201      	adds	r2, #1
3418a5b8:	9203      	str	r2, [sp, #12]
3418a5ba:	2230      	movs	r2, #48	@ 0x30
3418a5bc:	3201      	adds	r2, #1
3418a5be:	701a      	strb	r2, [r3, #0]
3418a5c0:	e7b5      	b.n	3418a52e <_dtoa_r+0x536>
3418a5c2:	ee28 8b05 	vmul.f64	d8, d8, d5
3418a5c6:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a5ca:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a5ce:	d1b7      	bne.n	3418a540 <_dtoa_r+0x548>
3418a5d0:	e7d6      	b.n	3418a580 <_dtoa_r+0x588>
3418a5d2:	bf00      	nop
3418a5d4:	3418be48 	.word	0x3418be48
3418a5d8:	3418be20 	.word	0x3418be20
3418a5dc:	9906      	ldr	r1, [sp, #24]
3418a5de:	2900      	cmp	r1, #0
3418a5e0:	f000 80ea 	beq.w	3418a7b8 <_dtoa_r+0x7c0>
3418a5e4:	9905      	ldr	r1, [sp, #20]
3418a5e6:	2901      	cmp	r1, #1
3418a5e8:	f300 80cc 	bgt.w	3418a784 <_dtoa_r+0x78c>
3418a5ec:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418a5ee:	2900      	cmp	r1, #0
3418a5f0:	f000 80c4 	beq.w	3418a77c <_dtoa_r+0x784>
3418a5f4:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418a5f8:	461e      	mov	r6, r3
3418a5fa:	9d02      	ldr	r5, [sp, #8]
3418a5fc:	9303      	str	r3, [sp, #12]
3418a5fe:	2101      	movs	r1, #1
3418a600:	9b02      	ldr	r3, [sp, #8]
3418a602:	4648      	mov	r0, r9
3418a604:	4413      	add	r3, r2
3418a606:	9302      	str	r3, [sp, #8]
3418a608:	9b04      	ldr	r3, [sp, #16]
3418a60a:	4413      	add	r3, r2
3418a60c:	9304      	str	r3, [sp, #16]
3418a60e:	f000 fc31 	bl	3418ae74 <__i2b>
3418a612:	9b03      	ldr	r3, [sp, #12]
3418a614:	4604      	mov	r4, r0
3418a616:	b165      	cbz	r5, 3418a632 <_dtoa_r+0x63a>
3418a618:	9a04      	ldr	r2, [sp, #16]
3418a61a:	2a00      	cmp	r2, #0
3418a61c:	dd09      	ble.n	3418a632 <_dtoa_r+0x63a>
3418a61e:	42aa      	cmp	r2, r5
3418a620:	9902      	ldr	r1, [sp, #8]
3418a622:	bfa8      	it	ge
3418a624:	462a      	movge	r2, r5
3418a626:	1a89      	subs	r1, r1, r2
3418a628:	1aad      	subs	r5, r5, r2
3418a62a:	9102      	str	r1, [sp, #8]
3418a62c:	9904      	ldr	r1, [sp, #16]
3418a62e:	1a8a      	subs	r2, r1, r2
3418a630:	9204      	str	r2, [sp, #16]
3418a632:	b30b      	cbz	r3, 3418a678 <_dtoa_r+0x680>
3418a634:	9a06      	ldr	r2, [sp, #24]
3418a636:	2a00      	cmp	r2, #0
3418a638:	f000 80c5 	beq.w	3418a7c6 <_dtoa_r+0x7ce>
3418a63c:	2e00      	cmp	r6, #0
3418a63e:	f000 80bf 	beq.w	3418a7c0 <_dtoa_r+0x7c8>
3418a642:	4621      	mov	r1, r4
3418a644:	4632      	mov	r2, r6
3418a646:	4648      	mov	r0, r9
3418a648:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a64a:	f000 fcd3 	bl	3418aff4 <__pow5mult>
3418a64e:	9a01      	ldr	r2, [sp, #4]
3418a650:	4601      	mov	r1, r0
3418a652:	4604      	mov	r4, r0
3418a654:	4648      	mov	r0, r9
3418a656:	f000 fc23 	bl	3418aea0 <__multiply>
3418a65a:	9901      	ldr	r1, [sp, #4]
3418a65c:	9003      	str	r0, [sp, #12]
3418a65e:	4648      	mov	r0, r9
3418a660:	f000 fb52 	bl	3418ad08 <_Bfree>
3418a664:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a666:	1b9b      	subs	r3, r3, r6
3418a668:	f000 80b0 	beq.w	3418a7cc <_dtoa_r+0x7d4>
3418a66c:	461a      	mov	r2, r3
3418a66e:	9903      	ldr	r1, [sp, #12]
3418a670:	4648      	mov	r0, r9
3418a672:	f000 fcbf 	bl	3418aff4 <__pow5mult>
3418a676:	9001      	str	r0, [sp, #4]
3418a678:	2101      	movs	r1, #1
3418a67a:	4648      	mov	r0, r9
3418a67c:	f000 fbfa 	bl	3418ae74 <__i2b>
3418a680:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a682:	4606      	mov	r6, r0
3418a684:	2b00      	cmp	r3, #0
3418a686:	f000 81dd 	beq.w	3418aa44 <_dtoa_r+0xa4c>
3418a68a:	461a      	mov	r2, r3
3418a68c:	4601      	mov	r1, r0
3418a68e:	4648      	mov	r0, r9
3418a690:	f000 fcb0 	bl	3418aff4 <__pow5mult>
3418a694:	9b05      	ldr	r3, [sp, #20]
3418a696:	4606      	mov	r6, r0
3418a698:	2b01      	cmp	r3, #1
3418a69a:	f300 80a0 	bgt.w	3418a7de <_dtoa_r+0x7e6>
3418a69e:	9b08      	ldr	r3, [sp, #32]
3418a6a0:	2b00      	cmp	r3, #0
3418a6a2:	f040 8096 	bne.w	3418a7d2 <_dtoa_r+0x7da>
3418a6a6:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a6a8:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418a6ac:	2a00      	cmp	r2, #0
3418a6ae:	f040 8092 	bne.w	3418a7d6 <_dtoa_r+0x7de>
3418a6b2:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418a6b6:	0d12      	lsrs	r2, r2, #20
3418a6b8:	0512      	lsls	r2, r2, #20
3418a6ba:	2a00      	cmp	r2, #0
3418a6bc:	f000 808d 	beq.w	3418a7da <_dtoa_r+0x7e2>
3418a6c0:	9b02      	ldr	r3, [sp, #8]
3418a6c2:	3301      	adds	r3, #1
3418a6c4:	9302      	str	r3, [sp, #8]
3418a6c6:	9b04      	ldr	r3, [sp, #16]
3418a6c8:	3301      	adds	r3, #1
3418a6ca:	9304      	str	r3, [sp, #16]
3418a6cc:	2301      	movs	r3, #1
3418a6ce:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a6d0:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a6d2:	2b00      	cmp	r3, #0
3418a6d4:	f000 81bc 	beq.w	3418aa50 <_dtoa_r+0xa58>
3418a6d8:	6932      	ldr	r2, [r6, #16]
3418a6da:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418a6de:	6910      	ldr	r0, [r2, #16]
3418a6e0:	f000 fb7c 	bl	3418addc <__hi0bits>
3418a6e4:	f1c0 0020 	rsb	r0, r0, #32
3418a6e8:	9b04      	ldr	r3, [sp, #16]
3418a6ea:	4418      	add	r0, r3
3418a6ec:	f010 001f 	ands.w	r0, r0, #31
3418a6f0:	f000 8081 	beq.w	3418a7f6 <_dtoa_r+0x7fe>
3418a6f4:	f1c0 0220 	rsb	r2, r0, #32
3418a6f8:	2a04      	cmp	r2, #4
3418a6fa:	dd73      	ble.n	3418a7e4 <_dtoa_r+0x7ec>
3418a6fc:	f1c0 001c 	rsb	r0, r0, #28
3418a700:	9b02      	ldr	r3, [sp, #8]
3418a702:	4403      	add	r3, r0
3418a704:	4405      	add	r5, r0
3418a706:	9302      	str	r3, [sp, #8]
3418a708:	9b04      	ldr	r3, [sp, #16]
3418a70a:	4403      	add	r3, r0
3418a70c:	9304      	str	r3, [sp, #16]
3418a70e:	9b02      	ldr	r3, [sp, #8]
3418a710:	2b00      	cmp	r3, #0
3418a712:	dd05      	ble.n	3418a720 <_dtoa_r+0x728>
3418a714:	461a      	mov	r2, r3
3418a716:	9901      	ldr	r1, [sp, #4]
3418a718:	4648      	mov	r0, r9
3418a71a:	f000 fcc7 	bl	3418b0ac <__lshift>
3418a71e:	9001      	str	r0, [sp, #4]
3418a720:	9b04      	ldr	r3, [sp, #16]
3418a722:	2b00      	cmp	r3, #0
3418a724:	dd05      	ble.n	3418a732 <_dtoa_r+0x73a>
3418a726:	4631      	mov	r1, r6
3418a728:	461a      	mov	r2, r3
3418a72a:	4648      	mov	r0, r9
3418a72c:	f000 fcbe 	bl	3418b0ac <__lshift>
3418a730:	4606      	mov	r6, r0
3418a732:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418a734:	2b00      	cmp	r3, #0
3418a736:	d060      	beq.n	3418a7fa <_dtoa_r+0x802>
3418a738:	4631      	mov	r1, r6
3418a73a:	9801      	ldr	r0, [sp, #4]
3418a73c:	f000 fd22 	bl	3418b184 <__mcmp>
3418a740:	2800      	cmp	r0, #0
3418a742:	da5a      	bge.n	3418a7fa <_dtoa_r+0x802>
3418a744:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418a748:	220a      	movs	r2, #10
3418a74a:	9901      	ldr	r1, [sp, #4]
3418a74c:	4648      	mov	r0, r9
3418a74e:	9303      	str	r3, [sp, #12]
3418a750:	2300      	movs	r3, #0
3418a752:	f000 fafb 	bl	3418ad4c <__multadd>
3418a756:	9b06      	ldr	r3, [sp, #24]
3418a758:	9001      	str	r0, [sp, #4]
3418a75a:	2b00      	cmp	r3, #0
3418a75c:	f000 817a 	beq.w	3418aa54 <_dtoa_r+0xa5c>
3418a760:	4621      	mov	r1, r4
3418a762:	2300      	movs	r3, #0
3418a764:	220a      	movs	r2, #10
3418a766:	4648      	mov	r0, r9
3418a768:	f000 faf0 	bl	3418ad4c <__multadd>
3418a76c:	f1bb 0f00 	cmp.w	fp, #0
3418a770:	4604      	mov	r4, r0
3418a772:	dc6e      	bgt.n	3418a852 <_dtoa_r+0x85a>
3418a774:	9b05      	ldr	r3, [sp, #20]
3418a776:	2b02      	cmp	r3, #2
3418a778:	dc48      	bgt.n	3418a80c <_dtoa_r+0x814>
3418a77a:	e06a      	b.n	3418a852 <_dtoa_r+0x85a>
3418a77c:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a77e:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418a782:	e739      	b.n	3418a5f8 <_dtoa_r+0x600>
3418a784:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418a788:	42b3      	cmp	r3, r6
3418a78a:	db07      	blt.n	3418a79c <_dtoa_r+0x7a4>
3418a78c:	f1ba 0f00 	cmp.w	sl, #0
3418a790:	eba3 0606 	sub.w	r6, r3, r6
3418a794:	db0b      	blt.n	3418a7ae <_dtoa_r+0x7b6>
3418a796:	9d02      	ldr	r5, [sp, #8]
3418a798:	4652      	mov	r2, sl
3418a79a:	e72f      	b.n	3418a5fc <_dtoa_r+0x604>
3418a79c:	1af2      	subs	r2, r6, r3
3418a79e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a7a0:	9d02      	ldr	r5, [sp, #8]
3418a7a2:	4413      	add	r3, r2
3418a7a4:	4652      	mov	r2, sl
3418a7a6:	930a      	str	r3, [sp, #40]	@ 0x28
3418a7a8:	4633      	mov	r3, r6
3418a7aa:	2600      	movs	r6, #0
3418a7ac:	e726      	b.n	3418a5fc <_dtoa_r+0x604>
3418a7ae:	9a02      	ldr	r2, [sp, #8]
3418a7b0:	eba2 050a 	sub.w	r5, r2, sl
3418a7b4:	2200      	movs	r2, #0
3418a7b6:	e721      	b.n	3418a5fc <_dtoa_r+0x604>
3418a7b8:	461e      	mov	r6, r3
3418a7ba:	9d02      	ldr	r5, [sp, #8]
3418a7bc:	9c06      	ldr	r4, [sp, #24]
3418a7be:	e72a      	b.n	3418a616 <_dtoa_r+0x61e>
3418a7c0:	9a01      	ldr	r2, [sp, #4]
3418a7c2:	9203      	str	r2, [sp, #12]
3418a7c4:	e752      	b.n	3418a66c <_dtoa_r+0x674>
3418a7c6:	461a      	mov	r2, r3
3418a7c8:	9901      	ldr	r1, [sp, #4]
3418a7ca:	e751      	b.n	3418a670 <_dtoa_r+0x678>
3418a7cc:	9b03      	ldr	r3, [sp, #12]
3418a7ce:	9301      	str	r3, [sp, #4]
3418a7d0:	e752      	b.n	3418a678 <_dtoa_r+0x680>
3418a7d2:	2300      	movs	r3, #0
3418a7d4:	e77b      	b.n	3418a6ce <_dtoa_r+0x6d6>
3418a7d6:	9b08      	ldr	r3, [sp, #32]
3418a7d8:	e779      	b.n	3418a6ce <_dtoa_r+0x6d6>
3418a7da:	920b      	str	r2, [sp, #44]	@ 0x2c
3418a7dc:	e778      	b.n	3418a6d0 <_dtoa_r+0x6d8>
3418a7de:	2300      	movs	r3, #0
3418a7e0:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a7e2:	e779      	b.n	3418a6d8 <_dtoa_r+0x6e0>
3418a7e4:	d093      	beq.n	3418a70e <_dtoa_r+0x716>
3418a7e6:	321c      	adds	r2, #28
3418a7e8:	9b02      	ldr	r3, [sp, #8]
3418a7ea:	4413      	add	r3, r2
3418a7ec:	4415      	add	r5, r2
3418a7ee:	9302      	str	r3, [sp, #8]
3418a7f0:	9b04      	ldr	r3, [sp, #16]
3418a7f2:	4413      	add	r3, r2
3418a7f4:	e78a      	b.n	3418a70c <_dtoa_r+0x714>
3418a7f6:	4602      	mov	r2, r0
3418a7f8:	e7f5      	b.n	3418a7e6 <_dtoa_r+0x7ee>
3418a7fa:	f1ba 0f00 	cmp.w	sl, #0
3418a7fe:	46d3      	mov	fp, sl
3418a800:	f8cd 800c 	str.w	r8, [sp, #12]
3418a804:	dc21      	bgt.n	3418a84a <_dtoa_r+0x852>
3418a806:	9b05      	ldr	r3, [sp, #20]
3418a808:	2b02      	cmp	r3, #2
3418a80a:	dd1e      	ble.n	3418a84a <_dtoa_r+0x852>
3418a80c:	f1bb 0f00 	cmp.w	fp, #0
3418a810:	f47f addf 	bne.w	3418a3d2 <_dtoa_r+0x3da>
3418a814:	4631      	mov	r1, r6
3418a816:	465b      	mov	r3, fp
3418a818:	2205      	movs	r2, #5
3418a81a:	4648      	mov	r0, r9
3418a81c:	f000 fa96 	bl	3418ad4c <__multadd>
3418a820:	4601      	mov	r1, r0
3418a822:	4606      	mov	r6, r0
3418a824:	9801      	ldr	r0, [sp, #4]
3418a826:	f000 fcad 	bl	3418b184 <__mcmp>
3418a82a:	2800      	cmp	r0, #0
3418a82c:	f77f add1 	ble.w	3418a3d2 <_dtoa_r+0x3da>
3418a830:	2331      	movs	r3, #49	@ 0x31
3418a832:	463d      	mov	r5, r7
3418a834:	f805 3b01 	strb.w	r3, [r5], #1
3418a838:	9b03      	ldr	r3, [sp, #12]
3418a83a:	3301      	adds	r3, #1
3418a83c:	9303      	str	r3, [sp, #12]
3418a83e:	e5cc      	b.n	3418a3da <_dtoa_r+0x3e2>
3418a840:	4656      	mov	r6, sl
3418a842:	f8cd 800c 	str.w	r8, [sp, #12]
3418a846:	4634      	mov	r4, r6
3418a848:	e7f2      	b.n	3418a830 <_dtoa_r+0x838>
3418a84a:	9b06      	ldr	r3, [sp, #24]
3418a84c:	2b00      	cmp	r3, #0
3418a84e:	f000 8105 	beq.w	3418aa5c <_dtoa_r+0xa64>
3418a852:	2d00      	cmp	r5, #0
3418a854:	dd05      	ble.n	3418a862 <_dtoa_r+0x86a>
3418a856:	4621      	mov	r1, r4
3418a858:	462a      	mov	r2, r5
3418a85a:	4648      	mov	r0, r9
3418a85c:	f000 fc26 	bl	3418b0ac <__lshift>
3418a860:	4604      	mov	r4, r0
3418a862:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a864:	2b00      	cmp	r3, #0
3418a866:	d057      	beq.n	3418a918 <_dtoa_r+0x920>
3418a868:	6861      	ldr	r1, [r4, #4]
3418a86a:	4648      	mov	r0, r9
3418a86c:	f000 fa0e 	bl	3418ac8c <_Balloc>
3418a870:	4605      	mov	r5, r0
3418a872:	b928      	cbnz	r0, 3418a880 <_dtoa_r+0x888>
3418a874:	4b83      	ldr	r3, [pc, #524]	@ (3418aa84 <_dtoa_r+0xa8c>)
3418a876:	4602      	mov	r2, r0
3418a878:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418a87c:	f7ff bbd5 	b.w	3418a02a <_dtoa_r+0x32>
3418a880:	6922      	ldr	r2, [r4, #16]
3418a882:	f104 010c 	add.w	r1, r4, #12
3418a886:	300c      	adds	r0, #12
3418a888:	3202      	adds	r2, #2
3418a88a:	0092      	lsls	r2, r2, #2
3418a88c:	f7ff fb19 	bl	34189ec2 <memcpy>
3418a890:	2201      	movs	r2, #1
3418a892:	4629      	mov	r1, r5
3418a894:	4648      	mov	r0, r9
3418a896:	f000 fc09 	bl	3418b0ac <__lshift>
3418a89a:	4680      	mov	r8, r0
3418a89c:	1c7b      	adds	r3, r7, #1
3418a89e:	9302      	str	r3, [sp, #8]
3418a8a0:	eb07 030b 	add.w	r3, r7, fp
3418a8a4:	930a      	str	r3, [sp, #40]	@ 0x28
3418a8a6:	9b08      	ldr	r3, [sp, #32]
3418a8a8:	f003 0301 	and.w	r3, r3, #1
3418a8ac:	9307      	str	r3, [sp, #28]
3418a8ae:	9b02      	ldr	r3, [sp, #8]
3418a8b0:	4631      	mov	r1, r6
3418a8b2:	9801      	ldr	r0, [sp, #4]
3418a8b4:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418a8b8:	f7ff fb10 	bl	34189edc <quorem>
3418a8bc:	4621      	mov	r1, r4
3418a8be:	9004      	str	r0, [sp, #16]
3418a8c0:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418a8c4:	9801      	ldr	r0, [sp, #4]
3418a8c6:	f000 fc5d 	bl	3418b184 <__mcmp>
3418a8ca:	4642      	mov	r2, r8
3418a8cc:	9006      	str	r0, [sp, #24]
3418a8ce:	4631      	mov	r1, r6
3418a8d0:	4648      	mov	r0, r9
3418a8d2:	f000 fc73 	bl	3418b1bc <__mdiff>
3418a8d6:	68c2      	ldr	r2, [r0, #12]
3418a8d8:	4605      	mov	r5, r0
3418a8da:	b9fa      	cbnz	r2, 3418a91c <_dtoa_r+0x924>
3418a8dc:	4601      	mov	r1, r0
3418a8de:	9801      	ldr	r0, [sp, #4]
3418a8e0:	f000 fc50 	bl	3418b184 <__mcmp>
3418a8e4:	4602      	mov	r2, r0
3418a8e6:	4629      	mov	r1, r5
3418a8e8:	4648      	mov	r0, r9
3418a8ea:	9208      	str	r2, [sp, #32]
3418a8ec:	f000 fa0c 	bl	3418ad08 <_Bfree>
3418a8f0:	9b05      	ldr	r3, [sp, #20]
3418a8f2:	9a08      	ldr	r2, [sp, #32]
3418a8f4:	9d02      	ldr	r5, [sp, #8]
3418a8f6:	ea42 0103 	orr.w	r1, r2, r3
3418a8fa:	9b07      	ldr	r3, [sp, #28]
3418a8fc:	4319      	orrs	r1, r3
3418a8fe:	d10f      	bne.n	3418a920 <_dtoa_r+0x928>
3418a900:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a904:	d028      	beq.n	3418a958 <_dtoa_r+0x960>
3418a906:	9b06      	ldr	r3, [sp, #24]
3418a908:	2b00      	cmp	r3, #0
3418a90a:	dd02      	ble.n	3418a912 <_dtoa_r+0x91a>
3418a90c:	9b04      	ldr	r3, [sp, #16]
3418a90e:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418a912:	f88b a000 	strb.w	sl, [fp]
3418a916:	e562      	b.n	3418a3de <_dtoa_r+0x3e6>
3418a918:	46a0      	mov	r8, r4
3418a91a:	e7bf      	b.n	3418a89c <_dtoa_r+0x8a4>
3418a91c:	2201      	movs	r2, #1
3418a91e:	e7e2      	b.n	3418a8e6 <_dtoa_r+0x8ee>
3418a920:	9b06      	ldr	r3, [sp, #24]
3418a922:	2b00      	cmp	r3, #0
3418a924:	db04      	blt.n	3418a930 <_dtoa_r+0x938>
3418a926:	9905      	ldr	r1, [sp, #20]
3418a928:	430b      	orrs	r3, r1
3418a92a:	9907      	ldr	r1, [sp, #28]
3418a92c:	430b      	orrs	r3, r1
3418a92e:	d120      	bne.n	3418a972 <_dtoa_r+0x97a>
3418a930:	2a00      	cmp	r2, #0
3418a932:	ddee      	ble.n	3418a912 <_dtoa_r+0x91a>
3418a934:	2201      	movs	r2, #1
3418a936:	9901      	ldr	r1, [sp, #4]
3418a938:	4648      	mov	r0, r9
3418a93a:	f000 fbb7 	bl	3418b0ac <__lshift>
3418a93e:	4631      	mov	r1, r6
3418a940:	9001      	str	r0, [sp, #4]
3418a942:	f000 fc1f 	bl	3418b184 <__mcmp>
3418a946:	2800      	cmp	r0, #0
3418a948:	dc03      	bgt.n	3418a952 <_dtoa_r+0x95a>
3418a94a:	d1e2      	bne.n	3418a912 <_dtoa_r+0x91a>
3418a94c:	f01a 0f01 	tst.w	sl, #1
3418a950:	d0df      	beq.n	3418a912 <_dtoa_r+0x91a>
3418a952:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a956:	d1d9      	bne.n	3418a90c <_dtoa_r+0x914>
3418a958:	2339      	movs	r3, #57	@ 0x39
3418a95a:	f88b 3000 	strb.w	r3, [fp]
3418a95e:	462b      	mov	r3, r5
3418a960:	461d      	mov	r5, r3
3418a962:	3b01      	subs	r3, #1
3418a964:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418a968:	2a39      	cmp	r2, #57	@ 0x39
3418a96a:	d056      	beq.n	3418aa1a <_dtoa_r+0xa22>
3418a96c:	3201      	adds	r2, #1
3418a96e:	701a      	strb	r2, [r3, #0]
3418a970:	e535      	b.n	3418a3de <_dtoa_r+0x3e6>
3418a972:	2a00      	cmp	r2, #0
3418a974:	dd07      	ble.n	3418a986 <_dtoa_r+0x98e>
3418a976:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a97a:	d0ed      	beq.n	3418a958 <_dtoa_r+0x960>
3418a97c:	f10a 0301 	add.w	r3, sl, #1
3418a980:	f88b 3000 	strb.w	r3, [fp]
3418a984:	e52b      	b.n	3418a3de <_dtoa_r+0x3e6>
3418a986:	9b02      	ldr	r3, [sp, #8]
3418a988:	9a02      	ldr	r2, [sp, #8]
3418a98a:	f803 ac01 	strb.w	sl, [r3, #-1]
3418a98e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a990:	4293      	cmp	r3, r2
3418a992:	d02c      	beq.n	3418a9ee <_dtoa_r+0x9f6>
3418a994:	2300      	movs	r3, #0
3418a996:	220a      	movs	r2, #10
3418a998:	9901      	ldr	r1, [sp, #4]
3418a99a:	4648      	mov	r0, r9
3418a99c:	f000 f9d6 	bl	3418ad4c <__multadd>
3418a9a0:	4544      	cmp	r4, r8
3418a9a2:	9001      	str	r0, [sp, #4]
3418a9a4:	f04f 0300 	mov.w	r3, #0
3418a9a8:	f04f 020a 	mov.w	r2, #10
3418a9ac:	4621      	mov	r1, r4
3418a9ae:	4648      	mov	r0, r9
3418a9b0:	d107      	bne.n	3418a9c2 <_dtoa_r+0x9ca>
3418a9b2:	f000 f9cb 	bl	3418ad4c <__multadd>
3418a9b6:	4604      	mov	r4, r0
3418a9b8:	4680      	mov	r8, r0
3418a9ba:	9b02      	ldr	r3, [sp, #8]
3418a9bc:	3301      	adds	r3, #1
3418a9be:	9302      	str	r3, [sp, #8]
3418a9c0:	e775      	b.n	3418a8ae <_dtoa_r+0x8b6>
3418a9c2:	f000 f9c3 	bl	3418ad4c <__multadd>
3418a9c6:	4641      	mov	r1, r8
3418a9c8:	4604      	mov	r4, r0
3418a9ca:	2300      	movs	r3, #0
3418a9cc:	220a      	movs	r2, #10
3418a9ce:	4648      	mov	r0, r9
3418a9d0:	f000 f9bc 	bl	3418ad4c <__multadd>
3418a9d4:	4680      	mov	r8, r0
3418a9d6:	e7f0      	b.n	3418a9ba <_dtoa_r+0x9c2>
3418a9d8:	f1bb 0f00 	cmp.w	fp, #0
3418a9dc:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418a9e0:	f107 0201 	add.w	r2, r7, #1
3418a9e4:	46a0      	mov	r8, r4
3418a9e6:	bfd8      	it	le
3418a9e8:	2500      	movle	r5, #0
3418a9ea:	2400      	movs	r4, #0
3418a9ec:	4415      	add	r5, r2
3418a9ee:	2201      	movs	r2, #1
3418a9f0:	9901      	ldr	r1, [sp, #4]
3418a9f2:	4648      	mov	r0, r9
3418a9f4:	f000 fb5a 	bl	3418b0ac <__lshift>
3418a9f8:	4631      	mov	r1, r6
3418a9fa:	9001      	str	r0, [sp, #4]
3418a9fc:	f000 fbc2 	bl	3418b184 <__mcmp>
3418aa00:	2800      	cmp	r0, #0
3418aa02:	dcac      	bgt.n	3418a95e <_dtoa_r+0x966>
3418aa04:	d102      	bne.n	3418aa0c <_dtoa_r+0xa14>
3418aa06:	f01a 0f01 	tst.w	sl, #1
3418aa0a:	d1a8      	bne.n	3418a95e <_dtoa_r+0x966>
3418aa0c:	462b      	mov	r3, r5
3418aa0e:	461d      	mov	r5, r3
3418aa10:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418aa14:	2a30      	cmp	r2, #48	@ 0x30
3418aa16:	d0fa      	beq.n	3418aa0e <_dtoa_r+0xa16>
3418aa18:	e4e1      	b.n	3418a3de <_dtoa_r+0x3e6>
3418aa1a:	429f      	cmp	r7, r3
3418aa1c:	d1a0      	bne.n	3418a960 <_dtoa_r+0x968>
3418aa1e:	9b03      	ldr	r3, [sp, #12]
3418aa20:	3301      	adds	r3, #1
3418aa22:	9303      	str	r3, [sp, #12]
3418aa24:	2331      	movs	r3, #49	@ 0x31
3418aa26:	703b      	strb	r3, [r7, #0]
3418aa28:	e4d9      	b.n	3418a3de <_dtoa_r+0x3e6>
3418aa2a:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418aa2c:	4f16      	ldr	r7, [pc, #88]	@ (3418aa88 <_dtoa_r+0xa90>)
3418aa2e:	b11b      	cbz	r3, 3418aa38 <_dtoa_r+0xa40>
3418aa30:	f107 0308 	add.w	r3, r7, #8
3418aa34:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418aa36:	6013      	str	r3, [r2, #0]
3418aa38:	4638      	mov	r0, r7
3418aa3a:	b011      	add	sp, #68	@ 0x44
3418aa3c:	ecbd 8b02 	vpop	{d8}
3418aa40:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418aa44:	9b05      	ldr	r3, [sp, #20]
3418aa46:	2b01      	cmp	r3, #1
3418aa48:	f77f ae29 	ble.w	3418a69e <_dtoa_r+0x6a6>
3418aa4c:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418aa4e:	930b      	str	r3, [sp, #44]	@ 0x2c
3418aa50:	2001      	movs	r0, #1
3418aa52:	e649      	b.n	3418a6e8 <_dtoa_r+0x6f0>
3418aa54:	f1bb 0f00 	cmp.w	fp, #0
3418aa58:	f77f aed5 	ble.w	3418a806 <_dtoa_r+0x80e>
3418aa5c:	463d      	mov	r5, r7
3418aa5e:	4631      	mov	r1, r6
3418aa60:	9801      	ldr	r0, [sp, #4]
3418aa62:	f7ff fa3b 	bl	34189edc <quorem>
3418aa66:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418aa6a:	f805 ab01 	strb.w	sl, [r5], #1
3418aa6e:	1bea      	subs	r2, r5, r7
3418aa70:	4593      	cmp	fp, r2
3418aa72:	ddb1      	ble.n	3418a9d8 <_dtoa_r+0x9e0>
3418aa74:	2300      	movs	r3, #0
3418aa76:	220a      	movs	r2, #10
3418aa78:	9901      	ldr	r1, [sp, #4]
3418aa7a:	4648      	mov	r0, r9
3418aa7c:	f000 f966 	bl	3418ad4c <__multadd>
3418aa80:	9001      	str	r0, [sp, #4]
3418aa82:	e7ec      	b.n	3418aa5e <_dtoa_r+0xa66>
3418aa84:	3418bd50 	.word	0x3418bd50
3418aa88:	3418bcd4 	.word	0x3418bcd4

3418aa8c <_free_r>:
3418aa8c:	b538      	push	{r3, r4, r5, lr}
3418aa8e:	4605      	mov	r5, r0
3418aa90:	2900      	cmp	r1, #0
3418aa92:	d041      	beq.n	3418ab18 <_free_r+0x8c>
3418aa94:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418aa98:	1f0c      	subs	r4, r1, #4
3418aa9a:	2b00      	cmp	r3, #0
3418aa9c:	bfb8      	it	lt
3418aa9e:	18e4      	addlt	r4, r4, r3
3418aaa0:	f000 f8e8 	bl	3418ac74 <__malloc_lock>
3418aaa4:	4a1d      	ldr	r2, [pc, #116]	@ (3418ab1c <_free_r+0x90>)
3418aaa6:	6813      	ldr	r3, [r2, #0]
3418aaa8:	b933      	cbnz	r3, 3418aab8 <_free_r+0x2c>
3418aaaa:	6063      	str	r3, [r4, #4]
3418aaac:	6014      	str	r4, [r2, #0]
3418aaae:	4628      	mov	r0, r5
3418aab0:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418aab4:	f000 b8e4 	b.w	3418ac80 <__malloc_unlock>
3418aab8:	42a3      	cmp	r3, r4
3418aaba:	d908      	bls.n	3418aace <_free_r+0x42>
3418aabc:	6820      	ldr	r0, [r4, #0]
3418aabe:	1821      	adds	r1, r4, r0
3418aac0:	428b      	cmp	r3, r1
3418aac2:	bf01      	itttt	eq
3418aac4:	6819      	ldreq	r1, [r3, #0]
3418aac6:	685b      	ldreq	r3, [r3, #4]
3418aac8:	1809      	addeq	r1, r1, r0
3418aaca:	6021      	streq	r1, [r4, #0]
3418aacc:	e7ed      	b.n	3418aaaa <_free_r+0x1e>
3418aace:	461a      	mov	r2, r3
3418aad0:	685b      	ldr	r3, [r3, #4]
3418aad2:	b10b      	cbz	r3, 3418aad8 <_free_r+0x4c>
3418aad4:	42a3      	cmp	r3, r4
3418aad6:	d9fa      	bls.n	3418aace <_free_r+0x42>
3418aad8:	6811      	ldr	r1, [r2, #0]
3418aada:	1850      	adds	r0, r2, r1
3418aadc:	42a0      	cmp	r0, r4
3418aade:	d10b      	bne.n	3418aaf8 <_free_r+0x6c>
3418aae0:	6820      	ldr	r0, [r4, #0]
3418aae2:	4401      	add	r1, r0
3418aae4:	1850      	adds	r0, r2, r1
3418aae6:	6011      	str	r1, [r2, #0]
3418aae8:	4283      	cmp	r3, r0
3418aaea:	d1e0      	bne.n	3418aaae <_free_r+0x22>
3418aaec:	6818      	ldr	r0, [r3, #0]
3418aaee:	685b      	ldr	r3, [r3, #4]
3418aaf0:	4408      	add	r0, r1
3418aaf2:	6053      	str	r3, [r2, #4]
3418aaf4:	6010      	str	r0, [r2, #0]
3418aaf6:	e7da      	b.n	3418aaae <_free_r+0x22>
3418aaf8:	d902      	bls.n	3418ab00 <_free_r+0x74>
3418aafa:	230c      	movs	r3, #12
3418aafc:	602b      	str	r3, [r5, #0]
3418aafe:	e7d6      	b.n	3418aaae <_free_r+0x22>
3418ab00:	6820      	ldr	r0, [r4, #0]
3418ab02:	1821      	adds	r1, r4, r0
3418ab04:	428b      	cmp	r3, r1
3418ab06:	bf02      	ittt	eq
3418ab08:	6819      	ldreq	r1, [r3, #0]
3418ab0a:	685b      	ldreq	r3, [r3, #4]
3418ab0c:	1809      	addeq	r1, r1, r0
3418ab0e:	6063      	str	r3, [r4, #4]
3418ab10:	bf08      	it	eq
3418ab12:	6021      	streq	r1, [r4, #0]
3418ab14:	6054      	str	r4, [r2, #4]
3418ab16:	e7ca      	b.n	3418aaae <_free_r+0x22>
3418ab18:	bd38      	pop	{r3, r4, r5, pc}
3418ab1a:	bf00      	nop
3418ab1c:	341c7f70 	.word	0x341c7f70

3418ab20 <malloc>:
3418ab20:	4b02      	ldr	r3, [pc, #8]	@ (3418ab2c <malloc+0xc>)
3418ab22:	4601      	mov	r1, r0
3418ab24:	6818      	ldr	r0, [r3, #0]
3418ab26:	f000 b825 	b.w	3418ab74 <_malloc_r>
3418ab2a:	bf00      	nop
3418ab2c:	341c0a10 	.word	0x341c0a10

3418ab30 <sbrk_aligned>:
3418ab30:	b570      	push	{r4, r5, r6, lr}
3418ab32:	4e0f      	ldr	r6, [pc, #60]	@ (3418ab70 <sbrk_aligned+0x40>)
3418ab34:	460c      	mov	r4, r1
3418ab36:	4605      	mov	r5, r0
3418ab38:	6831      	ldr	r1, [r6, #0]
3418ab3a:	b911      	cbnz	r1, 3418ab42 <sbrk_aligned+0x12>
3418ab3c:	f000 fe98 	bl	3418b870 <_sbrk_r>
3418ab40:	6030      	str	r0, [r6, #0]
3418ab42:	4621      	mov	r1, r4
3418ab44:	4628      	mov	r0, r5
3418ab46:	f000 fe93 	bl	3418b870 <_sbrk_r>
3418ab4a:	1c43      	adds	r3, r0, #1
3418ab4c:	d103      	bne.n	3418ab56 <sbrk_aligned+0x26>
3418ab4e:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418ab52:	4620      	mov	r0, r4
3418ab54:	bd70      	pop	{r4, r5, r6, pc}
3418ab56:	1cc4      	adds	r4, r0, #3
3418ab58:	f024 0403 	bic.w	r4, r4, #3
3418ab5c:	42a0      	cmp	r0, r4
3418ab5e:	d0f8      	beq.n	3418ab52 <sbrk_aligned+0x22>
3418ab60:	1a21      	subs	r1, r4, r0
3418ab62:	4628      	mov	r0, r5
3418ab64:	f000 fe84 	bl	3418b870 <_sbrk_r>
3418ab68:	3001      	adds	r0, #1
3418ab6a:	d1f2      	bne.n	3418ab52 <sbrk_aligned+0x22>
3418ab6c:	e7ef      	b.n	3418ab4e <sbrk_aligned+0x1e>
3418ab6e:	bf00      	nop
3418ab70:	341c7f6c 	.word	0x341c7f6c

3418ab74 <_malloc_r>:
3418ab74:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418ab78:	1ccd      	adds	r5, r1, #3
3418ab7a:	4606      	mov	r6, r0
3418ab7c:	f025 0503 	bic.w	r5, r5, #3
3418ab80:	3508      	adds	r5, #8
3418ab82:	2d0c      	cmp	r5, #12
3418ab84:	bf38      	it	cc
3418ab86:	250c      	movcc	r5, #12
3418ab88:	2d00      	cmp	r5, #0
3418ab8a:	db01      	blt.n	3418ab90 <_malloc_r+0x1c>
3418ab8c:	42a9      	cmp	r1, r5
3418ab8e:	d904      	bls.n	3418ab9a <_malloc_r+0x26>
3418ab90:	230c      	movs	r3, #12
3418ab92:	6033      	str	r3, [r6, #0]
3418ab94:	2000      	movs	r0, #0
3418ab96:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418ab9a:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418ac70 <_malloc_r+0xfc>
3418ab9e:	f000 f869 	bl	3418ac74 <__malloc_lock>
3418aba2:	f8d8 3000 	ldr.w	r3, [r8]
3418aba6:	461c      	mov	r4, r3
3418aba8:	bb44      	cbnz	r4, 3418abfc <_malloc_r+0x88>
3418abaa:	4629      	mov	r1, r5
3418abac:	4630      	mov	r0, r6
3418abae:	f7ff ffbf 	bl	3418ab30 <sbrk_aligned>
3418abb2:	1c43      	adds	r3, r0, #1
3418abb4:	4604      	mov	r4, r0
3418abb6:	d158      	bne.n	3418ac6a <_malloc_r+0xf6>
3418abb8:	f8d8 4000 	ldr.w	r4, [r8]
3418abbc:	4627      	mov	r7, r4
3418abbe:	2f00      	cmp	r7, #0
3418abc0:	d143      	bne.n	3418ac4a <_malloc_r+0xd6>
3418abc2:	2c00      	cmp	r4, #0
3418abc4:	d04b      	beq.n	3418ac5e <_malloc_r+0xea>
3418abc6:	6823      	ldr	r3, [r4, #0]
3418abc8:	4639      	mov	r1, r7
3418abca:	4630      	mov	r0, r6
3418abcc:	eb04 0903 	add.w	r9, r4, r3
3418abd0:	f000 fe4e 	bl	3418b870 <_sbrk_r>
3418abd4:	4581      	cmp	r9, r0
3418abd6:	d142      	bne.n	3418ac5e <_malloc_r+0xea>
3418abd8:	6821      	ldr	r1, [r4, #0]
3418abda:	4630      	mov	r0, r6
3418abdc:	1a6d      	subs	r5, r5, r1
3418abde:	4629      	mov	r1, r5
3418abe0:	f7ff ffa6 	bl	3418ab30 <sbrk_aligned>
3418abe4:	3001      	adds	r0, #1
3418abe6:	d03a      	beq.n	3418ac5e <_malloc_r+0xea>
3418abe8:	6823      	ldr	r3, [r4, #0]
3418abea:	442b      	add	r3, r5
3418abec:	6023      	str	r3, [r4, #0]
3418abee:	f8d8 3000 	ldr.w	r3, [r8]
3418abf2:	685a      	ldr	r2, [r3, #4]
3418abf4:	bb62      	cbnz	r2, 3418ac50 <_malloc_r+0xdc>
3418abf6:	f8c8 7000 	str.w	r7, [r8]
3418abfa:	e00f      	b.n	3418ac1c <_malloc_r+0xa8>
3418abfc:	6822      	ldr	r2, [r4, #0]
3418abfe:	1b52      	subs	r2, r2, r5
3418ac00:	d420      	bmi.n	3418ac44 <_malloc_r+0xd0>
3418ac02:	2a0b      	cmp	r2, #11
3418ac04:	d917      	bls.n	3418ac36 <_malloc_r+0xc2>
3418ac06:	1961      	adds	r1, r4, r5
3418ac08:	42a3      	cmp	r3, r4
3418ac0a:	6025      	str	r5, [r4, #0]
3418ac0c:	bf18      	it	ne
3418ac0e:	6059      	strne	r1, [r3, #4]
3418ac10:	6863      	ldr	r3, [r4, #4]
3418ac12:	bf08      	it	eq
3418ac14:	f8c8 1000 	streq.w	r1, [r8]
3418ac18:	5162      	str	r2, [r4, r5]
3418ac1a:	604b      	str	r3, [r1, #4]
3418ac1c:	4630      	mov	r0, r6
3418ac1e:	f000 f82f 	bl	3418ac80 <__malloc_unlock>
3418ac22:	f104 000b 	add.w	r0, r4, #11
3418ac26:	1d23      	adds	r3, r4, #4
3418ac28:	f020 0007 	bic.w	r0, r0, #7
3418ac2c:	1ac2      	subs	r2, r0, r3
3418ac2e:	bf1c      	itt	ne
3418ac30:	1a1b      	subne	r3, r3, r0
3418ac32:	50a3      	strne	r3, [r4, r2]
3418ac34:	e7af      	b.n	3418ab96 <_malloc_r+0x22>
3418ac36:	6862      	ldr	r2, [r4, #4]
3418ac38:	42a3      	cmp	r3, r4
3418ac3a:	bf0c      	ite	eq
3418ac3c:	f8c8 2000 	streq.w	r2, [r8]
3418ac40:	605a      	strne	r2, [r3, #4]
3418ac42:	e7eb      	b.n	3418ac1c <_malloc_r+0xa8>
3418ac44:	4623      	mov	r3, r4
3418ac46:	6864      	ldr	r4, [r4, #4]
3418ac48:	e7ae      	b.n	3418aba8 <_malloc_r+0x34>
3418ac4a:	463c      	mov	r4, r7
3418ac4c:	687f      	ldr	r7, [r7, #4]
3418ac4e:	e7b6      	b.n	3418abbe <_malloc_r+0x4a>
3418ac50:	461a      	mov	r2, r3
3418ac52:	685b      	ldr	r3, [r3, #4]
3418ac54:	42a3      	cmp	r3, r4
3418ac56:	d1fb      	bne.n	3418ac50 <_malloc_r+0xdc>
3418ac58:	2300      	movs	r3, #0
3418ac5a:	6053      	str	r3, [r2, #4]
3418ac5c:	e7de      	b.n	3418ac1c <_malloc_r+0xa8>
3418ac5e:	230c      	movs	r3, #12
3418ac60:	4630      	mov	r0, r6
3418ac62:	6033      	str	r3, [r6, #0]
3418ac64:	f000 f80c 	bl	3418ac80 <__malloc_unlock>
3418ac68:	e794      	b.n	3418ab94 <_malloc_r+0x20>
3418ac6a:	6005      	str	r5, [r0, #0]
3418ac6c:	e7d6      	b.n	3418ac1c <_malloc_r+0xa8>
3418ac6e:	bf00      	nop
3418ac70:	341c7f70 	.word	0x341c7f70

3418ac74 <__malloc_lock>:
3418ac74:	4801      	ldr	r0, [pc, #4]	@ (3418ac7c <__malloc_lock+0x8>)
3418ac76:	f7ff b914 	b.w	34189ea2 <__retarget_lock_acquire_recursive>
3418ac7a:	bf00      	nop
3418ac7c:	341c7f68 	.word	0x341c7f68

3418ac80 <__malloc_unlock>:
3418ac80:	4801      	ldr	r0, [pc, #4]	@ (3418ac88 <__malloc_unlock+0x8>)
3418ac82:	f7ff b90f 	b.w	34189ea4 <__retarget_lock_release_recursive>
3418ac86:	bf00      	nop
3418ac88:	341c7f68 	.word	0x341c7f68

3418ac8c <_Balloc>:
3418ac8c:	b570      	push	{r4, r5, r6, lr}
3418ac8e:	69c4      	ldr	r4, [r0, #28]
3418ac90:	4605      	mov	r5, r0
3418ac92:	460e      	mov	r6, r1
3418ac94:	b984      	cbnz	r4, 3418acb8 <_Balloc+0x2c>
3418ac96:	2010      	movs	r0, #16
3418ac98:	f7ff ff42 	bl	3418ab20 <malloc>
3418ac9c:	4604      	mov	r4, r0
3418ac9e:	61e8      	str	r0, [r5, #28]
3418aca0:	b928      	cbnz	r0, 3418acae <_Balloc+0x22>
3418aca2:	4602      	mov	r2, r0
3418aca4:	4b16      	ldr	r3, [pc, #88]	@ (3418ad00 <_Balloc+0x74>)
3418aca6:	216b      	movs	r1, #107	@ 0x6b
3418aca8:	4816      	ldr	r0, [pc, #88]	@ (3418ad04 <_Balloc+0x78>)
3418acaa:	f000 fdf1 	bl	3418b890 <__assert_func>
3418acae:	2300      	movs	r3, #0
3418acb0:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418acb4:	6003      	str	r3, [r0, #0]
3418acb6:	60c3      	str	r3, [r0, #12]
3418acb8:	68e3      	ldr	r3, [r4, #12]
3418acba:	b953      	cbnz	r3, 3418acd2 <_Balloc+0x46>
3418acbc:	2221      	movs	r2, #33	@ 0x21
3418acbe:	2104      	movs	r1, #4
3418acc0:	4628      	mov	r0, r5
3418acc2:	f000 fe03 	bl	3418b8cc <_calloc_r>
3418acc6:	69eb      	ldr	r3, [r5, #28]
3418acc8:	60e0      	str	r0, [r4, #12]
3418acca:	68db      	ldr	r3, [r3, #12]
3418accc:	b90b      	cbnz	r3, 3418acd2 <_Balloc+0x46>
3418acce:	2000      	movs	r0, #0
3418acd0:	bd70      	pop	{r4, r5, r6, pc}
3418acd2:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418acd6:	b130      	cbz	r0, 3418ace6 <_Balloc+0x5a>
3418acd8:	6802      	ldr	r2, [r0, #0]
3418acda:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418acde:	2300      	movs	r3, #0
3418ace0:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418ace4:	e7f4      	b.n	3418acd0 <_Balloc+0x44>
3418ace6:	2101      	movs	r1, #1
3418ace8:	4628      	mov	r0, r5
3418acea:	fa01 f406 	lsl.w	r4, r1, r6
3418acee:	1d62      	adds	r2, r4, #5
3418acf0:	0092      	lsls	r2, r2, #2
3418acf2:	f000 fdeb 	bl	3418b8cc <_calloc_r>
3418acf6:	2800      	cmp	r0, #0
3418acf8:	d0e9      	beq.n	3418acce <_Balloc+0x42>
3418acfa:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418acfe:	e7ee      	b.n	3418acde <_Balloc+0x52>
3418ad00:	3418bce1 	.word	0x3418bce1
3418ad04:	3418bd61 	.word	0x3418bd61

3418ad08 <_Bfree>:
3418ad08:	b570      	push	{r4, r5, r6, lr}
3418ad0a:	69c6      	ldr	r6, [r0, #28]
3418ad0c:	4605      	mov	r5, r0
3418ad0e:	460c      	mov	r4, r1
3418ad10:	b976      	cbnz	r6, 3418ad30 <_Bfree+0x28>
3418ad12:	2010      	movs	r0, #16
3418ad14:	f7ff ff04 	bl	3418ab20 <malloc>
3418ad18:	4602      	mov	r2, r0
3418ad1a:	61e8      	str	r0, [r5, #28]
3418ad1c:	b920      	cbnz	r0, 3418ad28 <_Bfree+0x20>
3418ad1e:	4b09      	ldr	r3, [pc, #36]	@ (3418ad44 <_Bfree+0x3c>)
3418ad20:	218f      	movs	r1, #143	@ 0x8f
3418ad22:	4809      	ldr	r0, [pc, #36]	@ (3418ad48 <_Bfree+0x40>)
3418ad24:	f000 fdb4 	bl	3418b890 <__assert_func>
3418ad28:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418ad2c:	6006      	str	r6, [r0, #0]
3418ad2e:	60c6      	str	r6, [r0, #12]
3418ad30:	b13c      	cbz	r4, 3418ad42 <_Bfree+0x3a>
3418ad32:	69eb      	ldr	r3, [r5, #28]
3418ad34:	6862      	ldr	r2, [r4, #4]
3418ad36:	68db      	ldr	r3, [r3, #12]
3418ad38:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418ad3c:	6021      	str	r1, [r4, #0]
3418ad3e:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418ad42:	bd70      	pop	{r4, r5, r6, pc}
3418ad44:	3418bce1 	.word	0x3418bce1
3418ad48:	3418bd61 	.word	0x3418bd61

3418ad4c <__multadd>:
3418ad4c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418ad50:	f101 0c14 	add.w	ip, r1, #20
3418ad54:	4607      	mov	r7, r0
3418ad56:	460c      	mov	r4, r1
3418ad58:	461e      	mov	r6, r3
3418ad5a:	690d      	ldr	r5, [r1, #16]
3418ad5c:	2000      	movs	r0, #0
3418ad5e:	f8dc 3000 	ldr.w	r3, [ip]
3418ad62:	3001      	adds	r0, #1
3418ad64:	b299      	uxth	r1, r3
3418ad66:	4285      	cmp	r5, r0
3418ad68:	fb02 6101 	mla	r1, r2, r1, r6
3418ad6c:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418ad70:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418ad74:	b289      	uxth	r1, r1
3418ad76:	fb02 3306 	mla	r3, r2, r6, r3
3418ad7a:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418ad7e:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418ad82:	f84c 1b04 	str.w	r1, [ip], #4
3418ad86:	dcea      	bgt.n	3418ad5e <__multadd+0x12>
3418ad88:	b30e      	cbz	r6, 3418adce <__multadd+0x82>
3418ad8a:	68a3      	ldr	r3, [r4, #8]
3418ad8c:	42ab      	cmp	r3, r5
3418ad8e:	dc19      	bgt.n	3418adc4 <__multadd+0x78>
3418ad90:	6861      	ldr	r1, [r4, #4]
3418ad92:	4638      	mov	r0, r7
3418ad94:	3101      	adds	r1, #1
3418ad96:	f7ff ff79 	bl	3418ac8c <_Balloc>
3418ad9a:	4680      	mov	r8, r0
3418ad9c:	b928      	cbnz	r0, 3418adaa <__multadd+0x5e>
3418ad9e:	4602      	mov	r2, r0
3418ada0:	4b0c      	ldr	r3, [pc, #48]	@ (3418add4 <__multadd+0x88>)
3418ada2:	21ba      	movs	r1, #186	@ 0xba
3418ada4:	480c      	ldr	r0, [pc, #48]	@ (3418add8 <__multadd+0x8c>)
3418ada6:	f000 fd73 	bl	3418b890 <__assert_func>
3418adaa:	6922      	ldr	r2, [r4, #16]
3418adac:	f104 010c 	add.w	r1, r4, #12
3418adb0:	300c      	adds	r0, #12
3418adb2:	3202      	adds	r2, #2
3418adb4:	0092      	lsls	r2, r2, #2
3418adb6:	f7ff f884 	bl	34189ec2 <memcpy>
3418adba:	4621      	mov	r1, r4
3418adbc:	4644      	mov	r4, r8
3418adbe:	4638      	mov	r0, r7
3418adc0:	f7ff ffa2 	bl	3418ad08 <_Bfree>
3418adc4:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418adc8:	3501      	adds	r5, #1
3418adca:	615e      	str	r6, [r3, #20]
3418adcc:	6125      	str	r5, [r4, #16]
3418adce:	4620      	mov	r0, r4
3418add0:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418add4:	3418bd50 	.word	0x3418bd50
3418add8:	3418bd61 	.word	0x3418bd61

3418addc <__hi0bits>:
3418addc:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418ade0:	4603      	mov	r3, r0
3418ade2:	bf36      	itet	cc
3418ade4:	0403      	lslcc	r3, r0, #16
3418ade6:	2000      	movcs	r0, #0
3418ade8:	2010      	movcc	r0, #16
3418adea:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418adee:	bf3c      	itt	cc
3418adf0:	021b      	lslcc	r3, r3, #8
3418adf2:	3008      	addcc	r0, #8
3418adf4:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418adf8:	bf3c      	itt	cc
3418adfa:	011b      	lslcc	r3, r3, #4
3418adfc:	3004      	addcc	r0, #4
3418adfe:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418ae02:	bf3c      	itt	cc
3418ae04:	009b      	lslcc	r3, r3, #2
3418ae06:	3002      	addcc	r0, #2
3418ae08:	2b00      	cmp	r3, #0
3418ae0a:	db05      	blt.n	3418ae18 <__hi0bits+0x3c>
3418ae0c:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418ae10:	f100 0001 	add.w	r0, r0, #1
3418ae14:	bf08      	it	eq
3418ae16:	2020      	moveq	r0, #32
3418ae18:	4770      	bx	lr

3418ae1a <__lo0bits>:
3418ae1a:	6803      	ldr	r3, [r0, #0]
3418ae1c:	4602      	mov	r2, r0
3418ae1e:	f013 0007 	ands.w	r0, r3, #7
3418ae22:	d00b      	beq.n	3418ae3c <__lo0bits+0x22>
3418ae24:	07d9      	lsls	r1, r3, #31
3418ae26:	d421      	bmi.n	3418ae6c <__lo0bits+0x52>
3418ae28:	0798      	lsls	r0, r3, #30
3418ae2a:	bf47      	ittee	mi
3418ae2c:	085b      	lsrmi	r3, r3, #1
3418ae2e:	2001      	movmi	r0, #1
3418ae30:	089b      	lsrpl	r3, r3, #2
3418ae32:	2002      	movpl	r0, #2
3418ae34:	bf4c      	ite	mi
3418ae36:	6013      	strmi	r3, [r2, #0]
3418ae38:	6013      	strpl	r3, [r2, #0]
3418ae3a:	4770      	bx	lr
3418ae3c:	b299      	uxth	r1, r3
3418ae3e:	b909      	cbnz	r1, 3418ae44 <__lo0bits+0x2a>
3418ae40:	0c1b      	lsrs	r3, r3, #16
3418ae42:	2010      	movs	r0, #16
3418ae44:	b2d9      	uxtb	r1, r3
3418ae46:	b909      	cbnz	r1, 3418ae4c <__lo0bits+0x32>
3418ae48:	3008      	adds	r0, #8
3418ae4a:	0a1b      	lsrs	r3, r3, #8
3418ae4c:	0719      	lsls	r1, r3, #28
3418ae4e:	bf04      	itt	eq
3418ae50:	091b      	lsreq	r3, r3, #4
3418ae52:	3004      	addeq	r0, #4
3418ae54:	0799      	lsls	r1, r3, #30
3418ae56:	bf04      	itt	eq
3418ae58:	089b      	lsreq	r3, r3, #2
3418ae5a:	3002      	addeq	r0, #2
3418ae5c:	07d9      	lsls	r1, r3, #31
3418ae5e:	d403      	bmi.n	3418ae68 <__lo0bits+0x4e>
3418ae60:	085b      	lsrs	r3, r3, #1
3418ae62:	f100 0001 	add.w	r0, r0, #1
3418ae66:	d003      	beq.n	3418ae70 <__lo0bits+0x56>
3418ae68:	6013      	str	r3, [r2, #0]
3418ae6a:	4770      	bx	lr
3418ae6c:	2000      	movs	r0, #0
3418ae6e:	4770      	bx	lr
3418ae70:	2020      	movs	r0, #32
3418ae72:	4770      	bx	lr

3418ae74 <__i2b>:
3418ae74:	b510      	push	{r4, lr}
3418ae76:	460c      	mov	r4, r1
3418ae78:	2101      	movs	r1, #1
3418ae7a:	f7ff ff07 	bl	3418ac8c <_Balloc>
3418ae7e:	4602      	mov	r2, r0
3418ae80:	b928      	cbnz	r0, 3418ae8e <__i2b+0x1a>
3418ae82:	4b05      	ldr	r3, [pc, #20]	@ (3418ae98 <__i2b+0x24>)
3418ae84:	f240 1145 	movw	r1, #325	@ 0x145
3418ae88:	4804      	ldr	r0, [pc, #16]	@ (3418ae9c <__i2b+0x28>)
3418ae8a:	f000 fd01 	bl	3418b890 <__assert_func>
3418ae8e:	2301      	movs	r3, #1
3418ae90:	6144      	str	r4, [r0, #20]
3418ae92:	6103      	str	r3, [r0, #16]
3418ae94:	bd10      	pop	{r4, pc}
3418ae96:	bf00      	nop
3418ae98:	3418bd50 	.word	0x3418bd50
3418ae9c:	3418bd61 	.word	0x3418bd61

3418aea0 <__multiply>:
3418aea0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418aea4:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418aea8:	b085      	sub	sp, #20
3418aeaa:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418aeae:	4688      	mov	r8, r1
3418aeb0:	4614      	mov	r4, r2
3418aeb2:	45d1      	cmp	r9, sl
3418aeb4:	db04      	blt.n	3418aec0 <__multiply+0x20>
3418aeb6:	4653      	mov	r3, sl
3418aeb8:	460c      	mov	r4, r1
3418aeba:	46ca      	mov	sl, r9
3418aebc:	4690      	mov	r8, r2
3418aebe:	4699      	mov	r9, r3
3418aec0:	eb0a 0609 	add.w	r6, sl, r9
3418aec4:	68a3      	ldr	r3, [r4, #8]
3418aec6:	6861      	ldr	r1, [r4, #4]
3418aec8:	42b3      	cmp	r3, r6
3418aeca:	bfb8      	it	lt
3418aecc:	3101      	addlt	r1, #1
3418aece:	f7ff fedd 	bl	3418ac8c <_Balloc>
3418aed2:	b930      	cbnz	r0, 3418aee2 <__multiply+0x42>
3418aed4:	4602      	mov	r2, r0
3418aed6:	4b45      	ldr	r3, [pc, #276]	@ (3418afec <__multiply+0x14c>)
3418aed8:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418aedc:	4844      	ldr	r0, [pc, #272]	@ (3418aff0 <__multiply+0x150>)
3418aede:	f000 fcd7 	bl	3418b890 <__assert_func>
3418aee2:	f100 0514 	add.w	r5, r0, #20
3418aee6:	2200      	movs	r2, #0
3418aee8:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418aeec:	462b      	mov	r3, r5
3418aeee:	42bb      	cmp	r3, r7
3418aef0:	d31f      	bcc.n	3418af32 <__multiply+0x92>
3418aef2:	f104 0c14 	add.w	ip, r4, #20
3418aef6:	f108 0114 	add.w	r1, r8, #20
3418aefa:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418aefe:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418af02:	9202      	str	r2, [sp, #8]
3418af04:	1b1a      	subs	r2, r3, r4
3418af06:	3415      	adds	r4, #21
3418af08:	3a15      	subs	r2, #21
3418af0a:	f022 0203 	bic.w	r2, r2, #3
3418af0e:	429c      	cmp	r4, r3
3418af10:	bf88      	it	hi
3418af12:	2200      	movhi	r2, #0
3418af14:	9201      	str	r2, [sp, #4]
3418af16:	9a02      	ldr	r2, [sp, #8]
3418af18:	9103      	str	r1, [sp, #12]
3418af1a:	428a      	cmp	r2, r1
3418af1c:	d80c      	bhi.n	3418af38 <__multiply+0x98>
3418af1e:	2e00      	cmp	r6, #0
3418af20:	dd03      	ble.n	3418af2a <__multiply+0x8a>
3418af22:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418af26:	2b00      	cmp	r3, #0
3418af28:	d05d      	beq.n	3418afe6 <__multiply+0x146>
3418af2a:	6106      	str	r6, [r0, #16]
3418af2c:	b005      	add	sp, #20
3418af2e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418af32:	f843 2b04 	str.w	r2, [r3], #4
3418af36:	e7da      	b.n	3418aeee <__multiply+0x4e>
3418af38:	f8b1 a000 	ldrh.w	sl, [r1]
3418af3c:	f1ba 0f00 	cmp.w	sl, #0
3418af40:	d024      	beq.n	3418af8c <__multiply+0xec>
3418af42:	46e0      	mov	r8, ip
3418af44:	46a9      	mov	r9, r5
3418af46:	f04f 0e00 	mov.w	lr, #0
3418af4a:	f858 2b04 	ldr.w	r2, [r8], #4
3418af4e:	f8d9 4000 	ldr.w	r4, [r9]
3418af52:	fa1f fb82 	uxth.w	fp, r2
3418af56:	4543      	cmp	r3, r8
3418af58:	b2a4      	uxth	r4, r4
3418af5a:	fb0a 440b 	mla	r4, sl, fp, r4
3418af5e:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418af62:	f8d9 2000 	ldr.w	r2, [r9]
3418af66:	4474      	add	r4, lr
3418af68:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418af6c:	fb0a e20b 	mla	r2, sl, fp, lr
3418af70:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418af74:	b2a4      	uxth	r4, r4
3418af76:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418af7a:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418af7e:	f849 4b04 	str.w	r4, [r9], #4
3418af82:	d8e2      	bhi.n	3418af4a <__multiply+0xaa>
3418af84:	9a01      	ldr	r2, [sp, #4]
3418af86:	18aa      	adds	r2, r5, r2
3418af88:	f8c2 e004 	str.w	lr, [r2, #4]
3418af8c:	9a03      	ldr	r2, [sp, #12]
3418af8e:	3104      	adds	r1, #4
3418af90:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418af94:	f1b8 0f00 	cmp.w	r8, #0
3418af98:	d023      	beq.n	3418afe2 <__multiply+0x142>
3418af9a:	682a      	ldr	r2, [r5, #0]
3418af9c:	46e6      	mov	lr, ip
3418af9e:	46aa      	mov	sl, r5
3418afa0:	f04f 0b00 	mov.w	fp, #0
3418afa4:	4691      	mov	r9, r2
3418afa6:	f8be 4000 	ldrh.w	r4, [lr]
3418afaa:	b292      	uxth	r2, r2
3418afac:	fb08 b404 	mla	r4, r8, r4, fp
3418afb0:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418afb4:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418afb8:	f84a 2b04 	str.w	r2, [sl], #4
3418afbc:	f85e 2b04 	ldr.w	r2, [lr], #4
3418afc0:	f8da 9000 	ldr.w	r9, [sl]
3418afc4:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418afc8:	4573      	cmp	r3, lr
3418afca:	fa1f f289 	uxth.w	r2, r9
3418afce:	fb08 220b 	mla	r2, r8, fp, r2
3418afd2:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418afd6:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418afda:	d8e4      	bhi.n	3418afa6 <__multiply+0x106>
3418afdc:	9c01      	ldr	r4, [sp, #4]
3418afde:	192c      	adds	r4, r5, r4
3418afe0:	6062      	str	r2, [r4, #4]
3418afe2:	3504      	adds	r5, #4
3418afe4:	e797      	b.n	3418af16 <__multiply+0x76>
3418afe6:	3e01      	subs	r6, #1
3418afe8:	e799      	b.n	3418af1e <__multiply+0x7e>
3418afea:	bf00      	nop
3418afec:	3418bd50 	.word	0x3418bd50
3418aff0:	3418bd61 	.word	0x3418bd61

3418aff4 <__pow5mult>:
3418aff4:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418aff8:	4617      	mov	r7, r2
3418affa:	f012 0203 	ands.w	r2, r2, #3
3418affe:	4680      	mov	r8, r0
3418b000:	460d      	mov	r5, r1
3418b002:	d007      	beq.n	3418b014 <__pow5mult+0x20>
3418b004:	3a01      	subs	r2, #1
3418b006:	4c26      	ldr	r4, [pc, #152]	@ (3418b0a0 <__pow5mult+0xac>)
3418b008:	2300      	movs	r3, #0
3418b00a:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418b00e:	f7ff fe9d 	bl	3418ad4c <__multadd>
3418b012:	4605      	mov	r5, r0
3418b014:	10bf      	asrs	r7, r7, #2
3418b016:	d03f      	beq.n	3418b098 <__pow5mult+0xa4>
3418b018:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418b01c:	b994      	cbnz	r4, 3418b044 <__pow5mult+0x50>
3418b01e:	2010      	movs	r0, #16
3418b020:	f7ff fd7e 	bl	3418ab20 <malloc>
3418b024:	4604      	mov	r4, r0
3418b026:	f8c8 001c 	str.w	r0, [r8, #28]
3418b02a:	b930      	cbnz	r0, 3418b03a <__pow5mult+0x46>
3418b02c:	4602      	mov	r2, r0
3418b02e:	4b1d      	ldr	r3, [pc, #116]	@ (3418b0a4 <__pow5mult+0xb0>)
3418b030:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418b034:	481c      	ldr	r0, [pc, #112]	@ (3418b0a8 <__pow5mult+0xb4>)
3418b036:	f000 fc2b 	bl	3418b890 <__assert_func>
3418b03a:	2300      	movs	r3, #0
3418b03c:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b040:	6003      	str	r3, [r0, #0]
3418b042:	60c3      	str	r3, [r0, #12]
3418b044:	68a6      	ldr	r6, [r4, #8]
3418b046:	b946      	cbnz	r6, 3418b05a <__pow5mult+0x66>
3418b048:	f240 2171 	movw	r1, #625	@ 0x271
3418b04c:	4640      	mov	r0, r8
3418b04e:	f7ff ff11 	bl	3418ae74 <__i2b>
3418b052:	2300      	movs	r3, #0
3418b054:	4606      	mov	r6, r0
3418b056:	60a0      	str	r0, [r4, #8]
3418b058:	6003      	str	r3, [r0, #0]
3418b05a:	462c      	mov	r4, r5
3418b05c:	f04f 0900 	mov.w	r9, #0
3418b060:	f007 0301 	and.w	r3, r7, #1
3418b064:	107f      	asrs	r7, r7, #1
3418b066:	b153      	cbz	r3, 3418b07e <__pow5mult+0x8a>
3418b068:	4629      	mov	r1, r5
3418b06a:	4632      	mov	r2, r6
3418b06c:	4640      	mov	r0, r8
3418b06e:	f7ff ff17 	bl	3418aea0 <__multiply>
3418b072:	4621      	mov	r1, r4
3418b074:	4605      	mov	r5, r0
3418b076:	4640      	mov	r0, r8
3418b078:	f7ff fe46 	bl	3418ad08 <_Bfree>
3418b07c:	b167      	cbz	r7, 3418b098 <__pow5mult+0xa4>
3418b07e:	6830      	ldr	r0, [r6, #0]
3418b080:	b938      	cbnz	r0, 3418b092 <__pow5mult+0x9e>
3418b082:	4632      	mov	r2, r6
3418b084:	4631      	mov	r1, r6
3418b086:	4640      	mov	r0, r8
3418b088:	f7ff ff0a 	bl	3418aea0 <__multiply>
3418b08c:	6030      	str	r0, [r6, #0]
3418b08e:	f8c0 9000 	str.w	r9, [r0]
3418b092:	4606      	mov	r6, r0
3418b094:	462c      	mov	r4, r5
3418b096:	e7e3      	b.n	3418b060 <__pow5mult+0x6c>
3418b098:	4628      	mov	r0, r5
3418b09a:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418b09e:	bf00      	nop
3418b0a0:	3418be14 	.word	0x3418be14
3418b0a4:	3418bce1 	.word	0x3418bce1
3418b0a8:	3418bd61 	.word	0x3418bd61

3418b0ac <__lshift>:
3418b0ac:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b0b0:	460c      	mov	r4, r1
3418b0b2:	4607      	mov	r7, r0
3418b0b4:	4615      	mov	r5, r2
3418b0b6:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418b0ba:	6923      	ldr	r3, [r4, #16]
3418b0bc:	6849      	ldr	r1, [r1, #4]
3418b0be:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418b0c2:	68a3      	ldr	r3, [r4, #8]
3418b0c4:	f108 0901 	add.w	r9, r8, #1
3418b0c8:	454b      	cmp	r3, r9
3418b0ca:	db0b      	blt.n	3418b0e4 <__lshift+0x38>
3418b0cc:	4638      	mov	r0, r7
3418b0ce:	f7ff fddd 	bl	3418ac8c <_Balloc>
3418b0d2:	4606      	mov	r6, r0
3418b0d4:	b948      	cbnz	r0, 3418b0ea <__lshift+0x3e>
3418b0d6:	4602      	mov	r2, r0
3418b0d8:	4b28      	ldr	r3, [pc, #160]	@ (3418b17c <__lshift+0xd0>)
3418b0da:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418b0de:	4828      	ldr	r0, [pc, #160]	@ (3418b180 <__lshift+0xd4>)
3418b0e0:	f000 fbd6 	bl	3418b890 <__assert_func>
3418b0e4:	3101      	adds	r1, #1
3418b0e6:	005b      	lsls	r3, r3, #1
3418b0e8:	e7ee      	b.n	3418b0c8 <__lshift+0x1c>
3418b0ea:	2300      	movs	r3, #0
3418b0ec:	f100 0c14 	add.w	ip, r0, #20
3418b0f0:	f100 0210 	add.w	r2, r0, #16
3418b0f4:	4619      	mov	r1, r3
3418b0f6:	4553      	cmp	r3, sl
3418b0f8:	db34      	blt.n	3418b164 <__lshift+0xb8>
3418b0fa:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418b0fe:	f104 0314 	add.w	r3, r4, #20
3418b102:	6922      	ldr	r2, [r4, #16]
3418b104:	f015 0e1f 	ands.w	lr, r5, #31
3418b108:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418b10c:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418b110:	4661      	mov	r1, ip
3418b112:	d02b      	beq.n	3418b16c <__lshift+0xc0>
3418b114:	f1ce 0a20 	rsb	sl, lr, #32
3418b118:	2500      	movs	r5, #0
3418b11a:	6818      	ldr	r0, [r3, #0]
3418b11c:	468b      	mov	fp, r1
3418b11e:	3104      	adds	r1, #4
3418b120:	fa00 f00e 	lsl.w	r0, r0, lr
3418b124:	4328      	orrs	r0, r5
3418b126:	f8cb 0000 	str.w	r0, [fp]
3418b12a:	f853 5b04 	ldr.w	r5, [r3], #4
3418b12e:	429a      	cmp	r2, r3
3418b130:	fa25 f50a 	lsr.w	r5, r5, sl
3418b134:	d8f1      	bhi.n	3418b11a <__lshift+0x6e>
3418b136:	1b13      	subs	r3, r2, r4
3418b138:	f104 0115 	add.w	r1, r4, #21
3418b13c:	3b15      	subs	r3, #21
3418b13e:	f023 0303 	bic.w	r3, r3, #3
3418b142:	428a      	cmp	r2, r1
3418b144:	bf38      	it	cc
3418b146:	2300      	movcc	r3, #0
3418b148:	449c      	add	ip, r3
3418b14a:	f8cc 5004 	str.w	r5, [ip, #4]
3418b14e:	b905      	cbnz	r5, 3418b152 <__lshift+0xa6>
3418b150:	46c1      	mov	r9, r8
3418b152:	4638      	mov	r0, r7
3418b154:	4621      	mov	r1, r4
3418b156:	f8c6 9010 	str.w	r9, [r6, #16]
3418b15a:	f7ff fdd5 	bl	3418ad08 <_Bfree>
3418b15e:	4630      	mov	r0, r6
3418b160:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b164:	3301      	adds	r3, #1
3418b166:	f842 1f04 	str.w	r1, [r2, #4]!
3418b16a:	e7c4      	b.n	3418b0f6 <__lshift+0x4a>
3418b16c:	f853 5b04 	ldr.w	r5, [r3], #4
3418b170:	3104      	adds	r1, #4
3418b172:	429a      	cmp	r2, r3
3418b174:	f841 5c04 	str.w	r5, [r1, #-4]
3418b178:	d8f8      	bhi.n	3418b16c <__lshift+0xc0>
3418b17a:	e7e9      	b.n	3418b150 <__lshift+0xa4>
3418b17c:	3418bd50 	.word	0x3418bd50
3418b180:	3418bd61 	.word	0x3418bd61

3418b184 <__mcmp>:
3418b184:	4603      	mov	r3, r0
3418b186:	690a      	ldr	r2, [r1, #16]
3418b188:	6900      	ldr	r0, [r0, #16]
3418b18a:	1a80      	subs	r0, r0, r2
3418b18c:	b530      	push	{r4, r5, lr}
3418b18e:	d10e      	bne.n	3418b1ae <__mcmp+0x2a>
3418b190:	3314      	adds	r3, #20
3418b192:	3114      	adds	r1, #20
3418b194:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418b198:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418b19c:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418b1a0:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418b1a4:	4295      	cmp	r5, r2
3418b1a6:	d003      	beq.n	3418b1b0 <__mcmp+0x2c>
3418b1a8:	d205      	bcs.n	3418b1b6 <__mcmp+0x32>
3418b1aa:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b1ae:	bd30      	pop	{r4, r5, pc}
3418b1b0:	42a3      	cmp	r3, r4
3418b1b2:	d3f3      	bcc.n	3418b19c <__mcmp+0x18>
3418b1b4:	e7fb      	b.n	3418b1ae <__mcmp+0x2a>
3418b1b6:	2001      	movs	r0, #1
3418b1b8:	e7f9      	b.n	3418b1ae <__mcmp+0x2a>
	...

3418b1bc <__mdiff>:
3418b1bc:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b1c0:	468a      	mov	sl, r1
3418b1c2:	4606      	mov	r6, r0
3418b1c4:	4611      	mov	r1, r2
3418b1c6:	4614      	mov	r4, r2
3418b1c8:	4650      	mov	r0, sl
3418b1ca:	f7ff ffdb 	bl	3418b184 <__mcmp>
3418b1ce:	1e05      	subs	r5, r0, #0
3418b1d0:	d112      	bne.n	3418b1f8 <__mdiff+0x3c>
3418b1d2:	4629      	mov	r1, r5
3418b1d4:	4630      	mov	r0, r6
3418b1d6:	f7ff fd59 	bl	3418ac8c <_Balloc>
3418b1da:	4602      	mov	r2, r0
3418b1dc:	b928      	cbnz	r0, 3418b1ea <__mdiff+0x2e>
3418b1de:	4b43      	ldr	r3, [pc, #268]	@ (3418b2ec <__mdiff+0x130>)
3418b1e0:	f240 2137 	movw	r1, #567	@ 0x237
3418b1e4:	4842      	ldr	r0, [pc, #264]	@ (3418b2f0 <__mdiff+0x134>)
3418b1e6:	f000 fb53 	bl	3418b890 <__assert_func>
3418b1ea:	2301      	movs	r3, #1
3418b1ec:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418b1f0:	4610      	mov	r0, r2
3418b1f2:	b003      	add	sp, #12
3418b1f4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b1f8:	bfbc      	itt	lt
3418b1fa:	4653      	movlt	r3, sl
3418b1fc:	46a2      	movlt	sl, r4
3418b1fe:	4630      	mov	r0, r6
3418b200:	bfb8      	it	lt
3418b202:	2501      	movlt	r5, #1
3418b204:	f8da 1004 	ldr.w	r1, [sl, #4]
3418b208:	bfb4      	ite	lt
3418b20a:	461c      	movlt	r4, r3
3418b20c:	2500      	movge	r5, #0
3418b20e:	f7ff fd3d 	bl	3418ac8c <_Balloc>
3418b212:	4602      	mov	r2, r0
3418b214:	b918      	cbnz	r0, 3418b21e <__mdiff+0x62>
3418b216:	4b35      	ldr	r3, [pc, #212]	@ (3418b2ec <__mdiff+0x130>)
3418b218:	f240 2145 	movw	r1, #581	@ 0x245
3418b21c:	e7e2      	b.n	3418b1e4 <__mdiff+0x28>
3418b21e:	f8da 7010 	ldr.w	r7, [sl, #16]
3418b222:	f10a 0914 	add.w	r9, sl, #20
3418b226:	f104 0e14 	add.w	lr, r4, #20
3418b22a:	6926      	ldr	r6, [r4, #16]
3418b22c:	60c5      	str	r5, [r0, #12]
3418b22e:	f100 0514 	add.w	r5, r0, #20
3418b232:	f10a 0310 	add.w	r3, sl, #16
3418b236:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418b23a:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418b23e:	46ab      	mov	fp, r5
3418b240:	f04f 0c00 	mov.w	ip, #0
3418b244:	9301      	str	r3, [sp, #4]
3418b246:	9b01      	ldr	r3, [sp, #4]
3418b248:	f85e 0b04 	ldr.w	r0, [lr], #4
3418b24c:	f853 af04 	ldr.w	sl, [r3, #4]!
3418b250:	4576      	cmp	r6, lr
3418b252:	9301      	str	r3, [sp, #4]
3418b254:	fa1f f38a 	uxth.w	r3, sl
3418b258:	4619      	mov	r1, r3
3418b25a:	b283      	uxth	r3, r0
3418b25c:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418b260:	eba1 0303 	sub.w	r3, r1, r3
3418b264:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418b268:	4463      	add	r3, ip
3418b26a:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418b26e:	b29b      	uxth	r3, r3
3418b270:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418b274:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418b278:	f84b 3b04 	str.w	r3, [fp], #4
3418b27c:	d8e3      	bhi.n	3418b246 <__mdiff+0x8a>
3418b27e:	1b33      	subs	r3, r6, r4
3418b280:	3415      	adds	r4, #21
3418b282:	3b15      	subs	r3, #21
3418b284:	f023 0303 	bic.w	r3, r3, #3
3418b288:	42a6      	cmp	r6, r4
3418b28a:	bf38      	it	cc
3418b28c:	2300      	movcc	r3, #0
3418b28e:	18e8      	adds	r0, r5, r3
3418b290:	444b      	add	r3, r9
3418b292:	eba5 0509 	sub.w	r5, r5, r9
3418b296:	1d1c      	adds	r4, r3, #4
3418b298:	3004      	adds	r0, #4
3418b29a:	4626      	mov	r6, r4
3418b29c:	4546      	cmp	r6, r8
3418b29e:	eb06 0e05 	add.w	lr, r6, r5
3418b2a2:	d30e      	bcc.n	3418b2c2 <__mdiff+0x106>
3418b2a4:	f108 0103 	add.w	r1, r8, #3
3418b2a8:	3301      	adds	r3, #1
3418b2aa:	1b09      	subs	r1, r1, r4
3418b2ac:	f021 0103 	bic.w	r1, r1, #3
3418b2b0:	4598      	cmp	r8, r3
3418b2b2:	bf38      	it	cc
3418b2b4:	2100      	movcc	r1, #0
3418b2b6:	4401      	add	r1, r0
3418b2b8:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418b2bc:	b1a3      	cbz	r3, 3418b2e8 <__mdiff+0x12c>
3418b2be:	6117      	str	r7, [r2, #16]
3418b2c0:	e796      	b.n	3418b1f0 <__mdiff+0x34>
3418b2c2:	f856 1b04 	ldr.w	r1, [r6], #4
3418b2c6:	46e2      	mov	sl, ip
3418b2c8:	fa1f fc81 	uxth.w	ip, r1
3418b2cc:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418b2d0:	4451      	add	r1, sl
3418b2d2:	44d4      	add	ip, sl
3418b2d4:	b289      	uxth	r1, r1
3418b2d6:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418b2da:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418b2de:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418b2e2:	f8ce 1000 	str.w	r1, [lr]
3418b2e6:	e7d9      	b.n	3418b29c <__mdiff+0xe0>
3418b2e8:	3f01      	subs	r7, #1
3418b2ea:	e7e5      	b.n	3418b2b8 <__mdiff+0xfc>
3418b2ec:	3418bd50 	.word	0x3418bd50
3418b2f0:	3418bd61 	.word	0x3418bd61

3418b2f4 <__d2b>:
3418b2f4:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418b2f8:	460f      	mov	r7, r1
3418b2fa:	2101      	movs	r1, #1
3418b2fc:	4616      	mov	r6, r2
3418b2fe:	ec59 8b10 	vmov	r8, r9, d0
3418b302:	f7ff fcc3 	bl	3418ac8c <_Balloc>
3418b306:	4604      	mov	r4, r0
3418b308:	b930      	cbnz	r0, 3418b318 <__d2b+0x24>
3418b30a:	4602      	mov	r2, r0
3418b30c:	4b23      	ldr	r3, [pc, #140]	@ (3418b39c <__d2b+0xa8>)
3418b30e:	f240 310f 	movw	r1, #783	@ 0x30f
3418b312:	4823      	ldr	r0, [pc, #140]	@ (3418b3a0 <__d2b+0xac>)
3418b314:	f000 fabc 	bl	3418b890 <__assert_func>
3418b318:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418b31c:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418b320:	b10d      	cbz	r5, 3418b326 <__d2b+0x32>
3418b322:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418b326:	9301      	str	r3, [sp, #4]
3418b328:	f1b8 0300 	subs.w	r3, r8, #0
3418b32c:	d023      	beq.n	3418b376 <__d2b+0x82>
3418b32e:	4668      	mov	r0, sp
3418b330:	9300      	str	r3, [sp, #0]
3418b332:	f7ff fd72 	bl	3418ae1a <__lo0bits>
3418b336:	9900      	ldr	r1, [sp, #0]
3418b338:	b1d8      	cbz	r0, 3418b372 <__d2b+0x7e>
3418b33a:	9a01      	ldr	r2, [sp, #4]
3418b33c:	f1c0 0320 	rsb	r3, r0, #32
3418b340:	fa02 f303 	lsl.w	r3, r2, r3
3418b344:	40c2      	lsrs	r2, r0
3418b346:	430b      	orrs	r3, r1
3418b348:	9201      	str	r2, [sp, #4]
3418b34a:	6163      	str	r3, [r4, #20]
3418b34c:	9b01      	ldr	r3, [sp, #4]
3418b34e:	2b00      	cmp	r3, #0
3418b350:	61a3      	str	r3, [r4, #24]
3418b352:	bf0c      	ite	eq
3418b354:	2201      	moveq	r2, #1
3418b356:	2202      	movne	r2, #2
3418b358:	6122      	str	r2, [r4, #16]
3418b35a:	b1a5      	cbz	r5, 3418b386 <__d2b+0x92>
3418b35c:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418b360:	4405      	add	r5, r0
3418b362:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418b366:	603d      	str	r5, [r7, #0]
3418b368:	6030      	str	r0, [r6, #0]
3418b36a:	4620      	mov	r0, r4
3418b36c:	b003      	add	sp, #12
3418b36e:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418b372:	6161      	str	r1, [r4, #20]
3418b374:	e7ea      	b.n	3418b34c <__d2b+0x58>
3418b376:	a801      	add	r0, sp, #4
3418b378:	f7ff fd4f 	bl	3418ae1a <__lo0bits>
3418b37c:	9b01      	ldr	r3, [sp, #4]
3418b37e:	3020      	adds	r0, #32
3418b380:	2201      	movs	r2, #1
3418b382:	6163      	str	r3, [r4, #20]
3418b384:	e7e8      	b.n	3418b358 <__d2b+0x64>
3418b386:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418b38a:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418b38e:	6038      	str	r0, [r7, #0]
3418b390:	6918      	ldr	r0, [r3, #16]
3418b392:	f7ff fd23 	bl	3418addc <__hi0bits>
3418b396:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418b39a:	e7e5      	b.n	3418b368 <__d2b+0x74>
3418b39c:	3418bd50 	.word	0x3418bd50
3418b3a0:	3418bd61 	.word	0x3418bd61

3418b3a4 <__sfputc_r>:
3418b3a4:	6893      	ldr	r3, [r2, #8]
3418b3a6:	3b01      	subs	r3, #1
3418b3a8:	2b00      	cmp	r3, #0
3418b3aa:	b410      	push	{r4}
3418b3ac:	6093      	str	r3, [r2, #8]
3418b3ae:	da08      	bge.n	3418b3c2 <__sfputc_r+0x1e>
3418b3b0:	6994      	ldr	r4, [r2, #24]
3418b3b2:	42a3      	cmp	r3, r4
3418b3b4:	db01      	blt.n	3418b3ba <__sfputc_r+0x16>
3418b3b6:	290a      	cmp	r1, #10
3418b3b8:	d103      	bne.n	3418b3c2 <__sfputc_r+0x1e>
3418b3ba:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b3be:	f7fe bc61 	b.w	34189c84 <__swbuf_r>
3418b3c2:	6813      	ldr	r3, [r2, #0]
3418b3c4:	1c58      	adds	r0, r3, #1
3418b3c6:	6010      	str	r0, [r2, #0]
3418b3c8:	4608      	mov	r0, r1
3418b3ca:	7019      	strb	r1, [r3, #0]
3418b3cc:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b3d0:	4770      	bx	lr

3418b3d2 <__sfputs_r>:
3418b3d2:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b3d4:	4606      	mov	r6, r0
3418b3d6:	460f      	mov	r7, r1
3418b3d8:	4614      	mov	r4, r2
3418b3da:	18d5      	adds	r5, r2, r3
3418b3dc:	42ac      	cmp	r4, r5
3418b3de:	d101      	bne.n	3418b3e4 <__sfputs_r+0x12>
3418b3e0:	2000      	movs	r0, #0
3418b3e2:	e007      	b.n	3418b3f4 <__sfputs_r+0x22>
3418b3e4:	463a      	mov	r2, r7
3418b3e6:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b3ea:	4630      	mov	r0, r6
3418b3ec:	f7ff ffda 	bl	3418b3a4 <__sfputc_r>
3418b3f0:	1c43      	adds	r3, r0, #1
3418b3f2:	d1f3      	bne.n	3418b3dc <__sfputs_r+0xa>
3418b3f4:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418b3f8 <_vfiprintf_r>:
3418b3f8:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418b3fc:	460d      	mov	r5, r1
3418b3fe:	b09c      	sub	sp, #112	@ 0x70
3418b400:	4614      	mov	r4, r2
3418b402:	461f      	mov	r7, r3
3418b404:	4606      	mov	r6, r0
3418b406:	b118      	cbz	r0, 3418b410 <_vfiprintf_r+0x18>
3418b408:	6a03      	ldr	r3, [r0, #32]
3418b40a:	b90b      	cbnz	r3, 3418b410 <_vfiprintf_r+0x18>
3418b40c:	f7fe fb50 	bl	34189ab0 <__sinit>
3418b410:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b412:	07d9      	lsls	r1, r3, #31
3418b414:	d405      	bmi.n	3418b422 <_vfiprintf_r+0x2a>
3418b416:	89ab      	ldrh	r3, [r5, #12]
3418b418:	059a      	lsls	r2, r3, #22
3418b41a:	d402      	bmi.n	3418b422 <_vfiprintf_r+0x2a>
3418b41c:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b41e:	f7fe fd40 	bl	34189ea2 <__retarget_lock_acquire_recursive>
3418b422:	89ab      	ldrh	r3, [r5, #12]
3418b424:	071b      	lsls	r3, r3, #28
3418b426:	d501      	bpl.n	3418b42c <_vfiprintf_r+0x34>
3418b428:	692b      	ldr	r3, [r5, #16]
3418b42a:	b99b      	cbnz	r3, 3418b454 <_vfiprintf_r+0x5c>
3418b42c:	4629      	mov	r1, r5
3418b42e:	4630      	mov	r0, r6
3418b430:	f7fe fc66 	bl	34189d00 <__swsetup_r>
3418b434:	b170      	cbz	r0, 3418b454 <_vfiprintf_r+0x5c>
3418b436:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b438:	07dc      	lsls	r4, r3, #31
3418b43a:	d504      	bpl.n	3418b446 <_vfiprintf_r+0x4e>
3418b43c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b440:	b01c      	add	sp, #112	@ 0x70
3418b442:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418b446:	89ab      	ldrh	r3, [r5, #12]
3418b448:	0598      	lsls	r0, r3, #22
3418b44a:	d4f7      	bmi.n	3418b43c <_vfiprintf_r+0x44>
3418b44c:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b44e:	f7fe fd29 	bl	34189ea4 <__retarget_lock_release_recursive>
3418b452:	e7f3      	b.n	3418b43c <_vfiprintf_r+0x44>
3418b454:	2300      	movs	r3, #0
3418b456:	9703      	str	r7, [sp, #12]
3418b458:	f04f 0801 	mov.w	r8, #1
3418b45c:	4f6b      	ldr	r7, [pc, #428]	@ (3418b60c <_vfiprintf_r+0x214>)
3418b45e:	9309      	str	r3, [sp, #36]	@ 0x24
3418b460:	2320      	movs	r3, #32
3418b462:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418b466:	2330      	movs	r3, #48	@ 0x30
3418b468:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418b46c:	4623      	mov	r3, r4
3418b46e:	4699      	mov	r9, r3
3418b470:	f813 2b01 	ldrb.w	r2, [r3], #1
3418b474:	b10a      	cbz	r2, 3418b47a <_vfiprintf_r+0x82>
3418b476:	2a25      	cmp	r2, #37	@ 0x25
3418b478:	d1f9      	bne.n	3418b46e <_vfiprintf_r+0x76>
3418b47a:	ebb9 0a04 	subs.w	sl, r9, r4
3418b47e:	d00b      	beq.n	3418b498 <_vfiprintf_r+0xa0>
3418b480:	4653      	mov	r3, sl
3418b482:	4622      	mov	r2, r4
3418b484:	4629      	mov	r1, r5
3418b486:	4630      	mov	r0, r6
3418b488:	f7ff ffa3 	bl	3418b3d2 <__sfputs_r>
3418b48c:	3001      	adds	r0, #1
3418b48e:	f000 80a4 	beq.w	3418b5da <_vfiprintf_r+0x1e2>
3418b492:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418b494:	4452      	add	r2, sl
3418b496:	9209      	str	r2, [sp, #36]	@ 0x24
3418b498:	f899 3000 	ldrb.w	r3, [r9]
3418b49c:	2b00      	cmp	r3, #0
3418b49e:	f000 809c 	beq.w	3418b5da <_vfiprintf_r+0x1e2>
3418b4a2:	2300      	movs	r3, #0
3418b4a4:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418b4a8:	f109 0901 	add.w	r9, r9, #1
3418b4ac:	9304      	str	r3, [sp, #16]
3418b4ae:	9307      	str	r3, [sp, #28]
3418b4b0:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418b4b4:	931a      	str	r3, [sp, #104]	@ 0x68
3418b4b6:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418b4ba:	464c      	mov	r4, r9
3418b4bc:	2205      	movs	r2, #5
3418b4be:	4853      	ldr	r0, [pc, #332]	@ (3418b60c <_vfiprintf_r+0x214>)
3418b4c0:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b4c4:	f7fe fcef 	bl	34189ea6 <memchr>
3418b4c8:	9b04      	ldr	r3, [sp, #16]
3418b4ca:	b9d0      	cbnz	r0, 3418b502 <_vfiprintf_r+0x10a>
3418b4cc:	06d9      	lsls	r1, r3, #27
3418b4ce:	bf44      	itt	mi
3418b4d0:	2220      	movmi	r2, #32
3418b4d2:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b4d6:	071a      	lsls	r2, r3, #28
3418b4d8:	bf44      	itt	mi
3418b4da:	222b      	movmi	r2, #43	@ 0x2b
3418b4dc:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b4e0:	f899 2000 	ldrb.w	r2, [r9]
3418b4e4:	2a2a      	cmp	r2, #42	@ 0x2a
3418b4e6:	d013      	beq.n	3418b510 <_vfiprintf_r+0x118>
3418b4e8:	9a07      	ldr	r2, [sp, #28]
3418b4ea:	464c      	mov	r4, r9
3418b4ec:	2000      	movs	r0, #0
3418b4ee:	f04f 0c0a 	mov.w	ip, #10
3418b4f2:	4621      	mov	r1, r4
3418b4f4:	f811 3b01 	ldrb.w	r3, [r1], #1
3418b4f8:	3b30      	subs	r3, #48	@ 0x30
3418b4fa:	2b09      	cmp	r3, #9
3418b4fc:	d949      	bls.n	3418b592 <_vfiprintf_r+0x19a>
3418b4fe:	b968      	cbnz	r0, 3418b51c <_vfiprintf_r+0x124>
3418b500:	e013      	b.n	3418b52a <_vfiprintf_r+0x132>
3418b502:	1bc0      	subs	r0, r0, r7
3418b504:	46a1      	mov	r9, r4
3418b506:	fa08 f000 	lsl.w	r0, r8, r0
3418b50a:	4318      	orrs	r0, r3
3418b50c:	9004      	str	r0, [sp, #16]
3418b50e:	e7d4      	b.n	3418b4ba <_vfiprintf_r+0xc2>
3418b510:	9a03      	ldr	r2, [sp, #12]
3418b512:	1d11      	adds	r1, r2, #4
3418b514:	6812      	ldr	r2, [r2, #0]
3418b516:	2a00      	cmp	r2, #0
3418b518:	9103      	str	r1, [sp, #12]
3418b51a:	db01      	blt.n	3418b520 <_vfiprintf_r+0x128>
3418b51c:	9207      	str	r2, [sp, #28]
3418b51e:	e004      	b.n	3418b52a <_vfiprintf_r+0x132>
3418b520:	4252      	negs	r2, r2
3418b522:	f043 0302 	orr.w	r3, r3, #2
3418b526:	9207      	str	r2, [sp, #28]
3418b528:	9304      	str	r3, [sp, #16]
3418b52a:	7823      	ldrb	r3, [r4, #0]
3418b52c:	2b2e      	cmp	r3, #46	@ 0x2e
3418b52e:	d10a      	bne.n	3418b546 <_vfiprintf_r+0x14e>
3418b530:	7863      	ldrb	r3, [r4, #1]
3418b532:	2b2a      	cmp	r3, #42	@ 0x2a
3418b534:	d132      	bne.n	3418b59c <_vfiprintf_r+0x1a4>
3418b536:	9b03      	ldr	r3, [sp, #12]
3418b538:	3402      	adds	r4, #2
3418b53a:	1d1a      	adds	r2, r3, #4
3418b53c:	681b      	ldr	r3, [r3, #0]
3418b53e:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418b542:	9203      	str	r2, [sp, #12]
3418b544:	9305      	str	r3, [sp, #20]
3418b546:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418b61c <_vfiprintf_r+0x224>
3418b54a:	2203      	movs	r2, #3
3418b54c:	7821      	ldrb	r1, [r4, #0]
3418b54e:	4648      	mov	r0, r9
3418b550:	f7fe fca9 	bl	34189ea6 <memchr>
3418b554:	b138      	cbz	r0, 3418b566 <_vfiprintf_r+0x16e>
3418b556:	eba0 0009 	sub.w	r0, r0, r9
3418b55a:	2240      	movs	r2, #64	@ 0x40
3418b55c:	9b04      	ldr	r3, [sp, #16]
3418b55e:	3401      	adds	r4, #1
3418b560:	4082      	lsls	r2, r0
3418b562:	4313      	orrs	r3, r2
3418b564:	9304      	str	r3, [sp, #16]
3418b566:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b56a:	2206      	movs	r2, #6
3418b56c:	4828      	ldr	r0, [pc, #160]	@ (3418b610 <_vfiprintf_r+0x218>)
3418b56e:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418b572:	f7fe fc98 	bl	34189ea6 <memchr>
3418b576:	2800      	cmp	r0, #0
3418b578:	d03e      	beq.n	3418b5f8 <_vfiprintf_r+0x200>
3418b57a:	4826      	ldr	r0, [pc, #152]	@ (3418b614 <_vfiprintf_r+0x21c>)
3418b57c:	bb18      	cbnz	r0, 3418b5c6 <_vfiprintf_r+0x1ce>
3418b57e:	9b03      	ldr	r3, [sp, #12]
3418b580:	3307      	adds	r3, #7
3418b582:	f023 0307 	bic.w	r3, r3, #7
3418b586:	3308      	adds	r3, #8
3418b588:	9303      	str	r3, [sp, #12]
3418b58a:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b58c:	4403      	add	r3, r0
3418b58e:	9309      	str	r3, [sp, #36]	@ 0x24
3418b590:	e76c      	b.n	3418b46c <_vfiprintf_r+0x74>
3418b592:	fb0c 3202 	mla	r2, ip, r2, r3
3418b596:	460c      	mov	r4, r1
3418b598:	2001      	movs	r0, #1
3418b59a:	e7aa      	b.n	3418b4f2 <_vfiprintf_r+0xfa>
3418b59c:	2300      	movs	r3, #0
3418b59e:	3401      	adds	r4, #1
3418b5a0:	f04f 0c0a 	mov.w	ip, #10
3418b5a4:	4619      	mov	r1, r3
3418b5a6:	9305      	str	r3, [sp, #20]
3418b5a8:	4620      	mov	r0, r4
3418b5aa:	f810 2b01 	ldrb.w	r2, [r0], #1
3418b5ae:	3a30      	subs	r2, #48	@ 0x30
3418b5b0:	2a09      	cmp	r2, #9
3418b5b2:	d903      	bls.n	3418b5bc <_vfiprintf_r+0x1c4>
3418b5b4:	2b00      	cmp	r3, #0
3418b5b6:	d0c6      	beq.n	3418b546 <_vfiprintf_r+0x14e>
3418b5b8:	9105      	str	r1, [sp, #20]
3418b5ba:	e7c4      	b.n	3418b546 <_vfiprintf_r+0x14e>
3418b5bc:	fb0c 2101 	mla	r1, ip, r1, r2
3418b5c0:	4604      	mov	r4, r0
3418b5c2:	2301      	movs	r3, #1
3418b5c4:	e7f0      	b.n	3418b5a8 <_vfiprintf_r+0x1b0>
3418b5c6:	ab03      	add	r3, sp, #12
3418b5c8:	462a      	mov	r2, r5
3418b5ca:	a904      	add	r1, sp, #16
3418b5cc:	4630      	mov	r0, r6
3418b5ce:	9300      	str	r3, [sp, #0]
3418b5d0:	4b11      	ldr	r3, [pc, #68]	@ (3418b618 <_vfiprintf_r+0x220>)
3418b5d2:	f7fd fe2d 	bl	34189230 <_printf_float>
3418b5d6:	1c43      	adds	r3, r0, #1
3418b5d8:	d1d7      	bne.n	3418b58a <_vfiprintf_r+0x192>
3418b5da:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b5dc:	07d9      	lsls	r1, r3, #31
3418b5de:	d405      	bmi.n	3418b5ec <_vfiprintf_r+0x1f4>
3418b5e0:	89ab      	ldrh	r3, [r5, #12]
3418b5e2:	059a      	lsls	r2, r3, #22
3418b5e4:	d402      	bmi.n	3418b5ec <_vfiprintf_r+0x1f4>
3418b5e6:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b5e8:	f7fe fc5c 	bl	34189ea4 <__retarget_lock_release_recursive>
3418b5ec:	89ab      	ldrh	r3, [r5, #12]
3418b5ee:	065b      	lsls	r3, r3, #25
3418b5f0:	f53f af24 	bmi.w	3418b43c <_vfiprintf_r+0x44>
3418b5f4:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418b5f6:	e723      	b.n	3418b440 <_vfiprintf_r+0x48>
3418b5f8:	ab03      	add	r3, sp, #12
3418b5fa:	462a      	mov	r2, r5
3418b5fc:	a904      	add	r1, sp, #16
3418b5fe:	4630      	mov	r0, r6
3418b600:	9300      	str	r3, [sp, #0]
3418b602:	4b05      	ldr	r3, [pc, #20]	@ (3418b618 <_vfiprintf_r+0x220>)
3418b604:	f7fe f8a0 	bl	34189748 <_printf_i>
3418b608:	e7e5      	b.n	3418b5d6 <_vfiprintf_r+0x1de>
3418b60a:	bf00      	nop
3418b60c:	3418bdba 	.word	0x3418bdba
3418b610:	3418bdc4 	.word	0x3418bdc4
3418b614:	34189231 	.word	0x34189231
3418b618:	3418b3d3 	.word	0x3418b3d3
3418b61c:	3418bdc0 	.word	0x3418bdc0

3418b620 <__sflush_r>:
3418b620:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418b624:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b628:	0716      	lsls	r6, r2, #28
3418b62a:	4605      	mov	r5, r0
3418b62c:	460c      	mov	r4, r1
3418b62e:	d451      	bmi.n	3418b6d4 <__sflush_r+0xb4>
3418b630:	684b      	ldr	r3, [r1, #4]
3418b632:	2b00      	cmp	r3, #0
3418b634:	dc02      	bgt.n	3418b63c <__sflush_r+0x1c>
3418b636:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418b638:	2b00      	cmp	r3, #0
3418b63a:	dd49      	ble.n	3418b6d0 <__sflush_r+0xb0>
3418b63c:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b63e:	2e00      	cmp	r6, #0
3418b640:	d046      	beq.n	3418b6d0 <__sflush_r+0xb0>
3418b642:	2300      	movs	r3, #0
3418b644:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418b648:	682f      	ldr	r7, [r5, #0]
3418b64a:	602b      	str	r3, [r5, #0]
3418b64c:	d031      	beq.n	3418b6b2 <__sflush_r+0x92>
3418b64e:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418b650:	89a3      	ldrh	r3, [r4, #12]
3418b652:	0759      	lsls	r1, r3, #29
3418b654:	d505      	bpl.n	3418b662 <__sflush_r+0x42>
3418b656:	6863      	ldr	r3, [r4, #4]
3418b658:	1ad2      	subs	r2, r2, r3
3418b65a:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418b65c:	b10b      	cbz	r3, 3418b662 <__sflush_r+0x42>
3418b65e:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418b660:	1ad2      	subs	r2, r2, r3
3418b662:	2300      	movs	r3, #0
3418b664:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b666:	6a21      	ldr	r1, [r4, #32]
3418b668:	4628      	mov	r0, r5
3418b66a:	47b0      	blx	r6
3418b66c:	1c42      	adds	r2, r0, #1
3418b66e:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b672:	d106      	bne.n	3418b682 <__sflush_r+0x62>
3418b674:	6829      	ldr	r1, [r5, #0]
3418b676:	291d      	cmp	r1, #29
3418b678:	d845      	bhi.n	3418b706 <__sflush_r+0xe6>
3418b67a:	4a28      	ldr	r2, [pc, #160]	@ (3418b71c <__sflush_r+0xfc>)
3418b67c:	40ca      	lsrs	r2, r1
3418b67e:	07d6      	lsls	r6, r2, #31
3418b680:	d541      	bpl.n	3418b706 <__sflush_r+0xe6>
3418b682:	2200      	movs	r2, #0
3418b684:	04d9      	lsls	r1, r3, #19
3418b686:	6062      	str	r2, [r4, #4]
3418b688:	6922      	ldr	r2, [r4, #16]
3418b68a:	6022      	str	r2, [r4, #0]
3418b68c:	d504      	bpl.n	3418b698 <__sflush_r+0x78>
3418b68e:	1c42      	adds	r2, r0, #1
3418b690:	d101      	bne.n	3418b696 <__sflush_r+0x76>
3418b692:	682b      	ldr	r3, [r5, #0]
3418b694:	b903      	cbnz	r3, 3418b698 <__sflush_r+0x78>
3418b696:	6560      	str	r0, [r4, #84]	@ 0x54
3418b698:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418b69a:	602f      	str	r7, [r5, #0]
3418b69c:	b1c1      	cbz	r1, 3418b6d0 <__sflush_r+0xb0>
3418b69e:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418b6a2:	4299      	cmp	r1, r3
3418b6a4:	d002      	beq.n	3418b6ac <__sflush_r+0x8c>
3418b6a6:	4628      	mov	r0, r5
3418b6a8:	f7ff f9f0 	bl	3418aa8c <_free_r>
3418b6ac:	2300      	movs	r3, #0
3418b6ae:	6363      	str	r3, [r4, #52]	@ 0x34
3418b6b0:	e00e      	b.n	3418b6d0 <__sflush_r+0xb0>
3418b6b2:	2301      	movs	r3, #1
3418b6b4:	6a21      	ldr	r1, [r4, #32]
3418b6b6:	4628      	mov	r0, r5
3418b6b8:	47b0      	blx	r6
3418b6ba:	4602      	mov	r2, r0
3418b6bc:	1c50      	adds	r0, r2, #1
3418b6be:	d1c7      	bne.n	3418b650 <__sflush_r+0x30>
3418b6c0:	682b      	ldr	r3, [r5, #0]
3418b6c2:	2b00      	cmp	r3, #0
3418b6c4:	d0c4      	beq.n	3418b650 <__sflush_r+0x30>
3418b6c6:	2b1d      	cmp	r3, #29
3418b6c8:	d001      	beq.n	3418b6ce <__sflush_r+0xae>
3418b6ca:	2b16      	cmp	r3, #22
3418b6cc:	d119      	bne.n	3418b702 <__sflush_r+0xe2>
3418b6ce:	602f      	str	r7, [r5, #0]
3418b6d0:	2000      	movs	r0, #0
3418b6d2:	e01d      	b.n	3418b710 <__sflush_r+0xf0>
3418b6d4:	690f      	ldr	r7, [r1, #16]
3418b6d6:	2f00      	cmp	r7, #0
3418b6d8:	d0fa      	beq.n	3418b6d0 <__sflush_r+0xb0>
3418b6da:	0793      	lsls	r3, r2, #30
3418b6dc:	680e      	ldr	r6, [r1, #0]
3418b6de:	600f      	str	r7, [r1, #0]
3418b6e0:	bf0c      	ite	eq
3418b6e2:	694b      	ldreq	r3, [r1, #20]
3418b6e4:	2300      	movne	r3, #0
3418b6e6:	eba6 0807 	sub.w	r8, r6, r7
3418b6ea:	608b      	str	r3, [r1, #8]
3418b6ec:	f1b8 0f00 	cmp.w	r8, #0
3418b6f0:	ddee      	ble.n	3418b6d0 <__sflush_r+0xb0>
3418b6f2:	4643      	mov	r3, r8
3418b6f4:	463a      	mov	r2, r7
3418b6f6:	6a21      	ldr	r1, [r4, #32]
3418b6f8:	4628      	mov	r0, r5
3418b6fa:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418b6fc:	47b0      	blx	r6
3418b6fe:	2800      	cmp	r0, #0
3418b700:	dc08      	bgt.n	3418b714 <__sflush_r+0xf4>
3418b702:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b706:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418b70a:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b70e:	81a3      	strh	r3, [r4, #12]
3418b710:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b714:	4407      	add	r7, r0
3418b716:	eba8 0800 	sub.w	r8, r8, r0
3418b71a:	e7e7      	b.n	3418b6ec <__sflush_r+0xcc>
3418b71c:	20400001 	.word	0x20400001

3418b720 <_fflush_r>:
3418b720:	b538      	push	{r3, r4, r5, lr}
3418b722:	690b      	ldr	r3, [r1, #16]
3418b724:	4605      	mov	r5, r0
3418b726:	460c      	mov	r4, r1
3418b728:	b913      	cbnz	r3, 3418b730 <_fflush_r+0x10>
3418b72a:	2500      	movs	r5, #0
3418b72c:	4628      	mov	r0, r5
3418b72e:	bd38      	pop	{r3, r4, r5, pc}
3418b730:	b118      	cbz	r0, 3418b73a <_fflush_r+0x1a>
3418b732:	6a03      	ldr	r3, [r0, #32]
3418b734:	b90b      	cbnz	r3, 3418b73a <_fflush_r+0x1a>
3418b736:	f7fe f9bb 	bl	34189ab0 <__sinit>
3418b73a:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b73e:	2b00      	cmp	r3, #0
3418b740:	d0f3      	beq.n	3418b72a <_fflush_r+0xa>
3418b742:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418b744:	07d0      	lsls	r0, r2, #31
3418b746:	d404      	bmi.n	3418b752 <_fflush_r+0x32>
3418b748:	0599      	lsls	r1, r3, #22
3418b74a:	d402      	bmi.n	3418b752 <_fflush_r+0x32>
3418b74c:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b74e:	f7fe fba8 	bl	34189ea2 <__retarget_lock_acquire_recursive>
3418b752:	4628      	mov	r0, r5
3418b754:	4621      	mov	r1, r4
3418b756:	f7ff ff63 	bl	3418b620 <__sflush_r>
3418b75a:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418b75c:	4605      	mov	r5, r0
3418b75e:	07da      	lsls	r2, r3, #31
3418b760:	d4e4      	bmi.n	3418b72c <_fflush_r+0xc>
3418b762:	89a3      	ldrh	r3, [r4, #12]
3418b764:	059b      	lsls	r3, r3, #22
3418b766:	d4e1      	bmi.n	3418b72c <_fflush_r+0xc>
3418b768:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b76a:	f7fe fb9b 	bl	34189ea4 <__retarget_lock_release_recursive>
3418b76e:	e7dd      	b.n	3418b72c <_fflush_r+0xc>

3418b770 <__swhatbuf_r>:
3418b770:	b570      	push	{r4, r5, r6, lr}
3418b772:	460c      	mov	r4, r1
3418b774:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418b778:	b096      	sub	sp, #88	@ 0x58
3418b77a:	4615      	mov	r5, r2
3418b77c:	2900      	cmp	r1, #0
3418b77e:	461e      	mov	r6, r3
3418b780:	da0a      	bge.n	3418b798 <__swhatbuf_r+0x28>
3418b782:	89a1      	ldrh	r1, [r4, #12]
3418b784:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418b788:	d113      	bne.n	3418b7b2 <__swhatbuf_r+0x42>
3418b78a:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418b78e:	2000      	movs	r0, #0
3418b790:	6031      	str	r1, [r6, #0]
3418b792:	602a      	str	r2, [r5, #0]
3418b794:	b016      	add	sp, #88	@ 0x58
3418b796:	bd70      	pop	{r4, r5, r6, pc}
3418b798:	466a      	mov	r2, sp
3418b79a:	f000 f847 	bl	3418b82c <_fstat_r>
3418b79e:	2800      	cmp	r0, #0
3418b7a0:	dbef      	blt.n	3418b782 <__swhatbuf_r+0x12>
3418b7a2:	9901      	ldr	r1, [sp, #4]
3418b7a4:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418b7a8:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418b7ac:	4259      	negs	r1, r3
3418b7ae:	4159      	adcs	r1, r3
3418b7b0:	e7eb      	b.n	3418b78a <__swhatbuf_r+0x1a>
3418b7b2:	2100      	movs	r1, #0
3418b7b4:	2240      	movs	r2, #64	@ 0x40
3418b7b6:	e7ea      	b.n	3418b78e <__swhatbuf_r+0x1e>

3418b7b8 <__smakebuf_r>:
3418b7b8:	898b      	ldrh	r3, [r1, #12]
3418b7ba:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418b7bc:	079e      	lsls	r6, r3, #30
3418b7be:	4605      	mov	r5, r0
3418b7c0:	460c      	mov	r4, r1
3418b7c2:	d507      	bpl.n	3418b7d4 <__smakebuf_r+0x1c>
3418b7c4:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418b7c8:	6023      	str	r3, [r4, #0]
3418b7ca:	6123      	str	r3, [r4, #16]
3418b7cc:	2301      	movs	r3, #1
3418b7ce:	6163      	str	r3, [r4, #20]
3418b7d0:	b002      	add	sp, #8
3418b7d2:	bd70      	pop	{r4, r5, r6, pc}
3418b7d4:	ab01      	add	r3, sp, #4
3418b7d6:	466a      	mov	r2, sp
3418b7d8:	f7ff ffca 	bl	3418b770 <__swhatbuf_r>
3418b7dc:	9e00      	ldr	r6, [sp, #0]
3418b7de:	4628      	mov	r0, r5
3418b7e0:	4631      	mov	r1, r6
3418b7e2:	f7ff f9c7 	bl	3418ab74 <_malloc_r>
3418b7e6:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b7ea:	b938      	cbnz	r0, 3418b7fc <__smakebuf_r+0x44>
3418b7ec:	059a      	lsls	r2, r3, #22
3418b7ee:	d4ef      	bmi.n	3418b7d0 <__smakebuf_r+0x18>
3418b7f0:	f023 0303 	bic.w	r3, r3, #3
3418b7f4:	f043 0302 	orr.w	r3, r3, #2
3418b7f8:	81a3      	strh	r3, [r4, #12]
3418b7fa:	e7e3      	b.n	3418b7c4 <__smakebuf_r+0xc>
3418b7fc:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418b800:	6020      	str	r0, [r4, #0]
3418b802:	81a3      	strh	r3, [r4, #12]
3418b804:	9b01      	ldr	r3, [sp, #4]
3418b806:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418b80a:	2b00      	cmp	r3, #0
3418b80c:	d0e0      	beq.n	3418b7d0 <__smakebuf_r+0x18>
3418b80e:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418b812:	4628      	mov	r0, r5
3418b814:	f000 f81c 	bl	3418b850 <_isatty_r>
3418b818:	2800      	cmp	r0, #0
3418b81a:	d0d9      	beq.n	3418b7d0 <__smakebuf_r+0x18>
3418b81c:	89a3      	ldrh	r3, [r4, #12]
3418b81e:	f023 0303 	bic.w	r3, r3, #3
3418b822:	f043 0301 	orr.w	r3, r3, #1
3418b826:	81a3      	strh	r3, [r4, #12]
3418b828:	e7d2      	b.n	3418b7d0 <__smakebuf_r+0x18>
	...

3418b82c <_fstat_r>:
3418b82c:	b538      	push	{r3, r4, r5, lr}
3418b82e:	2300      	movs	r3, #0
3418b830:	4d06      	ldr	r5, [pc, #24]	@ (3418b84c <_fstat_r+0x20>)
3418b832:	4604      	mov	r4, r0
3418b834:	4608      	mov	r0, r1
3418b836:	4611      	mov	r1, r2
3418b838:	602b      	str	r3, [r5, #0]
3418b83a:	f7fc fc67 	bl	3418810c <_fstat>
3418b83e:	1c43      	adds	r3, r0, #1
3418b840:	d102      	bne.n	3418b848 <_fstat_r+0x1c>
3418b842:	682b      	ldr	r3, [r5, #0]
3418b844:	b103      	cbz	r3, 3418b848 <_fstat_r+0x1c>
3418b846:	6023      	str	r3, [r4, #0]
3418b848:	bd38      	pop	{r3, r4, r5, pc}
3418b84a:	bf00      	nop
3418b84c:	341c7f64 	.word	0x341c7f64

3418b850 <_isatty_r>:
3418b850:	b538      	push	{r3, r4, r5, lr}
3418b852:	2300      	movs	r3, #0
3418b854:	4d05      	ldr	r5, [pc, #20]	@ (3418b86c <_isatty_r+0x1c>)
3418b856:	4604      	mov	r4, r0
3418b858:	4608      	mov	r0, r1
3418b85a:	602b      	str	r3, [r5, #0]
3418b85c:	f7fc fc5c 	bl	34188118 <_isatty>
3418b860:	1c43      	adds	r3, r0, #1
3418b862:	d102      	bne.n	3418b86a <_isatty_r+0x1a>
3418b864:	682b      	ldr	r3, [r5, #0]
3418b866:	b103      	cbz	r3, 3418b86a <_isatty_r+0x1a>
3418b868:	6023      	str	r3, [r4, #0]
3418b86a:	bd38      	pop	{r3, r4, r5, pc}
3418b86c:	341c7f64 	.word	0x341c7f64

3418b870 <_sbrk_r>:
3418b870:	b538      	push	{r3, r4, r5, lr}
3418b872:	2300      	movs	r3, #0
3418b874:	4d05      	ldr	r5, [pc, #20]	@ (3418b88c <_sbrk_r+0x1c>)
3418b876:	4604      	mov	r4, r0
3418b878:	4608      	mov	r0, r1
3418b87a:	602b      	str	r3, [r5, #0]
3418b87c:	f7fc fc50 	bl	34188120 <_sbrk>
3418b880:	1c43      	adds	r3, r0, #1
3418b882:	d102      	bne.n	3418b88a <_sbrk_r+0x1a>
3418b884:	682b      	ldr	r3, [r5, #0]
3418b886:	b103      	cbz	r3, 3418b88a <_sbrk_r+0x1a>
3418b888:	6023      	str	r3, [r4, #0]
3418b88a:	bd38      	pop	{r3, r4, r5, pc}
3418b88c:	341c7f64 	.word	0x341c7f64

3418b890 <__assert_func>:
3418b890:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418b892:	4614      	mov	r4, r2
3418b894:	461a      	mov	r2, r3
3418b896:	4b09      	ldr	r3, [pc, #36]	@ (3418b8bc <__assert_func+0x2c>)
3418b898:	4605      	mov	r5, r0
3418b89a:	681b      	ldr	r3, [r3, #0]
3418b89c:	68d8      	ldr	r0, [r3, #12]
3418b89e:	b14c      	cbz	r4, 3418b8b4 <__assert_func+0x24>
3418b8a0:	4b07      	ldr	r3, [pc, #28]	@ (3418b8c0 <__assert_func+0x30>)
3418b8a2:	9100      	str	r1, [sp, #0]
3418b8a4:	4907      	ldr	r1, [pc, #28]	@ (3418b8c4 <__assert_func+0x34>)
3418b8a6:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418b8aa:	462b      	mov	r3, r5
3418b8ac:	f000 f842 	bl	3418b934 <fiprintf>
3418b8b0:	f000 f852 	bl	3418b958 <abort>
3418b8b4:	4b04      	ldr	r3, [pc, #16]	@ (3418b8c8 <__assert_func+0x38>)
3418b8b6:	461c      	mov	r4, r3
3418b8b8:	e7f3      	b.n	3418b8a2 <__assert_func+0x12>
3418b8ba:	bf00      	nop
3418b8bc:	341c0a10 	.word	0x341c0a10
3418b8c0:	3418bdd5 	.word	0x3418bdd5
3418b8c4:	3418bde2 	.word	0x3418bde2
3418b8c8:	3418be10 	.word	0x3418be10

3418b8cc <_calloc_r>:
3418b8cc:	b570      	push	{r4, r5, r6, lr}
3418b8ce:	fba1 5402 	umull	r5, r4, r1, r2
3418b8d2:	b934      	cbnz	r4, 3418b8e2 <_calloc_r+0x16>
3418b8d4:	4629      	mov	r1, r5
3418b8d6:	f7ff f94d 	bl	3418ab74 <_malloc_r>
3418b8da:	4606      	mov	r6, r0
3418b8dc:	b928      	cbnz	r0, 3418b8ea <_calloc_r+0x1e>
3418b8de:	4630      	mov	r0, r6
3418b8e0:	bd70      	pop	{r4, r5, r6, pc}
3418b8e2:	220c      	movs	r2, #12
3418b8e4:	2600      	movs	r6, #0
3418b8e6:	6002      	str	r2, [r0, #0]
3418b8e8:	e7f9      	b.n	3418b8de <_calloc_r+0x12>
3418b8ea:	462a      	mov	r2, r5
3418b8ec:	4621      	mov	r1, r4
3418b8ee:	f7fe fa5b 	bl	34189da8 <memset>
3418b8f2:	e7f4      	b.n	3418b8de <_calloc_r+0x12>

3418b8f4 <__ascii_mbtowc>:
3418b8f4:	b082      	sub	sp, #8
3418b8f6:	b901      	cbnz	r1, 3418b8fa <__ascii_mbtowc+0x6>
3418b8f8:	a901      	add	r1, sp, #4
3418b8fa:	b142      	cbz	r2, 3418b90e <__ascii_mbtowc+0x1a>
3418b8fc:	b14b      	cbz	r3, 3418b912 <__ascii_mbtowc+0x1e>
3418b8fe:	7813      	ldrb	r3, [r2, #0]
3418b900:	600b      	str	r3, [r1, #0]
3418b902:	7812      	ldrb	r2, [r2, #0]
3418b904:	1e10      	subs	r0, r2, #0
3418b906:	bf18      	it	ne
3418b908:	2001      	movne	r0, #1
3418b90a:	b002      	add	sp, #8
3418b90c:	4770      	bx	lr
3418b90e:	4610      	mov	r0, r2
3418b910:	e7fb      	b.n	3418b90a <__ascii_mbtowc+0x16>
3418b912:	f06f 0001 	mvn.w	r0, #1
3418b916:	e7f8      	b.n	3418b90a <__ascii_mbtowc+0x16>

3418b918 <__ascii_wctomb>:
3418b918:	4603      	mov	r3, r0
3418b91a:	4608      	mov	r0, r1
3418b91c:	b141      	cbz	r1, 3418b930 <__ascii_wctomb+0x18>
3418b91e:	2aff      	cmp	r2, #255	@ 0xff
3418b920:	d904      	bls.n	3418b92c <__ascii_wctomb+0x14>
3418b922:	228a      	movs	r2, #138	@ 0x8a
3418b924:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b928:	601a      	str	r2, [r3, #0]
3418b92a:	4770      	bx	lr
3418b92c:	2001      	movs	r0, #1
3418b92e:	700a      	strb	r2, [r1, #0]
3418b930:	4770      	bx	lr
	...

3418b934 <fiprintf>:
3418b934:	b40e      	push	{r1, r2, r3}
3418b936:	b503      	push	{r0, r1, lr}
3418b938:	ab03      	add	r3, sp, #12
3418b93a:	4601      	mov	r1, r0
3418b93c:	4805      	ldr	r0, [pc, #20]	@ (3418b954 <fiprintf+0x20>)
3418b93e:	f853 2b04 	ldr.w	r2, [r3], #4
3418b942:	6800      	ldr	r0, [r0, #0]
3418b944:	9301      	str	r3, [sp, #4]
3418b946:	f7ff fd57 	bl	3418b3f8 <_vfiprintf_r>
3418b94a:	b002      	add	sp, #8
3418b94c:	f85d eb04 	ldr.w	lr, [sp], #4
3418b950:	b003      	add	sp, #12
3418b952:	4770      	bx	lr
3418b954:	341c0a10 	.word	0x341c0a10

3418b958 <abort>:
3418b958:	2006      	movs	r0, #6
3418b95a:	b508      	push	{r3, lr}
3418b95c:	f000 f82c 	bl	3418b9b8 <raise>
3418b960:	2001      	movs	r0, #1
3418b962:	f7fc fbad 	bl	341880c0 <_exit>

3418b966 <_raise_r>:
3418b966:	291f      	cmp	r1, #31
3418b968:	b538      	push	{r3, r4, r5, lr}
3418b96a:	4605      	mov	r5, r0
3418b96c:	460c      	mov	r4, r1
3418b96e:	d904      	bls.n	3418b97a <_raise_r+0x14>
3418b970:	2316      	movs	r3, #22
3418b972:	6003      	str	r3, [r0, #0]
3418b974:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b978:	bd38      	pop	{r3, r4, r5, pc}
3418b97a:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418b97c:	b112      	cbz	r2, 3418b984 <_raise_r+0x1e>
3418b97e:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418b982:	b94b      	cbnz	r3, 3418b998 <_raise_r+0x32>
3418b984:	4628      	mov	r0, r5
3418b986:	f000 f831 	bl	3418b9ec <_getpid_r>
3418b98a:	4622      	mov	r2, r4
3418b98c:	4601      	mov	r1, r0
3418b98e:	4628      	mov	r0, r5
3418b990:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418b994:	f000 b818 	b.w	3418b9c8 <_kill_r>
3418b998:	2b01      	cmp	r3, #1
3418b99a:	d00a      	beq.n	3418b9b2 <_raise_r+0x4c>
3418b99c:	1c59      	adds	r1, r3, #1
3418b99e:	d103      	bne.n	3418b9a8 <_raise_r+0x42>
3418b9a0:	2316      	movs	r3, #22
3418b9a2:	6003      	str	r3, [r0, #0]
3418b9a4:	2001      	movs	r0, #1
3418b9a6:	e7e7      	b.n	3418b978 <_raise_r+0x12>
3418b9a8:	2100      	movs	r1, #0
3418b9aa:	4620      	mov	r0, r4
3418b9ac:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418b9b0:	4798      	blx	r3
3418b9b2:	2000      	movs	r0, #0
3418b9b4:	e7e0      	b.n	3418b978 <_raise_r+0x12>
	...

3418b9b8 <raise>:
3418b9b8:	4b02      	ldr	r3, [pc, #8]	@ (3418b9c4 <raise+0xc>)
3418b9ba:	4601      	mov	r1, r0
3418b9bc:	6818      	ldr	r0, [r3, #0]
3418b9be:	f7ff bfd2 	b.w	3418b966 <_raise_r>
3418b9c2:	bf00      	nop
3418b9c4:	341c0a10 	.word	0x341c0a10

3418b9c8 <_kill_r>:
3418b9c8:	b538      	push	{r3, r4, r5, lr}
3418b9ca:	2300      	movs	r3, #0
3418b9cc:	4d06      	ldr	r5, [pc, #24]	@ (3418b9e8 <_kill_r+0x20>)
3418b9ce:	4604      	mov	r4, r0
3418b9d0:	4608      	mov	r0, r1
3418b9d2:	4611      	mov	r1, r2
3418b9d4:	602b      	str	r3, [r5, #0]
3418b9d6:	f7fc fb69 	bl	341880ac <_kill>
3418b9da:	1c43      	adds	r3, r0, #1
3418b9dc:	d102      	bne.n	3418b9e4 <_kill_r+0x1c>
3418b9de:	682b      	ldr	r3, [r5, #0]
3418b9e0:	b103      	cbz	r3, 3418b9e4 <_kill_r+0x1c>
3418b9e2:	6023      	str	r3, [r4, #0]
3418b9e4:	bd38      	pop	{r3, r4, r5, pc}
3418b9e6:	bf00      	nop
3418b9e8:	341c7f64 	.word	0x341c7f64

3418b9ec <_getpid_r>:
3418b9ec:	f7fc bb5c 	b.w	341880a8 <_getpid>

3418b9f0 <_init>:
3418b9f0:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b9f2:	bf00      	nop
3418b9f4:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418b9f6:	bc08      	pop	{r3}
3418b9f8:	469e      	mov	lr, r3
3418b9fa:	4770      	bx	lr

3418b9fc <_fini>:
3418b9fc:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b9fe:	bf00      	nop
3418ba00:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418ba02:	bc08      	pop	{r3}
3418ba04:	469e      	mov	lr, r3
3418ba06:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

3418cc00 <SECURE_SystemCoreClockUpdate>:
3418cc00:	e97f e97f 	sg
3418cc04:	f7fb bc5c 	b.w	341884c0 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
