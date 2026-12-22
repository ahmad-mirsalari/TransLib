
build_board/FIR.elf:     file format elf32-littlearm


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
34180768:	341c1b60 	.word	0x341c1b60
3418076c:	00000000 	.word	0x00000000
34180770:	3418c4e8 	.word	0x3418c4e8

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341c1b64 	.word	0x341c1b64
3418078c:	3418c4e8 	.word	0x3418c4e8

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
34180b58:	f009 fd5c 	bl	3418a614 <iprintf>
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
34180c78:	f009 fccc 	bl	3418a614 <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f009 fcbe 	bl	3418a614 <iprintf>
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
34180dd4:	f009 fc1e 	bl	3418a614 <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f009 fc17 	bl	3418a614 <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f009 fc0a 	bl	3418a614 <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f009 fc00 	bl	3418a614 <iprintf>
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
34180e48:	3418c500 	.word	0x3418c500
34180e4c:	3418c508 	.word	0x3418c508
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418c564 	.word	0x3418c564
34180e5c:	3418c580 	.word	0x3418c580
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341c1b80 	.word	0x341c1b80
34180e68:	3418c578 	.word	0x3418c578
34180e6c:	3418c61c 	.word	0x3418c61c
34180e70:	3418c658 	.word	0x3418c658
34180e74:	3418c610 	.word	0x3418c610

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f006 fefe 	bl	34187c88 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341c5780 	.word	0x341c5780

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f007 fb46 	bl	3418852c <BSP_LED_On>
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
34180eb2:	f009 fcf5 	bl	3418a8a0 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f009 fcf0 	bl	3418a8a0 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f001 f971 	bl	341821a8 <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f001 f987 	bl	341821dc <HAL_PWREx_ControlVoltageScaling>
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
34180eea:	f001 fad5 	bl	34182498 <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f002 f9a0 	bl	34183238 <HAL_RCC_GetClockConfig>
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
34180f2a:	f001 fab5 	bl	34182498 <HAL_RCC_OscConfig>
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
34180f5e:	f001 ffa3 	bl	34182ea8 <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f001 ff97 	bl	34182ea8 <HAL_RCC_ClockConfig>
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
3418106c:	f000 fe12 	bl	34181c94 <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f007 fa27 	bl	341884c8 <BSP_LED_Init>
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
3418109c:	f001 f87e 	bl	3418219c <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f000 fe79 	bl	34181da8 <HAL_GPIO_Init>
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
341810de:	f006 ffeb 	bl	341880b8 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f007 f966 	bl	341883b8 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f007 f9a5 	bl	34188440 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f007 f93f 	bl	3418837c <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f009 faef 	bl	3418a6e4 <puts>
34181106:	f001 fe7f 	bl	34182e08 <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f009 fa81 	bl	3418a614 <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f009 fae4 	bl	3418a6e4 <puts>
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
34181164:	341c5780 	.word	0x341c5780
34181168:	52001000 	.word	0x52001000
3418116c:	3418c590 	.word	0x3418c590
34181170:	3418c59c 	.word	0x3418c59c
34181174:	3418c5b4 	.word	0x3418c5b4

34181178 <prepare>:
34181178:	b508      	push	{r3, lr}
3418117a:	f44f 6200 	mov.w	r2, #2048	@ 0x800
3418117e:	490a      	ldr	r1, [pc, #40]	@ (341811a8 <prepare+0x30>)
34181180:	480a      	ldr	r0, [pc, #40]	@ (341811ac <prepare+0x34>)
34181182:	f009 fc1a 	bl	3418a9ba <memcpy>
34181186:	f04f 0e40 	mov.w	lr, #64	@ 0x40
3418118a:	f04e e001 	dls	lr, lr
3418118e:	4a08      	ldr	r2, [pc, #32]	@ (341811b0 <prepare+0x38>)
34181190:	4b08      	ldr	r3, [pc, #32]	@ (341811b4 <prepare+0x3c>)
34181192:	4611      	mov	r1, r2
34181194:	edd1 7900 	vldr.16	s15, [r1]
34181198:	3b02      	subs	r3, #2
3418119a:	3202      	adds	r2, #2
3418119c:	edc3 7900 	vstr.16	s15, [r3]
341811a0:	f00f c809 	le	lr, 34181192 <prepare+0x1a>
341811a4:	bd08      	pop	{r3, pc}
341811a6:	bf00      	nop
341811a8:	341c0000 	.word	0x341c0000
341811ac:	341c6fb0 	.word	0x341c6fb0
341811b0:	341c0800 	.word	0x341c0800
341811b4:	341c6fb0 	.word	0x341c6fb0

341811b8 <out>:
341811b8:	4b03      	ldr	r3, [pc, #12]	@ (341811c8 <out+0x10>)
341811ba:	eb03 0340 	add.w	r3, r3, r0, lsl #1
341811be:	ed93 0900 	vldr.16	s0, [r3]
341811c2:	eeb2 0a40 	vcvtb.f32.f16	s0, s0
341811c6:	4770      	bx	lr
341811c8:	341c67b0 	.word	0x341c67b0

341811cc <run_cmsis>:
341811cc:	f44f 7370 	mov.w	r3, #960	@ 0x3c0
341811d0:	4a02      	ldr	r2, [pc, #8]	@ (341811dc <run_cmsis+0x10>)
341811d2:	4903      	ldr	r1, [pc, #12]	@ (341811e0 <run_cmsis+0x14>)
341811d4:	4803      	ldr	r0, [pc, #12]	@ (341811e4 <run_cmsis+0x18>)
341811d6:	f007 bd4f 	b.w	34188c78 <arm_fir_f16>
341811da:	bf00      	nop
341811dc:	341c67b0 	.word	0x341c67b0
341811e0:	341c702e 	.word	0x341c702e
341811e4:	341c5814 	.word	0x341c5814

341811e8 <prepare_cmsis>:
341811e8:	b510      	push	{r4, lr}
341811ea:	f44f 6200 	mov.w	r2, #2048	@ 0x800
341811ee:	4912      	ldr	r1, [pc, #72]	@ (34181238 <prepare_cmsis+0x50>)
341811f0:	4812      	ldr	r0, [pc, #72]	@ (3418123c <prepare_cmsis+0x54>)
341811f2:	b082      	sub	sp, #8
341811f4:	f009 fbe1 	bl	3418a9ba <memcpy>
341811f8:	f04f 0e40 	mov.w	lr, #64	@ 0x40
341811fc:	f04e e001 	dls	lr, lr
34181200:	4a0f      	ldr	r2, [pc, #60]	@ (34181240 <prepare_cmsis+0x58>)
34181202:	4b10      	ldr	r3, [pc, #64]	@ (34181244 <prepare_cmsis+0x5c>)
34181204:	4611      	mov	r1, r2
34181206:	edd1 7900 	vldr.16	s15, [r1]
3418120a:	3b02      	subs	r3, #2
3418120c:	3202      	adds	r2, #2
3418120e:	edc3 7900 	vstr.16	s15, [r3]
34181212:	f00f c809 	le	lr, 34181204 <prepare_cmsis+0x1c>
34181216:	f44f 7470 	mov.w	r4, #960	@ 0x3c0
3418121a:	2140      	movs	r1, #64	@ 0x40
3418121c:	4b0a      	ldr	r3, [pc, #40]	@ (34181248 <prepare_cmsis+0x60>)
3418121e:	4a0b      	ldr	r2, [pc, #44]	@ (3418124c <prepare_cmsis+0x64>)
34181220:	480b      	ldr	r0, [pc, #44]	@ (34181250 <prepare_cmsis+0x68>)
34181222:	9400      	str	r4, [sp, #0]
34181224:	f008 fcc6 	bl	34189bb4 <arm_fir_init_f16>
34181228:	227e      	movs	r2, #126	@ 0x7e
3418122a:	4904      	ldr	r1, [pc, #16]	@ (3418123c <prepare_cmsis+0x54>)
3418122c:	4809      	ldr	r0, [pc, #36]	@ (34181254 <prepare_cmsis+0x6c>)
3418122e:	b002      	add	sp, #8
34181230:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34181234:	f009 bbc1 	b.w	3418a9ba <memcpy>
34181238:	341c0000 	.word	0x341c0000
3418123c:	341c6fb0 	.word	0x341c6fb0
34181240:	341c0800 	.word	0x341c0800
34181244:	341c6fb0 	.word	0x341c6fb0
34181248:	341c5820 	.word	0x341c5820
3418124c:	341c6f30 	.word	0x341c6f30
34181250:	341c5814 	.word	0x341c5814
34181254:	341c5fa0 	.word	0x341c5fa0

34181258 <tl_fir_mve_f16>:
34181258:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418125c:	b085      	sub	sp, #20
3418125e:	9c0e      	ldr	r4, [sp, #56]	@ 0x38
34181260:	4681      	mov	r9, r0
34181262:	4618      	mov	r0, r3
34181264:	1aa3      	subs	r3, r4, r2
34181266:	2b07      	cmp	r3, #7
34181268:	4696      	mov	lr, r2
3418126a:	f340 8100 	ble.w	3418146e <tl_fir_mve_f16+0x216>
3418126e:	4606      	mov	r6, r0
34181270:	464c      	mov	r4, r9
34181272:	2500      	movs	r5, #0
34181274:	f240 0800 	movw	r8, #0
34181278:	f1a3 0208 	sub.w	r2, r3, #8
3418127c:	f022 0207 	bic.w	r2, r2, #7
34181280:	ea4f 0cd2 	mov.w	ip, r2, lsr #3
34181284:	f10c 0c01 	add.w	ip, ip, #1
34181288:	3208      	adds	r2, #8
3418128a:	eb01 074e 	add.w	r7, r1, lr, lsl #1
3418128e:	f1be 0f00 	cmp.w	lr, #0
34181292:	eea6 8b30 	vdup.16	q3, r8
34181296:	dc4c      	bgt.n	34181332 <tl_fir_mve_f16+0xda>
34181298:	f1bc 0c01 	subs.w	ip, ip, #1
3418129c:	eca6 7e88 	vstrh.16	q3, [r6], #16
341812a0:	f105 0508 	add.w	r5, r5, #8
341812a4:	f104 0410 	add.w	r4, r4, #16
341812a8:	d1f1      	bne.n	3418128e <tl_fir_mve_f16+0x36>
341812aa:	4293      	cmp	r3, r2
341812ac:	dd18      	ble.n	341812e0 <tl_fir_mve_f16+0x88>
341812ae:	eb00 0642 	add.w	r6, r0, r2, lsl #1
341812b2:	eb00 0543 	add.w	r5, r0, r3, lsl #1
341812b6:	1bab      	subs	r3, r5, r6
341812b8:	3b02      	subs	r3, #2
341812ba:	4472      	add	r2, lr
341812bc:	ebce 74ce 	rsb	r4, lr, lr, lsl #31
341812c0:	085b      	lsrs	r3, r3, #1
341812c2:	eb09 0942 	add.w	r9, r9, r2, lsl #1
341812c6:	0064      	lsls	r4, r4, #1
341812c8:	3301      	adds	r3, #1
341812ca:	f1be 0f00 	cmp.w	lr, #0
341812ce:	dc12      	bgt.n	341812f6 <tl_fir_mve_f16+0x9e>
341812d0:	f240 0200 	movw	r2, #0
341812d4:	3b01      	subs	r3, #1
341812d6:	f109 0902 	add.w	r9, r9, #2
341812da:	f826 2b02 	strh.w	r2, [r6], #2
341812de:	d1f4      	bne.n	341812ca <tl_fir_mve_f16+0x72>
341812e0:	b005      	add	sp, #20
341812e2:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341812e6:	4633      	mov	r3, r6
341812e8:	3602      	adds	r6, #2
341812ea:	42b5      	cmp	r5, r6
341812ec:	edc3 7900 	vstr.16	s15, [r3]
341812f0:	f109 0902 	add.w	r9, r9, #2
341812f4:	d0f4      	beq.n	341812e0 <tl_fir_mve_f16+0x88>
341812f6:	f1c4 0e00 	rsb	lr, r4, #0
341812fa:	f1ae 0e02 	sub.w	lr, lr, #2
341812fe:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
34181302:	f240 0300 	movw	r3, #0
34181306:	f10e 0e01 	add.w	lr, lr, #1
3418130a:	460a      	mov	r2, r1
3418130c:	f04e e001 	dls	lr, lr
34181310:	ee07 3990 	vmov.f16	s15, r3
34181314:	eb09 0304 	add.w	r3, r9, r4
34181318:	4618      	mov	r0, r3
3418131a:	edd0 6900 	vldr.16	s13, [r0]
3418131e:	4610      	mov	r0, r2
34181320:	ed90 7900 	vldr.16	s14, [r0]
34181324:	3302      	adds	r3, #2
34181326:	eee6 7987 	vfma.f16	s15, s13, s14
3418132a:	3202      	adds	r2, #2
3418132c:	f00f c00d 	le	lr, 34181318 <tl_fir_mve_f16+0xc0>
34181330:	e7d9      	b.n	341812e6 <tl_fir_mve_f16+0x8e>
34181332:	f240 0800 	movw	r8, #0
34181336:	46cb      	mov	fp, r9
34181338:	46f2      	mov	sl, lr
3418133a:	9303      	str	r3, [sp, #12]
3418133c:	eba7 0e01 	sub.w	lr, r7, r1
34181340:	f1ae 0e02 	sub.w	lr, lr, #2
34181344:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
34181348:	f10e 0e01 	add.w	lr, lr, #1
3418134c:	f01e 0c07 	ands.w	ip, lr, #7
34181350:	4689      	mov	r9, r1
34181352:	4623      	mov	r3, r4
34181354:	d03d      	beq.n	341813d2 <tl_fir_mve_f16+0x17a>
34181356:	f1bc 0f01 	cmp.w	ip, #1
3418135a:	d032      	beq.n	341813c2 <tl_fir_mve_f16+0x16a>
3418135c:	f1bc 0f02 	cmp.w	ip, #2
34181360:	d029      	beq.n	341813b6 <tl_fir_mve_f16+0x15e>
34181362:	f1bc 0f03 	cmp.w	ip, #3
34181366:	d020      	beq.n	341813aa <tl_fir_mve_f16+0x152>
34181368:	f1bc 0f04 	cmp.w	ip, #4
3418136c:	d017      	beq.n	3418139e <tl_fir_mve_f16+0x146>
3418136e:	f1bc 0f05 	cmp.w	ip, #5
34181372:	d00e      	beq.n	34181392 <tl_fir_mve_f16+0x13a>
34181374:	f1bc 0f06 	cmp.w	ip, #6
34181378:	d005      	beq.n	34181386 <tl_fir_mve_f16+0x12e>
3418137a:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
3418137e:	f839 cb02 	ldrh.w	ip, [r9], #2
34181382:	fe35 6e4c 	vfma.f16	q3, q2, ip
34181386:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
3418138a:	f839 cb02 	ldrh.w	ip, [r9], #2
3418138e:	fe35 6e4c 	vfma.f16	q3, q2, ip
34181392:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
34181396:	f839 cb02 	ldrh.w	ip, [r9], #2
3418139a:	fe35 6e4c 	vfma.f16	q3, q2, ip
3418139e:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
341813a2:	f839 cb02 	ldrh.w	ip, [r9], #2
341813a6:	fe35 6e4c 	vfma.f16	q3, q2, ip
341813aa:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
341813ae:	f839 cb02 	ldrh.w	ip, [r9], #2
341813b2:	fe35 6e4c 	vfma.f16	q3, q2, ip
341813b6:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
341813ba:	f839 cb02 	ldrh.w	ip, [r9], #2
341813be:	fe35 6e4c 	vfma.f16	q3, q2, ip
341813c2:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
341813c6:	f839 cb02 	ldrh.w	ip, [r9], #2
341813ca:	45b9      	cmp	r9, r7
341813cc:	fe35 6e4c 	vfma.f16	q3, q2, ip
341813d0:	d03f      	beq.n	34181452 <tl_fir_mve_f16+0x1fa>
341813d2:	e9cd 6401 	strd	r6, r4, [sp, #4]
341813d6:	ea4f 0ede 	mov.w	lr, lr, lsr #3
341813da:	461e      	mov	r6, r3
341813dc:	ecb6 5e81 	vldrh.u16	q2, [r6], #2
341813e0:	46cc      	mov	ip, r9
341813e2:	4633      	mov	r3, r6
341813e4:	f83c 4b02 	ldrh.w	r4, [ip], #2
341813e8:	f1be 0e01 	subs.w	lr, lr, #1
341813ec:	fe35 6e44 	vfma.f16	q3, q2, r4
341813f0:	ecb3 5e81 	vldrh.u16	q2, [r3], #2
341813f4:	f8b9 4002 	ldrh.w	r4, [r9, #2]
341813f8:	f10c 090e 	add.w	r9, ip, #14
341813fc:	fe35 6e44 	vfma.f16	q3, q2, r4
34181400:	ed93 5e80 	vldrh.u16	q2, [r3, #0]
34181404:	f8bc 4002 	ldrh.w	r4, [ip, #2]
34181408:	f106 030e 	add.w	r3, r6, #14
3418140c:	fe35 6e44 	vfma.f16	q3, q2, r4
34181410:	ed96 5e82 	vldrh.u16	q2, [r6, #4]
34181414:	f8bc 4004 	ldrh.w	r4, [ip, #4]
34181418:	fe35 6e44 	vfma.f16	q3, q2, r4
3418141c:	ed96 5e83 	vldrh.u16	q2, [r6, #6]
34181420:	f8bc 4006 	ldrh.w	r4, [ip, #6]
34181424:	fe35 6e44 	vfma.f16	q3, q2, r4
34181428:	ed96 5e84 	vldrh.u16	q2, [r6, #8]
3418142c:	f8bc 4008 	ldrh.w	r4, [ip, #8]
34181430:	fe35 6e44 	vfma.f16	q3, q2, r4
34181434:	ed96 5e85 	vldrh.u16	q2, [r6, #10]
34181438:	f8bc 400a 	ldrh.w	r4, [ip, #10]
3418143c:	fe35 6e44 	vfma.f16	q3, q2, r4
34181440:	ed96 5e86 	vldrh.u16	q2, [r6, #12]
34181444:	f8bc 400c 	ldrh.w	r4, [ip, #12]
34181448:	fe35 6e44 	vfma.f16	q3, q2, r4
3418144c:	d1c5      	bne.n	341813da <tl_fir_mve_f16+0x182>
3418144e:	e9dd 6401 	ldrd	r6, r4, [sp, #4]
34181452:	3508      	adds	r5, #8
34181454:	4295      	cmp	r5, r2
34181456:	eca6 7e88 	vstrh.16	q3, [r6], #16
3418145a:	f104 0410 	add.w	r4, r4, #16
3418145e:	d002      	beq.n	34181466 <tl_fir_mve_f16+0x20e>
34181460:	eea6 8b30 	vdup.16	q3, r8
34181464:	e76a      	b.n	3418133c <tl_fir_mve_f16+0xe4>
34181466:	46d9      	mov	r9, fp
34181468:	46d6      	mov	lr, sl
3418146a:	9b03      	ldr	r3, [sp, #12]
3418146c:	e71d      	b.n	341812aa <tl_fir_mve_f16+0x52>
3418146e:	2200      	movs	r2, #0
34181470:	e71b      	b.n	341812aa <tl_fir_mve_f16+0x52>
34181472:	bf00      	nop

34181474 <run_translib>:
34181474:	b510      	push	{r4, lr}
34181476:	f44f 6480 	mov.w	r4, #1024	@ 0x400
3418147a:	b082      	sub	sp, #8
3418147c:	2240      	movs	r2, #64	@ 0x40
3418147e:	4b04      	ldr	r3, [pc, #16]	@ (34181490 <run_translib+0x1c>)
34181480:	4904      	ldr	r1, [pc, #16]	@ (34181494 <run_translib+0x20>)
34181482:	4805      	ldr	r0, [pc, #20]	@ (34181498 <run_translib+0x24>)
34181484:	9400      	str	r4, [sp, #0]
34181486:	f7ff fee7 	bl	34181258 <tl_fir_mve_f16>
3418148a:	b002      	add	sp, #8
3418148c:	bd10      	pop	{r4, pc}
3418148e:	bf00      	nop
34181490:	341c67b0 	.word	0x341c67b0
34181494:	341c6f30 	.word	0x341c6f30
34181498:	341c6fb0 	.word	0x341c6fb0

3418149c <prepare>:
3418149c:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
341814a0:	b508      	push	{r3, lr}
341814a2:	490a      	ldr	r1, [pc, #40]	@ (341814cc <prepare+0x30>)
341814a4:	480a      	ldr	r0, [pc, #40]	@ (341814d0 <prepare+0x34>)
341814a6:	f009 fa88 	bl	3418a9ba <memcpy>
341814aa:	f04f 0e40 	mov.w	lr, #64	@ 0x40
341814ae:	f04e e001 	dls	lr, lr
341814b2:	4808      	ldr	r0, [pc, #32]	@ (341814d4 <prepare+0x38>)
341814b4:	4908      	ldr	r1, [pc, #32]	@ (341814d8 <prepare+0x3c>)
341814b6:	4a09      	ldr	r2, [pc, #36]	@ (341814dc <prepare+0x40>)
341814b8:	f850 3b04 	ldr.w	r3, [r0], #4
341814bc:	f841 3b04 	str.w	r3, [r1], #4
341814c0:	f842 3d04 	str.w	r3, [r2, #-4]!
341814c4:	f00f c009 	le	lr, 341814b8 <prepare+0x1c>
341814c8:	bd08      	pop	{r3, pc}
341814ca:	bf00      	nop
341814cc:	341c0880 	.word	0x341c0880
341814d0:	341ca7e0 	.word	0x341ca7e0
341814d4:	341c1880 	.word	0x341c1880
341814d8:	341ca6e0 	.word	0x341ca6e0
341814dc:	341ca6e0 	.word	0x341ca6e0

341814e0 <out>:
341814e0:	4b02      	ldr	r3, [pc, #8]	@ (341814ec <out+0xc>)
341814e2:	eb03 0380 	add.w	r3, r3, r0, lsl #2
341814e6:	ed93 0a00 	vldr	s0, [r3]
341814ea:	4770      	bx	lr
341814ec:	341c96e0 	.word	0x341c96e0

341814f0 <run_cmsis>:
341814f0:	f44f 7370 	mov.w	r3, #960	@ 0x3c0
341814f4:	4a02      	ldr	r2, [pc, #8]	@ (34181500 <run_cmsis+0x10>)
341814f6:	4903      	ldr	r1, [pc, #12]	@ (34181504 <run_cmsis+0x14>)
341814f8:	4803      	ldr	r0, [pc, #12]	@ (34181508 <run_cmsis+0x18>)
341814fa:	f007 bf7f 	b.w	341893fc <arm_fir_f32>
341814fe:	bf00      	nop
34181500:	341c96e0 	.word	0x341c96e0
34181504:	341ca8dc 	.word	0x341ca8dc
34181508:	341c77b0 	.word	0x341c77b0

3418150c <prepare_cmsis>:
3418150c:	b510      	push	{r4, lr}
3418150e:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
34181512:	4912      	ldr	r1, [pc, #72]	@ (3418155c <prepare_cmsis+0x50>)
34181514:	4812      	ldr	r0, [pc, #72]	@ (34181560 <prepare_cmsis+0x54>)
34181516:	b082      	sub	sp, #8
34181518:	f009 fa4f 	bl	3418a9ba <memcpy>
3418151c:	f04f 0e40 	mov.w	lr, #64	@ 0x40
34181520:	f04e e001 	dls	lr, lr
34181524:	480f      	ldr	r0, [pc, #60]	@ (34181564 <prepare_cmsis+0x58>)
34181526:	4910      	ldr	r1, [pc, #64]	@ (34181568 <prepare_cmsis+0x5c>)
34181528:	4a10      	ldr	r2, [pc, #64]	@ (3418156c <prepare_cmsis+0x60>)
3418152a:	f850 3b04 	ldr.w	r3, [r0], #4
3418152e:	f841 3b04 	str.w	r3, [r1], #4
34181532:	f842 3d04 	str.w	r3, [r2, #-4]!
34181536:	f00f c009 	le	lr, 3418152a <prepare_cmsis+0x1e>
3418153a:	f44f 7470 	mov.w	r4, #960	@ 0x3c0
3418153e:	2140      	movs	r1, #64	@ 0x40
34181540:	4b0b      	ldr	r3, [pc, #44]	@ (34181570 <prepare_cmsis+0x64>)
34181542:	4a0c      	ldr	r2, [pc, #48]	@ (34181574 <prepare_cmsis+0x68>)
34181544:	480c      	ldr	r0, [pc, #48]	@ (34181578 <prepare_cmsis+0x6c>)
34181546:	9400      	str	r4, [sp, #0]
34181548:	f008 fb4a 	bl	34189be0 <arm_fir_init_f32>
3418154c:	22fc      	movs	r2, #252	@ 0xfc
3418154e:	4904      	ldr	r1, [pc, #16]	@ (34181560 <prepare_cmsis+0x54>)
34181550:	480a      	ldr	r0, [pc, #40]	@ (3418157c <prepare_cmsis+0x70>)
34181552:	b002      	add	sp, #8
34181554:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34181558:	f009 ba2f 	b.w	3418a9ba <memcpy>
3418155c:	341c0880 	.word	0x341c0880
34181560:	341ca7e0 	.word	0x341ca7e0
34181564:	341c1880 	.word	0x341c1880
34181568:	341ca6e0 	.word	0x341ca6e0
3418156c:	341ca6e0 	.word	0x341ca6e0
34181570:	341c77c0 	.word	0x341c77c0
34181574:	341ca5e0 	.word	0x341ca5e0
34181578:	341c77b0 	.word	0x341c77b0
3418157c:	341c86c0 	.word	0x341c86c0

34181580 <tl_fir_scalar_f32>:
34181580:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181584:	ed2d 8b02 	vpush	{d8}
34181588:	b083      	sub	sp, #12
3418158a:	9c0e      	ldr	r4, [sp, #56]	@ 0x38
3418158c:	4616      	mov	r6, r2
3418158e:	1aa2      	subs	r2, r4, r2
34181590:	2a07      	cmp	r2, #7
34181592:	4689      	mov	r9, r1
34181594:	469c      	mov	ip, r3
34181596:	f340 8340 	ble.w	34181c1a <tl_fir_scalar_f32+0x69a>
3418159a:	f1a2 0a08 	sub.w	sl, r2, #8
3418159e:	f106 0e07 	add.w	lr, r6, #7
341815a2:	08d7      	lsrs	r7, r2, #3
341815a4:	e9cd 2a00 	strd	r2, sl, [sp]
341815a8:	eb01 058e 	add.w	r5, r1, lr, lsl #2
341815ac:	eb00 1747 	add.w	r7, r0, r7, lsl #5
341815b0:	371c      	adds	r7, #28
341815b2:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
341815b6:	3d1c      	subs	r5, #28
341815b8:	f100 011c 	add.w	r1, r0, #28
341815bc:	2e00      	cmp	r6, #0
341815be:	460a      	mov	r2, r1
341815c0:	ed11 8a07 	vldr	s16, [r1, #-28]	@ 0xffffffe4
341815c4:	ed51 4a06 	vldr	s9, [r1, #-24]	@ 0xffffffe8
341815c8:	ed11 5a05 	vldr	s10, [r1, #-20]	@ 0xffffffec
341815cc:	ed51 5a04 	vldr	s11, [r1, #-16]
341815d0:	ed11 6a03 	vldr	s12, [r1, #-12]
341815d4:	ed51 6a02 	vldr	s13, [r1, #-8]
341815d8:	ed11 4a01 	vldr	s8, [r1, #-4]
341815dc:	ed9f 7a93 	vldr	s14, [pc, #588]	@ 3418182c <tl_fir_scalar_f32+0x2ac>
341815e0:	f340 830c 	ble.w	34181bfc <tl_fir_scalar_f32+0x67c>
341815e4:	ebae 0401 	sub.w	r4, lr, r1
341815e8:	3c04      	subs	r4, #4
341815ea:	f014 0f1c 	tst.w	r4, #28
341815ee:	46a8      	mov	r8, r5
341815f0:	eeb0 0a47 	vmov.f32	s0, s14
341815f4:	eef0 0a47 	vmov.f32	s1, s14
341815f8:	eeb0 1a47 	vmov.f32	s2, s14
341815fc:	eef0 1a47 	vmov.f32	s3, s14
34181600:	eeb0 2a47 	vmov.f32	s4, s14
34181604:	eef0 2a47 	vmov.f32	s5, s14
34181608:	eeb0 3a47 	vmov.f32	s6, s14
3418160c:	ea4f 0b94 	mov.w	fp, r4, lsr #2
34181610:	f3c4 0a82 	ubfx	sl, r4, #2, #3
34181614:	f000 8105 	beq.w	34181822 <tl_fir_scalar_f32+0x2a2>
34181618:	ed55 7a01 	vldr	s15, [r5, #-4]
3418161c:	ecf2 3a01 	vldmia	r2!, {s7}
34181620:	f1ba 0f01 	cmp.w	sl, #1
34181624:	eea7 3a88 	vfma.f32	s6, s15, s16
34181628:	eee7 2aa4 	vfma.f32	s5, s15, s9
3418162c:	eea7 2a85 	vfma.f32	s4, s15, s10
34181630:	eee7 1aa5 	vfma.f32	s3, s15, s11
34181634:	eea7 1a86 	vfma.f32	s2, s15, s12
34181638:	eee7 0aa6 	vfma.f32	s1, s15, s13
3418163c:	eea7 0a84 	vfma.f32	s0, s15, s8
34181640:	eeb0 8a64 	vmov.f32	s16, s9
34181644:	eea7 7aa3 	vfma.f32	s14, s15, s7
34181648:	eef0 4a45 	vmov.f32	s9, s10
3418164c:	f1a5 0804 	sub.w	r8, r5, #4
34181650:	eeb0 5a65 	vmov.f32	s10, s11
34181654:	eef0 5a46 	vmov.f32	s11, s12
34181658:	eeb0 6a66 	vmov.f32	s12, s13
3418165c:	eef0 6a44 	vmov.f32	s13, s8
34181660:	eeb0 4a63 	vmov.f32	s8, s7
34181664:	f000 80dd 	beq.w	34181822 <tl_fir_scalar_f32+0x2a2>
34181668:	f1ba 0f02 	cmp.w	sl, #2
3418166c:	f000 80b7 	beq.w	341817de <tl_fir_scalar_f32+0x25e>
34181670:	f1ba 0f03 	cmp.w	sl, #3
34181674:	f000 8091 	beq.w	3418179a <tl_fir_scalar_f32+0x21a>
34181678:	f1ba 0f04 	cmp.w	sl, #4
3418167c:	d06b      	beq.n	34181756 <tl_fir_scalar_f32+0x1d6>
3418167e:	f1ba 0f05 	cmp.w	sl, #5
34181682:	d046      	beq.n	34181712 <tl_fir_scalar_f32+0x192>
34181684:	f1ba 0f06 	cmp.w	sl, #6
34181688:	d021      	beq.n	341816ce <tl_fir_scalar_f32+0x14e>
3418168a:	ed78 7a01 	vldmdb	r8!, {s15}
3418168e:	eea7 3a88 	vfma.f32	s6, s15, s16
34181692:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181696:	eea7 2a85 	vfma.f32	s4, s15, s10
3418169a:	eee7 1aa5 	vfma.f32	s3, s15, s11
3418169e:	eea7 1a86 	vfma.f32	s2, s15, s12
341816a2:	eee7 0aa6 	vfma.f32	s1, s15, s13
341816a6:	eea7 0aa3 	vfma.f32	s0, s15, s7
341816aa:	eeb0 8a64 	vmov.f32	s16, s9
341816ae:	eef0 4a45 	vmov.f32	s9, s10
341816b2:	eeb0 5a65 	vmov.f32	s10, s11
341816b6:	eef0 5a46 	vmov.f32	s11, s12
341816ba:	eeb0 6a66 	vmov.f32	s12, s13
341816be:	eef0 6a63 	vmov.f32	s13, s7
341816c2:	ecf2 3a01 	vldmia	r2!, {s7}
341816c6:	eea7 7aa3 	vfma.f32	s14, s15, s7
341816ca:	eeb0 4a63 	vmov.f32	s8, s7
341816ce:	ed78 7a01 	vldmdb	r8!, {s15}
341816d2:	ecf2 3a01 	vldmia	r2!, {s7}
341816d6:	eea7 3a88 	vfma.f32	s6, s15, s16
341816da:	eee7 2aa4 	vfma.f32	s5, s15, s9
341816de:	eea7 2a85 	vfma.f32	s4, s15, s10
341816e2:	eee7 1aa5 	vfma.f32	s3, s15, s11
341816e6:	eea7 1a86 	vfma.f32	s2, s15, s12
341816ea:	eee7 0aa6 	vfma.f32	s1, s15, s13
341816ee:	eea7 0a84 	vfma.f32	s0, s15, s8
341816f2:	eeb0 8a64 	vmov.f32	s16, s9
341816f6:	eea7 7aa3 	vfma.f32	s14, s15, s7
341816fa:	eef0 4a45 	vmov.f32	s9, s10
341816fe:	eeb0 5a65 	vmov.f32	s10, s11
34181702:	eef0 5a46 	vmov.f32	s11, s12
34181706:	eeb0 6a66 	vmov.f32	s12, s13
3418170a:	eef0 6a44 	vmov.f32	s13, s8
3418170e:	eeb0 4a63 	vmov.f32	s8, s7
34181712:	ed78 7a01 	vldmdb	r8!, {s15}
34181716:	ecf2 3a01 	vldmia	r2!, {s7}
3418171a:	eea7 3a88 	vfma.f32	s6, s15, s16
3418171e:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181722:	eea7 2a85 	vfma.f32	s4, s15, s10
34181726:	eee7 1aa5 	vfma.f32	s3, s15, s11
3418172a:	eea7 1a86 	vfma.f32	s2, s15, s12
3418172e:	eee7 0aa6 	vfma.f32	s1, s15, s13
34181732:	eea7 0a84 	vfma.f32	s0, s15, s8
34181736:	eeb0 8a64 	vmov.f32	s16, s9
3418173a:	eea7 7aa3 	vfma.f32	s14, s15, s7
3418173e:	eef0 4a45 	vmov.f32	s9, s10
34181742:	eeb0 5a65 	vmov.f32	s10, s11
34181746:	eef0 5a46 	vmov.f32	s11, s12
3418174a:	eeb0 6a66 	vmov.f32	s12, s13
3418174e:	eef0 6a44 	vmov.f32	s13, s8
34181752:	eeb0 4a63 	vmov.f32	s8, s7
34181756:	ed78 7a01 	vldmdb	r8!, {s15}
3418175a:	ecf2 3a01 	vldmia	r2!, {s7}
3418175e:	eea7 3a88 	vfma.f32	s6, s15, s16
34181762:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181766:	eea7 2a85 	vfma.f32	s4, s15, s10
3418176a:	eee7 1aa5 	vfma.f32	s3, s15, s11
3418176e:	eea7 1a86 	vfma.f32	s2, s15, s12
34181772:	eee7 0aa6 	vfma.f32	s1, s15, s13
34181776:	eea7 0a84 	vfma.f32	s0, s15, s8
3418177a:	eeb0 8a64 	vmov.f32	s16, s9
3418177e:	eea7 7aa3 	vfma.f32	s14, s15, s7
34181782:	eef0 4a45 	vmov.f32	s9, s10
34181786:	eeb0 5a65 	vmov.f32	s10, s11
3418178a:	eef0 5a46 	vmov.f32	s11, s12
3418178e:	eeb0 6a66 	vmov.f32	s12, s13
34181792:	eef0 6a44 	vmov.f32	s13, s8
34181796:	eeb0 4a63 	vmov.f32	s8, s7
3418179a:	ed78 7a01 	vldmdb	r8!, {s15}
3418179e:	ecf2 3a01 	vldmia	r2!, {s7}
341817a2:	eea7 3a88 	vfma.f32	s6, s15, s16
341817a6:	eee7 2aa4 	vfma.f32	s5, s15, s9
341817aa:	eea7 2a85 	vfma.f32	s4, s15, s10
341817ae:	eee7 1aa5 	vfma.f32	s3, s15, s11
341817b2:	eea7 1a86 	vfma.f32	s2, s15, s12
341817b6:	eee7 0aa6 	vfma.f32	s1, s15, s13
341817ba:	eea7 0a84 	vfma.f32	s0, s15, s8
341817be:	eeb0 8a64 	vmov.f32	s16, s9
341817c2:	eea7 7aa3 	vfma.f32	s14, s15, s7
341817c6:	eef0 4a45 	vmov.f32	s9, s10
341817ca:	eeb0 5a65 	vmov.f32	s10, s11
341817ce:	eef0 5a46 	vmov.f32	s11, s12
341817d2:	eeb0 6a66 	vmov.f32	s12, s13
341817d6:	eef0 6a44 	vmov.f32	s13, s8
341817da:	eeb0 4a63 	vmov.f32	s8, s7
341817de:	ed78 7a01 	vldmdb	r8!, {s15}
341817e2:	ecf2 3a01 	vldmia	r2!, {s7}
341817e6:	eea7 3a88 	vfma.f32	s6, s15, s16
341817ea:	eee7 2aa4 	vfma.f32	s5, s15, s9
341817ee:	eea7 2a85 	vfma.f32	s4, s15, s10
341817f2:	eee7 1aa5 	vfma.f32	s3, s15, s11
341817f6:	eea7 1a86 	vfma.f32	s2, s15, s12
341817fa:	eee7 0aa6 	vfma.f32	s1, s15, s13
341817fe:	eea7 0a84 	vfma.f32	s0, s15, s8
34181802:	eeb0 8a64 	vmov.f32	s16, s9
34181806:	eea7 7aa3 	vfma.f32	s14, s15, s7
3418180a:	eef0 4a45 	vmov.f32	s9, s10
3418180e:	eeb0 5a65 	vmov.f32	s10, s11
34181812:	eef0 5a46 	vmov.f32	s11, s12
34181816:	eeb0 6a66 	vmov.f32	s12, s13
3418181a:	eef0 6a44 	vmov.f32	s13, s8
3418181e:	eeb0 4a63 	vmov.f32	s8, s7
34181822:	ea4f 0bdb 	mov.w	fp, fp, lsr #3
34181826:	f10b 0b01 	add.w	fp, fp, #1
3418182a:	e0f5      	b.n	34181a18 <tl_fir_scalar_f32+0x498>
3418182c:	00000000 	.word	0x00000000
34181830:	ed5a 7a01 	vldr	s15, [sl, #-4]
34181834:	eeb0 4a63 	vmov.f32	s8, s7
34181838:	edd4 3a00 	vldr	s7, [r4]
3418183c:	eea7 3a88 	vfma.f32	s6, s15, s16
34181840:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181844:	eea7 2a85 	vfma.f32	s4, s15, s10
34181848:	eee7 1aa5 	vfma.f32	s3, s15, s11
3418184c:	eea7 1a86 	vfma.f32	s2, s15, s12
34181850:	eee7 0aa6 	vfma.f32	s1, s15, s13
34181854:	eea7 0a84 	vfma.f32	s0, s15, s8
34181858:	eea7 7aa3 	vfma.f32	s14, s15, s7
3418185c:	eeb0 8a64 	vmov.f32	s16, s9
34181860:	ed5a 7a02 	vldr	s15, [sl, #-8]
34181864:	eef0 4a45 	vmov.f32	s9, s10
34181868:	eeb0 5a65 	vmov.f32	s10, s11
3418186c:	eef0 5a46 	vmov.f32	s11, s12
34181870:	eeb0 6a66 	vmov.f32	s12, s13
34181874:	eef0 6a44 	vmov.f32	s13, s8
34181878:	eeb0 4a63 	vmov.f32	s8, s7
3418187c:	edd4 3a01 	vldr	s7, [r4, #4]
34181880:	eea7 3a88 	vfma.f32	s6, s15, s16
34181884:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181888:	eea7 2a85 	vfma.f32	s4, s15, s10
3418188c:	eee7 1aa5 	vfma.f32	s3, s15, s11
34181890:	eea7 1a86 	vfma.f32	s2, s15, s12
34181894:	eee7 0aa6 	vfma.f32	s1, s15, s13
34181898:	eea7 0a84 	vfma.f32	s0, s15, s8
3418189c:	eea7 7aa3 	vfma.f32	s14, s15, s7
341818a0:	eeb0 8a64 	vmov.f32	s16, s9
341818a4:	ed5a 7a03 	vldr	s15, [sl, #-12]
341818a8:	eef0 4a45 	vmov.f32	s9, s10
341818ac:	eeb0 5a65 	vmov.f32	s10, s11
341818b0:	eef0 5a46 	vmov.f32	s11, s12
341818b4:	eeb0 6a66 	vmov.f32	s12, s13
341818b8:	eef0 6a44 	vmov.f32	s13, s8
341818bc:	eeb0 4a63 	vmov.f32	s8, s7
341818c0:	edd4 3a02 	vldr	s7, [r4, #8]
341818c4:	eea7 3a88 	vfma.f32	s6, s15, s16
341818c8:	eee7 2aa4 	vfma.f32	s5, s15, s9
341818cc:	eea7 2a85 	vfma.f32	s4, s15, s10
341818d0:	eee7 1aa5 	vfma.f32	s3, s15, s11
341818d4:	eea7 1a86 	vfma.f32	s2, s15, s12
341818d8:	eee7 0aa6 	vfma.f32	s1, s15, s13
341818dc:	eea7 0a84 	vfma.f32	s0, s15, s8
341818e0:	eea7 7aa3 	vfma.f32	s14, s15, s7
341818e4:	eeb0 8a64 	vmov.f32	s16, s9
341818e8:	ed5a 7a04 	vldr	s15, [sl, #-16]
341818ec:	eef0 4a45 	vmov.f32	s9, s10
341818f0:	eeb0 5a65 	vmov.f32	s10, s11
341818f4:	eef0 5a46 	vmov.f32	s11, s12
341818f8:	eeb0 6a66 	vmov.f32	s12, s13
341818fc:	eef0 6a44 	vmov.f32	s13, s8
34181900:	eeb0 4a63 	vmov.f32	s8, s7
34181904:	edd4 3a03 	vldr	s7, [r4, #12]
34181908:	eea7 3a88 	vfma.f32	s6, s15, s16
3418190c:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181910:	eea7 2a85 	vfma.f32	s4, s15, s10
34181914:	eee7 1aa5 	vfma.f32	s3, s15, s11
34181918:	eea7 1a86 	vfma.f32	s2, s15, s12
3418191c:	eee7 0aa6 	vfma.f32	s1, s15, s13
34181920:	eea7 0a84 	vfma.f32	s0, s15, s8
34181924:	eea7 7aa3 	vfma.f32	s14, s15, s7
34181928:	eeb0 8a64 	vmov.f32	s16, s9
3418192c:	ed5a 7a05 	vldr	s15, [sl, #-20]	@ 0xffffffec
34181930:	eef0 4a45 	vmov.f32	s9, s10
34181934:	eeb0 5a65 	vmov.f32	s10, s11
34181938:	eef0 5a46 	vmov.f32	s11, s12
3418193c:	eeb0 6a66 	vmov.f32	s12, s13
34181940:	eef0 6a44 	vmov.f32	s13, s8
34181944:	eeb0 4a63 	vmov.f32	s8, s7
34181948:	edd4 3a04 	vldr	s7, [r4, #16]
3418194c:	eea7 3a88 	vfma.f32	s6, s15, s16
34181950:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181954:	eea7 2a85 	vfma.f32	s4, s15, s10
34181958:	eee7 1aa5 	vfma.f32	s3, s15, s11
3418195c:	eea7 1a86 	vfma.f32	s2, s15, s12
34181960:	eee7 0aa6 	vfma.f32	s1, s15, s13
34181964:	eea7 0a84 	vfma.f32	s0, s15, s8
34181968:	eea7 7aa3 	vfma.f32	s14, s15, s7
3418196c:	eeb0 8a64 	vmov.f32	s16, s9
34181970:	ed5a 7a06 	vldr	s15, [sl, #-24]	@ 0xffffffe8
34181974:	eef0 4a45 	vmov.f32	s9, s10
34181978:	eeb0 5a65 	vmov.f32	s10, s11
3418197c:	eef0 5a46 	vmov.f32	s11, s12
34181980:	eeb0 6a66 	vmov.f32	s12, s13
34181984:	eef0 6a44 	vmov.f32	s13, s8
34181988:	eeb0 4a63 	vmov.f32	s8, s7
3418198c:	edd4 3a05 	vldr	s7, [r4, #20]
34181990:	eea7 3a88 	vfma.f32	s6, s15, s16
34181994:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181998:	eea7 2a85 	vfma.f32	s4, s15, s10
3418199c:	eee7 1aa5 	vfma.f32	s3, s15, s11
341819a0:	eea7 1a86 	vfma.f32	s2, s15, s12
341819a4:	eee7 0aa6 	vfma.f32	s1, s15, s13
341819a8:	eea7 0a84 	vfma.f32	s0, s15, s8
341819ac:	eea7 7aa3 	vfma.f32	s14, s15, s7
341819b0:	eeb0 8a64 	vmov.f32	s16, s9
341819b4:	ed5a 7a07 	vldr	s15, [sl, #-28]	@ 0xffffffe4
341819b8:	eef0 4a45 	vmov.f32	s9, s10
341819bc:	eeb0 5a65 	vmov.f32	s10, s11
341819c0:	eef0 5a46 	vmov.f32	s11, s12
341819c4:	eeb0 6a66 	vmov.f32	s12, s13
341819c8:	eef0 6a44 	vmov.f32	s13, s8
341819cc:	eeb0 4a63 	vmov.f32	s8, s7
341819d0:	edd4 3a06 	vldr	s7, [r4, #24]
341819d4:	eea7 3a88 	vfma.f32	s6, s15, s16
341819d8:	eee7 2aa4 	vfma.f32	s5, s15, s9
341819dc:	eea7 2a85 	vfma.f32	s4, s15, s10
341819e0:	eee7 1aa5 	vfma.f32	s3, s15, s11
341819e4:	eea7 1a86 	vfma.f32	s2, s15, s12
341819e8:	eee7 0aa6 	vfma.f32	s1, s15, s13
341819ec:	eea7 0a84 	vfma.f32	s0, s15, s8
341819f0:	eeb0 8a64 	vmov.f32	s16, s9
341819f4:	eea7 7aa3 	vfma.f32	s14, s15, s7
341819f8:	eef0 4a45 	vmov.f32	s9, s10
341819fc:	eeb0 5a65 	vmov.f32	s10, s11
34181a00:	eef0 5a46 	vmov.f32	s11, s12
34181a04:	eeb0 6a66 	vmov.f32	s12, s13
34181a08:	eef0 6a44 	vmov.f32	s13, s8
34181a0c:	eeb0 4a63 	vmov.f32	s8, s7
34181a10:	f104 021c 	add.w	r2, r4, #28
34181a14:	f1aa 081c 	sub.w	r8, sl, #28
34181a18:	4614      	mov	r4, r2
34181a1a:	ed58 7a01 	vldr	s15, [r8, #-4]
34181a1e:	ecf4 3a01 	vldmia	r4!, {s7}
34181a22:	f1bb 0b01 	subs.w	fp, fp, #1
34181a26:	eea7 3a88 	vfma.f32	s6, s15, s16
34181a2a:	eee7 2aa4 	vfma.f32	s5, s15, s9
34181a2e:	eea7 2a85 	vfma.f32	s4, s15, s10
34181a32:	eee7 1aa5 	vfma.f32	s3, s15, s11
34181a36:	eea7 1a86 	vfma.f32	s2, s15, s12
34181a3a:	eee7 0aa6 	vfma.f32	s1, s15, s13
34181a3e:	eeb0 8a64 	vmov.f32	s16, s9
34181a42:	eea7 0a84 	vfma.f32	s0, s15, s8
34181a46:	eef0 4a45 	vmov.f32	s9, s10
34181a4a:	eea7 7aa3 	vfma.f32	s14, s15, s7
34181a4e:	eeb0 5a65 	vmov.f32	s10, s11
34181a52:	f1a8 0a04 	sub.w	sl, r8, #4
34181a56:	eef0 5a46 	vmov.f32	s11, s12
34181a5a:	eeb0 6a66 	vmov.f32	s12, s13
34181a5e:	eef0 6a44 	vmov.f32	s13, s8
34181a62:	f47f aee5 	bne.w	34181830 <tl_fir_scalar_f32+0x2b0>
34181a66:	3120      	adds	r1, #32
34181a68:	428f      	cmp	r7, r1
34181a6a:	ed83 3a00 	vstr	s6, [r3]
34181a6e:	edc3 2a01 	vstr	s5, [r3, #4]
34181a72:	ed83 2a02 	vstr	s4, [r3, #8]
34181a76:	edc3 1a03 	vstr	s3, [r3, #12]
34181a7a:	ed83 1a04 	vstr	s2, [r3, #16]
34181a7e:	edc3 0a05 	vstr	s1, [r3, #20]
34181a82:	ed83 0a06 	vstr	s0, [r3, #24]
34181a86:	ed83 7a07 	vstr	s14, [r3, #28]
34181a8a:	f10e 0e20 	add.w	lr, lr, #32
34181a8e:	f103 0320 	add.w	r3, r3, #32
34181a92:	f47f ad93 	bne.w	341815bc <tl_fir_scalar_f32+0x3c>
34181a96:	e9dd 2a00 	ldrd	r2, sl, [sp]
34181a9a:	f02a 0307 	bic.w	r3, sl, #7
34181a9e:	3308      	adds	r3, #8
34181aa0:	429a      	cmp	r2, r3
34181aa2:	dd19      	ble.n	34181ad8 <tl_fir_scalar_f32+0x558>
34181aa4:	eb0c 0282 	add.w	r2, ip, r2, lsl #2
34181aa8:	eb0c 0c83 	add.w	ip, ip, r3, lsl #2
34181aac:	4433      	add	r3, r6
34181aae:	eb00 0583 	add.w	r5, r0, r3, lsl #2
34181ab2:	eba2 030c 	sub.w	r3, r2, ip
34181ab6:	3b04      	subs	r3, #4
34181ab8:	ebc6 7786 	rsb	r7, r6, r6, lsl #30
34181abc:	089b      	lsrs	r3, r3, #2
34181abe:	eba9 0e87 	sub.w	lr, r9, r7, lsl #2
34181ac2:	3301      	adds	r3, #1
34181ac4:	00bf      	lsls	r7, r7, #2
34181ac6:	2e00      	cmp	r6, #0
34181ac8:	dc11      	bgt.n	34181aee <tl_fir_scalar_f32+0x56e>
34181aca:	2100      	movs	r1, #0
34181acc:	3b01      	subs	r3, #1
34181ace:	f105 0504 	add.w	r5, r5, #4
34181ad2:	f84c 1b04 	str.w	r1, [ip], #4
34181ad6:	d1f6      	bne.n	34181ac6 <tl_fir_scalar_f32+0x546>
34181ad8:	b003      	add	sp, #12
34181ada:	ecbd 8b02 	vpop	{d8}
34181ade:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181ae2:	ecec 7a01 	vstmia	ip!, {s15}
34181ae6:	4594      	cmp	ip, r2
34181ae8:	f105 0504 	add.w	r5, r5, #4
34181aec:	d0f4      	beq.n	34181ad8 <tl_fir_scalar_f32+0x558>
34181aee:	427b      	negs	r3, r7
34181af0:	3b04      	subs	r3, #4
34181af2:	089b      	lsrs	r3, r3, #2
34181af4:	3301      	adds	r3, #1
34181af6:	f013 0407 	ands.w	r4, r3, #7
34181afa:	4670      	mov	r0, lr
34181afc:	ed5f 7ab5 	vldr	s15, [pc, #-724]	@ 3418182c <tl_fir_scalar_f32+0x2ac>
34181b00:	eb05 0107 	add.w	r1, r5, r7
34181b04:	d039      	beq.n	34181b7a <tl_fir_scalar_f32+0x5fa>
34181b06:	2c01      	cmp	r4, #1
34181b08:	d02f      	beq.n	34181b6a <tl_fir_scalar_f32+0x5ea>
34181b0a:	2c02      	cmp	r4, #2
34181b0c:	d027      	beq.n	34181b5e <tl_fir_scalar_f32+0x5de>
34181b0e:	2c03      	cmp	r4, #3
34181b10:	d01f      	beq.n	34181b52 <tl_fir_scalar_f32+0x5d2>
34181b12:	2c04      	cmp	r4, #4
34181b14:	d017      	beq.n	34181b46 <tl_fir_scalar_f32+0x5c6>
34181b16:	2c05      	cmp	r4, #5
34181b18:	d00f      	beq.n	34181b3a <tl_fir_scalar_f32+0x5ba>
34181b1a:	2c06      	cmp	r4, #6
34181b1c:	d007      	beq.n	34181b2e <tl_fir_scalar_f32+0x5ae>
34181b1e:	ecf1 6a01 	vldmia	r1!, {s13}
34181b22:	ed1e 7a01 	vldr	s14, [lr, #-4]
34181b26:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b2a:	f1ae 0004 	sub.w	r0, lr, #4
34181b2e:	ecf1 6a01 	vldmia	r1!, {s13}
34181b32:	ed30 7a01 	vldmdb	r0!, {s14}
34181b36:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b3a:	ecf1 6a01 	vldmia	r1!, {s13}
34181b3e:	ed30 7a01 	vldmdb	r0!, {s14}
34181b42:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b46:	ecf1 6a01 	vldmia	r1!, {s13}
34181b4a:	ed30 7a01 	vldmdb	r0!, {s14}
34181b4e:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b52:	ecf1 6a01 	vldmia	r1!, {s13}
34181b56:	ed30 7a01 	vldmdb	r0!, {s14}
34181b5a:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b5e:	ecf1 6a01 	vldmia	r1!, {s13}
34181b62:	ed30 7a01 	vldmdb	r0!, {s14}
34181b66:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b6a:	ecf1 6a01 	vldmia	r1!, {s13}
34181b6e:	ed30 7a01 	vldmdb	r0!, {s14}
34181b72:	428d      	cmp	r5, r1
34181b74:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b78:	d0b3      	beq.n	34181ae2 <tl_fir_scalar_f32+0x562>
34181b7a:	08db      	lsrs	r3, r3, #3
34181b7c:	460c      	mov	r4, r1
34181b7e:	4606      	mov	r6, r0
34181b80:	ecf4 6a01 	vldmia	r4!, {s13}
34181b84:	ed10 7a01 	vldr	s14, [r0, #-4]
34181b88:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b8c:	edd1 6a01 	vldr	s13, [r1, #4]
34181b90:	ed16 7a02 	vldr	s14, [r6, #-8]
34181b94:	eee6 7a87 	vfma.f32	s15, s13, s14
34181b98:	edd4 6a01 	vldr	s13, [r4, #4]
34181b9c:	ed16 7a03 	vldr	s14, [r6, #-12]
34181ba0:	eee6 7a87 	vfma.f32	s15, s13, s14
34181ba4:	edd4 6a02 	vldr	s13, [r4, #8]
34181ba8:	ed16 7a04 	vldr	s14, [r6, #-16]
34181bac:	eee6 7a87 	vfma.f32	s15, s13, s14
34181bb0:	edd4 6a03 	vldr	s13, [r4, #12]
34181bb4:	ed16 7a05 	vldr	s14, [r6, #-20]	@ 0xffffffec
34181bb8:	eee6 7a87 	vfma.f32	s15, s13, s14
34181bbc:	edd4 6a04 	vldr	s13, [r4, #16]
34181bc0:	ed16 7a06 	vldr	s14, [r6, #-24]	@ 0xffffffe8
34181bc4:	eee6 7a87 	vfma.f32	s15, s13, s14
34181bc8:	edd4 6a05 	vldr	s13, [r4, #20]
34181bcc:	ed16 7a07 	vldr	s14, [r6, #-28]	@ 0xffffffe4
34181bd0:	eee6 7a87 	vfma.f32	s15, s13, s14
34181bd4:	edd4 6a06 	vldr	s13, [r4, #24]
34181bd8:	ed16 7a08 	vldr	s14, [r6, #-32]	@ 0xffffffe0
34181bdc:	3b01      	subs	r3, #1
34181bde:	eee6 7a87 	vfma.f32	s15, s13, s14
34181be2:	f1a0 0020 	sub.w	r0, r0, #32
34181be6:	f104 011c 	add.w	r1, r4, #28
34181bea:	d1c7      	bne.n	34181b7c <tl_fir_scalar_f32+0x5fc>
34181bec:	ecec 7a01 	vstmia	ip!, {s15}
34181bf0:	4594      	cmp	ip, r2
34181bf2:	f105 0504 	add.w	r5, r5, #4
34181bf6:	f47f af7a 	bne.w	34181aee <tl_fir_scalar_f32+0x56e>
34181bfa:	e76d      	b.n	34181ad8 <tl_fir_scalar_f32+0x558>
34181bfc:	eeb0 0a47 	vmov.f32	s0, s14
34181c00:	eef0 0a47 	vmov.f32	s1, s14
34181c04:	eeb0 1a47 	vmov.f32	s2, s14
34181c08:	eef0 1a47 	vmov.f32	s3, s14
34181c0c:	eeb0 2a47 	vmov.f32	s4, s14
34181c10:	eef0 2a47 	vmov.f32	s5, s14
34181c14:	eeb0 3a47 	vmov.f32	s6, s14
34181c18:	e725      	b.n	34181a66 <tl_fir_scalar_f32+0x4e6>
34181c1a:	2300      	movs	r3, #0
34181c1c:	e740      	b.n	34181aa0 <tl_fir_scalar_f32+0x520>
34181c1e:	bf00      	nop

34181c20 <run_translib>:
34181c20:	b510      	push	{r4, lr}
34181c22:	f44f 6480 	mov.w	r4, #1024	@ 0x400
34181c26:	b082      	sub	sp, #8
34181c28:	2240      	movs	r2, #64	@ 0x40
34181c2a:	4b04      	ldr	r3, [pc, #16]	@ (34181c3c <run_translib+0x1c>)
34181c2c:	4904      	ldr	r1, [pc, #16]	@ (34181c40 <run_translib+0x20>)
34181c2e:	4805      	ldr	r0, [pc, #20]	@ (34181c44 <run_translib+0x24>)
34181c30:	9400      	str	r4, [sp, #0]
34181c32:	f7ff fca5 	bl	34181580 <tl_fir_scalar_f32>
34181c36:	b002      	add	sp, #8
34181c38:	bd10      	pop	{r4, pc}
34181c3a:	bf00      	nop
34181c3c:	341c96e0 	.word	0x341c96e0
34181c40:	341ca6e0 	.word	0x341ca6e0
34181c44:	341ca7e0 	.word	0x341ca7e0

34181c48 <HAL_InitTick>:
34181c48:	b538      	push	{r3, r4, r5, lr}
34181c4a:	4b0f      	ldr	r3, [pc, #60]	@ (34181c88 <HAL_InitTick+0x40>)
34181c4c:	781b      	ldrb	r3, [r3, #0]
34181c4e:	b90b      	cbnz	r3, 34181c54 <HAL_InitTick+0xc>
34181c50:	2001      	movs	r0, #1
34181c52:	bd38      	pop	{r3, r4, r5, pc}
34181c54:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
34181c58:	fbb2 f3f3 	udiv	r3, r2, r3
34181c5c:	490b      	ldr	r1, [pc, #44]	@ (34181c8c <HAL_InitTick+0x44>)
34181c5e:	4605      	mov	r5, r0
34181c60:	6808      	ldr	r0, [r1, #0]
34181c62:	fbb0 f0f3 	udiv	r0, r0, r3
34181c66:	f000 f885 	bl	34181d74 <HAL_SYSTICK_Config>
34181c6a:	4604      	mov	r4, r0
34181c6c:	2800      	cmp	r0, #0
34181c6e:	d1ef      	bne.n	34181c50 <HAL_InitTick+0x8>
34181c70:	2d0f      	cmp	r5, #15
34181c72:	d8ed      	bhi.n	34181c50 <HAL_InitTick+0x8>
34181c74:	4602      	mov	r2, r0
34181c76:	4629      	mov	r1, r5
34181c78:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34181c7c:	f000 f840 	bl	34181d00 <HAL_NVIC_SetPriority>
34181c80:	4b03      	ldr	r3, [pc, #12]	@ (34181c90 <HAL_InitTick+0x48>)
34181c82:	4620      	mov	r0, r4
34181c84:	601d      	str	r5, [r3, #0]
34181c86:	bd38      	pop	{r3, r4, r5, pc}
34181c88:	341c1980 	.word	0x341c1980
34181c8c:	341c1988 	.word	0x341c1988
34181c90:	341c1984 	.word	0x341c1984

34181c94 <HAL_Init>:
34181c94:	2003      	movs	r0, #3
34181c96:	b510      	push	{r4, lr}
34181c98:	f000 f820 	bl	34181cdc <HAL_NVIC_SetPriorityGrouping>
34181c9c:	f006 fdd2 	bl	34188844 <SystemCoreClockUpdate>
34181ca0:	200f      	movs	r0, #15
34181ca2:	f7ff ffd1 	bl	34181c48 <HAL_InitTick>
34181ca6:	b110      	cbz	r0, 34181cae <HAL_Init+0x1a>
34181ca8:	2401      	movs	r4, #1
34181caa:	4620      	mov	r0, r4
34181cac:	bd10      	pop	{r4, pc}
34181cae:	4604      	mov	r4, r0
34181cb0:	f006 fc4c 	bl	3418854c <HAL_MspInit>
34181cb4:	4620      	mov	r0, r4
34181cb6:	bd10      	pop	{r4, pc}

34181cb8 <HAL_IncTick>:
34181cb8:	4a03      	ldr	r2, [pc, #12]	@ (34181cc8 <HAL_IncTick+0x10>)
34181cba:	4b04      	ldr	r3, [pc, #16]	@ (34181ccc <HAL_IncTick+0x14>)
34181cbc:	6811      	ldr	r1, [r2, #0]
34181cbe:	781b      	ldrb	r3, [r3, #0]
34181cc0:	440b      	add	r3, r1
34181cc2:	6013      	str	r3, [r2, #0]
34181cc4:	4770      	bx	lr
34181cc6:	bf00      	nop
34181cc8:	341cb7e0 	.word	0x341cb7e0
34181ccc:	341c1980 	.word	0x341c1980

34181cd0 <HAL_GetTick>:
34181cd0:	4b01      	ldr	r3, [pc, #4]	@ (34181cd8 <HAL_GetTick+0x8>)
34181cd2:	6818      	ldr	r0, [r3, #0]
34181cd4:	4770      	bx	lr
34181cd6:	bf00      	nop
34181cd8:	341cb7e0 	.word	0x341cb7e0

34181cdc <HAL_NVIC_SetPriorityGrouping>:
34181cdc:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
34181ce0:	4906      	ldr	r1, [pc, #24]	@ (34181cfc <HAL_NVIC_SetPriorityGrouping+0x20>)
34181ce2:	0203      	lsls	r3, r0, #8
34181ce4:	68ca      	ldr	r2, [r1, #12]
34181ce6:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34181cea:	ea02 020c 	and.w	r2, r2, ip
34181cee:	4313      	orrs	r3, r2
34181cf0:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
34181cf4:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181cf8:	60cb      	str	r3, [r1, #12]
34181cfa:	4770      	bx	lr
34181cfc:	e000ed00 	.word	0xe000ed00

34181d00 <HAL_NVIC_SetPriority>:
34181d00:	4b1a      	ldr	r3, [pc, #104]	@ (34181d6c <HAL_NVIC_SetPriority+0x6c>)
34181d02:	b510      	push	{r4, lr}
34181d04:	68db      	ldr	r3, [r3, #12]
34181d06:	f3c3 2302 	ubfx	r3, r3, #8, #3
34181d0a:	f1c3 0e07 	rsb	lr, r3, #7
34181d0e:	f1be 0f04 	cmp.w	lr, #4
34181d12:	f103 0404 	add.w	r4, r3, #4
34181d16:	bf28      	it	cs
34181d18:	f04f 0e04 	movcs.w	lr, #4
34181d1c:	2c06      	cmp	r4, #6
34181d1e:	d91b      	bls.n	34181d58 <HAL_NVIC_SetPriority+0x58>
34181d20:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
34181d24:	f1a3 0c03 	sub.w	ip, r3, #3
34181d28:	fa04 f30c 	lsl.w	r3, r4, ip
34181d2c:	ea22 0203 	bic.w	r2, r2, r3
34181d30:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
34181d34:	fa03 f30e 	lsl.w	r3, r3, lr
34181d38:	ea21 0303 	bic.w	r3, r1, r3
34181d3c:	fa03 f30c 	lsl.w	r3, r3, ip
34181d40:	4313      	orrs	r3, r2
34181d42:	011b      	lsls	r3, r3, #4
34181d44:	2800      	cmp	r0, #0
34181d46:	b2db      	uxtb	r3, r3
34181d48:	db09      	blt.n	34181d5e <HAL_NVIC_SetPriority+0x5e>
34181d4a:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
34181d4e:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
34181d52:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
34181d56:	bd10      	pop	{r4, pc}
34181d58:	2200      	movs	r2, #0
34181d5a:	4694      	mov	ip, r2
34181d5c:	e7e8      	b.n	34181d30 <HAL_NVIC_SetPriority+0x30>
34181d5e:	4a04      	ldr	r2, [pc, #16]	@ (34181d70 <HAL_NVIC_SetPriority+0x70>)
34181d60:	f000 000f 	and.w	r0, r0, #15
34181d64:	4402      	add	r2, r0
34181d66:	7613      	strb	r3, [r2, #24]
34181d68:	bd10      	pop	{r4, pc}
34181d6a:	bf00      	nop
34181d6c:	e000ed00 	.word	0xe000ed00
34181d70:	e000ecfc 	.word	0xe000ecfc

34181d74 <HAL_SYSTICK_Config>:
34181d74:	3801      	subs	r0, #1
34181d76:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
34181d7a:	d301      	bcc.n	34181d80 <HAL_SYSTICK_Config+0xc>
34181d7c:	2001      	movs	r0, #1
34181d7e:	4770      	bx	lr
34181d80:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
34181d84:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
34181d88:	2200      	movs	r2, #0
34181d8a:	2107      	movs	r1, #7
34181d8c:	b410      	push	{r4}
34181d8e:	4c05      	ldr	r4, [pc, #20]	@ (34181da4 <HAL_SYSTICK_Config+0x30>)
34181d90:	6158      	str	r0, [r3, #20]
34181d92:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
34181d96:	4610      	mov	r0, r2
34181d98:	619a      	str	r2, [r3, #24]
34181d9a:	f85d 4b04 	ldr.w	r4, [sp], #4
34181d9e:	6119      	str	r1, [r3, #16]
34181da0:	4770      	bx	lr
34181da2:	bf00      	nop
34181da4:	e000ed00 	.word	0xe000ed00

34181da8 <HAL_GPIO_Init>:
34181da8:	680b      	ldr	r3, [r1, #0]
34181daa:	2b00      	cmp	r3, #0
34181dac:	f000 81d1 	beq.w	34182152 <HAL_GPIO_Init+0x3aa>
34181db0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181db4:	4a81      	ldr	r2, [pc, #516]	@ (34181fbc <HAL_GPIO_Init+0x214>)
34181db6:	b083      	sub	sp, #12
34181db8:	4290      	cmp	r0, r2
34181dba:	f04f 0200 	mov.w	r2, #0
34181dbe:	f000 80f9 	beq.w	34181fb4 <HAL_GPIO_Init+0x20c>
34181dc2:	f04f 0b01 	mov.w	fp, #1
34181dc6:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 34181fc8 <HAL_GPIO_Init+0x220>
34181dca:	9100      	str	r1, [sp, #0]
34181dcc:	fa0b fc02 	lsl.w	ip, fp, r2
34181dd0:	ea1c 0903 	ands.w	r9, ip, r3
34181dd4:	f000 80a3 	beq.w	34181f1e <HAL_GPIO_Init+0x176>
34181dd8:	9900      	ldr	r1, [sp, #0]
34181dda:	0054      	lsls	r4, r2, #1
34181ddc:	684d      	ldr	r5, [r1, #4]
34181dde:	2103      	movs	r1, #3
34181de0:	f005 0703 	and.w	r7, r5, #3
34181de4:	fa01 f604 	lsl.w	r6, r1, r4
34181de8:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
34181dec:	9900      	ldr	r1, [sp, #0]
34181dee:	f1be 0f01 	cmp.w	lr, #1
34181df2:	ea6f 0606 	mvn.w	r6, r6
34181df6:	f8d1 a008 	ldr.w	sl, [r1, #8]
34181dfa:	f240 8098 	bls.w	34181f2e <HAL_GPIO_Init+0x186>
34181dfe:	2f03      	cmp	r7, #3
34181e00:	d102      	bne.n	34181e08 <HAL_GPIO_Init+0x60>
34181e02:	f1ba 0f01 	cmp.w	sl, #1
34181e06:	d009      	beq.n	34181e1c <HAL_GPIO_Init+0x74>
34181e08:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34181e0c:	fa0a fa04 	lsl.w	sl, sl, r4
34181e10:	ea0c 0c06 	and.w	ip, ip, r6
34181e14:	ea4a 0a0c 	orr.w	sl, sl, ip
34181e18:	f8c0 a00c 	str.w	sl, [r0, #12]
34181e1c:	fa07 f404 	lsl.w	r4, r7, r4
34181e20:	6807      	ldr	r7, [r0, #0]
34181e22:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
34181e26:	ea06 0607 	and.w	r6, r6, r7
34181e2a:	ea44 0406 	orr.w	r4, r4, r6
34181e2e:	6004      	str	r4, [r0, #0]
34181e30:	d075      	beq.n	34181f1e <HAL_GPIO_Init+0x176>
34181e32:	210f      	movs	r1, #15
34181e34:	f022 0403 	bic.w	r4, r2, #3
34181e38:	f002 0703 	and.w	r7, r2, #3
34181e3c:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34181e40:	00ff      	lsls	r7, r7, #3
34181e42:	fa01 fc07 	lsl.w	ip, r1, r7
34181e46:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
34181e4a:	495d      	ldr	r1, [pc, #372]	@ (34181fc0 <HAL_GPIO_Init+0x218>)
34181e4c:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34181e4e:	4288      	cmp	r0, r1
34181e50:	ea26 060c 	bic.w	r6, r6, ip
34181e54:	f000 80a8 	beq.w	34181fa8 <HAL_GPIO_Init+0x200>
34181e58:	495a      	ldr	r1, [pc, #360]	@ (34181fc4 <HAL_GPIO_Init+0x21c>)
34181e5a:	4288      	cmp	r0, r1
34181e5c:	d033      	beq.n	34181ec6 <HAL_GPIO_Init+0x11e>
34181e5e:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 34181fcc <HAL_GPIO_Init+0x224>
34181e62:	4560      	cmp	r0, ip
34181e64:	f000 816f 	beq.w	34182146 <HAL_GPIO_Init+0x39e>
34181e68:	f8df c164 	ldr.w	ip, [pc, #356]	@ 34181fd0 <HAL_GPIO_Init+0x228>
34181e6c:	4560      	cmp	r0, ip
34181e6e:	f000 8171 	beq.w	34182154 <HAL_GPIO_Init+0x3ac>
34181e72:	f8df c160 	ldr.w	ip, [pc, #352]	@ 34181fd4 <HAL_GPIO_Init+0x22c>
34181e76:	4560      	cmp	r0, ip
34181e78:	f000 815f 	beq.w	3418213a <HAL_GPIO_Init+0x392>
34181e7c:	f8df c158 	ldr.w	ip, [pc, #344]	@ 34181fd8 <HAL_GPIO_Init+0x230>
34181e80:	4560      	cmp	r0, ip
34181e82:	f000 8173 	beq.w	3418216c <HAL_GPIO_Init+0x3c4>
34181e86:	f8df c154 	ldr.w	ip, [pc, #340]	@ 34181fdc <HAL_GPIO_Init+0x234>
34181e8a:	4560      	cmp	r0, ip
34181e8c:	f000 8174 	beq.w	34182178 <HAL_GPIO_Init+0x3d0>
34181e90:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 34181fe0 <HAL_GPIO_Init+0x238>
34181e94:	4560      	cmp	r0, ip
34181e96:	f000 8175 	beq.w	34182184 <HAL_GPIO_Init+0x3dc>
34181e9a:	f8df c148 	ldr.w	ip, [pc, #328]	@ 34181fe4 <HAL_GPIO_Init+0x23c>
34181e9e:	4560      	cmp	r0, ip
34181ea0:	f000 815e 	beq.w	34182160 <HAL_GPIO_Init+0x3b8>
34181ea4:	f8df c140 	ldr.w	ip, [pc, #320]	@ 34181fe8 <HAL_GPIO_Init+0x240>
34181ea8:	4560      	cmp	r0, ip
34181eaa:	f000 8171 	beq.w	34182190 <HAL_GPIO_Init+0x3e8>
34181eae:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 34181fec <HAL_GPIO_Init+0x244>
34181eb2:	4560      	cmp	r0, ip
34181eb4:	bf0c      	ite	eq
34181eb6:	f04f 0c0b 	moveq.w	ip, #11
34181eba:	f04f 0c10 	movne.w	ip, #16
34181ebe:	fa0c f707 	lsl.w	r7, ip, r7
34181ec2:	433e      	orrs	r6, r7
34181ec4:	e004      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34181ec6:	f04f 0c02 	mov.w	ip, #2
34181eca:	fa0c f707 	lsl.w	r7, ip, r7
34181ece:	433e      	orrs	r6, r7
34181ed0:	6626      	str	r6, [r4, #96]	@ 0x60
34181ed2:	ea6f 0609 	mvn.w	r6, r9
34181ed6:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34181eda:	03ef      	lsls	r7, r5, #15
34181edc:	bf54      	ite	pl
34181ede:	4034      	andpl	r4, r6
34181ee0:	ea49 0404 	orrmi.w	r4, r9, r4
34181ee4:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34181ee8:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181eec:	03a9      	lsls	r1, r5, #14
34181eee:	bf54      	ite	pl
34181ef0:	4034      	andpl	r4, r6
34181ef2:	ea49 0404 	orrmi.w	r4, r9, r4
34181ef6:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
34181efa:	f8d8 4000 	ldr.w	r4, [r8]
34181efe:	02ef      	lsls	r7, r5, #11
34181f00:	bf54      	ite	pl
34181f02:	4034      	andpl	r4, r6
34181f04:	ea49 0404 	orrmi.w	r4, r9, r4
34181f08:	f8c8 4000 	str.w	r4, [r8]
34181f0c:	f8d8 4004 	ldr.w	r4, [r8, #4]
34181f10:	02a9      	lsls	r1, r5, #10
34181f12:	bf54      	ite	pl
34181f14:	4034      	andpl	r4, r6
34181f16:	ea49 0404 	orrmi.w	r4, r9, r4
34181f1a:	f8c8 4004 	str.w	r4, [r8, #4]
34181f1e:	3201      	adds	r2, #1
34181f20:	fa33 f402 	lsrs.w	r4, r3, r2
34181f24:	f47f af52 	bne.w	34181dcc <HAL_GPIO_Init+0x24>
34181f28:	b003      	add	sp, #12
34181f2a:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181f2e:	f8d0 e008 	ldr.w	lr, [r0, #8]
34181f32:	68c9      	ldr	r1, [r1, #12]
34181f34:	ea0e 0e06 	and.w	lr, lr, r6
34181f38:	40a1      	lsls	r1, r4
34181f3a:	ea41 0e0e 	orr.w	lr, r1, lr
34181f3e:	f8c0 e008 	str.w	lr, [r0, #8]
34181f42:	f8d0 e004 	ldr.w	lr, [r0, #4]
34181f46:	fa0a fa04 	lsl.w	sl, sl, r4
34181f4a:	ea2e 0e0c 	bic.w	lr, lr, ip
34181f4e:	f3c5 1c00 	ubfx	ip, r5, #4, #1
34181f52:	fa0c fc02 	lsl.w	ip, ip, r2
34181f56:	ea4c 0c0e 	orr.w	ip, ip, lr
34181f5a:	f8c0 c004 	str.w	ip, [r0, #4]
34181f5e:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34181f62:	2f02      	cmp	r7, #2
34181f64:	ea0c 0c06 	and.w	ip, ip, r6
34181f68:	ea4a 0a0c 	orr.w	sl, sl, ip
34181f6c:	f8c0 a00c 	str.w	sl, [r0, #12]
34181f70:	f47f af54 	bne.w	34181e1c <HAL_GPIO_Init+0x74>
34181f74:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
34181f78:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
34181f7c:	f8de 1020 	ldr.w	r1, [lr, #32]
34181f80:	f002 0c07 	and.w	ip, r2, #7
34181f84:	9101      	str	r1, [sp, #4]
34181f86:	9900      	ldr	r1, [sp, #0]
34181f88:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
34181f8c:	6909      	ldr	r1, [r1, #16]
34181f8e:	fa01 fa0c 	lsl.w	sl, r1, ip
34181f92:	210f      	movs	r1, #15
34181f94:	fa01 fc0c 	lsl.w	ip, r1, ip
34181f98:	9901      	ldr	r1, [sp, #4]
34181f9a:	ea21 0c0c 	bic.w	ip, r1, ip
34181f9e:	ea4a 0a0c 	orr.w	sl, sl, ip
34181fa2:	f8ce a020 	str.w	sl, [lr, #32]
34181fa6:	e739      	b.n	34181e1c <HAL_GPIO_Init+0x74>
34181fa8:	f04f 0c01 	mov.w	ip, #1
34181fac:	fa0c f707 	lsl.w	r7, ip, r7
34181fb0:	433e      	orrs	r6, r7
34181fb2:	e78d      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34181fb4:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 34181fc8 <HAL_GPIO_Init+0x220>
34181fb8:	e062      	b.n	34182080 <HAL_GPIO_Init+0x2d8>
34181fba:	bf00      	nop
34181fbc:	56020000 	.word	0x56020000
34181fc0:	56020400 	.word	0x56020400
34181fc4:	56020800 	.word	0x56020800
34181fc8:	56025000 	.word	0x56025000
34181fcc:	56020c00 	.word	0x56020c00
34181fd0:	56021000 	.word	0x56021000
34181fd4:	56021400 	.word	0x56021400
34181fd8:	56021800 	.word	0x56021800
34181fdc:	56021c00 	.word	0x56021c00
34181fe0:	56023400 	.word	0x56023400
34181fe4:	56023800 	.word	0x56023800
34181fe8:	56023c00 	.word	0x56023c00
34181fec:	56024000 	.word	0x56024000
34181ff0:	2c03      	cmp	r4, #3
34181ff2:	d101      	bne.n	34181ff8 <HAL_GPIO_Init+0x250>
34181ff4:	2e01      	cmp	r6, #1
34181ff6:	d006      	beq.n	34182006 <HAL_GPIO_Init+0x25e>
34181ff8:	68c5      	ldr	r5, [r0, #12]
34181ffa:	fa06 f60e 	lsl.w	r6, r6, lr
34181ffe:	ea0c 0505 	and.w	r5, ip, r5
34182002:	432e      	orrs	r6, r5
34182004:	60c6      	str	r6, [r0, #12]
34182006:	6805      	ldr	r5, [r0, #0]
34182008:	fa04 f40e 	lsl.w	r4, r4, lr
3418200c:	ea05 050c 	and.w	r5, r5, ip
34182010:	432c      	orrs	r4, r5
34182012:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
34182016:	6004      	str	r4, [r0, #0]
34182018:	d02d      	beq.n	34182076 <HAL_GPIO_Init+0x2ce>
3418201a:	260f      	movs	r6, #15
3418201c:	f022 0403 	bic.w	r4, r2, #3
34182020:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34182024:	f002 0503 	and.w	r5, r2, #3
34182028:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
3418202c:	00ed      	lsls	r5, r5, #3
3418202e:	fa06 f505 	lsl.w	r5, r6, r5
34182032:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34182034:	ea26 0505 	bic.w	r5, r6, r5
34182038:	6625      	str	r5, [r4, #96]	@ 0x60
3418203a:	03fe      	lsls	r6, r7, #15
3418203c:	ea6f 0509 	mvn.w	r5, r9
34182040:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34182044:	d476      	bmi.n	34182134 <HAL_GPIO_Init+0x38c>
34182046:	402c      	ands	r4, r5
34182048:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
3418204c:	03be      	lsls	r6, r7, #14
3418204e:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34182052:	d46c      	bmi.n	3418212e <HAL_GPIO_Init+0x386>
34182054:	402c      	ands	r4, r5
34182056:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
3418205a:	02fe      	lsls	r6, r7, #11
3418205c:	f8d8 4000 	ldr.w	r4, [r8]
34182060:	d462      	bmi.n	34182128 <HAL_GPIO_Init+0x380>
34182062:	402c      	ands	r4, r5
34182064:	f8c8 4000 	str.w	r4, [r8]
34182068:	02be      	lsls	r6, r7, #10
3418206a:	f8d8 4004 	ldr.w	r4, [r8, #4]
3418206e:	d458      	bmi.n	34182122 <HAL_GPIO_Init+0x37a>
34182070:	402c      	ands	r4, r5
34182072:	f8c8 4004 	str.w	r4, [r8, #4]
34182076:	3201      	adds	r2, #1
34182078:	fa33 f402 	lsrs.w	r4, r3, r2
3418207c:	f43f af54 	beq.w	34181f28 <HAL_GPIO_Init+0x180>
34182080:	2401      	movs	r4, #1
34182082:	fa04 f502 	lsl.w	r5, r4, r2
34182086:	ea13 0905 	ands.w	r9, r3, r5
3418208a:	d0f4      	beq.n	34182076 <HAL_GPIO_Init+0x2ce>
3418208c:	2603      	movs	r6, #3
3418208e:	684f      	ldr	r7, [r1, #4]
34182090:	fa02 fe04 	lsl.w	lr, r2, r4
34182094:	f007 0403 	and.w	r4, r7, #3
34182098:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
3418209c:	fa06 fc0e 	lsl.w	ip, r6, lr
341820a0:	f1ba 0f01 	cmp.w	sl, #1
341820a4:	ea6f 0c0c 	mvn.w	ip, ip
341820a8:	688e      	ldr	r6, [r1, #8]
341820aa:	d8a1      	bhi.n	34181ff0 <HAL_GPIO_Init+0x248>
341820ac:	fa06 f60e 	lsl.w	r6, r6, lr
341820b0:	f8d0 b008 	ldr.w	fp, [r0, #8]
341820b4:	9600      	str	r6, [sp, #0]
341820b6:	68ce      	ldr	r6, [r1, #12]
341820b8:	ea0c 0b0b 	and.w	fp, ip, fp
341820bc:	fa06 fa0e 	lsl.w	sl, r6, lr
341820c0:	ea4a 0a0b 	orr.w	sl, sl, fp
341820c4:	f8c0 a008 	str.w	sl, [r0, #8]
341820c8:	f8d0 a004 	ldr.w	sl, [r0, #4]
341820cc:	9e00      	ldr	r6, [sp, #0]
341820ce:	ea2a 0a05 	bic.w	sl, sl, r5
341820d2:	f3c7 1500 	ubfx	r5, r7, #4, #1
341820d6:	4095      	lsls	r5, r2
341820d8:	ea45 050a 	orr.w	r5, r5, sl
341820dc:	6045      	str	r5, [r0, #4]
341820de:	68c5      	ldr	r5, [r0, #12]
341820e0:	2c02      	cmp	r4, #2
341820e2:	ea0c 0505 	and.w	r5, ip, r5
341820e6:	ea46 0605 	orr.w	r6, r6, r5
341820ea:	60c6      	str	r6, [r0, #12]
341820ec:	d18b      	bne.n	34182006 <HAL_GPIO_Init+0x25e>
341820ee:	690d      	ldr	r5, [r1, #16]
341820f0:	f002 0a07 	and.w	sl, r2, #7
341820f4:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
341820f8:	fa05 f50a 	lsl.w	r5, r5, sl
341820fc:	9500      	str	r5, [sp, #0]
341820fe:	250f      	movs	r5, #15
34182100:	08d6      	lsrs	r6, r2, #3
34182102:	00b6      	lsls	r6, r6, #2
34182104:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
34182108:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
3418210c:	f8d6 b020 	ldr.w	fp, [r6, #32]
34182110:	fa05 fa0a 	lsl.w	sl, r5, sl
34182114:	9d00      	ldr	r5, [sp, #0]
34182116:	ea2b 0b0a 	bic.w	fp, fp, sl
3418211a:	ea45 050b 	orr.w	r5, r5, fp
3418211e:	6235      	str	r5, [r6, #32]
34182120:	e771      	b.n	34182006 <HAL_GPIO_Init+0x25e>
34182122:	ea49 0404 	orr.w	r4, r9, r4
34182126:	e7a4      	b.n	34182072 <HAL_GPIO_Init+0x2ca>
34182128:	ea44 0409 	orr.w	r4, r4, r9
3418212c:	e79a      	b.n	34182064 <HAL_GPIO_Init+0x2bc>
3418212e:	ea44 0409 	orr.w	r4, r4, r9
34182132:	e790      	b.n	34182056 <HAL_GPIO_Init+0x2ae>
34182134:	ea44 0409 	orr.w	r4, r4, r9
34182138:	e786      	b.n	34182048 <HAL_GPIO_Init+0x2a0>
3418213a:	f04f 0c05 	mov.w	ip, #5
3418213e:	fa0c f707 	lsl.w	r7, ip, r7
34182142:	433e      	orrs	r6, r7
34182144:	e6c4      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34182146:	f04f 0c03 	mov.w	ip, #3
3418214a:	fa0c f707 	lsl.w	r7, ip, r7
3418214e:	433e      	orrs	r6, r7
34182150:	e6be      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34182152:	4770      	bx	lr
34182154:	f04f 0c04 	mov.w	ip, #4
34182158:	fa0c f707 	lsl.w	r7, ip, r7
3418215c:	433e      	orrs	r6, r7
3418215e:	e6b7      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34182160:	f04f 0c09 	mov.w	ip, #9
34182164:	fa0c f707 	lsl.w	r7, ip, r7
34182168:	433e      	orrs	r6, r7
3418216a:	e6b1      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
3418216c:	f04f 0c06 	mov.w	ip, #6
34182170:	fa0c f707 	lsl.w	r7, ip, r7
34182174:	433e      	orrs	r6, r7
34182176:	e6ab      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34182178:	f04f 0c07 	mov.w	ip, #7
3418217c:	fa0c f707 	lsl.w	r7, ip, r7
34182180:	433e      	orrs	r6, r7
34182182:	e6a5      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34182184:	f04f 0c08 	mov.w	ip, #8
34182188:	fa0c f707 	lsl.w	r7, ip, r7
3418218c:	433e      	orrs	r6, r7
3418218e:	e69f      	b.n	34181ed0 <HAL_GPIO_Init+0x128>
34182190:	f04f 0c0a 	mov.w	ip, #10
34182194:	fa0c f707 	lsl.w	r7, ip, r7
34182198:	433e      	orrs	r6, r7
3418219a:	e699      	b.n	34181ed0 <HAL_GPIO_Init+0x128>

3418219c <HAL_GPIO_WritePin>:
3418219c:	b10a      	cbz	r2, 341821a2 <HAL_GPIO_WritePin+0x6>
3418219e:	6181      	str	r1, [r0, #24]
341821a0:	4770      	bx	lr
341821a2:	6281      	str	r1, [r0, #40]	@ 0x28
341821a4:	4770      	bx	lr
341821a6:	bf00      	nop

341821a8 <HAL_PWREx_ConfigSupply>:
341821a8:	b538      	push	{r3, r4, r5, lr}
341821aa:	4c0b      	ldr	r4, [pc, #44]	@ (341821d8 <HAL_PWREx_ConfigSupply+0x30>)
341821ac:	6823      	ldr	r3, [r4, #0]
341821ae:	f023 0304 	bic.w	r3, r3, #4
341821b2:	4303      	orrs	r3, r0
341821b4:	6023      	str	r3, [r4, #0]
341821b6:	f7ff fd8b 	bl	34181cd0 <HAL_GetTick>
341821ba:	4605      	mov	r5, r0
341821bc:	e005      	b.n	341821ca <HAL_PWREx_ConfigSupply+0x22>
341821be:	f7ff fd87 	bl	34181cd0 <HAL_GetTick>
341821c2:	1b40      	subs	r0, r0, r5
341821c4:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
341821c8:	d804      	bhi.n	341821d4 <HAL_PWREx_ConfigSupply+0x2c>
341821ca:	6a23      	ldr	r3, [r4, #32]
341821cc:	039b      	lsls	r3, r3, #14
341821ce:	d5f6      	bpl.n	341821be <HAL_PWREx_ConfigSupply+0x16>
341821d0:	2000      	movs	r0, #0
341821d2:	bd38      	pop	{r3, r4, r5, pc}
341821d4:	2001      	movs	r0, #1
341821d6:	bd38      	pop	{r3, r4, r5, pc}
341821d8:	56024800 	.word	0x56024800

341821dc <HAL_PWREx_ControlVoltageScaling>:
341821dc:	b538      	push	{r3, r4, r5, lr}
341821de:	4c0b      	ldr	r4, [pc, #44]	@ (3418220c <HAL_PWREx_ControlVoltageScaling+0x30>)
341821e0:	6a23      	ldr	r3, [r4, #32]
341821e2:	f023 0301 	bic.w	r3, r3, #1
341821e6:	4303      	orrs	r3, r0
341821e8:	6223      	str	r3, [r4, #32]
341821ea:	f7ff fd71 	bl	34181cd0 <HAL_GetTick>
341821ee:	4605      	mov	r5, r0
341821f0:	e005      	b.n	341821fe <HAL_PWREx_ControlVoltageScaling+0x22>
341821f2:	f7ff fd6d 	bl	34181cd0 <HAL_GetTick>
341821f6:	1b40      	subs	r0, r0, r5
341821f8:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
341821fc:	d804      	bhi.n	34182208 <HAL_PWREx_ControlVoltageScaling+0x2c>
341821fe:	6a23      	ldr	r3, [r4, #32]
34182200:	079b      	lsls	r3, r3, #30
34182202:	d5f6      	bpl.n	341821f2 <HAL_PWREx_ControlVoltageScaling+0x16>
34182204:	2000      	movs	r0, #0
34182206:	bd38      	pop	{r3, r4, r5, pc}
34182208:	2001      	movs	r0, #1
3418220a:	bd38      	pop	{r3, r4, r5, pc}
3418220c:	56024800 	.word	0x56024800

34182210 <RCC_IC_CheckPLLSources>:
34182210:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34182214:	d042      	beq.n	3418229c <RCC_IC_CheckPLLSources+0x8c>
34182216:	d813      	bhi.n	34182240 <RCC_IC_CheckPLLSources+0x30>
34182218:	2800      	cmp	r0, #0
3418221a:	d048      	beq.n	341822ae <RCC_IC_CheckPLLSources+0x9e>
3418221c:	4b2e      	ldr	r3, [pc, #184]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
3418221e:	685a      	ldr	r2, [r3, #4]
34182220:	0590      	lsls	r0, r2, #22
34182222:	d554      	bpl.n	341822ce <RCC_IC_CheckPLLSources+0xbe>
34182224:	2001      	movs	r0, #1
34182226:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418222a:	d017      	beq.n	3418225c <RCC_IC_CheckPLLSources+0x4c>
3418222c:	d81f      	bhi.n	3418226e <RCC_IC_CheckPLLSources+0x5e>
3418222e:	b361      	cbz	r1, 3418228a <RCC_IC_CheckPLLSources+0x7a>
34182230:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34182234:	d127      	bne.n	34182286 <RCC_IC_CheckPLLSources+0x76>
34182236:	4b28      	ldr	r3, [pc, #160]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
34182238:	685a      	ldr	r2, [r3, #4]
3418223a:	0592      	lsls	r2, r2, #22
3418223c:	d540      	bpl.n	341822c0 <RCC_IC_CheckPLLSources+0xb0>
3418223e:	4770      	bx	lr
34182240:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182244:	d141      	bne.n	341822ca <RCC_IC_CheckPLLSources+0xba>
34182246:	4b24      	ldr	r3, [pc, #144]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
34182248:	685a      	ldr	r2, [r3, #4]
3418224a:	0510      	lsls	r0, r2, #20
3418224c:	d4ea      	bmi.n	34182224 <RCC_IC_CheckPLLSources+0x14>
3418224e:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
34182252:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182256:	f3c0 60c0 	ubfx	r0, r0, #27, #1
3418225a:	d1e7      	bne.n	3418222c <RCC_IC_CheckPLLSources+0x1c>
3418225c:	4b1e      	ldr	r3, [pc, #120]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
3418225e:	685a      	ldr	r2, [r3, #4]
34182260:	0551      	lsls	r1, r2, #21
34182262:	d4ec      	bmi.n	3418223e <RCC_IC_CheckPLLSources+0x2e>
34182264:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
34182268:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
3418226c:	4770      	bx	lr
3418226e:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182272:	d108      	bne.n	34182286 <RCC_IC_CheckPLLSources+0x76>
34182274:	4b18      	ldr	r3, [pc, #96]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
34182276:	685a      	ldr	r2, [r3, #4]
34182278:	0512      	lsls	r2, r2, #20
3418227a:	bf5c      	itt	pl
3418227c:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
34182280:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
34182284:	4770      	bx	lr
34182286:	2000      	movs	r0, #0
34182288:	4770      	bx	lr
3418228a:	4b13      	ldr	r3, [pc, #76]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
3418228c:	685a      	ldr	r2, [r3, #4]
3418228e:	05d1      	lsls	r1, r2, #23
34182290:	d4d5      	bmi.n	3418223e <RCC_IC_CheckPLLSources+0x2e>
34182292:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
34182296:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
3418229a:	4770      	bx	lr
3418229c:	4b0e      	ldr	r3, [pc, #56]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
3418229e:	685a      	ldr	r2, [r3, #4]
341822a0:	0552      	lsls	r2, r2, #21
341822a2:	d4bf      	bmi.n	34182224 <RCC_IC_CheckPLLSources+0x14>
341822a4:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
341822a8:	f3c0 60c0 	ubfx	r0, r0, #27, #1
341822ac:	e7bb      	b.n	34182226 <RCC_IC_CheckPLLSources+0x16>
341822ae:	4b0a      	ldr	r3, [pc, #40]	@ (341822d8 <RCC_IC_CheckPLLSources+0xc8>)
341822b0:	685a      	ldr	r2, [r3, #4]
341822b2:	05d2      	lsls	r2, r2, #23
341822b4:	d4b6      	bmi.n	34182224 <RCC_IC_CheckPLLSources+0x14>
341822b6:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
341822ba:	f3c0 60c0 	ubfx	r0, r0, #27, #1
341822be:	e7b2      	b.n	34182226 <RCC_IC_CheckPLLSources+0x16>
341822c0:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
341822c4:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
341822c8:	4770      	bx	lr
341822ca:	2000      	movs	r0, #0
341822cc:	e7ab      	b.n	34182226 <RCC_IC_CheckPLLSources+0x16>
341822ce:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
341822d2:	f3c0 60c0 	ubfx	r0, r0, #27, #1
341822d6:	e7a6      	b.n	34182226 <RCC_IC_CheckPLLSources+0x16>
341822d8:	56028000 	.word	0x56028000

341822dc <RCC_PLL_Config>:
341822dc:	680b      	ldr	r3, [r1, #0]
341822de:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
341822e2:	2b02      	cmp	r3, #2
341822e4:	460c      	mov	r4, r1
341822e6:	4e66      	ldr	r6, [pc, #408]	@ (34182480 <RCC_PLL_Config+0x1a4>)
341822e8:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 34182494 <RCC_PLL_Config+0x1b8>
341822ec:	ea4f 1700 	mov.w	r7, r0, lsl #4
341822f0:	d007      	beq.n	34182302 <RCC_PLL_Config+0x26>
341822f2:	2b03      	cmp	r3, #3
341822f4:	d06b      	beq.n	341823ce <RCC_PLL_Config+0xf2>
341822f6:	2b01      	cmp	r3, #1
341822f8:	f000 8091 	beq.w	3418241e <RCC_PLL_Config+0x142>
341822fc:	2000      	movs	r0, #0
341822fe:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34182302:	f44f 7580 	mov.w	r5, #256	@ 0x100
34182306:	4b5f      	ldr	r3, [pc, #380]	@ (34182484 <RCC_PLL_Config+0x1a8>)
34182308:	4085      	lsls	r5, r0
3418230a:	601d      	str	r5, [r3, #0]
3418230c:	f7ff fce0 	bl	34181cd0 <HAL_GetTick>
34182310:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 34182490 <RCC_PLL_Config+0x1b4>
34182314:	4680      	mov	r8, r0
34182316:	e005      	b.n	34182324 <RCC_PLL_Config+0x48>
34182318:	f7ff fcda 	bl	34181cd0 <HAL_GetTick>
3418231c:	eba0 0308 	sub.w	r3, r0, r8
34182320:	2b01      	cmp	r3, #1
34182322:	d851      	bhi.n	341823c8 <RCC_PLL_Config+0xec>
34182324:	f8da 3004 	ldr.w	r3, [sl, #4]
34182328:	ea35 0303 	bics.w	r3, r5, r3
3418232c:	d0f4      	beq.n	34182318 <RCC_PLL_Config+0x3c>
3418232e:	f857 3009 	ldr.w	r3, [r7, r9]
34182332:	4a55      	ldr	r2, [pc, #340]	@ (34182488 <RCC_PLL_Config+0x1ac>)
34182334:	f043 0304 	orr.w	r3, r3, #4
34182338:	f847 3009 	str.w	r3, [r7, r9]
3418233c:	59bb      	ldr	r3, [r7, r6]
3418233e:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34182342:	51bb      	str	r3, [r7, r6]
34182344:	6923      	ldr	r3, [r4, #16]
34182346:	68a1      	ldr	r1, [r4, #8]
34182348:	021b      	lsls	r3, r3, #8
3418234a:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
3418234e:	6861      	ldr	r1, [r4, #4]
34182350:	59b8      	ldr	r0, [r7, r6]
34182352:	430b      	orrs	r3, r1
34182354:	494d      	ldr	r1, [pc, #308]	@ (3418248c <RCC_PLL_Config+0x1b0>)
34182356:	4001      	ands	r1, r0
34182358:	430b      	orrs	r3, r1
3418235a:	51bb      	str	r3, [r7, r6]
3418235c:	69a3      	ldr	r3, [r4, #24]
3418235e:	f857 1009 	ldr.w	r1, [r7, r9]
34182362:	6960      	ldr	r0, [r4, #20]
34182364:	061b      	lsls	r3, r3, #24
34182366:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
3418236a:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
3418236e:	430b      	orrs	r3, r1
34182370:	f847 3009 	str.w	r3, [r7, r9]
34182374:	58bb      	ldr	r3, [r7, r2]
34182376:	68e1      	ldr	r1, [r4, #12]
34182378:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
3418237c:	430b      	orrs	r3, r1
3418237e:	50bb      	str	r3, [r7, r2]
34182380:	f857 3009 	ldr.w	r3, [r7, r9]
34182384:	f023 0308 	bic.w	r3, r3, #8
34182388:	f847 3009 	str.w	r3, [r7, r9]
3418238c:	68e3      	ldr	r3, [r4, #12]
3418238e:	b12b      	cbz	r3, 3418239c <RCC_PLL_Config+0xc0>
34182390:	f857 3009 	ldr.w	r3, [r7, r9]
34182394:	f043 030a 	orr.w	r3, r3, #10
34182398:	f847 3009 	str.w	r3, [r7, r9]
3418239c:	f857 3009 	ldr.w	r3, [r7, r9]
341823a0:	4e3b      	ldr	r6, [pc, #236]	@ (34182490 <RCC_PLL_Config+0x1b4>)
341823a2:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
341823a6:	f043 0301 	orr.w	r3, r3, #1
341823aa:	f847 3009 	str.w	r3, [r7, r9]
341823ae:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
341823b2:	f7ff fc8d 	bl	34181cd0 <HAL_GetTick>
341823b6:	4604      	mov	r4, r0
341823b8:	6873      	ldr	r3, [r6, #4]
341823ba:	421d      	tst	r5, r3
341823bc:	d19e      	bne.n	341822fc <RCC_PLL_Config+0x20>
341823be:	f7ff fc87 	bl	34181cd0 <HAL_GetTick>
341823c2:	1b00      	subs	r0, r0, r4
341823c4:	2801      	cmp	r0, #1
341823c6:	d9f7      	bls.n	341823b8 <RCC_PLL_Config+0xdc>
341823c8:	2003      	movs	r0, #3
341823ca:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
341823ce:	684b      	ldr	r3, [r1, #4]
341823d0:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341823d4:	d04e      	beq.n	34182474 <RCC_PLL_Config+0x198>
341823d6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341823da:	d046      	beq.n	3418246a <RCC_PLL_Config+0x18e>
341823dc:	2b00      	cmp	r3, #0
341823de:	d03e      	beq.n	3418245e <RCC_PLL_Config+0x182>
341823e0:	f44f 7580 	mov.w	r5, #256	@ 0x100
341823e4:	4b27      	ldr	r3, [pc, #156]	@ (34182484 <RCC_PLL_Config+0x1a8>)
341823e6:	4085      	lsls	r5, r0
341823e8:	601d      	str	r5, [r3, #0]
341823ea:	f7ff fc71 	bl	34181cd0 <HAL_GetTick>
341823ee:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 34182490 <RCC_PLL_Config+0x1b4>
341823f2:	4680      	mov	r8, r0
341823f4:	e005      	b.n	34182402 <RCC_PLL_Config+0x126>
341823f6:	f7ff fc6b 	bl	34181cd0 <HAL_GetTick>
341823fa:	eba0 0308 	sub.w	r3, r0, r8
341823fe:	2b01      	cmp	r3, #1
34182400:	d8e2      	bhi.n	341823c8 <RCC_PLL_Config+0xec>
34182402:	f8d9 3004 	ldr.w	r3, [r9, #4]
34182406:	ea35 0303 	bics.w	r3, r5, r3
3418240a:	d0f4      	beq.n	341823f6 <RCC_PLL_Config+0x11a>
3418240c:	59bb      	ldr	r3, [r7, r6]
3418240e:	6862      	ldr	r2, [r4, #4]
34182410:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
34182414:	4313      	orrs	r3, r2
34182416:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
3418241a:	51bb      	str	r3, [r7, r6]
3418241c:	e76e      	b.n	341822fc <RCC_PLL_Config+0x20>
3418241e:	f44f 7480 	mov.w	r4, #256	@ 0x100
34182422:	f857 3009 	ldr.w	r3, [r7, r9]
34182426:	4084      	lsls	r4, r0
34182428:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
3418242c:	f847 3009 	str.w	r3, [r7, r9]
34182430:	4b14      	ldr	r3, [pc, #80]	@ (34182484 <RCC_PLL_Config+0x1a8>)
34182432:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 34182490 <RCC_PLL_Config+0x1b4>
34182436:	601c      	str	r4, [r3, #0]
34182438:	f7ff fc4a 	bl	34181cd0 <HAL_GetTick>
3418243c:	4605      	mov	r5, r0
3418243e:	e004      	b.n	3418244a <RCC_PLL_Config+0x16e>
34182440:	f7ff fc46 	bl	34181cd0 <HAL_GetTick>
34182444:	1b43      	subs	r3, r0, r5
34182446:	2b01      	cmp	r3, #1
34182448:	d8be      	bhi.n	341823c8 <RCC_PLL_Config+0xec>
3418244a:	f8d8 3004 	ldr.w	r3, [r8, #4]
3418244e:	ea34 0303 	bics.w	r3, r4, r3
34182452:	d0f5      	beq.n	34182440 <RCC_PLL_Config+0x164>
34182454:	59bb      	ldr	r3, [r7, r6]
34182456:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
3418245a:	51bb      	str	r3, [r7, r6]
3418245c:	e74e      	b.n	341822fc <RCC_PLL_Config+0x20>
3418245e:	4b0c      	ldr	r3, [pc, #48]	@ (34182490 <RCC_PLL_Config+0x1b4>)
34182460:	685b      	ldr	r3, [r3, #4]
34182462:	0719      	lsls	r1, r3, #28
34182464:	d4bc      	bmi.n	341823e0 <RCC_PLL_Config+0x104>
34182466:	2001      	movs	r0, #1
34182468:	e749      	b.n	341822fe <RCC_PLL_Config+0x22>
3418246a:	4b09      	ldr	r3, [pc, #36]	@ (34182490 <RCC_PLL_Config+0x1b4>)
3418246c:	685b      	ldr	r3, [r3, #4]
3418246e:	06db      	lsls	r3, r3, #27
34182470:	d4b6      	bmi.n	341823e0 <RCC_PLL_Config+0x104>
34182472:	e7f8      	b.n	34182466 <RCC_PLL_Config+0x18a>
34182474:	4b06      	ldr	r3, [pc, #24]	@ (34182490 <RCC_PLL_Config+0x1b4>)
34182476:	685b      	ldr	r3, [r3, #4]
34182478:	075a      	lsls	r2, r3, #29
3418247a:	d4b1      	bmi.n	341823e0 <RCC_PLL_Config+0x104>
3418247c:	e7f3      	b.n	34182466 <RCC_PLL_Config+0x18a>
3418247e:	bf00      	nop
34182480:	56028080 	.word	0x56028080
34182484:	56029000 	.word	0x56029000
34182488:	56028084 	.word	0x56028084
3418248c:	8c0000ff 	.word	0x8c0000ff
34182490:	56028000 	.word	0x56028000
34182494:	56028088 	.word	0x56028088

34182498 <HAL_RCC_OscConfig>:
34182498:	2800      	cmp	r0, #0
3418249a:	f000 8291 	beq.w	341829c0 <HAL_RCC_OscConfig+0x528>
3418249e:	4b9a      	ldr	r3, [pc, #616]	@ (34182708 <HAL_RCC_OscConfig+0x270>)
341824a0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341824a4:	6a1d      	ldr	r5, [r3, #32]
341824a6:	6a1e      	ldr	r6, [r3, #32]
341824a8:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
341824ac:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
341824b0:	b083      	sub	sp, #12
341824b2:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
341824b6:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
341824ba:	4604      	mov	r4, r0
341824bc:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
341824c0:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
341824c4:	685b      	ldr	r3, [r3, #4]
341824c6:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
341824ca:	9300      	str	r3, [sp, #0]
341824cc:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
341824d0:	9301      	str	r3, [sp, #4]
341824d2:	6803      	ldr	r3, [r0, #0]
341824d4:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
341824d8:	07d9      	lsls	r1, r3, #31
341824da:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
341824de:	d53c      	bpl.n	3418255a <HAL_RCC_OscConfig+0xc2>
341824e0:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
341824e4:	f000 80dd 	beq.w	341826a2 <HAL_RCC_OscConfig+0x20a>
341824e8:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
341824ec:	f000 80d9 	beq.w	341826a2 <HAL_RCC_OscConfig+0x20a>
341824f0:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
341824f4:	f000 80d1 	beq.w	3418269a <HAL_RCC_OscConfig+0x202>
341824f8:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
341824fc:	f000 8276 	beq.w	341829ec <HAL_RCC_OscConfig+0x554>
34182500:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
34182504:	f000 82f1 	beq.w	34182aea <HAL_RCC_OscConfig+0x652>
34182508:	9b01      	ldr	r3, [sp, #4]
3418250a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418250e:	f000 82f1 	beq.w	34182af4 <HAL_RCC_OscConfig+0x65c>
34182512:	6863      	ldr	r3, [r4, #4]
34182514:	2b10      	cmp	r3, #16
34182516:	f000 833e 	beq.w	34182b96 <HAL_RCC_OscConfig+0x6fe>
3418251a:	2b00      	cmp	r3, #0
3418251c:	f040 827c 	bne.w	34182a18 <HAL_RCC_OscConfig+0x580>
34182520:	2210      	movs	r2, #16
34182522:	4b7a      	ldr	r3, [pc, #488]	@ (3418270c <HAL_RCC_OscConfig+0x274>)
34182524:	601a      	str	r2, [r3, #0]
34182526:	4a78      	ldr	r2, [pc, #480]	@ (34182708 <HAL_RCC_OscConfig+0x270>)
34182528:	6d53      	ldr	r3, [r2, #84]	@ 0x54
3418252a:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
3418252e:	6553      	str	r3, [r2, #84]	@ 0x54
34182530:	f7ff fbce 	bl	34181cd0 <HAL_GetTick>
34182534:	6863      	ldr	r3, [r4, #4]
34182536:	4681      	mov	r9, r0
34182538:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 34182708 <HAL_RCC_OscConfig+0x270>
3418253c:	2b00      	cmp	r3, #0
3418253e:	f000 8266 	beq.w	34182a0e <HAL_RCC_OscConfig+0x576>
34182542:	e005      	b.n	34182550 <HAL_RCC_OscConfig+0xb8>
34182544:	f7ff fbc4 	bl	34181cd0 <HAL_GetTick>
34182548:	eba0 0009 	sub.w	r0, r0, r9
3418254c:	2864      	cmp	r0, #100	@ 0x64
3418254e:	d83c      	bhi.n	341825ca <HAL_RCC_OscConfig+0x132>
34182550:	f8da 3004 	ldr.w	r3, [sl, #4]
34182554:	06db      	lsls	r3, r3, #27
34182556:	d5f5      	bpl.n	34182544 <HAL_RCC_OscConfig+0xac>
34182558:	6823      	ldr	r3, [r4, #0]
3418255a:	0799      	lsls	r1, r3, #30
3418255c:	d439      	bmi.n	341825d2 <HAL_RCC_OscConfig+0x13a>
3418255e:	06d9      	lsls	r1, r3, #27
34182560:	d553      	bpl.n	3418260a <HAL_RCC_OscConfig+0x172>
34182562:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34182566:	f000 8189 	beq.w	3418287c <HAL_RCC_OscConfig+0x3e4>
3418256a:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
3418256e:	f000 8185 	beq.w	3418287c <HAL_RCC_OscConfig+0x3e4>
34182572:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
34182576:	f000 817d 	beq.w	34182874 <HAL_RCC_OscConfig+0x3dc>
3418257a:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
3418257e:	f000 830e 	beq.w	34182b9e <HAL_RCC_OscConfig+0x706>
34182582:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
34182586:	f000 8288 	beq.w	34182a9a <HAL_RCC_OscConfig+0x602>
3418258a:	9a01      	ldr	r2, [sp, #4]
3418258c:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182590:	f000 8288 	beq.w	34182aa4 <HAL_RCC_OscConfig+0x60c>
34182594:	69e3      	ldr	r3, [r4, #28]
34182596:	2b00      	cmp	r3, #0
34182598:	f000 832c 	beq.w	34182bf4 <HAL_RCC_OscConfig+0x75c>
3418259c:	2204      	movs	r2, #4
3418259e:	4f5a      	ldr	r7, [pc, #360]	@ (34182708 <HAL_RCC_OscConfig+0x270>)
341825a0:	6a21      	ldr	r1, [r4, #32]
341825a2:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
341825a4:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
341825a8:	430b      	orrs	r3, r1
341825aa:	647b      	str	r3, [r7, #68]	@ 0x44
341825ac:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
341825b0:	f7ff fb8e 	bl	34181cd0 <HAL_GetTick>
341825b4:	4680      	mov	r8, r0
341825b6:	687b      	ldr	r3, [r7, #4]
341825b8:	075a      	lsls	r2, r3, #29
341825ba:	f100 8329 	bmi.w	34182c10 <HAL_RCC_OscConfig+0x778>
341825be:	f7ff fb87 	bl	34181cd0 <HAL_GetTick>
341825c2:	eba0 0308 	sub.w	r3, r0, r8
341825c6:	2b01      	cmp	r3, #1
341825c8:	d9f5      	bls.n	341825b6 <HAL_RCC_OscConfig+0x11e>
341825ca:	2003      	movs	r0, #3
341825cc:	b003      	add	sp, #12
341825ce:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341825d2:	b13d      	cbz	r5, 341825e4 <HAL_RCC_OscConfig+0x14c>
341825d4:	b136      	cbz	r6, 341825e4 <HAL_RCC_OscConfig+0x14c>
341825d6:	2f00      	cmp	r7, #0
341825d8:	f040 81bd 	bne.w	34182956 <HAL_RCC_OscConfig+0x4be>
341825dc:	9a00      	ldr	r2, [sp, #0]
341825de:	05d2      	lsls	r2, r2, #23
341825e0:	f140 81b9 	bpl.w	34182956 <HAL_RCC_OscConfig+0x4be>
341825e4:	68e2      	ldr	r2, [r4, #12]
341825e6:	2a00      	cmp	r2, #0
341825e8:	d05d      	beq.n	341826a6 <HAL_RCC_OscConfig+0x20e>
341825ea:	4947      	ldr	r1, [pc, #284]	@ (34182708 <HAL_RCC_OscConfig+0x270>)
341825ec:	6920      	ldr	r0, [r4, #16]
341825ee:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
341825f0:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
341825f4:	4302      	orrs	r2, r0
341825f6:	648a      	str	r2, [r1, #72]	@ 0x48
341825f8:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
341825fa:	6960      	ldr	r0, [r4, #20]
341825fc:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
34182600:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182604:	648a      	str	r2, [r1, #72]	@ 0x48
34182606:	06d9      	lsls	r1, r3, #27
34182608:	d4ab      	bmi.n	34182562 <HAL_RCC_OscConfig+0xca>
3418260a:	071f      	lsls	r7, r3, #28
3418260c:	d516      	bpl.n	3418263c <HAL_RCC_OscConfig+0x1a4>
3418260e:	69a3      	ldr	r3, [r4, #24]
34182610:	2b00      	cmp	r3, #0
34182612:	f000 81d7 	beq.w	341829c4 <HAL_RCC_OscConfig+0x52c>
34182616:	2301      	movs	r3, #1
34182618:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 34182708 <HAL_RCC_OscConfig+0x270>
3418261c:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
34182620:	f7ff fb56 	bl	34181cd0 <HAL_GetTick>
34182624:	4607      	mov	r7, r0
34182626:	e004      	b.n	34182632 <HAL_RCC_OscConfig+0x19a>
34182628:	f7ff fb52 	bl	34181cd0 <HAL_GetTick>
3418262c:	1bc0      	subs	r0, r0, r7
3418262e:	2801      	cmp	r0, #1
34182630:	d8cb      	bhi.n	341825ca <HAL_RCC_OscConfig+0x132>
34182632:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182636:	07d8      	lsls	r0, r3, #31
34182638:	d5f6      	bpl.n	34182628 <HAL_RCC_OscConfig+0x190>
3418263a:	6823      	ldr	r3, [r4, #0]
3418263c:	075a      	lsls	r2, r3, #29
3418263e:	d536      	bpl.n	341826ae <HAL_RCC_OscConfig+0x216>
34182640:	68a3      	ldr	r3, [r4, #8]
34182642:	2b02      	cmp	r3, #2
34182644:	f000 824d 	beq.w	34182ae2 <HAL_RCC_OscConfig+0x64a>
34182648:	2b00      	cmp	r3, #0
3418264a:	f000 8168 	beq.w	3418291e <HAL_RCC_OscConfig+0x486>
3418264e:	f248 0202 	movw	r2, #32770	@ 0x8002
34182652:	4293      	cmp	r3, r2
34182654:	f000 82eb 	beq.w	34182c2e <HAL_RCC_OscConfig+0x796>
34182658:	4a2d      	ldr	r2, [pc, #180]	@ (34182710 <HAL_RCC_OscConfig+0x278>)
3418265a:	2102      	movs	r1, #2
3418265c:	4293      	cmp	r3, r2
3418265e:	f000 82f3 	beq.w	34182c48 <HAL_RCC_OscConfig+0x7b0>
34182662:	4a2a      	ldr	r2, [pc, #168]	@ (3418270c <HAL_RCC_OscConfig+0x274>)
34182664:	4b28      	ldr	r3, [pc, #160]	@ (34182708 <HAL_RCC_OscConfig+0x270>)
34182666:	6011      	str	r1, [r2, #0]
34182668:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
3418266a:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
3418266e:	641a      	str	r2, [r3, #64]	@ 0x40
34182670:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182672:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182676:	641a      	str	r2, [r3, #64]	@ 0x40
34182678:	f7ff fb2a 	bl	34181cd0 <HAL_GetTick>
3418267c:	4607      	mov	r7, r0
3418267e:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 34182708 <HAL_RCC_OscConfig+0x270>
34182682:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182686:	079b      	lsls	r3, r3, #30
34182688:	d411      	bmi.n	341826ae <HAL_RCC_OscConfig+0x216>
3418268a:	f7ff fb21 	bl	34181cd0 <HAL_GetTick>
3418268e:	f241 3388 	movw	r3, #5000	@ 0x1388
34182692:	1bc0      	subs	r0, r0, r7
34182694:	4298      	cmp	r0, r3
34182696:	d9f4      	bls.n	34182682 <HAL_RCC_OscConfig+0x1ea>
34182698:	e797      	b.n	341825ca <HAL_RCC_OscConfig+0x132>
3418269a:	9b00      	ldr	r3, [sp, #0]
3418269c:	05da      	lsls	r2, r3, #23
3418269e:	f57f af2b 	bpl.w	341824f8 <HAL_RCC_OscConfig+0x60>
341826a2:	6863      	ldr	r3, [r4, #4]
341826a4:	b9a3      	cbnz	r3, 341826d0 <HAL_RCC_OscConfig+0x238>
341826a6:	2001      	movs	r0, #1
341826a8:	b003      	add	sp, #12
341826aa:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341826ae:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
341826b0:	bb82      	cbnz	r2, 34182714 <HAL_RCC_OscConfig+0x27c>
341826b2:	6c62      	ldr	r2, [r4, #68]	@ 0x44
341826b4:	2a00      	cmp	r2, #0
341826b6:	d161      	bne.n	3418277c <HAL_RCC_OscConfig+0x2e4>
341826b8:	6e22      	ldr	r2, [r4, #96]	@ 0x60
341826ba:	2a00      	cmp	r2, #0
341826bc:	f040 809c 	bne.w	341827f8 <HAL_RCC_OscConfig+0x360>
341826c0:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
341826c2:	2a00      	cmp	r2, #0
341826c4:	f040 80ea 	bne.w	3418289c <HAL_RCC_OscConfig+0x404>
341826c8:	2000      	movs	r0, #0
341826ca:	b003      	add	sp, #12
341826cc:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341826d0:	f7ff fafe 	bl	34181cd0 <HAL_GetTick>
341826d4:	f8df a030 	ldr.w	sl, [pc, #48]	@ 34182708 <HAL_RCC_OscConfig+0x270>
341826d8:	4681      	mov	r9, r0
341826da:	e006      	b.n	341826ea <HAL_RCC_OscConfig+0x252>
341826dc:	f7ff faf8 	bl	34181cd0 <HAL_GetTick>
341826e0:	eba0 0009 	sub.w	r0, r0, r9
341826e4:	2864      	cmp	r0, #100	@ 0x64
341826e6:	f63f af70 	bhi.w	341825ca <HAL_RCC_OscConfig+0x132>
341826ea:	f8da 3004 	ldr.w	r3, [sl, #4]
341826ee:	06da      	lsls	r2, r3, #27
341826f0:	d5f4      	bpl.n	341826dc <HAL_RCC_OscConfig+0x244>
341826f2:	f7ff faed 	bl	34181cd0 <HAL_GetTick>
341826f6:	4681      	mov	r9, r0
341826f8:	f7ff faea 	bl	34181cd0 <HAL_GetTick>
341826fc:	eba0 0009 	sub.w	r0, r0, r9
34182700:	2801      	cmp	r0, #1
34182702:	d9f9      	bls.n	341826f8 <HAL_RCC_OscConfig+0x260>
34182704:	e728      	b.n	34182558 <HAL_RCC_OscConfig+0xc0>
34182706:	bf00      	nop
34182708:	56028000 	.word	0x56028000
3418270c:	56029000 	.word	0x56029000
34182710:	00018002 	.word	0x00018002
34182714:	4fb8      	ldr	r7, [pc, #736]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
34182716:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
34182718:	6b20      	ldr	r0, [r4, #48]	@ 0x30
3418271a:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
3418271e:	021b      	lsls	r3, r3, #8
34182720:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182724:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
34182726:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
3418272a:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
3418272e:	4303      	orrs	r3, r0
34182730:	4299      	cmp	r1, r3
34182732:	f000 81e4 	beq.w	34182afe <HAL_RCC_OscConfig+0x666>
34182736:	4bb0      	ldr	r3, [pc, #704]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
34182738:	685b      	ldr	r3, [r3, #4]
3418273a:	4baf      	ldr	r3, [pc, #700]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
3418273c:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182740:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
34182744:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182748:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
3418274c:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182750:	f000 81ad 	beq.w	34182aae <HAL_RCC_OscConfig+0x616>
34182754:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182758:	d108      	bne.n	3418276c <HAL_RCC_OscConfig+0x2d4>
3418275a:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
3418275e:	d0a2      	beq.n	341826a6 <HAL_RCC_OscConfig+0x20e>
34182760:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
34182764:	d09f      	beq.n	341826a6 <HAL_RCC_OscConfig+0x20e>
34182766:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
3418276a:	d09c      	beq.n	341826a6 <HAL_RCC_OscConfig+0x20e>
3418276c:	2000      	movs	r0, #0
3418276e:	f104 0128 	add.w	r1, r4, #40	@ 0x28
34182772:	f7ff fdb3 	bl	341822dc <RCC_PLL_Config>
34182776:	2800      	cmp	r0, #0
34182778:	d09b      	beq.n	341826b2 <HAL_RCC_OscConfig+0x21a>
3418277a:	e794      	b.n	341826a6 <HAL_RCC_OscConfig+0x20e>
3418277c:	4f9e      	ldr	r7, [pc, #632]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
3418277e:	6d63      	ldr	r3, [r4, #84]	@ 0x54
34182780:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
34182782:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
34182786:	021b      	lsls	r3, r3, #8
34182788:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
3418278c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418278e:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182792:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182796:	4303      	orrs	r3, r0
34182798:	4299      	cmp	r1, r3
3418279a:	f000 81d6 	beq.w	34182b4a <HAL_RCC_OscConfig+0x6b2>
3418279e:	4b96      	ldr	r3, [pc, #600]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
341827a0:	685b      	ldr	r3, [r3, #4]
341827a2:	4b95      	ldr	r3, [pc, #596]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
341827a4:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341827a8:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
341827ac:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341827b0:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
341827b4:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341827b8:	f000 817e 	beq.w	34182ab8 <HAL_RCC_OscConfig+0x620>
341827bc:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341827c0:	d111      	bne.n	341827e6 <HAL_RCC_OscConfig+0x34e>
341827c2:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341827c6:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
341827ca:	f43f af6c 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
341827ce:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
341827d2:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
341827d6:	f43f af66 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
341827da:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341827de:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341827e2:	f43f af60 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
341827e6:	2001      	movs	r0, #1
341827e8:	f104 0144 	add.w	r1, r4, #68	@ 0x44
341827ec:	f7ff fd76 	bl	341822dc <RCC_PLL_Config>
341827f0:	2800      	cmp	r0, #0
341827f2:	f43f af61 	beq.w	341826b8 <HAL_RCC_OscConfig+0x220>
341827f6:	e756      	b.n	341826a6 <HAL_RCC_OscConfig+0x20e>
341827f8:	4f7f      	ldr	r7, [pc, #508]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
341827fa:	6f23      	ldr	r3, [r4, #112]	@ 0x70
341827fc:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
341827fe:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
34182802:	021b      	lsls	r3, r3, #8
34182804:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182808:	6e60      	ldr	r0, [r4, #100]	@ 0x64
3418280a:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
3418280e:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182812:	4303      	orrs	r3, r0
34182814:	4299      	cmp	r1, r3
34182816:	f000 81c7 	beq.w	34182ba8 <HAL_RCC_OscConfig+0x710>
3418281a:	4b77      	ldr	r3, [pc, #476]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
3418281c:	685b      	ldr	r3, [r3, #4]
3418281e:	4b76      	ldr	r3, [pc, #472]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
34182820:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182824:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182828:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
3418282c:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182830:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182834:	f000 8147 	beq.w	34182ac6 <HAL_RCC_OscConfig+0x62e>
34182838:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
3418283c:	d111      	bne.n	34182862 <HAL_RCC_OscConfig+0x3ca>
3418283e:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182842:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34182846:	f43f af2e 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
3418284a:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
3418284e:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182852:	f43f af28 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182856:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418285a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418285e:	f43f af22 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182862:	2002      	movs	r0, #2
34182864:	f104 0160 	add.w	r1, r4, #96	@ 0x60
34182868:	f7ff fd38 	bl	341822dc <RCC_PLL_Config>
3418286c:	2800      	cmp	r0, #0
3418286e:	f43f af27 	beq.w	341826c0 <HAL_RCC_OscConfig+0x228>
34182872:	e718      	b.n	341826a6 <HAL_RCC_OscConfig+0x20e>
34182874:	9a00      	ldr	r2, [sp, #0]
34182876:	05d2      	lsls	r2, r2, #23
34182878:	f57f ae7f 	bpl.w	3418257a <HAL_RCC_OscConfig+0xe2>
3418287c:	69e2      	ldr	r2, [r4, #28]
3418287e:	2a00      	cmp	r2, #0
34182880:	f43f af11 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182884:	495c      	ldr	r1, [pc, #368]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
34182886:	6a60      	ldr	r0, [r4, #36]	@ 0x24
34182888:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
3418288a:	071f      	lsls	r7, r3, #28
3418288c:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
34182890:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182894:	644a      	str	r2, [r1, #68]	@ 0x44
34182896:	f57f aed1 	bpl.w	3418263c <HAL_RCC_OscConfig+0x1a4>
3418289a:	e6b8      	b.n	3418260e <HAL_RCC_OscConfig+0x176>
3418289c:	4f56      	ldr	r7, [pc, #344]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
3418289e:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
341828a2:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
341828a6:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
341828aa:	021b      	lsls	r3, r3, #8
341828ac:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341828b0:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
341828b4:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341828b8:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341828bc:	4303      	orrs	r3, r0
341828be:	4299      	cmp	r1, r3
341828c0:	f000 80bc 	beq.w	34182a3c <HAL_RCC_OscConfig+0x5a4>
341828c4:	4b4c      	ldr	r3, [pc, #304]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
341828c6:	685b      	ldr	r3, [r3, #4]
341828c8:	4b4b      	ldr	r3, [pc, #300]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
341828ca:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341828ce:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
341828d2:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341828d6:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
341828da:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341828de:	f000 80f9 	beq.w	34182ad4 <HAL_RCC_OscConfig+0x63c>
341828e2:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341828e6:	d111      	bne.n	3418290c <HAL_RCC_OscConfig+0x474>
341828e8:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341828ec:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
341828f0:	f43f aed9 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
341828f4:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
341828f8:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341828fc:	f43f aed3 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182900:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182904:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182908:	f43f aecd 	beq.w	341826a6 <HAL_RCC_OscConfig+0x20e>
3418290c:	2003      	movs	r0, #3
3418290e:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
34182912:	f7ff fce3 	bl	341822dc <RCC_PLL_Config>
34182916:	3800      	subs	r0, #0
34182918:	bf18      	it	ne
3418291a:	2001      	movne	r0, #1
3418291c:	e6c4      	b.n	341826a8 <HAL_RCC_OscConfig+0x210>
3418291e:	2202      	movs	r2, #2
34182920:	4b36      	ldr	r3, [pc, #216]	@ (341829fc <HAL_RCC_OscConfig+0x564>)
34182922:	4f35      	ldr	r7, [pc, #212]	@ (341829f8 <HAL_RCC_OscConfig+0x560>)
34182924:	601a      	str	r2, [r3, #0]
34182926:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182928:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
3418292c:	643b      	str	r3, [r7, #64]	@ 0x40
3418292e:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182930:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
34182934:	643b      	str	r3, [r7, #64]	@ 0x40
34182936:	f7ff f9cb 	bl	34181cd0 <HAL_GetTick>
3418293a:	4680      	mov	r8, r0
3418293c:	687b      	ldr	r3, [r7, #4]
3418293e:	0798      	lsls	r0, r3, #30
34182940:	f57f aeb5 	bpl.w	341826ae <HAL_RCC_OscConfig+0x216>
34182944:	f7ff f9c4 	bl	34181cd0 <HAL_GetTick>
34182948:	f241 3388 	movw	r3, #5000	@ 0x1388
3418294c:	eba0 0008 	sub.w	r0, r0, r8
34182950:	4298      	cmp	r0, r3
34182952:	d9f3      	bls.n	3418293c <HAL_RCC_OscConfig+0x4a4>
34182954:	e639      	b.n	341825ca <HAL_RCC_OscConfig+0x132>
34182956:	f1b8 0f00 	cmp.w	r8, #0
3418295a:	f000 8099 	beq.w	34182a90 <HAL_RCC_OscConfig+0x5f8>
3418295e:	f1bb 0f00 	cmp.w	fp, #0
34182962:	d103      	bne.n	3418296c <HAL_RCC_OscConfig+0x4d4>
34182964:	9a00      	ldr	r2, [sp, #0]
34182966:	0551      	lsls	r1, r2, #21
34182968:	f53f ae3c 	bmi.w	341825e4 <HAL_RCC_OscConfig+0x14c>
3418296c:	9a01      	ldr	r2, [sp, #4]
3418296e:	b91a      	cbnz	r2, 34182978 <HAL_RCC_OscConfig+0x4e0>
34182970:	9a00      	ldr	r2, [sp, #0]
34182972:	0512      	lsls	r2, r2, #20
34182974:	f53f ae36 	bmi.w	341825e4 <HAL_RCC_OscConfig+0x14c>
34182978:	68e3      	ldr	r3, [r4, #12]
3418297a:	2b00      	cmp	r3, #0
3418297c:	f000 8170 	beq.w	34182c60 <HAL_RCC_OscConfig+0x7c8>
34182980:	2308      	movs	r3, #8
34182982:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 341829f8 <HAL_RCC_OscConfig+0x560>
34182986:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
3418298a:	f7ff f9a1 	bl	34181cd0 <HAL_GetTick>
3418298e:	4682      	mov	sl, r0
34182990:	f8d9 3004 	ldr.w	r3, [r9, #4]
34182994:	071b      	lsls	r3, r3, #28
34182996:	f140 8171 	bpl.w	34182c7c <HAL_RCC_OscConfig+0x7e4>
3418299a:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
3418299e:	6922      	ldr	r2, [r4, #16]
341829a0:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
341829a4:	4313      	orrs	r3, r2
341829a6:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
341829aa:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
341829ae:	6962      	ldr	r2, [r4, #20]
341829b0:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
341829b4:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
341829b8:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
341829bc:	6823      	ldr	r3, [r4, #0]
341829be:	e5ce      	b.n	3418255e <HAL_RCC_OscConfig+0xc6>
341829c0:	2001      	movs	r0, #1
341829c2:	4770      	bx	lr
341829c4:	2201      	movs	r2, #1
341829c6:	4b0d      	ldr	r3, [pc, #52]	@ (341829fc <HAL_RCC_OscConfig+0x564>)
341829c8:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 341829f8 <HAL_RCC_OscConfig+0x560>
341829cc:	601a      	str	r2, [r3, #0]
341829ce:	f7ff f97f 	bl	34181cd0 <HAL_GetTick>
341829d2:	4607      	mov	r7, r0
341829d4:	e005      	b.n	341829e2 <HAL_RCC_OscConfig+0x54a>
341829d6:	f7ff f97b 	bl	34181cd0 <HAL_GetTick>
341829da:	1bc0      	subs	r0, r0, r7
341829dc:	2801      	cmp	r0, #1
341829de:	f63f adf4 	bhi.w	341825ca <HAL_RCC_OscConfig+0x132>
341829e2:	f8d8 3004 	ldr.w	r3, [r8, #4]
341829e6:	07d9      	lsls	r1, r3, #31
341829e8:	d4f5      	bmi.n	341829d6 <HAL_RCC_OscConfig+0x53e>
341829ea:	e626      	b.n	3418263a <HAL_RCC_OscConfig+0x1a2>
341829ec:	9b00      	ldr	r3, [sp, #0]
341829ee:	059b      	lsls	r3, r3, #22
341829f0:	f53f ae57 	bmi.w	341826a2 <HAL_RCC_OscConfig+0x20a>
341829f4:	e584      	b.n	34182500 <HAL_RCC_OscConfig+0x68>
341829f6:	bf00      	nop
341829f8:	56028000 	.word	0x56028000
341829fc:	56029000 	.word	0x56029000
34182a00:	f7ff f966 	bl	34181cd0 <HAL_GetTick>
34182a04:	eba0 0009 	sub.w	r0, r0, r9
34182a08:	2864      	cmp	r0, #100	@ 0x64
34182a0a:	f63f adde 	bhi.w	341825ca <HAL_RCC_OscConfig+0x132>
34182a0e:	f8da 3004 	ldr.w	r3, [sl, #4]
34182a12:	06d8      	lsls	r0, r3, #27
34182a14:	d4f4      	bmi.n	34182a00 <HAL_RCC_OscConfig+0x568>
34182a16:	e59f      	b.n	34182558 <HAL_RCC_OscConfig+0xc0>
34182a18:	f248 0210 	movw	r2, #32784	@ 0x8010
34182a1c:	4293      	cmp	r3, r2
34182a1e:	f000 813c 	beq.w	34182c9a <HAL_RCC_OscConfig+0x802>
34182a22:	4aaf      	ldr	r2, [pc, #700]	@ (34182ce0 <HAL_RCC_OscConfig+0x848>)
34182a24:	4293      	cmp	r3, r2
34182a26:	f47f ad7b 	bne.w	34182520 <HAL_RCC_OscConfig+0x88>
34182a2a:	2110      	movs	r1, #16
34182a2c:	4bad      	ldr	r3, [pc, #692]	@ (34182ce4 <HAL_RCC_OscConfig+0x84c>)
34182a2e:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182a30:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
34182a34:	655a      	str	r2, [r3, #84]	@ 0x54
34182a36:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182a3a:	e579      	b.n	34182530 <HAL_RCC_OscConfig+0x98>
34182a3c:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
34182a40:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
34182a44:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182a48:	428b      	cmp	r3, r1
34182a4a:	f47f af3b 	bne.w	341828c4 <HAL_RCC_OscConfig+0x42c>
34182a4e:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
34182a52:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
34182a56:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
34182a5a:	061b      	lsls	r3, r3, #24
34182a5c:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182a60:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182a64:	4299      	cmp	r1, r3
34182a66:	f47f af2d 	bne.w	341828c4 <HAL_RCC_OscConfig+0x42c>
34182a6a:	687b      	ldr	r3, [r7, #4]
34182a6c:	0518      	lsls	r0, r3, #20
34182a6e:	f100 818d 	bmi.w	34182d8c <HAL_RCC_OscConfig+0x8f4>
34182a72:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
34182a76:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182a7a:	687b      	ldr	r3, [r7, #4]
34182a7c:	f040 8166 	bne.w	34182d4c <HAL_RCC_OscConfig+0x8b4>
34182a80:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182a84:	f040 81be 	bne.w	34182e04 <HAL_RCC_OscConfig+0x96c>
34182a88:	2a01      	cmp	r2, #1
34182a8a:	f43f ae1d 	beq.w	341826c8 <HAL_RCC_OscConfig+0x230>
34182a8e:	e71b      	b.n	341828c8 <HAL_RCC_OscConfig+0x430>
34182a90:	9a00      	ldr	r2, [sp, #0]
34182a92:	0590      	lsls	r0, r2, #22
34182a94:	f53f ada6 	bmi.w	341825e4 <HAL_RCC_OscConfig+0x14c>
34182a98:	e761      	b.n	3418295e <HAL_RCC_OscConfig+0x4c6>
34182a9a:	9a00      	ldr	r2, [sp, #0]
34182a9c:	0550      	lsls	r0, r2, #21
34182a9e:	f53f aeed 	bmi.w	3418287c <HAL_RCC_OscConfig+0x3e4>
34182aa2:	e572      	b.n	3418258a <HAL_RCC_OscConfig+0xf2>
34182aa4:	9a00      	ldr	r2, [sp, #0]
34182aa6:	0511      	lsls	r1, r2, #20
34182aa8:	f57f ad74 	bpl.w	34182594 <HAL_RCC_OscConfig+0xfc>
34182aac:	e6e6      	b.n	3418287c <HAL_RCC_OscConfig+0x3e4>
34182aae:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
34182ab2:	f47f ae4f 	bne.w	34182754 <HAL_RCC_OscConfig+0x2bc>
34182ab6:	e5f6      	b.n	341826a6 <HAL_RCC_OscConfig+0x20e>
34182ab8:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182abc:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
34182ac0:	f47f ae7c 	bne.w	341827bc <HAL_RCC_OscConfig+0x324>
34182ac4:	e5ef      	b.n	341826a6 <HAL_RCC_OscConfig+0x20e>
34182ac6:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182aca:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34182ace:	f47f aeb3 	bne.w	34182838 <HAL_RCC_OscConfig+0x3a0>
34182ad2:	e5e8      	b.n	341826a6 <HAL_RCC_OscConfig+0x20e>
34182ad4:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182ad8:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182adc:	f47f af01 	bne.w	341828e2 <HAL_RCC_OscConfig+0x44a>
34182ae0:	e5e1      	b.n	341826a6 <HAL_RCC_OscConfig+0x20e>
34182ae2:	4a80      	ldr	r2, [pc, #512]	@ (34182ce4 <HAL_RCC_OscConfig+0x84c>)
34182ae4:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182ae8:	e5c6      	b.n	34182678 <HAL_RCC_OscConfig+0x1e0>
34182aea:	9b00      	ldr	r3, [sp, #0]
34182aec:	0558      	lsls	r0, r3, #21
34182aee:	f53f add8 	bmi.w	341826a2 <HAL_RCC_OscConfig+0x20a>
34182af2:	e509      	b.n	34182508 <HAL_RCC_OscConfig+0x70>
34182af4:	9b00      	ldr	r3, [sp, #0]
34182af6:	0519      	lsls	r1, r3, #20
34182af8:	f57f ad0b 	bpl.w	34182512 <HAL_RCC_OscConfig+0x7a>
34182afc:	e5d1      	b.n	341826a2 <HAL_RCC_OscConfig+0x20a>
34182afe:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
34182b02:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34182b04:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182b08:	428b      	cmp	r3, r1
34182b0a:	f47f ae14 	bne.w	34182736 <HAL_RCC_OscConfig+0x29e>
34182b0e:	6c23      	ldr	r3, [r4, #64]	@ 0x40
34182b10:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
34182b14:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
34182b16:	061b      	lsls	r3, r3, #24
34182b18:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182b1c:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182b20:	4299      	cmp	r1, r3
34182b22:	f47f ae08 	bne.w	34182736 <HAL_RCC_OscConfig+0x29e>
34182b26:	687b      	ldr	r3, [r7, #4]
34182b28:	05d9      	lsls	r1, r3, #23
34182b2a:	f100 80f0 	bmi.w	34182d0e <HAL_RCC_OscConfig+0x876>
34182b2e:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
34182b32:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182b36:	687b      	ldr	r3, [r7, #4]
34182b38:	f040 80e3 	bne.w	34182d02 <HAL_RCC_OscConfig+0x86a>
34182b3c:	05d8      	lsls	r0, r3, #23
34182b3e:	f100 8149 	bmi.w	34182dd4 <HAL_RCC_OscConfig+0x93c>
34182b42:	2a01      	cmp	r2, #1
34182b44:	f43f adb5 	beq.w	341826b2 <HAL_RCC_OscConfig+0x21a>
34182b48:	e5f7      	b.n	3418273a <HAL_RCC_OscConfig+0x2a2>
34182b4a:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
34182b4e:	6d21      	ldr	r1, [r4, #80]	@ 0x50
34182b50:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182b54:	428b      	cmp	r3, r1
34182b56:	f47f ae22 	bne.w	3418279e <HAL_RCC_OscConfig+0x306>
34182b5a:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
34182b5c:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
34182b60:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34182b62:	061b      	lsls	r3, r3, #24
34182b64:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182b68:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182b6c:	4299      	cmp	r1, r3
34182b6e:	f47f ae16 	bne.w	3418279e <HAL_RCC_OscConfig+0x306>
34182b72:	687b      	ldr	r3, [r7, #4]
34182b74:	059b      	lsls	r3, r3, #22
34182b76:	f100 80a4 	bmi.w	34182cc2 <HAL_RCC_OscConfig+0x82a>
34182b7a:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
34182b7e:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182b82:	687b      	ldr	r3, [r7, #4]
34182b84:	f040 8096 	bne.w	34182cb4 <HAL_RCC_OscConfig+0x81c>
34182b88:	059f      	lsls	r7, r3, #22
34182b8a:	f100 811c 	bmi.w	34182dc6 <HAL_RCC_OscConfig+0x92e>
34182b8e:	2a01      	cmp	r2, #1
34182b90:	f43f ad92 	beq.w	341826b8 <HAL_RCC_OscConfig+0x220>
34182b94:	e605      	b.n	341827a2 <HAL_RCC_OscConfig+0x30a>
34182b96:	4a53      	ldr	r2, [pc, #332]	@ (34182ce4 <HAL_RCC_OscConfig+0x84c>)
34182b98:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182b9c:	e4c8      	b.n	34182530 <HAL_RCC_OscConfig+0x98>
34182b9e:	9a00      	ldr	r2, [sp, #0]
34182ba0:	0597      	lsls	r7, r2, #22
34182ba2:	f53f ae6b 	bmi.w	3418287c <HAL_RCC_OscConfig+0x3e4>
34182ba6:	e4ec      	b.n	34182582 <HAL_RCC_OscConfig+0xea>
34182ba8:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
34182bac:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
34182bae:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182bb2:	428b      	cmp	r3, r1
34182bb4:	f47f ae31 	bne.w	3418281a <HAL_RCC_OscConfig+0x382>
34182bb8:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
34182bba:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
34182bbe:	6f60      	ldr	r0, [r4, #116]	@ 0x74
34182bc0:	061b      	lsls	r3, r3, #24
34182bc2:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182bc6:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182bca:	4299      	cmp	r1, r3
34182bcc:	f47f ae25 	bne.w	3418281a <HAL_RCC_OscConfig+0x382>
34182bd0:	687b      	ldr	r3, [r7, #4]
34182bd2:	055b      	lsls	r3, r3, #21
34182bd4:	f100 80c1 	bmi.w	34182d5a <HAL_RCC_OscConfig+0x8c2>
34182bd8:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182bdc:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182be0:	687b      	ldr	r3, [r7, #4]
34182be2:	f040 80ad 	bne.w	34182d40 <HAL_RCC_OscConfig+0x8a8>
34182be6:	055f      	lsls	r7, r3, #21
34182be8:	f100 80ef 	bmi.w	34182dca <HAL_RCC_OscConfig+0x932>
34182bec:	2a01      	cmp	r2, #1
34182bee:	f43f ad67 	beq.w	341826c0 <HAL_RCC_OscConfig+0x228>
34182bf2:	e614      	b.n	3418281e <HAL_RCC_OscConfig+0x386>
34182bf4:	2204      	movs	r2, #4
34182bf6:	4b3c      	ldr	r3, [pc, #240]	@ (34182ce8 <HAL_RCC_OscConfig+0x850>)
34182bf8:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 34182ce4 <HAL_RCC_OscConfig+0x84c>
34182bfc:	601a      	str	r2, [r3, #0]
34182bfe:	f7ff f867 	bl	34181cd0 <HAL_GetTick>
34182c02:	4607      	mov	r7, r0
34182c04:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182c08:	075b      	lsls	r3, r3, #29
34182c0a:	d40a      	bmi.n	34182c22 <HAL_RCC_OscConfig+0x78a>
34182c0c:	6823      	ldr	r3, [r4, #0]
34182c0e:	e4fc      	b.n	3418260a <HAL_RCC_OscConfig+0x172>
34182c10:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182c12:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34182c14:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
34182c18:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182c1c:	647b      	str	r3, [r7, #68]	@ 0x44
34182c1e:	6823      	ldr	r3, [r4, #0]
34182c20:	e4f3      	b.n	3418260a <HAL_RCC_OscConfig+0x172>
34182c22:	f7ff f855 	bl	34181cd0 <HAL_GetTick>
34182c26:	1bc3      	subs	r3, r0, r7
34182c28:	2b01      	cmp	r3, #1
34182c2a:	d9eb      	bls.n	34182c04 <HAL_RCC_OscConfig+0x76c>
34182c2c:	e4cd      	b.n	341825ca <HAL_RCC_OscConfig+0x132>
34182c2e:	2102      	movs	r1, #2
34182c30:	4b2c      	ldr	r3, [pc, #176]	@ (34182ce4 <HAL_RCC_OscConfig+0x84c>)
34182c32:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182c34:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182c38:	641a      	str	r2, [r3, #64]	@ 0x40
34182c3a:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182c3c:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182c40:	641a      	str	r2, [r3, #64]	@ 0x40
34182c42:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182c46:	e517      	b.n	34182678 <HAL_RCC_OscConfig+0x1e0>
34182c48:	4b26      	ldr	r3, [pc, #152]	@ (34182ce4 <HAL_RCC_OscConfig+0x84c>)
34182c4a:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182c4c:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182c50:	641a      	str	r2, [r3, #64]	@ 0x40
34182c52:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182c54:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
34182c58:	641a      	str	r2, [r3, #64]	@ 0x40
34182c5a:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182c5e:	e50b      	b.n	34182678 <HAL_RCC_OscConfig+0x1e0>
34182c60:	2208      	movs	r2, #8
34182c62:	4b21      	ldr	r3, [pc, #132]	@ (34182ce8 <HAL_RCC_OscConfig+0x850>)
34182c64:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 34182ce4 <HAL_RCC_OscConfig+0x84c>
34182c68:	601a      	str	r2, [r3, #0]
34182c6a:	f7ff f831 	bl	34181cd0 <HAL_GetTick>
34182c6e:	4681      	mov	r9, r0
34182c70:	f8da 3004 	ldr.w	r3, [sl, #4]
34182c74:	0718      	lsls	r0, r3, #28
34182c76:	d409      	bmi.n	34182c8c <HAL_RCC_OscConfig+0x7f4>
34182c78:	6823      	ldr	r3, [r4, #0]
34182c7a:	e470      	b.n	3418255e <HAL_RCC_OscConfig+0xc6>
34182c7c:	f7ff f828 	bl	34181cd0 <HAL_GetTick>
34182c80:	eba0 030a 	sub.w	r3, r0, sl
34182c84:	2b01      	cmp	r3, #1
34182c86:	f67f ae83 	bls.w	34182990 <HAL_RCC_OscConfig+0x4f8>
34182c8a:	e49e      	b.n	341825ca <HAL_RCC_OscConfig+0x132>
34182c8c:	f7ff f820 	bl	34181cd0 <HAL_GetTick>
34182c90:	eba0 0309 	sub.w	r3, r0, r9
34182c94:	2b01      	cmp	r3, #1
34182c96:	d9eb      	bls.n	34182c70 <HAL_RCC_OscConfig+0x7d8>
34182c98:	e497      	b.n	341825ca <HAL_RCC_OscConfig+0x132>
34182c9a:	2110      	movs	r1, #16
34182c9c:	4b11      	ldr	r3, [pc, #68]	@ (34182ce4 <HAL_RCC_OscConfig+0x84c>)
34182c9e:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182ca0:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182ca4:	655a      	str	r2, [r3, #84]	@ 0x54
34182ca6:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182ca8:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182cac:	655a      	str	r2, [r3, #84]	@ 0x54
34182cae:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182cb2:	e43d      	b.n	34182530 <HAL_RCC_OscConfig+0x98>
34182cb4:	0598      	lsls	r0, r3, #22
34182cb6:	f100 8081 	bmi.w	34182dbc <HAL_RCC_OscConfig+0x924>
34182cba:	2a03      	cmp	r2, #3
34182cbc:	f43f acfc 	beq.w	341826b8 <HAL_RCC_OscConfig+0x220>
34182cc0:	e56f      	b.n	341827a2 <HAL_RCC_OscConfig+0x30a>
34182cc2:	687b      	ldr	r3, [r7, #4]
34182cc4:	0599      	lsls	r1, r3, #22
34182cc6:	f100 808a 	bmi.w	34182dde <HAL_RCC_OscConfig+0x946>
34182cca:	2a02      	cmp	r2, #2
34182ccc:	f47f ad69 	bne.w	341827a2 <HAL_RCC_OscConfig+0x30a>
34182cd0:	f44f 7300 	mov.w	r3, #512	@ 0x200
34182cd4:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182cd8:	f7fe fffa 	bl	34181cd0 <HAL_GetTick>
34182cdc:	4680      	mov	r8, r0
34182cde:	e00c      	b.n	34182cfa <HAL_RCC_OscConfig+0x862>
34182ce0:	00018010 	.word	0x00018010
34182ce4:	56028000 	.word	0x56028000
34182ce8:	56029000 	.word	0x56029000
34182cec:	f7fe fff0 	bl	34181cd0 <HAL_GetTick>
34182cf0:	eba0 0008 	sub.w	r0, r0, r8
34182cf4:	2801      	cmp	r0, #1
34182cf6:	f63f acd6 	bhi.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182cfa:	687b      	ldr	r3, [r7, #4]
34182cfc:	059a      	lsls	r2, r3, #22
34182cfe:	d5f5      	bpl.n	34182cec <HAL_RCC_OscConfig+0x854>
34182d00:	e4da      	b.n	341826b8 <HAL_RCC_OscConfig+0x220>
34182d02:	05d9      	lsls	r1, r3, #23
34182d04:	d46d      	bmi.n	34182de2 <HAL_RCC_OscConfig+0x94a>
34182d06:	2a03      	cmp	r2, #3
34182d08:	f43f acd3 	beq.w	341826b2 <HAL_RCC_OscConfig+0x21a>
34182d0c:	e515      	b.n	3418273a <HAL_RCC_OscConfig+0x2a2>
34182d0e:	687b      	ldr	r3, [r7, #4]
34182d10:	05db      	lsls	r3, r3, #23
34182d12:	d468      	bmi.n	34182de6 <HAL_RCC_OscConfig+0x94e>
34182d14:	2a02      	cmp	r2, #2
34182d16:	f47f ad10 	bne.w	3418273a <HAL_RCC_OscConfig+0x2a2>
34182d1a:	f44f 7380 	mov.w	r3, #256	@ 0x100
34182d1e:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182d22:	f7fe ffd5 	bl	34181cd0 <HAL_GetTick>
34182d26:	4680      	mov	r8, r0
34182d28:	e006      	b.n	34182d38 <HAL_RCC_OscConfig+0x8a0>
34182d2a:	f7fe ffd1 	bl	34181cd0 <HAL_GetTick>
34182d2e:	eba0 0008 	sub.w	r0, r0, r8
34182d32:	2801      	cmp	r0, #1
34182d34:	f63f acb7 	bhi.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182d38:	687b      	ldr	r3, [r7, #4]
34182d3a:	05da      	lsls	r2, r3, #23
34182d3c:	d5f5      	bpl.n	34182d2a <HAL_RCC_OscConfig+0x892>
34182d3e:	e4b8      	b.n	341826b2 <HAL_RCC_OscConfig+0x21a>
34182d40:	0558      	lsls	r0, r3, #21
34182d42:	d452      	bmi.n	34182dea <HAL_RCC_OscConfig+0x952>
34182d44:	2a03      	cmp	r2, #3
34182d46:	f43f acbb 	beq.w	341826c0 <HAL_RCC_OscConfig+0x228>
34182d4a:	e568      	b.n	3418281e <HAL_RCC_OscConfig+0x386>
34182d4c:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182d50:	d14f      	bne.n	34182df2 <HAL_RCC_OscConfig+0x95a>
34182d52:	2a03      	cmp	r2, #3
34182d54:	f43f acb8 	beq.w	341826c8 <HAL_RCC_OscConfig+0x230>
34182d58:	e5b6      	b.n	341828c8 <HAL_RCC_OscConfig+0x430>
34182d5a:	687b      	ldr	r3, [r7, #4]
34182d5c:	0559      	lsls	r1, r3, #21
34182d5e:	d446      	bmi.n	34182dee <HAL_RCC_OscConfig+0x956>
34182d60:	2a02      	cmp	r2, #2
34182d62:	f47f ad5c 	bne.w	3418281e <HAL_RCC_OscConfig+0x386>
34182d66:	f44f 6380 	mov.w	r3, #1024	@ 0x400
34182d6a:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182d6e:	f7fe ffaf 	bl	34181cd0 <HAL_GetTick>
34182d72:	4680      	mov	r8, r0
34182d74:	e006      	b.n	34182d84 <HAL_RCC_OscConfig+0x8ec>
34182d76:	f7fe ffab 	bl	34181cd0 <HAL_GetTick>
34182d7a:	eba0 0008 	sub.w	r0, r0, r8
34182d7e:	2801      	cmp	r0, #1
34182d80:	f63f ac91 	bhi.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182d84:	687b      	ldr	r3, [r7, #4]
34182d86:	055b      	lsls	r3, r3, #21
34182d88:	d5f5      	bpl.n	34182d76 <HAL_RCC_OscConfig+0x8de>
34182d8a:	e499      	b.n	341826c0 <HAL_RCC_OscConfig+0x228>
34182d8c:	687b      	ldr	r3, [r7, #4]
34182d8e:	0519      	lsls	r1, r3, #20
34182d90:	d436      	bmi.n	34182e00 <HAL_RCC_OscConfig+0x968>
34182d92:	2a02      	cmp	r2, #2
34182d94:	f47f ad98 	bne.w	341828c8 <HAL_RCC_OscConfig+0x430>
34182d98:	f44f 6300 	mov.w	r3, #2048	@ 0x800
34182d9c:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182da0:	f7fe ff96 	bl	34181cd0 <HAL_GetTick>
34182da4:	4604      	mov	r4, r0
34182da6:	e005      	b.n	34182db4 <HAL_RCC_OscConfig+0x91c>
34182da8:	f7fe ff92 	bl	34181cd0 <HAL_GetTick>
34182dac:	1b00      	subs	r0, r0, r4
34182dae:	2801      	cmp	r0, #1
34182db0:	f63f ac79 	bhi.w	341826a6 <HAL_RCC_OscConfig+0x20e>
34182db4:	687b      	ldr	r3, [r7, #4]
34182db6:	051b      	lsls	r3, r3, #20
34182db8:	d5f6      	bpl.n	34182da8 <HAL_RCC_OscConfig+0x910>
34182dba:	e485      	b.n	341826c8 <HAL_RCC_OscConfig+0x230>
34182dbc:	2303      	movs	r3, #3
34182dbe:	429a      	cmp	r2, r3
34182dc0:	f43f ac7a 	beq.w	341826b8 <HAL_RCC_OscConfig+0x220>
34182dc4:	e4ed      	b.n	341827a2 <HAL_RCC_OscConfig+0x30a>
34182dc6:	2301      	movs	r3, #1
34182dc8:	e7f9      	b.n	34182dbe <HAL_RCC_OscConfig+0x926>
34182dca:	2301      	movs	r3, #1
34182dcc:	429a      	cmp	r2, r3
34182dce:	f43f ac77 	beq.w	341826c0 <HAL_RCC_OscConfig+0x228>
34182dd2:	e524      	b.n	3418281e <HAL_RCC_OscConfig+0x386>
34182dd4:	2301      	movs	r3, #1
34182dd6:	429a      	cmp	r2, r3
34182dd8:	f43f ac6b 	beq.w	341826b2 <HAL_RCC_OscConfig+0x21a>
34182ddc:	e4ad      	b.n	3418273a <HAL_RCC_OscConfig+0x2a2>
34182dde:	2302      	movs	r3, #2
34182de0:	e7ed      	b.n	34182dbe <HAL_RCC_OscConfig+0x926>
34182de2:	2303      	movs	r3, #3
34182de4:	e7f7      	b.n	34182dd6 <HAL_RCC_OscConfig+0x93e>
34182de6:	2302      	movs	r3, #2
34182de8:	e7f5      	b.n	34182dd6 <HAL_RCC_OscConfig+0x93e>
34182dea:	2303      	movs	r3, #3
34182dec:	e7ee      	b.n	34182dcc <HAL_RCC_OscConfig+0x934>
34182dee:	2302      	movs	r3, #2
34182df0:	e7ec      	b.n	34182dcc <HAL_RCC_OscConfig+0x934>
34182df2:	2303      	movs	r3, #3
34182df4:	429a      	cmp	r2, r3
34182df6:	f04f 0000 	mov.w	r0, #0
34182dfa:	f43f ac55 	beq.w	341826a8 <HAL_RCC_OscConfig+0x210>
34182dfe:	e563      	b.n	341828c8 <HAL_RCC_OscConfig+0x430>
34182e00:	2302      	movs	r3, #2
34182e02:	e7f7      	b.n	34182df4 <HAL_RCC_OscConfig+0x95c>
34182e04:	2301      	movs	r3, #1
34182e06:	e7f5      	b.n	34182df4 <HAL_RCC_OscConfig+0x95c>

34182e08 <HAL_RCC_GetCpuClockFreq>:
34182e08:	4a22      	ldr	r2, [pc, #136]	@ (34182e94 <HAL_RCC_GetCpuClockFreq+0x8c>)
34182e0a:	6a13      	ldr	r3, [r2, #32]
34182e0c:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34182e10:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34182e14:	d01e      	beq.n	34182e54 <HAL_RCC_GetCpuClockFreq+0x4c>
34182e16:	d805      	bhi.n	34182e24 <HAL_RCC_GetCpuClockFreq+0x1c>
34182e18:	b1f3      	cbz	r3, 34182e58 <HAL_RCC_GetCpuClockFreq+0x50>
34182e1a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182e1c:	059b      	lsls	r3, r3, #22
34182e1e:	d523      	bpl.n	34182e68 <HAL_RCC_GetCpuClockFreq+0x60>
34182e20:	481d      	ldr	r0, [pc, #116]	@ (34182e98 <HAL_RCC_GetCpuClockFreq+0x90>)
34182e22:	4770      	bx	lr
34182e24:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34182e28:	d11c      	bne.n	34182e64 <HAL_RCC_GetCpuClockFreq+0x5c>
34182e2a:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
34182e2e:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34182e32:	f3c0 4007 	ubfx	r0, r0, #16, #8
34182e36:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182e3a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182e3e:	b510      	push	{r4, lr}
34182e40:	f100 0401 	add.w	r4, r0, #1
34182e44:	d01a      	beq.n	34182e7c <HAL_RCC_GetCpuClockFreq+0x74>
34182e46:	d811      	bhi.n	34182e6c <HAL_RCC_GetCpuClockFreq+0x64>
34182e48:	b1fb      	cbz	r3, 34182e8a <HAL_RCC_GetCpuClockFreq+0x82>
34182e4a:	f002 fae3 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34182e4e:	fbb0 f0f4 	udiv	r0, r0, r4
34182e52:	bd10      	pop	{r4, pc}
34182e54:	4811      	ldr	r0, [pc, #68]	@ (34182e9c <HAL_RCC_GetCpuClockFreq+0x94>)
34182e56:	4770      	bx	lr
34182e58:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34182e5a:	4811      	ldr	r0, [pc, #68]	@ (34182ea0 <HAL_RCC_GetCpuClockFreq+0x98>)
34182e5c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34182e60:	40d8      	lsrs	r0, r3
34182e62:	4770      	bx	lr
34182e64:	2000      	movs	r0, #0
34182e66:	4770      	bx	lr
34182e68:	480e      	ldr	r0, [pc, #56]	@ (34182ea4 <HAL_RCC_GetCpuClockFreq+0x9c>)
34182e6a:	4770      	bx	lr
34182e6c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182e70:	d109      	bne.n	34182e86 <HAL_RCC_GetCpuClockFreq+0x7e>
34182e72:	f002 fc43 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34182e76:	fbb0 f0f4 	udiv	r0, r0, r4
34182e7a:	bd10      	pop	{r4, pc}
34182e7c:	f002 fb84 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34182e80:	fbb0 f0f4 	udiv	r0, r0, r4
34182e84:	bd10      	pop	{r4, pc}
34182e86:	2000      	movs	r0, #0
34182e88:	bd10      	pop	{r4, pc}
34182e8a:	f002 fa09 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34182e8e:	fbb0 f0f4 	udiv	r0, r0, r4
34182e92:	bd10      	pop	{r4, pc}
34182e94:	56028000 	.word	0x56028000
34182e98:	00f42400 	.word	0x00f42400
34182e9c:	02dc6c00 	.word	0x02dc6c00
34182ea0:	03d09000 	.word	0x03d09000
34182ea4:	003d0900 	.word	0x003d0900

34182ea8 <HAL_RCC_ClockConfig>:
34182ea8:	2800      	cmp	r0, #0
34182eaa:	f000 811b 	beq.w	341830e4 <HAL_RCC_ClockConfig+0x23c>
34182eae:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34182eb2:	6803      	ldr	r3, [r0, #0]
34182eb4:	4604      	mov	r4, r0
34182eb6:	f013 0108 	ands.w	r1, r3, #8
34182eba:	d00b      	beq.n	34182ed4 <HAL_RCC_ClockConfig+0x2c>
34182ebc:	4896      	ldr	r0, [pc, #600]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182ebe:	6925      	ldr	r5, [r4, #16]
34182ec0:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34182ec2:	f002 0207 	and.w	r2, r2, #7
34182ec6:	4295      	cmp	r5, r2
34182ec8:	d904      	bls.n	34182ed4 <HAL_RCC_ClockConfig+0x2c>
34182eca:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34182ecc:	f022 0207 	bic.w	r2, r2, #7
34182ed0:	432a      	orrs	r2, r5
34182ed2:	6242      	str	r2, [r0, #36]	@ 0x24
34182ed4:	f013 0010 	ands.w	r0, r3, #16
34182ed8:	d00b      	beq.n	34182ef2 <HAL_RCC_ClockConfig+0x4a>
34182eda:	4d8f      	ldr	r5, [pc, #572]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182edc:	6966      	ldr	r6, [r4, #20]
34182ede:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34182ee0:	f002 0270 	and.w	r2, r2, #112	@ 0x70
34182ee4:	4296      	cmp	r6, r2
34182ee6:	d904      	bls.n	34182ef2 <HAL_RCC_ClockConfig+0x4a>
34182ee8:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34182eea:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
34182eee:	4332      	orrs	r2, r6
34182ef0:	626a      	str	r2, [r5, #36]	@ 0x24
34182ef2:	f013 0520 	ands.w	r5, r3, #32
34182ef6:	d00b      	beq.n	34182f10 <HAL_RCC_ClockConfig+0x68>
34182ef8:	4e87      	ldr	r6, [pc, #540]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182efa:	69a7      	ldr	r7, [r4, #24]
34182efc:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34182efe:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
34182f02:	4297      	cmp	r7, r2
34182f04:	d904      	bls.n	34182f10 <HAL_RCC_ClockConfig+0x68>
34182f06:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34182f08:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
34182f0c:	433a      	orrs	r2, r7
34182f0e:	6272      	str	r2, [r6, #36]	@ 0x24
34182f10:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
34182f14:	d00d      	beq.n	34182f32 <HAL_RCC_ClockConfig+0x8a>
34182f16:	4f80      	ldr	r7, [pc, #512]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182f18:	f8d4 c01c 	ldr.w	ip, [r4, #28]
34182f1c:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182f1e:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34182f22:	4594      	cmp	ip, r2
34182f24:	d905      	bls.n	34182f32 <HAL_RCC_ClockConfig+0x8a>
34182f26:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182f28:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
34182f2c:	ea42 020c 	orr.w	r2, r2, ip
34182f30:	627a      	str	r2, [r7, #36]	@ 0x24
34182f32:	075f      	lsls	r7, r3, #29
34182f34:	d53e      	bpl.n	34182fb4 <HAL_RCC_ClockConfig+0x10c>
34182f36:	4f78      	ldr	r7, [pc, #480]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182f38:	f8d4 c00c 	ldr.w	ip, [r4, #12]
34182f3c:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182f3e:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
34182f42:	4594      	cmp	ip, r2
34182f44:	d905      	bls.n	34182f52 <HAL_RCC_ClockConfig+0xaa>
34182f46:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182f48:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
34182f4c:	ea42 020c 	orr.w	r2, r2, ip
34182f50:	627a      	str	r2, [r7, #36]	@ 0x24
34182f52:	07df      	lsls	r7, r3, #31
34182f54:	d46c      	bmi.n	34183030 <HAL_RCC_ClockConfig+0x188>
34182f56:	079b      	lsls	r3, r3, #30
34182f58:	f140 80a2 	bpl.w	341830a0 <HAL_RCC_ClockConfig+0x1f8>
34182f5c:	68a6      	ldr	r6, [r4, #8]
34182f5e:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
34182f62:	f000 80ac 	beq.w	341830be <HAL_RCC_ClockConfig+0x216>
34182f66:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
34182f6a:	f000 80db 	beq.w	34183124 <HAL_RCC_ClockConfig+0x27c>
34182f6e:	4b6a      	ldr	r3, [pc, #424]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182f70:	685b      	ldr	r3, [r3, #4]
34182f72:	2e00      	cmp	r6, #0
34182f74:	f040 80b8 	bne.w	341830e8 <HAL_RCC_ClockConfig+0x240>
34182f78:	0718      	lsls	r0, r3, #28
34182f7a:	f140 80a5 	bpl.w	341830c8 <HAL_RCC_ClockConfig+0x220>
34182f7e:	4d66      	ldr	r5, [pc, #408]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182f80:	f241 3788 	movw	r7, #5000	@ 0x1388
34182f84:	6a2b      	ldr	r3, [r5, #32]
34182f86:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34182f8a:	4333      	orrs	r3, r6
34182f8c:	622b      	str	r3, [r5, #32]
34182f8e:	f7fe fe9f 	bl	34181cd0 <HAL_GetTick>
34182f92:	4606      	mov	r6, r0
34182f94:	e005      	b.n	34182fa2 <HAL_RCC_ClockConfig+0xfa>
34182f96:	f7fe fe9b 	bl	34181cd0 <HAL_GetTick>
34182f9a:	1b80      	subs	r0, r0, r6
34182f9c:	42b8      	cmp	r0, r7
34182f9e:	f200 8099 	bhi.w	341830d4 <HAL_RCC_ClockConfig+0x22c>
34182fa2:	6a2b      	ldr	r3, [r5, #32]
34182fa4:	68a2      	ldr	r2, [r4, #8]
34182fa6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182faa:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34182fae:	d1f2      	bne.n	34182f96 <HAL_RCC_ClockConfig+0xee>
34182fb0:	6823      	ldr	r3, [r4, #0]
34182fb2:	e06b      	b.n	3418308c <HAL_RCC_ClockConfig+0x1e4>
34182fb4:	07da      	lsls	r2, r3, #31
34182fb6:	d43b      	bmi.n	34183030 <HAL_RCC_ClockConfig+0x188>
34182fb8:	079b      	lsls	r3, r3, #30
34182fba:	d4cf      	bmi.n	34182f5c <HAL_RCC_ClockConfig+0xb4>
34182fbc:	b159      	cbz	r1, 34182fd6 <HAL_RCC_ClockConfig+0x12e>
34182fbe:	4a56      	ldr	r2, [pc, #344]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182fc0:	6921      	ldr	r1, [r4, #16]
34182fc2:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182fc4:	f003 0307 	and.w	r3, r3, #7
34182fc8:	4299      	cmp	r1, r3
34182fca:	d204      	bcs.n	34182fd6 <HAL_RCC_ClockConfig+0x12e>
34182fcc:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182fce:	f023 0307 	bic.w	r3, r3, #7
34182fd2:	430b      	orrs	r3, r1
34182fd4:	6253      	str	r3, [r2, #36]	@ 0x24
34182fd6:	b158      	cbz	r0, 34182ff0 <HAL_RCC_ClockConfig+0x148>
34182fd8:	4a4f      	ldr	r2, [pc, #316]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182fda:	6961      	ldr	r1, [r4, #20]
34182fdc:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182fde:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34182fe2:	4299      	cmp	r1, r3
34182fe4:	d204      	bcs.n	34182ff0 <HAL_RCC_ClockConfig+0x148>
34182fe6:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182fe8:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
34182fec:	430b      	orrs	r3, r1
34182fee:	6253      	str	r3, [r2, #36]	@ 0x24
34182ff0:	b15d      	cbz	r5, 3418300a <HAL_RCC_ClockConfig+0x162>
34182ff2:	4a49      	ldr	r2, [pc, #292]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34182ff4:	69a1      	ldr	r1, [r4, #24]
34182ff6:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182ff8:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
34182ffc:	4299      	cmp	r1, r3
34182ffe:	d204      	bcs.n	3418300a <HAL_RCC_ClockConfig+0x162>
34183000:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183002:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
34183006:	430b      	orrs	r3, r1
34183008:	6253      	str	r3, [r2, #36]	@ 0x24
3418300a:	b15e      	cbz	r6, 34183024 <HAL_RCC_ClockConfig+0x17c>
3418300c:	4a42      	ldr	r2, [pc, #264]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
3418300e:	69e1      	ldr	r1, [r4, #28]
34183010:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183012:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
34183016:	4299      	cmp	r1, r3
34183018:	d204      	bcs.n	34183024 <HAL_RCC_ClockConfig+0x17c>
3418301a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418301c:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
34183020:	430b      	orrs	r3, r1
34183022:	6253      	str	r3, [r2, #36]	@ 0x24
34183024:	4b3d      	ldr	r3, [pc, #244]	@ (3418311c <HAL_RCC_ClockConfig+0x274>)
34183026:	6818      	ldr	r0, [r3, #0]
34183028:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418302c:	f7fe be0c 	b.w	34181c48 <HAL_InitTick>
34183030:	6866      	ldr	r6, [r4, #4]
34183032:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
34183036:	d050      	beq.n	341830da <HAL_RCC_ClockConfig+0x232>
34183038:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
3418303c:	d057      	beq.n	341830ee <HAL_RCC_ClockConfig+0x246>
3418303e:	4b36      	ldr	r3, [pc, #216]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
34183040:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
34183044:	685b      	ldr	r3, [r3, #4]
34183046:	d042      	beq.n	341830ce <HAL_RCC_ClockConfig+0x226>
34183048:	071f      	lsls	r7, r3, #28
3418304a:	d53d      	bpl.n	341830c8 <HAL_RCC_ClockConfig+0x220>
3418304c:	4d32      	ldr	r5, [pc, #200]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
3418304e:	f241 3788 	movw	r7, #5000	@ 0x1388
34183052:	6a2b      	ldr	r3, [r5, #32]
34183054:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
34183058:	4333      	orrs	r3, r6
3418305a:	622b      	str	r3, [r5, #32]
3418305c:	f7fe fe38 	bl	34181cd0 <HAL_GetTick>
34183060:	4606      	mov	r6, r0
34183062:	e004      	b.n	3418306e <HAL_RCC_ClockConfig+0x1c6>
34183064:	f7fe fe34 	bl	34181cd0 <HAL_GetTick>
34183068:	1b80      	subs	r0, r0, r6
3418306a:	42b8      	cmp	r0, r7
3418306c:	d832      	bhi.n	341830d4 <HAL_RCC_ClockConfig+0x22c>
3418306e:	6a2b      	ldr	r3, [r5, #32]
34183070:	6862      	ldr	r2, [r4, #4]
34183072:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34183076:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
3418307a:	d1f3      	bne.n	34183064 <HAL_RCC_ClockConfig+0x1bc>
3418307c:	f7ff fec4 	bl	34182e08 <HAL_RCC_GetCpuClockFreq>
34183080:	6823      	ldr	r3, [r4, #0]
34183082:	4a27      	ldr	r2, [pc, #156]	@ (34183120 <HAL_RCC_ClockConfig+0x278>)
34183084:	079e      	lsls	r6, r3, #30
34183086:	6010      	str	r0, [r2, #0]
34183088:	f53f af68 	bmi.w	34182f5c <HAL_RCC_ClockConfig+0xb4>
3418308c:	075a      	lsls	r2, r3, #29
3418308e:	f003 0108 	and.w	r1, r3, #8
34183092:	f003 0010 	and.w	r0, r3, #16
34183096:	f003 0520 	and.w	r5, r3, #32
3418309a:	f003 0640 	and.w	r6, r3, #64	@ 0x40
3418309e:	d58d      	bpl.n	34182fbc <HAL_RCC_ClockConfig+0x114>
341830a0:	4a1d      	ldr	r2, [pc, #116]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
341830a2:	68e7      	ldr	r7, [r4, #12]
341830a4:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341830a6:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
341830aa:	429f      	cmp	r7, r3
341830ac:	d286      	bcs.n	34182fbc <HAL_RCC_ClockConfig+0x114>
341830ae:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341830b0:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
341830b4:	433b      	orrs	r3, r7
341830b6:	6253      	str	r3, [r2, #36]	@ 0x24
341830b8:	2900      	cmp	r1, #0
341830ba:	d08c      	beq.n	34182fd6 <HAL_RCC_ClockConfig+0x12e>
341830bc:	e77f      	b.n	34182fbe <HAL_RCC_ClockConfig+0x116>
341830be:	4b16      	ldr	r3, [pc, #88]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
341830c0:	685b      	ldr	r3, [r3, #4]
341830c2:	06dd      	lsls	r5, r3, #27
341830c4:	f53f af5b 	bmi.w	34182f7e <HAL_RCC_ClockConfig+0xd6>
341830c8:	2001      	movs	r0, #1
341830ca:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341830ce:	075b      	lsls	r3, r3, #29
341830d0:	d4bc      	bmi.n	3418304c <HAL_RCC_ClockConfig+0x1a4>
341830d2:	e7f9      	b.n	341830c8 <HAL_RCC_ClockConfig+0x220>
341830d4:	2003      	movs	r0, #3
341830d6:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341830da:	4b0f      	ldr	r3, [pc, #60]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
341830dc:	685b      	ldr	r3, [r3, #4]
341830de:	06da      	lsls	r2, r3, #27
341830e0:	d4b4      	bmi.n	3418304c <HAL_RCC_ClockConfig+0x1a4>
341830e2:	e7f1      	b.n	341830c8 <HAL_RCC_ClockConfig+0x220>
341830e4:	2001      	movs	r0, #1
341830e6:	4770      	bx	lr
341830e8:	0759      	lsls	r1, r3, #29
341830ea:	d5ed      	bpl.n	341830c8 <HAL_RCC_ClockConfig+0x220>
341830ec:	e747      	b.n	34182f7e <HAL_RCC_ClockConfig+0xd6>
341830ee:	4f0a      	ldr	r7, [pc, #40]	@ (34183118 <HAL_RCC_ClockConfig+0x270>)
341830f0:	6a25      	ldr	r5, [r4, #32]
341830f2:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
341830f6:	4629      	mov	r1, r5
341830f8:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341830fc:	f7ff f888 	bl	34182210 <RCC_IC_CheckPLLSources>
34183100:	2801      	cmp	r0, #1
34183102:	d1e1      	bne.n	341830c8 <HAL_RCC_ClockConfig+0x220>
34183104:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34183106:	3b01      	subs	r3, #1
34183108:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
3418310c:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
34183110:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
34183114:	e79a      	b.n	3418304c <HAL_RCC_ClockConfig+0x1a4>
34183116:	bf00      	nop
34183118:	56028000 	.word	0x56028000
3418311c:	341c1984 	.word	0x341c1984
34183120:	341c1988 	.word	0x341c1988
34183124:	4d1b      	ldr	r5, [pc, #108]	@ (34183194 <HAL_RCC_ClockConfig+0x2ec>)
34183126:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
34183128:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
3418312c:	4639      	mov	r1, r7
3418312e:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34183132:	f7ff f86d 	bl	34182210 <RCC_IC_CheckPLLSources>
34183136:	2801      	cmp	r0, #1
34183138:	d1c6      	bne.n	341830c8 <HAL_RCC_ClockConfig+0x220>
3418313a:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
3418313e:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
34183142:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34183146:	4641      	mov	r1, r8
34183148:	f7ff f862 	bl	34182210 <RCC_IC_CheckPLLSources>
3418314c:	2801      	cmp	r0, #1
3418314e:	d1bb      	bne.n	341830c8 <HAL_RCC_ClockConfig+0x220>
34183150:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
34183154:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
34183158:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
3418315c:	4649      	mov	r1, r9
3418315e:	f7ff f857 	bl	34182210 <RCC_IC_CheckPLLSources>
34183162:	2801      	cmp	r0, #1
34183164:	d1b0      	bne.n	341830c8 <HAL_RCC_ClockConfig+0x220>
34183166:	f240 4222 	movw	r2, #1058	@ 0x422
3418316a:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
3418316c:	3b01      	subs	r3, #1
3418316e:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
34183172:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
34183176:	6b63      	ldr	r3, [r4, #52]	@ 0x34
34183178:	3b01      	subs	r3, #1
3418317a:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
3418317e:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
34183182:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
34183184:	3b01      	subs	r3, #1
34183186:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
3418318a:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
3418318e:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
34183192:	e6f4      	b.n	34182f7e <HAL_RCC_ClockConfig+0xd6>
34183194:	56028000 	.word	0x56028000

34183198 <HAL_RCC_GetSysClockFreq>:
34183198:	4a22      	ldr	r2, [pc, #136]	@ (34183224 <HAL_RCC_GetSysClockFreq+0x8c>)
3418319a:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
3418319e:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
341831a2:	6a13      	ldr	r3, [r2, #32]
341831a4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341831a8:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341831ac:	d01a      	beq.n	341831e4 <HAL_RCC_GetSysClockFreq+0x4c>
341831ae:	d805      	bhi.n	341831bc <HAL_RCC_GetSysClockFreq+0x24>
341831b0:	b1d3      	cbz	r3, 341831e8 <HAL_RCC_GetSysClockFreq+0x50>
341831b2:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341831b4:	059b      	lsls	r3, r3, #22
341831b6:	d51f      	bpl.n	341831f8 <HAL_RCC_GetSysClockFreq+0x60>
341831b8:	481b      	ldr	r0, [pc, #108]	@ (34183228 <HAL_RCC_GetSysClockFreq+0x90>)
341831ba:	4770      	bx	lr
341831bc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341831c0:	d118      	bne.n	341831f4 <HAL_RCC_GetSysClockFreq+0x5c>
341831c2:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
341831c6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341831ca:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341831ce:	b510      	push	{r4, lr}
341831d0:	f100 0401 	add.w	r4, r0, #1
341831d4:	d01a      	beq.n	3418320c <HAL_RCC_GetSysClockFreq+0x74>
341831d6:	d811      	bhi.n	341831fc <HAL_RCC_GetSysClockFreq+0x64>
341831d8:	b1f9      	cbz	r1, 3418321a <HAL_RCC_GetSysClockFreq+0x82>
341831da:	f002 f91b 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341831de:	fbb0 f0f4 	udiv	r0, r0, r4
341831e2:	bd10      	pop	{r4, pc}
341831e4:	4811      	ldr	r0, [pc, #68]	@ (3418322c <HAL_RCC_GetSysClockFreq+0x94>)
341831e6:	4770      	bx	lr
341831e8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341831ea:	4811      	ldr	r0, [pc, #68]	@ (34183230 <HAL_RCC_GetSysClockFreq+0x98>)
341831ec:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341831f0:	40d8      	lsrs	r0, r3
341831f2:	4770      	bx	lr
341831f4:	2000      	movs	r0, #0
341831f6:	4770      	bx	lr
341831f8:	480e      	ldr	r0, [pc, #56]	@ (34183234 <HAL_RCC_GetSysClockFreq+0x9c>)
341831fa:	4770      	bx	lr
341831fc:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34183200:	d109      	bne.n	34183216 <HAL_RCC_GetSysClockFreq+0x7e>
34183202:	f002 fa7b 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34183206:	fbb0 f0f4 	udiv	r0, r0, r4
3418320a:	bd10      	pop	{r4, pc}
3418320c:	f002 f9bc 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34183210:	fbb0 f0f4 	udiv	r0, r0, r4
34183214:	bd10      	pop	{r4, pc}
34183216:	2000      	movs	r0, #0
34183218:	bd10      	pop	{r4, pc}
3418321a:	f002 f841 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
3418321e:	fbb0 f0f4 	udiv	r0, r0, r4
34183222:	bd10      	pop	{r4, pc}
34183224:	56028000 	.word	0x56028000
34183228:	00f42400 	.word	0x00f42400
3418322c:	02dc6c00 	.word	0x02dc6c00
34183230:	03d09000 	.word	0x03d09000
34183234:	003d0900 	.word	0x003d0900

34183238 <HAL_RCC_GetClockConfig>:
34183238:	227f      	movs	r2, #127	@ 0x7f
3418323a:	4b25      	ldr	r3, [pc, #148]	@ (341832d0 <HAL_RCC_GetClockConfig+0x98>)
3418323c:	b410      	push	{r4}
3418323e:	6002      	str	r2, [r0, #0]
34183240:	6a1a      	ldr	r2, [r3, #32]
34183242:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 341832c0 <HAL_RCC_GetClockConfig+0x88>
34183246:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 341832c8 <HAL_RCC_GetClockConfig+0x90>
3418324a:	0912      	lsrs	r2, r2, #4
3418324c:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
34183250:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
34183254:	e9c0 4201 	strd	r4, r2, [r0, #4]
34183258:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418325a:	f85d 4b04 	ldr.w	r4, [sp], #4
3418325e:	eea6 2b10 	vdup.32	q3, r2
34183262:	ef06 6154 	vand	q3, q3, q2
34183266:	ed80 7f03 	vstrw.32	q3, [r0, #12]
3418326a:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
3418326e:	61c2      	str	r2, [r0, #28]
34183270:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
34183274:	f3c2 4107 	ubfx	r1, r2, #16, #8
34183278:	3101      	adds	r1, #1
3418327a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
3418327e:	e9c0 2108 	strd	r2, r1, [r0, #32]
34183282:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34183286:	f3c2 4107 	ubfx	r1, r2, #16, #8
3418328a:	3101      	adds	r1, #1
3418328c:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34183290:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
34183294:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34183298:	f3c2 4107 	ubfx	r1, r2, #16, #8
3418329c:	3101      	adds	r1, #1
3418329e:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341832a2:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
341832a6:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341832aa:	f3c3 4207 	ubfx	r2, r3, #16, #8
341832ae:	3201      	adds	r2, #1
341832b0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341832b4:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
341832b8:	4770      	bx	lr
341832ba:	bf00      	nop
341832bc:	f3af 8000 	nop.w
341832c0:	00700000 	.word	0x00700000
341832c4:	00000007 	.word	0x00000007
341832c8:	00000070 	.word	0x00000070
341832cc:	00007000 	.word	0x00007000
341832d0:	56028000 	.word	0x56028000

341832d4 <HAL_RCCEx_PeriphCLKConfig>:
341832d4:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
341832d8:	e9d0 3200 	ldrd	r3, r2, [r0]
341832dc:	011e      	lsls	r6, r3, #4
341832de:	4604      	mov	r4, r0
341832e0:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
341832e4:	d51c      	bpl.n	34183320 <HAL_RCCEx_PeriphCLKConfig+0x4c>
341832e6:	4915      	ldr	r1, [pc, #84]	@ (3418333c <HAL_RCCEx_PeriphCLKConfig+0x68>)
341832e8:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
341832ec:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
341832f0:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
341832f4:	f040 879d 	bne.w	34184232 <HAL_RCCEx_PeriphCLKConfig+0xf5e>
341832f8:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
341832fc:	f001 87b3 	beq.w	34185266 <HAL_RCCEx_PeriphCLKConfig+0x1f92>
34183300:	f400 7640 	and.w	r6, r0, #768	@ 0x300
34183304:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
34183308:	f001 80cc 	beq.w	341844a4 <HAL_RCCEx_PeriphCLKConfig+0x11d0>
3418330c:	f04f 0800 	mov.w	r8, #0
34183310:	4d0a      	ldr	r5, [pc, #40]	@ (3418333c <HAL_RCCEx_PeriphCLKConfig+0x68>)
34183312:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34183316:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
3418331a:	4331      	orrs	r1, r6
3418331c:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34183320:	0759      	lsls	r1, r3, #29
34183322:	d528      	bpl.n	34183376 <HAL_RCCEx_PeriphCLKConfig+0xa2>
34183324:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
34183328:	1ef1      	subs	r1, r6, #3
3418332a:	2904      	cmp	r1, #4
3418332c:	d81b      	bhi.n	34183366 <HAL_RCCEx_PeriphCLKConfig+0x92>
3418332e:	e8df f011 	tbh	[pc, r1, lsl #1]
34183332:	07d3      	.short	0x07d3
34183334:	07920007 	.word	0x07920007
34183338:	07bc07a7 	.word	0x07bc07a7
3418333c:	56028000 	.word	0x56028000
34183340:	f04f 0c10 	mov.w	ip, #16
34183344:	4dbe      	ldr	r5, [pc, #760]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183346:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34183348:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
3418334c:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
3418334e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183352:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183356:	3f01      	subs	r7, #1
34183358:	4301      	orrs	r1, r0
3418335a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418335e:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
34183362:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183366:	4db6      	ldr	r5, [pc, #728]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183368:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
3418336c:	f021 0107 	bic.w	r1, r1, #7
34183370:	4331      	orrs	r1, r6
34183372:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34183376:	0257      	lsls	r7, r2, #9
34183378:	d51e      	bpl.n	341833b8 <HAL_RCCEx_PeriphCLKConfig+0xe4>
3418337a:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
3418337e:	4db1      	ldr	r5, [pc, #708]	@ (34183644 <HAL_RCCEx_PeriphCLKConfig+0x370>)
34183380:	42a9      	cmp	r1, r5
34183382:	f001 813f 	beq.w	34184604 <HAL_RCCEx_PeriphCLKConfig+0x1330>
34183386:	4db0      	ldr	r5, [pc, #704]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0x374>)
34183388:	42a9      	cmp	r1, r5
3418338a:	f001 8684 	beq.w	34185096 <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
3418338e:	4daf      	ldr	r5, [pc, #700]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0x378>)
34183390:	42a9      	cmp	r1, r5
34183392:	f000 87e8 	beq.w	34184366 <HAL_RCCEx_PeriphCLKConfig+0x1092>
34183396:	4eae      	ldr	r6, [pc, #696]	@ (34183650 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183398:	b2cf      	uxtb	r7, r1
3418339a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418339e:	59bd      	ldr	r5, [r7, r6]
341833a0:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341833a4:	fa0c fc0e 	lsl.w	ip, ip, lr
341833a8:	f3c1 4107 	ubfx	r1, r1, #16, #8
341833ac:	ea25 050c 	bic.w	r5, r5, ip
341833b0:	fa01 f10e 	lsl.w	r1, r1, lr
341833b4:	4329      	orrs	r1, r5
341833b6:	51b9      	str	r1, [r7, r6]
341833b8:	0216      	lsls	r6, r2, #8
341833ba:	d51e      	bpl.n	341833fa <HAL_RCCEx_PeriphCLKConfig+0x126>
341833bc:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
341833c0:	4da4      	ldr	r5, [pc, #656]	@ (34183654 <HAL_RCCEx_PeriphCLKConfig+0x380>)
341833c2:	42a9      	cmp	r1, r5
341833c4:	f001 8133 	beq.w	3418462e <HAL_RCCEx_PeriphCLKConfig+0x135a>
341833c8:	4da3      	ldr	r5, [pc, #652]	@ (34183658 <HAL_RCCEx_PeriphCLKConfig+0x384>)
341833ca:	42a9      	cmp	r1, r5
341833cc:	f001 8678 	beq.w	341850c0 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
341833d0:	4da2      	ldr	r5, [pc, #648]	@ (3418365c <HAL_RCCEx_PeriphCLKConfig+0x388>)
341833d2:	42a9      	cmp	r1, r5
341833d4:	f000 87cd 	beq.w	34184372 <HAL_RCCEx_PeriphCLKConfig+0x109e>
341833d8:	4e9d      	ldr	r6, [pc, #628]	@ (34183650 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
341833da:	b2cf      	uxtb	r7, r1
341833dc:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341833e0:	59bd      	ldr	r5, [r7, r6]
341833e2:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341833e6:	fa0c fc0e 	lsl.w	ip, ip, lr
341833ea:	f3c1 4107 	ubfx	r1, r1, #16, #8
341833ee:	ea25 050c 	bic.w	r5, r5, ip
341833f2:	fa01 f10e 	lsl.w	r1, r1, lr
341833f6:	4329      	orrs	r1, r5
341833f8:	51b9      	str	r1, [r7, r6]
341833fa:	01d5      	lsls	r5, r2, #7
341833fc:	d51e      	bpl.n	3418343c <HAL_RCCEx_PeriphCLKConfig+0x168>
341833fe:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
34183402:	4d97      	ldr	r5, [pc, #604]	@ (34183660 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
34183404:	42a9      	cmp	r1, r5
34183406:	f001 8165 	beq.w	341846d4 <HAL_RCCEx_PeriphCLKConfig+0x1400>
3418340a:	4d96      	ldr	r5, [pc, #600]	@ (34183664 <HAL_RCCEx_PeriphCLKConfig+0x390>)
3418340c:	42a9      	cmp	r1, r5
3418340e:	f001 862d 	beq.w	3418506c <HAL_RCCEx_PeriphCLKConfig+0x1d98>
34183412:	4d95      	ldr	r5, [pc, #596]	@ (34183668 <HAL_RCCEx_PeriphCLKConfig+0x394>)
34183414:	42a9      	cmp	r1, r5
34183416:	f000 8794 	beq.w	34184342 <HAL_RCCEx_PeriphCLKConfig+0x106e>
3418341a:	4e8d      	ldr	r6, [pc, #564]	@ (34183650 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
3418341c:	b2cf      	uxtb	r7, r1
3418341e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183422:	59bd      	ldr	r5, [r7, r6]
34183424:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183428:	fa0c fc0e 	lsl.w	ip, ip, lr
3418342c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183430:	ea25 050c 	bic.w	r5, r5, ip
34183434:	fa01 f10e 	lsl.w	r1, r1, lr
34183438:	4329      	orrs	r1, r5
3418343a:	51b9      	str	r1, [r7, r6]
3418343c:	0518      	lsls	r0, r3, #20
3418343e:	d512      	bpl.n	34183466 <HAL_RCCEx_PeriphCLKConfig+0x192>
34183440:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
34183444:	2d20      	cmp	r5, #32
34183446:	f001 825b 	beq.w	34184900 <HAL_RCCEx_PeriphCLKConfig+0x162c>
3418344a:	2d30      	cmp	r5, #48	@ 0x30
3418344c:	f001 84a6 	beq.w	34184d9c <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
34183450:	2d10      	cmp	r5, #16
34183452:	f000 87a0 	beq.w	34184396 <HAL_RCCEx_PeriphCLKConfig+0x10c2>
34183456:	4e7a      	ldr	r6, [pc, #488]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183458:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
3418345c:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34183460:	4329      	orrs	r1, r5
34183462:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34183466:	0059      	lsls	r1, r3, #1
34183468:	d51e      	bpl.n	341834a8 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
3418346a:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
3418346e:	4d7f      	ldr	r5, [pc, #508]	@ (3418366c <HAL_RCCEx_PeriphCLKConfig+0x398>)
34183470:	42a9      	cmp	r1, r5
34183472:	f001 811a 	beq.w	341846aa <HAL_RCCEx_PeriphCLKConfig+0x13d6>
34183476:	4d7e      	ldr	r5, [pc, #504]	@ (34183670 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
34183478:	42a9      	cmp	r1, r5
3418347a:	f001 85e2 	beq.w	34185042 <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
3418347e:	4d7d      	ldr	r5, [pc, #500]	@ (34183674 <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
34183480:	42a9      	cmp	r1, r5
34183482:	f000 8758 	beq.w	34184336 <HAL_RCCEx_PeriphCLKConfig+0x1062>
34183486:	4e72      	ldr	r6, [pc, #456]	@ (34183650 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183488:	b2cf      	uxtb	r7, r1
3418348a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418348e:	59bd      	ldr	r5, [r7, r6]
34183490:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183494:	fa0c fc0e 	lsl.w	ip, ip, lr
34183498:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418349c:	ea25 050c 	bic.w	r5, r5, ip
341834a0:	fa01 f10e 	lsl.w	r1, r1, lr
341834a4:	4329      	orrs	r1, r5
341834a6:	51b9      	str	r1, [r7, r6]
341834a8:	2b00      	cmp	r3, #0
341834aa:	da1e      	bge.n	341834ea <HAL_RCCEx_PeriphCLKConfig+0x216>
341834ac:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
341834b0:	4d71      	ldr	r5, [pc, #452]	@ (34183678 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
341834b2:	42a9      	cmp	r1, r5
341834b4:	f001 807c 	beq.w	341845b0 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
341834b8:	4d70      	ldr	r5, [pc, #448]	@ (3418367c <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
341834ba:	42a9      	cmp	r1, r5
341834bc:	f001 867d 	beq.w	341851ba <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
341834c0:	4d6f      	ldr	r5, [pc, #444]	@ (34183680 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
341834c2:	42a9      	cmp	r1, r5
341834c4:	f000 875b 	beq.w	3418437e <HAL_RCCEx_PeriphCLKConfig+0x10aa>
341834c8:	4e61      	ldr	r6, [pc, #388]	@ (34183650 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
341834ca:	b2cf      	uxtb	r7, r1
341834cc:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341834d0:	59bd      	ldr	r5, [r7, r6]
341834d2:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341834d6:	fa0c fc0e 	lsl.w	ip, ip, lr
341834da:	f3c1 4107 	ubfx	r1, r1, #16, #8
341834de:	ea25 050c 	bic.w	r5, r5, ip
341834e2:	fa01 f10e 	lsl.w	r1, r1, lr
341834e6:	4329      	orrs	r1, r5
341834e8:	51b9      	str	r1, [r7, r6]
341834ea:	07df      	lsls	r7, r3, #31
341834ec:	d51a      	bpl.n	34183524 <HAL_RCCEx_PeriphCLKConfig+0x250>
341834ee:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
341834f2:	2d20      	cmp	r5, #32
341834f4:	f001 8230 	beq.w	34184958 <HAL_RCCEx_PeriphCLKConfig+0x1684>
341834f8:	2d30      	cmp	r5, #48	@ 0x30
341834fa:	f001 84a3 	beq.w	34184e44 <HAL_RCCEx_PeriphCLKConfig+0x1b70>
341834fe:	2d10      	cmp	r5, #16
34183500:	f000 8725 	beq.w	3418434e <HAL_RCCEx_PeriphCLKConfig+0x107a>
34183504:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
34183508:	4e4d      	ldr	r6, [pc, #308]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418350a:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
3418350e:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34183512:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
34183516:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
3418351a:	4329      	orrs	r1, r5
3418351c:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
34183520:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34183524:	079e      	lsls	r6, r3, #30
34183526:	d512      	bpl.n	3418354e <HAL_RCCEx_PeriphCLKConfig+0x27a>
34183528:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
3418352c:	2d02      	cmp	r5, #2
3418352e:	f001 81bd 	beq.w	341848ac <HAL_RCCEx_PeriphCLKConfig+0x15d8>
34183532:	2d03      	cmp	r5, #3
34183534:	f001 8447 	beq.w	34184dc6 <HAL_RCCEx_PeriphCLKConfig+0x1af2>
34183538:	2d01      	cmp	r5, #1
3418353a:	f000 8732 	beq.w	341843a2 <HAL_RCCEx_PeriphCLKConfig+0x10ce>
3418353e:	4e40      	ldr	r6, [pc, #256]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183540:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34183544:	f021 0107 	bic.w	r1, r1, #7
34183548:	4329      	orrs	r1, r5
3418354a:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
3418354e:	071d      	lsls	r5, r3, #28
34183550:	d515      	bpl.n	3418357e <HAL_RCCEx_PeriphCLKConfig+0x2aa>
34183552:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
34183556:	4d3a      	ldr	r5, [pc, #232]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183558:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
3418355c:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
34183560:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
34183564:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183568:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
3418356c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183570:	4331      	orrs	r1, r6
34183572:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34183576:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
3418357a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418357e:	06d8      	lsls	r0, r3, #27
34183580:	d514      	bpl.n	341835ac <HAL_RCCEx_PeriphCLKConfig+0x2d8>
34183582:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
34183586:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
3418358a:	f001 80cd 	beq.w	34184728 <HAL_RCCEx_PeriphCLKConfig+0x1454>
3418358e:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34183592:	d103      	bne.n	3418359c <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34183594:	2640      	movs	r6, #64	@ 0x40
34183596:	492a      	ldr	r1, [pc, #168]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183598:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418359c:	4e28      	ldr	r6, [pc, #160]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418359e:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
341835a2:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
341835a6:	4329      	orrs	r1, r5
341835a8:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
341835ac:	0699      	lsls	r1, r3, #26
341835ae:	d514      	bpl.n	341835da <HAL_RCCEx_PeriphCLKConfig+0x306>
341835b0:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
341835b4:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
341835b8:	f001 80a1 	beq.w	341846fe <HAL_RCCEx_PeriphCLKConfig+0x142a>
341835bc:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
341835c0:	d103      	bne.n	341835ca <HAL_RCCEx_PeriphCLKConfig+0x2f6>
341835c2:	2640      	movs	r6, #64	@ 0x40
341835c4:	491e      	ldr	r1, [pc, #120]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341835c6:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341835ca:	4e1d      	ldr	r6, [pc, #116]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341835cc:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
341835d0:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
341835d4:	4329      	orrs	r1, r5
341835d6:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
341835da:	065f      	lsls	r7, r3, #25
341835dc:	d509      	bpl.n	341835f2 <HAL_RCCEx_PeriphCLKConfig+0x31e>
341835de:	4d18      	ldr	r5, [pc, #96]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341835e0:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
341835e4:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
341835e8:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
341835ec:	4331      	orrs	r1, r6
341835ee:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
341835f2:	061e      	lsls	r6, r3, #24
341835f4:	d509      	bpl.n	3418360a <HAL_RCCEx_PeriphCLKConfig+0x336>
341835f6:	4d12      	ldr	r5, [pc, #72]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341835f8:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
341835fc:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183600:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
34183604:	4331      	orrs	r1, r6
34183606:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
3418360a:	05dd      	lsls	r5, r3, #23
3418360c:	d509      	bpl.n	34183622 <HAL_RCCEx_PeriphCLKConfig+0x34e>
3418360e:	4d0c      	ldr	r5, [pc, #48]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183610:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
34183614:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183618:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
3418361c:	4331      	orrs	r1, r6
3418361e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34183622:	0598      	lsls	r0, r3, #22
34183624:	d53b      	bpl.n	3418369e <HAL_RCCEx_PeriphCLKConfig+0x3ca>
34183626:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
3418362a:	2e02      	cmp	r6, #2
3418362c:	f001 8093 	beq.w	34184756 <HAL_RCCEx_PeriphCLKConfig+0x1482>
34183630:	2e01      	cmp	r6, #1
34183632:	d127      	bne.n	34183684 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34183634:	2540      	movs	r5, #64	@ 0x40
34183636:	4902      	ldr	r1, [pc, #8]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183638:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418363c:	e022      	b.n	34183684 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
3418363e:	bf00      	nop
34183640:	56028000 	.word	0x56028000
34183644:	03020014 	.word	0x03020014
34183648:	03030014 	.word	0x03030014
3418364c:	03010014 	.word	0x03010014
34183650:	56028144 	.word	0x56028144
34183654:	03020414 	.word	0x03020414
34183658:	03030414 	.word	0x03030414
3418365c:	03010414 	.word	0x03010414
34183660:	03020814 	.word	0x03020814
34183664:	03030814 	.word	0x03030814
34183668:	03010814 	.word	0x03010814
3418366c:	0302001c 	.word	0x0302001c
34183670:	0303001c 	.word	0x0303001c
34183674:	0301001c 	.word	0x0301001c
34183678:	0302041c 	.word	0x0302041c
3418367c:	0303041c 	.word	0x0303041c
34183680:	0301041c 	.word	0x0301041c
34183684:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
34183688:	4fb6      	ldr	r7, [pc, #728]	@ (34183964 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418368a:	1e4d      	subs	r5, r1, #1
3418368c:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
34183690:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
34183694:	4331      	orrs	r1, r6
34183696:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
3418369a:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
3418369e:	0559      	lsls	r1, r3, #21
341836a0:	d512      	bpl.n	341836c8 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
341836a2:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
341836a6:	2d02      	cmp	r5, #2
341836a8:	f001 813f 	beq.w	3418492a <HAL_RCCEx_PeriphCLKConfig+0x1656>
341836ac:	2d01      	cmp	r5, #1
341836ae:	d103      	bne.n	341836b8 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
341836b0:	2640      	movs	r6, #64	@ 0x40
341836b2:	49ac      	ldr	r1, [pc, #688]	@ (34183964 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341836b4:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341836b8:	4eaa      	ldr	r6, [pc, #680]	@ (34183964 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341836ba:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
341836be:	f021 0103 	bic.w	r1, r1, #3
341836c2:	4329      	orrs	r1, r5
341836c4:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
341836c8:	04df      	lsls	r7, r3, #19
341836ca:	d51e      	bpl.n	3418370a <HAL_RCCEx_PeriphCLKConfig+0x436>
341836cc:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
341836d0:	4da5      	ldr	r5, [pc, #660]	@ (34183968 <HAL_RCCEx_PeriphCLKConfig+0x694>)
341836d2:	42a9      	cmp	r1, r5
341836d4:	f001 806b 	beq.w	341847ae <HAL_RCCEx_PeriphCLKConfig+0x14da>
341836d8:	4da4      	ldr	r5, [pc, #656]	@ (3418396c <HAL_RCCEx_PeriphCLKConfig+0x698>)
341836da:	42a9      	cmp	r1, r5
341836dc:	f001 8487 	beq.w	34184fee <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
341836e0:	4da3      	ldr	r5, [pc, #652]	@ (34183970 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
341836e2:	42a9      	cmp	r1, r5
341836e4:	f000 860f 	beq.w	34184306 <HAL_RCCEx_PeriphCLKConfig+0x1032>
341836e8:	4ea2      	ldr	r6, [pc, #648]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341836ea:	b2cf      	uxtb	r7, r1
341836ec:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341836f0:	59bd      	ldr	r5, [r7, r6]
341836f2:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341836f6:	fa0c fc0e 	lsl.w	ip, ip, lr
341836fa:	f3c1 4107 	ubfx	r1, r1, #16, #8
341836fe:	ea25 050c 	bic.w	r5, r5, ip
34183702:	fa01 f10e 	lsl.w	r1, r1, lr
34183706:	4329      	orrs	r1, r5
34183708:	51b9      	str	r1, [r7, r6]
3418370a:	049e      	lsls	r6, r3, #18
3418370c:	d51e      	bpl.n	3418374c <HAL_RCCEx_PeriphCLKConfig+0x478>
3418370e:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
34183712:	4d99      	ldr	r5, [pc, #612]	@ (34183978 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
34183714:	42a9      	cmp	r1, r5
34183716:	f001 8134 	beq.w	34184982 <HAL_RCCEx_PeriphCLKConfig+0x16ae>
3418371a:	4d98      	ldr	r5, [pc, #608]	@ (3418397c <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
3418371c:	42a9      	cmp	r1, r5
3418371e:	f001 83a9 	beq.w	34184e74 <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
34183722:	4d97      	ldr	r5, [pc, #604]	@ (34183980 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
34183724:	42a9      	cmp	r1, r5
34183726:	f000 8600 	beq.w	3418432a <HAL_RCCEx_PeriphCLKConfig+0x1056>
3418372a:	4e92      	ldr	r6, [pc, #584]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418372c:	b2cf      	uxtb	r7, r1
3418372e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183732:	59bd      	ldr	r5, [r7, r6]
34183734:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183738:	fa0c fc0e 	lsl.w	ip, ip, lr
3418373c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183740:	ea25 050c 	bic.w	r5, r5, ip
34183744:	fa01 f10e 	lsl.w	r1, r1, lr
34183748:	4329      	orrs	r1, r5
3418374a:	51b9      	str	r1, [r7, r6]
3418374c:	045d      	lsls	r5, r3, #17
3418374e:	d51e      	bpl.n	3418378e <HAL_RCCEx_PeriphCLKConfig+0x4ba>
34183750:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
34183754:	4d8b      	ldr	r5, [pc, #556]	@ (34183984 <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
34183756:	42a9      	cmp	r1, r5
34183758:	f001 803e 	beq.w	341847d8 <HAL_RCCEx_PeriphCLKConfig+0x1504>
3418375c:	4d8a      	ldr	r5, [pc, #552]	@ (34183988 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
3418375e:	42a9      	cmp	r1, r5
34183760:	f001 845a 	beq.w	34185018 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
34183764:	4d89      	ldr	r5, [pc, #548]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
34183766:	42a9      	cmp	r1, r5
34183768:	f000 85d9 	beq.w	3418431e <HAL_RCCEx_PeriphCLKConfig+0x104a>
3418376c:	4e81      	ldr	r6, [pc, #516]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418376e:	b2cf      	uxtb	r7, r1
34183770:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183774:	59bd      	ldr	r5, [r7, r6]
34183776:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418377a:	fa0c fc0e 	lsl.w	ip, ip, lr
3418377e:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183782:	ea25 050c 	bic.w	r5, r5, ip
34183786:	fa01 f10e 	lsl.w	r1, r1, lr
3418378a:	4329      	orrs	r1, r5
3418378c:	51b9      	str	r1, [r7, r6]
3418378e:	0418      	lsls	r0, r3, #16
34183790:	d51e      	bpl.n	341837d0 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
34183792:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
34183796:	4d7e      	ldr	r5, [pc, #504]	@ (34183990 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
34183798:	42a9      	cmp	r1, r5
3418379a:	f001 8072 	beq.w	34184882 <HAL_RCCEx_PeriphCLKConfig+0x15ae>
3418379e:	4d7d      	ldr	r5, [pc, #500]	@ (34183994 <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
341837a0:	42a9      	cmp	r1, r5
341837a2:	f001 82e6 	beq.w	34184d72 <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
341837a6:	4d7c      	ldr	r5, [pc, #496]	@ (34183998 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
341837a8:	42a9      	cmp	r1, r5
341837aa:	f000 85ee 	beq.w	3418438a <HAL_RCCEx_PeriphCLKConfig+0x10b6>
341837ae:	4e71      	ldr	r6, [pc, #452]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341837b0:	b2cf      	uxtb	r7, r1
341837b2:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341837b6:	59bd      	ldr	r5, [r7, r6]
341837b8:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341837bc:	fa0c fc0e 	lsl.w	ip, ip, lr
341837c0:	f3c1 4107 	ubfx	r1, r1, #16, #8
341837c4:	ea25 050c 	bic.w	r5, r5, ip
341837c8:	fa01 f10e 	lsl.w	r1, r1, lr
341837cc:	4329      	orrs	r1, r5
341837ce:	51b9      	str	r1, [r7, r6]
341837d0:	03d9      	lsls	r1, r3, #15
341837d2:	d51e      	bpl.n	34183812 <HAL_RCCEx_PeriphCLKConfig+0x53e>
341837d4:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
341837d8:	4d70      	ldr	r5, [pc, #448]	@ (3418399c <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
341837da:	42a9      	cmp	r1, r5
341837dc:	f000 8750 	beq.w	34184680 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
341837e0:	4d6f      	ldr	r5, [pc, #444]	@ (341839a0 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
341837e2:	42a9      	cmp	r1, r5
341837e4:	f001 8481 	beq.w	341850ea <HAL_RCCEx_PeriphCLKConfig+0x1e16>
341837e8:	4d6e      	ldr	r5, [pc, #440]	@ (341839a4 <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
341837ea:	42a9      	cmp	r1, r5
341837ec:	f000 8591 	beq.w	34184312 <HAL_RCCEx_PeriphCLKConfig+0x103e>
341837f0:	4e60      	ldr	r6, [pc, #384]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341837f2:	b2cf      	uxtb	r7, r1
341837f4:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341837f8:	59bd      	ldr	r5, [r7, r6]
341837fa:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341837fe:	fa0c fc0e 	lsl.w	ip, ip, lr
34183802:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183806:	ea25 050c 	bic.w	r5, r5, ip
3418380a:	fa01 f10e 	lsl.w	r1, r1, lr
3418380e:	4329      	orrs	r1, r5
34183810:	51b9      	str	r1, [r7, r6]
34183812:	039f      	lsls	r7, r3, #14
34183814:	d51e      	bpl.n	34183854 <HAL_RCCEx_PeriphCLKConfig+0x580>
34183816:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
3418381a:	4d63      	ldr	r5, [pc, #396]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
3418381c:	42a9      	cmp	r1, r5
3418381e:	f000 86dc 	beq.w	341845da <HAL_RCCEx_PeriphCLKConfig+0x1306>
34183822:	4d62      	ldr	r5, [pc, #392]	@ (341839ac <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
34183824:	42a9      	cmp	r1, r5
34183826:	f001 84df 	beq.w	341851e8 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
3418382a:	4d61      	ldr	r5, [pc, #388]	@ (341839b0 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
3418382c:	42a9      	cmp	r1, r5
3418382e:	f000 8594 	beq.w	3418435a <HAL_RCCEx_PeriphCLKConfig+0x1086>
34183832:	4e50      	ldr	r6, [pc, #320]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183834:	b2cf      	uxtb	r7, r1
34183836:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418383a:	59bd      	ldr	r5, [r7, r6]
3418383c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183840:	fa0c fc0e 	lsl.w	ip, ip, lr
34183844:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183848:	ea25 050c 	bic.w	r5, r5, ip
3418384c:	fa01 f10e 	lsl.w	r1, r1, lr
34183850:	4329      	orrs	r1, r5
34183852:	51b9      	str	r1, [r7, r6]
34183854:	035e      	lsls	r6, r3, #13
34183856:	d51d      	bpl.n	34183894 <HAL_RCCEx_PeriphCLKConfig+0x5c0>
34183858:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
3418385c:	4d55      	ldr	r5, [pc, #340]	@ (341839b4 <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
3418385e:	42a9      	cmp	r1, r5
34183860:	f000 8790 	beq.w	34184784 <HAL_RCCEx_PeriphCLKConfig+0x14b0>
34183864:	4d54      	ldr	r5, [pc, #336]	@ (341839b8 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
34183866:	42a9      	cmp	r1, r5
34183868:	d103      	bne.n	34183872 <HAL_RCCEx_PeriphCLKConfig+0x59e>
3418386a:	2640      	movs	r6, #64	@ 0x40
3418386c:	4d3d      	ldr	r5, [pc, #244]	@ (34183964 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418386e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183872:	4e40      	ldr	r6, [pc, #256]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183874:	b2cf      	uxtb	r7, r1
34183876:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418387a:	59bd      	ldr	r5, [r7, r6]
3418387c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183880:	fa0c fc0e 	lsl.w	ip, ip, lr
34183884:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183888:	ea25 050c 	bic.w	r5, r5, ip
3418388c:	fa01 f10e 	lsl.w	r1, r1, lr
34183890:	4329      	orrs	r1, r5
34183892:	51b9      	str	r1, [r7, r6]
34183894:	031d      	lsls	r5, r3, #12
34183896:	d51d      	bpl.n	341838d4 <HAL_RCCEx_PeriphCLKConfig+0x600>
34183898:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
3418389c:	4d47      	ldr	r5, [pc, #284]	@ (341839bc <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
3418389e:	42a9      	cmp	r1, r5
341838a0:	f001 8019 	beq.w	341848d6 <HAL_RCCEx_PeriphCLKConfig+0x1602>
341838a4:	4d46      	ldr	r5, [pc, #280]	@ (341839c0 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
341838a6:	42a9      	cmp	r1, r5
341838a8:	d103      	bne.n	341838b2 <HAL_RCCEx_PeriphCLKConfig+0x5de>
341838aa:	2640      	movs	r6, #64	@ 0x40
341838ac:	4d2d      	ldr	r5, [pc, #180]	@ (34183964 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341838ae:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341838b2:	4e30      	ldr	r6, [pc, #192]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341838b4:	b2cf      	uxtb	r7, r1
341838b6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341838ba:	59bd      	ldr	r5, [r7, r6]
341838bc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341838c0:	fa0c fc0e 	lsl.w	ip, ip, lr
341838c4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341838c8:	ea25 050c 	bic.w	r5, r5, ip
341838cc:	fa01 f10e 	lsl.w	r1, r1, lr
341838d0:	4329      	orrs	r1, r5
341838d2:	51b9      	str	r1, [r7, r6]
341838d4:	02d8      	lsls	r0, r3, #11
341838d6:	d51d      	bpl.n	34183914 <HAL_RCCEx_PeriphCLKConfig+0x640>
341838d8:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
341838dc:	4d39      	ldr	r5, [pc, #228]	@ (341839c4 <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
341838de:	42a9      	cmp	r1, r5
341838e0:	f000 878f 	beq.w	34184802 <HAL_RCCEx_PeriphCLKConfig+0x152e>
341838e4:	4d38      	ldr	r5, [pc, #224]	@ (341839c8 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
341838e6:	42a9      	cmp	r1, r5
341838e8:	d103      	bne.n	341838f2 <HAL_RCCEx_PeriphCLKConfig+0x61e>
341838ea:	2640      	movs	r6, #64	@ 0x40
341838ec:	4d1d      	ldr	r5, [pc, #116]	@ (34183964 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341838ee:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341838f2:	4e20      	ldr	r6, [pc, #128]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341838f4:	b2cf      	uxtb	r7, r1
341838f6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341838fa:	59bd      	ldr	r5, [r7, r6]
341838fc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183900:	fa0c fc0e 	lsl.w	ip, ip, lr
34183904:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183908:	ea25 050c 	bic.w	r5, r5, ip
3418390c:	fa01 f10e 	lsl.w	r1, r1, lr
34183910:	4329      	orrs	r1, r5
34183912:	51b9      	str	r1, [r7, r6]
34183914:	0299      	lsls	r1, r3, #10
34183916:	d51d      	bpl.n	34183954 <HAL_RCCEx_PeriphCLKConfig+0x680>
34183918:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
3418391c:	4d2b      	ldr	r5, [pc, #172]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
3418391e:	42a9      	cmp	r1, r5
34183920:	f000 85f4 	beq.w	3418450c <HAL_RCCEx_PeriphCLKConfig+0x1238>
34183924:	4d2a      	ldr	r5, [pc, #168]	@ (341839d0 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
34183926:	42a9      	cmp	r1, r5
34183928:	d103      	bne.n	34183932 <HAL_RCCEx_PeriphCLKConfig+0x65e>
3418392a:	2640      	movs	r6, #64	@ 0x40
3418392c:	4d0d      	ldr	r5, [pc, #52]	@ (34183964 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418392e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183932:	4e10      	ldr	r6, [pc, #64]	@ (34183974 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183934:	b2cf      	uxtb	r7, r1
34183936:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418393a:	59bd      	ldr	r5, [r7, r6]
3418393c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183940:	fa0c fc0e 	lsl.w	ip, ip, lr
34183944:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183948:	ea25 050c 	bic.w	r5, r5, ip
3418394c:	fa01 f10e 	lsl.w	r1, r1, lr
34183950:	4329      	orrs	r1, r5
34183952:	51b9      	str	r1, [r7, r6]
34183954:	025f      	lsls	r7, r3, #9
34183956:	d559      	bpl.n	34183a0c <HAL_RCCEx_PeriphCLKConfig+0x738>
34183958:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
3418395c:	4d1d      	ldr	r5, [pc, #116]	@ (341839d4 <HAL_RCCEx_PeriphCLKConfig+0x700>)
3418395e:	42a9      	cmp	r1, r5
34183960:	e03a      	b.n	341839d8 <HAL_RCCEx_PeriphCLKConfig+0x704>
34183962:	bf00      	nop
34183964:	56028000 	.word	0x56028000
34183968:	0702000c 	.word	0x0702000c
3418396c:	0703000c 	.word	0x0703000c
34183970:	0701000c 	.word	0x0701000c
34183974:	56028144 	.word	0x56028144
34183978:	0702040c 	.word	0x0702040c
3418397c:	0703040c 	.word	0x0703040c
34183980:	0701040c 	.word	0x0701040c
34183984:	0702080c 	.word	0x0702080c
34183988:	0703080c 	.word	0x0703080c
3418398c:	0701080c 	.word	0x0701080c
34183990:	07020c0c 	.word	0x07020c0c
34183994:	07030c0c 	.word	0x07030c0c
34183998:	07010c0c 	.word	0x07010c0c
3418399c:	0702100c 	.word	0x0702100c
341839a0:	0703100c 	.word	0x0703100c
341839a4:	0701100c 	.word	0x0701100c
341839a8:	0702140c 	.word	0x0702140c
341839ac:	0703140c 	.word	0x0703140c
341839b0:	0701140c 	.word	0x0701140c
341839b4:	0702082c 	.word	0x0702082c
341839b8:	0701082c 	.word	0x0701082c
341839bc:	07020c2c 	.word	0x07020c2c
341839c0:	07010c2c 	.word	0x07010c2c
341839c4:	0702102c 	.word	0x0702102c
341839c8:	0701102c 	.word	0x0701102c
341839cc:	0702142c 	.word	0x0702142c
341839d0:	0701142c 	.word	0x0701142c
341839d4:	0702182c 	.word	0x0702182c
341839d8:	f001 807b 	beq.w	34184ad2 <HAL_RCCEx_PeriphCLKConfig+0x17fe>
341839dc:	4dbf      	ldr	r5, [pc, #764]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0xa08>)
341839de:	42a9      	cmp	r1, r5
341839e0:	d103      	bne.n	341839ea <HAL_RCCEx_PeriphCLKConfig+0x716>
341839e2:	2640      	movs	r6, #64	@ 0x40
341839e4:	4dbe      	ldr	r5, [pc, #760]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341839e6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341839ea:	4ebe      	ldr	r6, [pc, #760]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341839ec:	b2cf      	uxtb	r7, r1
341839ee:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341839f2:	59bd      	ldr	r5, [r7, r6]
341839f4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341839f8:	fa0c fc0e 	lsl.w	ip, ip, lr
341839fc:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a00:	ea25 050c 	bic.w	r5, r5, ip
34183a04:	fa01 f10e 	lsl.w	r1, r1, lr
34183a08:	4329      	orrs	r1, r5
34183a0a:	51b9      	str	r1, [r7, r6]
34183a0c:	021e      	lsls	r6, r3, #8
34183a0e:	d515      	bpl.n	34183a3c <HAL_RCCEx_PeriphCLKConfig+0x768>
34183a10:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
34183a14:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34183a18:	f001 80c7 	beq.w	34184baa <HAL_RCCEx_PeriphCLKConfig+0x18d6>
34183a1c:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
34183a20:	f001 8291 	beq.w	34184f46 <HAL_RCCEx_PeriphCLKConfig+0x1c72>
34183a24:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34183a28:	f000 84e8 	beq.w	341843fc <HAL_RCCEx_PeriphCLKConfig+0x1128>
34183a2c:	4eac      	ldr	r6, [pc, #688]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183a2e:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
34183a32:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
34183a36:	4329      	orrs	r1, r5
34183a38:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
34183a3c:	01dd      	lsls	r5, r3, #7
34183a3e:	d514      	bpl.n	34183a6a <HAL_RCCEx_PeriphCLKConfig+0x796>
34183a40:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
34183a44:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
34183a48:	f000 86f0 	beq.w	3418482c <HAL_RCCEx_PeriphCLKConfig+0x1558>
34183a4c:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
34183a50:	d103      	bne.n	34183a5a <HAL_RCCEx_PeriphCLKConfig+0x786>
34183a52:	2640      	movs	r6, #64	@ 0x40
34183a54:	49a2      	ldr	r1, [pc, #648]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183a56:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183a5a:	4ea1      	ldr	r6, [pc, #644]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183a5c:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
34183a60:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
34183a64:	4329      	orrs	r1, r5
34183a66:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
34183a6a:	0198      	lsls	r0, r3, #6
34183a6c:	d515      	bpl.n	34183a9a <HAL_RCCEx_PeriphCLKConfig+0x7c6>
34183a6e:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
34183a72:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
34183a76:	f001 8017 	beq.w	34184aa8 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
34183a7a:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
34183a7e:	f001 8349 	beq.w	34185114 <HAL_RCCEx_PeriphCLKConfig+0x1e40>
34183a82:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
34183a86:	f000 84ae 	beq.w	341843e6 <HAL_RCCEx_PeriphCLKConfig+0x1112>
34183a8a:	4e95      	ldr	r6, [pc, #596]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183a8c:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
34183a90:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34183a94:	4329      	orrs	r1, r5
34183a96:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
34183a9a:	0159      	lsls	r1, r3, #5
34183a9c:	d512      	bpl.n	34183ac4 <HAL_RCCEx_PeriphCLKConfig+0x7f0>
34183a9e:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
34183aa2:	2d20      	cmp	r5, #32
34183aa4:	f001 802c 	beq.w	34184b00 <HAL_RCCEx_PeriphCLKConfig+0x182c>
34183aa8:	2d10      	cmp	r5, #16
34183aaa:	d103      	bne.n	34183ab4 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34183aac:	2640      	movs	r6, #64	@ 0x40
34183aae:	498c      	ldr	r1, [pc, #560]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183ab0:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183ab4:	4e8a      	ldr	r6, [pc, #552]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183ab6:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
34183aba:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34183abe:	4329      	orrs	r1, r5
34183ac0:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
34183ac4:	00df      	lsls	r7, r3, #3
34183ac6:	d521      	bpl.n	34183b0c <HAL_RCCEx_PeriphCLKConfig+0x838>
34183ac8:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
34183acc:	4d86      	ldr	r5, [pc, #536]	@ (34183ce8 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
34183ace:	42a9      	cmp	r1, r5
34183ad0:	f001 80d2 	beq.w	34184c78 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
34183ad4:	4d85      	ldr	r5, [pc, #532]	@ (34183cec <HAL_RCCEx_PeriphCLKConfig+0xa18>)
34183ad6:	42a9      	cmp	r1, r5
34183ad8:	f001 81e1 	beq.w	34184e9e <HAL_RCCEx_PeriphCLKConfig+0x1bca>
34183adc:	4d84      	ldr	r5, [pc, #528]	@ (34183cf0 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
34183ade:	42a9      	cmp	r1, r5
34183ae0:	f000 8498 	beq.w	34184414 <HAL_RCCEx_PeriphCLKConfig+0x1140>
34183ae4:	4e7f      	ldr	r6, [pc, #508]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183ae6:	fa5f fe81 	uxtb.w	lr, r1
34183aea:	f3c1 2704 	ubfx	r7, r1, #8, #5
34183aee:	f85e 5006 	ldr.w	r5, [lr, r6]
34183af2:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183af6:	fa0c fc07 	lsl.w	ip, ip, r7
34183afa:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183afe:	ea25 0c0c 	bic.w	ip, r5, ip
34183b02:	40b9      	lsls	r1, r7
34183b04:	ea4c 0101 	orr.w	r1, ip, r1
34183b08:	f84e 1006 	str.w	r1, [lr, r6]
34183b0c:	009e      	lsls	r6, r3, #2
34183b0e:	d520      	bpl.n	34183b52 <HAL_RCCEx_PeriphCLKConfig+0x87e>
34183b10:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
34183b14:	4977      	ldr	r1, [pc, #476]	@ (34183cf4 <HAL_RCCEx_PeriphCLKConfig+0xa20>)
34183b16:	428b      	cmp	r3, r1
34183b18:	f000 869f 	beq.w	3418485a <HAL_RCCEx_PeriphCLKConfig+0x1586>
34183b1c:	4976      	ldr	r1, [pc, #472]	@ (34183cf8 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
34183b1e:	428b      	cmp	r3, r1
34183b20:	f001 8113 	beq.w	34184d4a <HAL_RCCEx_PeriphCLKConfig+0x1a76>
34183b24:	4975      	ldr	r1, [pc, #468]	@ (34183cfc <HAL_RCCEx_PeriphCLKConfig+0xa28>)
34183b26:	428b      	cmp	r3, r1
34183b28:	f000 8441 	beq.w	341843ae <HAL_RCCEx_PeriphCLKConfig+0x10da>
34183b2c:	4e6d      	ldr	r6, [pc, #436]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183b2e:	fa5f fc83 	uxtb.w	ip, r3
34183b32:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183b36:	f85c 1006 	ldr.w	r1, [ip, r6]
34183b3a:	0e1d      	lsrs	r5, r3, #24
34183b3c:	fa05 f50e 	lsl.w	r5, r5, lr
34183b40:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183b44:	ea21 0105 	bic.w	r1, r1, r5
34183b48:	fa03 f30e 	lsl.w	r3, r3, lr
34183b4c:	430b      	orrs	r3, r1
34183b4e:	f84c 3006 	str.w	r3, [ip, r6]
34183b52:	07d5      	lsls	r5, r2, #31
34183b54:	d512      	bpl.n	34183b7c <HAL_RCCEx_PeriphCLKConfig+0x8a8>
34183b56:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
34183b5a:	2902      	cmp	r1, #2
34183b5c:	f000 84eb 	beq.w	34184536 <HAL_RCCEx_PeriphCLKConfig+0x1262>
34183b60:	2903      	cmp	r1, #3
34183b62:	f001 82ec 	beq.w	3418513e <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
34183b66:	2901      	cmp	r1, #1
34183b68:	f000 8437 	beq.w	341843da <HAL_RCCEx_PeriphCLKConfig+0x1106>
34183b6c:	4d5c      	ldr	r5, [pc, #368]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183b6e:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
34183b72:	f023 0307 	bic.w	r3, r3, #7
34183b76:	430b      	orrs	r3, r1
34183b78:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
34183b7c:	0790      	lsls	r0, r2, #30
34183b7e:	d520      	bpl.n	34183bc2 <HAL_RCCEx_PeriphCLKConfig+0x8ee>
34183b80:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
34183b84:	495e      	ldr	r1, [pc, #376]	@ (34183d00 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
34183b86:	428b      	cmp	r3, r1
34183b88:	f000 87d1 	beq.w	34184b2e <HAL_RCCEx_PeriphCLKConfig+0x185a>
34183b8c:	495d      	ldr	r1, [pc, #372]	@ (34183d04 <HAL_RCCEx_PeriphCLKConfig+0xa30>)
34183b8e:	428b      	cmp	r3, r1
34183b90:	f001 81ee 	beq.w	34184f70 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
34183b94:	495c      	ldr	r1, [pc, #368]	@ (34183d08 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
34183b96:	428b      	cmp	r3, r1
34183b98:	f000 8414 	beq.w	341843c4 <HAL_RCCEx_PeriphCLKConfig+0x10f0>
34183b9c:	4e51      	ldr	r6, [pc, #324]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183b9e:	fa5f fc83 	uxtb.w	ip, r3
34183ba2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183ba6:	f85c 1006 	ldr.w	r1, [ip, r6]
34183baa:	0e1d      	lsrs	r5, r3, #24
34183bac:	fa05 f50e 	lsl.w	r5, r5, lr
34183bb0:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183bb4:	ea21 0105 	bic.w	r1, r1, r5
34183bb8:	fa03 f30e 	lsl.w	r3, r3, lr
34183bbc:	430b      	orrs	r3, r1
34183bbe:	f84c 3006 	str.w	r3, [ip, r6]
34183bc2:	0751      	lsls	r1, r2, #29
34183bc4:	d520      	bpl.n	34183c08 <HAL_RCCEx_PeriphCLKConfig+0x934>
34183bc6:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
34183bca:	4950      	ldr	r1, [pc, #320]	@ (34183d0c <HAL_RCCEx_PeriphCLKConfig+0xa38>)
34183bcc:	428b      	cmp	r3, r1
34183bce:	f001 8001 	beq.w	34184bd4 <HAL_RCCEx_PeriphCLKConfig+0x1900>
34183bd2:	494f      	ldr	r1, [pc, #316]	@ (34183d10 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
34183bd4:	428b      	cmp	r3, r1
34183bd6:	f001 8177 	beq.w	34184ec8 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
34183bda:	494e      	ldr	r1, [pc, #312]	@ (34183d14 <HAL_RCCEx_PeriphCLKConfig+0xa40>)
34183bdc:	428b      	cmp	r3, r1
34183bde:	f000 8413 	beq.w	34184408 <HAL_RCCEx_PeriphCLKConfig+0x1134>
34183be2:	4e40      	ldr	r6, [pc, #256]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183be4:	fa5f fc83 	uxtb.w	ip, r3
34183be8:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183bec:	f85c 1006 	ldr.w	r1, [ip, r6]
34183bf0:	0e1d      	lsrs	r5, r3, #24
34183bf2:	fa05 f50e 	lsl.w	r5, r5, lr
34183bf6:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183bfa:	ea21 0105 	bic.w	r1, r1, r5
34183bfe:	fa03 f30e 	lsl.w	r3, r3, lr
34183c02:	430b      	orrs	r3, r1
34183c04:	f84c 3006 	str.w	r3, [ip, r6]
34183c08:	0713      	lsls	r3, r2, #28
34183c0a:	d520      	bpl.n	34183c4e <HAL_RCCEx_PeriphCLKConfig+0x97a>
34183c0c:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
34183c10:	4941      	ldr	r1, [pc, #260]	@ (34183d18 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
34183c12:	428b      	cmp	r3, r1
34183c14:	f000 84a3 	beq.w	3418455e <HAL_RCCEx_PeriphCLKConfig+0x128a>
34183c18:	4940      	ldr	r1, [pc, #256]	@ (34183d1c <HAL_RCCEx_PeriphCLKConfig+0xa48>)
34183c1a:	428b      	cmp	r3, r1
34183c1c:	f001 82f9 	beq.w	34185212 <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
34183c20:	493f      	ldr	r1, [pc, #252]	@ (34183d20 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
34183c22:	428b      	cmp	r3, r1
34183c24:	f000 83c9 	beq.w	341843ba <HAL_RCCEx_PeriphCLKConfig+0x10e6>
34183c28:	4e2e      	ldr	r6, [pc, #184]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183c2a:	fa5f fc83 	uxtb.w	ip, r3
34183c2e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183c32:	f85c 1006 	ldr.w	r1, [ip, r6]
34183c36:	0e1d      	lsrs	r5, r3, #24
34183c38:	fa05 f50e 	lsl.w	r5, r5, lr
34183c3c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183c40:	ea21 0105 	bic.w	r1, r1, r5
34183c44:	fa03 f30e 	lsl.w	r3, r3, lr
34183c48:	430b      	orrs	r3, r1
34183c4a:	f84c 3006 	str.w	r3, [ip, r6]
34183c4e:	06d7      	lsls	r7, r2, #27
34183c50:	d520      	bpl.n	34183c94 <HAL_RCCEx_PeriphCLKConfig+0x9c0>
34183c52:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
34183c56:	4933      	ldr	r1, [pc, #204]	@ (34183d24 <HAL_RCCEx_PeriphCLKConfig+0xa50>)
34183c58:	428b      	cmp	r3, r1
34183c5a:	f000 8710 	beq.w	34184a7e <HAL_RCCEx_PeriphCLKConfig+0x17aa>
34183c5e:	4932      	ldr	r1, [pc, #200]	@ (34183d28 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
34183c60:	428b      	cmp	r3, r1
34183c62:	f001 81af 	beq.w	34184fc4 <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
34183c66:	4931      	ldr	r1, [pc, #196]	@ (34183d2c <HAL_RCCEx_PeriphCLKConfig+0xa58>)
34183c68:	428b      	cmp	r3, r1
34183c6a:	f000 83c2 	beq.w	341843f2 <HAL_RCCEx_PeriphCLKConfig+0x111e>
34183c6e:	4e1d      	ldr	r6, [pc, #116]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183c70:	fa5f fc83 	uxtb.w	ip, r3
34183c74:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183c78:	f85c 1006 	ldr.w	r1, [ip, r6]
34183c7c:	0e1d      	lsrs	r5, r3, #24
34183c7e:	fa05 f50e 	lsl.w	r5, r5, lr
34183c82:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183c86:	ea21 0105 	bic.w	r1, r1, r5
34183c8a:	fa03 f30e 	lsl.w	r3, r3, lr
34183c8e:	430b      	orrs	r3, r1
34183c90:	f84c 3006 	str.w	r3, [ip, r6]
34183c94:	0696      	lsls	r6, r2, #26
34183c96:	d551      	bpl.n	34183d3c <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183c98:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34183c9c:	4924      	ldr	r1, [pc, #144]	@ (34183d30 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
34183c9e:	428b      	cmp	r3, r1
34183ca0:	f000 8471 	beq.w	34184586 <HAL_RCCEx_PeriphCLKConfig+0x12b2>
34183ca4:	4923      	ldr	r1, [pc, #140]	@ (34183d34 <HAL_RCCEx_PeriphCLKConfig+0xa60>)
34183ca6:	428b      	cmp	r3, r1
34183ca8:	f001 82c8 	beq.w	3418523c <HAL_RCCEx_PeriphCLKConfig+0x1f68>
34183cac:	4922      	ldr	r1, [pc, #136]	@ (34183d38 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
34183cae:	428b      	cmp	r3, r1
34183cb0:	f000 838e 	beq.w	341843d0 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
34183cb4:	4e0b      	ldr	r6, [pc, #44]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183cb6:	fa5f fc83 	uxtb.w	ip, r3
34183cba:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183cbe:	f85c 1006 	ldr.w	r1, [ip, r6]
34183cc2:	0e1d      	lsrs	r5, r3, #24
34183cc4:	fa05 f50e 	lsl.w	r5, r5, lr
34183cc8:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183ccc:	ea21 0105 	bic.w	r1, r1, r5
34183cd0:	fa03 f30e 	lsl.w	r3, r3, lr
34183cd4:	430b      	orrs	r3, r1
34183cd6:	f84c 3006 	str.w	r3, [ip, r6]
34183cda:	e02f      	b.n	34183d3c <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183cdc:	0701182c 	.word	0x0701182c
34183ce0:	56028000 	.word	0x56028000
34183ce4:	56028144 	.word	0x56028144
34183ce8:	07021418 	.word	0x07021418
34183cec:	07031418 	.word	0x07031418
34183cf0:	07011418 	.word	0x07011418
34183cf4:	07021818 	.word	0x07021818
34183cf8:	07031818 	.word	0x07031818
34183cfc:	07011818 	.word	0x07011818
34183d00:	07020420 	.word	0x07020420
34183d04:	07030420 	.word	0x07030420
34183d08:	07010420 	.word	0x07010420
34183d0c:	07020820 	.word	0x07020820
34183d10:	07030820 	.word	0x07030820
34183d14:	07010820 	.word	0x07010820
34183d18:	07020c20 	.word	0x07020c20
34183d1c:	07030c20 	.word	0x07030c20
34183d20:	07010c20 	.word	0x07010c20
34183d24:	07021020 	.word	0x07021020
34183d28:	07031020 	.word	0x07031020
34183d2c:	07011020 	.word	0x07011020
34183d30:	07021420 	.word	0x07021420
34183d34:	07031420 	.word	0x07031420
34183d38:	07011420 	.word	0x07011420
34183d3c:	0655      	lsls	r5, r2, #25
34183d3e:	d520      	bpl.n	34183d82 <HAL_RCCEx_PeriphCLKConfig+0xaae>
34183d40:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34183d44:	49c4      	ldr	r1, [pc, #784]	@ (34184058 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
34183d46:	428b      	cmp	r3, r1
34183d48:	f000 8782 	beq.w	34184c50 <HAL_RCCEx_PeriphCLKConfig+0x197c>
34183d4c:	49c3      	ldr	r1, [pc, #780]	@ (3418405c <HAL_RCCEx_PeriphCLKConfig+0xd88>)
34183d4e:	428b      	cmp	r3, r1
34183d50:	f000 87a7 	beq.w	34184ca2 <HAL_RCCEx_PeriphCLKConfig+0x19ce>
34183d54:	49c2      	ldr	r1, [pc, #776]	@ (34184060 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
34183d56:	428b      	cmp	r3, r1
34183d58:	f000 8362 	beq.w	34184420 <HAL_RCCEx_PeriphCLKConfig+0x114c>
34183d5c:	4ec1      	ldr	r6, [pc, #772]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183d5e:	fa5f fc83 	uxtb.w	ip, r3
34183d62:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183d66:	f85c 1006 	ldr.w	r1, [ip, r6]
34183d6a:	0e1d      	lsrs	r5, r3, #24
34183d6c:	fa05 f50e 	lsl.w	r5, r5, lr
34183d70:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183d74:	ea21 0105 	bic.w	r1, r1, r5
34183d78:	fa03 f30e 	lsl.w	r3, r3, lr
34183d7c:	430b      	orrs	r3, r1
34183d7e:	f84c 3006 	str.w	r3, [ip, r6]
34183d82:	05d0      	lsls	r0, r2, #23
34183d84:	d520      	bpl.n	34183dc8 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
34183d86:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
34183d8a:	49b7      	ldr	r1, [pc, #732]	@ (34184068 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
34183d8c:	428b      	cmp	r3, r1
34183d8e:	f000 8735 	beq.w	34184bfc <HAL_RCCEx_PeriphCLKConfig+0x1928>
34183d92:	49b6      	ldr	r1, [pc, #728]	@ (3418406c <HAL_RCCEx_PeriphCLKConfig+0xd98>)
34183d94:	428b      	cmp	r3, r1
34183d96:	f000 8799 	beq.w	34184ccc <HAL_RCCEx_PeriphCLKConfig+0x19f8>
34183d9a:	49b5      	ldr	r1, [pc, #724]	@ (34184070 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
34183d9c:	428b      	cmp	r3, r1
34183d9e:	f000 834f 	beq.w	34184440 <HAL_RCCEx_PeriphCLKConfig+0x116c>
34183da2:	4eb0      	ldr	r6, [pc, #704]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183da4:	fa5f fc83 	uxtb.w	ip, r3
34183da8:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183dac:	f85c 1006 	ldr.w	r1, [ip, r6]
34183db0:	0e1d      	lsrs	r5, r3, #24
34183db2:	fa05 f50e 	lsl.w	r5, r5, lr
34183db6:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183dba:	ea21 0105 	bic.w	r1, r1, r5
34183dbe:	fa03 f30e 	lsl.w	r3, r3, lr
34183dc2:	430b      	orrs	r3, r1
34183dc4:	f84c 3006 	str.w	r3, [ip, r6]
34183dc8:	0591      	lsls	r1, r2, #22
34183dca:	d520      	bpl.n	34183e0e <HAL_RCCEx_PeriphCLKConfig+0xb3a>
34183dcc:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34183dd0:	49a8      	ldr	r1, [pc, #672]	@ (34184074 <HAL_RCCEx_PeriphCLKConfig+0xda0>)
34183dd2:	428b      	cmp	r3, r1
34183dd4:	f000 8372 	beq.w	341844bc <HAL_RCCEx_PeriphCLKConfig+0x11e8>
34183dd8:	49a7      	ldr	r1, [pc, #668]	@ (34184078 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
34183dda:	428b      	cmp	r3, r1
34183ddc:	f001 809e 	beq.w	34184f1c <HAL_RCCEx_PeriphCLKConfig+0x1c48>
34183de0:	49a6      	ldr	r1, [pc, #664]	@ (3418407c <HAL_RCCEx_PeriphCLKConfig+0xda8>)
34183de2:	428b      	cmp	r3, r1
34183de4:	f000 8340 	beq.w	34184468 <HAL_RCCEx_PeriphCLKConfig+0x1194>
34183de8:	4e9e      	ldr	r6, [pc, #632]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183dea:	fa5f fc83 	uxtb.w	ip, r3
34183dee:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183df2:	f85c 1006 	ldr.w	r1, [ip, r6]
34183df6:	0e1d      	lsrs	r5, r3, #24
34183df8:	fa05 f50e 	lsl.w	r5, r5, lr
34183dfc:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183e00:	ea21 0105 	bic.w	r1, r1, r5
34183e04:	fa03 f30e 	lsl.w	r3, r3, lr
34183e08:	430b      	orrs	r3, r1
34183e0a:	f84c 3006 	str.w	r3, [ip, r6]
34183e0e:	0553      	lsls	r3, r2, #21
34183e10:	d520      	bpl.n	34183e54 <HAL_RCCEx_PeriphCLKConfig+0xb80>
34183e12:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
34183e16:	499a      	ldr	r1, [pc, #616]	@ (34184080 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
34183e18:	428b      	cmp	r3, r1
34183e1a:	f000 86b1 	beq.w	34184b80 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
34183e1e:	4999      	ldr	r1, [pc, #612]	@ (34184084 <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
34183e20:	428b      	cmp	r3, r1
34183e22:	f000 8768 	beq.w	34184cf6 <HAL_RCCEx_PeriphCLKConfig+0x1a22>
34183e26:	4998      	ldr	r1, [pc, #608]	@ (34184088 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
34183e28:	428b      	cmp	r3, r1
34183e2a:	f000 8313 	beq.w	34184454 <HAL_RCCEx_PeriphCLKConfig+0x1180>
34183e2e:	4e8d      	ldr	r6, [pc, #564]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183e30:	fa5f fc83 	uxtb.w	ip, r3
34183e34:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183e38:	f85c 1006 	ldr.w	r1, [ip, r6]
34183e3c:	0e1d      	lsrs	r5, r3, #24
34183e3e:	fa05 f50e 	lsl.w	r5, r5, lr
34183e42:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183e46:	ea21 0105 	bic.w	r1, r1, r5
34183e4a:	fa03 f30e 	lsl.w	r3, r3, lr
34183e4e:	430b      	orrs	r3, r1
34183e50:	f84c 3006 	str.w	r3, [ip, r6]
34183e54:	0517      	lsls	r7, r2, #20
34183e56:	d520      	bpl.n	34183e9a <HAL_RCCEx_PeriphCLKConfig+0xbc6>
34183e58:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
34183e5c:	498b      	ldr	r1, [pc, #556]	@ (3418408c <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
34183e5e:	428b      	cmp	r3, r1
34183e60:	f000 85b9 	beq.w	341849d6 <HAL_RCCEx_PeriphCLKConfig+0x1702>
34183e64:	498a      	ldr	r1, [pc, #552]	@ (34184090 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
34183e66:	428b      	cmp	r3, r1
34183e68:	f001 817d 	beq.w	34185166 <HAL_RCCEx_PeriphCLKConfig+0x1e92>
34183e6c:	4989      	ldr	r1, [pc, #548]	@ (34184094 <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
34183e6e:	428b      	cmp	r3, r1
34183e70:	f000 8304 	beq.w	3418447c <HAL_RCCEx_PeriphCLKConfig+0x11a8>
34183e74:	4e7b      	ldr	r6, [pc, #492]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183e76:	fa5f fc83 	uxtb.w	ip, r3
34183e7a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183e7e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183e82:	0e1d      	lsrs	r5, r3, #24
34183e84:	fa05 f50e 	lsl.w	r5, r5, lr
34183e88:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183e8c:	ea21 0105 	bic.w	r1, r1, r5
34183e90:	fa03 f30e 	lsl.w	r3, r3, lr
34183e94:	430b      	orrs	r3, r1
34183e96:	f84c 3006 	str.w	r3, [ip, r6]
34183e9a:	04d6      	lsls	r6, r2, #19
34183e9c:	d520      	bpl.n	34183ee0 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
34183e9e:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
34183ea2:	497d      	ldr	r1, [pc, #500]	@ (34184098 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
34183ea4:	428b      	cmp	r3, r1
34183ea6:	f000 86be 	beq.w	34184c26 <HAL_RCCEx_PeriphCLKConfig+0x1952>
34183eaa:	497c      	ldr	r1, [pc, #496]	@ (3418409c <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
34183eac:	428b      	cmp	r3, r1
34183eae:	f000 8737 	beq.w	34184d20 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
34183eb2:	497b      	ldr	r1, [pc, #492]	@ (341840a0 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
34183eb4:	428b      	cmp	r3, r1
34183eb6:	f000 82c8 	beq.w	3418444a <HAL_RCCEx_PeriphCLKConfig+0x1176>
34183eba:	4e6a      	ldr	r6, [pc, #424]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183ebc:	fa5f fc83 	uxtb.w	ip, r3
34183ec0:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183ec4:	f85c 1006 	ldr.w	r1, [ip, r6]
34183ec8:	0e1d      	lsrs	r5, r3, #24
34183eca:	fa05 f50e 	lsl.w	r5, r5, lr
34183ece:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183ed2:	ea21 0105 	bic.w	r1, r1, r5
34183ed6:	fa03 f30e 	lsl.w	r3, r3, lr
34183eda:	430b      	orrs	r3, r1
34183edc:	f84c 3006 	str.w	r3, [ip, r6]
34183ee0:	0495      	lsls	r5, r2, #18
34183ee2:	d520      	bpl.n	34183f26 <HAL_RCCEx_PeriphCLKConfig+0xc52>
34183ee4:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
34183ee8:	496e      	ldr	r1, [pc, #440]	@ (341840a4 <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
34183eea:	428b      	cmp	r3, r1
34183eec:	f000 82fa 	beq.w	341844e4 <HAL_RCCEx_PeriphCLKConfig+0x1210>
34183ef0:	496d      	ldr	r1, [pc, #436]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
34183ef2:	428b      	cmp	r3, r1
34183ef4:	f001 814c 	beq.w	34185190 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
34183ef8:	496c      	ldr	r1, [pc, #432]	@ (341840ac <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
34183efa:	428b      	cmp	r3, r1
34183efc:	f000 82b9 	beq.w	34184472 <HAL_RCCEx_PeriphCLKConfig+0x119e>
34183f00:	4e58      	ldr	r6, [pc, #352]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183f02:	fa5f fc83 	uxtb.w	ip, r3
34183f06:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f0a:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f0e:	0e1d      	lsrs	r5, r3, #24
34183f10:	fa05 f50e 	lsl.w	r5, r5, lr
34183f14:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f18:	ea21 0105 	bic.w	r1, r1, r5
34183f1c:	fa03 f30e 	lsl.w	r3, r3, lr
34183f20:	430b      	orrs	r3, r1
34183f22:	f84c 3006 	str.w	r3, [ip, r6]
34183f26:	0450      	lsls	r0, r2, #17
34183f28:	d520      	bpl.n	34183f6c <HAL_RCCEx_PeriphCLKConfig+0xc98>
34183f2a:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
34183f2e:	4960      	ldr	r1, [pc, #384]	@ (341840b0 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
34183f30:	428b      	cmp	r3, r1
34183f32:	f000 8610 	beq.w	34184b56 <HAL_RCCEx_PeriphCLKConfig+0x1882>
34183f36:	495f      	ldr	r1, [pc, #380]	@ (341840b4 <HAL_RCCEx_PeriphCLKConfig+0xde0>)
34183f38:	428b      	cmp	r3, r1
34183f3a:	f000 87da 	beq.w	34184ef2 <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
34183f3e:	495e      	ldr	r1, [pc, #376]	@ (341840b8 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
34183f40:	428b      	cmp	r3, r1
34183f42:	f000 828c 	beq.w	3418445e <HAL_RCCEx_PeriphCLKConfig+0x118a>
34183f46:	4e47      	ldr	r6, [pc, #284]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183f48:	fa5f fc83 	uxtb.w	ip, r3
34183f4c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f50:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f54:	0e1d      	lsrs	r5, r3, #24
34183f56:	fa05 f50e 	lsl.w	r5, r5, lr
34183f5a:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f5e:	ea21 0105 	bic.w	r1, r1, r5
34183f62:	fa03 f30e 	lsl.w	r3, r3, lr
34183f66:	430b      	orrs	r3, r1
34183f68:	f84c 3006 	str.w	r3, [ip, r6]
34183f6c:	0411      	lsls	r1, r2, #16
34183f6e:	d520      	bpl.n	34183fb2 <HAL_RCCEx_PeriphCLKConfig+0xcde>
34183f70:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
34183f74:	4951      	ldr	r1, [pc, #324]	@ (341840bc <HAL_RCCEx_PeriphCLKConfig+0xde8>)
34183f76:	428b      	cmp	r3, r1
34183f78:	f000 8518 	beq.w	341849ac <HAL_RCCEx_PeriphCLKConfig+0x16d8>
34183f7c:	4950      	ldr	r1, [pc, #320]	@ (341840c0 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
34183f7e:	428b      	cmp	r3, r1
34183f80:	f000 8736 	beq.w	34184df0 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
34183f84:	494f      	ldr	r1, [pc, #316]	@ (341840c4 <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
34183f86:	428b      	cmp	r3, r1
34183f88:	f000 827d 	beq.w	34184486 <HAL_RCCEx_PeriphCLKConfig+0x11b2>
34183f8c:	4e35      	ldr	r6, [pc, #212]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183f8e:	fa5f fc83 	uxtb.w	ip, r3
34183f92:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f96:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f9a:	0e1d      	lsrs	r5, r3, #24
34183f9c:	fa05 f50e 	lsl.w	r5, r5, lr
34183fa0:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183fa4:	ea21 0105 	bic.w	r1, r1, r5
34183fa8:	fa03 f30e 	lsl.w	r3, r3, lr
34183fac:	430b      	orrs	r3, r1
34183fae:	f84c 3006 	str.w	r3, [ip, r6]
34183fb2:	03d3      	lsls	r3, r2, #15
34183fb4:	d520      	bpl.n	34183ff8 <HAL_RCCEx_PeriphCLKConfig+0xd24>
34183fb6:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
34183fba:	4943      	ldr	r1, [pc, #268]	@ (341840c8 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
34183fbc:	428b      	cmp	r3, r1
34183fbe:	f000 834b 	beq.w	34184658 <HAL_RCCEx_PeriphCLKConfig+0x1384>
34183fc2:	4942      	ldr	r1, [pc, #264]	@ (341840cc <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
34183fc4:	428b      	cmp	r3, r1
34183fc6:	f000 8728 	beq.w	34184e1a <HAL_RCCEx_PeriphCLKConfig+0x1b46>
34183fca:	4941      	ldr	r1, [pc, #260]	@ (341840d0 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
34183fcc:	428b      	cmp	r3, r1
34183fce:	f000 825f 	beq.w	34184490 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
34183fd2:	4e24      	ldr	r6, [pc, #144]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183fd4:	fa5f fc83 	uxtb.w	ip, r3
34183fd8:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183fdc:	f85c 1006 	ldr.w	r1, [ip, r6]
34183fe0:	0e1d      	lsrs	r5, r3, #24
34183fe2:	fa05 f50e 	lsl.w	r5, r5, lr
34183fe6:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183fea:	ea21 0105 	bic.w	r1, r1, r5
34183fee:	fa03 f30e 	lsl.w	r3, r3, lr
34183ff2:	430b      	orrs	r3, r1
34183ff4:	f84c 3006 	str.w	r3, [ip, r6]
34183ff8:	0397      	lsls	r7, r2, #14
34183ffa:	d520      	bpl.n	3418403e <HAL_RCCEx_PeriphCLKConfig+0xd6a>
34183ffc:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
34184000:	4934      	ldr	r1, [pc, #208]	@ (341840d4 <HAL_RCCEx_PeriphCLKConfig+0xe00>)
34184002:	428b      	cmp	r3, r1
34184004:	f000 84fc 	beq.w	34184a00 <HAL_RCCEx_PeriphCLKConfig+0x172c>
34184008:	4933      	ldr	r1, [pc, #204]	@ (341840d8 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
3418400a:	428b      	cmp	r3, r1
3418400c:	f000 87c5 	beq.w	34184f9a <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
34184010:	4932      	ldr	r1, [pc, #200]	@ (341840dc <HAL_RCCEx_PeriphCLKConfig+0xe08>)
34184012:	428b      	cmp	r3, r1
34184014:	f000 8241 	beq.w	3418449a <HAL_RCCEx_PeriphCLKConfig+0x11c6>
34184018:	4e12      	ldr	r6, [pc, #72]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418401a:	fa5f fc83 	uxtb.w	ip, r3
3418401e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184022:	f85c 1006 	ldr.w	r1, [ip, r6]
34184026:	0e1d      	lsrs	r5, r3, #24
34184028:	fa05 f50e 	lsl.w	r5, r5, lr
3418402c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184030:	ea21 0105 	bic.w	r1, r1, r5
34184034:	fa03 f30e 	lsl.w	r3, r3, lr
34184038:	430b      	orrs	r3, r1
3418403a:	f84c 3006 	str.w	r3, [ip, r6]
3418403e:	0356      	lsls	r6, r2, #13
34184040:	d575      	bpl.n	3418412e <HAL_RCCEx_PeriphCLKConfig+0xe5a>
34184042:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34184046:	4926      	ldr	r1, [pc, #152]	@ (341840e0 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
34184048:	428b      	cmp	r3, r1
3418404a:	f000 84ee 	beq.w	34184a2a <HAL_RCCEx_PeriphCLKConfig+0x1756>
3418404e:	4925      	ldr	r1, [pc, #148]	@ (341840e4 <HAL_RCCEx_PeriphCLKConfig+0xe10>)
34184050:	428b      	cmp	r3, r1
34184052:	d14d      	bne.n	341840f0 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
34184054:	e048      	b.n	341840e8 <HAL_RCCEx_PeriphCLKConfig+0xe14>
34184056:	bf00      	nop
34184058:	07021820 	.word	0x07021820
3418405c:	07031820 	.word	0x07031820
34184060:	07011820 	.word	0x07011820
34184064:	56028144 	.word	0x56028144
34184068:	07020030 	.word	0x07020030
3418406c:	07030030 	.word	0x07030030
34184070:	07010030 	.word	0x07010030
34184074:	07020430 	.word	0x07020430
34184078:	07030430 	.word	0x07030430
3418407c:	07010430 	.word	0x07010430
34184080:	07020830 	.word	0x07020830
34184084:	07030830 	.word	0x07030830
34184088:	07010830 	.word	0x07010830
3418408c:	07020c30 	.word	0x07020c30
34184090:	07030c30 	.word	0x07030c30
34184094:	07010c30 	.word	0x07010c30
34184098:	07021030 	.word	0x07021030
3418409c:	07031030 	.word	0x07031030
341840a0:	07011030 	.word	0x07011030
341840a4:	07021430 	.word	0x07021430
341840a8:	07031430 	.word	0x07031430
341840ac:	07011430 	.word	0x07011430
341840b0:	07021830 	.word	0x07021830
341840b4:	07031830 	.word	0x07031830
341840b8:	07011830 	.word	0x07011830
341840bc:	07021c30 	.word	0x07021c30
341840c0:	07031c30 	.word	0x07031c30
341840c4:	07011c30 	.word	0x07011c30
341840c8:	07020034 	.word	0x07020034
341840cc:	07030034 	.word	0x07030034
341840d0:	07010034 	.word	0x07010034
341840d4:	07020434 	.word	0x07020434
341840d8:	07030434 	.word	0x07030434
341840dc:	07010434 	.word	0x07010434
341840e0:	03020c14 	.word	0x03020c14
341840e4:	03010c14 	.word	0x03010c14
341840e8:	2540      	movs	r5, #64	@ 0x40
341840ea:	49d0      	ldr	r1, [pc, #832]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341840ec:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341840f0:	4ecf      	ldr	r6, [pc, #828]	@ (34184430 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
341840f2:	fa5f fc83 	uxtb.w	ip, r3
341840f6:	f85c 1006 	ldr.w	r1, [ip, r6]
341840fa:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341840fe:	f3c3 6506 	ubfx	r5, r3, #24, #7
34184102:	fa05 f50e 	lsl.w	r5, r5, lr
34184106:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418410a:	ea21 0105 	bic.w	r1, r1, r5
3418410e:	fa03 f30e 	lsl.w	r3, r3, lr
34184112:	430b      	orrs	r3, r1
34184114:	f84c 3006 	str.w	r3, [ip, r6]
34184118:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
3418411c:	49c3      	ldr	r1, [pc, #780]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418411e:	2b00      	cmp	r3, #0
34184120:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34184122:	bfb4      	ite	lt
34184124:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184128:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
3418412c:	654b      	str	r3, [r1, #84]	@ 0x54
3418412e:	02d5      	lsls	r5, r2, #11
34184130:	d52b      	bpl.n	3418418a <HAL_RCCEx_PeriphCLKConfig+0xeb6>
34184132:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34184136:	49bf      	ldr	r1, [pc, #764]	@ (34184434 <HAL_RCCEx_PeriphCLKConfig+0x1160>)
34184138:	428b      	cmp	r3, r1
3418413a:	f000 848b 	beq.w	34184a54 <HAL_RCCEx_PeriphCLKConfig+0x1780>
3418413e:	49be      	ldr	r1, [pc, #760]	@ (34184438 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
34184140:	428b      	cmp	r3, r1
34184142:	d103      	bne.n	3418414c <HAL_RCCEx_PeriphCLKConfig+0xe78>
34184144:	2540      	movs	r5, #64	@ 0x40
34184146:	49b9      	ldr	r1, [pc, #740]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184148:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418414c:	4eb8      	ldr	r6, [pc, #736]	@ (34184430 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
3418414e:	fa5f fc83 	uxtb.w	ip, r3
34184152:	f85c 1006 	ldr.w	r1, [ip, r6]
34184156:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418415a:	f3c3 6506 	ubfx	r5, r3, #24, #7
3418415e:	fa05 f50e 	lsl.w	r5, r5, lr
34184162:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184166:	ea21 0105 	bic.w	r1, r1, r5
3418416a:	fa03 f30e 	lsl.w	r3, r3, lr
3418416e:	430b      	orrs	r3, r1
34184170:	f84c 3006 	str.w	r3, [ip, r6]
34184174:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34184178:	49ac      	ldr	r1, [pc, #688]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418417a:	2b00      	cmp	r3, #0
3418417c:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
3418417e:	bfb4      	ite	lt
34184180:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184184:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34184188:	654b      	str	r3, [r1, #84]	@ 0x54
3418418a:	0310      	lsls	r0, r2, #12
3418418c:	d520      	bpl.n	341841d0 <HAL_RCCEx_PeriphCLKConfig+0xefc>
3418418e:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34184192:	4ea7      	ldr	r6, [pc, #668]	@ (34184430 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34184194:	fa5f fc83 	uxtb.w	ip, r3
34184198:	f85c 1006 	ldr.w	r1, [ip, r6]
3418419c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341841a0:	f3c3 6506 	ubfx	r5, r3, #24, #7
341841a4:	fa05 f50e 	lsl.w	r5, r5, lr
341841a8:	f3c3 4307 	ubfx	r3, r3, #16, #8
341841ac:	ea21 0105 	bic.w	r1, r1, r5
341841b0:	fa03 f30e 	lsl.w	r3, r3, lr
341841b4:	430b      	orrs	r3, r1
341841b6:	f84c 3006 	str.w	r3, [ip, r6]
341841ba:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
341841be:	499b      	ldr	r1, [pc, #620]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341841c0:	2b00      	cmp	r3, #0
341841c2:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
341841c4:	bfb4      	ite	lt
341841c6:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
341841ca:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
341841ce:	654b      	str	r3, [r1, #84]	@ 0x54
341841d0:	0291      	lsls	r1, r2, #10
341841d2:	d520      	bpl.n	34184216 <HAL_RCCEx_PeriphCLKConfig+0xf42>
341841d4:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
341841d8:	4e95      	ldr	r6, [pc, #596]	@ (34184430 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
341841da:	fa5f fc83 	uxtb.w	ip, r3
341841de:	f85c 1006 	ldr.w	r1, [ip, r6]
341841e2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341841e6:	f3c3 6506 	ubfx	r5, r3, #24, #7
341841ea:	fa05 f50e 	lsl.w	r5, r5, lr
341841ee:	f3c3 4307 	ubfx	r3, r3, #16, #8
341841f2:	ea21 0105 	bic.w	r1, r1, r5
341841f6:	fa03 f30e 	lsl.w	r3, r3, lr
341841fa:	430b      	orrs	r3, r1
341841fc:	f84c 3006 	str.w	r3, [ip, r6]
34184200:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34184204:	4989      	ldr	r1, [pc, #548]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184206:	2b00      	cmp	r3, #0
34184208:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
3418420a:	bfb4      	ite	lt
3418420c:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184210:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34184214:	654b      	str	r3, [r1, #84]	@ 0x54
34184216:	0613      	lsls	r3, r2, #24
34184218:	d508      	bpl.n	3418422c <HAL_RCCEx_PeriphCLKConfig+0xf58>
3418421a:	4a84      	ldr	r2, [pc, #528]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418421c:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
34184220:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34184222:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34184226:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
3418422a:	6253      	str	r3, [r2, #36]	@ 0x24
3418422c:	4640      	mov	r0, r8
3418422e:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
34184232:	f400 7540 	and.w	r5, r0, #768	@ 0x300
34184236:	428d      	cmp	r5, r1
34184238:	f43f a85e 	beq.w	341832f8 <HAL_RCCEx_PeriphCLKConfig+0x24>
3418423c:	497f      	ldr	r1, [pc, #508]	@ (3418443c <HAL_RCCEx_PeriphCLKConfig+0x1168>)
3418423e:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
34184240:	f045 0501 	orr.w	r5, r5, #1
34184244:	62cd      	str	r5, [r1, #44]	@ 0x2c
34184246:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
34184248:	07cd      	lsls	r5, r1, #31
3418424a:	f53f a855 	bmi.w	341832f8 <HAL_RCCEx_PeriphCLKConfig+0x24>
3418424e:	f04f 0801 	mov.w	r8, #1
34184252:	f7ff b865 	b.w	34183320 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34184256:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418425a:	4d74      	ldr	r5, [pc, #464]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418425c:	6d67      	ldr	r7, [r4, #84]	@ 0x54
3418425e:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
34184262:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184264:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184268:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418426c:	3f01      	subs	r7, #1
3418426e:	4301      	orrs	r1, r0
34184270:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184274:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
34184278:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418427c:	f7ff b873 	b.w	34183366 <HAL_RCCEx_PeriphCLKConfig+0x92>
34184280:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184284:	4d69      	ldr	r5, [pc, #420]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184286:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184288:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
3418428c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418428e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184292:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184296:	3f01      	subs	r7, #1
34184298:	4301      	orrs	r1, r0
3418429a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418429e:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
341842a2:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341842a6:	f7ff b85e 	b.w	34183366 <HAL_RCCEx_PeriphCLKConfig+0x92>
341842aa:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
341842ae:	4d5f      	ldr	r5, [pc, #380]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341842b0:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
341842b4:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
341842b8:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
341842bc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842c0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842c4:	3f01      	subs	r7, #1
341842c6:	4301      	orrs	r1, r0
341842c8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341842cc:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
341842d0:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341842d4:	f7ff b847 	b.w	34183366 <HAL_RCCEx_PeriphCLKConfig+0x92>
341842d8:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
341842dc:	4d53      	ldr	r5, [pc, #332]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341842de:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
341842e2:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
341842e6:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
341842ea:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842ee:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842f2:	3f01      	subs	r7, #1
341842f4:	4301      	orrs	r1, r0
341842f6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341842fa:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
341842fe:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184302:	f7ff b830 	b.w	34183366 <HAL_RCCEx_PeriphCLKConfig+0x92>
34184306:	2640      	movs	r6, #64	@ 0x40
34184308:	4d48      	ldr	r5, [pc, #288]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418430a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418430e:	f7ff b9eb 	b.w	341836e8 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184312:	2640      	movs	r6, #64	@ 0x40
34184314:	4d45      	ldr	r5, [pc, #276]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184316:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418431a:	f7ff ba69 	b.w	341837f0 <HAL_RCCEx_PeriphCLKConfig+0x51c>
3418431e:	2640      	movs	r6, #64	@ 0x40
34184320:	4d42      	ldr	r5, [pc, #264]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184322:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184326:	f7ff ba21 	b.w	3418376c <HAL_RCCEx_PeriphCLKConfig+0x498>
3418432a:	2640      	movs	r6, #64	@ 0x40
3418432c:	4d3f      	ldr	r5, [pc, #252]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418432e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184332:	f7ff b9fa 	b.w	3418372a <HAL_RCCEx_PeriphCLKConfig+0x456>
34184336:	2640      	movs	r6, #64	@ 0x40
34184338:	4d3c      	ldr	r5, [pc, #240]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418433a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418433e:	f7ff b8a2 	b.w	34183486 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184342:	2640      	movs	r6, #64	@ 0x40
34184344:	4d39      	ldr	r5, [pc, #228]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184346:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418434a:	f7ff b866 	b.w	3418341a <HAL_RCCEx_PeriphCLKConfig+0x146>
3418434e:	2640      	movs	r6, #64	@ 0x40
34184350:	4936      	ldr	r1, [pc, #216]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184352:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184356:	f7ff b8d5 	b.w	34183504 <HAL_RCCEx_PeriphCLKConfig+0x230>
3418435a:	2640      	movs	r6, #64	@ 0x40
3418435c:	4d33      	ldr	r5, [pc, #204]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418435e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184362:	f7ff ba66 	b.w	34183832 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184366:	2640      	movs	r6, #64	@ 0x40
34184368:	4d30      	ldr	r5, [pc, #192]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418436a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418436e:	f7ff b812 	b.w	34183396 <HAL_RCCEx_PeriphCLKConfig+0xc2>
34184372:	2640      	movs	r6, #64	@ 0x40
34184374:	4d2d      	ldr	r5, [pc, #180]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184376:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418437a:	f7ff b82d 	b.w	341833d8 <HAL_RCCEx_PeriphCLKConfig+0x104>
3418437e:	2640      	movs	r6, #64	@ 0x40
34184380:	4d2a      	ldr	r5, [pc, #168]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184382:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184386:	f7ff b89f 	b.w	341834c8 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
3418438a:	2640      	movs	r6, #64	@ 0x40
3418438c:	4d27      	ldr	r5, [pc, #156]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418438e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184392:	f7ff ba0c 	b.w	341837ae <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184396:	2640      	movs	r6, #64	@ 0x40
34184398:	4924      	ldr	r1, [pc, #144]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418439a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418439e:	f7ff b85a 	b.w	34183456 <HAL_RCCEx_PeriphCLKConfig+0x182>
341843a2:	2640      	movs	r6, #64	@ 0x40
341843a4:	4921      	ldr	r1, [pc, #132]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843a6:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341843aa:	f7ff b8c8 	b.w	3418353e <HAL_RCCEx_PeriphCLKConfig+0x26a>
341843ae:	2540      	movs	r5, #64	@ 0x40
341843b0:	491e      	ldr	r1, [pc, #120]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843b2:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341843b6:	f7ff bbb9 	b.w	34183b2c <HAL_RCCEx_PeriphCLKConfig+0x858>
341843ba:	2540      	movs	r5, #64	@ 0x40
341843bc:	491b      	ldr	r1, [pc, #108]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843be:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341843c2:	e431      	b.n	34183c28 <HAL_RCCEx_PeriphCLKConfig+0x954>
341843c4:	2540      	movs	r5, #64	@ 0x40
341843c6:	4919      	ldr	r1, [pc, #100]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843c8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341843cc:	f7ff bbe6 	b.w	34183b9c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
341843d0:	2540      	movs	r5, #64	@ 0x40
341843d2:	4916      	ldr	r1, [pc, #88]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843d4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341843d8:	e46c      	b.n	34183cb4 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
341843da:	2540      	movs	r5, #64	@ 0x40
341843dc:	4b13      	ldr	r3, [pc, #76]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843de:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
341843e2:	f7ff bbc3 	b.w	34183b6c <HAL_RCCEx_PeriphCLKConfig+0x898>
341843e6:	2640      	movs	r6, #64	@ 0x40
341843e8:	4910      	ldr	r1, [pc, #64]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843ea:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341843ee:	f7ff bb4c 	b.w	34183a8a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
341843f2:	2540      	movs	r5, #64	@ 0x40
341843f4:	490d      	ldr	r1, [pc, #52]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341843f6:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341843fa:	e438      	b.n	34183c6e <HAL_RCCEx_PeriphCLKConfig+0x99a>
341843fc:	2640      	movs	r6, #64	@ 0x40
341843fe:	490b      	ldr	r1, [pc, #44]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184400:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184404:	f7ff bb12 	b.w	34183a2c <HAL_RCCEx_PeriphCLKConfig+0x758>
34184408:	2540      	movs	r5, #64	@ 0x40
3418440a:	4908      	ldr	r1, [pc, #32]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418440c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184410:	f7ff bbe7 	b.w	34183be2 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184414:	2640      	movs	r6, #64	@ 0x40
34184416:	4d05      	ldr	r5, [pc, #20]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184418:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418441c:	f7ff bb62 	b.w	34183ae4 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184420:	2540      	movs	r5, #64	@ 0x40
34184422:	4902      	ldr	r1, [pc, #8]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184424:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184428:	e498      	b.n	34183d5c <HAL_RCCEx_PeriphCLKConfig+0xa88>
3418442a:	bf00      	nop
3418442c:	56028000 	.word	0x56028000
34184430:	56028144 	.word	0x56028144
34184434:	03021414 	.word	0x03021414
34184438:	03011414 	.word	0x03011414
3418443c:	56024800 	.word	0x56024800
34184440:	2540      	movs	r5, #64	@ 0x40
34184442:	49cf      	ldr	r1, [pc, #828]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184444:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184448:	e4ab      	b.n	34183da2 <HAL_RCCEx_PeriphCLKConfig+0xace>
3418444a:	2540      	movs	r5, #64	@ 0x40
3418444c:	49cc      	ldr	r1, [pc, #816]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418444e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184452:	e532      	b.n	34183eba <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184454:	2540      	movs	r5, #64	@ 0x40
34184456:	49ca      	ldr	r1, [pc, #808]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184458:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418445c:	e4e7      	b.n	34183e2e <HAL_RCCEx_PeriphCLKConfig+0xb5a>
3418445e:	2540      	movs	r5, #64	@ 0x40
34184460:	49c7      	ldr	r1, [pc, #796]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184462:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184466:	e56e      	b.n	34183f46 <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184468:	2540      	movs	r5, #64	@ 0x40
3418446a:	49c5      	ldr	r1, [pc, #788]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418446c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184470:	e4ba      	b.n	34183de8 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34184472:	2540      	movs	r5, #64	@ 0x40
34184474:	49c2      	ldr	r1, [pc, #776]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184476:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418447a:	e541      	b.n	34183f00 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
3418447c:	2540      	movs	r5, #64	@ 0x40
3418447e:	49c0      	ldr	r1, [pc, #768]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184480:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184484:	e4f6      	b.n	34183e74 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184486:	2540      	movs	r5, #64	@ 0x40
34184488:	49bd      	ldr	r1, [pc, #756]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418448a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418448e:	e57d      	b.n	34183f8c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184490:	2540      	movs	r5, #64	@ 0x40
34184492:	49bb      	ldr	r1, [pc, #748]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184494:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184498:	e59b      	b.n	34183fd2 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
3418449a:	2540      	movs	r5, #64	@ 0x40
3418449c:	49b8      	ldr	r1, [pc, #736]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418449e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341844a2:	e5b9      	b.n	34184018 <HAL_RCCEx_PeriphCLKConfig+0xd44>
341844a4:	4db6      	ldr	r5, [pc, #728]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341844a6:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
341844aa:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
341844ae:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
341844b2:	4308      	orrs	r0, r1
341844b4:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
341844b8:	f7fe bf28 	b.w	3418330c <HAL_RCCEx_PeriphCLKConfig+0x38>
341844bc:	f44f 7780 	mov.w	r7, #256	@ 0x100
341844c0:	4daf      	ldr	r5, [pc, #700]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341844c2:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341844c4:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341844c8:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341844ca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844ce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844d2:	3e01      	subs	r6, #1
341844d4:	4301      	orrs	r1, r0
341844d6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844da:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341844de:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844e2:	e481      	b.n	34183de8 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341844e4:	f44f 7780 	mov.w	r7, #256	@ 0x100
341844e8:	4da5      	ldr	r5, [pc, #660]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341844ea:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341844ec:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341844f0:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341844f2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844f6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844fa:	3e01      	subs	r6, #1
341844fc:	4301      	orrs	r1, r0
341844fe:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184502:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184506:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418450a:	e4f9      	b.n	34183f00 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
3418450c:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184510:	4e9b      	ldr	r6, [pc, #620]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184512:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184514:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184518:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418451a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418451e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184522:	3f01      	subs	r7, #1
34184524:	4305      	orrs	r5, r0
34184526:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418452a:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418452e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184532:	f7ff b9fe 	b.w	34183932 <HAL_RCCEx_PeriphCLKConfig+0x65e>
34184536:	2740      	movs	r7, #64	@ 0x40
34184538:	4d91      	ldr	r5, [pc, #580]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418453a:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
3418453c:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
34184540:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184542:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34184546:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
3418454a:	3e01      	subs	r6, #1
3418454c:	4303      	orrs	r3, r0
3418454e:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34184552:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
34184556:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418455a:	f7ff bb07 	b.w	34183b6c <HAL_RCCEx_PeriphCLKConfig+0x898>
3418455e:	2780      	movs	r7, #128	@ 0x80
34184560:	4d87      	ldr	r5, [pc, #540]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184562:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184564:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184568:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418456a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418456e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184572:	3e01      	subs	r6, #1
34184574:	4301      	orrs	r1, r0
34184576:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418457a:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
3418457e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184582:	f7ff bb51 	b.w	34183c28 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184586:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418458a:	4d7d      	ldr	r5, [pc, #500]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418458c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418458e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184592:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184594:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184598:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418459c:	3e01      	subs	r6, #1
3418459e:	4301      	orrs	r1, r0
341845a0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845a4:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341845a8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341845ac:	f7ff bb82 	b.w	34183cb4 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
341845b0:	f04f 0c08 	mov.w	ip, #8
341845b4:	4e72      	ldr	r6, [pc, #456]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341845b6:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341845b8:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341845bc:	6a20      	ldr	r0, [r4, #32]
341845be:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341845c2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341845c6:	3f01      	subs	r7, #1
341845c8:	4305      	orrs	r5, r0
341845ca:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341845ce:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341845d2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341845d6:	f7fe bf77 	b.w	341834c8 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
341845da:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341845de:	4e68      	ldr	r6, [pc, #416]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341845e0:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341845e2:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341845e6:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341845e8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341845ec:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341845f0:	3f01      	subs	r7, #1
341845f2:	4305      	orrs	r5, r0
341845f4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341845f8:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341845fc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184600:	f7ff b917 	b.w	34183832 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184604:	f04f 0c04 	mov.w	ip, #4
34184608:	4e5d      	ldr	r6, [pc, #372]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418460a:	69e7      	ldr	r7, [r4, #28]
3418460c:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184610:	69a0      	ldr	r0, [r4, #24]
34184612:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184616:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418461a:	3f01      	subs	r7, #1
3418461c:	4305      	orrs	r5, r0
3418461e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184622:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184626:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418462a:	f7fe beb4 	b.w	34183396 <HAL_RCCEx_PeriphCLKConfig+0xc2>
3418462e:	f04f 0c04 	mov.w	ip, #4
34184632:	4e53      	ldr	r6, [pc, #332]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184634:	69e7      	ldr	r7, [r4, #28]
34184636:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
3418463a:	69a0      	ldr	r0, [r4, #24]
3418463c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184640:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184644:	3f01      	subs	r7, #1
34184646:	4305      	orrs	r5, r0
34184648:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418464c:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184650:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184654:	f7fe bec0 	b.w	341833d8 <HAL_RCCEx_PeriphCLKConfig+0x104>
34184658:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418465c:	4d48      	ldr	r5, [pc, #288]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418465e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184660:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184664:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184666:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418466a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418466e:	3e01      	subs	r6, #1
34184670:	4301      	orrs	r1, r0
34184672:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184676:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418467a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418467e:	e4a8      	b.n	34183fd2 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34184680:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184684:	4e3e      	ldr	r6, [pc, #248]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184686:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184688:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418468c:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418468e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184692:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184696:	3f01      	subs	r7, #1
34184698:	4305      	orrs	r5, r0
3418469a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418469e:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341846a2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341846a6:	f7ff b8a3 	b.w	341837f0 <HAL_RCCEx_PeriphCLKConfig+0x51c>
341846aa:	f04f 0c08 	mov.w	ip, #8
341846ae:	4e34      	ldr	r6, [pc, #208]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341846b0:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341846b2:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341846b6:	6a20      	ldr	r0, [r4, #32]
341846b8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341846bc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341846c0:	3f01      	subs	r7, #1
341846c2:	4305      	orrs	r5, r0
341846c4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341846c8:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341846cc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341846d0:	f7fe bed9 	b.w	34183486 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
341846d4:	f04f 0c04 	mov.w	ip, #4
341846d8:	4e29      	ldr	r6, [pc, #164]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341846da:	69e7      	ldr	r7, [r4, #28]
341846dc:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341846e0:	69a0      	ldr	r0, [r4, #24]
341846e2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341846e6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341846ea:	3f01      	subs	r7, #1
341846ec:	4305      	orrs	r5, r0
341846ee:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341846f2:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341846f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341846fa:	f7fe be8e 	b.w	3418341a <HAL_RCCEx_PeriphCLKConfig+0x146>
341846fe:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
34184702:	4e1f      	ldr	r6, [pc, #124]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184704:	6e67      	ldr	r7, [r4, #100]	@ 0x64
34184706:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
3418470a:	6e20      	ldr	r0, [r4, #96]	@ 0x60
3418470c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184710:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184714:	3f01      	subs	r7, #1
34184716:	4301      	orrs	r1, r0
34184718:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418471c:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
34184720:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184724:	f7fe bf51 	b.w	341835ca <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34184728:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
3418472c:	4e14      	ldr	r6, [pc, #80]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418472e:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
34184732:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
34184736:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
3418473a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418473e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184742:	3f01      	subs	r7, #1
34184744:	4301      	orrs	r1, r0
34184746:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418474a:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
3418474e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184752:	f7fe bf23 	b.w	3418359c <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34184756:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
3418475a:	4d09      	ldr	r5, [pc, #36]	@ (34184780 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418475c:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
3418475e:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
34184762:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34184764:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184768:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418476c:	3f01      	subs	r7, #1
3418476e:	4301      	orrs	r1, r0
34184770:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184774:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
34184778:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418477c:	f7fe bf82 	b.w	34183684 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34184780:	56028000 	.word	0x56028000
34184784:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184788:	4edc      	ldr	r6, [pc, #880]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418478a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418478c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184790:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184792:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184796:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418479a:	3f01      	subs	r7, #1
3418479c:	4305      	orrs	r5, r0
3418479e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847a2:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341847a6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847aa:	f7ff b862 	b.w	34183872 <HAL_RCCEx_PeriphCLKConfig+0x59e>
341847ae:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341847b2:	4ed2      	ldr	r6, [pc, #840]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341847b4:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341847b6:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341847ba:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341847bc:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847c0:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847c4:	3f01      	subs	r7, #1
341847c6:	4305      	orrs	r5, r0
341847c8:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847cc:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341847d0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847d4:	f7fe bf88 	b.w	341836e8 <HAL_RCCEx_PeriphCLKConfig+0x414>
341847d8:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341847dc:	4ec7      	ldr	r6, [pc, #796]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341847de:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341847e0:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341847e4:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341847e6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847ea:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847ee:	3f01      	subs	r7, #1
341847f0:	4305      	orrs	r5, r0
341847f2:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847f6:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341847fa:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847fe:	f7fe bfb5 	b.w	3418376c <HAL_RCCEx_PeriphCLKConfig+0x498>
34184802:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184806:	4ebd      	ldr	r6, [pc, #756]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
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
34184828:	f7ff b863 	b.w	341838f2 <HAL_RCCEx_PeriphCLKConfig+0x61e>
3418482c:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
34184830:	4eb2      	ldr	r6, [pc, #712]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184832:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
34184836:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
3418483a:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
3418483e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184842:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184846:	3f01      	subs	r7, #1
34184848:	4301      	orrs	r1, r0
3418484a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418484e:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
34184852:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184856:	f7ff b900 	b.w	34183a5a <HAL_RCCEx_PeriphCLKConfig+0x786>
3418485a:	2740      	movs	r7, #64	@ 0x40
3418485c:	4da7      	ldr	r5, [pc, #668]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418485e:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34184860:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
34184864:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184866:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418486a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418486e:	3e01      	subs	r6, #1
34184870:	4301      	orrs	r1, r0
34184872:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184876:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
3418487a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418487e:	f7ff b955 	b.w	34183b2c <HAL_RCCEx_PeriphCLKConfig+0x858>
34184882:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184886:	4e9d      	ldr	r6, [pc, #628]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184888:	6d67      	ldr	r7, [r4, #84]	@ 0x54
3418488a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418488e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184890:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184894:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184898:	3f01      	subs	r7, #1
3418489a:	4305      	orrs	r5, r0
3418489c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341848a0:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341848a4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848a8:	f7fe bf81 	b.w	341837ae <HAL_RCCEx_PeriphCLKConfig+0x4da>
341848ac:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341848b0:	4e92      	ldr	r6, [pc, #584]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341848b2:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341848b4:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
341848b8:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341848ba:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848be:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848c2:	3f01      	subs	r7, #1
341848c4:	4301      	orrs	r1, r0
341848c6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341848ca:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
341848ce:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848d2:	f7fe be34 	b.w	3418353e <HAL_RCCEx_PeriphCLKConfig+0x26a>
341848d6:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341848da:	4e88      	ldr	r6, [pc, #544]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341848dc:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341848de:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341848e2:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341848e4:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341848e8:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341848ec:	3f01      	subs	r7, #1
341848ee:	4305      	orrs	r5, r0
341848f0:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341848f4:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341848f8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848fc:	f7fe bfd9 	b.w	341838b2 <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184900:	f04f 0c04 	mov.w	ip, #4
34184904:	4e7d      	ldr	r6, [pc, #500]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184906:	69e7      	ldr	r7, [r4, #28]
34184908:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
3418490c:	69a0      	ldr	r0, [r4, #24]
3418490e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184912:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184916:	3f01      	subs	r7, #1
34184918:	4301      	orrs	r1, r0
3418491a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418491e:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
34184922:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184926:	f7fe bd96 	b.w	34183456 <HAL_RCCEx_PeriphCLKConfig+0x182>
3418492a:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
3418492e:	4e73      	ldr	r6, [pc, #460]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184930:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34184934:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
34184938:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
3418493c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184940:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184944:	3f01      	subs	r7, #1
34184946:	4301      	orrs	r1, r0
34184948:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418494c:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
34184950:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184954:	f7fe beb0 	b.w	341836b8 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34184958:	f04f 0c40 	mov.w	ip, #64	@ 0x40
3418495c:	4e67      	ldr	r6, [pc, #412]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418495e:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184960:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184964:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184966:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418496a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418496e:	3f01      	subs	r7, #1
34184970:	4301      	orrs	r1, r0
34184972:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184976:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
3418497a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418497e:	f7fe bdc1 	b.w	34183504 <HAL_RCCEx_PeriphCLKConfig+0x230>
34184982:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184986:	4e5d      	ldr	r6, [pc, #372]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184988:	6d67      	ldr	r7, [r4, #84]	@ 0x54
3418498a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418498e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184990:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184994:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184998:	3f01      	subs	r7, #1
3418499a:	4305      	orrs	r5, r0
3418499c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341849a0:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341849a4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849a8:	f7fe bebf 	b.w	3418372a <HAL_RCCEx_PeriphCLKConfig+0x456>
341849ac:	f44f 7780 	mov.w	r7, #256	@ 0x100
341849b0:	4d52      	ldr	r5, [pc, #328]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341849b2:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341849b4:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341849b8:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341849ba:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849be:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849c2:	3e01      	subs	r6, #1
341849c4:	4301      	orrs	r1, r0
341849c6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341849ca:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341849ce:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341849d2:	f7ff badb 	b.w	34183f8c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
341849d6:	f44f 7780 	mov.w	r7, #256	@ 0x100
341849da:	4d48      	ldr	r5, [pc, #288]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341849dc:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341849de:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341849e2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341849e4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849e8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849ec:	3e01      	subs	r6, #1
341849ee:	4301      	orrs	r1, r0
341849f0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341849f4:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341849f8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341849fc:	f7ff ba3a 	b.w	34183e74 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184a00:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184a04:	4d3d      	ldr	r5, [pc, #244]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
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
34184a26:	f7ff baf7 	b.w	34184018 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184a2a:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184a2e:	4d33      	ldr	r5, [pc, #204]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a30:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184a32:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184a36:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a38:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a3c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a40:	3e01      	subs	r6, #1
34184a42:	4301      	orrs	r1, r0
34184a44:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a48:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184a4c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a50:	f7ff bb4e 	b.w	341840f0 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
34184a54:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184a58:	4d28      	ldr	r5, [pc, #160]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a5a:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184a5c:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184a60:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a62:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a66:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a6a:	3e01      	subs	r6, #1
34184a6c:	4301      	orrs	r1, r0
34184a6e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a72:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184a76:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a7a:	f7ff bb67 	b.w	3418414c <HAL_RCCEx_PeriphCLKConfig+0xe78>
34184a7e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184a82:	4d1e      	ldr	r5, [pc, #120]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184a84:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184a86:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184a8a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184a8c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a90:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a94:	3e01      	subs	r6, #1
34184a96:	4301      	orrs	r1, r0
34184a98:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a9c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184aa0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184aa4:	f7ff b8e3 	b.w	34183c6e <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184aa8:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184aac:	4e13      	ldr	r6, [pc, #76]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184aae:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184ab0:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184ab4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184ab6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184aba:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184abe:	3f01      	subs	r7, #1
34184ac0:	4301      	orrs	r1, r0
34184ac2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184ac6:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184aca:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ace:	f7fe bfdc 	b.w	34183a8a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184ad2:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184ad6:	4e09      	ldr	r6, [pc, #36]	@ (34184afc <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184ad8:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184ada:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184ade:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184ae0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184ae4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184ae8:	3f01      	subs	r7, #1
34184aea:	4305      	orrs	r5, r0
34184aec:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184af0:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184af4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184af8:	f7fe bf77 	b.w	341839ea <HAL_RCCEx_PeriphCLKConfig+0x716>
34184afc:	56028000 	.word	0x56028000
34184b00:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184b04:	4eda      	ldr	r6, [pc, #872]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184b06:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34184b0a:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
34184b0e:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34184b12:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b16:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b1a:	3f01      	subs	r7, #1
34184b1c:	4301      	orrs	r1, r0
34184b1e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184b22:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
34184b26:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b2a:	f7fe bfc3 	b.w	34183ab4 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34184b2e:	2780      	movs	r7, #128	@ 0x80
34184b30:	4dcf      	ldr	r5, [pc, #828]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184b32:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184b34:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184b38:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184b3a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b3e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b42:	3e01      	subs	r6, #1
34184b44:	4301      	orrs	r1, r0
34184b46:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b4a:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184b4e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184b52:	f7ff b823 	b.w	34183b9c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184b56:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184b5a:	4dc5      	ldr	r5, [pc, #788]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184b5c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184b5e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184b62:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184b64:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b68:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b6c:	3e01      	subs	r6, #1
34184b6e:	4301      	orrs	r1, r0
34184b70:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b74:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184b78:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184b7c:	f7ff b9e3 	b.w	34183f46 <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184b80:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184b84:	4dba      	ldr	r5, [pc, #744]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184b86:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184b88:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184b8c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184b8e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b92:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b96:	3e01      	subs	r6, #1
34184b98:	4301      	orrs	r1, r0
34184b9a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b9e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184ba2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ba6:	f7ff b942 	b.w	34183e2e <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184baa:	f44f 7c80 	mov.w	ip, #256	@ 0x100
34184bae:	4eb0      	ldr	r6, [pc, #704]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184bb0:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
34184bb2:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
34184bb6:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184bb8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bbc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bc0:	3f01      	subs	r7, #1
34184bc2:	4301      	orrs	r1, r0
34184bc4:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184bc8:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
34184bcc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184bd0:	f7fe bf2c 	b.w	34183a2c <HAL_RCCEx_PeriphCLKConfig+0x758>
34184bd4:	2780      	movs	r7, #128	@ 0x80
34184bd6:	4da6      	ldr	r5, [pc, #664]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184bd8:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184bda:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184bde:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184be0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184be4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184be8:	3e01      	subs	r6, #1
34184bea:	4301      	orrs	r1, r0
34184bec:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184bf0:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184bf4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184bf8:	f7fe bff3 	b.w	34183be2 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184bfc:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184c00:	4d9b      	ldr	r5, [pc, #620]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184c02:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184c04:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184c08:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184c0a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c0e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c12:	3e01      	subs	r6, #1
34184c14:	4301      	orrs	r1, r0
34184c16:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c1a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184c1e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c22:	f7ff b8be 	b.w	34183da2 <HAL_RCCEx_PeriphCLKConfig+0xace>
34184c26:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184c2a:	4d91      	ldr	r5, [pc, #580]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184c2c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184c2e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184c32:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184c34:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c38:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c3c:	3e01      	subs	r6, #1
34184c3e:	4301      	orrs	r1, r0
34184c40:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c44:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184c48:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c4c:	f7ff b935 	b.w	34183eba <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184c50:	2780      	movs	r7, #128	@ 0x80
34184c52:	4d87      	ldr	r5, [pc, #540]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184c54:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184c56:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184c5a:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184c5c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c60:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c64:	3e01      	subs	r6, #1
34184c66:	4301      	orrs	r1, r0
34184c68:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c6c:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184c70:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c74:	f7ff b872 	b.w	34183d5c <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184c78:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184c7c:	4e7c      	ldr	r6, [pc, #496]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184c7e:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184c80:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
34184c84:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184c86:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c8a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c8e:	3f01      	subs	r7, #1
34184c90:	4305      	orrs	r5, r0
34184c92:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c96:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
34184c9a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c9e:	f7fe bf21 	b.w	34183ae4 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184ca2:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ca6:	4d72      	ldr	r5, [pc, #456]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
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
34184cc8:	f7ff b848 	b.w	34183d5c <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184ccc:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184cd0:	4d67      	ldr	r5, [pc, #412]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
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
34184cf2:	f7ff b856 	b.w	34183da2 <HAL_RCCEx_PeriphCLKConfig+0xace>
34184cf6:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184cfa:	4d5d      	ldr	r5, [pc, #372]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184cfc:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184cfe:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184d02:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184d04:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d08:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d0c:	3e01      	subs	r6, #1
34184d0e:	4301      	orrs	r1, r0
34184d10:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d14:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184d18:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d1c:	f7ff b887 	b.w	34183e2e <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184d20:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184d24:	4d52      	ldr	r5, [pc, #328]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184d26:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184d28:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184d2c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184d2e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d32:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d36:	3e01      	subs	r6, #1
34184d38:	4301      	orrs	r1, r0
34184d3a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d3e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184d42:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d46:	f7ff b8b8 	b.w	34183eba <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184d4a:	2780      	movs	r7, #128	@ 0x80
34184d4c:	4d48      	ldr	r5, [pc, #288]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184d4e:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184d50:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184d54:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184d56:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d5a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d5e:	3e01      	subs	r6, #1
34184d60:	4301      	orrs	r1, r0
34184d62:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d66:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184d6a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d6e:	f7fe bedd 	b.w	34183b2c <HAL_RCCEx_PeriphCLKConfig+0x858>
34184d72:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184d76:	4e3e      	ldr	r6, [pc, #248]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184d78:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184d7a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184d7e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184d80:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184d84:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184d88:	3f01      	subs	r7, #1
34184d8a:	4305      	orrs	r5, r0
34184d8c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184d90:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184d94:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184d98:	f7fe bd09 	b.w	341837ae <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184d9c:	f04f 0c08 	mov.w	ip, #8
34184da0:	4e33      	ldr	r6, [pc, #204]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184da2:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184da4:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
34184da8:	6a20      	ldr	r0, [r4, #32]
34184daa:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184dae:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184db2:	3f01      	subs	r7, #1
34184db4:	4301      	orrs	r1, r0
34184db6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184dba:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
34184dbe:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184dc2:	f7fe bb48 	b.w	34183456 <HAL_RCCEx_PeriphCLKConfig+0x182>
34184dc6:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184dca:	4e29      	ldr	r6, [pc, #164]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184dcc:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184dce:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184dd2:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184dd4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184dd8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ddc:	3f01      	subs	r7, #1
34184dde:	4301      	orrs	r1, r0
34184de0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184de4:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184de8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184dec:	f7fe bba7 	b.w	3418353e <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184df0:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184df4:	4d1e      	ldr	r5, [pc, #120]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184df6:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184df8:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184dfc:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184dfe:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e02:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e06:	3e01      	subs	r6, #1
34184e08:	4301      	orrs	r1, r0
34184e0a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e0e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184e12:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e16:	f7ff b8b9 	b.w	34183f8c <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184e1a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184e1e:	4d14      	ldr	r5, [pc, #80]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e20:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184e22:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184e26:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184e28:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e2c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e30:	3e01      	subs	r6, #1
34184e32:	4301      	orrs	r1, r0
34184e34:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e38:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184e3c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e40:	f7ff b8c7 	b.w	34183fd2 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34184e44:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184e48:	4e09      	ldr	r6, [pc, #36]	@ (34184e70 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e4a:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184e4c:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184e50:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184e52:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e56:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e5a:	3f01      	subs	r7, #1
34184e5c:	4301      	orrs	r1, r0
34184e5e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184e62:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184e66:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184e6a:	f7fe bb4b 	b.w	34183504 <HAL_RCCEx_PeriphCLKConfig+0x230>
34184e6e:	bf00      	nop
34184e70:	56028000 	.word	0x56028000
34184e74:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184e78:	4eda      	ldr	r6, [pc, #872]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184e7a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184e7c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184e80:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184e82:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184e86:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184e8a:	3f01      	subs	r7, #1
34184e8c:	4305      	orrs	r5, r0
34184e8e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184e92:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184e96:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184e9a:	f7fe bc46 	b.w	3418372a <HAL_RCCEx_PeriphCLKConfig+0x456>
34184e9e:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184ea2:	4ed0      	ldr	r6, [pc, #832]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ea4:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184ea6:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
34184eaa:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184eac:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184eb0:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184eb4:	3f01      	subs	r7, #1
34184eb6:	4305      	orrs	r5, r0
34184eb8:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184ebc:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
34184ec0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ec4:	f7fe be0e 	b.w	34183ae4 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184ec8:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ecc:	4dc5      	ldr	r5, [pc, #788]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ece:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184ed0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184ed4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184ed6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184eda:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ede:	3e01      	subs	r6, #1
34184ee0:	4301      	orrs	r1, r0
34184ee2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184ee6:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184eea:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184eee:	f7fe be78 	b.w	34183be2 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184ef2:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184ef6:	4dbb      	ldr	r5, [pc, #748]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ef8:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184efa:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184efe:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184f00:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f04:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f08:	3e01      	subs	r6, #1
34184f0a:	4301      	orrs	r1, r0
34184f0c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f10:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184f14:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f18:	f7ff b815 	b.w	34183f46 <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184f1c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184f20:	4db0      	ldr	r5, [pc, #704]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184f22:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184f24:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184f28:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184f2a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f2e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f32:	3e01      	subs	r6, #1
34184f34:	4301      	orrs	r1, r0
34184f36:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f3a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184f3e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f42:	f7fe bf51 	b.w	34183de8 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34184f46:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
34184f4a:	4ea6      	ldr	r6, [pc, #664]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184f4c:	6f67      	ldr	r7, [r4, #116]	@ 0x74
34184f4e:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
34184f52:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184f54:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f58:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f5c:	3f01      	subs	r7, #1
34184f5e:	4301      	orrs	r1, r0
34184f60:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184f64:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
34184f68:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184f6c:	f7fe bd5e 	b.w	34183a2c <HAL_RCCEx_PeriphCLKConfig+0x758>
34184f70:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184f74:	4d9b      	ldr	r5, [pc, #620]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184f76:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184f78:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184f7c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184f7e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f82:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f86:	3e01      	subs	r6, #1
34184f88:	4301      	orrs	r1, r0
34184f8a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f8e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184f92:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f96:	f7fe be01 	b.w	34183b9c <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184f9a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184f9e:	4d91      	ldr	r5, [pc, #580]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184fa0:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184fa2:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184fa6:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184fa8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fac:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184fb0:	3e01      	subs	r6, #1
34184fb2:	4301      	orrs	r1, r0
34184fb4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fb8:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184fbc:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fc0:	f7ff b82a 	b.w	34184018 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184fc4:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184fc8:	4d86      	ldr	r5, [pc, #536]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184fca:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184fcc:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184fd0:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184fd2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fd6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184fda:	3e01      	subs	r6, #1
34184fdc:	4301      	orrs	r1, r0
34184fde:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fe2:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184fe6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fea:	f7fe be40 	b.w	34183c6e <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184fee:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184ff2:	4e7c      	ldr	r6, [pc, #496]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ff4:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184ff6:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184ffa:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184ffc:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185000:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185004:	3f01      	subs	r7, #1
34185006:	4305      	orrs	r5, r0
34185008:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418500c:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34185010:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185014:	f7fe bb68 	b.w	341836e8 <HAL_RCCEx_PeriphCLKConfig+0x414>
34185018:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418501c:	4e71      	ldr	r6, [pc, #452]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418501e:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185020:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34185024:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185026:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418502a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418502e:	3f01      	subs	r7, #1
34185030:	4305      	orrs	r5, r0
34185032:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185036:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418503a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418503e:	f7fe bb95 	b.w	3418376c <HAL_RCCEx_PeriphCLKConfig+0x498>
34185042:	f04f 0c10 	mov.w	ip, #16
34185046:	4e67      	ldr	r6, [pc, #412]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185048:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
3418504a:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
3418504e:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34185050:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185054:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185058:	3f01      	subs	r7, #1
3418505a:	4305      	orrs	r5, r0
3418505c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185060:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34185064:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185068:	f7fe ba0d 	b.w	34183486 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
3418506c:	f04f 0c08 	mov.w	ip, #8
34185070:	4e5c      	ldr	r6, [pc, #368]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185072:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185074:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34185078:	6a20      	ldr	r0, [r4, #32]
3418507a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418507e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185082:	3f01      	subs	r7, #1
34185084:	4305      	orrs	r5, r0
34185086:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418508a:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418508e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185092:	f7fe b9c2 	b.w	3418341a <HAL_RCCEx_PeriphCLKConfig+0x146>
34185096:	f04f 0c08 	mov.w	ip, #8
3418509a:	4e52      	ldr	r6, [pc, #328]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418509c:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418509e:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341850a2:	6a20      	ldr	r0, [r4, #32]
341850a4:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341850a8:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341850ac:	3f01      	subs	r7, #1
341850ae:	4305      	orrs	r5, r0
341850b0:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341850b4:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341850b8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341850bc:	f7fe b96b 	b.w	34183396 <HAL_RCCEx_PeriphCLKConfig+0xc2>
341850c0:	f04f 0c08 	mov.w	ip, #8
341850c4:	4e47      	ldr	r6, [pc, #284]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341850c6:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341850c8:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341850cc:	6a20      	ldr	r0, [r4, #32]
341850ce:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341850d2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341850d6:	3f01      	subs	r7, #1
341850d8:	4305      	orrs	r5, r0
341850da:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341850de:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341850e2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341850e6:	f7fe b977 	b.w	341833d8 <HAL_RCCEx_PeriphCLKConfig+0x104>
341850ea:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341850ee:	4e3d      	ldr	r6, [pc, #244]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341850f0:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341850f2:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341850f6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341850f8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341850fc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185100:	3f01      	subs	r7, #1
34185102:	4305      	orrs	r5, r0
34185104:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185108:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418510c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185110:	f7fe bb6e 	b.w	341837f0 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34185114:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34185118:	4e32      	ldr	r6, [pc, #200]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418511a:	6c67      	ldr	r7, [r4, #68]	@ 0x44
3418511c:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34185120:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34185122:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185126:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418512a:	3f01      	subs	r7, #1
3418512c:	4301      	orrs	r1, r0
3418512e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34185132:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34185136:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418513a:	f7fe bca6 	b.w	34183a8a <HAL_RCCEx_PeriphCLKConfig+0x7b6>
3418513e:	2780      	movs	r7, #128	@ 0x80
34185140:	4d28      	ldr	r5, [pc, #160]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185142:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34185144:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
34185148:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418514a:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
3418514e:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34185152:	3e01      	subs	r6, #1
34185154:	4303      	orrs	r3, r0
34185156:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
3418515a:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
3418515e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185162:	f7fe bd03 	b.w	34183b6c <HAL_RCCEx_PeriphCLKConfig+0x898>
34185166:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418516a:	4d1e      	ldr	r5, [pc, #120]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418516c:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418516e:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185172:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185174:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185178:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418517c:	3e01      	subs	r6, #1
3418517e:	4301      	orrs	r1, r0
34185180:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185184:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185188:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418518c:	f7fe be72 	b.w	34183e74 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34185190:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185194:	4d13      	ldr	r5, [pc, #76]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185196:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185198:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418519c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418519e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341851a2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341851a6:	3e01      	subs	r6, #1
341851a8:	4301      	orrs	r1, r0
341851aa:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341851ae:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341851b2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341851b6:	f7fe bea3 	b.w	34183f00 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
341851ba:	f04f 0c10 	mov.w	ip, #16
341851be:	4e09      	ldr	r6, [pc, #36]	@ (341851e4 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341851c0:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
341851c2:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
341851c6:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
341851c8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341851cc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341851d0:	3f01      	subs	r7, #1
341851d2:	4305      	orrs	r5, r0
341851d4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341851d8:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
341851dc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341851e0:	f7fe b972 	b.w	341834c8 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
341851e4:	56028000 	.word	0x56028000
341851e8:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341851ec:	4e2b      	ldr	r6, [pc, #172]	@ (3418529c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341851ee:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341851f0:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341851f4:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341851f6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341851fa:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341851fe:	3f01      	subs	r7, #1
34185200:	4305      	orrs	r5, r0
34185202:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185206:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418520a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418520e:	f7fe bb10 	b.w	34183832 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34185212:	f44f 7780 	mov.w	r7, #256	@ 0x100
34185216:	4d21      	ldr	r5, [pc, #132]	@ (3418529c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34185218:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418521a:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418521e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34185220:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185224:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185228:	3e01      	subs	r6, #1
3418522a:	4301      	orrs	r1, r0
3418522c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185230:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34185234:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185238:	f7fe bcf6 	b.w	34183c28 <HAL_RCCEx_PeriphCLKConfig+0x954>
3418523c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185240:	4d16      	ldr	r5, [pc, #88]	@ (3418529c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34185242:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185244:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185248:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418524a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418524e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185252:	3e01      	subs	r6, #1
34185254:	4301      	orrs	r1, r0
34185256:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418525a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418525e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185262:	f7fe bd27 	b.w	34183cb4 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34185266:	f7fc fd33 	bl	34181cd0 <HAL_GetTick>
3418526a:	4605      	mov	r5, r0
3418526c:	4e0b      	ldr	r6, [pc, #44]	@ (3418529c <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
3418526e:	6873      	ldr	r3, [r6, #4]
34185270:	0798      	lsls	r0, r3, #30
34185272:	d505      	bpl.n	34185280 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
34185274:	e9d4 3200 	ldrd	r3, r2, [r4]
34185278:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
3418527c:	f7fe b840 	b.w	34183300 <HAL_RCCEx_PeriphCLKConfig+0x2c>
34185280:	f7fc fd26 	bl	34181cd0 <HAL_GetTick>
34185284:	f241 3388 	movw	r3, #5000	@ 0x1388
34185288:	1b40      	subs	r0, r0, r5
3418528a:	4298      	cmp	r0, r3
3418528c:	d9ef      	bls.n	3418526e <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
3418528e:	f04f 0801 	mov.w	r8, #1
34185292:	e9d4 3200 	ldrd	r3, r2, [r4]
34185296:	f7fe b843 	b.w	34183320 <HAL_RCCEx_PeriphCLKConfig+0x4c>
3418529a:	bf00      	nop
3418529c:	56028000 	.word	0x56028000

341852a0 <HAL_RCCEx_GetPLL1CLKFreq>:
341852a0:	4a55      	ldr	r2, [pc, #340]	@ (341853f8 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
341852a2:	6853      	ldr	r3, [r2, #4]
341852a4:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
341852a8:	d019      	beq.n	341852de <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
341852aa:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
341852ae:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
341852b2:	d02d      	beq.n	34185310 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
341852b4:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
341852b8:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
341852bc:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341852c0:	d02d      	beq.n	3418531e <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
341852c2:	d837      	bhi.n	34185334 <HAL_RCCEx_GetPLL1CLKFreq+0x94>
341852c4:	2b00      	cmp	r3, #0
341852c6:	f000 8085 	beq.w	341853d4 <HAL_RCCEx_GetPLL1CLKFreq+0x134>
341852ca:	6850      	ldr	r0, [r2, #4]
341852cc:	f010 0004 	ands.w	r0, r0, #4
341852d0:	d024      	beq.n	3418531c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341852d2:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341852d4:	059a      	lsls	r2, r3, #22
341852d6:	f140 808c 	bpl.w	341853f2 <HAL_RCCEx_GetPLL1CLKFreq+0x152>
341852da:	4948      	ldr	r1, [pc, #288]	@ (341853fc <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
341852dc:	e02e      	b.n	3418533c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341852de:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
341852e2:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341852e6:	d012      	beq.n	3418530e <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
341852e8:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
341852ec:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341852f0:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341852f4:	d00d      	beq.n	34185312 <HAL_RCCEx_GetPLL1CLKFreq+0x72>
341852f6:	d818      	bhi.n	3418532a <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
341852f8:	2900      	cmp	r1, #0
341852fa:	d061      	beq.n	341853c0 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
341852fc:	6850      	ldr	r0, [r2, #4]
341852fe:	f010 0004 	ands.w	r0, r0, #4
34185302:	d00b      	beq.n	3418531c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185304:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185306:	059b      	lsls	r3, r3, #22
34185308:	d471      	bmi.n	341853ee <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
3418530a:	483d      	ldr	r0, [pc, #244]	@ (34185400 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
3418530c:	4770      	bx	lr
3418530e:	4770      	bx	lr
34185310:	4770      	bx	lr
34185312:	6850      	ldr	r0, [r2, #4]
34185314:	f010 0010 	ands.w	r0, r0, #16
34185318:	d068      	beq.n	341853ec <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
3418531a:	483a      	ldr	r0, [pc, #232]	@ (34185404 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
3418531c:	4770      	bx	lr
3418531e:	6850      	ldr	r0, [r2, #4]
34185320:	f010 0010 	ands.w	r0, r0, #16
34185324:	d0fa      	beq.n	3418531c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185326:	4937      	ldr	r1, [pc, #220]	@ (34185404 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34185328:	e008      	b.n	3418533c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
3418532a:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
3418532e:	d15b      	bne.n	341853e8 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34185330:	4835      	ldr	r0, [pc, #212]	@ (34185408 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34185332:	4770      	bx	lr
34185334:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185338:	d156      	bne.n	341853e8 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
3418533a:	4933      	ldr	r1, [pc, #204]	@ (34185408 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
3418533c:	4b2e      	ldr	r3, [pc, #184]	@ (341853f8 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
3418533e:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34185342:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185346:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
3418534a:	4660      	mov	r0, ip
3418534c:	d0e6      	beq.n	3418531c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
3418534e:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34185352:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
34185356:	f3c2 220b 	ubfx	r2, r2, #8, #12
3418535a:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
3418535e:	ee07 0a10 	vmov	s14, r0
34185362:	ee07 2a90 	vmov	s15, r2
34185366:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
3418536a:	eddf 4a28 	vldr	s9, [pc, #160]	@ 3418540c <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
3418536e:	ee07 1a10 	vmov	s14, r1
34185372:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185376:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
3418537a:	eee5 7a24 	vfma.f32	s15, s10, s9
3418537e:	ee06 ca90 	vmov	s13, ip
34185382:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34185386:	ee67 7a27 	vmul.f32	s15, s14, s15
3418538a:	f3c2 62c2 	ubfx	r2, r2, #27, #3
3418538e:	ee06 2a10 	vmov	s12, r2
34185392:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185396:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
3418539a:	eef8 5ac6 	vcvt.f32.s32	s11, s12
3418539e:	f3c3 6302 	ubfx	r3, r3, #24, #3
341853a2:	ee87 5aa6 	vdiv.f32	s10, s15, s13
341853a6:	ee06 3a10 	vmov	s12, r3
341853aa:	ee85 7a25 	vdiv.f32	s14, s10, s11
341853ae:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341853b2:	eec7 7a06 	vdiv.f32	s15, s14, s12
341853b6:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341853ba:	ee17 0a90 	vmov	r0, s15
341853be:	4770      	bx	lr
341853c0:	6850      	ldr	r0, [r2, #4]
341853c2:	f010 0008 	ands.w	r0, r0, #8
341853c6:	d0a9      	beq.n	3418531c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341853c8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341853ca:	4811      	ldr	r0, [pc, #68]	@ (34185410 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
341853cc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341853d0:	40d8      	lsrs	r0, r3
341853d2:	4770      	bx	lr
341853d4:	6850      	ldr	r0, [r2, #4]
341853d6:	f010 0008 	ands.w	r0, r0, #8
341853da:	d09f      	beq.n	3418531c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341853dc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341853de:	490c      	ldr	r1, [pc, #48]	@ (34185410 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
341853e0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341853e4:	40d9      	lsrs	r1, r3
341853e6:	e7a9      	b.n	3418533c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341853e8:	2000      	movs	r0, #0
341853ea:	4770      	bx	lr
341853ec:	4770      	bx	lr
341853ee:	4803      	ldr	r0, [pc, #12]	@ (341853fc <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
341853f0:	4770      	bx	lr
341853f2:	4903      	ldr	r1, [pc, #12]	@ (34185400 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
341853f4:	e7a2      	b.n	3418533c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
341853f6:	bf00      	nop
341853f8:	56028000 	.word	0x56028000
341853fc:	00f42400 	.word	0x00f42400
34185400:	003d0900 	.word	0x003d0900
34185404:	02dc6c00 	.word	0x02dc6c00
34185408:	00bb8000 	.word	0x00bb8000
3418540c:	33800000 	.word	0x33800000
34185410:	03d09000 	.word	0x03d09000

34185414 <HAL_RCCEx_GetPLL2CLKFreq>:
34185414:	4a55      	ldr	r2, [pc, #340]	@ (3418556c <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34185416:	6853      	ldr	r3, [r2, #4]
34185418:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
3418541c:	d019      	beq.n	34185452 <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
3418541e:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
34185422:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34185426:	d02d      	beq.n	34185484 <HAL_RCCEx_GetPLL2CLKFreq+0x70>
34185428:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
3418542c:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185430:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185434:	d02d      	beq.n	34185492 <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
34185436:	d837      	bhi.n	341854a8 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
34185438:	2b00      	cmp	r3, #0
3418543a:	f000 8085 	beq.w	34185548 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
3418543e:	6850      	ldr	r0, [r2, #4]
34185440:	f010 0004 	ands.w	r0, r0, #4
34185444:	d024      	beq.n	34185490 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185446:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185448:	059a      	lsls	r2, r3, #22
3418544a:	f140 808c 	bpl.w	34185566 <HAL_RCCEx_GetPLL2CLKFreq+0x152>
3418544e:	4948      	ldr	r1, [pc, #288]	@ (34185570 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34185450:	e02e      	b.n	341854b0 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34185452:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
34185456:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
3418545a:	d012      	beq.n	34185482 <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
3418545c:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
34185460:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185464:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185468:	d00d      	beq.n	34185486 <HAL_RCCEx_GetPLL2CLKFreq+0x72>
3418546a:	d818      	bhi.n	3418549e <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
3418546c:	2900      	cmp	r1, #0
3418546e:	d061      	beq.n	34185534 <HAL_RCCEx_GetPLL2CLKFreq+0x120>
34185470:	6850      	ldr	r0, [r2, #4]
34185472:	f010 0004 	ands.w	r0, r0, #4
34185476:	d00b      	beq.n	34185490 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185478:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418547a:	059b      	lsls	r3, r3, #22
3418547c:	d471      	bmi.n	34185562 <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
3418547e:	483d      	ldr	r0, [pc, #244]	@ (34185574 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34185480:	4770      	bx	lr
34185482:	4770      	bx	lr
34185484:	4770      	bx	lr
34185486:	6850      	ldr	r0, [r2, #4]
34185488:	f010 0010 	ands.w	r0, r0, #16
3418548c:	d068      	beq.n	34185560 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
3418548e:	483a      	ldr	r0, [pc, #232]	@ (34185578 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34185490:	4770      	bx	lr
34185492:	6850      	ldr	r0, [r2, #4]
34185494:	f010 0010 	ands.w	r0, r0, #16
34185498:	d0fa      	beq.n	34185490 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
3418549a:	4937      	ldr	r1, [pc, #220]	@ (34185578 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
3418549c:	e008      	b.n	341854b0 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
3418549e:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341854a2:	d15b      	bne.n	3418555c <HAL_RCCEx_GetPLL2CLKFreq+0x148>
341854a4:	4835      	ldr	r0, [pc, #212]	@ (3418557c <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
341854a6:	4770      	bx	lr
341854a8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341854ac:	d156      	bne.n	3418555c <HAL_RCCEx_GetPLL2CLKFreq+0x148>
341854ae:	4933      	ldr	r1, [pc, #204]	@ (3418557c <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
341854b0:	4b2e      	ldr	r3, [pc, #184]	@ (3418556c <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
341854b2:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
341854b6:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341854ba:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341854be:	4660      	mov	r0, ip
341854c0:	d0e6      	beq.n	34185490 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341854c2:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
341854c6:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
341854ca:	f3c2 220b 	ubfx	r2, r2, #8, #12
341854ce:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341854d2:	ee07 0a10 	vmov	s14, r0
341854d6:	ee07 2a90 	vmov	s15, r2
341854da:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341854de:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185580 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
341854e2:	ee07 1a10 	vmov	s14, r1
341854e6:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341854ea:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341854ee:	eee5 7a24 	vfma.f32	s15, s10, s9
341854f2:	ee06 ca90 	vmov	s13, ip
341854f6:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
341854fa:	ee67 7a27 	vmul.f32	s15, s14, s15
341854fe:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185502:	ee06 2a10 	vmov	s12, r2
34185506:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418550a:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
3418550e:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185512:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185516:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418551a:	ee06 3a10 	vmov	s12, r3
3418551e:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185522:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185526:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418552a:	eefc 7ae7 	vcvt.u32.f32	s15, s15
3418552e:	ee17 0a90 	vmov	r0, s15
34185532:	4770      	bx	lr
34185534:	6850      	ldr	r0, [r2, #4]
34185536:	f010 0008 	ands.w	r0, r0, #8
3418553a:	d0a9      	beq.n	34185490 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
3418553c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418553e:	4811      	ldr	r0, [pc, #68]	@ (34185584 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34185540:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185544:	40d8      	lsrs	r0, r3
34185546:	4770      	bx	lr
34185548:	6850      	ldr	r0, [r2, #4]
3418554a:	f010 0008 	ands.w	r0, r0, #8
3418554e:	d09f      	beq.n	34185490 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185550:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185552:	490c      	ldr	r1, [pc, #48]	@ (34185584 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34185554:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185558:	40d9      	lsrs	r1, r3
3418555a:	e7a9      	b.n	341854b0 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
3418555c:	2000      	movs	r0, #0
3418555e:	4770      	bx	lr
34185560:	4770      	bx	lr
34185562:	4803      	ldr	r0, [pc, #12]	@ (34185570 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34185564:	4770      	bx	lr
34185566:	4903      	ldr	r1, [pc, #12]	@ (34185574 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34185568:	e7a2      	b.n	341854b0 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
3418556a:	bf00      	nop
3418556c:	56028000 	.word	0x56028000
34185570:	00f42400 	.word	0x00f42400
34185574:	003d0900 	.word	0x003d0900
34185578:	02dc6c00 	.word	0x02dc6c00
3418557c:	00bb8000 	.word	0x00bb8000
34185580:	33800000 	.word	0x33800000
34185584:	03d09000 	.word	0x03d09000

34185588 <HAL_RCCEx_GetPLL3CLKFreq>:
34185588:	4a55      	ldr	r2, [pc, #340]	@ (341856e0 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
3418558a:	6853      	ldr	r3, [r2, #4]
3418558c:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
34185590:	d019      	beq.n	341855c6 <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
34185592:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
34185596:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418559a:	d02d      	beq.n	341855f8 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
3418559c:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
341855a0:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
341855a4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341855a8:	d02d      	beq.n	34185606 <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
341855aa:	d837      	bhi.n	3418561c <HAL_RCCEx_GetPLL3CLKFreq+0x94>
341855ac:	2b00      	cmp	r3, #0
341855ae:	f000 8085 	beq.w	341856bc <HAL_RCCEx_GetPLL3CLKFreq+0x134>
341855b2:	6850      	ldr	r0, [r2, #4]
341855b4:	f010 0004 	ands.w	r0, r0, #4
341855b8:	d024      	beq.n	34185604 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341855ba:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341855bc:	059a      	lsls	r2, r3, #22
341855be:	f140 808c 	bpl.w	341856da <HAL_RCCEx_GetPLL3CLKFreq+0x152>
341855c2:	4948      	ldr	r1, [pc, #288]	@ (341856e4 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
341855c4:	e02e      	b.n	34185624 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
341855c6:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
341855ca:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341855ce:	d012      	beq.n	341855f6 <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
341855d0:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
341855d4:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341855d8:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341855dc:	d00d      	beq.n	341855fa <HAL_RCCEx_GetPLL3CLKFreq+0x72>
341855de:	d818      	bhi.n	34185612 <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
341855e0:	2900      	cmp	r1, #0
341855e2:	d061      	beq.n	341856a8 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
341855e4:	6850      	ldr	r0, [r2, #4]
341855e6:	f010 0004 	ands.w	r0, r0, #4
341855ea:	d00b      	beq.n	34185604 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341855ec:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341855ee:	059b      	lsls	r3, r3, #22
341855f0:	d471      	bmi.n	341856d6 <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
341855f2:	483d      	ldr	r0, [pc, #244]	@ (341856e8 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
341855f4:	4770      	bx	lr
341855f6:	4770      	bx	lr
341855f8:	4770      	bx	lr
341855fa:	6850      	ldr	r0, [r2, #4]
341855fc:	f010 0010 	ands.w	r0, r0, #16
34185600:	d068      	beq.n	341856d4 <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
34185602:	483a      	ldr	r0, [pc, #232]	@ (341856ec <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34185604:	4770      	bx	lr
34185606:	6850      	ldr	r0, [r2, #4]
34185608:	f010 0010 	ands.w	r0, r0, #16
3418560c:	d0fa      	beq.n	34185604 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418560e:	4937      	ldr	r1, [pc, #220]	@ (341856ec <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34185610:	e008      	b.n	34185624 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185612:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34185616:	d15b      	bne.n	341856d0 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34185618:	4835      	ldr	r0, [pc, #212]	@ (341856f0 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
3418561a:	4770      	bx	lr
3418561c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185620:	d156      	bne.n	341856d0 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34185622:	4933      	ldr	r1, [pc, #204]	@ (341856f0 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
34185624:	4b2e      	ldr	r3, [pc, #184]	@ (341856e0 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34185626:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
3418562a:	f3c2 5c05 	ubfx	ip, r2, #20, #6
3418562e:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185632:	4660      	mov	r0, ip
34185634:	d0e6      	beq.n	34185604 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185636:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
3418563a:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
3418563e:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185642:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34185646:	ee07 0a10 	vmov	s14, r0
3418564a:	ee07 2a90 	vmov	s15, r2
3418564e:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185652:	eddf 4a28 	vldr	s9, [pc, #160]	@ 341856f4 <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
34185656:	ee07 1a10 	vmov	s14, r1
3418565a:	eef8 7ae7 	vcvt.f32.s32	s15, s15
3418565e:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185662:	eee5 7a24 	vfma.f32	s15, s10, s9
34185666:	ee06 ca90 	vmov	s13, ip
3418566a:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
3418566e:	ee67 7a27 	vmul.f32	s15, s14, s15
34185672:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185676:	ee06 2a10 	vmov	s12, r2
3418567a:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418567e:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
34185682:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185686:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418568a:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418568e:	ee06 3a10 	vmov	s12, r3
34185692:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185696:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418569a:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418569e:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341856a2:	ee17 0a90 	vmov	r0, s15
341856a6:	4770      	bx	lr
341856a8:	6850      	ldr	r0, [r2, #4]
341856aa:	f010 0008 	ands.w	r0, r0, #8
341856ae:	d0a9      	beq.n	34185604 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341856b0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341856b2:	4811      	ldr	r0, [pc, #68]	@ (341856f8 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
341856b4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341856b8:	40d8      	lsrs	r0, r3
341856ba:	4770      	bx	lr
341856bc:	6850      	ldr	r0, [r2, #4]
341856be:	f010 0008 	ands.w	r0, r0, #8
341856c2:	d09f      	beq.n	34185604 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
341856c4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341856c6:	490c      	ldr	r1, [pc, #48]	@ (341856f8 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
341856c8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341856cc:	40d9      	lsrs	r1, r3
341856ce:	e7a9      	b.n	34185624 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
341856d0:	2000      	movs	r0, #0
341856d2:	4770      	bx	lr
341856d4:	4770      	bx	lr
341856d6:	4803      	ldr	r0, [pc, #12]	@ (341856e4 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
341856d8:	4770      	bx	lr
341856da:	4903      	ldr	r1, [pc, #12]	@ (341856e8 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
341856dc:	e7a2      	b.n	34185624 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
341856de:	bf00      	nop
341856e0:	56028000 	.word	0x56028000
341856e4:	00f42400 	.word	0x00f42400
341856e8:	003d0900 	.word	0x003d0900
341856ec:	02dc6c00 	.word	0x02dc6c00
341856f0:	00bb8000 	.word	0x00bb8000
341856f4:	33800000 	.word	0x33800000
341856f8:	03d09000 	.word	0x03d09000

341856fc <HAL_RCCEx_GetPLL4CLKFreq>:
341856fc:	4a55      	ldr	r2, [pc, #340]	@ (34185854 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
341856fe:	6853      	ldr	r3, [r2, #4]
34185700:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34185704:	d019      	beq.n	3418573a <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
34185706:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
3418570a:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418570e:	d02d      	beq.n	3418576c <HAL_RCCEx_GetPLL4CLKFreq+0x70>
34185710:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34185714:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185718:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418571c:	d02d      	beq.n	3418577a <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
3418571e:	d837      	bhi.n	34185790 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
34185720:	2b00      	cmp	r3, #0
34185722:	f000 8085 	beq.w	34185830 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
34185726:	6850      	ldr	r0, [r2, #4]
34185728:	f010 0004 	ands.w	r0, r0, #4
3418572c:	d024      	beq.n	34185778 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
3418572e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185730:	059a      	lsls	r2, r3, #22
34185732:	f140 808c 	bpl.w	3418584e <HAL_RCCEx_GetPLL4CLKFreq+0x152>
34185736:	4948      	ldr	r1, [pc, #288]	@ (34185858 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185738:	e02e      	b.n	34185798 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
3418573a:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
3418573e:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34185742:	d012      	beq.n	3418576a <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
34185744:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
34185748:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
3418574c:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185750:	d00d      	beq.n	3418576e <HAL_RCCEx_GetPLL4CLKFreq+0x72>
34185752:	d818      	bhi.n	34185786 <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
34185754:	2900      	cmp	r1, #0
34185756:	d061      	beq.n	3418581c <HAL_RCCEx_GetPLL4CLKFreq+0x120>
34185758:	6850      	ldr	r0, [r2, #4]
3418575a:	f010 0004 	ands.w	r0, r0, #4
3418575e:	d00b      	beq.n	34185778 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185760:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185762:	059b      	lsls	r3, r3, #22
34185764:	d471      	bmi.n	3418584a <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
34185766:	483d      	ldr	r0, [pc, #244]	@ (3418585c <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185768:	4770      	bx	lr
3418576a:	4770      	bx	lr
3418576c:	4770      	bx	lr
3418576e:	6850      	ldr	r0, [r2, #4]
34185770:	f010 0010 	ands.w	r0, r0, #16
34185774:	d068      	beq.n	34185848 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
34185776:	483a      	ldr	r0, [pc, #232]	@ (34185860 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185778:	4770      	bx	lr
3418577a:	6850      	ldr	r0, [r2, #4]
3418577c:	f010 0010 	ands.w	r0, r0, #16
34185780:	d0fa      	beq.n	34185778 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185782:	4937      	ldr	r1, [pc, #220]	@ (34185860 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185784:	e008      	b.n	34185798 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185786:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
3418578a:	d15b      	bne.n	34185844 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
3418578c:	4835      	ldr	r0, [pc, #212]	@ (34185864 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
3418578e:	4770      	bx	lr
34185790:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185794:	d156      	bne.n	34185844 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185796:	4933      	ldr	r1, [pc, #204]	@ (34185864 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185798:	4b2e      	ldr	r3, [pc, #184]	@ (34185854 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
3418579a:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
3418579e:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341857a2:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341857a6:	4660      	mov	r0, ip
341857a8:	d0e6      	beq.n	34185778 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341857aa:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
341857ae:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
341857b2:	f3c2 220b 	ubfx	r2, r2, #8, #12
341857b6:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341857ba:	ee07 0a10 	vmov	s14, r0
341857be:	ee07 2a90 	vmov	s15, r2
341857c2:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341857c6:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185868 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
341857ca:	ee07 1a10 	vmov	s14, r1
341857ce:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341857d2:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341857d6:	eee5 7a24 	vfma.f32	s15, s10, s9
341857da:	ee06 ca90 	vmov	s13, ip
341857de:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
341857e2:	ee67 7a27 	vmul.f32	s15, s14, s15
341857e6:	f3c2 62c2 	ubfx	r2, r2, #27, #3
341857ea:	ee06 2a10 	vmov	s12, r2
341857ee:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341857f2:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
341857f6:	eef8 5ac6 	vcvt.f32.s32	s11, s12
341857fa:	f3c3 6302 	ubfx	r3, r3, #24, #3
341857fe:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185802:	ee06 3a10 	vmov	s12, r3
34185806:	ee85 7a25 	vdiv.f32	s14, s10, s11
3418580a:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418580e:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185812:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185816:	ee17 0a90 	vmov	r0, s15
3418581a:	4770      	bx	lr
3418581c:	6850      	ldr	r0, [r2, #4]
3418581e:	f010 0008 	ands.w	r0, r0, #8
34185822:	d0a9      	beq.n	34185778 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185824:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185826:	4811      	ldr	r0, [pc, #68]	@ (3418586c <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185828:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418582c:	40d8      	lsrs	r0, r3
3418582e:	4770      	bx	lr
34185830:	6850      	ldr	r0, [r2, #4]
34185832:	f010 0008 	ands.w	r0, r0, #8
34185836:	d09f      	beq.n	34185778 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185838:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418583a:	490c      	ldr	r1, [pc, #48]	@ (3418586c <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
3418583c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185840:	40d9      	lsrs	r1, r3
34185842:	e7a9      	b.n	34185798 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185844:	2000      	movs	r0, #0
34185846:	4770      	bx	lr
34185848:	4770      	bx	lr
3418584a:	4803      	ldr	r0, [pc, #12]	@ (34185858 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
3418584c:	4770      	bx	lr
3418584e:	4903      	ldr	r1, [pc, #12]	@ (3418585c <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185850:	e7a2      	b.n	34185798 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185852:	bf00      	nop
34185854:	56028000 	.word	0x56028000
34185858:	00f42400 	.word	0x00f42400
3418585c:	003d0900 	.word	0x003d0900
34185860:	02dc6c00 	.word	0x02dc6c00
34185864:	00bb8000 	.word	0x00bb8000
34185868:	33800000 	.word	0x33800000
3418586c:	03d09000 	.word	0x03d09000

34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>:
34185870:	4b43      	ldr	r3, [pc, #268]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185872:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
34185876:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
3418587a:	d00d      	beq.n	34185898 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
3418587c:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34185880:	b510      	push	{r4, lr}
34185882:	f003 0307 	and.w	r3, r3, #7
34185886:	3b01      	subs	r3, #1
34185888:	2b06      	cmp	r3, #6
3418588a:	d86c      	bhi.n	34185966 <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
3418588c:	e8df f003 	tbb	[pc, r3]
34185890:	291e1710 	.word	0x291e1710
34185894:	3f34      	.short	0x3f34
34185896:	05          	.byte	0x05
34185897:	00          	.byte	0x00
34185898:	4770      	bx	lr
3418589a:	4b39      	ldr	r3, [pc, #228]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418589c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341858a0:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
341858a4:	d00a      	beq.n	341858bc <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341858a6:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
341858aa:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
341858ae:	e038      	b.n	34185922 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
341858b0:	4b33      	ldr	r3, [pc, #204]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341858b2:	6858      	ldr	r0, [r3, #4]
341858b4:	f010 0004 	ands.w	r0, r0, #4
341858b8:	d000      	beq.n	341858bc <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341858ba:	4832      	ldr	r0, [pc, #200]	@ (34185984 <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
341858bc:	bd10      	pop	{r4, pc}
341858be:	4b30      	ldr	r3, [pc, #192]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341858c0:	6858      	ldr	r0, [r3, #4]
341858c2:	f010 0010 	ands.w	r0, r0, #16
341858c6:	d0f9      	beq.n	341858bc <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341858c8:	482f      	ldr	r0, [pc, #188]	@ (34185988 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
341858ca:	bd10      	pop	{r4, pc}
341858cc:	4b2c      	ldr	r3, [pc, #176]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341858ce:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341858d2:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
341858d6:	d0f1      	beq.n	341858bc <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341858d8:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
341858dc:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
341858e0:	e01f      	b.n	34185922 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
341858e2:	4b27      	ldr	r3, [pc, #156]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341858e4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341858e8:	f010 0010 	ands.w	r0, r0, #16
341858ec:	d0e6      	beq.n	341858bc <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341858ee:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
341858f2:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
341858f6:	e014      	b.n	34185922 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
341858f8:	4b21      	ldr	r3, [pc, #132]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341858fa:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341858fe:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185902:	d0db      	beq.n	341858bc <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185904:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185908:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
3418590c:	e009      	b.n	34185922 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
3418590e:	4b1c      	ldr	r3, [pc, #112]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185910:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185914:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185918:	d0d0      	beq.n	341858bc <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418591a:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
3418591e:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185922:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185926:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418592a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418592e:	f100 0401 	add.w	r4, r0, #1
34185932:	d00e      	beq.n	34185952 <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
34185934:	d805      	bhi.n	34185942 <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
34185936:	b18b      	cbz	r3, 3418595c <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
34185938:	f7ff fd6c 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
3418593c:	fbb0 f0f4 	udiv	r0, r0, r4
34185940:	bd10      	pop	{r4, pc}
34185942:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185946:	d113      	bne.n	34185970 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
34185948:	f7ff fed8 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
3418594c:	fbb0 f0f4 	udiv	r0, r0, r4
34185950:	bd10      	pop	{r4, pc}
34185952:	f7ff fe19 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34185956:	fbb0 f0f4 	udiv	r0, r0, r4
3418595a:	bd10      	pop	{r4, pc}
3418595c:	f7ff fca0 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34185960:	fbb0 f0f4 	udiv	r0, r0, r4
34185964:	bd10      	pop	{r4, pc}
34185966:	4a06      	ldr	r2, [pc, #24]	@ (34185980 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185968:	6853      	ldr	r3, [r2, #4]
3418596a:	f013 0308 	ands.w	r3, r3, #8
3418596e:	d101      	bne.n	34185974 <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
34185970:	2000      	movs	r0, #0
34185972:	bd10      	pop	{r4, pc}
34185974:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185976:	4805      	ldr	r0, [pc, #20]	@ (3418598c <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
34185978:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418597c:	40d8      	lsrs	r0, r3
3418597e:	bd10      	pop	{r4, pc}
34185980:	56028000 	.word	0x56028000
34185984:	003d0900 	.word	0x003d0900
34185988:	02dc6c00 	.word	0x02dc6c00
3418598c:	03d09000 	.word	0x03d09000

34185990 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
34185990:	4b35      	ldr	r3, [pc, #212]	@ (34185a68 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185992:	b510      	push	{r4, lr}
34185994:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
34185998:	f003 0307 	and.w	r3, r3, #7
3418599c:	2b06      	cmp	r3, #6
3418599e:	d860      	bhi.n	34185a62 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
341859a0:	e8df f003 	tbb	[pc, r3]
341859a4:	30161206 	.word	0x30161206
341859a8:	423b      	.short	0x423b
341859aa:	04          	.byte	0x04
341859ab:	00          	.byte	0x00
341859ac:	482f      	ldr	r0, [pc, #188]	@ (34185a6c <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
341859ae:	bd10      	pop	{r4, pc}
341859b0:	f7fd fbf2 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341859b4:	4b2c      	ldr	r3, [pc, #176]	@ (34185a68 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341859b6:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341859b8:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341859ba:	f3c2 5202 	ubfx	r2, r2, #20, #3
341859be:	f003 0307 	and.w	r3, r3, #7
341859c2:	40d0      	lsrs	r0, r2
341859c4:	40d8      	lsrs	r0, r3
341859c6:	bd10      	pop	{r4, pc}
341859c8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341859cc:	f7ff bf50 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
341859d0:	4b25      	ldr	r3, [pc, #148]	@ (34185a68 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341859d2:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341859d6:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341859da:	d0e8      	beq.n	341859ae <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
341859dc:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
341859e0:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
341859e4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341859e8:	f3c0 4007 	ubfx	r0, r0, #16, #8
341859ec:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341859f0:	f100 0401 	add.w	r4, r0, #1
341859f4:	d030      	beq.n	34185a58 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
341859f6:	d827      	bhi.n	34185a48 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
341859f8:	b30b      	cbz	r3, 34185a3e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
341859fa:	f7ff fd0b 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341859fe:	fbb0 f0f4 	udiv	r0, r0, r4
34185a02:	bd10      	pop	{r4, pc}
34185a04:	4b18      	ldr	r3, [pc, #96]	@ (34185a68 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185a06:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185a0a:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185a0e:	d0ce      	beq.n	341859ae <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185a10:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185a14:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185a18:	e7e4      	b.n	341859e4 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
34185a1a:	4b13      	ldr	r3, [pc, #76]	@ (34185a68 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185a1c:	6858      	ldr	r0, [r3, #4]
34185a1e:	f010 0004 	ands.w	r0, r0, #4
34185a22:	d0c4      	beq.n	341859ae <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185a24:	4812      	ldr	r0, [pc, #72]	@ (34185a70 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
34185a26:	bd10      	pop	{r4, pc}
34185a28:	4b0f      	ldr	r3, [pc, #60]	@ (34185a68 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185a2a:	6858      	ldr	r0, [r3, #4]
34185a2c:	f010 0008 	ands.w	r0, r0, #8
34185a30:	d0bd      	beq.n	341859ae <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185a32:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185a34:	480f      	ldr	r0, [pc, #60]	@ (34185a74 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
34185a36:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185a3a:	40d8      	lsrs	r0, r3
34185a3c:	bd10      	pop	{r4, pc}
34185a3e:	f7ff fc2f 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34185a42:	fbb0 f0f4 	udiv	r0, r0, r4
34185a46:	bd10      	pop	{r4, pc}
34185a48:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185a4c:	d109      	bne.n	34185a62 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185a4e:	f7ff fe55 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34185a52:	fbb0 f0f4 	udiv	r0, r0, r4
34185a56:	bd10      	pop	{r4, pc}
34185a58:	f7ff fd96 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34185a5c:	fbb0 f0f4 	udiv	r0, r0, r4
34185a60:	bd10      	pop	{r4, pc}
34185a62:	2000      	movs	r0, #0
34185a64:	bd10      	pop	{r4, pc}
34185a66:	bf00      	nop
34185a68:	56028000 	.word	0x56028000
34185a6c:	00bb8000 	.word	0x00bb8000
34185a70:	003d0900 	.word	0x003d0900
34185a74:	03d09000 	.word	0x03d09000

34185a78 <RCCEx_GetXSPICLKFreq>:
34185a78:	2303      	movs	r3, #3
34185a7a:	4a3e      	ldr	r2, [pc, #248]	@ (34185b74 <RCCEx_GetXSPICLKFreq+0xfc>)
34185a7c:	b510      	push	{r4, lr}
34185a7e:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185a82:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185a86:	4093      	lsls	r3, r2
34185a88:	4023      	ands	r3, r4
34185a8a:	493b      	ldr	r1, [pc, #236]	@ (34185b78 <RCCEx_GetXSPICLKFreq+0x100>)
34185a8c:	40d3      	lsrs	r3, r2
34185a8e:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185a92:	4288      	cmp	r0, r1
34185a94:	d02b      	beq.n	34185aee <RCCEx_GetXSPICLKFreq+0x76>
34185a96:	d815      	bhi.n	34185ac4 <RCCEx_GetXSPICLKFreq+0x4c>
34185a98:	4b38      	ldr	r3, [pc, #224]	@ (34185b7c <RCCEx_GetXSPICLKFreq+0x104>)
34185a9a:	4298      	cmp	r0, r3
34185a9c:	d039      	beq.n	34185b12 <RCCEx_GetXSPICLKFreq+0x9a>
34185a9e:	d831      	bhi.n	34185b04 <RCCEx_GetXSPICLKFreq+0x8c>
34185aa0:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185aa4:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185aa8:	429a      	cmp	r2, r3
34185aaa:	d003      	beq.n	34185ab4 <RCCEx_GetXSPICLKFreq+0x3c>
34185aac:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185ab0:	4298      	cmp	r0, r3
34185ab2:	d112      	bne.n	34185ada <RCCEx_GetXSPICLKFreq+0x62>
34185ab4:	f7fd fb70 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34185ab8:	4b2e      	ldr	r3, [pc, #184]	@ (34185b74 <RCCEx_GetXSPICLKFreq+0xfc>)
34185aba:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185abc:	f3c3 5302 	ubfx	r3, r3, #20, #3
34185ac0:	40d8      	lsrs	r0, r3
34185ac2:	bd10      	pop	{r4, pc}
34185ac4:	4b2e      	ldr	r3, [pc, #184]	@ (34185b80 <RCCEx_GetXSPICLKFreq+0x108>)
34185ac6:	4298      	cmp	r0, r3
34185ac8:	d027      	beq.n	34185b1a <RCCEx_GetXSPICLKFreq+0xa2>
34185aca:	d908      	bls.n	34185ade <RCCEx_GetXSPICLKFreq+0x66>
34185acc:	4b2d      	ldr	r3, [pc, #180]	@ (34185b84 <RCCEx_GetXSPICLKFreq+0x10c>)
34185ace:	4298      	cmp	r0, r3
34185ad0:	d023      	beq.n	34185b1a <RCCEx_GetXSPICLKFreq+0xa2>
34185ad2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185ad6:	4298      	cmp	r0, r3
34185ad8:	d01f      	beq.n	34185b1a <RCCEx_GetXSPICLKFreq+0xa2>
34185ada:	2000      	movs	r0, #0
34185adc:	bd10      	pop	{r4, pc}
34185ade:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34185ae2:	4298      	cmp	r0, r3
34185ae4:	d003      	beq.n	34185aee <RCCEx_GetXSPICLKFreq+0x76>
34185ae6:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185aea:	4298      	cmp	r0, r3
34185aec:	d1f5      	bne.n	34185ada <RCCEx_GetXSPICLKFreq+0x62>
34185aee:	4b21      	ldr	r3, [pc, #132]	@ (34185b74 <RCCEx_GetXSPICLKFreq+0xfc>)
34185af0:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185af4:	f010 0004 	ands.w	r0, r0, #4
34185af8:	d0e3      	beq.n	34185ac2 <RCCEx_GetXSPICLKFreq+0x4a>
34185afa:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
34185afe:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
34185b02:	e014      	b.n	34185b2e <RCCEx_GetXSPICLKFreq+0xb6>
34185b04:	4b20      	ldr	r3, [pc, #128]	@ (34185b88 <RCCEx_GetXSPICLKFreq+0x110>)
34185b06:	4298      	cmp	r0, r3
34185b08:	d003      	beq.n	34185b12 <RCCEx_GetXSPICLKFreq+0x9a>
34185b0a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185b0e:	4298      	cmp	r0, r3
34185b10:	d1e3      	bne.n	34185ada <RCCEx_GetXSPICLKFreq+0x62>
34185b12:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185b16:	f7ff beab 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185b1a:	4b16      	ldr	r3, [pc, #88]	@ (34185b74 <RCCEx_GetXSPICLKFreq+0xfc>)
34185b1c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b20:	f010 0008 	ands.w	r0, r0, #8
34185b24:	d0cd      	beq.n	34185ac2 <RCCEx_GetXSPICLKFreq+0x4a>
34185b26:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34185b2a:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34185b2e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185b32:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185b36:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185b3a:	f100 0401 	add.w	r4, r0, #1
34185b3e:	d013      	beq.n	34185b68 <RCCEx_GetXSPICLKFreq+0xf0>
34185b40:	d805      	bhi.n	34185b4e <RCCEx_GetXSPICLKFreq+0xd6>
34185b42:	b163      	cbz	r3, 34185b5e <RCCEx_GetXSPICLKFreq+0xe6>
34185b44:	f7ff fc66 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34185b48:	fbb0 f0f4 	udiv	r0, r0, r4
34185b4c:	bd10      	pop	{r4, pc}
34185b4e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185b52:	d1c2      	bne.n	34185ada <RCCEx_GetXSPICLKFreq+0x62>
34185b54:	f7ff fdd2 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34185b58:	fbb0 f0f4 	udiv	r0, r0, r4
34185b5c:	bd10      	pop	{r4, pc}
34185b5e:	f7ff fb9f 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34185b62:	fbb0 f0f4 	udiv	r0, r0, r4
34185b66:	bd10      	pop	{r4, pc}
34185b68:	f7ff fd0e 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34185b6c:	fbb0 f0f4 	udiv	r0, r0, r4
34185b70:	bd10      	pop	{r4, pc}
34185b72:	bf00      	nop
34185b74:	56028000 	.word	0x56028000
34185b78:	03020014 	.word	0x03020014
34185b7c:	03010014 	.word	0x03010014
34185b80:	03030014 	.word	0x03030014
34185b84:	03030414 	.word	0x03030414
34185b88:	03010414 	.word	0x03010414

34185b8c <RCCEx_GetOTGPHYCLKFreq>:
34185b8c:	2303      	movs	r3, #3
34185b8e:	4a36      	ldr	r2, [pc, #216]	@ (34185c68 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185b90:	b510      	push	{r4, lr}
34185b92:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185b96:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185b9a:	4093      	lsls	r3, r2
34185b9c:	4023      	ands	r3, r4
34185b9e:	4933      	ldr	r1, [pc, #204]	@ (34185c6c <RCCEx_GetOTGPHYCLKFreq+0xe0>)
34185ba0:	40d3      	lsrs	r3, r2
34185ba2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185ba6:	4288      	cmp	r0, r1
34185ba8:	d020      	beq.n	34185bec <RCCEx_GetOTGPHYCLKFreq+0x60>
34185baa:	d812      	bhi.n	34185bd2 <RCCEx_GetOTGPHYCLKFreq+0x46>
34185bac:	4b30      	ldr	r3, [pc, #192]	@ (34185c70 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
34185bae:	4298      	cmp	r0, r3
34185bb0:	d043      	beq.n	34185c3a <RCCEx_GetOTGPHYCLKFreq+0xae>
34185bb2:	d83f      	bhi.n	34185c34 <RCCEx_GetOTGPHYCLKFreq+0xa8>
34185bb4:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185bb8:	4298      	cmp	r0, r3
34185bba:	d003      	beq.n	34185bc4 <RCCEx_GetOTGPHYCLKFreq+0x38>
34185bbc:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185bc0:	4298      	cmp	r0, r3
34185bc2:	d111      	bne.n	34185be8 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185bc4:	4b28      	ldr	r3, [pc, #160]	@ (34185c68 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185bc6:	6858      	ldr	r0, [r3, #4]
34185bc8:	f010 0010 	ands.w	r0, r0, #16
34185bcc:	d000      	beq.n	34185bd0 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185bce:	4829      	ldr	r0, [pc, #164]	@ (34185c74 <RCCEx_GetOTGPHYCLKFreq+0xe8>)
34185bd0:	bd10      	pop	{r4, pc}
34185bd2:	4b29      	ldr	r3, [pc, #164]	@ (34185c78 <RCCEx_GetOTGPHYCLKFreq+0xec>)
34185bd4:	4298      	cmp	r0, r3
34185bd6:	d023      	beq.n	34185c20 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185bd8:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185bdc:	4298      	cmp	r0, r3
34185bde:	d01f      	beq.n	34185c20 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185be0:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185be4:	4298      	cmp	r0, r3
34185be6:	d001      	beq.n	34185bec <RCCEx_GetOTGPHYCLKFreq+0x60>
34185be8:	2000      	movs	r0, #0
34185bea:	bd10      	pop	{r4, pc}
34185bec:	4b1e      	ldr	r3, [pc, #120]	@ (34185c68 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185bee:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185bf2:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185bf6:	d0eb      	beq.n	34185bd0 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185bf8:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185bfc:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185c00:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185c04:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185c08:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185c0c:	f100 0401 	add.w	r4, r0, #1
34185c10:	d024      	beq.n	34185c5c <RCCEx_GetOTGPHYCLKFreq+0xd0>
34185c12:	d81b      	bhi.n	34185c4c <RCCEx_GetOTGPHYCLKFreq+0xc0>
34185c14:	b1ab      	cbz	r3, 34185c42 <RCCEx_GetOTGPHYCLKFreq+0xb6>
34185c16:	f7ff fbfd 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34185c1a:	fbb0 f0f4 	udiv	r0, r0, r4
34185c1e:	bd10      	pop	{r4, pc}
34185c20:	4b11      	ldr	r3, [pc, #68]	@ (34185c68 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185c22:	6858      	ldr	r0, [r3, #4]
34185c24:	f010 0010 	ands.w	r0, r0, #16
34185c28:	d0d2      	beq.n	34185bd0 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185c2a:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
34185c2c:	065b      	lsls	r3, r3, #25
34185c2e:	d4ce      	bmi.n	34185bce <RCCEx_GetOTGPHYCLKFreq+0x42>
34185c30:	4812      	ldr	r0, [pc, #72]	@ (34185c7c <RCCEx_GetOTGPHYCLKFreq+0xf0>)
34185c32:	bd10      	pop	{r4, pc}
34185c34:	4b12      	ldr	r3, [pc, #72]	@ (34185c80 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
34185c36:	4298      	cmp	r0, r3
34185c38:	d1d6      	bne.n	34185be8 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185c3a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185c3e:	f7ff be17 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185c42:	f7ff fb2d 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34185c46:	fbb0 f0f4 	udiv	r0, r0, r4
34185c4a:	bd10      	pop	{r4, pc}
34185c4c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185c50:	d1ca      	bne.n	34185be8 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185c52:	f7ff fd53 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34185c56:	fbb0 f0f4 	udiv	r0, r0, r4
34185c5a:	bd10      	pop	{r4, pc}
34185c5c:	f7ff fc94 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34185c60:	fbb0 f0f4 	udiv	r0, r0, r4
34185c64:	bd10      	pop	{r4, pc}
34185c66:	bf00      	nop
34185c68:	56028000 	.word	0x56028000
34185c6c:	03020c14 	.word	0x03020c14
34185c70:	03010c14 	.word	0x03010c14
34185c74:	016e3600 	.word	0x016e3600
34185c78:	03030c14 	.word	0x03030c14
34185c7c:	02dc6c00 	.word	0x02dc6c00
34185c80:	03011414 	.word	0x03011414

34185c84 <RCCEx_GetUSARTCLKFreq>:
34185c84:	2307      	movs	r3, #7
34185c86:	4a86      	ldr	r2, [pc, #536]	@ (34185ea0 <RCCEx_GetUSARTCLKFreq+0x21c>)
34185c88:	b510      	push	{r4, lr}
34185c8a:	b2c4      	uxtb	r4, r0
34185c8c:	58a4      	ldr	r4, [r4, r2]
34185c8e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185c92:	4093      	lsls	r3, r2
34185c94:	4023      	ands	r3, r4
34185c96:	4983      	ldr	r1, [pc, #524]	@ (34185ea4 <RCCEx_GetUSARTCLKFreq+0x220>)
34185c98:	40d3      	lsrs	r3, r2
34185c9a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185c9e:	4288      	cmp	r0, r1
34185ca0:	d063      	beq.n	34185d6a <RCCEx_GetUSARTCLKFreq+0xe6>
34185ca2:	d91a      	bls.n	34185cda <RCCEx_GetUSARTCLKFreq+0x56>
34185ca4:	4b80      	ldr	r3, [pc, #512]	@ (34185ea8 <RCCEx_GetUSARTCLKFreq+0x224>)
34185ca6:	4298      	cmp	r0, r3
34185ca8:	f000 8094 	beq.w	34185dd4 <RCCEx_GetUSARTCLKFreq+0x150>
34185cac:	d834      	bhi.n	34185d18 <RCCEx_GetUSARTCLKFreq+0x94>
34185cae:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185cb2:	4298      	cmp	r0, r3
34185cb4:	d06e      	beq.n	34185d94 <RCCEx_GetUSARTCLKFreq+0x110>
34185cb6:	d863      	bhi.n	34185d80 <RCCEx_GetUSARTCLKFreq+0xfc>
34185cb8:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
34185cbc:	3bfc      	subs	r3, #252	@ 0xfc
34185cbe:	4298      	cmp	r0, r3
34185cc0:	f000 80a4 	beq.w	34185e0c <RCCEx_GetUSARTCLKFreq+0x188>
34185cc4:	f200 809a 	bhi.w	34185dfc <RCCEx_GetUSARTCLKFreq+0x178>
34185cc8:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185ccc:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185cd0:	4298      	cmp	r0, r3
34185cd2:	f000 809b 	beq.w	34185e0c <RCCEx_GetUSARTCLKFreq+0x188>
34185cd6:	2000      	movs	r0, #0
34185cd8:	bd10      	pop	{r4, pc}
34185cda:	4b74      	ldr	r3, [pc, #464]	@ (34185eac <RCCEx_GetUSARTCLKFreq+0x228>)
34185cdc:	4298      	cmp	r0, r3
34185cde:	f000 8081 	beq.w	34185de4 <RCCEx_GetUSARTCLKFreq+0x160>
34185ce2:	d833      	bhi.n	34185d4c <RCCEx_GetUSARTCLKFreq+0xc8>
34185ce4:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185ce8:	4298      	cmp	r0, r3
34185cea:	d07b      	beq.n	34185de4 <RCCEx_GetUSARTCLKFreq+0x160>
34185cec:	f200 80a9 	bhi.w	34185e42 <RCCEx_GetUSARTCLKFreq+0x1be>
34185cf0:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185cf4:	4298      	cmp	r0, r3
34185cf6:	d075      	beq.n	34185de4 <RCCEx_GetUSARTCLKFreq+0x160>
34185cf8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185cfc:	4298      	cmp	r0, r3
34185cfe:	d1ea      	bne.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185d00:	f7fd fa4a 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34185d04:	4b6a      	ldr	r3, [pc, #424]	@ (34185eb0 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185d06:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185d08:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185d0a:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185d0e:	f003 0307 	and.w	r3, r3, #7
34185d12:	40d0      	lsrs	r0, r2
34185d14:	40d8      	lsrs	r0, r3
34185d16:	bd10      	pop	{r4, pc}
34185d18:	4b66      	ldr	r3, [pc, #408]	@ (34185eb4 <RCCEx_GetUSARTCLKFreq+0x230>)
34185d1a:	4298      	cmp	r0, r3
34185d1c:	d00b      	beq.n	34185d36 <RCCEx_GetUSARTCLKFreq+0xb2>
34185d1e:	d94e      	bls.n	34185dbe <RCCEx_GetUSARTCLKFreq+0x13a>
34185d20:	4b65      	ldr	r3, [pc, #404]	@ (34185eb8 <RCCEx_GetUSARTCLKFreq+0x234>)
34185d22:	4298      	cmp	r0, r3
34185d24:	d007      	beq.n	34185d36 <RCCEx_GetUSARTCLKFreq+0xb2>
34185d26:	f200 80ac 	bhi.w	34185e82 <RCCEx_GetUSARTCLKFreq+0x1fe>
34185d2a:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185d2e:	f020 0004 	bic.w	r0, r0, #4
34185d32:	4298      	cmp	r0, r3
34185d34:	d1cf      	bne.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185d36:	4b5e      	ldr	r3, [pc, #376]	@ (34185eb0 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185d38:	6858      	ldr	r0, [r3, #4]
34185d3a:	f010 0008 	ands.w	r0, r0, #8
34185d3e:	d0cb      	beq.n	34185cd8 <RCCEx_GetUSARTCLKFreq+0x54>
34185d40:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185d42:	485e      	ldr	r0, [pc, #376]	@ (34185ebc <RCCEx_GetUSARTCLKFreq+0x238>)
34185d44:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185d48:	40d8      	lsrs	r0, r3
34185d4a:	bd10      	pop	{r4, pc}
34185d4c:	4b5c      	ldr	r3, [pc, #368]	@ (34185ec0 <RCCEx_GetUSARTCLKFreq+0x23c>)
34185d4e:	4298      	cmp	r0, r3
34185d50:	d031      	beq.n	34185db6 <RCCEx_GetUSARTCLKFreq+0x132>
34185d52:	d925      	bls.n	34185da0 <RCCEx_GetUSARTCLKFreq+0x11c>
34185d54:	4b5b      	ldr	r3, [pc, #364]	@ (34185ec4 <RCCEx_GetUSARTCLKFreq+0x240>)
34185d56:	4298      	cmp	r0, r3
34185d58:	d007      	beq.n	34185d6a <RCCEx_GetUSARTCLKFreq+0xe6>
34185d5a:	f200 8085 	bhi.w	34185e68 <RCCEx_GetUSARTCLKFreq+0x1e4>
34185d5e:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185d62:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185d66:	4298      	cmp	r0, r3
34185d68:	d1b5      	bne.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185d6a:	4b51      	ldr	r3, [pc, #324]	@ (34185eb0 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185d6c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185d70:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185d74:	d0b0      	beq.n	34185cd8 <RCCEx_GetUSARTCLKFreq+0x54>
34185d76:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34185d7a:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34185d7e:	e050      	b.n	34185e22 <RCCEx_GetUSARTCLKFreq+0x19e>
34185d80:	4b51      	ldr	r3, [pc, #324]	@ (34185ec8 <RCCEx_GetUSARTCLKFreq+0x244>)
34185d82:	4298      	cmp	r0, r3
34185d84:	d006      	beq.n	34185d94 <RCCEx_GetUSARTCLKFreq+0x110>
34185d86:	d874      	bhi.n	34185e72 <RCCEx_GetUSARTCLKFreq+0x1ee>
34185d88:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185d8c:	f020 0004 	bic.w	r0, r0, #4
34185d90:	4298      	cmp	r0, r3
34185d92:	d1a0      	bne.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185d94:	4b46      	ldr	r3, [pc, #280]	@ (34185eb0 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185d96:	6858      	ldr	r0, [r3, #4]
34185d98:	f3c0 0040 	ubfx	r0, r0, #1, #1
34185d9c:	03c0      	lsls	r0, r0, #15
34185d9e:	bd10      	pop	{r4, pc}
34185da0:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185da4:	4298      	cmp	r0, r3
34185da6:	d006      	beq.n	34185db6 <RCCEx_GetUSARTCLKFreq+0x132>
34185da8:	d870      	bhi.n	34185e8c <RCCEx_GetUSARTCLKFreq+0x208>
34185daa:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185dae:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185db2:	4298      	cmp	r0, r3
34185db4:	d18f      	bne.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185db6:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185dba:	f7ff bd59 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185dbe:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34185dc2:	4298      	cmp	r0, r3
34185dc4:	d006      	beq.n	34185dd4 <RCCEx_GetUSARTCLKFreq+0x150>
34185dc6:	d858      	bhi.n	34185e7a <RCCEx_GetUSARTCLKFreq+0x1f6>
34185dc8:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185dcc:	f020 0004 	bic.w	r0, r0, #4
34185dd0:	4298      	cmp	r0, r3
34185dd2:	d180      	bne.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185dd4:	4b36      	ldr	r3, [pc, #216]	@ (34185eb0 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185dd6:	6858      	ldr	r0, [r3, #4]
34185dd8:	f010 0004 	ands.w	r0, r0, #4
34185ddc:	f43f af7c 	beq.w	34185cd8 <RCCEx_GetUSARTCLKFreq+0x54>
34185de0:	483a      	ldr	r0, [pc, #232]	@ (34185ecc <RCCEx_GetUSARTCLKFreq+0x248>)
34185de2:	bd10      	pop	{r4, pc}
34185de4:	f7fd f9d8 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34185de8:	4b31      	ldr	r3, [pc, #196]	@ (34185eb0 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185dea:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185dec:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185dee:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185df2:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185df6:	40d0      	lsrs	r0, r2
34185df8:	40d8      	lsrs	r0, r3
34185dfa:	bd10      	pop	{r4, pc}
34185dfc:	4b34      	ldr	r3, [pc, #208]	@ (34185ed0 <RCCEx_GetUSARTCLKFreq+0x24c>)
34185dfe:	4298      	cmp	r0, r3
34185e00:	d004      	beq.n	34185e0c <RCCEx_GetUSARTCLKFreq+0x188>
34185e02:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
34185e06:	4298      	cmp	r0, r3
34185e08:	f47f af65 	bne.w	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e0c:	4b28      	ldr	r3, [pc, #160]	@ (34185eb0 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185e0e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185e12:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185e16:	f43f af5f 	beq.w	34185cd8 <RCCEx_GetUSARTCLKFreq+0x54>
34185e1a:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
34185e1e:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
34185e22:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185e26:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185e2a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185e2e:	f100 0401 	add.w	r4, r0, #1
34185e32:	d02f      	beq.n	34185e94 <RCCEx_GetUSARTCLKFreq+0x210>
34185e34:	d80f      	bhi.n	34185e56 <RCCEx_GetUSARTCLKFreq+0x1d2>
34185e36:	b14b      	cbz	r3, 34185e4c <RCCEx_GetUSARTCLKFreq+0x1c8>
34185e38:	f7ff faec 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34185e3c:	fbb0 f0f4 	udiv	r0, r0, r4
34185e40:	bd10      	pop	{r4, pc}
34185e42:	4b24      	ldr	r3, [pc, #144]	@ (34185ed4 <RCCEx_GetUSARTCLKFreq+0x250>)
34185e44:	4298      	cmp	r0, r3
34185e46:	f43f af5b 	beq.w	34185d00 <RCCEx_GetUSARTCLKFreq+0x7c>
34185e4a:	e744      	b.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e4c:	f7ff fa28 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34185e50:	fbb0 f0f4 	udiv	r0, r0, r4
34185e54:	bd10      	pop	{r4, pc}
34185e56:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185e5a:	f47f af3c 	bne.w	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e5e:	f7ff fc4d 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34185e62:	fbb0 f0f4 	udiv	r0, r0, r4
34185e66:	bd10      	pop	{r4, pc}
34185e68:	4b1b      	ldr	r3, [pc, #108]	@ (34185ed8 <RCCEx_GetUSARTCLKFreq+0x254>)
34185e6a:	4298      	cmp	r0, r3
34185e6c:	f43f af7d 	beq.w	34185d6a <RCCEx_GetUSARTCLKFreq+0xe6>
34185e70:	e731      	b.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e72:	4b1a      	ldr	r3, [pc, #104]	@ (34185edc <RCCEx_GetUSARTCLKFreq+0x258>)
34185e74:	4298      	cmp	r0, r3
34185e76:	d08d      	beq.n	34185d94 <RCCEx_GetUSARTCLKFreq+0x110>
34185e78:	e72d      	b.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e7a:	4b19      	ldr	r3, [pc, #100]	@ (34185ee0 <RCCEx_GetUSARTCLKFreq+0x25c>)
34185e7c:	4298      	cmp	r0, r3
34185e7e:	d0a9      	beq.n	34185dd4 <RCCEx_GetUSARTCLKFreq+0x150>
34185e80:	e729      	b.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e82:	4b18      	ldr	r3, [pc, #96]	@ (34185ee4 <RCCEx_GetUSARTCLKFreq+0x260>)
34185e84:	4298      	cmp	r0, r3
34185e86:	f43f af56 	beq.w	34185d36 <RCCEx_GetUSARTCLKFreq+0xb2>
34185e8a:	e724      	b.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e8c:	4b16      	ldr	r3, [pc, #88]	@ (34185ee8 <RCCEx_GetUSARTCLKFreq+0x264>)
34185e8e:	4298      	cmp	r0, r3
34185e90:	d091      	beq.n	34185db6 <RCCEx_GetUSARTCLKFreq+0x132>
34185e92:	e720      	b.n	34185cd6 <RCCEx_GetUSARTCLKFreq+0x52>
34185e94:	f7ff fb78 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34185e98:	fbb0 f0f4 	udiv	r0, r0, r4
34185e9c:	bd10      	pop	{r4, pc}
34185e9e:	bf00      	nop
34185ea0:	56028144 	.word	0x56028144
34185ea4:	07021430 	.word	0x07021430
34185ea8:	07050030 	.word	0x07050030
34185eac:	07001430 	.word	0x07001430
34185eb0:	56028000 	.word	0x56028000
34185eb4:	07060030 	.word	0x07060030
34185eb8:	07060830 	.word	0x07060830
34185ebc:	03d09000 	.word	0x03d09000
34185ec0:	07011430 	.word	0x07011430
34185ec4:	07020434 	.word	0x07020434
34185ec8:	07040830 	.word	0x07040830
34185ecc:	003d0900 	.word	0x003d0900
34185ed0:	07030830 	.word	0x07030830
34185ed4:	07000830 	.word	0x07000830
34185ed8:	07020830 	.word	0x07020830
34185edc:	07041430 	.word	0x07041430
34185ee0:	07051430 	.word	0x07051430
34185ee4:	07061430 	.word	0x07061430
34185ee8:	07010830 	.word	0x07010830

34185eec <RCCEx_GetUARTCLKFreq>:
34185eec:	2307      	movs	r3, #7
34185eee:	4a88      	ldr	r2, [pc, #544]	@ (34186110 <RCCEx_GetUARTCLKFreq+0x224>)
34185ef0:	b510      	push	{r4, lr}
34185ef2:	b2c4      	uxtb	r4, r0
34185ef4:	58a4      	ldr	r4, [r4, r2]
34185ef6:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185efa:	4093      	lsls	r3, r2
34185efc:	4023      	ands	r3, r4
34185efe:	4985      	ldr	r1, [pc, #532]	@ (34186114 <RCCEx_GetUARTCLKFreq+0x228>)
34185f00:	40d3      	lsrs	r3, r2
34185f02:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185f06:	4288      	cmp	r0, r1
34185f08:	d073      	beq.n	34185ff2 <RCCEx_GetUARTCLKFreq+0x106>
34185f0a:	d926      	bls.n	34185f5a <RCCEx_GetUARTCLKFreq+0x6e>
34185f0c:	4b82      	ldr	r3, [pc, #520]	@ (34186118 <RCCEx_GetUARTCLKFreq+0x22c>)
34185f0e:	4298      	cmp	r0, r3
34185f10:	f000 80b5 	beq.w	3418607e <RCCEx_GetUARTCLKFreq+0x192>
34185f14:	d83f      	bhi.n	34185f96 <RCCEx_GetUARTCLKFreq+0xaa>
34185f16:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f1a:	4298      	cmp	r0, r3
34185f1c:	f000 80c2 	beq.w	341860a4 <RCCEx_GetUARTCLKFreq+0x1b8>
34185f20:	f200 80b4 	bhi.w	3418608c <RCCEx_GetUARTCLKFreq+0x1a0>
34185f24:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185f28:	3b04      	subs	r3, #4
34185f2a:	4298      	cmp	r0, r3
34185f2c:	d00a      	beq.n	34185f44 <RCCEx_GetUARTCLKFreq+0x58>
34185f2e:	f200 80bf 	bhi.w	341860b0 <RCCEx_GetUARTCLKFreq+0x1c4>
34185f32:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185f36:	4298      	cmp	r0, r3
34185f38:	d004      	beq.n	34185f44 <RCCEx_GetUARTCLKFreq+0x58>
34185f3a:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185f3e:	4298      	cmp	r0, r3
34185f40:	f040 80bc 	bne.w	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
34185f44:	4b75      	ldr	r3, [pc, #468]	@ (3418611c <RCCEx_GetUARTCLKFreq+0x230>)
34185f46:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185f4a:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185f4e:	d021      	beq.n	34185f94 <RCCEx_GetUARTCLKFreq+0xa8>
34185f50:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
34185f54:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
34185f58:	e055      	b.n	34186006 <RCCEx_GetUARTCLKFreq+0x11a>
34185f5a:	4b71      	ldr	r3, [pc, #452]	@ (34186120 <RCCEx_GetUARTCLKFreq+0x234>)
34185f5c:	4298      	cmp	r0, r3
34185f5e:	d00e      	beq.n	34185f7e <RCCEx_GetUARTCLKFreq+0x92>
34185f60:	d836      	bhi.n	34185fd0 <RCCEx_GetUARTCLKFreq+0xe4>
34185f62:	4b70      	ldr	r3, [pc, #448]	@ (34186124 <RCCEx_GetUARTCLKFreq+0x238>)
34185f64:	4298      	cmp	r0, r3
34185f66:	d05f      	beq.n	34186028 <RCCEx_GetUARTCLKFreq+0x13c>
34185f68:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
34185f6c:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
34185f70:	429a      	cmp	r2, r3
34185f72:	d004      	beq.n	34185f7e <RCCEx_GetUARTCLKFreq+0x92>
34185f74:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185f78:	4298      	cmp	r0, r3
34185f7a:	f040 809f 	bne.w	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
34185f7e:	f7fd f90b 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34185f82:	4b66      	ldr	r3, [pc, #408]	@ (3418611c <RCCEx_GetUARTCLKFreq+0x230>)
34185f84:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185f86:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185f88:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185f8c:	f003 0307 	and.w	r3, r3, #7
34185f90:	40d0      	lsrs	r0, r2
34185f92:	40d8      	lsrs	r0, r3
34185f94:	bd10      	pop	{r4, pc}
34185f96:	4b64      	ldr	r3, [pc, #400]	@ (34186128 <RCCEx_GetUARTCLKFreq+0x23c>)
34185f98:	4298      	cmp	r0, r3
34185f9a:	d00e      	beq.n	34185fba <RCCEx_GetUARTCLKFreq+0xce>
34185f9c:	d961      	bls.n	34186062 <RCCEx_GetUARTCLKFreq+0x176>
34185f9e:	4b63      	ldr	r3, [pc, #396]	@ (3418612c <RCCEx_GetUARTCLKFreq+0x240>)
34185fa0:	4298      	cmp	r0, r3
34185fa2:	d00a      	beq.n	34185fba <RCCEx_GetUARTCLKFreq+0xce>
34185fa4:	f200 8099 	bhi.w	341860da <RCCEx_GetUARTCLKFreq+0x1ee>
34185fa8:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185fac:	4298      	cmp	r0, r3
34185fae:	d004      	beq.n	34185fba <RCCEx_GetUARTCLKFreq+0xce>
34185fb0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185fb4:	4298      	cmp	r0, r3
34185fb6:	f040 8081 	bne.w	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
34185fba:	4b58      	ldr	r3, [pc, #352]	@ (3418611c <RCCEx_GetUARTCLKFreq+0x230>)
34185fbc:	6858      	ldr	r0, [r3, #4]
34185fbe:	f010 0008 	ands.w	r0, r0, #8
34185fc2:	d0e7      	beq.n	34185f94 <RCCEx_GetUARTCLKFreq+0xa8>
34185fc4:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185fc6:	485a      	ldr	r0, [pc, #360]	@ (34186130 <RCCEx_GetUARTCLKFreq+0x244>)
34185fc8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185fcc:	40d8      	lsrs	r0, r3
34185fce:	bd10      	pop	{r4, pc}
34185fd0:	4b58      	ldr	r3, [pc, #352]	@ (34186134 <RCCEx_GetUARTCLKFreq+0x248>)
34185fd2:	4298      	cmp	r0, r3
34185fd4:	d041      	beq.n	3418605a <RCCEx_GetUARTCLKFreq+0x16e>
34185fd6:	d933      	bls.n	34186040 <RCCEx_GetUARTCLKFreq+0x154>
34185fd8:	4b57      	ldr	r3, [pc, #348]	@ (34186138 <RCCEx_GetUARTCLKFreq+0x24c>)
34185fda:	4298      	cmp	r0, r3
34185fdc:	d009      	beq.n	34185ff2 <RCCEx_GetUARTCLKFreq+0x106>
34185fde:	f200 8085 	bhi.w	341860ec <RCCEx_GetUARTCLKFreq+0x200>
34185fe2:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185fe6:	4298      	cmp	r0, r3
34185fe8:	d003      	beq.n	34185ff2 <RCCEx_GetUARTCLKFreq+0x106>
34185fea:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185fee:	4298      	cmp	r0, r3
34185ff0:	d164      	bne.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
34185ff2:	4b4a      	ldr	r3, [pc, #296]	@ (3418611c <RCCEx_GetUARTCLKFreq+0x230>)
34185ff4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185ff8:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185ffc:	d0ca      	beq.n	34185f94 <RCCEx_GetUARTCLKFreq+0xa8>
34185ffe:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34186002:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34186006:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418600a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418600e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186012:	f100 0401 	add.w	r4, r0, #1
34186016:	d076      	beq.n	34186106 <RCCEx_GetUARTCLKFreq+0x21a>
34186018:	d857      	bhi.n	341860ca <RCCEx_GetUARTCLKFreq+0x1de>
3418601a:	2b00      	cmp	r3, #0
3418601c:	d050      	beq.n	341860c0 <RCCEx_GetUARTCLKFreq+0x1d4>
3418601e:	f7ff f9f9 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34186022:	fbb0 f0f4 	udiv	r0, r0, r4
34186026:	bd10      	pop	{r4, pc}
34186028:	f7fd f8b6 	bl	34183198 <HAL_RCC_GetSysClockFreq>
3418602c:	4b3b      	ldr	r3, [pc, #236]	@ (3418611c <RCCEx_GetUARTCLKFreq+0x230>)
3418602e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186030:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186032:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186036:	f3c3 1302 	ubfx	r3, r3, #4, #3
3418603a:	40d0      	lsrs	r0, r2
3418603c:	40d8      	lsrs	r0, r3
3418603e:	bd10      	pop	{r4, pc}
34186040:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186044:	4298      	cmp	r0, r3
34186046:	d008      	beq.n	3418605a <RCCEx_GetUARTCLKFreq+0x16e>
34186048:	d84c      	bhi.n	341860e4 <RCCEx_GetUARTCLKFreq+0x1f8>
3418604a:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418604e:	4298      	cmp	r0, r3
34186050:	d003      	beq.n	3418605a <RCCEx_GetUARTCLKFreq+0x16e>
34186052:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34186056:	4298      	cmp	r0, r3
34186058:	d130      	bne.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
3418605a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418605e:	f7ff bc07 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186062:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
34186066:	3b04      	subs	r3, #4
34186068:	4298      	cmp	r0, r3
3418606a:	d008      	beq.n	3418607e <RCCEx_GetUARTCLKFreq+0x192>
3418606c:	d847      	bhi.n	341860fe <RCCEx_GetUARTCLKFreq+0x212>
3418606e:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186072:	4298      	cmp	r0, r3
34186074:	d003      	beq.n	3418607e <RCCEx_GetUARTCLKFreq+0x192>
34186076:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418607a:	4298      	cmp	r0, r3
3418607c:	d11e      	bne.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
3418607e:	4b27      	ldr	r3, [pc, #156]	@ (3418611c <RCCEx_GetUARTCLKFreq+0x230>)
34186080:	6858      	ldr	r0, [r3, #4]
34186082:	f010 0004 	ands.w	r0, r0, #4
34186086:	d085      	beq.n	34185f94 <RCCEx_GetUARTCLKFreq+0xa8>
34186088:	482c      	ldr	r0, [pc, #176]	@ (3418613c <RCCEx_GetUARTCLKFreq+0x250>)
3418608a:	bd10      	pop	{r4, pc}
3418608c:	4b2c      	ldr	r3, [pc, #176]	@ (34186140 <RCCEx_GetUARTCLKFreq+0x254>)
3418608e:	4298      	cmp	r0, r3
34186090:	d008      	beq.n	341860a4 <RCCEx_GetUARTCLKFreq+0x1b8>
34186092:	d830      	bhi.n	341860f6 <RCCEx_GetUARTCLKFreq+0x20a>
34186094:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186098:	4298      	cmp	r0, r3
3418609a:	d003      	beq.n	341860a4 <RCCEx_GetUARTCLKFreq+0x1b8>
3418609c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341860a0:	4298      	cmp	r0, r3
341860a2:	d10b      	bne.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
341860a4:	4b1d      	ldr	r3, [pc, #116]	@ (3418611c <RCCEx_GetUARTCLKFreq+0x230>)
341860a6:	6858      	ldr	r0, [r3, #4]
341860a8:	f3c0 0040 	ubfx	r0, r0, #1, #1
341860ac:	03c0      	lsls	r0, r0, #15
341860ae:	bd10      	pop	{r4, pc}
341860b0:	4b24      	ldr	r3, [pc, #144]	@ (34186144 <RCCEx_GetUARTCLKFreq+0x258>)
341860b2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341860b6:	4298      	cmp	r0, r3
341860b8:	f43f af44 	beq.w	34185f44 <RCCEx_GetUARTCLKFreq+0x58>
341860bc:	2000      	movs	r0, #0
341860be:	bd10      	pop	{r4, pc}
341860c0:	f7ff f8ee 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
341860c4:	fbb0 f0f4 	udiv	r0, r0, r4
341860c8:	bd10      	pop	{r4, pc}
341860ca:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341860ce:	d1f5      	bne.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
341860d0:	f7ff fb14 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
341860d4:	fbb0 f0f4 	udiv	r0, r0, r4
341860d8:	bd10      	pop	{r4, pc}
341860da:	4b1b      	ldr	r3, [pc, #108]	@ (34186148 <RCCEx_GetUARTCLKFreq+0x25c>)
341860dc:	4298      	cmp	r0, r3
341860de:	f43f af6c 	beq.w	34185fba <RCCEx_GetUARTCLKFreq+0xce>
341860e2:	e7eb      	b.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
341860e4:	4b19      	ldr	r3, [pc, #100]	@ (3418614c <RCCEx_GetUARTCLKFreq+0x260>)
341860e6:	4298      	cmp	r0, r3
341860e8:	d0b7      	beq.n	3418605a <RCCEx_GetUARTCLKFreq+0x16e>
341860ea:	e7e7      	b.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
341860ec:	4b18      	ldr	r3, [pc, #96]	@ (34186150 <RCCEx_GetUARTCLKFreq+0x264>)
341860ee:	4298      	cmp	r0, r3
341860f0:	f43f af7f 	beq.w	34185ff2 <RCCEx_GetUARTCLKFreq+0x106>
341860f4:	e7e2      	b.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
341860f6:	4b17      	ldr	r3, [pc, #92]	@ (34186154 <RCCEx_GetUARTCLKFreq+0x268>)
341860f8:	4298      	cmp	r0, r3
341860fa:	d0d3      	beq.n	341860a4 <RCCEx_GetUARTCLKFreq+0x1b8>
341860fc:	e7de      	b.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
341860fe:	4b16      	ldr	r3, [pc, #88]	@ (34186158 <RCCEx_GetUARTCLKFreq+0x26c>)
34186100:	4298      	cmp	r0, r3
34186102:	d0bc      	beq.n	3418607e <RCCEx_GetUARTCLKFreq+0x192>
34186104:	e7da      	b.n	341860bc <RCCEx_GetUARTCLKFreq+0x1d0>
34186106:	f7ff fa3f 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
3418610a:	fbb0 f0f4 	udiv	r0, r0, r4
3418610e:	bd10      	pop	{r4, pc}
34186110:	56028144 	.word	0x56028144
34186114:	07021c30 	.word	0x07021c30
34186118:	07050034 	.word	0x07050034
3418611c:	56028000 	.word	0x56028000
34186120:	07001c30 	.word	0x07001c30
34186124:	07000034 	.word	0x07000034
34186128:	07060034 	.word	0x07060034
3418612c:	07061830 	.word	0x07061830
34186130:	03d09000 	.word	0x03d09000
34186134:	07011c30 	.word	0x07011c30
34186138:	07021030 	.word	0x07021030
3418613c:	003d0900 	.word	0x003d0900
34186140:	07041830 	.word	0x07041830
34186144:	07031830 	.word	0x07031830
34186148:	07061c30 	.word	0x07061c30
3418614c:	07011830 	.word	0x07011830
34186150:	07021830 	.word	0x07021830
34186154:	07041c30 	.word	0x07041c30
34186158:	07051c30 	.word	0x07051c30

3418615c <RCCEx_GetSPICLKFreq>:
3418615c:	b538      	push	{r3, r4, r5, lr}
3418615e:	2307      	movs	r3, #7
34186160:	4ca1      	ldr	r4, [pc, #644]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
34186162:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186166:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
3418616a:	4093      	lsls	r3, r2
3418616c:	402b      	ands	r3, r5
3418616e:	499f      	ldr	r1, [pc, #636]	@ (341863ec <RCCEx_GetSPICLKFreq+0x290>)
34186170:	40d3      	lsrs	r3, r2
34186172:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186176:	4288      	cmp	r0, r1
34186178:	d060      	beq.n	3418623c <RCCEx_GetSPICLKFreq+0xe0>
3418617a:	d81f      	bhi.n	341861bc <RCCEx_GetSPICLKFreq+0x60>
3418617c:	4b9c      	ldr	r3, [pc, #624]	@ (341863f0 <RCCEx_GetSPICLKFreq+0x294>)
3418617e:	4298      	cmp	r0, r3
34186180:	f000 80a2 	beq.w	341862c8 <RCCEx_GetSPICLKFreq+0x16c>
34186184:	d97d      	bls.n	34186282 <RCCEx_GetSPICLKFreq+0x126>
34186186:	4b9b      	ldr	r3, [pc, #620]	@ (341863f4 <RCCEx_GetSPICLKFreq+0x298>)
34186188:	4298      	cmp	r0, r3
3418618a:	f000 80bd 	beq.w	34186308 <RCCEx_GetSPICLKFreq+0x1ac>
3418618e:	d860      	bhi.n	34186252 <RCCEx_GetSPICLKFreq+0xf6>
34186190:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186194:	4298      	cmp	r0, r3
34186196:	d00d      	beq.n	341861b4 <RCCEx_GetSPICLKFreq+0x58>
34186198:	f240 8101 	bls.w	3418639e <RCCEx_GetSPICLKFreq+0x242>
3418619c:	4b96      	ldr	r3, [pc, #600]	@ (341863f8 <RCCEx_GetSPICLKFreq+0x29c>)
3418619e:	4298      	cmp	r0, r3
341861a0:	d008      	beq.n	341861b4 <RCCEx_GetSPICLKFreq+0x58>
341861a2:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
341861a6:	4298      	cmp	r0, r3
341861a8:	f000 80ae 	beq.w	34186308 <RCCEx_GetSPICLKFreq+0x1ac>
341861ac:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
341861b0:	4298      	cmp	r0, r3
341861b2:	d137      	bne.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
341861b4:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341861b8:	f7ff bb5a 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
341861bc:	4b8f      	ldr	r3, [pc, #572]	@ (341863fc <RCCEx_GetSPICLKFreq+0x2a0>)
341861be:	4298      	cmp	r0, r3
341861c0:	f000 8097 	beq.w	341862f2 <RCCEx_GetSPICLKFreq+0x196>
341861c4:	d81e      	bhi.n	34186204 <RCCEx_GetSPICLKFreq+0xa8>
341861c6:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
341861ca:	4298      	cmp	r0, r3
341861cc:	d036      	beq.n	3418623c <RCCEx_GetSPICLKFreq+0xe0>
341861ce:	d92b      	bls.n	34186228 <RCCEx_GetSPICLKFreq+0xcc>
341861d0:	4b8b      	ldr	r3, [pc, #556]	@ (34186400 <RCCEx_GetSPICLKFreq+0x2a4>)
341861d2:	4298      	cmp	r0, r3
341861d4:	d00f      	beq.n	341861f6 <RCCEx_GetSPICLKFreq+0x9a>
341861d6:	f200 80d5 	bhi.w	34186384 <RCCEx_GetSPICLKFreq+0x228>
341861da:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341861de:	4298      	cmp	r0, r3
341861e0:	d009      	beq.n	341861f6 <RCCEx_GetSPICLKFreq+0x9a>
341861e2:	f200 80fc 	bhi.w	341863de <RCCEx_GetSPICLKFreq+0x282>
341861e6:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341861ea:	4298      	cmp	r0, r3
341861ec:	d003      	beq.n	341861f6 <RCCEx_GetSPICLKFreq+0x9a>
341861ee:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341861f2:	4298      	cmp	r0, r3
341861f4:	d116      	bne.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
341861f6:	4b7c      	ldr	r3, [pc, #496]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
341861f8:	6858      	ldr	r0, [r3, #4]
341861fa:	f010 0004 	ands.w	r0, r0, #4
341861fe:	d000      	beq.n	34186202 <RCCEx_GetSPICLKFreq+0xa6>
34186200:	4880      	ldr	r0, [pc, #512]	@ (34186404 <RCCEx_GetSPICLKFreq+0x2a8>)
34186202:	bd38      	pop	{r3, r4, r5, pc}
34186204:	4b80      	ldr	r3, [pc, #512]	@ (34186408 <RCCEx_GetSPICLKFreq+0x2ac>)
34186206:	4298      	cmp	r0, r3
34186208:	d034      	beq.n	34186274 <RCCEx_GetSPICLKFreq+0x118>
3418620a:	d830      	bhi.n	3418626e <RCCEx_GetSPICLKFreq+0x112>
3418620c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186210:	4298      	cmp	r0, r3
34186212:	f000 80ac 	beq.w	3418636e <RCCEx_GetSPICLKFreq+0x212>
34186216:	d962      	bls.n	341862de <RCCEx_GetSPICLKFreq+0x182>
34186218:	4b7c      	ldr	r3, [pc, #496]	@ (3418640c <RCCEx_GetSPICLKFreq+0x2b0>)
3418621a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418621e:	4298      	cmp	r0, r3
34186220:	f000 80a5 	beq.w	3418636e <RCCEx_GetSPICLKFreq+0x212>
34186224:	2000      	movs	r0, #0
34186226:	bd38      	pop	{r3, r4, r5, pc}
34186228:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418622c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186230:	429a      	cmp	r2, r3
34186232:	d03f      	beq.n	341862b4 <RCCEx_GetSPICLKFreq+0x158>
34186234:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186238:	4298      	cmp	r0, r3
3418623a:	d1f3      	bne.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
3418623c:	4b6a      	ldr	r3, [pc, #424]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
3418623e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186242:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34186246:	d0dc      	beq.n	34186202 <RCCEx_GetSPICLKFreq+0xa6>
34186248:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
3418624c:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34186250:	e065      	b.n	3418631e <RCCEx_GetSPICLKFreq+0x1c2>
34186252:	4b6f      	ldr	r3, [pc, #444]	@ (34186410 <RCCEx_GetSPICLKFreq+0x2b4>)
34186254:	4298      	cmp	r0, r3
34186256:	d0f1      	beq.n	3418623c <RCCEx_GetSPICLKFreq+0xe0>
34186258:	f200 808b 	bhi.w	34186372 <RCCEx_GetSPICLKFreq+0x216>
3418625c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186260:	4298      	cmp	r0, r3
34186262:	d051      	beq.n	34186308 <RCCEx_GetSPICLKFreq+0x1ac>
34186264:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186268:	4298      	cmp	r0, r3
3418626a:	d0e7      	beq.n	3418623c <RCCEx_GetSPICLKFreq+0xe0>
3418626c:	e7da      	b.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
3418626e:	4b69      	ldr	r3, [pc, #420]	@ (34186414 <RCCEx_GetSPICLKFreq+0x2b8>)
34186270:	4298      	cmp	r0, r3
34186272:	d177      	bne.n	34186364 <RCCEx_GetSPICLKFreq+0x208>
34186274:	4b5c      	ldr	r3, [pc, #368]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
34186276:	6858      	ldr	r0, [r3, #4]
34186278:	f010 0010 	ands.w	r0, r0, #16
3418627c:	d0c1      	beq.n	34186202 <RCCEx_GetSPICLKFreq+0xa6>
3418627e:	4866      	ldr	r0, [pc, #408]	@ (34186418 <RCCEx_GetSPICLKFreq+0x2bc>)
34186280:	bd38      	pop	{r3, r4, r5, pc}
34186282:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186286:	4298      	cmp	r0, r3
34186288:	d008      	beq.n	3418629c <RCCEx_GetSPICLKFreq+0x140>
3418628a:	d859      	bhi.n	34186340 <RCCEx_GetSPICLKFreq+0x1e4>
3418628c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186290:	4298      	cmp	r0, r3
34186292:	d05b      	beq.n	3418634c <RCCEx_GetSPICLKFreq+0x1f0>
34186294:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186298:	4298      	cmp	r0, r3
3418629a:	d1c3      	bne.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
3418629c:	f7fc ff7c 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341862a0:	4b51      	ldr	r3, [pc, #324]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
341862a2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341862a4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341862a6:	f3c2 5202 	ubfx	r2, r2, #20, #3
341862aa:	f003 0307 	and.w	r3, r3, #7
341862ae:	40d0      	lsrs	r0, r2
341862b0:	40d8      	lsrs	r0, r3
341862b2:	bd38      	pop	{r3, r4, r5, pc}
341862b4:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341862b8:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341862bc:	d0a1      	beq.n	34186202 <RCCEx_GetSPICLKFreq+0xa6>
341862be:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
341862c2:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
341862c6:	e02a      	b.n	3418631e <RCCEx_GetSPICLKFreq+0x1c2>
341862c8:	f7fc ff66 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341862cc:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341862ce:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341862d0:	f3c2 5202 	ubfx	r2, r2, #20, #3
341862d4:	40d0      	lsrs	r0, r2
341862d6:	f3c3 3302 	ubfx	r3, r3, #12, #3
341862da:	40d8      	lsrs	r0, r3
341862dc:	bd38      	pop	{r3, r4, r5, pc}
341862de:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341862e2:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341862e6:	429a      	cmp	r2, r3
341862e8:	d003      	beq.n	341862f2 <RCCEx_GetSPICLKFreq+0x196>
341862ea:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
341862ee:	4298      	cmp	r0, r3
341862f0:	d198      	bne.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
341862f2:	4b3d      	ldr	r3, [pc, #244]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
341862f4:	6858      	ldr	r0, [r3, #4]
341862f6:	f010 0008 	ands.w	r0, r0, #8
341862fa:	d082      	beq.n	34186202 <RCCEx_GetSPICLKFreq+0xa6>
341862fc:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341862fe:	4847      	ldr	r0, [pc, #284]	@ (3418641c <RCCEx_GetSPICLKFreq+0x2c0>)
34186300:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186304:	40d8      	lsrs	r0, r3
34186306:	bd38      	pop	{r3, r4, r5, pc}
34186308:	4b37      	ldr	r3, [pc, #220]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
3418630a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418630e:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34186312:	f43f af76 	beq.w	34186202 <RCCEx_GetSPICLKFreq+0xa6>
34186316:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
3418631a:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
3418631e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186322:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186326:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418632a:	f100 0401 	add.w	r4, r0, #1
3418632e:	d04c      	beq.n	341863ca <RCCEx_GetSPICLKFreq+0x26e>
34186330:	d842      	bhi.n	341863b8 <RCCEx_GetSPICLKFreq+0x25c>
34186332:	2b00      	cmp	r3, #0
34186334:	d04e      	beq.n	341863d4 <RCCEx_GetSPICLKFreq+0x278>
34186336:	f7ff f86d 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
3418633a:	fbb0 f0f4 	udiv	r0, r0, r4
3418633e:	bd38      	pop	{r3, r4, r5, pc}
34186340:	4b37      	ldr	r3, [pc, #220]	@ (34186420 <RCCEx_GetSPICLKFreq+0x2c4>)
34186342:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186346:	4298      	cmp	r0, r3
34186348:	f47f af6c 	bne.w	34186224 <RCCEx_GetSPICLKFreq+0xc8>
3418634c:	f7fc ff24 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34186350:	4b25      	ldr	r3, [pc, #148]	@ (341863e8 <RCCEx_GetSPICLKFreq+0x28c>)
34186352:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186354:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186356:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418635a:	f3c3 1302 	ubfx	r3, r3, #4, #3
3418635e:	40d0      	lsrs	r0, r2
34186360:	40d8      	lsrs	r0, r3
34186362:	bd38      	pop	{r3, r4, r5, pc}
34186364:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186368:	4298      	cmp	r0, r3
3418636a:	f47f af5b 	bne.w	34186224 <RCCEx_GetSPICLKFreq+0xc8>
3418636e:	482d      	ldr	r0, [pc, #180]	@ (34186424 <RCCEx_GetSPICLKFreq+0x2c8>)
34186370:	bd38      	pop	{r3, r4, r5, pc}
34186372:	4b2d      	ldr	r3, [pc, #180]	@ (34186428 <RCCEx_GetSPICLKFreq+0x2cc>)
34186374:	4298      	cmp	r0, r3
34186376:	d0c7      	beq.n	34186308 <RCCEx_GetSPICLKFreq+0x1ac>
34186378:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
3418637c:	4298      	cmp	r0, r3
3418637e:	f43f af5d 	beq.w	3418623c <RCCEx_GetSPICLKFreq+0xe0>
34186382:	e74f      	b.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
34186384:	4b29      	ldr	r3, [pc, #164]	@ (3418642c <RCCEx_GetSPICLKFreq+0x2d0>)
34186386:	4298      	cmp	r0, r3
34186388:	d0b3      	beq.n	341862f2 <RCCEx_GetSPICLKFreq+0x196>
3418638a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418638e:	4298      	cmp	r0, r3
34186390:	d0af      	beq.n	341862f2 <RCCEx_GetSPICLKFreq+0x196>
34186392:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186396:	4298      	cmp	r0, r3
34186398:	f43f af2d 	beq.w	341861f6 <RCCEx_GetSPICLKFreq+0x9a>
3418639c:	e742      	b.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
3418639e:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341863a2:	4298      	cmp	r0, r3
341863a4:	f43f af06 	beq.w	341861b4 <RCCEx_GetSPICLKFreq+0x58>
341863a8:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341863ac:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
341863b0:	4298      	cmp	r0, r3
341863b2:	f47f af37 	bne.w	34186224 <RCCEx_GetSPICLKFreq+0xc8>
341863b6:	e6fd      	b.n	341861b4 <RCCEx_GetSPICLKFreq+0x58>
341863b8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341863bc:	f47f af32 	bne.w	34186224 <RCCEx_GetSPICLKFreq+0xc8>
341863c0:	f7ff f99c 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
341863c4:	fbb0 f0f4 	udiv	r0, r0, r4
341863c8:	bd38      	pop	{r3, r4, r5, pc}
341863ca:	f7ff f8dd 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
341863ce:	fbb0 f0f4 	udiv	r0, r0, r4
341863d2:	bd38      	pop	{r3, r4, r5, pc}
341863d4:	f7fe ff64 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
341863d8:	fbb0 f0f4 	udiv	r0, r0, r4
341863dc:	bd38      	pop	{r3, r4, r5, pc}
341863de:	4b14      	ldr	r3, [pc, #80]	@ (34186430 <RCCEx_GetSPICLKFreq+0x2d4>)
341863e0:	4298      	cmp	r0, r3
341863e2:	f43f af08 	beq.w	341861f6 <RCCEx_GetSPICLKFreq+0x9a>
341863e6:	e71d      	b.n	34186224 <RCCEx_GetSPICLKFreq+0xc8>
341863e8:	56028000 	.word	0x56028000
341863ec:	07030820 	.word	0x07030820
341863f0:	07001820 	.word	0x07001820
341863f4:	07020820 	.word	0x07020820
341863f8:	07011820 	.word	0x07011820
341863fc:	07050c20 	.word	0x07050c20
34186400:	07041420 	.word	0x07041420
34186404:	003d0900 	.word	0x003d0900
34186408:	07061020 	.word	0x07061020
3418640c:	07060820 	.word	0x07060820
34186410:	07021420 	.word	0x07021420
34186414:	07061420 	.word	0x07061420
34186418:	02dc6c00 	.word	0x02dc6c00
3418641c:	03d09000 	.word	0x03d09000
34186420:	07001020 	.word	0x07001020
34186424:	00bb8000 	.word	0x00bb8000
34186428:	07021820 	.word	0x07021820
3418642c:	07050420 	.word	0x07050420
34186430:	07041020 	.word	0x07041020

34186434 <RCCEx_GetSAICLKFreq>:
34186434:	2307      	movs	r3, #7
34186436:	4a55      	ldr	r2, [pc, #340]	@ (3418658c <RCCEx_GetSAICLKFreq+0x158>)
34186438:	b510      	push	{r4, lr}
3418643a:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
3418643e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186442:	4093      	lsls	r3, r2
34186444:	4023      	ands	r3, r4
34186446:	4952      	ldr	r1, [pc, #328]	@ (34186590 <RCCEx_GetSAICLKFreq+0x15c>)
34186448:	40d3      	lsrs	r3, r2
3418644a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418644e:	4288      	cmp	r0, r1
34186450:	d03a      	beq.n	341864c8 <RCCEx_GetSAICLKFreq+0x94>
34186452:	d81c      	bhi.n	3418648e <RCCEx_GetSAICLKFreq+0x5a>
34186454:	4b4f      	ldr	r3, [pc, #316]	@ (34186594 <RCCEx_GetSAICLKFreq+0x160>)
34186456:	4298      	cmp	r0, r3
34186458:	d04f      	beq.n	341864fa <RCCEx_GetSAICLKFreq+0xc6>
3418645a:	d843      	bhi.n	341864e4 <RCCEx_GetSAICLKFreq+0xb0>
3418645c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186460:	4298      	cmp	r0, r3
34186462:	d03b      	beq.n	341864dc <RCCEx_GetSAICLKFreq+0xa8>
34186464:	d837      	bhi.n	341864d6 <RCCEx_GetSAICLKFreq+0xa2>
34186466:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418646a:	4298      	cmp	r0, r3
3418646c:	d003      	beq.n	34186476 <RCCEx_GetSAICLKFreq+0x42>
3418646e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186472:	4298      	cmp	r0, r3
34186474:	d15b      	bne.n	3418652e <RCCEx_GetSAICLKFreq+0xfa>
34186476:	f7fc fe8f 	bl	34183198 <HAL_RCC_GetSysClockFreq>
3418647a:	4b44      	ldr	r3, [pc, #272]	@ (3418658c <RCCEx_GetSAICLKFreq+0x158>)
3418647c:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418647e:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186480:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186484:	f3c3 1302 	ubfx	r3, r3, #4, #3
34186488:	40d0      	lsrs	r0, r2
3418648a:	40d8      	lsrs	r0, r3
3418648c:	bd10      	pop	{r4, pc}
3418648e:	4b42      	ldr	r3, [pc, #264]	@ (34186598 <RCCEx_GetSAICLKFreq+0x164>)
34186490:	4298      	cmp	r0, r3
34186492:	d00b      	beq.n	341864ac <RCCEx_GetSAICLKFreq+0x78>
34186494:	d90c      	bls.n	341864b0 <RCCEx_GetSAICLKFreq+0x7c>
34186496:	4b41      	ldr	r3, [pc, #260]	@ (3418659c <RCCEx_GetSAICLKFreq+0x168>)
34186498:	4298      	cmp	r0, r3
3418649a:	d055      	beq.n	34186548 <RCCEx_GetSAICLKFreq+0x114>
3418649c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341864a0:	4298      	cmp	r0, r3
341864a2:	d051      	beq.n	34186548 <RCCEx_GetSAICLKFreq+0x114>
341864a4:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341864a8:	4298      	cmp	r0, r3
341864aa:	d140      	bne.n	3418652e <RCCEx_GetSAICLKFreq+0xfa>
341864ac:	483c      	ldr	r0, [pc, #240]	@ (341865a0 <RCCEx_GetSAICLKFreq+0x16c>)
341864ae:	bd10      	pop	{r4, pc}
341864b0:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341864b4:	4298      	cmp	r0, r3
341864b6:	d04b      	beq.n	34186550 <RCCEx_GetSAICLKFreq+0x11c>
341864b8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341864bc:	4298      	cmp	r0, r3
341864be:	d047      	beq.n	34186550 <RCCEx_GetSAICLKFreq+0x11c>
341864c0:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341864c4:	4298      	cmp	r0, r3
341864c6:	d132      	bne.n	3418652e <RCCEx_GetSAICLKFreq+0xfa>
341864c8:	4b30      	ldr	r3, [pc, #192]	@ (3418658c <RCCEx_GetSAICLKFreq+0x158>)
341864ca:	6858      	ldr	r0, [r3, #4]
341864cc:	f010 0004 	ands.w	r0, r0, #4
341864d0:	d0dc      	beq.n	3418648c <RCCEx_GetSAICLKFreq+0x58>
341864d2:	4834      	ldr	r0, [pc, #208]	@ (341865a4 <RCCEx_GetSAICLKFreq+0x170>)
341864d4:	bd10      	pop	{r4, pc}
341864d6:	4b34      	ldr	r3, [pc, #208]	@ (341865a8 <RCCEx_GetSAICLKFreq+0x174>)
341864d8:	4298      	cmp	r0, r3
341864da:	d128      	bne.n	3418652e <RCCEx_GetSAICLKFreq+0xfa>
341864dc:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341864e0:	f7ff b9c6 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
341864e4:	4b31      	ldr	r3, [pc, #196]	@ (341865ac <RCCEx_GetSAICLKFreq+0x178>)
341864e6:	4298      	cmp	r0, r3
341864e8:	d023      	beq.n	34186532 <RCCEx_GetSAICLKFreq+0xfe>
341864ea:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341864ee:	4298      	cmp	r0, r3
341864f0:	d01f      	beq.n	34186532 <RCCEx_GetSAICLKFreq+0xfe>
341864f2:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341864f6:	4298      	cmp	r0, r3
341864f8:	d119      	bne.n	3418652e <RCCEx_GetSAICLKFreq+0xfa>
341864fa:	4b24      	ldr	r3, [pc, #144]	@ (3418658c <RCCEx_GetSAICLKFreq+0x158>)
341864fc:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186500:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34186504:	d0c2      	beq.n	3418648c <RCCEx_GetSAICLKFreq+0x58>
34186506:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
3418650a:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
3418650e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186512:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186516:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418651a:	f100 0401 	add.w	r4, r0, #1
3418651e:	d02f      	beq.n	34186580 <RCCEx_GetSAICLKFreq+0x14c>
34186520:	d826      	bhi.n	34186570 <RCCEx_GetSAICLKFreq+0x13c>
34186522:	b303      	cbz	r3, 34186566 <RCCEx_GetSAICLKFreq+0x132>
34186524:	f7fe ff76 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34186528:	fbb0 f0f4 	udiv	r0, r0, r4
3418652c:	bd10      	pop	{r4, pc}
3418652e:	2000      	movs	r0, #0
34186530:	bd10      	pop	{r4, pc}
34186532:	4b16      	ldr	r3, [pc, #88]	@ (3418658c <RCCEx_GetSAICLKFreq+0x158>)
34186534:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186538:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
3418653c:	d0a6      	beq.n	3418648c <RCCEx_GetSAICLKFreq+0x58>
3418653e:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34186542:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34186546:	e7e2      	b.n	3418650e <RCCEx_GetSAICLKFreq+0xda>
34186548:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418654c:	f7ff ba20 	b.w	34185990 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34186550:	4b0e      	ldr	r3, [pc, #56]	@ (3418658c <RCCEx_GetSAICLKFreq+0x158>)
34186552:	6858      	ldr	r0, [r3, #4]
34186554:	f010 0008 	ands.w	r0, r0, #8
34186558:	d098      	beq.n	3418648c <RCCEx_GetSAICLKFreq+0x58>
3418655a:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418655c:	4814      	ldr	r0, [pc, #80]	@ (341865b0 <RCCEx_GetSAICLKFreq+0x17c>)
3418655e:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186562:	40d8      	lsrs	r0, r3
34186564:	bd10      	pop	{r4, pc}
34186566:	f7fe fe9b 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
3418656a:	fbb0 f0f4 	udiv	r0, r0, r4
3418656e:	bd10      	pop	{r4, pc}
34186570:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186574:	d1db      	bne.n	3418652e <RCCEx_GetSAICLKFreq+0xfa>
34186576:	f7ff f8c1 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
3418657a:	fbb0 f0f4 	udiv	r0, r0, r4
3418657e:	bd10      	pop	{r4, pc}
34186580:	f7ff f802 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34186584:	fbb0 f0f4 	udiv	r0, r0, r4
34186588:	bd10      	pop	{r4, pc}
3418658a:	bf00      	nop
3418658c:	56028000 	.word	0x56028000
34186590:	07041418 	.word	0x07041418
34186594:	07021418 	.word	0x07021418
34186598:	07061418 	.word	0x07061418
3418659c:	07071418 	.word	0x07071418
341865a0:	00bb8000 	.word	0x00bb8000
341865a4:	003d0900 	.word	0x003d0900
341865a8:	07011818 	.word	0x07011818
341865ac:	07031418 	.word	0x07031418
341865b0:	03d09000 	.word	0x03d09000

341865b4 <RCCEx_GetI3CCLKFreq>:
341865b4:	b538      	push	{r3, r4, r5, lr}
341865b6:	2307      	movs	r3, #7
341865b8:	4a46      	ldr	r2, [pc, #280]	@ (341866d4 <RCCEx_GetI3CCLKFreq+0x120>)
341865ba:	f3c0 2104 	ubfx	r1, r0, #8, #5
341865be:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
341865c2:	408b      	lsls	r3, r1
341865c4:	402b      	ands	r3, r5
341865c6:	4c44      	ldr	r4, [pc, #272]	@ (341866d8 <RCCEx_GetI3CCLKFreq+0x124>)
341865c8:	40cb      	lsrs	r3, r1
341865ca:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341865ce:	42a0      	cmp	r0, r4
341865d0:	d062      	beq.n	34186698 <RCCEx_GetI3CCLKFreq+0xe4>
341865d2:	d81b      	bhi.n	3418660c <RCCEx_GetI3CCLKFreq+0x58>
341865d4:	4b41      	ldr	r3, [pc, #260]	@ (341866dc <RCCEx_GetI3CCLKFreq+0x128>)
341865d6:	4298      	cmp	r0, r3
341865d8:	d05a      	beq.n	34186690 <RCCEx_GetI3CCLKFreq+0xdc>
341865da:	d831      	bhi.n	34186640 <RCCEx_GetI3CCLKFreq+0x8c>
341865dc:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341865e0:	4298      	cmp	r0, r3
341865e2:	d007      	beq.n	341865f4 <RCCEx_GetI3CCLKFreq+0x40>
341865e4:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
341865e8:	4298      	cmp	r0, r3
341865ea:	d051      	beq.n	34186690 <RCCEx_GetI3CCLKFreq+0xdc>
341865ec:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341865f0:	4298      	cmp	r0, r3
341865f2:	d114      	bne.n	3418661e <RCCEx_GetI3CCLKFreq+0x6a>
341865f4:	f7fc fdd0 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341865f8:	4b36      	ldr	r3, [pc, #216]	@ (341866d4 <RCCEx_GetI3CCLKFreq+0x120>)
341865fa:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341865fc:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341865fe:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186602:	f003 0307 	and.w	r3, r3, #7
34186606:	40d0      	lsrs	r0, r2
34186608:	40d8      	lsrs	r0, r3
3418660a:	bd38      	pop	{r3, r4, r5, pc}
3418660c:	4b34      	ldr	r3, [pc, #208]	@ (341866e0 <RCCEx_GetI3CCLKFreq+0x12c>)
3418660e:	4298      	cmp	r0, r3
34186610:	d00f      	beq.n	34186632 <RCCEx_GetI3CCLKFreq+0x7e>
34186612:	d906      	bls.n	34186622 <RCCEx_GetI3CCLKFreq+0x6e>
34186614:	4b33      	ldr	r3, [pc, #204]	@ (341866e4 <RCCEx_GetI3CCLKFreq+0x130>)
34186616:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418661a:	4298      	cmp	r0, r3
3418661c:	d02e      	beq.n	3418667c <RCCEx_GetI3CCLKFreq+0xc8>
3418661e:	2000      	movs	r0, #0
34186620:	bd38      	pop	{r3, r4, r5, pc}
34186622:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186626:	4298      	cmp	r0, r3
34186628:	d036      	beq.n	34186698 <RCCEx_GetI3CCLKFreq+0xe4>
3418662a:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
3418662e:	4298      	cmp	r0, r3
34186630:	d1f5      	bne.n	3418661e <RCCEx_GetI3CCLKFreq+0x6a>
34186632:	4b28      	ldr	r3, [pc, #160]	@ (341866d4 <RCCEx_GetI3CCLKFreq+0x120>)
34186634:	6858      	ldr	r0, [r3, #4]
34186636:	f010 0004 	ands.w	r0, r0, #4
3418663a:	bf18      	it	ne
3418663c:	482a      	ldrne	r0, [pc, #168]	@ (341866e8 <RCCEx_GetI3CCLKFreq+0x134>)
3418663e:	bd38      	pop	{r3, r4, r5, pc}
34186640:	4b2a      	ldr	r3, [pc, #168]	@ (341866ec <RCCEx_GetI3CCLKFreq+0x138>)
34186642:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186646:	4298      	cmp	r0, r3
34186648:	d1e9      	bne.n	3418661e <RCCEx_GetI3CCLKFreq+0x6a>
3418664a:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
3418664e:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34186652:	d0da      	beq.n	3418660a <RCCEx_GetI3CCLKFreq+0x56>
34186654:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
34186658:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
3418665c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186660:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186664:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186668:	f100 0401 	add.w	r4, r0, #1
3418666c:	d02c      	beq.n	341866c8 <RCCEx_GetI3CCLKFreq+0x114>
3418666e:	d823      	bhi.n	341866b8 <RCCEx_GetI3CCLKFreq+0x104>
34186670:	b1eb      	cbz	r3, 341866ae <RCCEx_GetI3CCLKFreq+0xfa>
34186672:	f7fe fecf 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34186676:	fbb0 f0f4 	udiv	r0, r0, r4
3418667a:	bd38      	pop	{r3, r4, r5, pc}
3418667c:	6850      	ldr	r0, [r2, #4]
3418667e:	f010 0008 	ands.w	r0, r0, #8
34186682:	d0c2      	beq.n	3418660a <RCCEx_GetI3CCLKFreq+0x56>
34186684:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186686:	481a      	ldr	r0, [pc, #104]	@ (341866f0 <RCCEx_GetI3CCLKFreq+0x13c>)
34186688:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418668c:	40d8      	lsrs	r0, r3
3418668e:	bd38      	pop	{r3, r4, r5, pc}
34186690:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186694:	f7ff b8ec 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186698:	4b0e      	ldr	r3, [pc, #56]	@ (341866d4 <RCCEx_GetI3CCLKFreq+0x120>)
3418669a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418669e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
341866a2:	d0b2      	beq.n	3418660a <RCCEx_GetI3CCLKFreq+0x56>
341866a4:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
341866a8:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
341866ac:	e7d6      	b.n	3418665c <RCCEx_GetI3CCLKFreq+0xa8>
341866ae:	f7fe fdf7 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
341866b2:	fbb0 f0f4 	udiv	r0, r0, r4
341866b6:	bd38      	pop	{r3, r4, r5, pc}
341866b8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341866bc:	d1af      	bne.n	3418661e <RCCEx_GetI3CCLKFreq+0x6a>
341866be:	f7ff f81d 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
341866c2:	fbb0 f0f4 	udiv	r0, r0, r4
341866c6:	bd38      	pop	{r3, r4, r5, pc}
341866c8:	f7fe ff5e 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
341866cc:	fbb0 f0f4 	udiv	r0, r0, r4
341866d0:	bd38      	pop	{r3, r4, r5, pc}
341866d2:	bf00      	nop
341866d4:	56028000 	.word	0x56028000
341866d8:	0703100c 	.word	0x0703100c
341866dc:	0701140c 	.word	0x0701140c
341866e0:	0704140c 	.word	0x0704140c
341866e4:	0705100c 	.word	0x0705100c
341866e8:	003d0900 	.word	0x003d0900
341866ec:	0702100c 	.word	0x0702100c
341866f0:	03d09000 	.word	0x03d09000

341866f4 <RCCEx_GetSDMMCCLKFreq>:
341866f4:	b538      	push	{r3, r4, r5, lr}
341866f6:	2303      	movs	r3, #3
341866f8:	4c33      	ldr	r4, [pc, #204]	@ (341867c8 <RCCEx_GetSDMMCCLKFreq+0xd4>)
341866fa:	f3c0 2204 	ubfx	r2, r0, #8, #5
341866fe:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
34186702:	4093      	lsls	r3, r2
34186704:	402b      	ands	r3, r5
34186706:	4931      	ldr	r1, [pc, #196]	@ (341867cc <RCCEx_GetSDMMCCLKFreq+0xd8>)
34186708:	40d3      	lsrs	r3, r2
3418670a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418670e:	4288      	cmp	r0, r1
34186710:	d015      	beq.n	3418673e <RCCEx_GetSDMMCCLKFreq+0x4a>
34186712:	d80b      	bhi.n	3418672c <RCCEx_GetSDMMCCLKFreq+0x38>
34186714:	4b2e      	ldr	r3, [pc, #184]	@ (341867d0 <RCCEx_GetSDMMCCLKFreq+0xdc>)
34186716:	4298      	cmp	r0, r3
34186718:	d026      	beq.n	34186768 <RCCEx_GetSDMMCCLKFreq+0x74>
3418671a:	d822      	bhi.n	34186762 <RCCEx_GetSDMMCCLKFreq+0x6e>
3418671c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186720:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186724:	4298      	cmp	r0, r3
34186726:	d015      	beq.n	34186754 <RCCEx_GetSDMMCCLKFreq+0x60>
34186728:	2000      	movs	r0, #0
3418672a:	bd38      	pop	{r3, r4, r5, pc}
3418672c:	4b29      	ldr	r3, [pc, #164]	@ (341867d4 <RCCEx_GetSDMMCCLKFreq+0xe0>)
3418672e:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186732:	429a      	cmp	r2, r3
34186734:	d01c      	beq.n	34186770 <RCCEx_GetSDMMCCLKFreq+0x7c>
34186736:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
3418673a:	4298      	cmp	r0, r3
3418673c:	d1f4      	bne.n	34186728 <RCCEx_GetSDMMCCLKFreq+0x34>
3418673e:	4b22      	ldr	r3, [pc, #136]	@ (341867c8 <RCCEx_GetSDMMCCLKFreq+0xd4>)
34186740:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186744:	f010 0008 	ands.w	r0, r0, #8
34186748:	d0ef      	beq.n	3418672a <RCCEx_GetSDMMCCLKFreq+0x36>
3418674a:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
3418674e:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34186752:	e016      	b.n	34186782 <RCCEx_GetSDMMCCLKFreq+0x8e>
34186754:	f7fc fd20 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34186758:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418675a:	f3c3 5302 	ubfx	r3, r3, #20, #3
3418675e:	40d8      	lsrs	r0, r3
34186760:	bd38      	pop	{r3, r4, r5, pc}
34186762:	4b1d      	ldr	r3, [pc, #116]	@ (341867d8 <RCCEx_GetSDMMCCLKFreq+0xe4>)
34186764:	4298      	cmp	r0, r3
34186766:	d1df      	bne.n	34186728 <RCCEx_GetSDMMCCLKFreq+0x34>
34186768:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418676c:	f7ff b880 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186770:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186774:	f010 0010 	ands.w	r0, r0, #16
34186778:	d0d7      	beq.n	3418672a <RCCEx_GetSDMMCCLKFreq+0x36>
3418677a:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
3418677e:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
34186782:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186786:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418678a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418678e:	f100 0401 	add.w	r4, r0, #1
34186792:	d013      	beq.n	341867bc <RCCEx_GetSDMMCCLKFreq+0xc8>
34186794:	d805      	bhi.n	341867a2 <RCCEx_GetSDMMCCLKFreq+0xae>
34186796:	b163      	cbz	r3, 341867b2 <RCCEx_GetSDMMCCLKFreq+0xbe>
34186798:	f7fe fe3c 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
3418679c:	fbb0 f0f4 	udiv	r0, r0, r4
341867a0:	bd38      	pop	{r3, r4, r5, pc}
341867a2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341867a6:	d1bf      	bne.n	34186728 <RCCEx_GetSDMMCCLKFreq+0x34>
341867a8:	f7fe ffa8 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
341867ac:	fbb0 f0f4 	udiv	r0, r0, r4
341867b0:	bd38      	pop	{r3, r4, r5, pc}
341867b2:	f7fe fd75 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
341867b6:	fbb0 f0f4 	udiv	r0, r0, r4
341867ba:	bd38      	pop	{r3, r4, r5, pc}
341867bc:	f7fe fee4 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
341867c0:	fbb0 f0f4 	udiv	r0, r0, r4
341867c4:	bd38      	pop	{r3, r4, r5, pc}
341867c6:	bf00      	nop
341867c8:	56028000 	.word	0x56028000
341867cc:	0302001c 	.word	0x0302001c
341867d0:	0301001c 	.word	0x0301001c
341867d4:	0303001c 	.word	0x0303001c
341867d8:	0301041c 	.word	0x0301041c

341867dc <RCCEx_GetI2CCLKFreq>:
341867dc:	2307      	movs	r3, #7
341867de:	4a5f      	ldr	r2, [pc, #380]	@ (3418695c <RCCEx_GetI2CCLKFreq+0x180>)
341867e0:	b510      	push	{r4, lr}
341867e2:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
341867e6:	f3c0 2204 	ubfx	r2, r0, #8, #5
341867ea:	4093      	lsls	r3, r2
341867ec:	4023      	ands	r3, r4
341867ee:	495c      	ldr	r1, [pc, #368]	@ (34186960 <RCCEx_GetI2CCLKFreq+0x184>)
341867f0:	40d3      	lsrs	r3, r2
341867f2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341867f6:	4288      	cmp	r0, r1
341867f8:	d026      	beq.n	34186848 <RCCEx_GetI2CCLKFreq+0x6c>
341867fa:	d814      	bhi.n	34186826 <RCCEx_GetI2CCLKFreq+0x4a>
341867fc:	4b59      	ldr	r3, [pc, #356]	@ (34186964 <RCCEx_GetI2CCLKFreq+0x188>)
341867fe:	4298      	cmp	r0, r3
34186800:	d06f      	beq.n	341868e2 <RCCEx_GetI2CCLKFreq+0x106>
34186802:	d843      	bhi.n	3418688c <RCCEx_GetI2CCLKFreq+0xb0>
34186804:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186808:	4298      	cmp	r0, r3
3418680a:	d07a      	beq.n	34186902 <RCCEx_GetI2CCLKFreq+0x126>
3418680c:	d864      	bhi.n	341868d8 <RCCEx_GetI2CCLKFreq+0xfc>
3418680e:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186812:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186816:	429a      	cmp	r2, r3
34186818:	d073      	beq.n	34186902 <RCCEx_GetI2CCLKFreq+0x126>
3418681a:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
3418681e:	4298      	cmp	r0, r3
34186820:	d06f      	beq.n	34186902 <RCCEx_GetI2CCLKFreq+0x126>
34186822:	2000      	movs	r0, #0
34186824:	bd10      	pop	{r4, pc}
34186826:	4b50      	ldr	r3, [pc, #320]	@ (34186968 <RCCEx_GetI2CCLKFreq+0x18c>)
34186828:	4298      	cmp	r0, r3
3418682a:	d063      	beq.n	341868f4 <RCCEx_GetI2CCLKFreq+0x118>
3418682c:	d817      	bhi.n	3418685e <RCCEx_GetI2CCLKFreq+0x82>
3418682e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186832:	4298      	cmp	r0, r3
34186834:	d008      	beq.n	34186848 <RCCEx_GetI2CCLKFreq+0x6c>
34186836:	d858      	bhi.n	341868ea <RCCEx_GetI2CCLKFreq+0x10e>
34186838:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418683c:	4298      	cmp	r0, r3
3418683e:	d003      	beq.n	34186848 <RCCEx_GetI2CCLKFreq+0x6c>
34186840:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186844:	4298      	cmp	r0, r3
34186846:	d1ec      	bne.n	34186822 <RCCEx_GetI2CCLKFreq+0x46>
34186848:	4b44      	ldr	r3, [pc, #272]	@ (3418695c <RCCEx_GetI2CCLKFreq+0x180>)
3418684a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418684e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186852:	d0e7      	beq.n	34186824 <RCCEx_GetI2CCLKFreq+0x48>
34186854:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186858:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
3418685c:	e02c      	b.n	341868b8 <RCCEx_GetI2CCLKFreq+0xdc>
3418685e:	4b43      	ldr	r3, [pc, #268]	@ (3418696c <RCCEx_GetI2CCLKFreq+0x190>)
34186860:	4298      	cmp	r0, r3
34186862:	d008      	beq.n	34186876 <RCCEx_GetI2CCLKFreq+0x9a>
34186864:	d859      	bhi.n	3418691a <RCCEx_GetI2CCLKFreq+0x13e>
34186866:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
3418686a:	4298      	cmp	r0, r3
3418686c:	d042      	beq.n	341868f4 <RCCEx_GetI2CCLKFreq+0x118>
3418686e:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186872:	4298      	cmp	r0, r3
34186874:	d1d5      	bne.n	34186822 <RCCEx_GetI2CCLKFreq+0x46>
34186876:	4b39      	ldr	r3, [pc, #228]	@ (3418695c <RCCEx_GetI2CCLKFreq+0x180>)
34186878:	6858      	ldr	r0, [r3, #4]
3418687a:	f010 0008 	ands.w	r0, r0, #8
3418687e:	d0d1      	beq.n	34186824 <RCCEx_GetI2CCLKFreq+0x48>
34186880:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186882:	483b      	ldr	r0, [pc, #236]	@ (34186970 <RCCEx_GetI2CCLKFreq+0x194>)
34186884:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186888:	40d8      	lsrs	r0, r3
3418688a:	bd10      	pop	{r4, pc}
3418688c:	4b39      	ldr	r3, [pc, #228]	@ (34186974 <RCCEx_GetI2CCLKFreq+0x198>)
3418688e:	4298      	cmp	r0, r3
34186890:	d008      	beq.n	341868a4 <RCCEx_GetI2CCLKFreq+0xc8>
34186892:	d849      	bhi.n	34186928 <RCCEx_GetI2CCLKFreq+0x14c>
34186894:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186898:	4298      	cmp	r0, r3
3418689a:	d022      	beq.n	341868e2 <RCCEx_GetI2CCLKFreq+0x106>
3418689c:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
341868a0:	4298      	cmp	r0, r3
341868a2:	d1be      	bne.n	34186822 <RCCEx_GetI2CCLKFreq+0x46>
341868a4:	4b2d      	ldr	r3, [pc, #180]	@ (3418695c <RCCEx_GetI2CCLKFreq+0x180>)
341868a6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341868aa:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
341868ae:	d0b9      	beq.n	34186824 <RCCEx_GetI2CCLKFreq+0x48>
341868b0:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
341868b4:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
341868b8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341868bc:	f3c0 4007 	ubfx	r0, r0, #16, #8
341868c0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341868c4:	f100 0401 	add.w	r4, r0, #1
341868c8:	d043      	beq.n	34186952 <RCCEx_GetI2CCLKFreq+0x176>
341868ca:	d839      	bhi.n	34186940 <RCCEx_GetI2CCLKFreq+0x164>
341868cc:	b39b      	cbz	r3, 34186936 <RCCEx_GetI2CCLKFreq+0x15a>
341868ce:	f7fe fda1 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341868d2:	fbb0 f0f4 	udiv	r0, r0, r4
341868d6:	bd10      	pop	{r4, pc}
341868d8:	4b27      	ldr	r3, [pc, #156]	@ (34186978 <RCCEx_GetI2CCLKFreq+0x19c>)
341868da:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341868de:	4298      	cmp	r0, r3
341868e0:	d19f      	bne.n	34186822 <RCCEx_GetI2CCLKFreq+0x46>
341868e2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868e6:	f7fe bfc3 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
341868ea:	4b24      	ldr	r3, [pc, #144]	@ (3418697c <RCCEx_GetI2CCLKFreq+0x1a0>)
341868ec:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341868f0:	4298      	cmp	r0, r3
341868f2:	d196      	bne.n	34186822 <RCCEx_GetI2CCLKFreq+0x46>
341868f4:	4b19      	ldr	r3, [pc, #100]	@ (3418695c <RCCEx_GetI2CCLKFreq+0x180>)
341868f6:	6858      	ldr	r0, [r3, #4]
341868f8:	f010 0004 	ands.w	r0, r0, #4
341868fc:	bf18      	it	ne
341868fe:	4820      	ldrne	r0, [pc, #128]	@ (34186980 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186900:	bd10      	pop	{r4, pc}
34186902:	f7fc fc49 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34186906:	4b15      	ldr	r3, [pc, #84]	@ (3418695c <RCCEx_GetI2CCLKFreq+0x180>)
34186908:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418690a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418690c:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186910:	f003 0307 	and.w	r3, r3, #7
34186914:	40d0      	lsrs	r0, r2
34186916:	40d8      	lsrs	r0, r3
34186918:	bd10      	pop	{r4, pc}
3418691a:	4b1a      	ldr	r3, [pc, #104]	@ (34186984 <RCCEx_GetI2CCLKFreq+0x1a8>)
3418691c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186920:	4298      	cmp	r0, r3
34186922:	f47f af7e 	bne.w	34186822 <RCCEx_GetI2CCLKFreq+0x46>
34186926:	e7a6      	b.n	34186876 <RCCEx_GetI2CCLKFreq+0x9a>
34186928:	4b17      	ldr	r3, [pc, #92]	@ (34186988 <RCCEx_GetI2CCLKFreq+0x1ac>)
3418692a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418692e:	4298      	cmp	r0, r3
34186930:	f47f af77 	bne.w	34186822 <RCCEx_GetI2CCLKFreq+0x46>
34186934:	e7b6      	b.n	341868a4 <RCCEx_GetI2CCLKFreq+0xc8>
34186936:	f7fe fcb3 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
3418693a:	fbb0 f0f4 	udiv	r0, r0, r4
3418693e:	bd10      	pop	{r4, pc}
34186940:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186944:	f47f af6d 	bne.w	34186822 <RCCEx_GetI2CCLKFreq+0x46>
34186948:	f7fe fed8 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
3418694c:	fbb0 f0f4 	udiv	r0, r0, r4
34186950:	bd10      	pop	{r4, pc}
34186952:	f7fe fe19 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34186956:	fbb0 f0f4 	udiv	r0, r0, r4
3418695a:	bd10      	pop	{r4, pc}
3418695c:	56028000 	.word	0x56028000
34186960:	0703000c 	.word	0x0703000c
34186964:	0701080c 	.word	0x0701080c
34186968:	0704080c 	.word	0x0704080c
3418696c:	0705040c 	.word	0x0705040c
34186970:	03d09000 	.word	0x03d09000
34186974:	0702040c 	.word	0x0702040c
34186978:	0701000c 	.word	0x0701000c
3418697c:	0704000c 	.word	0x0704000c
34186980:	003d0900 	.word	0x003d0900
34186984:	0705080c 	.word	0x0705080c
34186988:	0702080c 	.word	0x0702080c

3418698c <RCCEx_GetLPTIMCLKFreq>:
3418698c:	b538      	push	{r3, r4, r5, lr}
3418698e:	2307      	movs	r3, #7
34186990:	4c73      	ldr	r4, [pc, #460]	@ (34186b60 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186992:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186996:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
3418699a:	4093      	lsls	r3, r2
3418699c:	402b      	ands	r3, r5
3418699e:	4971      	ldr	r1, [pc, #452]	@ (34186b64 <RCCEx_GetLPTIMCLKFreq+0x1d8>)
341869a0:	40d3      	lsrs	r3, r2
341869a2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341869a6:	4288      	cmp	r0, r1
341869a8:	d02e      	beq.n	34186a08 <RCCEx_GetLPTIMCLKFreq+0x7c>
341869aa:	d812      	bhi.n	341869d2 <RCCEx_GetLPTIMCLKFreq+0x46>
341869ac:	4b6e      	ldr	r3, [pc, #440]	@ (34186b68 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
341869ae:	4298      	cmp	r0, r3
341869b0:	d076      	beq.n	34186aa0 <RCCEx_GetLPTIMCLKFreq+0x114>
341869b2:	d846      	bhi.n	34186a42 <RCCEx_GetLPTIMCLKFreq+0xb6>
341869b4:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341869b8:	4298      	cmp	r0, r3
341869ba:	d17d      	bne.n	34186ab8 <RCCEx_GetLPTIMCLKFreq+0x12c>
341869bc:	f7fc fbec 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341869c0:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341869c2:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341869c4:	f3c2 5202 	ubfx	r2, r2, #20, #3
341869c8:	40d0      	lsrs	r0, r2
341869ca:	f003 0307 	and.w	r3, r3, #7
341869ce:	40d8      	lsrs	r0, r3
341869d0:	bd38      	pop	{r3, r4, r5, pc}
341869d2:	4b66      	ldr	r3, [pc, #408]	@ (34186b6c <RCCEx_GetLPTIMCLKFreq+0x1e0>)
341869d4:	4298      	cmp	r0, r3
341869d6:	f000 809a 	beq.w	34186b0e <RCCEx_GetLPTIMCLKFreq+0x182>
341869da:	d846      	bhi.n	34186a6a <RCCEx_GetLPTIMCLKFreq+0xde>
341869dc:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
341869e0:	4298      	cmp	r0, r3
341869e2:	f000 808e 	beq.w	34186b02 <RCCEx_GetLPTIMCLKFreq+0x176>
341869e6:	f200 8081 	bhi.w	34186aec <RCCEx_GetLPTIMCLKFreq+0x160>
341869ea:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341869ee:	4298      	cmp	r0, r3
341869f0:	f000 8087 	beq.w	34186b02 <RCCEx_GetLPTIMCLKFreq+0x176>
341869f4:	f200 809c 	bhi.w	34186b30 <RCCEx_GetLPTIMCLKFreq+0x1a4>
341869f8:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341869fc:	4298      	cmp	r0, r3
341869fe:	d003      	beq.n	34186a08 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186a00:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186a04:	4298      	cmp	r0, r3
34186a06:	d13f      	bne.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186a08:	4b55      	ldr	r3, [pc, #340]	@ (34186b60 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186a0a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186a0e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186a12:	d0dd      	beq.n	341869d0 <RCCEx_GetLPTIMCLKFreq+0x44>
34186a14:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186a18:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186a1c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186a20:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186a24:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186a28:	f100 0401 	add.w	r4, r0, #1
34186a2c:	f000 8092 	beq.w	34186b54 <RCCEx_GetLPTIMCLKFreq+0x1c8>
34186a30:	d876      	bhi.n	34186b20 <RCCEx_GetLPTIMCLKFreq+0x194>
34186a32:	2b00      	cmp	r3, #0
34186a34:	f000 8089 	beq.w	34186b4a <RCCEx_GetLPTIMCLKFreq+0x1be>
34186a38:	f7fe fcec 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34186a3c:	fbb0 f0f4 	udiv	r0, r0, r4
34186a40:	bd38      	pop	{r3, r4, r5, pc}
34186a42:	4b4b      	ldr	r3, [pc, #300]	@ (34186b70 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
34186a44:	4298      	cmp	r0, r3
34186a46:	d00c      	beq.n	34186a62 <RCCEx_GetLPTIMCLKFreq+0xd6>
34186a48:	d920      	bls.n	34186a8c <RCCEx_GetLPTIMCLKFreq+0x100>
34186a4a:	4b4a      	ldr	r3, [pc, #296]	@ (34186b74 <RCCEx_GetLPTIMCLKFreq+0x1e8>)
34186a4c:	4298      	cmp	r0, r3
34186a4e:	d0db      	beq.n	34186a08 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186a50:	d872      	bhi.n	34186b38 <RCCEx_GetLPTIMCLKFreq+0x1ac>
34186a52:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186a56:	4298      	cmp	r0, r3
34186a58:	d003      	beq.n	34186a62 <RCCEx_GetLPTIMCLKFreq+0xd6>
34186a5a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186a5e:	4298      	cmp	r0, r3
34186a60:	d112      	bne.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186a62:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186a66:	f7fe bf03 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186a6a:	4b43      	ldr	r3, [pc, #268]	@ (34186b78 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
34186a6c:	4298      	cmp	r0, r3
34186a6e:	d035      	beq.n	34186adc <RCCEx_GetLPTIMCLKFreq+0x150>
34186a70:	d82b      	bhi.n	34186aca <RCCEx_GetLPTIMCLKFreq+0x13e>
34186a72:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186a76:	4298      	cmp	r0, r3
34186a78:	d049      	beq.n	34186b0e <RCCEx_GetLPTIMCLKFreq+0x182>
34186a7a:	d862      	bhi.n	34186b42 <RCCEx_GetLPTIMCLKFreq+0x1b6>
34186a7c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186a80:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186a84:	4298      	cmp	r0, r3
34186a86:	d042      	beq.n	34186b0e <RCCEx_GetLPTIMCLKFreq+0x182>
34186a88:	2000      	movs	r0, #0
34186a8a:	bd38      	pop	{r3, r4, r5, pc}
34186a8c:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186a90:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186a94:	429a      	cmp	r2, r3
34186a96:	d0e4      	beq.n	34186a62 <RCCEx_GetLPTIMCLKFreq+0xd6>
34186a98:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186a9c:	4298      	cmp	r0, r3
34186a9e:	d1f3      	bne.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186aa0:	f7fc fb7a 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34186aa4:	4b2e      	ldr	r3, [pc, #184]	@ (34186b60 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186aa6:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186aa8:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186aaa:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186aae:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186ab2:	40d0      	lsrs	r0, r2
34186ab4:	40d8      	lsrs	r0, r3
34186ab6:	bd38      	pop	{r3, r4, r5, pc}
34186ab8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186abc:	4298      	cmp	r0, r3
34186abe:	d0ef      	beq.n	34186aa0 <RCCEx_GetLPTIMCLKFreq+0x114>
34186ac0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186ac4:	4298      	cmp	r0, r3
34186ac6:	d0eb      	beq.n	34186aa0 <RCCEx_GetLPTIMCLKFreq+0x114>
34186ac8:	e7de      	b.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186aca:	4b2c      	ldr	r3, [pc, #176]	@ (34186b7c <RCCEx_GetLPTIMCLKFreq+0x1f0>)
34186acc:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186ad0:	429a      	cmp	r2, r3
34186ad2:	d003      	beq.n	34186adc <RCCEx_GetLPTIMCLKFreq+0x150>
34186ad4:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186ad8:	4298      	cmp	r0, r3
34186ada:	d1d5      	bne.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186adc:	f7fc fb5c 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34186ae0:	4b1f      	ldr	r3, [pc, #124]	@ (34186b60 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186ae2:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186ae4:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186ae8:	40d8      	lsrs	r0, r3
34186aea:	bd38      	pop	{r3, r4, r5, pc}
34186aec:	4b24      	ldr	r3, [pc, #144]	@ (34186b80 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
34186aee:	4298      	cmp	r0, r3
34186af0:	d007      	beq.n	34186b02 <RCCEx_GetLPTIMCLKFreq+0x176>
34186af2:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
34186af6:	4298      	cmp	r0, r3
34186af8:	d009      	beq.n	34186b0e <RCCEx_GetLPTIMCLKFreq+0x182>
34186afa:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186afe:	4298      	cmp	r0, r3
34186b00:	d1c2      	bne.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186b02:	4b17      	ldr	r3, [pc, #92]	@ (34186b60 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186b04:	6858      	ldr	r0, [r3, #4]
34186b06:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186b0a:	03c0      	lsls	r0, r0, #15
34186b0c:	bd38      	pop	{r3, r4, r5, pc}
34186b0e:	4b14      	ldr	r3, [pc, #80]	@ (34186b60 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186b10:	685b      	ldr	r3, [r3, #4]
34186b12:	f013 0f01 	tst.w	r3, #1
34186b16:	bf14      	ite	ne
34186b18:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186b1c:	2000      	moveq	r0, #0
34186b1e:	bd38      	pop	{r3, r4, r5, pc}
34186b20:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186b24:	d1b0      	bne.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186b26:	f7fe fde9 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34186b2a:	fbb0 f0f4 	udiv	r0, r0, r4
34186b2e:	bd38      	pop	{r3, r4, r5, pc}
34186b30:	4b14      	ldr	r3, [pc, #80]	@ (34186b84 <RCCEx_GetLPTIMCLKFreq+0x1f8>)
34186b32:	4298      	cmp	r0, r3
34186b34:	d0e5      	beq.n	34186b02 <RCCEx_GetLPTIMCLKFreq+0x176>
34186b36:	e7a7      	b.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186b38:	4b13      	ldr	r3, [pc, #76]	@ (34186b88 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
34186b3a:	4298      	cmp	r0, r3
34186b3c:	f43f af64 	beq.w	34186a08 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186b40:	e7a2      	b.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186b42:	4b12      	ldr	r3, [pc, #72]	@ (34186b8c <RCCEx_GetLPTIMCLKFreq+0x200>)
34186b44:	4298      	cmp	r0, r3
34186b46:	d0c9      	beq.n	34186adc <RCCEx_GetLPTIMCLKFreq+0x150>
34186b48:	e79e      	b.n	34186a88 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186b4a:	f7fe fba9 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34186b4e:	fbb0 f0f4 	udiv	r0, r0, r4
34186b52:	bd38      	pop	{r3, r4, r5, pc}
34186b54:	f7fe fd18 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34186b58:	fbb0 f0f4 	udiv	r0, r0, r4
34186b5c:	bd38      	pop	{r3, r4, r5, pc}
34186b5e:	bf00      	nop
34186b60:	56028000 	.word	0x56028000
34186b64:	0702102c 	.word	0x0702102c
34186b68:	0700142c 	.word	0x0700142c
34186b6c:	07040c2c 	.word	0x07040c2c
34186b70:	0701102c 	.word	0x0701102c
34186b74:	0702082c 	.word	0x0702082c
34186b78:	07050c2c 	.word	0x07050c2c
34186b7c:	0705102c 	.word	0x0705102c
34186b80:	0703182c 	.word	0x0703182c
34186b84:	07030c2c 	.word	0x07030c2c
34186b88:	07020c2c 	.word	0x07020c2c
34186b8c:	0705082c 	.word	0x0705082c

34186b90 <HAL_RCCEx_GetPeriphCLKFreq>:
34186b90:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
34186b94:	430b      	orrs	r3, r1
34186b96:	f000 840d 	beq.w	341873b4 <HAL_RCCEx_GetPeriphCLKFreq+0x824>
34186b9a:	4bc2      	ldr	r3, [pc, #776]	@ (34186ea4 <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
34186b9c:	4298      	cmp	r0, r3
34186b9e:	f171 0300 	sbcs.w	r3, r1, #0
34186ba2:	d333      	bcc.n	34186c0c <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
34186ba4:	2300      	movs	r3, #0
34186ba6:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
34186baa:	4291      	cmp	r1, r2
34186bac:	bf08      	it	eq
34186bae:	4298      	cmpeq	r0, r3
34186bb0:	f000 8357 	beq.w	34187262 <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
34186bb4:	4283      	cmp	r3, r0
34186bb6:	418a      	sbcs	r2, r1
34186bb8:	d374      	bcc.n	34186ca4 <HAL_RCCEx_GetPeriphCLKFreq+0x114>
34186bba:	2210      	movs	r2, #16
34186bbc:	4291      	cmp	r1, r2
34186bbe:	bf08      	it	eq
34186bc0:	4298      	cmpeq	r0, r3
34186bc2:	f000 83f4 	beq.w	341873ae <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
34186bc6:	4283      	cmp	r3, r0
34186bc8:	418a      	sbcs	r2, r1
34186bca:	f080 80d2 	bcs.w	34186d72 <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
34186bce:	f44f 7200 	mov.w	r2, #512	@ 0x200
34186bd2:	4291      	cmp	r1, r2
34186bd4:	bf08      	it	eq
34186bd6:	4298      	cmpeq	r0, r3
34186bd8:	f000 83f7 	beq.w	341873ca <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
34186bdc:	4283      	cmp	r3, r0
34186bde:	418a      	sbcs	r2, r1
34186be0:	f0c0 81b6 	bcc.w	34186f50 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
34186be4:	2940      	cmp	r1, #64	@ 0x40
34186be6:	bf08      	it	eq
34186be8:	4298      	cmpeq	r0, r3
34186bea:	f000 814d 	beq.w	34186e88 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
34186bee:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
34186bf2:	bf08      	it	eq
34186bf4:	4298      	cmpeq	r0, r3
34186bf6:	f000 8376 	beq.w	341872e6 <HAL_RCCEx_GetPeriphCLKFreq+0x756>
34186bfa:	2300      	movs	r3, #0
34186bfc:	2920      	cmp	r1, #32
34186bfe:	bf08      	it	eq
34186c00:	4298      	cmpeq	r0, r3
34186c02:	f040 83e9 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186c06:	48a8      	ldr	r0, [pc, #672]	@ (34186ea8 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186c08:	f7ff baa8 	b.w	3418615c <RCCEx_GetSPICLKFreq>
34186c0c:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
34186c10:	430b      	orrs	r3, r1
34186c12:	f000 8399 	beq.w	34187348 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
34186c16:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
34186c1a:	f171 0300 	sbcs.w	r3, r1, #0
34186c1e:	b510      	push	{r4, lr}
34186c20:	d26b      	bcs.n	34186cfa <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
34186c22:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
34186c26:	430b      	orrs	r3, r1
34186c28:	f000 8391 	beq.w	3418734e <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
34186c2c:	f240 2301 	movw	r3, #513	@ 0x201
34186c30:	4298      	cmp	r0, r3
34186c32:	f171 0300 	sbcs.w	r3, r1, #0
34186c36:	f0c0 808a 	bcc.w	34186d4e <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
34186c3a:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
34186c3e:	430b      	orrs	r3, r1
34186c40:	f000 8349 	beq.w	341872d6 <HAL_RCCEx_GetPeriphCLKFreq+0x746>
34186c44:	f242 0301 	movw	r3, #8193	@ 0x2001
34186c48:	4298      	cmp	r0, r3
34186c4a:	f171 0300 	sbcs.w	r3, r1, #0
34186c4e:	f080 815d 	bcs.w	34186f0c <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
34186c52:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
34186c56:	430b      	orrs	r3, r1
34186c58:	f000 8144 	beq.w	34186ee4 <HAL_RCCEx_GetPeriphCLKFreq+0x354>
34186c5c:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
34186c60:	430b      	orrs	r3, r1
34186c62:	f000 8333 	beq.w	341872cc <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
34186c66:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
34186c6a:	4308      	orrs	r0, r1
34186c6c:	bf18      	it	ne
34186c6e:	2000      	movne	r0, #0
34186c70:	d117      	bne.n	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186c72:	4c8e      	ldr	r4, [pc, #568]	@ (34186eac <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186c74:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
34186c78:	f003 0303 	and.w	r3, r3, #3
34186c7c:	2b02      	cmp	r3, #2
34186c7e:	f000 84ba 	beq.w	341875f6 <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
34186c82:	2b03      	cmp	r3, #3
34186c84:	f000 8496 	beq.w	341875b4 <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
34186c88:	2b01      	cmp	r3, #1
34186c8a:	f000 80d9 	beq.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186c8e:	f7fc fa83 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34186c92:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186c94:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186c96:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186c9a:	40d0      	lsrs	r0, r2
34186c9c:	f003 0307 	and.w	r3, r3, #7
34186ca0:	40d8      	lsrs	r0, r3
34186ca2:	bd10      	pop	{r4, pc}
34186ca4:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
34186ca8:	4291      	cmp	r1, r2
34186caa:	bf08      	it	eq
34186cac:	4298      	cmpeq	r0, r3
34186cae:	f000 836b 	beq.w	34187388 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
34186cb2:	4283      	cmp	r3, r0
34186cb4:	418a      	sbcs	r2, r1
34186cb6:	d379      	bcc.n	34186dac <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
34186cb8:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
34186cbc:	4291      	cmp	r1, r2
34186cbe:	bf08      	it	eq
34186cc0:	4298      	cmpeq	r0, r3
34186cc2:	f000 830d 	beq.w	341872e0 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
34186cc6:	4283      	cmp	r3, r0
34186cc8:	418a      	sbcs	r2, r1
34186cca:	f0c0 815d 	bcc.w	34186f88 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
34186cce:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
34186cd2:	bf08      	it	eq
34186cd4:	4298      	cmpeq	r0, r3
34186cd6:	f000 80da 	beq.w	34186e8e <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
34186cda:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
34186cde:	bf08      	it	eq
34186ce0:	4298      	cmpeq	r0, r3
34186ce2:	f000 836a 	beq.w	341873ba <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
34186ce6:	2300      	movs	r3, #0
34186ce8:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
34186cec:	bf08      	it	eq
34186cee:	4298      	cmpeq	r0, r3
34186cf0:	f040 8372 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186cf4:	486e      	ldr	r0, [pc, #440]	@ (34186eb0 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
34186cf6:	f7fe bfc5 	b.w	34185c84 <RCCEx_GetUSARTCLKFreq>
34186cfa:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
34186cfe:	430b      	orrs	r3, r1
34186d00:	f000 8301 	beq.w	34187306 <HAL_RCCEx_GetPeriphCLKFreq+0x776>
34186d04:	4b6b      	ldr	r3, [pc, #428]	@ (34186eb4 <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
34186d06:	4298      	cmp	r0, r3
34186d08:	f171 0300 	sbcs.w	r3, r1, #0
34186d0c:	d26e      	bcs.n	34186dec <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
34186d0e:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
34186d12:	430b      	orrs	r3, r1
34186d14:	f000 82a0 	beq.w	34187258 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
34186d18:	4b67      	ldr	r3, [pc, #412]	@ (34186eb8 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
34186d1a:	4298      	cmp	r0, r3
34186d1c:	f171 0300 	sbcs.w	r3, r1, #0
34186d20:	f080 8105 	bcs.w	34186f2e <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
34186d24:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
34186d28:	430b      	orrs	r3, r1
34186d2a:	f000 80b3 	beq.w	34186e94 <HAL_RCCEx_GetPeriphCLKFreq+0x304>
34186d2e:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
34186d32:	430b      	orrs	r3, r1
34186d34:	f000 825f 	beq.w	341871f6 <HAL_RCCEx_GetPeriphCLKFreq+0x666>
34186d38:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
34186d3c:	4308      	orrs	r0, r1
34186d3e:	bf18      	it	ne
34186d40:	2000      	movne	r0, #0
34186d42:	d1ae      	bne.n	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186d44:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d48:	485c      	ldr	r0, [pc, #368]	@ (34186ebc <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
34186d4a:	f7ff bc33 	b.w	341865b4 <RCCEx_GetI3CCLKFreq>
34186d4e:	1e43      	subs	r3, r0, #1
34186d50:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
34186d54:	2b20      	cmp	r3, #32
34186d56:	f172 0200 	sbcs.w	r2, r2, #0
34186d5a:	f080 8630 	bcs.w	341879be <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
34186d5e:	3801      	subs	r0, #1
34186d60:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
34186d64:	2b20      	cmp	r3, #32
34186d66:	f171 0100 	sbcs.w	r1, r1, #0
34186d6a:	f0c0 811c 	bcc.w	34186fa6 <HAL_RCCEx_GetPeriphCLKFreq+0x416>
34186d6e:	2000      	movs	r0, #0
34186d70:	bd10      	pop	{r4, pc}
34186d72:	2202      	movs	r2, #2
34186d74:	4291      	cmp	r1, r2
34186d76:	bf08      	it	eq
34186d78:	4298      	cmpeq	r0, r3
34186d7a:	f000 82a4 	beq.w	341872c6 <HAL_RCCEx_GetPeriphCLKFreq+0x736>
34186d7e:	4283      	cmp	r3, r0
34186d80:	418a      	sbcs	r2, r1
34186d82:	f0c0 80f4 	bcc.w	34186f6e <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
34186d86:	4299      	cmp	r1, r3
34186d88:	bf08      	it	eq
34186d8a:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
34186d8e:	f000 8086 	beq.w	34186e9e <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
34186d92:	2901      	cmp	r1, #1
34186d94:	bf08      	it	eq
34186d96:	4298      	cmpeq	r0, r3
34186d98:	f000 82b0 	beq.w	341872fc <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
34186d9c:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
34186da0:	4308      	orrs	r0, r1
34186da2:	f040 8319 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186da6:	4846      	ldr	r0, [pc, #280]	@ (34186ec0 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
34186da8:	f7ff bca4 	b.w	341866f4 <RCCEx_GetSDMMCCLKFreq>
34186dac:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
34186db0:	4291      	cmp	r1, r2
34186db2:	bf08      	it	eq
34186db4:	4298      	cmpeq	r0, r3
34186db6:	f000 82f7 	beq.w	341873a8 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
34186dba:	4283      	cmp	r3, r0
34186dbc:	418a      	sbcs	r2, r1
34186dbe:	d354      	bcc.n	34186e6a <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
34186dc0:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
34186dc4:	bf08      	it	eq
34186dc6:	4298      	cmpeq	r0, r3
34186dc8:	d00d      	beq.n	34186de6 <HAL_RCCEx_GetPeriphCLKFreq+0x256>
34186dca:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
34186dce:	bf08      	it	eq
34186dd0:	4298      	cmpeq	r0, r3
34186dd2:	f040 8301 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186dd6:	4a35      	ldr	r2, [pc, #212]	@ (34186eac <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186dd8:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34186ddc:	f3c3 6300 	ubfx	r3, r3, #24, #1
34186de0:	2b00      	cmp	r3, #0
34186de2:	f040 82d7 	bne.w	34187394 <HAL_RCCEx_GetPeriphCLKFreq+0x804>
34186de6:	4837      	ldr	r0, [pc, #220]	@ (34186ec4 <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
34186de8:	f7fe bed0 	b.w	34185b8c <RCCEx_GetOTGPHYCLKFreq>
34186dec:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
34186df0:	430b      	orrs	r3, r1
34186df2:	f000 823c 	beq.w	3418726e <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
34186df6:	4b34      	ldr	r3, [pc, #208]	@ (34186ec8 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
34186df8:	4298      	cmp	r0, r3
34186dfa:	f171 0300 	sbcs.w	r3, r1, #0
34186dfe:	d223      	bcs.n	34186e48 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
34186e00:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
34186e04:	430b      	orrs	r3, r1
34186e06:	f000 81fb 	beq.w	34187200 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
34186e0a:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
34186e0e:	4308      	orrs	r0, r1
34186e10:	bf18      	it	ne
34186e12:	2000      	movne	r0, #0
34186e14:	f47f af45 	bne.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186e18:	4c24      	ldr	r4, [pc, #144]	@ (34186eac <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186e1a:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34186e1e:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
34186e22:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
34186e26:	f000 8579 	beq.w	3418791c <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
34186e2a:	f200 82fd 	bhi.w	34187428 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
34186e2e:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
34186e32:	f000 8539 	beq.w	341878a8 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
34186e36:	f200 84be 	bhi.w	341877b6 <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
34186e3a:	2b00      	cmp	r3, #0
34186e3c:	f000 857b 	beq.w	34187936 <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
34186e40:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186e44:	f7fe bd14 	b.w	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186e48:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
34186e4c:	430b      	orrs	r3, r1
34186e4e:	f000 8223 	beq.w	34187298 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
34186e52:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
34186e56:	4308      	orrs	r0, r1
34186e58:	bf18      	it	ne
34186e5a:	2000      	movne	r0, #0
34186e5c:	f47f af21 	bne.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186e60:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186e64:	4819      	ldr	r0, [pc, #100]	@ (34186ecc <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
34186e66:	f7ff bae5 	b.w	34186434 <RCCEx_GetSAICLKFreq>
34186e6a:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
34186e6e:	bf08      	it	eq
34186e70:	4298      	cmpeq	r0, r3
34186e72:	f000 81f9 	beq.w	34187268 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
34186e76:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
34186e7a:	bf08      	it	eq
34186e7c:	4298      	cmpeq	r0, r3
34186e7e:	f040 82ab 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186e82:	4813      	ldr	r0, [pc, #76]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
34186e84:	f7fe bdf8 	b.w	34185a78 <RCCEx_GetXSPICLKFreq>
34186e88:	4812      	ldr	r0, [pc, #72]	@ (34186ed4 <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
34186e8a:	f7ff b967 	b.w	3418615c <RCCEx_GetSPICLKFreq>
34186e8e:	4812      	ldr	r0, [pc, #72]	@ (34186ed8 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
34186e90:	f7ff b82c 	b.w	34185eec <RCCEx_GetUARTCLKFreq>
34186e94:	4811      	ldr	r0, [pc, #68]	@ (34186edc <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
34186e96:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186e9a:	f7ff bd77 	b.w	3418698c <RCCEx_GetLPTIMCLKFreq>
34186e9e:	4810      	ldr	r0, [pc, #64]	@ (34186ee0 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
34186ea0:	f7ff bc28 	b.w	341866f4 <RCCEx_GetSDMMCCLKFreq>
34186ea4:	20000001 	.word	0x20000001
34186ea8:	07001420 	.word	0x07001420
34186eac:	56028000 	.word	0x56028000
34186eb0:	07001430 	.word	0x07001430
34186eb4:	00800001 	.word	0x00800001
34186eb8:	00100001 	.word	0x00100001
34186ebc:	0700140c 	.word	0x0700140c
34186ec0:	0300001c 	.word	0x0300001c
34186ec4:	03001414 	.word	0x03001414
34186ec8:	04000001 	.word	0x04000001
34186ecc:	07001418 	.word	0x07001418
34186ed0:	03000814 	.word	0x03000814
34186ed4:	07001820 	.word	0x07001820
34186ed8:	07001830 	.word	0x07001830
34186edc:	0700082c 	.word	0x0700082c
34186ee0:	0300041c 	.word	0x0300041c
34186ee4:	4bd3      	ldr	r3, [pc, #844]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186ee6:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
34186eea:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34186eee:	2b20      	cmp	r3, #32
34186ef0:	f000 83be 	beq.w	34187670 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
34186ef4:	f200 82bf 	bhi.w	34187476 <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
34186ef8:	2b00      	cmp	r3, #0
34186efa:	d1a1      	bne.n	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186efc:	f7fc f94c 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34186f00:	4bcc      	ldr	r3, [pc, #816]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186f02:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186f04:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186f08:	40d8      	lsrs	r0, r3
34186f0a:	bd10      	pop	{r4, pc}
34186f0c:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
34186f10:	430b      	orrs	r3, r1
34186f12:	f000 81eb 	beq.w	341872ec <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
34186f16:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
34186f1a:	4308      	orrs	r0, r1
34186f1c:	bf18      	it	ne
34186f1e:	2000      	movne	r0, #0
34186f20:	f47f aebf 	bne.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f24:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186f28:	48c3      	ldr	r0, [pc, #780]	@ (34187238 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
34186f2a:	f7ff bc57 	b.w	341867dc <RCCEx_GetI2CCLKFreq>
34186f2e:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
34186f32:	430b      	orrs	r3, r1
34186f34:	f000 8244 	beq.w	341873c0 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
34186f38:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
34186f3c:	4308      	orrs	r0, r1
34186f3e:	bf18      	it	ne
34186f40:	2000      	movne	r0, #0
34186f42:	f47f aeae 	bne.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f46:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186f4a:	48bc      	ldr	r0, [pc, #752]	@ (3418723c <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
34186f4c:	f7ff bd1e 	b.w	3418698c <RCCEx_GetLPTIMCLKFreq>
34186f50:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
34186f54:	bf08      	it	eq
34186f56:	4298      	cmpeq	r0, r3
34186f58:	f000 81cd 	beq.w	341872f6 <HAL_RCCEx_GetPeriphCLKFreq+0x766>
34186f5c:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
34186f60:	bf08      	it	eq
34186f62:	4298      	cmpeq	r0, r3
34186f64:	f040 8238 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186f68:	48b5      	ldr	r0, [pc, #724]	@ (34187240 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
34186f6a:	f7fe bfbf 	b.w	34185eec <RCCEx_GetUARTCLKFreq>
34186f6e:	2904      	cmp	r1, #4
34186f70:	bf08      	it	eq
34186f72:	4298      	cmpeq	r0, r3
34186f74:	f000 81c4 	beq.w	34187300 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
34186f78:	2908      	cmp	r1, #8
34186f7a:	bf08      	it	eq
34186f7c:	4298      	cmpeq	r0, r3
34186f7e:	f040 822b 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186f82:	48b0      	ldr	r0, [pc, #704]	@ (34187244 <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
34186f84:	f7ff b8ea 	b.w	3418615c <RCCEx_GetSPICLKFreq>
34186f88:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
34186f8c:	bf08      	it	eq
34186f8e:	4298      	cmpeq	r0, r3
34186f90:	f000 821e 	beq.w	341873d0 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
34186f94:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
34186f98:	bf08      	it	eq
34186f9a:	4298      	cmpeq	r0, r3
34186f9c:	f040 821c 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186fa0:	48a9      	ldr	r0, [pc, #676]	@ (34187248 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
34186fa2:	f7fe bdf3 	b.w	34185b8c <RCCEx_GetOTGPHYCLKFreq>
34186fa6:	2b1f      	cmp	r3, #31
34186fa8:	f63f aee1 	bhi.w	34186d6e <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
34186fac:	a201      	add	r2, pc, #4	@ (adr r2, 34186fb4 <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
34186fae:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34186fb2:	bf00      	nop
34186fb4:	341871bd 	.word	0x341871bd
34186fb8:	341870cf 	.word	0x341870cf
34186fbc:	34186d6f 	.word	0x34186d6f
34186fc0:	34186e41 	.word	0x34186e41
34186fc4:	34186d6f 	.word	0x34186d6f
34186fc8:	34186d6f 	.word	0x34186d6f
34186fcc:	34186d6f 	.word	0x34186d6f
34186fd0:	34187091 	.word	0x34187091
34186fd4:	34186d6f 	.word	0x34186d6f
34186fd8:	34186d6f 	.word	0x34186d6f
34186fdc:	34186d6f 	.word	0x34186d6f
34186fe0:	34186d6f 	.word	0x34186d6f
34186fe4:	34186d6f 	.word	0x34186d6f
34186fe8:	34186d6f 	.word	0x34186d6f
34186fec:	34186d6f 	.word	0x34186d6f
34186ff0:	3418705f 	.word	0x3418705f
34186ff4:	34186d6f 	.word	0x34186d6f
34186ff8:	34186d6f 	.word	0x34186d6f
34186ffc:	34186d6f 	.word	0x34186d6f
34187000:	34186d6f 	.word	0x34186d6f
34187004:	34186d6f 	.word	0x34186d6f
34187008:	34186d6f 	.word	0x34186d6f
3418700c:	34186d6f 	.word	0x34186d6f
34187010:	34186d6f 	.word	0x34186d6f
34187014:	34186d6f 	.word	0x34186d6f
34187018:	34186d6f 	.word	0x34186d6f
3418701c:	34186d6f 	.word	0x34186d6f
34187020:	34186d6f 	.word	0x34186d6f
34187024:	34186d6f 	.word	0x34186d6f
34187028:	34186d6f 	.word	0x34186d6f
3418702c:	34186d6f 	.word	0x34186d6f
34187030:	34187035 	.word	0x34187035
34187034:	4c7f      	ldr	r4, [pc, #508]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187036:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
3418703a:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
3418703e:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
34187042:	f000 8334 	beq.w	341876ae <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
34187046:	f200 8247 	bhi.w	341874d8 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
3418704a:	2b00      	cmp	r3, #0
3418704c:	f47f aef8 	bne.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187050:	f7fc f8a2 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34187054:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187056:	f3c3 5302 	ubfx	r3, r3, #20, #3
3418705a:	40d8      	lsrs	r0, r3
3418705c:	bd10      	pop	{r4, pc}
3418705e:	4c75      	ldr	r4, [pc, #468]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187060:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34187064:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34187068:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
3418706c:	f000 833d 	beq.w	341876ea <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
34187070:	f200 823d 	bhi.w	341874ee <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
34187074:	2b00      	cmp	r3, #0
34187076:	f47f aee3 	bne.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418707a:	f7fc f88d 	bl	34183198 <HAL_RCC_GetSysClockFreq>
3418707e:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34187080:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187082:	f3c2 5202 	ubfx	r2, r2, #20, #3
34187086:	40d0      	lsrs	r0, r2
34187088:	f3c3 4302 	ubfx	r3, r3, #16, #3
3418708c:	40d8      	lsrs	r0, r3
3418708e:	bd10      	pop	{r4, pc}
34187090:	4a68      	ldr	r2, [pc, #416]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187092:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
34187096:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
3418709a:	f43f ae02 	beq.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418709e:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
341870a2:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
341870a6:	f3c3 4307 	ubfx	r3, r3, #16, #8
341870aa:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341870ae:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
341870b2:	f103 0401 	add.w	r4, r3, #1
341870b6:	f000 8465 	beq.w	34187984 <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
341870ba:	f200 8352 	bhi.w	34187762 <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
341870be:	2a00      	cmp	r2, #0
341870c0:	f000 844d 	beq.w	3418795e <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
341870c4:	f7fe f9a6 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341870c8:	fbb0 f0f4 	udiv	r0, r0, r4
341870cc:	bd10      	pop	{r4, pc}
341870ce:	4b59      	ldr	r3, [pc, #356]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341870d0:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
341870d4:	f003 0307 	and.w	r3, r3, #7
341870d8:	3b01      	subs	r3, #1
341870da:	2b06      	cmp	r3, #6
341870dc:	f200 85c3 	bhi.w	34187c66 <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
341870e0:	a201      	add	r2, pc, #4	@ (adr r2, 341870e8 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
341870e2:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
341870e6:	bf00      	nop
341870e8:	34186e41 	.word	0x34186e41
341870ec:	34187131 	.word	0x34187131
341870f0:	3418716f 	.word	0x3418716f
341870f4:	34187121 	.word	0x34187121
341870f8:	34187109 	.word	0x34187109
341870fc:	34187105 	.word	0x34187105
34187100:	341871ad 	.word	0x341871ad
34187104:	4851      	ldr	r0, [pc, #324]	@ (3418724c <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
34187106:	bd10      	pop	{r4, pc}
34187108:	4a4a      	ldr	r2, [pc, #296]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418710a:	6853      	ldr	r3, [r2, #4]
3418710c:	f013 0308 	ands.w	r3, r3, #8
34187110:	f000 845d 	beq.w	341879ce <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
34187114:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34187116:	484e      	ldr	r0, [pc, #312]	@ (34187250 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
34187118:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418711c:	40d8      	lsrs	r0, r3
3418711e:	bd10      	pop	{r4, pc}
34187120:	4b44      	ldr	r3, [pc, #272]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187122:	685b      	ldr	r3, [r3, #4]
34187124:	f013 0304 	ands.w	r3, r3, #4
34187128:	f040 8457 	bne.w	341879da <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
3418712c:	4618      	mov	r0, r3
3418712e:	bd10      	pop	{r4, pc}
34187130:	4a40      	ldr	r2, [pc, #256]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187132:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187136:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
3418713a:	f000 843c 	beq.w	341879b6 <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
3418713e:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
34187142:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
34187146:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418714a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418714e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187152:	f100 0401 	add.w	r4, r0, #1
34187156:	f000 855c 	beq.w	34187c12 <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
3418715a:	f200 8513 	bhi.w	34187b84 <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
3418715e:	2b00      	cmp	r3, #0
34187160:	f000 855c 	beq.w	34187c1c <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
34187164:	f7fe f956 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34187168:	fbb0 f0f4 	udiv	r0, r0, r4
3418716c:	bd10      	pop	{r4, pc}
3418716e:	4a31      	ldr	r2, [pc, #196]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187170:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187174:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187178:	f000 841f 	beq.w	341879ba <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
3418717c:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
34187180:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
34187184:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187188:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418718c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187190:	f100 0401 	add.w	r4, r0, #1
34187194:	f000 8521 	beq.w	34187bda <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34187198:	f200 8504 	bhi.w	34187ba4 <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
3418719c:	2b00      	cmp	r3, #0
3418719e:	f000 8551 	beq.w	34187c44 <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
341871a2:	f7fe f937 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341871a6:	fbb0 f0f4 	udiv	r0, r0, r4
341871aa:	bd10      	pop	{r4, pc}
341871ac:	f7fb fff4 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341871b0:	4b20      	ldr	r3, [pc, #128]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341871b2:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341871b4:	f3c3 6301 	ubfx	r3, r3, #24, #2
341871b8:	40d8      	lsrs	r0, r3
341871ba:	bd10      	pop	{r4, pc}
341871bc:	4c1d      	ldr	r4, [pc, #116]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341871be:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
341871c2:	f003 0370 	and.w	r3, r3, #112	@ 0x70
341871c6:	2b40      	cmp	r3, #64	@ 0x40
341871c8:	f000 8367 	beq.w	3418789a <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
341871cc:	f200 8118 	bhi.w	34187400 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
341871d0:	2b20      	cmp	r3, #32
341871d2:	f000 83b7 	beq.w	34187944 <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
341871d6:	f200 82cd 	bhi.w	34187774 <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
341871da:	2b00      	cmp	r3, #0
341871dc:	f000 838b 	beq.w	341878f6 <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
341871e0:	f7fe fb46 	bl	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
341871e4:	4b13      	ldr	r3, [pc, #76]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341871e6:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
341871ea:	f3c3 2307 	ubfx	r3, r3, #8, #8
341871ee:	3301      	adds	r3, #1
341871f0:	fbb0 f0f3 	udiv	r0, r0, r3
341871f4:	bd10      	pop	{r4, pc}
341871f6:	4817      	ldr	r0, [pc, #92]	@ (34187254 <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
341871f8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341871fc:	f7ff bbc6 	b.w	3418698c <RCCEx_GetLPTIMCLKFreq>
34187200:	4b0c      	ldr	r3, [pc, #48]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187202:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
34187206:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
3418720a:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
3418720e:	f000 8210 	beq.w	34187632 <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
34187212:	f200 8120 	bhi.w	34187456 <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
34187216:	2b00      	cmp	r3, #0
34187218:	f47f ae12 	bne.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418721c:	f7fb ffbc 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34187220:	4b04      	ldr	r3, [pc, #16]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187222:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34187224:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187226:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418722a:	f3c3 4302 	ubfx	r3, r3, #16, #3
3418722e:	40d0      	lsrs	r0, r2
34187230:	40d8      	lsrs	r0, r3
34187232:	bd10      	pop	{r4, pc}
34187234:	56028000 	.word	0x56028000
34187238:	07000c0c 	.word	0x07000c0c
3418723c:	0700182c 	.word	0x0700182c
34187240:	07000c30 	.word	0x07000c30
34187244:	07000c20 	.word	0x07000c20
34187248:	03000c14 	.word	0x03000c14
3418724c:	00bb8000 	.word	0x00bb8000
34187250:	03d09000 	.word	0x03d09000
34187254:	07000c2c 	.word	0x07000c2c
34187258:	48c0      	ldr	r0, [pc, #768]	@ (3418755c <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
3418725a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418725e:	f7ff bb95 	b.w	3418698c <RCCEx_GetLPTIMCLKFreq>
34187262:	48bf      	ldr	r0, [pc, #764]	@ (34187560 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
34187264:	f7fe be42 	b.w	34185eec <RCCEx_GetUARTCLKFreq>
34187268:	48be      	ldr	r0, [pc, #760]	@ (34187564 <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
3418726a:	f7fe bc05 	b.w	34185a78 <RCCEx_GetXSPICLKFreq>
3418726e:	4abe      	ldr	r2, [pc, #760]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187270:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34187274:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34187278:	2b20      	cmp	r3, #32
3418727a:	f000 8254 	beq.w	34187726 <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
3418727e:	f200 811c 	bhi.w	341874ba <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
34187282:	2b00      	cmp	r3, #0
34187284:	f47f addc 	bne.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187288:	f7fb ff86 	bl	34183198 <HAL_RCC_GetSysClockFreq>
3418728c:	4bb6      	ldr	r3, [pc, #728]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418728e:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187290:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187294:	40d8      	lsrs	r0, r3
34187296:	bd10      	pop	{r4, pc}
34187298:	4bb3      	ldr	r3, [pc, #716]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418729a:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
3418729e:	f403 7340 	and.w	r3, r3, #768	@ 0x300
341872a2:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
341872a6:	f000 819d 	beq.w	341875e4 <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
341872aa:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
341872ae:	f000 818a 	beq.w	341875c6 <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
341872b2:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
341872b6:	f040 8184 	bne.w	341875c2 <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
341872ba:	4bab      	ldr	r3, [pc, #684]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341872bc:	6858      	ldr	r0, [r3, #4]
341872be:	f3c0 0040 	ubfx	r0, r0, #1, #1
341872c2:	03c0      	lsls	r0, r0, #15
341872c4:	bd10      	pop	{r4, pc}
341872c6:	48a9      	ldr	r0, [pc, #676]	@ (3418756c <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
341872c8:	f7fe bf48 	b.w	3418615c <RCCEx_GetSPICLKFreq>
341872cc:	48a8      	ldr	r0, [pc, #672]	@ (34187570 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
341872ce:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341872d2:	f7ff ba83 	b.w	341867dc <RCCEx_GetI2CCLKFreq>
341872d6:	48a7      	ldr	r0, [pc, #668]	@ (34187574 <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
341872d8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341872dc:	f7ff ba7e 	b.w	341867dc <RCCEx_GetI2CCLKFreq>
341872e0:	48a5      	ldr	r0, [pc, #660]	@ (34187578 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
341872e2:	f7fe be03 	b.w	34185eec <RCCEx_GetUARTCLKFreq>
341872e6:	48a5      	ldr	r0, [pc, #660]	@ (3418757c <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
341872e8:	f7fe bccc 	b.w	34185c84 <RCCEx_GetUSARTCLKFreq>
341872ec:	48a4      	ldr	r0, [pc, #656]	@ (34187580 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
341872ee:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341872f2:	f7ff ba73 	b.w	341867dc <RCCEx_GetI2CCLKFreq>
341872f6:	48a3      	ldr	r0, [pc, #652]	@ (34187584 <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
341872f8:	f7fe bcc4 	b.w	34185c84 <RCCEx_GetUSARTCLKFreq>
341872fc:	f7fe bb48 	b.w	34185990 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34187300:	48a1      	ldr	r0, [pc, #644]	@ (34187588 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
34187302:	f7fe bf2b 	b.w	3418615c <RCCEx_GetSPICLKFreq>
34187306:	4a98      	ldr	r2, [pc, #608]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187308:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
3418730c:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34187310:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34187314:	f000 8273 	beq.w	341877fe <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
34187318:	d860      	bhi.n	341873dc <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
3418731a:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
3418731e:	f43f ad8f 	beq.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187322:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34187326:	f000 829a 	beq.w	3418785e <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
3418732a:	2b00      	cmp	r3, #0
3418732c:	f040 8351 	bne.w	341879d2 <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
34187330:	f7fb ff32 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34187334:	4b8c      	ldr	r3, [pc, #560]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187336:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34187338:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418733a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418733e:	f3c3 3302 	ubfx	r3, r3, #12, #3
34187342:	40d0      	lsrs	r0, r2
34187344:	40d8      	lsrs	r0, r3
34187346:	bd10      	pop	{r4, pc}
34187348:	4890      	ldr	r0, [pc, #576]	@ (3418758c <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
3418734a:	f7ff b933 	b.w	341865b4 <RCCEx_GetI3CCLKFreq>
3418734e:	4c86      	ldr	r4, [pc, #536]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187350:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34187354:	f003 0303 	and.w	r3, r3, #3
34187358:	2b02      	cmp	r3, #2
3418735a:	f000 80dd 	beq.w	34187518 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
3418735e:	2b03      	cmp	r3, #3
34187360:	f000 80d4 	beq.w	3418750c <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
34187364:	2b01      	cmp	r3, #1
34187366:	f000 80f5 	beq.w	34187554 <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
3418736a:	f7fb ff15 	bl	34183198 <HAL_RCC_GetSysClockFreq>
3418736e:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187370:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187374:	40d8      	lsrs	r0, r3
34187376:	4b7c      	ldr	r3, [pc, #496]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187378:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
3418737c:	f3c3 1303 	ubfx	r3, r3, #4, #4
34187380:	3301      	adds	r3, #1
34187382:	fbb0 f0f3 	udiv	r0, r0, r3
34187386:	bd10      	pop	{r4, pc}
34187388:	4a77      	ldr	r2, [pc, #476]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418738a:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
3418738e:	03d9      	lsls	r1, r3, #15
34187390:	f57f ae06 	bpl.w	34186fa0 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
34187394:	6850      	ldr	r0, [r2, #4]
34187396:	f010 0010 	ands.w	r0, r0, #16
3418739a:	d01c      	beq.n	341873d6 <HAL_RCCEx_GetPeriphCLKFreq+0x846>
3418739c:	6d53      	ldr	r3, [r2, #84]	@ 0x54
3418739e:	065b      	lsls	r3, r3, #25
341873a0:	f100 822b 	bmi.w	341877fa <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
341873a4:	487a      	ldr	r0, [pc, #488]	@ (34187590 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
341873a6:	4770      	bx	lr
341873a8:	487a      	ldr	r0, [pc, #488]	@ (34187594 <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
341873aa:	f7fe bb65 	b.w	34185a78 <RCCEx_GetXSPICLKFreq>
341873ae:	487a      	ldr	r0, [pc, #488]	@ (34187598 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
341873b0:	f7fe bed4 	b.w	3418615c <RCCEx_GetSPICLKFreq>
341873b4:	4879      	ldr	r0, [pc, #484]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
341873b6:	f7ff b83d 	b.w	34186434 <RCCEx_GetSAICLKFreq>
341873ba:	4879      	ldr	r0, [pc, #484]	@ (341875a0 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
341873bc:	f7fe bd96 	b.w	34185eec <RCCEx_GetUARTCLKFreq>
341873c0:	4878      	ldr	r0, [pc, #480]	@ (341875a4 <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
341873c2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341873c6:	f7ff bae1 	b.w	3418698c <RCCEx_GetLPTIMCLKFreq>
341873ca:	4877      	ldr	r0, [pc, #476]	@ (341875a8 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
341873cc:	f7fe bc5a 	b.w	34185c84 <RCCEx_GetUSARTCLKFreq>
341873d0:	4876      	ldr	r0, [pc, #472]	@ (341875ac <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
341873d2:	f7fe bc57 	b.w	34185c84 <RCCEx_GetUSARTCLKFreq>
341873d6:	4770      	bx	lr
341873d8:	2000      	movs	r0, #0
341873da:	4770      	bx	lr
341873dc:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
341873e0:	f000 8236 	beq.w	34187850 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
341873e4:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
341873e8:	f000 8227 	beq.w	3418783a <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
341873ec:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
341873f0:	f040 82eb 	bne.w	341879ca <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
341873f4:	4b5c      	ldr	r3, [pc, #368]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341873f6:	6858      	ldr	r0, [r3, #4]
341873f8:	f3c0 0040 	ubfx	r0, r0, #1, #1
341873fc:	03c0      	lsls	r0, r0, #15
341873fe:	bd10      	pop	{r4, pc}
34187400:	2b60      	cmp	r3, #96	@ 0x60
34187402:	f000 8276 	beq.w	341878f2 <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
34187406:	2b70      	cmp	r3, #112	@ 0x70
34187408:	f000 826c 	beq.w	341878e4 <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
3418740c:	2b50      	cmp	r3, #80	@ 0x50
3418740e:	f040 82ce 	bne.w	341879ae <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187412:	6860      	ldr	r0, [r4, #4]
34187414:	f010 0008 	ands.w	r0, r0, #8
34187418:	f43f aee4 	beq.w	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418741c:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
3418741e:	4864      	ldr	r0, [pc, #400]	@ (341875b0 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187420:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187424:	40d8      	lsrs	r0, r3
34187426:	e6dd      	b.n	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187428:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
3418742c:	f000 8295 	beq.w	3418795a <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
34187430:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
34187434:	f000 8278 	beq.w	34187928 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
34187438:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
3418743c:	f040 82d7 	bne.w	341879ee <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
34187440:	6863      	ldr	r3, [r4, #4]
34187442:	f013 0308 	ands.w	r3, r3, #8
34187446:	f000 82d0 	beq.w	341879ea <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
3418744a:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
3418744c:	4858      	ldr	r0, [pc, #352]	@ (341875b0 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
3418744e:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187452:	40d8      	lsrs	r0, r3
34187454:	bd10      	pop	{r4, pc}
34187456:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
3418745a:	f040 8291 	bne.w	34187980 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
3418745e:	4a42      	ldr	r2, [pc, #264]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187460:	6853      	ldr	r3, [r2, #4]
34187462:	f013 0308 	ands.w	r3, r3, #8
34187466:	f000 8289 	beq.w	3418797c <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
3418746a:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418746c:	4850      	ldr	r0, [pc, #320]	@ (341875b0 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
3418746e:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187472:	40d8      	lsrs	r0, r3
34187474:	bd10      	pop	{r4, pc}
34187476:	2b30      	cmp	r3, #48	@ 0x30
34187478:	f040 8293 	bne.w	341879a2 <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
3418747c:	4a3a      	ldr	r2, [pc, #232]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418747e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187482:	f013 0308 	ands.w	r3, r3, #8
34187486:	f000 828a 	beq.w	3418799e <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
3418748a:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
3418748e:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
34187492:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187496:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418749a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418749e:	f100 0401 	add.w	r4, r0, #1
341874a2:	f000 832d 	beq.w	34187b00 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
341874a6:	f200 82d3 	bhi.w	34187a50 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
341874aa:	2b00      	cmp	r3, #0
341874ac:	f000 8348 	beq.w	34187b40 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
341874b0:	f7fd ffb0 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341874b4:	fbb0 f0f4 	udiv	r0, r0, r4
341874b8:	bd10      	pop	{r4, pc}
341874ba:	2b30      	cmp	r3, #48	@ 0x30
341874bc:	f040 8269 	bne.w	34187992 <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
341874c0:	4a29      	ldr	r2, [pc, #164]	@ (34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341874c2:	6853      	ldr	r3, [r2, #4]
341874c4:	f013 0308 	ands.w	r3, r3, #8
341874c8:	f000 8261 	beq.w	3418798e <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
341874cc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341874ce:	4838      	ldr	r0, [pc, #224]	@ (341875b0 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341874d0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341874d4:	40d8      	lsrs	r0, r3
341874d6:	bd10      	pop	{r4, pc}
341874d8:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
341874dc:	f040 825d 	bne.w	3418799a <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
341874e0:	6863      	ldr	r3, [r4, #4]
341874e2:	f013 0310 	ands.w	r3, r3, #16
341874e6:	f040 8256 	bne.w	34187996 <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
341874ea:	4618      	mov	r0, r3
341874ec:	bd10      	pop	{r4, pc}
341874ee:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341874f2:	f040 8241 	bne.w	34187978 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
341874f6:	6863      	ldr	r3, [r4, #4]
341874f8:	f013 0308 	ands.w	r3, r3, #8
341874fc:	f000 823a 	beq.w	34187974 <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
34187500:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34187502:	482b      	ldr	r0, [pc, #172]	@ (341875b0 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187504:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187508:	40d8      	lsrs	r0, r3
3418750a:	bd10      	pop	{r4, pc}
3418750c:	6860      	ldr	r0, [r4, #4]
3418750e:	f010 0010 	ands.w	r0, r0, #16
34187512:	bf18      	it	ne
34187514:	481e      	ldrne	r0, [pc, #120]	@ (34187590 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34187516:	e72e      	b.n	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187518:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
3418751c:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
34187520:	f43f af29 	beq.w	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187524:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
34187528:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
3418752c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187530:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187534:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187538:	f100 0401 	add.w	r4, r0, #1
3418753c:	f000 82b8 	beq.w	34187ab0 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
34187540:	f200 8259 	bhi.w	341879f6 <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
34187544:	2b00      	cmp	r3, #0
34187546:	f000 82ae 	beq.w	34187aa6 <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
3418754a:	f7fd ff63 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
3418754e:	fbb0 f0f4 	udiv	r0, r0, r4
34187552:	e710      	b.n	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187554:	f7fe f98c 	bl	34185870 <RCCEx_GetCLKPCLKFreq.constprop.0>
34187558:	e70d      	b.n	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
3418755a:	bf00      	nop
3418755c:	0700102c 	.word	0x0700102c
34187560:	07001030 	.word	0x07001030
34187564:	03000414 	.word	0x03000414
34187568:	56028000 	.word	0x56028000
3418756c:	07000420 	.word	0x07000420
34187570:	0700000c 	.word	0x0700000c
34187574:	0700040c 	.word	0x0700040c
34187578:	07000034 	.word	0x07000034
3418757c:	07000030 	.word	0x07000030
34187580:	0700080c 	.word	0x0700080c
34187584:	07000830 	.word	0x07000830
34187588:	07000820 	.word	0x07000820
3418758c:	0700100c 	.word	0x0700100c
34187590:	02dc6c00 	.word	0x02dc6c00
34187594:	03000014 	.word	0x03000014
34187598:	07001020 	.word	0x07001020
3418759c:	07001818 	.word	0x07001818
341875a0:	07001c30 	.word	0x07001c30
341875a4:	0700142c 	.word	0x0700142c
341875a8:	07000430 	.word	0x07000430
341875ac:	07000434 	.word	0x07000434
341875b0:	03d09000 	.word	0x03d09000
341875b4:	6860      	ldr	r0, [r4, #4]
341875b6:	f010 0010 	ands.w	r0, r0, #16
341875ba:	f43f ab72 	beq.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341875be:	48d1      	ldr	r0, [pc, #836]	@ (34187904 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
341875c0:	bd10      	pop	{r4, pc}
341875c2:	2000      	movs	r0, #0
341875c4:	bd10      	pop	{r4, pc}
341875c6:	4ad0      	ldr	r2, [pc, #832]	@ (34187908 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341875c8:	6850      	ldr	r0, [r2, #4]
341875ca:	f010 0010 	ands.w	r0, r0, #16
341875ce:	f43f ab68 	beq.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341875d2:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
341875d6:	48cb      	ldr	r0, [pc, #812]	@ (34187904 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
341875d8:	f3c3 3305 	ubfx	r3, r3, #12, #6
341875dc:	3301      	adds	r3, #1
341875de:	fbb0 f0f3 	udiv	r0, r0, r3
341875e2:	bd10      	pop	{r4, pc}
341875e4:	4bc8      	ldr	r3, [pc, #800]	@ (34187908 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341875e6:	685b      	ldr	r3, [r3, #4]
341875e8:	f013 0f01 	tst.w	r3, #1
341875ec:	bf14      	ite	ne
341875ee:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
341875f2:	2000      	moveq	r0, #0
341875f4:	bd10      	pop	{r4, pc}
341875f6:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341875fa:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
341875fe:	f43f ab50 	beq.w	34186ca2 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187602:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
34187606:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
3418760a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418760e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187612:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187616:	f100 0401 	add.w	r4, r0, #1
3418761a:	f000 823f 	beq.w	34187a9c <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
3418761e:	f200 81f3 	bhi.w	34187a08 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
34187622:	2b00      	cmp	r3, #0
34187624:	f000 8249 	beq.w	34187aba <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
34187628:	f7fd fef4 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
3418762c:	fbb0 f0f4 	udiv	r0, r0, r4
34187630:	bd10      	pop	{r4, pc}
34187632:	4ab5      	ldr	r2, [pc, #724]	@ (34187908 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187634:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187638:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
3418763c:	f000 8196 	beq.w	3418796c <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
34187640:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
34187644:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
34187648:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418764c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187650:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187654:	f100 0401 	add.w	r4, r0, #1
34187658:	f000 8239 	beq.w	34187ace <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
3418765c:	f200 81dd 	bhi.w	34187a1a <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
34187660:	2b00      	cmp	r3, #0
34187662:	f000 8243 	beq.w	34187aec <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
34187666:	f7fd fed5 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
3418766a:	fbb0 f0f4 	udiv	r0, r0, r4
3418766e:	bd10      	pop	{r4, pc}
34187670:	4aa5      	ldr	r2, [pc, #660]	@ (34187908 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187672:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187676:	f013 0304 	ands.w	r3, r3, #4
3418767a:	f000 8179 	beq.w	34187970 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
3418767e:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
34187682:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
34187686:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418768a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418768e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187692:	f100 0401 	add.w	r4, r0, #1
34187696:	f000 821f 	beq.w	34187ad8 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
3418769a:	f200 81f4 	bhi.w	34187a86 <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
3418769e:	2b00      	cmp	r3, #0
341876a0:	f000 8253 	beq.w	34187b4a <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
341876a4:	f7fd feb6 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341876a8:	fbb0 f0f4 	udiv	r0, r0, r4
341876ac:	bd10      	pop	{r4, pc}
341876ae:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
341876b2:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341876b6:	f000 8176 	beq.w	341879a6 <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
341876ba:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
341876be:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
341876c2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341876c6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341876ca:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341876ce:	f100 0401 	add.w	r4, r0, #1
341876d2:	f000 81f7 	beq.w	34187ac4 <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
341876d6:	f200 81a9 	bhi.w	34187a2c <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
341876da:	2b00      	cmp	r3, #0
341876dc:	f000 820b 	beq.w	34187af6 <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
341876e0:	f7fd fe98 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341876e4:	fbb0 f0f4 	udiv	r0, r0, r4
341876e8:	bd10      	pop	{r4, pc}
341876ea:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
341876ee:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
341876f2:	f000 8139 	beq.w	34187968 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
341876f6:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
341876fa:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
341876fe:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187702:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187706:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418770a:	f100 0401 	add.w	r4, r0, #1
3418770e:	f000 820d 	beq.w	34187b2c <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
34187712:	f200 8194 	bhi.w	34187a3e <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
34187716:	2b00      	cmp	r3, #0
34187718:	f000 820d 	beq.w	34187b36 <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
3418771c:	f7fd fe7a 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34187720:	fbb0 f0f4 	udiv	r0, r0, r4
34187724:	bd10      	pop	{r4, pc}
34187726:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418772a:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
3418772e:	f000 813c 	beq.w	341879aa <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
34187732:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
34187736:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
3418773a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418773e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187742:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187746:	f100 0401 	add.w	r4, r0, #1
3418774a:	f000 81de 	beq.w	34187b0a <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
3418774e:	f200 8191 	bhi.w	34187a74 <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
34187752:	2b00      	cmp	r3, #0
34187754:	f000 81c5 	beq.w	34187ae2 <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
34187758:	f7fd fe5c 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
3418775c:	fbb0 f0f4 	udiv	r0, r0, r4
34187760:	bd10      	pop	{r4, pc}
34187762:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34187766:	f040 8144 	bne.w	341879f2 <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
3418776a:	f7fd ffc7 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
3418776e:	fbb0 f0f4 	udiv	r0, r0, r4
34187772:	bd10      	pop	{r4, pc}
34187774:	2b30      	cmp	r3, #48	@ 0x30
34187776:	f040 811a 	bne.w	341879ae <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
3418777a:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
3418777e:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34187782:	f43f ad2f 	beq.w	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187786:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
3418778a:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
3418778e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187792:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187796:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418779a:	f100 0401 	add.w	r4, r0, #1
3418779e:	f000 81bf 	beq.w	34187b20 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
341877a2:	f200 815e 	bhi.w	34187a62 <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
341877a6:	2b00      	cmp	r3, #0
341877a8:	f000 81b4 	beq.w	34187b14 <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
341877ac:	f7fd fe32 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341877b0:	fbb0 f0f4 	udiv	r0, r0, r4
341877b4:	e516      	b.n	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341877b6:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
341877ba:	f040 816d 	bne.w	34187a98 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
341877be:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
341877c2:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
341877c6:	f000 810c 	beq.w	341879e2 <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
341877ca:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
341877ce:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
341877d2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341877d6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341877da:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341877de:	f100 0401 	add.w	r4, r0, #1
341877e2:	f000 820c 	beq.w	34187bfe <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
341877e6:	f200 81bd 	bhi.w	34187b64 <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
341877ea:	2b00      	cmp	r3, #0
341877ec:	f000 81e4 	beq.w	34187bb8 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
341877f0:	f7fd fe10 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341877f4:	fbb0 f0f4 	udiv	r0, r0, r4
341877f8:	bd10      	pop	{r4, pc}
341877fa:	4844      	ldr	r0, [pc, #272]	@ (3418790c <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
341877fc:	4770      	bx	lr
341877fe:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187802:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
34187806:	f000 80dc 	beq.w	341879c2 <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
3418780a:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
3418780e:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
34187812:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187816:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418781a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418781e:	f100 0401 	add.w	r4, r0, #1
34187822:	f000 81e3 	beq.w	34187bec <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
34187826:	f200 81a5 	bhi.w	34187b74 <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
3418782a:	2b00      	cmp	r3, #0
3418782c:	f000 8200 	beq.w	34187c30 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
34187830:	f7fd fdf0 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34187834:	fbb0 f0f4 	udiv	r0, r0, r4
34187838:	bd10      	pop	{r4, pc}
3418783a:	6853      	ldr	r3, [r2, #4]
3418783c:	0718      	lsls	r0, r3, #28
3418783e:	f140 80c2 	bpl.w	341879c6 <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
34187842:	4b31      	ldr	r3, [pc, #196]	@ (34187908 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187844:	4832      	ldr	r0, [pc, #200]	@ (34187910 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
34187846:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34187848:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418784c:	40d8      	lsrs	r0, r3
3418784e:	bd10      	pop	{r4, pc}
34187850:	6853      	ldr	r3, [r2, #4]
34187852:	f013 0304 	ands.w	r3, r3, #4
34187856:	f040 80be 	bne.w	341879d6 <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
3418785a:	4618      	mov	r0, r3
3418785c:	bd10      	pop	{r4, pc}
3418785e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187862:	05dc      	lsls	r4, r3, #23
34187864:	f140 80a5 	bpl.w	341879b2 <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
34187868:	4b27      	ldr	r3, [pc, #156]	@ (34187908 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
3418786a:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
3418786e:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34187872:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187876:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418787a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418787e:	f100 0401 	add.w	r4, r0, #1
34187882:	f000 81c1 	beq.w	34187c08 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
34187886:	f200 8185 	bhi.w	34187b94 <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
3418788a:	2b00      	cmp	r3, #0
3418788c:	f000 81d5 	beq.w	34187c3a <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
34187890:	f7fd fdc0 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
34187894:	fbb0 f0f4 	udiv	r0, r0, r4
34187898:	bd10      	pop	{r4, pc}
3418789a:	6860      	ldr	r0, [r4, #4]
3418789c:	f010 0004 	ands.w	r0, r0, #4
341878a0:	f43f aca0 	beq.w	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341878a4:	481b      	ldr	r0, [pc, #108]	@ (34187914 <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
341878a6:	e49d      	b.n	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341878a8:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
341878ac:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
341878b0:	f000 8095 	beq.w	341879de <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
341878b4:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
341878b8:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
341878bc:	f3c0 4007 	ubfx	r0, r0, #16, #8
341878c0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341878c4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341878c8:	f100 0401 	add.w	r4, r0, #1
341878cc:	f000 8180 	beq.w	34187bd0 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
341878d0:	f200 8140 	bhi.w	34187b54 <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
341878d4:	2b00      	cmp	r3, #0
341878d6:	f000 8176 	beq.w	34187bc6 <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
341878da:	f7fd fd9b 	bl	34185414 <HAL_RCCEx_GetPLL2CLKFreq>
341878de:	fbb0 f0f4 	udiv	r0, r0, r4
341878e2:	bd10      	pop	{r4, pc}
341878e4:	f7fb fc58 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341878e8:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341878ea:	f3c3 6301 	ubfx	r3, r3, #24, #2
341878ee:	40d8      	lsrs	r0, r3
341878f0:	e478      	b.n	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341878f2:	4809      	ldr	r0, [pc, #36]	@ (34187918 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
341878f4:	e476      	b.n	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341878f6:	f7fb fc4f 	bl	34183198 <HAL_RCC_GetSysClockFreq>
341878fa:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341878fc:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187900:	40d8      	lsrs	r0, r3
34187902:	e46f      	b.n	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187904:	02dc6c00 	.word	0x02dc6c00
34187908:	56028000 	.word	0x56028000
3418790c:	016e3600 	.word	0x016e3600
34187910:	03d09000 	.word	0x03d09000
34187914:	003d0900 	.word	0x003d0900
34187918:	00bb8000 	.word	0x00bb8000
3418791c:	6863      	ldr	r3, [r4, #4]
3418791e:	f013 0304 	ands.w	r3, r3, #4
34187922:	d160      	bne.n	341879e6 <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
34187924:	4618      	mov	r0, r3
34187926:	bd10      	pop	{r4, pc}
34187928:	f7fb fc36 	bl	34183198 <HAL_RCC_GetSysClockFreq>
3418792c:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418792e:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187932:	40d8      	lsrs	r0, r3
34187934:	bd10      	pop	{r4, pc}
34187936:	f7fb fc2f 	bl	34183198 <HAL_RCC_GetSysClockFreq>
3418793a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418793c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187940:	40d8      	lsrs	r0, r3
34187942:	bd10      	pop	{r4, pc}
34187944:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187948:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
3418794c:	f43f ac4a 	beq.w	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187950:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187954:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187958:	e719      	b.n	3418778e <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
3418795a:	48c7      	ldr	r0, [pc, #796]	@ (34187c78 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
3418795c:	bd10      	pop	{r4, pc}
3418795e:	f7fd fc9f 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187962:	fbb0 f0f4 	udiv	r0, r0, r4
34187966:	bd10      	pop	{r4, pc}
34187968:	4618      	mov	r0, r3
3418796a:	bd10      	pop	{r4, pc}
3418796c:	4618      	mov	r0, r3
3418796e:	bd10      	pop	{r4, pc}
34187970:	4618      	mov	r0, r3
34187972:	bd10      	pop	{r4, pc}
34187974:	4618      	mov	r0, r3
34187976:	bd10      	pop	{r4, pc}
34187978:	2000      	movs	r0, #0
3418797a:	bd10      	pop	{r4, pc}
3418797c:	4618      	mov	r0, r3
3418797e:	bd10      	pop	{r4, pc}
34187980:	2000      	movs	r0, #0
34187982:	bd10      	pop	{r4, pc}
34187984:	f7fd fe00 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187988:	fbb0 f0f4 	udiv	r0, r0, r4
3418798c:	bd10      	pop	{r4, pc}
3418798e:	4618      	mov	r0, r3
34187990:	bd10      	pop	{r4, pc}
34187992:	2000      	movs	r0, #0
34187994:	bd10      	pop	{r4, pc}
34187996:	48b9      	ldr	r0, [pc, #740]	@ (34187c7c <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
34187998:	bd10      	pop	{r4, pc}
3418799a:	2000      	movs	r0, #0
3418799c:	bd10      	pop	{r4, pc}
3418799e:	4618      	mov	r0, r3
341879a0:	bd10      	pop	{r4, pc}
341879a2:	2000      	movs	r0, #0
341879a4:	bd10      	pop	{r4, pc}
341879a6:	4618      	mov	r0, r3
341879a8:	bd10      	pop	{r4, pc}
341879aa:	4618      	mov	r0, r3
341879ac:	bd10      	pop	{r4, pc}
341879ae:	2000      	movs	r0, #0
341879b0:	e418      	b.n	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341879b2:	2000      	movs	r0, #0
341879b4:	bd10      	pop	{r4, pc}
341879b6:	4618      	mov	r0, r3
341879b8:	bd10      	pop	{r4, pc}
341879ba:	4618      	mov	r0, r3
341879bc:	bd10      	pop	{r4, pc}
341879be:	2000      	movs	r0, #0
341879c0:	bd10      	pop	{r4, pc}
341879c2:	4618      	mov	r0, r3
341879c4:	bd10      	pop	{r4, pc}
341879c6:	2000      	movs	r0, #0
341879c8:	bd10      	pop	{r4, pc}
341879ca:	2000      	movs	r0, #0
341879cc:	bd10      	pop	{r4, pc}
341879ce:	4618      	mov	r0, r3
341879d0:	bd10      	pop	{r4, pc}
341879d2:	2000      	movs	r0, #0
341879d4:	bd10      	pop	{r4, pc}
341879d6:	48aa      	ldr	r0, [pc, #680]	@ (34187c80 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
341879d8:	bd10      	pop	{r4, pc}
341879da:	48a9      	ldr	r0, [pc, #676]	@ (34187c80 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
341879dc:	bd10      	pop	{r4, pc}
341879de:	4618      	mov	r0, r3
341879e0:	bd10      	pop	{r4, pc}
341879e2:	4618      	mov	r0, r3
341879e4:	bd10      	pop	{r4, pc}
341879e6:	48a6      	ldr	r0, [pc, #664]	@ (34187c80 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
341879e8:	bd10      	pop	{r4, pc}
341879ea:	4618      	mov	r0, r3
341879ec:	bd10      	pop	{r4, pc}
341879ee:	2000      	movs	r0, #0
341879f0:	bd10      	pop	{r4, pc}
341879f2:	2000      	movs	r0, #0
341879f4:	bd10      	pop	{r4, pc}
341879f6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341879fa:	f040 8114 	bne.w	34187c26 <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
341879fe:	f7fd fe7d 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a02:	fbb0 f0f4 	udiv	r0, r0, r4
34187a06:	e4b6      	b.n	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187a08:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a0c:	f040 810e 	bne.w	34187c2c <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
34187a10:	f7fd fe74 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a14:	fbb0 f0f4 	udiv	r0, r0, r4
34187a18:	bd10      	pop	{r4, pc}
34187a1a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a1e:	f040 80ea 	bne.w	34187bf6 <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
34187a22:	f7fd fe6b 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a26:	fbb0 f0f4 	udiv	r0, r0, r4
34187a2a:	bd10      	pop	{r4, pc}
34187a2c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a30:	f040 80c0 	bne.w	34187bb4 <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
34187a34:	f7fd fe62 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a38:	fbb0 f0f4 	udiv	r0, r0, r4
34187a3c:	bd10      	pop	{r4, pc}
34187a3e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a42:	f040 80da 	bne.w	34187bfa <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
34187a46:	f7fd fe59 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a4a:	fbb0 f0f4 	udiv	r0, r0, r4
34187a4e:	bd10      	pop	{r4, pc}
34187a50:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a54:	f040 80c8 	bne.w	34187be8 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
34187a58:	f7fd fe50 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a5c:	fbb0 f0f4 	udiv	r0, r0, r4
34187a60:	bd10      	pop	{r4, pc}
34187a62:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a66:	d1a2      	bne.n	341879ae <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187a68:	f7fd fe48 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a6c:	fbb0 f0f4 	udiv	r0, r0, r4
34187a70:	f7ff bbb8 	b.w	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187a74:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a78:	f040 80a3 	bne.w	34187bc2 <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
34187a7c:	f7fd fe3e 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a80:	fbb0 f0f4 	udiv	r0, r0, r4
34187a84:	bd10      	pop	{r4, pc}
34187a86:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187a8a:	f040 80ab 	bne.w	34187be4 <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
34187a8e:	f7fd fe35 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187a92:	fbb0 f0f4 	udiv	r0, r0, r4
34187a96:	bd10      	pop	{r4, pc}
34187a98:	2000      	movs	r0, #0
34187a9a:	bd10      	pop	{r4, pc}
34187a9c:	f7fd fd74 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187aa0:	fbb0 f0f4 	udiv	r0, r0, r4
34187aa4:	bd10      	pop	{r4, pc}
34187aa6:	f7fd fbfb 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187aaa:	fbb0 f0f4 	udiv	r0, r0, r4
34187aae:	e462      	b.n	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187ab0:	f7fd fd6a 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187ab4:	fbb0 f0f4 	udiv	r0, r0, r4
34187ab8:	e45d      	b.n	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187aba:	f7fd fbf1 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187abe:	fbb0 f0f4 	udiv	r0, r0, r4
34187ac2:	bd10      	pop	{r4, pc}
34187ac4:	f7fd fd60 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187ac8:	fbb0 f0f4 	udiv	r0, r0, r4
34187acc:	bd10      	pop	{r4, pc}
34187ace:	f7fd fd5b 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187ad2:	fbb0 f0f4 	udiv	r0, r0, r4
34187ad6:	bd10      	pop	{r4, pc}
34187ad8:	f7fd fd56 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187adc:	fbb0 f0f4 	udiv	r0, r0, r4
34187ae0:	bd10      	pop	{r4, pc}
34187ae2:	f7fd fbdd 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187ae6:	fbb0 f0f4 	udiv	r0, r0, r4
34187aea:	bd10      	pop	{r4, pc}
34187aec:	f7fd fbd8 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187af0:	fbb0 f0f4 	udiv	r0, r0, r4
34187af4:	bd10      	pop	{r4, pc}
34187af6:	f7fd fbd3 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187afa:	fbb0 f0f4 	udiv	r0, r0, r4
34187afe:	bd10      	pop	{r4, pc}
34187b00:	f7fd fd42 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187b04:	fbb0 f0f4 	udiv	r0, r0, r4
34187b08:	bd10      	pop	{r4, pc}
34187b0a:	f7fd fd3d 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187b0e:	fbb0 f0f4 	udiv	r0, r0, r4
34187b12:	bd10      	pop	{r4, pc}
34187b14:	f7fd fbc4 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187b18:	fbb0 f0f4 	udiv	r0, r0, r4
34187b1c:	f7ff bb62 	b.w	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b20:	f7fd fd32 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187b24:	fbb0 f0f4 	udiv	r0, r0, r4
34187b28:	f7ff bb5c 	b.w	341871e4 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b2c:	f7fd fd2c 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187b30:	fbb0 f0f4 	udiv	r0, r0, r4
34187b34:	bd10      	pop	{r4, pc}
34187b36:	f7fd fbb3 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187b3a:	fbb0 f0f4 	udiv	r0, r0, r4
34187b3e:	bd10      	pop	{r4, pc}
34187b40:	f7fd fbae 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187b44:	fbb0 f0f4 	udiv	r0, r0, r4
34187b48:	bd10      	pop	{r4, pc}
34187b4a:	f7fd fba9 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187b4e:	fbb0 f0f4 	udiv	r0, r0, r4
34187b52:	bd10      	pop	{r4, pc}
34187b54:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187b58:	d17f      	bne.n	34187c5a <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
34187b5a:	f7fd fdcf 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187b5e:	fbb0 f0f4 	udiv	r0, r0, r4
34187b62:	bd10      	pop	{r4, pc}
34187b64:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187b68:	d173      	bne.n	34187c52 <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
34187b6a:	f7fd fdc7 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187b6e:	fbb0 f0f4 	udiv	r0, r0, r4
34187b72:	bd10      	pop	{r4, pc}
34187b74:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187b78:	d171      	bne.n	34187c5e <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
34187b7a:	f7fd fdbf 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187b7e:	fbb0 f0f4 	udiv	r0, r0, r4
34187b82:	bd10      	pop	{r4, pc}
34187b84:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187b88:	d165      	bne.n	34187c56 <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
34187b8a:	f7fd fdb7 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187b8e:	fbb0 f0f4 	udiv	r0, r0, r4
34187b92:	bd10      	pop	{r4, pc}
34187b94:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187b98:	d159      	bne.n	34187c4e <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
34187b9a:	f7fd fdaf 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187b9e:	fbb0 f0f4 	udiv	r0, r0, r4
34187ba2:	bd10      	pop	{r4, pc}
34187ba4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187ba8:	d15b      	bne.n	34187c62 <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
34187baa:	f7fd fda7 	bl	341856fc <HAL_RCCEx_GetPLL4CLKFreq>
34187bae:	fbb0 f0f4 	udiv	r0, r0, r4
34187bb2:	bd10      	pop	{r4, pc}
34187bb4:	2000      	movs	r0, #0
34187bb6:	bd10      	pop	{r4, pc}
34187bb8:	f7fd fb72 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187bbc:	fbb0 f0f4 	udiv	r0, r0, r4
34187bc0:	bd10      	pop	{r4, pc}
34187bc2:	2000      	movs	r0, #0
34187bc4:	bd10      	pop	{r4, pc}
34187bc6:	f7fd fb6b 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187bca:	fbb0 f0f4 	udiv	r0, r0, r4
34187bce:	bd10      	pop	{r4, pc}
34187bd0:	f7fd fcda 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187bd4:	fbb0 f0f4 	udiv	r0, r0, r4
34187bd8:	bd10      	pop	{r4, pc}
34187bda:	f7fd fcd5 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187bde:	fbb0 f0f4 	udiv	r0, r0, r4
34187be2:	bd10      	pop	{r4, pc}
34187be4:	2000      	movs	r0, #0
34187be6:	bd10      	pop	{r4, pc}
34187be8:	2000      	movs	r0, #0
34187bea:	bd10      	pop	{r4, pc}
34187bec:	f7fd fccc 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187bf0:	fbb0 f0f4 	udiv	r0, r0, r4
34187bf4:	bd10      	pop	{r4, pc}
34187bf6:	2000      	movs	r0, #0
34187bf8:	bd10      	pop	{r4, pc}
34187bfa:	2000      	movs	r0, #0
34187bfc:	bd10      	pop	{r4, pc}
34187bfe:	f7fd fcc3 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187c02:	fbb0 f0f4 	udiv	r0, r0, r4
34187c06:	bd10      	pop	{r4, pc}
34187c08:	f7fd fcbe 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187c0c:	fbb0 f0f4 	udiv	r0, r0, r4
34187c10:	bd10      	pop	{r4, pc}
34187c12:	f7fd fcb9 	bl	34185588 <HAL_RCCEx_GetPLL3CLKFreq>
34187c16:	fbb0 f0f4 	udiv	r0, r0, r4
34187c1a:	bd10      	pop	{r4, pc}
34187c1c:	f7fd fb40 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187c20:	fbb0 f0f4 	udiv	r0, r0, r4
34187c24:	bd10      	pop	{r4, pc}
34187c26:	2000      	movs	r0, #0
34187c28:	f7ff bba5 	b.w	34187376 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187c2c:	2000      	movs	r0, #0
34187c2e:	bd10      	pop	{r4, pc}
34187c30:	f7fd fb36 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187c34:	fbb0 f0f4 	udiv	r0, r0, r4
34187c38:	bd10      	pop	{r4, pc}
34187c3a:	f7fd fb31 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187c3e:	fbb0 f0f4 	udiv	r0, r0, r4
34187c42:	bd10      	pop	{r4, pc}
34187c44:	f7fd fb2c 	bl	341852a0 <HAL_RCCEx_GetPLL1CLKFreq>
34187c48:	fbb0 f0f4 	udiv	r0, r0, r4
34187c4c:	bd10      	pop	{r4, pc}
34187c4e:	2000      	movs	r0, #0
34187c50:	bd10      	pop	{r4, pc}
34187c52:	2000      	movs	r0, #0
34187c54:	bd10      	pop	{r4, pc}
34187c56:	2000      	movs	r0, #0
34187c58:	bd10      	pop	{r4, pc}
34187c5a:	2000      	movs	r0, #0
34187c5c:	bd10      	pop	{r4, pc}
34187c5e:	2000      	movs	r0, #0
34187c60:	bd10      	pop	{r4, pc}
34187c62:	2000      	movs	r0, #0
34187c64:	bd10      	pop	{r4, pc}
34187c66:	f7fb fa97 	bl	34183198 <HAL_RCC_GetSysClockFreq>
34187c6a:	4b06      	ldr	r3, [pc, #24]	@ (34187c84 <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
34187c6c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187c6e:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187c72:	40d8      	lsrs	r0, r3
34187c74:	bd10      	pop	{r4, pc}
34187c76:	bf00      	nop
34187c78:	00bb8000 	.word	0x00bb8000
34187c7c:	02dc6c00 	.word	0x02dc6c00
34187c80:	003d0900 	.word	0x003d0900
34187c84:	56028000 	.word	0x56028000

34187c88 <HAL_UART_Transmit>:
34187c88:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34187c8c:	4698      	mov	r8, r3
34187c8e:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187c92:	2b20      	cmp	r3, #32
34187c94:	d16d      	bne.n	34187d72 <HAL_UART_Transmit+0xea>
34187c96:	460f      	mov	r7, r1
34187c98:	b109      	cbz	r1, 34187c9e <HAL_UART_Transmit+0x16>
34187c9a:	4616      	mov	r6, r2
34187c9c:	b912      	cbnz	r2, 34187ca4 <HAL_UART_Transmit+0x1c>
34187c9e:	2001      	movs	r0, #1
34187ca0:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187ca4:	2321      	movs	r3, #33	@ 0x21
34187ca6:	f04f 0900 	mov.w	r9, #0
34187caa:	4604      	mov	r4, r0
34187cac:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
34187cb0:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
34187cb4:	f7fa f80c 	bl	34181cd0 <HAL_GetTick>
34187cb8:	68a3      	ldr	r3, [r4, #8]
34187cba:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
34187cbe:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
34187cc2:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
34187cc6:	4605      	mov	r5, r0
34187cc8:	464e      	mov	r6, r9
34187cca:	d055      	beq.n	34187d78 <HAL_UART_Transmit+0xf0>
34187ccc:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187cd0:	6823      	ldr	r3, [r4, #0]
34187cd2:	b292      	uxth	r2, r2
34187cd4:	b342      	cbz	r2, 34187d28 <HAL_UART_Transmit+0xa0>
34187cd6:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187cda:	d03d      	beq.n	34187d58 <HAL_UART_Transmit+0xd0>
34187cdc:	f1b8 0f00 	cmp.w	r8, #0
34187ce0:	d057      	beq.n	34187d92 <HAL_UART_Transmit+0x10a>
34187ce2:	69da      	ldr	r2, [r3, #28]
34187ce4:	0612      	lsls	r2, r2, #24
34187ce6:	d409      	bmi.n	34187cfc <HAL_UART_Transmit+0x74>
34187ce8:	f7f9 fff2 	bl	34181cd0 <HAL_GetTick>
34187cec:	1b40      	subs	r0, r0, r5
34187cee:	4580      	cmp	r8, r0
34187cf0:	d354      	bcc.n	34187d9c <HAL_UART_Transmit+0x114>
34187cf2:	6823      	ldr	r3, [r4, #0]
34187cf4:	681a      	ldr	r2, [r3, #0]
34187cf6:	69da      	ldr	r2, [r3, #28]
34187cf8:	0612      	lsls	r2, r2, #24
34187cfa:	d5f5      	bpl.n	34187ce8 <HAL_UART_Transmit+0x60>
34187cfc:	2f00      	cmp	r7, #0
34187cfe:	d032      	beq.n	34187d66 <HAL_UART_Transmit+0xde>
34187d00:	f817 2b01 	ldrb.w	r2, [r7], #1
34187d04:	629a      	str	r2, [r3, #40]	@ 0x28
34187d06:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
34187d0a:	f002 0221 	and.w	r2, r2, #33	@ 0x21
34187d0e:	2a21      	cmp	r2, #33	@ 0x21
34187d10:	d1c5      	bne.n	34187c9e <HAL_UART_Transmit+0x16>
34187d12:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187d16:	3a01      	subs	r2, #1
34187d18:	b292      	uxth	r2, r2
34187d1a:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
34187d1e:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187d22:	b292      	uxth	r2, r2
34187d24:	2a00      	cmp	r2, #0
34187d26:	d1d6      	bne.n	34187cd6 <HAL_UART_Transmit+0x4e>
34187d28:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187d2c:	d02a      	beq.n	34187d84 <HAL_UART_Transmit+0xfc>
34187d2e:	f1b8 0f00 	cmp.w	r8, #0
34187d32:	d039      	beq.n	34187da8 <HAL_UART_Transmit+0x120>
34187d34:	69db      	ldr	r3, [r3, #28]
34187d36:	0659      	lsls	r1, r3, #25
34187d38:	d409      	bmi.n	34187d4e <HAL_UART_Transmit+0xc6>
34187d3a:	f7f9 ffc9 	bl	34181cd0 <HAL_GetTick>
34187d3e:	1b43      	subs	r3, r0, r5
34187d40:	4598      	cmp	r8, r3
34187d42:	d32b      	bcc.n	34187d9c <HAL_UART_Transmit+0x114>
34187d44:	6823      	ldr	r3, [r4, #0]
34187d46:	681a      	ldr	r2, [r3, #0]
34187d48:	69db      	ldr	r3, [r3, #28]
34187d4a:	0659      	lsls	r1, r3, #25
34187d4c:	d5f5      	bpl.n	34187d3a <HAL_UART_Transmit+0xb2>
34187d4e:	2320      	movs	r3, #32
34187d50:	2000      	movs	r0, #0
34187d52:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187d56:	e7a3      	b.n	34187ca0 <HAL_UART_Transmit+0x18>
34187d58:	69da      	ldr	r2, [r3, #28]
34187d5a:	0610      	lsls	r0, r2, #24
34187d5c:	d4ce      	bmi.n	34187cfc <HAL_UART_Transmit+0x74>
34187d5e:	69da      	ldr	r2, [r3, #28]
34187d60:	0610      	lsls	r0, r2, #24
34187d62:	d5f9      	bpl.n	34187d58 <HAL_UART_Transmit+0xd0>
34187d64:	e7ca      	b.n	34187cfc <HAL_UART_Transmit+0x74>
34187d66:	f836 2b02 	ldrh.w	r2, [r6], #2
34187d6a:	f3c2 0208 	ubfx	r2, r2, #0, #9
34187d6e:	629a      	str	r2, [r3, #40]	@ 0x28
34187d70:	e7c9      	b.n	34187d06 <HAL_UART_Transmit+0x7e>
34187d72:	2002      	movs	r0, #2
34187d74:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187d78:	6923      	ldr	r3, [r4, #16]
34187d7a:	2b00      	cmp	r3, #0
34187d7c:	d1a6      	bne.n	34187ccc <HAL_UART_Transmit+0x44>
34187d7e:	463e      	mov	r6, r7
34187d80:	461f      	mov	r7, r3
34187d82:	e7a3      	b.n	34187ccc <HAL_UART_Transmit+0x44>
34187d84:	69da      	ldr	r2, [r3, #28]
34187d86:	0652      	lsls	r2, r2, #25
34187d88:	d4e1      	bmi.n	34187d4e <HAL_UART_Transmit+0xc6>
34187d8a:	69da      	ldr	r2, [r3, #28]
34187d8c:	0652      	lsls	r2, r2, #25
34187d8e:	d4de      	bmi.n	34187d4e <HAL_UART_Transmit+0xc6>
34187d90:	e7f8      	b.n	34187d84 <HAL_UART_Transmit+0xfc>
34187d92:	69da      	ldr	r2, [r3, #28]
34187d94:	0611      	lsls	r1, r2, #24
34187d96:	d4b1      	bmi.n	34187cfc <HAL_UART_Transmit+0x74>
34187d98:	f7f9 ff9a 	bl	34181cd0 <HAL_GetTick>
34187d9c:	2320      	movs	r3, #32
34187d9e:	2003      	movs	r0, #3
34187da0:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187da4:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187da8:	69db      	ldr	r3, [r3, #28]
34187daa:	065b      	lsls	r3, r3, #25
34187dac:	d5f4      	bpl.n	34187d98 <HAL_UART_Transmit+0x110>
34187dae:	e7ce      	b.n	34187d4e <HAL_UART_Transmit+0xc6>

34187db0 <UART_AdvFeatureConfig>:
34187db0:	6a83      	ldr	r3, [r0, #40]	@ 0x28
34187db2:	b410      	push	{r4}
34187db4:	071a      	lsls	r2, r3, #28
34187db6:	d506      	bpl.n	34187dc6 <UART_AdvFeatureConfig+0x16>
34187db8:	6801      	ldr	r1, [r0, #0]
34187dba:	6b84      	ldr	r4, [r0, #56]	@ 0x38
34187dbc:	684a      	ldr	r2, [r1, #4]
34187dbe:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
34187dc2:	4322      	orrs	r2, r4
34187dc4:	604a      	str	r2, [r1, #4]
34187dc6:	07dc      	lsls	r4, r3, #31
34187dc8:	d506      	bpl.n	34187dd8 <UART_AdvFeatureConfig+0x28>
34187dca:	6801      	ldr	r1, [r0, #0]
34187dcc:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
34187dce:	684a      	ldr	r2, [r1, #4]
34187dd0:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
34187dd4:	4322      	orrs	r2, r4
34187dd6:	604a      	str	r2, [r1, #4]
34187dd8:	0799      	lsls	r1, r3, #30
34187dda:	d506      	bpl.n	34187dea <UART_AdvFeatureConfig+0x3a>
34187ddc:	6801      	ldr	r1, [r0, #0]
34187dde:	6b04      	ldr	r4, [r0, #48]	@ 0x30
34187de0:	684a      	ldr	r2, [r1, #4]
34187de2:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34187de6:	4322      	orrs	r2, r4
34187de8:	604a      	str	r2, [r1, #4]
34187dea:	075a      	lsls	r2, r3, #29
34187dec:	d506      	bpl.n	34187dfc <UART_AdvFeatureConfig+0x4c>
34187dee:	6801      	ldr	r1, [r0, #0]
34187df0:	6b44      	ldr	r4, [r0, #52]	@ 0x34
34187df2:	684a      	ldr	r2, [r1, #4]
34187df4:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
34187df8:	4322      	orrs	r2, r4
34187dfa:	604a      	str	r2, [r1, #4]
34187dfc:	06dc      	lsls	r4, r3, #27
34187dfe:	d506      	bpl.n	34187e0e <UART_AdvFeatureConfig+0x5e>
34187e00:	6801      	ldr	r1, [r0, #0]
34187e02:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
34187e04:	688a      	ldr	r2, [r1, #8]
34187e06:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
34187e0a:	4322      	orrs	r2, r4
34187e0c:	608a      	str	r2, [r1, #8]
34187e0e:	0699      	lsls	r1, r3, #26
34187e10:	d506      	bpl.n	34187e20 <UART_AdvFeatureConfig+0x70>
34187e12:	6801      	ldr	r1, [r0, #0]
34187e14:	6c04      	ldr	r4, [r0, #64]	@ 0x40
34187e16:	688a      	ldr	r2, [r1, #8]
34187e18:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
34187e1c:	4322      	orrs	r2, r4
34187e1e:	608a      	str	r2, [r1, #8]
34187e20:	065a      	lsls	r2, r3, #25
34187e22:	d50a      	bpl.n	34187e3a <UART_AdvFeatureConfig+0x8a>
34187e24:	6801      	ldr	r1, [r0, #0]
34187e26:	6c44      	ldr	r4, [r0, #68]	@ 0x44
34187e28:	684a      	ldr	r2, [r1, #4]
34187e2a:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
34187e2e:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
34187e32:	ea42 0204 	orr.w	r2, r2, r4
34187e36:	604a      	str	r2, [r1, #4]
34187e38:	d00b      	beq.n	34187e52 <UART_AdvFeatureConfig+0xa2>
34187e3a:	061b      	lsls	r3, r3, #24
34187e3c:	d506      	bpl.n	34187e4c <UART_AdvFeatureConfig+0x9c>
34187e3e:	6802      	ldr	r2, [r0, #0]
34187e40:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
34187e42:	6853      	ldr	r3, [r2, #4]
34187e44:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
34187e48:	430b      	orrs	r3, r1
34187e4a:	6053      	str	r3, [r2, #4]
34187e4c:	f85d 4b04 	ldr.w	r4, [sp], #4
34187e50:	4770      	bx	lr
34187e52:	684a      	ldr	r2, [r1, #4]
34187e54:	6c84      	ldr	r4, [r0, #72]	@ 0x48
34187e56:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
34187e5a:	4322      	orrs	r2, r4
34187e5c:	604a      	str	r2, [r1, #4]
34187e5e:	e7ec      	b.n	34187e3a <UART_AdvFeatureConfig+0x8a>

34187e60 <UART_CheckIdleState>:
34187e60:	b538      	push	{r3, r4, r5, lr}
34187e62:	2300      	movs	r3, #0
34187e64:	4604      	mov	r4, r0
34187e66:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
34187e6a:	f7f9 ff31 	bl	34181cd0 <HAL_GetTick>
34187e6e:	6821      	ldr	r1, [r4, #0]
34187e70:	4605      	mov	r5, r0
34187e72:	680b      	ldr	r3, [r1, #0]
34187e74:	071b      	lsls	r3, r3, #28
34187e76:	d40f      	bmi.n	34187e98 <UART_CheckIdleState+0x38>
34187e78:	680b      	ldr	r3, [r1, #0]
34187e7a:	075a      	lsls	r2, r3, #29
34187e7c:	d431      	bmi.n	34187ee2 <UART_CheckIdleState+0x82>
34187e7e:	2300      	movs	r3, #0
34187e80:	2220      	movs	r2, #32
34187e82:	4618      	mov	r0, r3
34187e84:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
34187e88:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
34187e8c:	66e3      	str	r3, [r4, #108]	@ 0x6c
34187e8e:	6723      	str	r3, [r4, #112]	@ 0x70
34187e90:	2300      	movs	r3, #0
34187e92:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
34187e96:	bd38      	pop	{r3, r4, r5, pc}
34187e98:	69cb      	ldr	r3, [r1, #28]
34187e9a:	0298      	lsls	r0, r3, #10
34187e9c:	d4ec      	bmi.n	34187e78 <UART_CheckIdleState+0x18>
34187e9e:	e00b      	b.n	34187eb8 <UART_CheckIdleState+0x58>
34187ea0:	681a      	ldr	r2, [r3, #0]
34187ea2:	0752      	lsls	r2, r2, #29
34187ea4:	d505      	bpl.n	34187eb2 <UART_CheckIdleState+0x52>
34187ea6:	69da      	ldr	r2, [r3, #28]
34187ea8:	0710      	lsls	r0, r2, #28
34187eaa:	d44b      	bmi.n	34187f44 <UART_CheckIdleState+0xe4>
34187eac:	69da      	ldr	r2, [r3, #28]
34187eae:	0512      	lsls	r2, r2, #20
34187eb0:	d476      	bmi.n	34187fa0 <UART_CheckIdleState+0x140>
34187eb2:	69db      	ldr	r3, [r3, #28]
34187eb4:	0298      	lsls	r0, r3, #10
34187eb6:	d4df      	bmi.n	34187e78 <UART_CheckIdleState+0x18>
34187eb8:	f7f9 ff0a 	bl	34181cd0 <HAL_GetTick>
34187ebc:	6823      	ldr	r3, [r4, #0]
34187ebe:	1b42      	subs	r2, r0, r5
34187ec0:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
34187ec4:	4619      	mov	r1, r3
34187ec6:	d3eb      	bcc.n	34187ea0 <UART_CheckIdleState+0x40>
34187ec8:	e853 2f00 	ldrex	r2, [r3]
34187ecc:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
34187ed0:	e843 2100 	strex	r1, r2, [r3]
34187ed4:	2900      	cmp	r1, #0
34187ed6:	d1f7      	bne.n	34187ec8 <UART_CheckIdleState+0x68>
34187ed8:	2320      	movs	r3, #32
34187eda:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187ede:	2003      	movs	r0, #3
34187ee0:	e7d6      	b.n	34187e90 <UART_CheckIdleState+0x30>
34187ee2:	69cb      	ldr	r3, [r1, #28]
34187ee4:	025b      	lsls	r3, r3, #9
34187ee6:	d4ca      	bmi.n	34187e7e <UART_CheckIdleState+0x1e>
34187ee8:	e00d      	b.n	34187f06 <UART_CheckIdleState+0xa6>
34187eea:	681a      	ldr	r2, [r3, #0]
34187eec:	0750      	lsls	r0, r2, #29
34187eee:	d507      	bpl.n	34187f00 <UART_CheckIdleState+0xa0>
34187ef0:	69da      	ldr	r2, [r3, #28]
34187ef2:	0711      	lsls	r1, r2, #28
34187ef4:	f100 8082 	bmi.w	34187ffc <UART_CheckIdleState+0x19c>
34187ef8:	69da      	ldr	r2, [r3, #28]
34187efa:	0512      	lsls	r2, r2, #20
34187efc:	f100 80ac 	bmi.w	34188058 <UART_CheckIdleState+0x1f8>
34187f00:	69db      	ldr	r3, [r3, #28]
34187f02:	025b      	lsls	r3, r3, #9
34187f04:	d4bb      	bmi.n	34187e7e <UART_CheckIdleState+0x1e>
34187f06:	f7f9 fee3 	bl	34181cd0 <HAL_GetTick>
34187f0a:	1b43      	subs	r3, r0, r5
34187f0c:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34187f10:	6823      	ldr	r3, [r4, #0]
34187f12:	d3ea      	bcc.n	34187eea <UART_CheckIdleState+0x8a>
34187f14:	e853 2f00 	ldrex	r2, [r3]
34187f18:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187f1c:	e843 2100 	strex	r1, r2, [r3]
34187f20:	2900      	cmp	r1, #0
34187f22:	d1f7      	bne.n	34187f14 <UART_CheckIdleState+0xb4>
34187f24:	f103 0208 	add.w	r2, r3, #8
34187f28:	e852 2f00 	ldrex	r2, [r2]
34187f2c:	f022 0201 	bic.w	r2, r2, #1
34187f30:	f103 0008 	add.w	r0, r3, #8
34187f34:	e840 2100 	strex	r1, r2, [r0]
34187f38:	2900      	cmp	r1, #0
34187f3a:	d1f3      	bne.n	34187f24 <UART_CheckIdleState+0xc4>
34187f3c:	2320      	movs	r3, #32
34187f3e:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
34187f42:	e7cc      	b.n	34187ede <UART_CheckIdleState+0x7e>
34187f44:	2208      	movs	r2, #8
34187f46:	621a      	str	r2, [r3, #32]
34187f48:	e853 2f00 	ldrex	r2, [r3]
34187f4c:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187f50:	e843 2100 	strex	r1, r2, [r3]
34187f54:	2900      	cmp	r1, #0
34187f56:	d1f7      	bne.n	34187f48 <UART_CheckIdleState+0xe8>
34187f58:	4856      	ldr	r0, [pc, #344]	@ (341880b4 <UART_CheckIdleState+0x254>)
34187f5a:	f103 0208 	add.w	r2, r3, #8
34187f5e:	e852 2f00 	ldrex	r2, [r2]
34187f62:	4002      	ands	r2, r0
34187f64:	f103 0508 	add.w	r5, r3, #8
34187f68:	e845 2100 	strex	r1, r2, [r5]
34187f6c:	2900      	cmp	r1, #0
34187f6e:	d1f4      	bne.n	34187f5a <UART_CheckIdleState+0xfa>
34187f70:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187f72:	2a01      	cmp	r2, #1
34187f74:	d00b      	beq.n	34187f8e <UART_CheckIdleState+0x12e>
34187f76:	2200      	movs	r2, #0
34187f78:	2020      	movs	r0, #32
34187f7a:	2108      	movs	r1, #8
34187f7c:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34187f80:	6762      	str	r2, [r4, #116]	@ 0x74
34187f82:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187f84:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187f88:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187f8c:	e79c      	b.n	34187ec8 <UART_CheckIdleState+0x68>
34187f8e:	e853 2f00 	ldrex	r2, [r3]
34187f92:	f022 0210 	bic.w	r2, r2, #16
34187f96:	e843 2100 	strex	r1, r2, [r3]
34187f9a:	2900      	cmp	r1, #0
34187f9c:	d1f7      	bne.n	34187f8e <UART_CheckIdleState+0x12e>
34187f9e:	e7ea      	b.n	34187f76 <UART_CheckIdleState+0x116>
34187fa0:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34187fa4:	621a      	str	r2, [r3, #32]
34187fa6:	e853 2f00 	ldrex	r2, [r3]
34187faa:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187fae:	e843 2100 	strex	r1, r2, [r3]
34187fb2:	2900      	cmp	r1, #0
34187fb4:	d1f7      	bne.n	34187fa6 <UART_CheckIdleState+0x146>
34187fb6:	483f      	ldr	r0, [pc, #252]	@ (341880b4 <UART_CheckIdleState+0x254>)
34187fb8:	f103 0208 	add.w	r2, r3, #8
34187fbc:	e852 2f00 	ldrex	r2, [r2]
34187fc0:	4002      	ands	r2, r0
34187fc2:	f103 0508 	add.w	r5, r3, #8
34187fc6:	e845 2100 	strex	r1, r2, [r5]
34187fca:	2900      	cmp	r1, #0
34187fcc:	d1f4      	bne.n	34187fb8 <UART_CheckIdleState+0x158>
34187fce:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187fd0:	2a01      	cmp	r2, #1
34187fd2:	d00a      	beq.n	34187fea <UART_CheckIdleState+0x18a>
34187fd4:	2200      	movs	r2, #0
34187fd6:	2120      	movs	r1, #32
34187fd8:	6762      	str	r2, [r4, #116]	@ 0x74
34187fda:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34187fde:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187fe2:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187fe4:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187fe8:	e76e      	b.n	34187ec8 <UART_CheckIdleState+0x68>
34187fea:	e853 2f00 	ldrex	r2, [r3]
34187fee:	f022 0210 	bic.w	r2, r2, #16
34187ff2:	e843 2100 	strex	r1, r2, [r3]
34187ff6:	2900      	cmp	r1, #0
34187ff8:	d1f7      	bne.n	34187fea <UART_CheckIdleState+0x18a>
34187ffa:	e7eb      	b.n	34187fd4 <UART_CheckIdleState+0x174>
34187ffc:	2208      	movs	r2, #8
34187ffe:	621a      	str	r2, [r3, #32]
34188000:	e853 2f00 	ldrex	r2, [r3]
34188004:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188008:	e843 2100 	strex	r1, r2, [r3]
3418800c:	2900      	cmp	r1, #0
3418800e:	d1f7      	bne.n	34188000 <UART_CheckIdleState+0x1a0>
34188010:	4828      	ldr	r0, [pc, #160]	@ (341880b4 <UART_CheckIdleState+0x254>)
34188012:	f103 0208 	add.w	r2, r3, #8
34188016:	e852 2f00 	ldrex	r2, [r2]
3418801a:	4002      	ands	r2, r0
3418801c:	f103 0508 	add.w	r5, r3, #8
34188020:	e845 2100 	strex	r1, r2, [r5]
34188024:	2900      	cmp	r1, #0
34188026:	d1f4      	bne.n	34188012 <UART_CheckIdleState+0x1b2>
34188028:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
3418802a:	2a01      	cmp	r2, #1
3418802c:	d00b      	beq.n	34188046 <UART_CheckIdleState+0x1e6>
3418802e:	2200      	movs	r2, #0
34188030:	2020      	movs	r0, #32
34188032:	2108      	movs	r1, #8
34188034:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34188038:	6762      	str	r2, [r4, #116]	@ 0x74
3418803a:	66e2      	str	r2, [r4, #108]	@ 0x6c
3418803c:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34188040:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34188044:	e766      	b.n	34187f14 <UART_CheckIdleState+0xb4>
34188046:	e853 2f00 	ldrex	r2, [r3]
3418804a:	f022 0210 	bic.w	r2, r2, #16
3418804e:	e843 2100 	strex	r1, r2, [r3]
34188052:	2900      	cmp	r1, #0
34188054:	d1f7      	bne.n	34188046 <UART_CheckIdleState+0x1e6>
34188056:	e7ea      	b.n	3418802e <UART_CheckIdleState+0x1ce>
34188058:	f44f 6200 	mov.w	r2, #2048	@ 0x800
3418805c:	621a      	str	r2, [r3, #32]
3418805e:	e853 2f00 	ldrex	r2, [r3]
34188062:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188066:	e843 2100 	strex	r1, r2, [r3]
3418806a:	2900      	cmp	r1, #0
3418806c:	d1f7      	bne.n	3418805e <UART_CheckIdleState+0x1fe>
3418806e:	4811      	ldr	r0, [pc, #68]	@ (341880b4 <UART_CheckIdleState+0x254>)
34188070:	f103 0208 	add.w	r2, r3, #8
34188074:	e852 2f00 	ldrex	r2, [r2]
34188078:	4002      	ands	r2, r0
3418807a:	f103 0508 	add.w	r5, r3, #8
3418807e:	e845 2100 	strex	r1, r2, [r5]
34188082:	2900      	cmp	r1, #0
34188084:	d1f4      	bne.n	34188070 <UART_CheckIdleState+0x210>
34188086:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188088:	2a01      	cmp	r2, #1
3418808a:	d00a      	beq.n	341880a2 <UART_CheckIdleState+0x242>
3418808c:	2200      	movs	r2, #0
3418808e:	2120      	movs	r1, #32
34188090:	6762      	str	r2, [r4, #116]	@ 0x74
34188092:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34188096:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
3418809a:	66e2      	str	r2, [r4, #108]	@ 0x6c
3418809c:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341880a0:	e738      	b.n	34187f14 <UART_CheckIdleState+0xb4>
341880a2:	e853 2f00 	ldrex	r2, [r3]
341880a6:	f022 0210 	bic.w	r2, r2, #16
341880aa:	e843 2100 	strex	r1, r2, [r3]
341880ae:	2900      	cmp	r1, #0
341880b0:	d1f7      	bne.n	341880a2 <UART_CheckIdleState+0x242>
341880b2:	e7eb      	b.n	3418808c <UART_CheckIdleState+0x22c>
341880b4:	effffffe 	.word	0xeffffffe

341880b8 <HAL_UART_Init>:
341880b8:	2800      	cmp	r0, #0
341880ba:	f000 80e2 	beq.w	34188282 <HAL_UART_Init+0x1ca>
341880be:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
341880c2:	b570      	push	{r4, r5, r6, lr}
341880c4:	4604      	mov	r4, r0
341880c6:	2b00      	cmp	r3, #0
341880c8:	d061      	beq.n	3418818e <HAL_UART_Init+0xd6>
341880ca:	2324      	movs	r3, #36	@ 0x24
341880cc:	6825      	ldr	r5, [r4, #0]
341880ce:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341880d2:	682b      	ldr	r3, [r5, #0]
341880d4:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
341880d6:	f023 0301 	bic.w	r3, r3, #1
341880da:	602b      	str	r3, [r5, #0]
341880dc:	2a00      	cmp	r2, #0
341880de:	d152      	bne.n	34188186 <HAL_UART_Init+0xce>
341880e0:	6926      	ldr	r6, [r4, #16]
341880e2:	68a3      	ldr	r3, [r4, #8]
341880e4:	6961      	ldr	r1, [r4, #20]
341880e6:	4333      	orrs	r3, r6
341880e8:	6828      	ldr	r0, [r5, #0]
341880ea:	69e2      	ldr	r2, [r4, #28]
341880ec:	430b      	orrs	r3, r1
341880ee:	499a      	ldr	r1, [pc, #616]	@ (34188358 <HAL_UART_Init+0x2a0>)
341880f0:	4313      	orrs	r3, r2
341880f2:	4001      	ands	r1, r0
341880f4:	430b      	orrs	r3, r1
341880f6:	602b      	str	r3, [r5, #0]
341880f8:	686b      	ldr	r3, [r5, #4]
341880fa:	68e0      	ldr	r0, [r4, #12]
341880fc:	4997      	ldr	r1, [pc, #604]	@ (3418835c <HAL_UART_Init+0x2a4>)
341880fe:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
34188102:	4303      	orrs	r3, r0
34188104:	428d      	cmp	r5, r1
34188106:	606b      	str	r3, [r5, #4]
34188108:	6a66      	ldr	r6, [r4, #36]	@ 0x24
3418810a:	69a3      	ldr	r3, [r4, #24]
3418810c:	f000 8113 	beq.w	34188336 <HAL_UART_Init+0x27e>
34188110:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
34188114:	428d      	cmp	r5, r1
34188116:	f000 80b9 	beq.w	3418828c <HAL_UART_Init+0x1d4>
3418811a:	68a9      	ldr	r1, [r5, #8]
3418811c:	6a20      	ldr	r0, [r4, #32]
3418811e:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
34188122:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
34188126:	4303      	orrs	r3, r0
34188128:	430b      	orrs	r3, r1
3418812a:	60ab      	str	r3, [r5, #8]
3418812c:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
3418812e:	498c      	ldr	r1, [pc, #560]	@ (34188360 <HAL_UART_Init+0x2a8>)
34188130:	f023 030f 	bic.w	r3, r3, #15
34188134:	4333      	orrs	r3, r6
34188136:	428d      	cmp	r5, r1
34188138:	62eb      	str	r3, [r5, #44]	@ 0x2c
3418813a:	d02d      	beq.n	34188198 <HAL_UART_Init+0xe0>
3418813c:	4b89      	ldr	r3, [pc, #548]	@ (34188364 <HAL_UART_Init+0x2ac>)
3418813e:	429d      	cmp	r5, r3
34188140:	d065      	beq.n	3418820e <HAL_UART_Init+0x156>
34188142:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34188146:	429d      	cmp	r5, r3
34188148:	f000 8098 	beq.w	3418827c <HAL_UART_Init+0x1c4>
3418814c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34188150:	429d      	cmp	r5, r3
34188152:	f000 8088 	beq.w	34188266 <HAL_UART_Init+0x1ae>
34188156:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
3418815a:	f000 8094 	beq.w	34188286 <HAL_UART_Init+0x1ce>
3418815e:	4b82      	ldr	r3, [pc, #520]	@ (34188368 <HAL_UART_Init+0x2b0>)
34188160:	429d      	cmp	r5, r3
34188162:	f000 80da 	beq.w	3418831a <HAL_UART_Init+0x262>
34188166:	4b81      	ldr	r3, [pc, #516]	@ (3418836c <HAL_UART_Init+0x2b4>)
34188168:	429d      	cmp	r5, r3
3418816a:	f000 80cc 	beq.w	34188306 <HAL_UART_Init+0x24e>
3418816e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34188172:	429d      	cmp	r5, r3
34188174:	f000 80d4 	beq.w	34188320 <HAL_UART_Init+0x268>
34188178:	4b7d      	ldr	r3, [pc, #500]	@ (34188370 <HAL_UART_Init+0x2b8>)
3418817a:	429d      	cmp	r5, r3
3418817c:	f040 80d3 	bne.w	34188326 <HAL_UART_Init+0x26e>
34188180:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
34188184:	e00a      	b.n	3418819c <HAL_UART_Init+0xe4>
34188186:	4620      	mov	r0, r4
34188188:	f7ff fe12 	bl	34187db0 <UART_AdvFeatureConfig>
3418818c:	e7a8      	b.n	341880e0 <HAL_UART_Init+0x28>
3418818e:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
34188192:	f000 f9dd 	bl	34188550 <HAL_UART_MspInit>
34188196:	e798      	b.n	341880ca <HAL_UART_Init+0x12>
34188198:	f44f 7180 	mov.w	r1, #256	@ 0x100
3418819c:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
341881a0:	f04f 0000 	mov.w	r0, #0
341881a4:	d03a      	beq.n	3418821c <HAL_UART_Init+0x164>
341881a6:	f7fe fcf3 	bl	34186b90 <HAL_RCCEx_GetPeriphCLKFreq>
341881aa:	b1c8      	cbz	r0, 341881e0 <HAL_UART_Init+0x128>
341881ac:	4a71      	ldr	r2, [pc, #452]	@ (34188374 <HAL_UART_Init+0x2bc>)
341881ae:	6a61      	ldr	r1, [r4, #36]	@ 0x24
341881b0:	6863      	ldr	r3, [r4, #4]
341881b2:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
341881b6:	f64f 72ef 	movw	r2, #65519	@ 0xffef
341881ba:	fbb0 f0f1 	udiv	r0, r0, r1
341881be:	eb00 0053 	add.w	r0, r0, r3, lsr #1
341881c2:	fbb0 f0f3 	udiv	r0, r0, r3
341881c6:	f1a0 0310 	sub.w	r3, r0, #16
341881ca:	4293      	cmp	r3, r2
341881cc:	d84e      	bhi.n	3418826c <HAL_UART_Init+0x1b4>
341881ce:	2200      	movs	r2, #0
341881d0:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
341881d4:	6823      	ldr	r3, [r4, #0]
341881d6:	60d8      	str	r0, [r3, #12]
341881d8:	6762      	str	r2, [r4, #116]	@ 0x74
341881da:	66a1      	str	r1, [r4, #104]	@ 0x68
341881dc:	67a2      	str	r2, [r4, #120]	@ 0x78
341881de:	e005      	b.n	341881ec <HAL_UART_Init+0x134>
341881e0:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
341881e4:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
341881e8:	6823      	ldr	r3, [r4, #0]
341881ea:	66a2      	str	r2, [r4, #104]	@ 0x68
341881ec:	685a      	ldr	r2, [r3, #4]
341881ee:	4620      	mov	r0, r4
341881f0:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
341881f4:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
341881f8:	605a      	str	r2, [r3, #4]
341881fa:	689a      	ldr	r2, [r3, #8]
341881fc:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
34188200:	609a      	str	r2, [r3, #8]
34188202:	681a      	ldr	r2, [r3, #0]
34188204:	f042 0201 	orr.w	r2, r2, #1
34188208:	601a      	str	r2, [r3, #0]
3418820a:	f7ff be29 	b.w	34187e60 <UART_CheckIdleState>
3418820e:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34188212:	f44f 7100 	mov.w	r1, #512	@ 0x200
34188216:	f04f 0000 	mov.w	r0, #0
3418821a:	d1c4      	bne.n	341881a6 <HAL_UART_Init+0xee>
3418821c:	f7fe fcb8 	bl	34186b90 <HAL_RCCEx_GetPeriphCLKFreq>
34188220:	2800      	cmp	r0, #0
34188222:	d0dd      	beq.n	341881e0 <HAL_UART_Init+0x128>
34188224:	4a53      	ldr	r2, [pc, #332]	@ (34188374 <HAL_UART_Init+0x2bc>)
34188226:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34188228:	6863      	ldr	r3, [r4, #4]
3418822a:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
3418822e:	085a      	lsrs	r2, r3, #1
34188230:	fbb0 f0f1 	udiv	r0, r0, r1
34188234:	eb02 0240 	add.w	r2, r2, r0, lsl #1
34188238:	fbb2 f2f3 	udiv	r2, r2, r3
3418823c:	f64f 71ef 	movw	r1, #65519	@ 0xffef
34188240:	f1a2 0310 	sub.w	r3, r2, #16
34188244:	428b      	cmp	r3, r1
34188246:	d811      	bhi.n	3418826c <HAL_UART_Init+0x1b4>
34188248:	2000      	movs	r0, #0
3418824a:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
3418824e:	f022 010f 	bic.w	r1, r2, #15
34188252:	6823      	ldr	r3, [r4, #0]
34188254:	b289      	uxth	r1, r1
34188256:	f3c2 0242 	ubfx	r2, r2, #1, #3
3418825a:	430a      	orrs	r2, r1
3418825c:	60da      	str	r2, [r3, #12]
3418825e:	6760      	str	r0, [r4, #116]	@ 0x74
34188260:	66a5      	str	r5, [r4, #104]	@ 0x68
34188262:	67a0      	str	r0, [r4, #120]	@ 0x78
34188264:	e7c2      	b.n	341881ec <HAL_UART_Init+0x134>
34188266:	f44f 6100 	mov.w	r1, #2048	@ 0x800
3418826a:	e797      	b.n	3418819c <HAL_UART_Init+0xe4>
3418826c:	2300      	movs	r3, #0
3418826e:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34188272:	2001      	movs	r0, #1
34188274:	6763      	str	r3, [r4, #116]	@ 0x74
34188276:	66a2      	str	r2, [r4, #104]	@ 0x68
34188278:	67a3      	str	r3, [r4, #120]	@ 0x78
3418827a:	bd70      	pop	{r4, r5, r6, pc}
3418827c:	f44f 6180 	mov.w	r1, #1024	@ 0x400
34188280:	e78c      	b.n	3418819c <HAL_UART_Init+0xe4>
34188282:	2001      	movs	r0, #1
34188284:	4770      	bx	lr
34188286:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
3418828a:	e787      	b.n	3418819c <HAL_UART_Init+0xe4>
3418828c:	2000      	movs	r0, #0
3418828e:	2100      	movs	r1, #0
34188290:	68aa      	ldr	r2, [r5, #8]
34188292:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34188296:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
3418829a:	431a      	orrs	r2, r3
3418829c:	60aa      	str	r2, [r5, #8]
3418829e:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
341882a0:	f023 030f 	bic.w	r3, r3, #15
341882a4:	4333      	orrs	r3, r6
341882a6:	62eb      	str	r3, [r5, #44]	@ 0x2c
341882a8:	f7fe fc72 	bl	34186b90 <HAL_RCCEx_GetPeriphCLKFreq>
341882ac:	b370      	cbz	r0, 3418830c <HAL_UART_Init+0x254>
341882ae:	4b31      	ldr	r3, [pc, #196]	@ (34188374 <HAL_UART_Init+0x2bc>)
341882b0:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341882b2:	6865      	ldr	r5, [r4, #4]
341882b4:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
341882b8:	eb05 0345 	add.w	r3, r5, r5, lsl #1
341882bc:	fbb0 f1f2 	udiv	r1, r0, r2
341882c0:	4299      	cmp	r1, r3
341882c2:	d3d3      	bcc.n	3418826c <HAL_UART_Init+0x1b4>
341882c4:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
341882c8:	d8d0      	bhi.n	3418826c <HAL_UART_Init+0x1b4>
341882ca:	2300      	movs	r3, #0
341882cc:	4619      	mov	r1, r3
341882ce:	f7f8 fa5f 	bl	34180790 <__aeabi_uldivmod>
341882d2:	0869      	lsrs	r1, r5, #1
341882d4:	4603      	mov	r3, r0
341882d6:	f44f 7680 	mov.w	r6, #256	@ 0x100
341882da:	4608      	mov	r0, r1
341882dc:	2100      	movs	r1, #0
341882de:	462a      	mov	r2, r5
341882e0:	fbe3 0106 	umlal	r0, r1, r3, r6
341882e4:	2300      	movs	r3, #0
341882e6:	f7f8 fa53 	bl	34180790 <__aeabi_uldivmod>
341882ea:	4b23      	ldr	r3, [pc, #140]	@ (34188378 <HAL_UART_Init+0x2c0>)
341882ec:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
341882f0:	429a      	cmp	r2, r3
341882f2:	d8bb      	bhi.n	3418826c <HAL_UART_Init+0x1b4>
341882f4:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
341882f8:	2100      	movs	r1, #0
341882fa:	6823      	ldr	r3, [r4, #0]
341882fc:	60d8      	str	r0, [r3, #12]
341882fe:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
34188302:	66a2      	str	r2, [r4, #104]	@ 0x68
34188304:	e772      	b.n	341881ec <HAL_UART_Init+0x134>
34188306:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
3418830a:	e747      	b.n	3418819c <HAL_UART_Init+0xe4>
3418830c:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34188310:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34188314:	6823      	ldr	r3, [r4, #0]
34188316:	66a2      	str	r2, [r4, #104]	@ 0x68
34188318:	e768      	b.n	341881ec <HAL_UART_Init+0x134>
3418831a:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
3418831e:	e73d      	b.n	3418819c <HAL_UART_Init+0xe4>
34188320:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
34188324:	e73a      	b.n	3418819c <HAL_UART_Init+0xe4>
34188326:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
3418832a:	1a69      	subs	r1, r5, r1
3418832c:	fab1 f181 	clz	r1, r1
34188330:	0949      	lsrs	r1, r1, #5
34188332:	0449      	lsls	r1, r1, #17
34188334:	e732      	b.n	3418819c <HAL_UART_Init+0xe4>
34188336:	68aa      	ldr	r2, [r5, #8]
34188338:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
3418833c:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34188340:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34188344:	431a      	orrs	r2, r3
34188346:	60aa      	str	r2, [r5, #8]
34188348:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
3418834a:	2100      	movs	r1, #0
3418834c:	f023 030f 	bic.w	r3, r3, #15
34188350:	4333      	orrs	r3, r6
34188352:	62eb      	str	r3, [r5, #44]	@ 0x2c
34188354:	e7a8      	b.n	341882a8 <HAL_UART_Init+0x1f0>
34188356:	bf00      	nop
34188358:	cfff69f3 	.word	0xcfff69f3
3418835c:	56000c00 	.word	0x56000c00
34188360:	52001000 	.word	0x52001000
34188364:	50004400 	.word	0x50004400
34188368:	52001400 	.word	0x52001400
3418836c:	50007800 	.word	0x50007800
34188370:	52001800 	.word	0x52001800
34188374:	3418c690 	.word	0x3418c690
34188378:	000ffcff 	.word	0x000ffcff

3418837c <HAL_UARTEx_DisableFifoMode>:
3418837c:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34188380:	2a01      	cmp	r2, #1
34188382:	d017      	beq.n	341883b4 <HAL_UARTEx_DisableFifoMode+0x38>
34188384:	4603      	mov	r3, r0
34188386:	2024      	movs	r0, #36	@ 0x24
34188388:	2100      	movs	r1, #0
3418838a:	b430      	push	{r4, r5}
3418838c:	2520      	movs	r5, #32
3418838e:	681a      	ldr	r2, [r3, #0]
34188390:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34188394:	6814      	ldr	r4, [r2, #0]
34188396:	6810      	ldr	r0, [r2, #0]
34188398:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
3418839c:	f020 0001 	bic.w	r0, r0, #1
341883a0:	6010      	str	r0, [r2, #0]
341883a2:	6659      	str	r1, [r3, #100]	@ 0x64
341883a4:	6014      	str	r4, [r2, #0]
341883a6:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
341883aa:	4608      	mov	r0, r1
341883ac:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
341883b0:	bc30      	pop	{r4, r5}
341883b2:	4770      	bx	lr
341883b4:	2002      	movs	r0, #2
341883b6:	4770      	bx	lr

341883b8 <HAL_UARTEx_SetTxFifoThreshold>:
341883b8:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
341883bc:	2a01      	cmp	r2, #1
341883be:	d038      	beq.n	34188432 <HAL_UARTEx_SetTxFifoThreshold+0x7a>
341883c0:	4603      	mov	r3, r0
341883c2:	2024      	movs	r0, #36	@ 0x24
341883c4:	681a      	ldr	r2, [r3, #0]
341883c6:	b570      	push	{r4, r5, r6, lr}
341883c8:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
341883cc:	6814      	ldr	r4, [r2, #0]
341883ce:	6810      	ldr	r0, [r2, #0]
341883d0:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
341883d2:	f020 0001 	bic.w	r0, r0, #1
341883d6:	6010      	str	r0, [r2, #0]
341883d8:	6890      	ldr	r0, [r2, #8]
341883da:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
341883de:	4301      	orrs	r1, r0
341883e0:	6091      	str	r1, [r2, #8]
341883e2:	b31d      	cbz	r5, 3418842c <HAL_UARTEx_SetTxFifoThreshold+0x74>
341883e4:	6891      	ldr	r1, [r2, #8]
341883e6:	6890      	ldr	r0, [r2, #8]
341883e8:	4e13      	ldr	r6, [pc, #76]	@ (34188438 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
341883ea:	4d14      	ldr	r5, [pc, #80]	@ (3418843c <HAL_UARTEx_SetTxFifoThreshold+0x84>)
341883ec:	ea4f 7e50 	mov.w	lr, r0, lsr #29
341883f0:	f3c1 6c42 	ubfx	ip, r1, #25, #3
341883f4:	f816 000e 	ldrb.w	r0, [r6, lr]
341883f8:	f816 100c 	ldrb.w	r1, [r6, ip]
341883fc:	f815 600e 	ldrb.w	r6, [r5, lr]
34188400:	f815 500c 	ldrb.w	r5, [r5, ip]
34188404:	0100      	lsls	r0, r0, #4
34188406:	0109      	lsls	r1, r1, #4
34188408:	fbb0 f0f6 	udiv	r0, r0, r6
3418840c:	fbb1 f1f5 	udiv	r1, r1, r5
34188410:	f04f 0c00 	mov.w	ip, #0
34188414:	2520      	movs	r5, #32
34188416:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
3418841a:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
3418841e:	6014      	str	r4, [r2, #0]
34188420:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34188424:	4660      	mov	r0, ip
34188426:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
3418842a:	bd70      	pop	{r4, r5, r6, pc}
3418842c:	2101      	movs	r1, #1
3418842e:	4608      	mov	r0, r1
34188430:	e7ee      	b.n	34188410 <HAL_UARTEx_SetTxFifoThreshold+0x58>
34188432:	2002      	movs	r0, #2
34188434:	4770      	bx	lr
34188436:	bf00      	nop
34188438:	3418c6b0 	.word	0x3418c6b0
3418843c:	3418c6a8 	.word	0x3418c6a8

34188440 <HAL_UARTEx_SetRxFifoThreshold>:
34188440:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34188444:	2a01      	cmp	r2, #1
34188446:	d038      	beq.n	341884ba <HAL_UARTEx_SetRxFifoThreshold+0x7a>
34188448:	4603      	mov	r3, r0
3418844a:	2024      	movs	r0, #36	@ 0x24
3418844c:	681a      	ldr	r2, [r3, #0]
3418844e:	b570      	push	{r4, r5, r6, lr}
34188450:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34188454:	6814      	ldr	r4, [r2, #0]
34188456:	6810      	ldr	r0, [r2, #0]
34188458:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
3418845a:	f020 0001 	bic.w	r0, r0, #1
3418845e:	6010      	str	r0, [r2, #0]
34188460:	6890      	ldr	r0, [r2, #8]
34188462:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
34188466:	4301      	orrs	r1, r0
34188468:	6091      	str	r1, [r2, #8]
3418846a:	b31d      	cbz	r5, 341884b4 <HAL_UARTEx_SetRxFifoThreshold+0x74>
3418846c:	6891      	ldr	r1, [r2, #8]
3418846e:	6890      	ldr	r0, [r2, #8]
34188470:	4e13      	ldr	r6, [pc, #76]	@ (341884c0 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
34188472:	4d14      	ldr	r5, [pc, #80]	@ (341884c4 <HAL_UARTEx_SetRxFifoThreshold+0x84>)
34188474:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34188478:	f3c1 6c42 	ubfx	ip, r1, #25, #3
3418847c:	f816 000e 	ldrb.w	r0, [r6, lr]
34188480:	f816 100c 	ldrb.w	r1, [r6, ip]
34188484:	f815 600e 	ldrb.w	r6, [r5, lr]
34188488:	f815 500c 	ldrb.w	r5, [r5, ip]
3418848c:	0100      	lsls	r0, r0, #4
3418848e:	0109      	lsls	r1, r1, #4
34188490:	fbb0 f0f6 	udiv	r0, r0, r6
34188494:	fbb1 f1f5 	udiv	r1, r1, r5
34188498:	f04f 0c00 	mov.w	ip, #0
3418849c:	2520      	movs	r5, #32
3418849e:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
341884a2:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
341884a6:	6014      	str	r4, [r2, #0]
341884a8:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
341884ac:	4660      	mov	r0, ip
341884ae:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
341884b2:	bd70      	pop	{r4, r5, r6, pc}
341884b4:	2101      	movs	r1, #1
341884b6:	4608      	mov	r0, r1
341884b8:	e7ee      	b.n	34188498 <HAL_UARTEx_SetRxFifoThreshold+0x58>
341884ba:	2002      	movs	r0, #2
341884bc:	4770      	bx	lr
341884be:	bf00      	nop
341884c0:	3418c6b0 	.word	0x3418c6b0
341884c4:	3418c6a8 	.word	0x3418c6a8

341884c8 <BSP_LED_Init>:
341884c8:	2140      	movs	r1, #64	@ 0x40
341884ca:	b5f0      	push	{r4, r5, r6, r7, lr}
341884cc:	4a14      	ldr	r2, [pc, #80]	@ (34188520 <BSP_LED_Init+0x58>)
341884ce:	b089      	sub	sp, #36	@ 0x24
341884d0:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
341884d4:	4603      	mov	r3, r0
341884d6:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
341884da:	b9d0      	cbnz	r0, 34188512 <BSP_LED_Init+0x4a>
341884dc:	9200      	str	r2, [sp, #0]
341884de:	9a00      	ldr	r2, [sp, #0]
341884e0:	2701      	movs	r7, #1
341884e2:	2400      	movs	r4, #0
341884e4:	2203      	movs	r2, #3
341884e6:	480f      	ldr	r0, [pc, #60]	@ (34188524 <BSP_LED_Init+0x5c>)
341884e8:	490f      	ldr	r1, [pc, #60]	@ (34188528 <BSP_LED_Init+0x60>)
341884ea:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
341884ee:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
341884f2:	4628      	mov	r0, r5
341884f4:	a903      	add	r1, sp, #12
341884f6:	e9cd 4205 	strd	r4, r2, [sp, #20]
341884fa:	e9cd 6703 	strd	r6, r7, [sp, #12]
341884fe:	f7f9 fc53 	bl	34181da8 <HAL_GPIO_Init>
34188502:	4628      	mov	r0, r5
34188504:	463a      	mov	r2, r7
34188506:	4631      	mov	r1, r6
34188508:	f7f9 fe48 	bl	3418219c <HAL_GPIO_WritePin>
3418850c:	4620      	mov	r0, r4
3418850e:	b009      	add	sp, #36	@ 0x24
34188510:	bdf0      	pop	{r4, r5, r6, r7, pc}
34188512:	2801      	cmp	r0, #1
34188514:	bf0b      	itete	eq
34188516:	9201      	streq	r2, [sp, #4]
34188518:	9202      	strne	r2, [sp, #8]
3418851a:	9a01      	ldreq	r2, [sp, #4]
3418851c:	9a02      	ldrne	r2, [sp, #8]
3418851e:	e7df      	b.n	341884e0 <BSP_LED_Init+0x18>
34188520:	56028000 	.word	0x56028000
34188524:	3418c6b8 	.word	0x3418c6b8
34188528:	3418c6c4 	.word	0x3418c6c4

3418852c <BSP_LED_On>:
3418852c:	b508      	push	{r3, lr}
3418852e:	4905      	ldr	r1, [pc, #20]	@ (34188544 <BSP_LED_On+0x18>)
34188530:	4b05      	ldr	r3, [pc, #20]	@ (34188548 <BSP_LED_On+0x1c>)
34188532:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
34188536:	2200      	movs	r2, #0
34188538:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
3418853c:	f7f9 fe2e 	bl	3418219c <HAL_GPIO_WritePin>
34188540:	2000      	movs	r0, #0
34188542:	bd08      	pop	{r3, pc}
34188544:	3418c6c4 	.word	0x3418c6c4
34188548:	3418c6b8 	.word	0x3418c6b8

3418854c <HAL_MspInit>:
3418854c:	4770      	bx	lr
3418854e:	bf00      	nop

34188550 <HAL_UART_MspInit>:
34188550:	b570      	push	{r4, r5, r6, lr}
34188552:	2100      	movs	r1, #0
34188554:	4604      	mov	r4, r0
34188556:	b0ec      	sub	sp, #432	@ 0x1b0
34188558:	f44f 72c8 	mov.w	r2, #400	@ 0x190
3418855c:	a808      	add	r0, sp, #32
3418855e:	e9cd 1102 	strd	r1, r1, [sp, #8]
34188562:	e9cd 1104 	strd	r1, r1, [sp, #16]
34188566:	9106      	str	r1, [sp, #24]
34188568:	f002 f99a 	bl	3418a8a0 <memset>
3418856c:	4b1c      	ldr	r3, [pc, #112]	@ (341885e0 <HAL_UART_MspInit+0x90>)
3418856e:	6822      	ldr	r2, [r4, #0]
34188570:	429a      	cmp	r2, r3
34188572:	d001      	beq.n	34188578 <HAL_UART_MspInit+0x28>
34188574:	b06c      	add	sp, #432	@ 0x1b0
34188576:	bd70      	pop	{r4, r5, r6, pc}
34188578:	2200      	movs	r2, #0
3418857a:	f44f 7380 	mov.w	r3, #256	@ 0x100
3418857e:	4919      	ldr	r1, [pc, #100]	@ (341885e4 <HAL_UART_MspInit+0x94>)
34188580:	a808      	add	r0, sp, #32
34188582:	e9cd 2308 	strd	r2, r3, [sp, #32]
34188586:	915c      	str	r1, [sp, #368]	@ 0x170
34188588:	f7fa fea4 	bl	341832d4 <HAL_RCCEx_PeriphCLKConfig>
3418858c:	b9d8      	cbnz	r0, 341885c6 <HAL_UART_MspInit+0x76>
3418858e:	2410      	movs	r4, #16
34188590:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 341885d0 <HAL_UART_MspInit+0x80>
34188594:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 341885d8 <HAL_UART_MspInit+0x88>
34188598:	2507      	movs	r5, #7
3418859a:	4b13      	ldr	r3, [pc, #76]	@ (341885e8 <HAL_UART_MspInit+0x98>)
3418859c:	a902      	add	r1, sp, #8
3418859e:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
341885a2:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
341885a6:	4811      	ldr	r0, [pc, #68]	@ (341885ec <HAL_UART_MspInit+0x9c>)
341885a8:	9601      	str	r6, [sp, #4]
341885aa:	9e01      	ldr	r6, [sp, #4]
341885ac:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
341885b0:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
341885b4:	ed81 7f00 	vstrw.32	q3, [r1, #0]
341885b8:	9300      	str	r3, [sp, #0]
341885ba:	9b00      	ldr	r3, [sp, #0]
341885bc:	9506      	str	r5, [sp, #24]
341885be:	f7f9 fbf3 	bl	34181da8 <HAL_GPIO_Init>
341885c2:	b06c      	add	sp, #432	@ 0x1b0
341885c4:	bd70      	pop	{r4, r5, r6, pc}
341885c6:	f7f8 fc67 	bl	34180e98 <Error_Handler>
341885ca:	e7e0      	b.n	3418858e <HAL_UART_MspInit+0x3e>
341885cc:	f3af 8000 	nop.w
341885d0:	00000060 	.word	0x00000060
341885d4:	00000002 	.word	0x00000002
341885d8:	00000001 	.word	0x00000001
341885dc:	00000003 	.word	0x00000003
341885e0:	52001000 	.word	0x52001000
341885e4:	07000030 	.word	0x07000030
341885e8:	56028000 	.word	0x56028000
341885ec:	56021000 	.word	0x56021000

341885f0 <NMI_Handler>:
341885f0:	e7fe      	b.n	341885f0 <NMI_Handler>
341885f2:	bf00      	nop

341885f4 <HardFault_Handler>:
341885f4:	e7fe      	b.n	341885f4 <HardFault_Handler>
341885f6:	bf00      	nop

341885f8 <MemManage_Handler>:
341885f8:	e7fe      	b.n	341885f8 <MemManage_Handler>
341885fa:	bf00      	nop

341885fc <BusFault_Handler>:
341885fc:	e7fe      	b.n	341885fc <BusFault_Handler>
341885fe:	bf00      	nop

34188600 <UsageFault_Handler>:
34188600:	e7fe      	b.n	34188600 <UsageFault_Handler>
34188602:	bf00      	nop

34188604 <SecureFault_Handler>:
34188604:	e7fe      	b.n	34188604 <SecureFault_Handler>
34188606:	bf00      	nop

34188608 <SVC_Handler>:
34188608:	4770      	bx	lr
3418860a:	bf00      	nop

3418860c <DebugMon_Handler>:
3418860c:	4770      	bx	lr
3418860e:	bf00      	nop

34188610 <PendSV_Handler>:
34188610:	4770      	bx	lr
34188612:	bf00      	nop

34188614 <SysTick_Handler>:
34188614:	f7f9 bb50 	b.w	34181cb8 <HAL_IncTick>

34188618 <_getpid>:
34188618:	2001      	movs	r0, #1
3418861a:	4770      	bx	lr

3418861c <_kill>:
3418861c:	b508      	push	{r3, lr}
3418861e:	f002 f991 	bl	3418a944 <__errno>
34188622:	2216      	movs	r2, #22
34188624:	4603      	mov	r3, r0
34188626:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418862a:	601a      	str	r2, [r3, #0]
3418862c:	bd08      	pop	{r3, pc}
3418862e:	bf00      	nop

34188630 <_exit>:
34188630:	b508      	push	{r3, lr}
34188632:	f002 f987 	bl	3418a944 <__errno>
34188636:	2316      	movs	r3, #22
34188638:	6003      	str	r3, [r0, #0]
3418863a:	e7fe      	b.n	3418863a <_exit+0xa>

3418863c <_read>:
3418863c:	b570      	push	{r4, r5, r6, lr}
3418863e:	1e16      	subs	r6, r2, #0
34188640:	dd07      	ble.n	34188652 <_read+0x16>
34188642:	460c      	mov	r4, r1
34188644:	198d      	adds	r5, r1, r6
34188646:	f3af 8000 	nop.w
3418864a:	f804 0b01 	strb.w	r0, [r4], #1
3418864e:	42a5      	cmp	r5, r4
34188650:	d1f9      	bne.n	34188646 <_read+0xa>
34188652:	4630      	mov	r0, r6
34188654:	bd70      	pop	{r4, r5, r6, pc}
34188656:	bf00      	nop

34188658 <_write>:
34188658:	b570      	push	{r4, r5, r6, lr}
3418865a:	1e16      	subs	r6, r2, #0
3418865c:	dd07      	ble.n	3418866e <_write+0x16>
3418865e:	460c      	mov	r4, r1
34188660:	198d      	adds	r5, r1, r6
34188662:	f814 0b01 	ldrb.w	r0, [r4], #1
34188666:	f7f8 fc07 	bl	34180e78 <__io_putchar>
3418866a:	42a5      	cmp	r5, r4
3418866c:	d1f9      	bne.n	34188662 <_write+0xa>
3418866e:	4630      	mov	r0, r6
34188670:	bd70      	pop	{r4, r5, r6, pc}
34188672:	bf00      	nop

34188674 <_close>:
34188674:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188678:	4770      	bx	lr
3418867a:	bf00      	nop

3418867c <_fstat>:
3418867c:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
34188680:	2000      	movs	r0, #0
34188682:	604b      	str	r3, [r1, #4]
34188684:	4770      	bx	lr
34188686:	bf00      	nop

34188688 <_isatty>:
34188688:	2001      	movs	r0, #1
3418868a:	4770      	bx	lr

3418868c <_lseek>:
3418868c:	2000      	movs	r0, #0
3418868e:	4770      	bx	lr

34188690 <_sbrk>:
34188690:	490d      	ldr	r1, [pc, #52]	@ (341886c8 <_sbrk+0x38>)
34188692:	4603      	mov	r3, r0
34188694:	b510      	push	{r4, lr}
34188696:	4a0d      	ldr	r2, [pc, #52]	@ (341886cc <_sbrk+0x3c>)
34188698:	4c0d      	ldr	r4, [pc, #52]	@ (341886d0 <_sbrk+0x40>)
3418869a:	6808      	ldr	r0, [r1, #0]
3418869c:	1b12      	subs	r2, r2, r4
3418869e:	b120      	cbz	r0, 341886aa <_sbrk+0x1a>
341886a0:	4403      	add	r3, r0
341886a2:	4293      	cmp	r3, r2
341886a4:	d807      	bhi.n	341886b6 <_sbrk+0x26>
341886a6:	600b      	str	r3, [r1, #0]
341886a8:	bd10      	pop	{r4, pc}
341886aa:	4c0a      	ldr	r4, [pc, #40]	@ (341886d4 <_sbrk+0x44>)
341886ac:	4620      	mov	r0, r4
341886ae:	4403      	add	r3, r0
341886b0:	4293      	cmp	r3, r2
341886b2:	600c      	str	r4, [r1, #0]
341886b4:	d9f7      	bls.n	341886a6 <_sbrk+0x16>
341886b6:	f002 f945 	bl	3418a944 <__errno>
341886ba:	220c      	movs	r2, #12
341886bc:	4603      	mov	r3, r0
341886be:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341886c2:	601a      	str	r2, [r3, #0]
341886c4:	bd10      	pop	{r4, pc}
341886c6:	bf00      	nop
341886c8:	341cb7e4 	.word	0x341cb7e4
341886cc:	34200000 	.word	0x34200000
341886d0:	00002000 	.word	0x00002000
341886d4:	341cb938 	.word	0x341cb938

341886d8 <SystemInit>:
341886d8:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
341886dc:	4b54      	ldr	r3, [pc, #336]	@ (34188830 <SystemInit+0x158>)
341886de:	4c55      	ldr	r4, [pc, #340]	@ (34188834 <SystemInit+0x15c>)
341886e0:	2200      	movs	r2, #0
341886e2:	609c      	str	r4, [r3, #8]
341886e4:	2001      	movs	r0, #1
341886e6:	f04f 0e04 	mov.w	lr, #4
341886ea:	2705      	movs	r7, #5
341886ec:	2606      	movs	r6, #6
341886ee:	2407      	movs	r4, #7
341886f0:	f04f 0902 	mov.w	r9, #2
341886f4:	f04f 0803 	mov.w	r8, #3
341886f8:	f240 2587 	movw	r5, #647	@ 0x287
341886fc:	494e      	ldr	r1, [pc, #312]	@ (34188838 <SystemInit+0x160>)
341886fe:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
34188702:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
34188706:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
3418870a:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
3418870e:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
34188712:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188716:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418871a:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
3418871e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188722:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188726:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
3418872a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418872e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188732:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
34188736:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418873a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418873e:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
34188742:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188746:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418874a:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
3418874e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188752:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188756:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
3418875a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418875e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188762:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
34188766:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418876a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418876e:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
34188772:	4c32      	ldr	r4, [pc, #200]	@ (3418883c <SystemInit+0x164>)
34188774:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188778:	689a      	ldr	r2, [r3, #8]
3418877a:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
3418877e:	6122      	str	r2, [r4, #16]
34188780:	4a2f      	ldr	r2, [pc, #188]	@ (34188840 <SystemInit+0x168>)
34188782:	2740      	movs	r7, #64	@ 0x40
34188784:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
34188788:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
3418878c:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
34188790:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
34188794:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188798:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
3418879c:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
341887a0:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
341887a4:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
341887a8:	6565      	str	r5, [r4, #84]	@ 0x54
341887aa:	65e5      	str	r5, [r4, #92]	@ 0x5c
341887ac:	6465      	str	r5, [r4, #68]	@ 0x44
341887ae:	64e5      	str	r5, [r4, #76]	@ 0x4c
341887b0:	6665      	str	r5, [r4, #100]	@ 0x64
341887b2:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
341887b4:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
341887b8:	63d5      	str	r5, [r2, #60]	@ 0x3c
341887ba:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
341887bc:	f045 0510 	orr.w	r5, r5, #16
341887c0:	63d5      	str	r5, [r2, #60]	@ 0x3c
341887c2:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
341887c4:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
341887c8:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341887cc:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
341887d0:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
341887d4:	f042 0210 	orr.w	r2, r2, #16
341887d8:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
341887dc:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
341887e0:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
341887e4:	f022 0210 	bic.w	r2, r2, #16
341887e8:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
341887ec:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
341887f0:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
341887f4:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
341887f8:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
341887fc:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188800:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
34188804:	6922      	ldr	r2, [r4, #16]
34188806:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
3418880a:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
3418880e:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
34188812:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
34188816:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
3418881a:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
3418881e:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
34188822:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
34188826:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
3418882a:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418882e:	bf00      	nop
34188830:	e000ed00 	.word	0xe000ed00
34188834:	34180400 	.word	0x34180400
34188838:	56028000 	.word	0x56028000
3418883c:	56008000 	.word	0x56008000
34188840:	56024800 	.word	0x56024800

34188844 <SystemCoreClockUpdate>:
34188844:	4a71      	ldr	r2, [pc, #452]	@ (34188a0c <SystemCoreClockUpdate+0x1c8>)
34188846:	6a13      	ldr	r3, [r2, #32]
34188848:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
3418884c:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188850:	d03a      	beq.n	341888c8 <SystemCoreClockUpdate+0x84>
34188852:	d808      	bhi.n	34188866 <SystemCoreClockUpdate+0x22>
34188854:	2b00      	cmp	r3, #0
34188856:	d03b      	beq.n	341888d0 <SystemCoreClockUpdate+0x8c>
34188858:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418885a:	0598      	lsls	r0, r3, #22
3418885c:	d444      	bmi.n	341888e8 <SystemCoreClockUpdate+0xa4>
3418885e:	4b6c      	ldr	r3, [pc, #432]	@ (34188a10 <SystemCoreClockUpdate+0x1cc>)
34188860:	4a6c      	ldr	r2, [pc, #432]	@ (34188a14 <SystemCoreClockUpdate+0x1d0>)
34188862:	6013      	str	r3, [r2, #0]
34188864:	4770      	bx	lr
34188866:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
3418886a:	d139      	bne.n	341888e0 <SystemCoreClockUpdate+0x9c>
3418886c:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188870:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188874:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188878:	d03a      	beq.n	341888f0 <SystemCoreClockUpdate+0xac>
3418887a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418887e:	f000 8089 	beq.w	34188994 <SystemCoreClockUpdate+0x150>
34188882:	2b00      	cmp	r3, #0
34188884:	d17b      	bne.n	3418897e <SystemCoreClockUpdate+0x13a>
34188886:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
3418888a:	0119      	lsls	r1, r3, #4
3418888c:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188890:	f140 808c 	bpl.w	341889ac <SystemCoreClockUpdate+0x168>
34188894:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188898:	f000 809f 	beq.w	341889da <SystemCoreClockUpdate+0x196>
3418889c:	f200 8092 	bhi.w	341889c4 <SystemCoreClockUpdate+0x180>
341888a0:	2800      	cmp	r0, #0
341888a2:	f000 8088 	beq.w	341889b6 <SystemCoreClockUpdate+0x172>
341888a6:	4b59      	ldr	r3, [pc, #356]	@ (34188a0c <SystemCoreClockUpdate+0x1c8>)
341888a8:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341888aa:	059b      	lsls	r3, r3, #22
341888ac:	f100 80a3 	bmi.w	341889f6 <SystemCoreClockUpdate+0x1b2>
341888b0:	4b57      	ldr	r3, [pc, #348]	@ (34188a10 <SystemCoreClockUpdate+0x1cc>)
341888b2:	4a56      	ldr	r2, [pc, #344]	@ (34188a0c <SystemCoreClockUpdate+0x1c8>)
341888b4:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
341888b8:	f3c2 4207 	ubfx	r2, r2, #16, #8
341888bc:	3201      	adds	r2, #1
341888be:	fbb3 f3f2 	udiv	r3, r3, r2
341888c2:	4a54      	ldr	r2, [pc, #336]	@ (34188a14 <SystemCoreClockUpdate+0x1d0>)
341888c4:	6013      	str	r3, [r2, #0]
341888c6:	4770      	bx	lr
341888c8:	4b53      	ldr	r3, [pc, #332]	@ (34188a18 <SystemCoreClockUpdate+0x1d4>)
341888ca:	4a52      	ldr	r2, [pc, #328]	@ (34188a14 <SystemCoreClockUpdate+0x1d0>)
341888cc:	6013      	str	r3, [r2, #0]
341888ce:	4770      	bx	lr
341888d0:	6c92      	ldr	r2, [r2, #72]	@ 0x48
341888d2:	4b52      	ldr	r3, [pc, #328]	@ (34188a1c <SystemCoreClockUpdate+0x1d8>)
341888d4:	f3c2 12c1 	ubfx	r2, r2, #7, #2
341888d8:	40d3      	lsrs	r3, r2
341888da:	4a4e      	ldr	r2, [pc, #312]	@ (34188a14 <SystemCoreClockUpdate+0x1d0>)
341888dc:	6013      	str	r3, [r2, #0]
341888de:	4770      	bx	lr
341888e0:	2300      	movs	r3, #0
341888e2:	4a4c      	ldr	r2, [pc, #304]	@ (34188a14 <SystemCoreClockUpdate+0x1d0>)
341888e4:	6013      	str	r3, [r2, #0]
341888e6:	4770      	bx	lr
341888e8:	4b4d      	ldr	r3, [pc, #308]	@ (34188a20 <SystemCoreClockUpdate+0x1dc>)
341888ea:	4a4a      	ldr	r2, [pc, #296]	@ (34188a14 <SystemCoreClockUpdate+0x1d0>)
341888ec:	6013      	str	r3, [r2, #0]
341888ee:	4770      	bx	lr
341888f0:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
341888f4:	0119      	lsls	r1, r3, #4
341888f6:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341888fa:	d4cb      	bmi.n	34188894 <SystemCoreClockUpdate+0x50>
341888fc:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188900:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188904:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188908:	f3c3 230b 	ubfx	r3, r3, #8, #12
3418890c:	ee07 3a90 	vmov	s15, r3
34188910:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188914:	ee06 3a90 	vmov	s13, r3
34188918:	f3c2 63c2 	ubfx	r3, r2, #27, #3
3418891c:	ee06 3a10 	vmov	s12, r3
34188920:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188924:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188928:	ee05 ca90 	vmov	s11, ip
3418892c:	ee07 3a10 	vmov	s14, r3
34188930:	d05e      	beq.n	341889f0 <SystemCoreClockUpdate+0x1ac>
34188932:	d84c      	bhi.n	341889ce <SystemCoreClockUpdate+0x18a>
34188934:	2800      	cmp	r0, #0
34188936:	d052      	beq.n	341889de <SystemCoreClockUpdate+0x19a>
34188938:	4b34      	ldr	r3, [pc, #208]	@ (34188a0c <SystemCoreClockUpdate+0x1c8>)
3418893a:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
3418893c:	059a      	lsls	r2, r3, #22
3418893e:	d561      	bpl.n	34188a04 <SystemCoreClockUpdate+0x1c0>
34188940:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188a20 <SystemCoreClockUpdate+0x1dc>
34188944:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188948:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418894c:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188950:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188a24 <SystemCoreClockUpdate+0x1e0>
34188954:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188958:	eef8 5ae5 	vcvt.f32.s32	s11, s11
3418895c:	ee67 7a85 	vmul.f32	s15, s15, s10
34188960:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188964:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188968:	eec7 6aa5 	vdiv.f32	s13, s15, s11
3418896c:	ee26 7a07 	vmul.f32	s14, s12, s14
34188970:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188974:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188978:	ee17 3a90 	vmov	r3, s15
3418897c:	e799      	b.n	341888b2 <SystemCoreClockUpdate+0x6e>
3418897e:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188982:	0119      	lsls	r1, r3, #4
34188984:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188988:	d484      	bmi.n	34188894 <SystemCoreClockUpdate+0x50>
3418898a:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
3418898e:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188992:	e7b7      	b.n	34188904 <SystemCoreClockUpdate+0xc0>
34188994:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188998:	0119      	lsls	r1, r3, #4
3418899a:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
3418899e:	f53f af79 	bmi.w	34188894 <SystemCoreClockUpdate+0x50>
341889a2:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
341889a6:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
341889aa:	e7ab      	b.n	34188904 <SystemCoreClockUpdate+0xc0>
341889ac:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
341889b0:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
341889b4:	e7a6      	b.n	34188904 <SystemCoreClockUpdate+0xc0>
341889b6:	4a15      	ldr	r2, [pc, #84]	@ (34188a0c <SystemCoreClockUpdate+0x1c8>)
341889b8:	4b18      	ldr	r3, [pc, #96]	@ (34188a1c <SystemCoreClockUpdate+0x1d8>)
341889ba:	6c92      	ldr	r2, [r2, #72]	@ 0x48
341889bc:	f3c2 12c1 	ubfx	r2, r2, #7, #2
341889c0:	40d3      	lsrs	r3, r2
341889c2:	e776      	b.n	341888b2 <SystemCoreClockUpdate+0x6e>
341889c4:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341889c8:	d11a      	bne.n	34188a00 <SystemCoreClockUpdate+0x1bc>
341889ca:	4b17      	ldr	r3, [pc, #92]	@ (34188a28 <SystemCoreClockUpdate+0x1e4>)
341889cc:	e771      	b.n	341888b2 <SystemCoreClockUpdate+0x6e>
341889ce:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341889d2:	d112      	bne.n	341889fa <SystemCoreClockUpdate+0x1b6>
341889d4:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188a28 <SystemCoreClockUpdate+0x1e4>
341889d8:	e7b4      	b.n	34188944 <SystemCoreClockUpdate+0x100>
341889da:	4b0f      	ldr	r3, [pc, #60]	@ (34188a18 <SystemCoreClockUpdate+0x1d4>)
341889dc:	e769      	b.n	341888b2 <SystemCoreClockUpdate+0x6e>
341889de:	4a0b      	ldr	r2, [pc, #44]	@ (34188a0c <SystemCoreClockUpdate+0x1c8>)
341889e0:	4b0e      	ldr	r3, [pc, #56]	@ (34188a1c <SystemCoreClockUpdate+0x1d8>)
341889e2:	6c92      	ldr	r2, [r2, #72]	@ 0x48
341889e4:	f3c2 12c1 	ubfx	r2, r2, #7, #2
341889e8:	40d3      	lsrs	r3, r2
341889ea:	ee05 3a10 	vmov	s10, r3
341889ee:	e7a9      	b.n	34188944 <SystemCoreClockUpdate+0x100>
341889f0:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 34188a18 <SystemCoreClockUpdate+0x1d4>
341889f4:	e7a6      	b.n	34188944 <SystemCoreClockUpdate+0x100>
341889f6:	4b0a      	ldr	r3, [pc, #40]	@ (34188a20 <SystemCoreClockUpdate+0x1dc>)
341889f8:	e75b      	b.n	341888b2 <SystemCoreClockUpdate+0x6e>
341889fa:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188a2c <SystemCoreClockUpdate+0x1e8>
341889fe:	e7a3      	b.n	34188948 <SystemCoreClockUpdate+0x104>
34188a00:	2300      	movs	r3, #0
34188a02:	e756      	b.n	341888b2 <SystemCoreClockUpdate+0x6e>
34188a04:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188a10 <SystemCoreClockUpdate+0x1cc>
34188a08:	e79c      	b.n	34188944 <SystemCoreClockUpdate+0x100>
34188a0a:	bf00      	nop
34188a0c:	56028000 	.word	0x56028000
34188a10:	003d0900 	.word	0x003d0900
34188a14:	341c1988 	.word	0x341c1988
34188a18:	02dc6c00 	.word	0x02dc6c00
34188a1c:	03d09000 	.word	0x03d09000
34188a20:	00f42400 	.word	0x00f42400
34188a24:	33800000 	.word	0x33800000
34188a28:	00bb8000 	.word	0x00bb8000
34188a2c:	00000000 	.word	0x00000000

34188a30 <__acle_se_SECURE_SystemCoreClockUpdate>:
34188a30:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
34188a34:	4a6f      	ldr	r2, [pc, #444]	@ (34188bf4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188a36:	6a13      	ldr	r3, [r2, #32]
34188a38:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188a3c:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188a40:	d036      	beq.n	34188ab0 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
34188a42:	d806      	bhi.n	34188a52 <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
34188a44:	2b00      	cmp	r3, #0
34188a46:	d03d      	beq.n	34188ac4 <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
34188a48:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188a4a:	0598      	lsls	r0, r3, #22
34188a4c:	d442      	bmi.n	34188ad4 <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
34188a4e:	486a      	ldr	r0, [pc, #424]	@ (34188bf8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188a50:	e02f      	b.n	34188ab2 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188a52:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188a56:	d13b      	bne.n	34188ad0 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
34188a58:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188a5c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188a60:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188a64:	d038      	beq.n	34188ad8 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
34188a66:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188a6a:	f000 8087 	beq.w	34188b7c <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
34188a6e:	2b00      	cmp	r3, #0
34188a70:	d179      	bne.n	34188b66 <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
34188a72:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188a76:	0119      	lsls	r1, r3, #4
34188a78:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188a7c:	f140 808a 	bpl.w	34188b94 <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
34188a80:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188a84:	f000 809d 	beq.w	34188bc2 <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
34188a88:	f200 8090 	bhi.w	34188bac <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
34188a8c:	2800      	cmp	r0, #0
34188a8e:	f000 8086 	beq.w	34188b9e <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
34188a92:	4b58      	ldr	r3, [pc, #352]	@ (34188bf4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188a94:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188a96:	059b      	lsls	r3, r3, #22
34188a98:	f100 80a1 	bmi.w	34188bde <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
34188a9c:	4856      	ldr	r0, [pc, #344]	@ (34188bf8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188a9e:	4b55      	ldr	r3, [pc, #340]	@ (34188bf4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188aa0:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
34188aa4:	f3c3 4307 	ubfx	r3, r3, #16, #8
34188aa8:	3301      	adds	r3, #1
34188aaa:	fbb0 f0f3 	udiv	r0, r0, r3
34188aae:	e000      	b.n	34188ab2 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188ab0:	4852      	ldr	r0, [pc, #328]	@ (34188bfc <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188ab2:	4b53      	ldr	r3, [pc, #332]	@ (34188c00 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
34188ab4:	6018      	str	r0, [r3, #0]
34188ab6:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
34188aba:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
34188abe:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
34188ac2:	4774      	bxns	lr
34188ac4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34188ac6:	484f      	ldr	r0, [pc, #316]	@ (34188c04 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188ac8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188acc:	40d8      	lsrs	r0, r3
34188ace:	e7f0      	b.n	34188ab2 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188ad0:	2000      	movs	r0, #0
34188ad2:	e7ee      	b.n	34188ab2 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188ad4:	484c      	ldr	r0, [pc, #304]	@ (34188c08 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188ad6:	e7ec      	b.n	34188ab2 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188ad8:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188adc:	0119      	lsls	r1, r3, #4
34188ade:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188ae2:	d4cd      	bmi.n	34188a80 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188ae4:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188ae8:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188aec:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188af0:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188af4:	ee07 3a90 	vmov	s15, r3
34188af8:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188afc:	ee06 3a90 	vmov	s13, r3
34188b00:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188b04:	ee06 3a10 	vmov	s12, r3
34188b08:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188b0c:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188b10:	ee05 ca90 	vmov	s11, ip
34188b14:	ee07 3a10 	vmov	s14, r3
34188b18:	d05e      	beq.n	34188bd8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
34188b1a:	d84c      	bhi.n	34188bb6 <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
34188b1c:	2800      	cmp	r0, #0
34188b1e:	d052      	beq.n	34188bc6 <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
34188b20:	4b34      	ldr	r3, [pc, #208]	@ (34188bf4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188b22:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188b24:	059a      	lsls	r2, r3, #22
34188b26:	d561      	bpl.n	34188bec <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
34188b28:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188c08 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
34188b2c:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188b30:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188b34:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188b38:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188c0c <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
34188b3c:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188b40:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188b44:	ee67 7a85 	vmul.f32	s15, s15, s10
34188b48:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188b4c:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188b50:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188b54:	ee26 7a07 	vmul.f32	s14, s12, s14
34188b58:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188b5c:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188b60:	ee17 0a90 	vmov	r0, s15
34188b64:	e79b      	b.n	34188a9e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188b66:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188b6a:	0119      	lsls	r1, r3, #4
34188b6c:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188b70:	d486      	bmi.n	34188a80 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188b72:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188b76:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188b7a:	e7b7      	b.n	34188aec <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188b7c:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188b80:	0119      	lsls	r1, r3, #4
34188b82:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188b86:	f53f af7b 	bmi.w	34188a80 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188b8a:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188b8e:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188b92:	e7ab      	b.n	34188aec <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188b94:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188b98:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188b9c:	e7a6      	b.n	34188aec <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188b9e:	4b15      	ldr	r3, [pc, #84]	@ (34188bf4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188ba0:	4818      	ldr	r0, [pc, #96]	@ (34188c04 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188ba2:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34188ba4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188ba8:	40d8      	lsrs	r0, r3
34188baa:	e778      	b.n	34188a9e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188bac:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188bb0:	d11a      	bne.n	34188be8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
34188bb2:	4817      	ldr	r0, [pc, #92]	@ (34188c10 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
34188bb4:	e773      	b.n	34188a9e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188bb6:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188bba:	d112      	bne.n	34188be2 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
34188bbc:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188c10 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
34188bc0:	e7b4      	b.n	34188b2c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188bc2:	480e      	ldr	r0, [pc, #56]	@ (34188bfc <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188bc4:	e76b      	b.n	34188a9e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188bc6:	4a0b      	ldr	r2, [pc, #44]	@ (34188bf4 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188bc8:	4b0e      	ldr	r3, [pc, #56]	@ (34188c04 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188bca:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188bcc:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188bd0:	40d3      	lsrs	r3, r2
34188bd2:	ee05 3a10 	vmov	s10, r3
34188bd6:	e7a9      	b.n	34188b2c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188bd8:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 34188bfc <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
34188bdc:	e7a6      	b.n	34188b2c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188bde:	480a      	ldr	r0, [pc, #40]	@ (34188c08 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188be0:	e75d      	b.n	34188a9e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188be2:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188c14 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
34188be6:	e7a3      	b.n	34188b30 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188be8:	2000      	movs	r0, #0
34188bea:	e758      	b.n	34188a9e <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188bec:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188bf8 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188bf0:	e79c      	b.n	34188b2c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188bf2:	bf00      	nop
34188bf4:	56028000 	.word	0x56028000
34188bf8:	003d0900 	.word	0x003d0900
34188bfc:	02dc6c00 	.word	0x02dc6c00
34188c00:	341c1988 	.word	0x341c1988
34188c04:	03d09000 	.word	0x03d09000
34188c08:	00f42400 	.word	0x00f42400
34188c0c:	33800000 	.word	0x33800000
34188c10:	00bb8000 	.word	0x00bb8000
34188c14:	00000000 	.word	0x00000000

34188c18 <Reset_Handler>:
34188c18:	480f      	ldr	r0, [pc, #60]	@ (34188c58 <LoopForever+0x4>)
34188c1a:	f380 880a 	msr	MSPLIM, r0
34188c1e:	480f      	ldr	r0, [pc, #60]	@ (34188c5c <LoopForever+0x8>)
34188c20:	4685      	mov	sp, r0
34188c22:	f7ff fd59 	bl	341886d8 <SystemInit>
34188c26:	480e      	ldr	r0, [pc, #56]	@ (34188c60 <LoopForever+0xc>)
34188c28:	490e      	ldr	r1, [pc, #56]	@ (34188c64 <LoopForever+0x10>)
34188c2a:	4a0f      	ldr	r2, [pc, #60]	@ (34188c68 <LoopForever+0x14>)
34188c2c:	2300      	movs	r3, #0
34188c2e:	e002      	b.n	34188c36 <LoopCopyDataInit>

34188c30 <CopyDataInit>:
34188c30:	58d4      	ldr	r4, [r2, r3]
34188c32:	50c4      	str	r4, [r0, r3]
34188c34:	3304      	adds	r3, #4

34188c36 <LoopCopyDataInit>:
34188c36:	18c4      	adds	r4, r0, r3
34188c38:	428c      	cmp	r4, r1
34188c3a:	d3f9      	bcc.n	34188c30 <CopyDataInit>
34188c3c:	4a0b      	ldr	r2, [pc, #44]	@ (34188c6c <LoopForever+0x18>)
34188c3e:	4c0c      	ldr	r4, [pc, #48]	@ (34188c70 <LoopForever+0x1c>)
34188c40:	2300      	movs	r3, #0
34188c42:	e001      	b.n	34188c48 <LoopFillZerobss>

34188c44 <FillZerobss>:
34188c44:	6013      	str	r3, [r2, #0]
34188c46:	3204      	adds	r2, #4

34188c48 <LoopFillZerobss>:
34188c48:	42a2      	cmp	r2, r4
34188c4a:	d3fb      	bcc.n	34188c44 <FillZerobss>
34188c4c:	f001 fe80 	bl	3418a950 <__libc_init_array>
34188c50:	f7f8 f9c2 	bl	34180fd8 <main>

34188c54 <LoopForever>:
34188c54:	e7fe      	b.n	34188c54 <LoopForever>
34188c56:	0000      	.short	0x0000
34188c58:	341fe000 	.word	0x341fe000
34188c5c:	34200000 	.word	0x34200000
34188c60:	341c0000 	.word	0x341c0000
34188c64:	341c1b54 	.word	0x341c1b54
34188c68:	3418ca4c 	.word	0x3418ca4c
34188c6c:	341c1b60 	.word	0x341c1b60
34188c70:	341cb934 	.word	0x341cb934

34188c74 <ADC1_2_IRQHandler>:
34188c74:	e7fe      	b.n	34188c74 <ADC1_2_IRQHandler>
	...

34188c78 <arm_fir_f16>:
34188c78:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34188c7c:	e9d0 6401 	ldrd	r6, r4, [r0, #4]
34188c80:	ed2d 8b10 	vpush	{d8-d15}
34188c84:	b097      	sub	sp, #92	@ 0x5c
34188c86:	e9cd 320e 	strd	r3, r2, [sp, #56]	@ 0x38
34188c8a:	8802      	ldrh	r2, [r0, #0]
34188c8c:	460d      	mov	r5, r1
34188c8e:	f102 4300 	add.w	r3, r2, #2147483648	@ 0x80000000
34188c92:	3b01      	subs	r3, #1
34188c94:	2a04      	cmp	r2, #4
34188c96:	9009      	str	r0, [sp, #36]	@ 0x24
34188c98:	920d      	str	r2, [sp, #52]	@ 0x34
34188c9a:	ea4f 0343 	mov.w	r3, r3, lsl #1
34188c9e:	f240 8209 	bls.w	341890b4 <arm_fir_f16+0x43c>
34188ca2:	2a08      	cmp	r2, #8
34188ca4:	f240 82c3 	bls.w	3418922e <arm_fir_f16+0x5b6>
34188ca8:	990e      	ldr	r1, [sp, #56]	@ 0x38
34188caa:	1dca      	adds	r2, r1, #7
34188cac:	08d2      	lsrs	r2, r2, #3
34188cae:	eb06 1202 	add.w	r2, r6, r2, lsl #4
34188cb2:	4413      	add	r3, r2
34188cb4:	9210      	str	r2, [sp, #64]	@ 0x40
34188cb6:	f011 e001 	dlstp.16	lr, r1
34188cba:	ecb5 7e88 	vldrh.u16	q3, [r5], #16
34188cbe:	eca3 7e88 	vstrh.16	q3, [r3], #16
34188cc2:	f01f c007 	letp	lr, 34188cba <arm_fir_f16+0x42>
34188cc6:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34188cc8:	f8b4 b000 	ldrh.w	fp, [r4]
34188ccc:	6858      	ldr	r0, [r3, #4]
34188cce:	f104 0310 	add.w	r3, r4, #16
34188cd2:	9311      	str	r3, [sp, #68]	@ 0x44
34188cd4:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34188cd6:	f8b4 a002 	ldrh.w	sl, [r4, #2]
34188cda:	08da      	lsrs	r2, r3, #3
34188cdc:	f8b4 9004 	ldrh.w	r9, [r4, #4]
34188ce0:	f8b4 8006 	ldrh.w	r8, [r4, #6]
34188ce4:	f8b4 c008 	ldrh.w	ip, [r4, #8]
34188ce8:	8967      	ldrh	r7, [r4, #10]
34188cea:	89a6      	ldrh	r6, [r4, #12]
34188cec:	89e5      	ldrh	r5, [r4, #14]
34188cee:	9208      	str	r2, [sp, #32]
34188cf0:	f000 837c 	beq.w	341893ec <arm_fir_f16+0x774>
34188cf4:	4601      	mov	r1, r0
34188cf6:	f042 e001 	dls	lr, r2
34188cfa:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34188cfc:	9400      	str	r4, [sp, #0]
34188cfe:	461a      	mov	r2, r3
34188d00:	ecb2 7e81 	vldrh.u16	q3, [r2], #2
34188d04:	ed92 fe80 	vldrh.u16	q7, [r2, #0]
34188d08:	fe37 6e6b 	vmul.f16	q3, q3, fp
34188d0c:	ed93 de82 	vldrh.u16	q6, [r3, #4]
34188d10:	fe3f 6e4a 	vfma.f16	q3, q7, sl
34188d14:	ed93 be83 	vldrh.u16	q5, [r3, #6]
34188d18:	fe3d 6e49 	vfma.f16	q3, q6, r9
34188d1c:	ed93 9e84 	vldrh.u16	q4, [r3, #8]
34188d20:	fe3b 6e48 	vfma.f16	q3, q5, r8
34188d24:	ed93 1e85 	vldrh.u16	q0, [r3, #10]
34188d28:	fe39 6e4c 	vfma.f16	q3, q4, ip
34188d2c:	ed93 3e86 	vldrh.u16	q1, [r3, #12]
34188d30:	fe31 6e47 	vfma.f16	q3, q0, r7
34188d34:	ed93 5e87 	vldrh.u16	q2, [r3, #14]
34188d38:	fe33 6e46 	vfma.f16	q3, q1, r6
34188d3c:	fe35 6e45 	vfma.f16	q3, q2, r5
34188d40:	3310      	adds	r3, #16
34188d42:	eca1 7e88 	vstrh.16	q3, [r1], #16
34188d46:	f00f c027 	le	lr, 34188cfe <arm_fir_f16+0x86>
34188d4a:	9b08      	ldr	r3, [sp, #32]
34188d4c:	9a10      	ldr	r2, [sp, #64]	@ 0x40
34188d4e:	9c00      	ldr	r4, [sp, #0]
34188d50:	eb00 1003 	add.w	r0, r0, r3, lsl #4
34188d54:	eb02 1303 	add.w	r3, r2, r3, lsl #4
34188d58:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34188d5a:	f012 0207 	ands.w	r2, r2, #7
34188d5e:	920a      	str	r2, [sp, #40]	@ 0x28
34188d60:	f040 8180 	bne.w	34189064 <arm_fir_f16+0x3ec>
34188d64:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34188d66:	f1a3 0e08 	sub.w	lr, r3, #8
34188d6a:	f1be 0f08 	cmp.w	lr, #8
34188d6e:	f240 833f 	bls.w	341893f0 <arm_fir_f16+0x778>
34188d72:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34188d74:	9908      	ldr	r1, [sp, #32]
34188d76:	f013 e801 	vctp.16	r3
34188d7a:	1e4b      	subs	r3, r1, #1
34188d7c:	011b      	lsls	r3, r3, #4
34188d7e:	930c      	str	r3, [sp, #48]	@ 0x30
34188d80:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34188d82:	f104 0b20 	add.w	fp, r4, #32
34188d86:	f103 0210 	add.w	r2, r3, #16
34188d8a:	010b      	lsls	r3, r1, #4
34188d8c:	930b      	str	r3, [sp, #44]	@ 0x2c
34188d8e:	f8cd e014 	str.w	lr, [sp, #20]
34188d92:	9909      	ldr	r1, [sp, #36]	@ 0x24
34188d94:	4613      	mov	r3, r2
34188d96:	6848      	ldr	r0, [r1, #4]
34188d98:	9908      	ldr	r1, [sp, #32]
34188d9a:	f83b ac10 	ldrh.w	sl, [fp, #-16]
34188d9e:	f83b 9c0e 	ldrh.w	r9, [fp, #-14]
34188da2:	f83b 8c0c 	ldrh.w	r8, [fp, #-12]
34188da6:	f83b cc0a 	ldrh.w	ip, [fp, #-10]
34188daa:	f83b 7c08 	ldrh.w	r7, [fp, #-8]
34188dae:	f83b 6c06 	ldrh.w	r6, [fp, #-6]
34188db2:	f83b 5c04 	ldrh.w	r5, [fp, #-4]
34188db6:	f83b 4c02 	ldrh.w	r4, [fp, #-2]
34188dba:	b3d1      	cbz	r1, 34188e32 <arm_fir_f16+0x1ba>
34188dbc:	f041 e001 	dls	lr, r1
34188dc0:	4601      	mov	r1, r0
34188dc2:	e9cd 2b06 	strd	r2, fp, [sp, #24]
34188dc6:	ed91 7e80 	vldrh.u16	q3, [r1, #0]
34188dca:	461a      	mov	r2, r3
34188dcc:	ed8d 7e80 	vstrh.16	q3, [sp, #0]
34188dd0:	ecb2 7e81 	vldrh.u16	q3, [r2], #2
34188dd4:	ed92 fe80 	vldrh.u16	q7, [r2, #0]
34188dd8:	fe37 6e6a 	vmul.f16	q3, q3, sl
34188ddc:	ed93 de82 	vldrh.u16	q6, [r3, #4]
34188de0:	fe3f 6e49 	vfma.f16	q3, q7, r9
34188de4:	ed93 be83 	vldrh.u16	q5, [r3, #6]
34188de8:	fe3d 6e48 	vfma.f16	q3, q6, r8
34188dec:	ed93 9e84 	vldrh.u16	q4, [r3, #8]
34188df0:	fe3b 6e4c 	vfma.f16	q3, q5, ip
34188df4:	ed93 1e85 	vldrh.u16	q0, [r3, #10]
34188df8:	fe39 6e47 	vfma.f16	q3, q4, r7
34188dfc:	ed93 3e86 	vldrh.u16	q1, [r3, #12]
34188e00:	fe31 6e46 	vfma.f16	q3, q0, r6
34188e04:	ed93 5e87 	vldrh.u16	q2, [r3, #14]
34188e08:	fe33 6e45 	vfma.f16	q3, q1, r5
34188e0c:	fe35 6e44 	vfma.f16	q3, q2, r4
34188e10:	ed9d 5e80 	vldrh.u16	q2, [sp, #0]
34188e14:	ef14 6d46 	vadd.f16	q3, q2, q3
34188e18:	3310      	adds	r3, #16
34188e1a:	eca1 7e88 	vstrh.16	q3, [r1], #16
34188e1e:	f00f c02f 	le	lr, 34188dc6 <arm_fir_f16+0x14e>
34188e22:	e9dd 2b06 	ldrd	r2, fp, [sp, #24]
34188e26:	990c      	ldr	r1, [sp, #48]	@ 0x30
34188e28:	f100 0310 	add.w	r3, r0, #16
34188e2c:	1858      	adds	r0, r3, r1
34188e2e:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34188e30:	4413      	add	r3, r2
34188e32:	990a      	ldr	r1, [sp, #40]	@ 0x28
34188e34:	b359      	cbz	r1, 34188e8e <arm_fir_f16+0x216>
34188e36:	ed90 7e80 	vldrh.u16	q3, [r0, #0]
34188e3a:	ed8d 7e80 	vstrh.16	q3, [sp, #0]
34188e3e:	ed93 5e87 	vldrh.u16	q2, [r3, #14]
34188e42:	ed93 de82 	vldrh.u16	q6, [r3, #4]
34188e46:	ed93 be83 	vldrh.u16	q5, [r3, #6]
34188e4a:	ed93 9e84 	vldrh.u16	q4, [r3, #8]
34188e4e:	ed93 1e85 	vldrh.u16	q0, [r3, #10]
34188e52:	ed93 3e86 	vldrh.u16	q1, [r3, #12]
34188e56:	ecb3 7e81 	vldrh.u16	q3, [r3], #2
34188e5a:	ed93 fe80 	vldrh.u16	q7, [r3, #0]
34188e5e:	fe37 6e6a 	vmul.f16	q3, q3, sl
34188e62:	fe3f 6e49 	vfma.f16	q3, q7, r9
34188e66:	fe3d 6e48 	vfma.f16	q3, q6, r8
34188e6a:	fe3b 6e4c 	vfma.f16	q3, q5, ip
34188e6e:	fe39 6e47 	vfma.f16	q3, q4, r7
34188e72:	fe31 6e46 	vfma.f16	q3, q0, r6
34188e76:	fe33 6e45 	vfma.f16	q3, q1, r5
34188e7a:	fe35 6e44 	vfma.f16	q3, q2, r4
34188e7e:	ed9d 5e80 	vldrh.u16	q2, [sp, #0]
34188e82:	ef14 6d46 	vadd.f16	q3, q2, q3
34188e86:	fe71 0f4d 	vpst
34188e8a:	ed80 7e80 	vstrht.16	q3, [r0, #0]
34188e8e:	9b05      	ldr	r3, [sp, #20]
34188e90:	f10b 0b10 	add.w	fp, fp, #16
34188e94:	3b08      	subs	r3, #8
34188e96:	2b08      	cmp	r3, #8
34188e98:	9305      	str	r3, [sp, #20]
34188e9a:	f102 0210 	add.w	r2, r2, #16
34188e9e:	f73f af78 	bgt.w	34188d92 <arm_fir_f16+0x11a>
34188ea2:	980d      	ldr	r0, [sp, #52]	@ 0x34
34188ea4:	9911      	ldr	r1, [sp, #68]	@ 0x44
34188ea6:	f1a0 0311 	sub.w	r3, r0, #17
34188eaa:	08da      	lsrs	r2, r3, #3
34188eac:	3110      	adds	r1, #16
34188eae:	f023 0307 	bic.w	r3, r3, #7
34188eb2:	eb01 1102 	add.w	r1, r1, r2, lsl #4
34188eb6:	3310      	adds	r3, #16
34188eb8:	ebc2 7242 	rsb	r2, r2, r2, lsl #29
34188ebc:	f1a0 0e10 	sub.w	lr, r0, #16
34188ec0:	9111      	str	r1, [sp, #68]	@ 0x44
34188ec2:	005b      	lsls	r3, r3, #1
34188ec4:	eb0e 0ec2 	add.w	lr, lr, r2, lsl #3
34188ec8:	9a09      	ldr	r2, [sp, #36]	@ 0x24
34188eca:	f1be 0f04 	cmp.w	lr, #4
34188ece:	6851      	ldr	r1, [r2, #4]
34188ed0:	9a10      	ldr	r2, [sp, #64]	@ 0x40
34188ed2:	441a      	add	r2, r3
34188ed4:	9b11      	ldr	r3, [sp, #68]	@ 0x44
34188ed6:	881e      	ldrh	r6, [r3, #0]
34188ed8:	885d      	ldrh	r5, [r3, #2]
34188eda:	889c      	ldrh	r4, [r3, #4]
34188edc:	88d8      	ldrh	r0, [r3, #6]
34188ede:	dd77      	ble.n	34188fd0 <arm_fir_f16+0x358>
34188ee0:	f8b3 a008 	ldrh.w	sl, [r3, #8]
34188ee4:	f8b3 900a 	ldrh.w	r9, [r3, #10]
34188ee8:	f8b3 800c 	ldrh.w	r8, [r3, #12]
34188eec:	f8b3 b00e 	ldrh.w	fp, [r3, #14]
34188ef0:	9b08      	ldr	r3, [sp, #32]
34188ef2:	2b00      	cmp	r3, #0
34188ef4:	d03b      	beq.n	34188f6e <arm_fir_f16+0x2f6>
34188ef6:	f043 e001 	dls	lr, r3
34188efa:	468c      	mov	ip, r1
34188efc:	4613      	mov	r3, r2
34188efe:	9f0f      	ldr	r7, [sp, #60]	@ 0x3c
34188f00:	9200      	str	r2, [sp, #0]
34188f02:	9105      	str	r1, [sp, #20]
34188f04:	4619      	mov	r1, r3
34188f06:	ecb1 7e81 	vldrh.u16	q3, [r1], #2
34188f0a:	ed91 fe80 	vldrh.u16	q7, [r1, #0]
34188f0e:	fe37 6e66 	vmul.f16	q3, q3, r6
34188f12:	ed93 3e82 	vldrh.u16	q1, [r3, #4]
34188f16:	fe3f 6e45 	vfma.f16	q3, q7, r5
34188f1a:	ed93 de83 	vldrh.u16	q6, [r3, #6]
34188f1e:	fe33 6e44 	vfma.f16	q3, q1, r4
34188f22:	ed93 be84 	vldrh.u16	q5, [r3, #8]
34188f26:	fe3d 6e40 	vfma.f16	q3, q6, r0
34188f2a:	ed93 9e85 	vldrh.u16	q4, [r3, #10]
34188f2e:	fe3b 6e4a 	vfma.f16	q3, q5, sl
34188f32:	ed93 1e86 	vldrh.u16	q0, [r3, #12]
34188f36:	fe39 6e49 	vfma.f16	q3, q4, r9
34188f3a:	ed93 3e87 	vldrh.u16	q1, [r3, #14]
34188f3e:	fe31 6e48 	vfma.f16	q3, q0, r8
34188f42:	ecbc 5e88 	vldrh.u16	q2, [ip], #16
34188f46:	fe33 6e4b 	vfma.f16	q3, q1, fp
34188f4a:	ef16 6d44 	vadd.f16	q3, q3, q2
34188f4e:	3310      	adds	r3, #16
34188f50:	eca7 7e88 	vstrh.16	q3, [r7], #16
34188f54:	f00f c02b 	le	lr, 34188f04 <arm_fir_f16+0x28c>
34188f58:	9b08      	ldr	r3, [sp, #32]
34188f5a:	9f0f      	ldr	r7, [sp, #60]	@ 0x3c
34188f5c:	9a00      	ldr	r2, [sp, #0]
34188f5e:	9905      	ldr	r1, [sp, #20]
34188f60:	eb07 1703 	add.w	r7, r7, r3, lsl #4
34188f64:	970f      	str	r7, [sp, #60]	@ 0x3c
34188f66:	eb01 1103 	add.w	r1, r1, r3, lsl #4
34188f6a:	eb02 1203 	add.w	r2, r2, r3, lsl #4
34188f6e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34188f70:	2b00      	cmp	r3, #0
34188f72:	f040 812a 	bne.w	341891ca <arm_fir_f16+0x552>
34188f76:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34188f78:	9a10      	ldr	r2, [sp, #64]	@ 0x40
34188f7a:	08d8      	lsrs	r0, r3, #3
34188f7c:	ea4f 1e00 	mov.w	lr, r0, lsl #4
34188f80:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34188f82:	f1ae 0e10 	sub.w	lr, lr, #16
34188f86:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
34188f8a:	eb02 0143 	add.w	r1, r2, r3, lsl #1
34188f8e:	f10e 0e01 	add.w	lr, lr, #1
34188f92:	460b      	mov	r3, r1
34188f94:	f04e e001 	dls	lr, lr
34188f98:	ecb3 7e88 	vldrh.u16	q3, [r3], #16
34188f9c:	eca2 7e88 	vstrh.16	q3, [r2], #16
34188fa0:	f00f c007 	le	lr, 34188f98 <arm_fir_f16+0x320>
34188fa4:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34188fa6:	f013 0307 	ands.w	r3, r3, #7
34188faa:	d00c      	beq.n	34188fc6 <arm_fir_f16+0x34e>
34188fac:	eb01 1100 	add.w	r1, r1, r0, lsl #4
34188fb0:	f013 e801 	vctp.16	r3
34188fb4:	ed91 7e80 	vldrh.u16	q3, [r1, #0]
34188fb8:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34188fba:	eb03 1300 	add.w	r3, r3, r0, lsl #4
34188fbe:	fe71 0f4d 	vpst
34188fc2:	ed83 7e80 	vstrht.16	q3, [r3, #0]
34188fc6:	b017      	add	sp, #92	@ 0x5c
34188fc8:	ecbd 8b10 	vpop	{d8-d15}
34188fcc:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34188fd0:	9f08      	ldr	r7, [sp, #32]
34188fd2:	b347      	cbz	r7, 34189026 <arm_fir_f16+0x3ae>
34188fd4:	4688      	mov	r8, r1
34188fd6:	4613      	mov	r3, r2
34188fd8:	f047 e001 	dls	lr, r7
34188fdc:	f8dd c03c 	ldr.w	ip, [sp, #60]	@ 0x3c
34188fe0:	461f      	mov	r7, r3
34188fe2:	ecb7 7e81 	vldrh.u16	q3, [r7], #2
34188fe6:	ed97 9e80 	vldrh.u16	q4, [r7, #0]
34188fea:	fe37 6e66 	vmul.f16	q3, q3, r6
34188fee:	ed93 1e82 	vldrh.u16	q0, [r3, #4]
34188ff2:	fe39 6e45 	vfma.f16	q3, q4, r5
34188ff6:	ed93 3e83 	vldrh.u16	q1, [r3, #6]
34188ffa:	fe31 6e44 	vfma.f16	q3, q0, r4
34188ffe:	ecb8 5e88 	vldrh.u16	q2, [r8], #16
34189002:	fe33 6e40 	vfma.f16	q3, q1, r0
34189006:	ef16 6d44 	vadd.f16	q3, q3, q2
3418900a:	3310      	adds	r3, #16
3418900c:	ecac 7e88 	vstrh.16	q3, [ip], #16
34189010:	f00f c01b 	le	lr, 34188fe0 <arm_fir_f16+0x368>
34189014:	9b08      	ldr	r3, [sp, #32]
34189016:	9f0f      	ldr	r7, [sp, #60]	@ 0x3c
34189018:	eb01 1103 	add.w	r1, r1, r3, lsl #4
3418901c:	eb07 1703 	add.w	r7, r7, r3, lsl #4
34189020:	970f      	str	r7, [sp, #60]	@ 0x3c
34189022:	eb02 1203 	add.w	r2, r2, r3, lsl #4
34189026:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189028:	2b00      	cmp	r3, #0
3418902a:	d0a4      	beq.n	34188f76 <arm_fir_f16+0x2fe>
3418902c:	ed92 1e82 	vldrh.u16	q0, [r2, #4]
34189030:	ed92 3e83 	vldrh.u16	q1, [r2, #6]
34189034:	ecb2 7e81 	vldrh.u16	q3, [r2], #2
34189038:	ed92 9e80 	vldrh.u16	q4, [r2, #0]
3418903c:	fe37 6e66 	vmul.f16	q3, q3, r6
34189040:	fe39 6e45 	vfma.f16	q3, q4, r5
34189044:	fe31 6e44 	vfma.f16	q3, q0, r4
34189048:	ed91 5e80 	vldrh.u16	q2, [r1, #0]
3418904c:	fe33 6e40 	vfma.f16	q3, q1, r0
34189050:	f013 e801 	vctp.16	r3
34189054:	ef16 6d44 	vadd.f16	q3, q3, q2
34189058:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418905a:	fe71 0f4d 	vpst
3418905e:	ed83 7e80 	vstrht.16	q3, [r3, #0]
34189062:	e788      	b.n	34188f76 <arm_fir_f16+0x2fe>
34189064:	ed93 de82 	vldrh.u16	q6, [r3, #4]
34189068:	ed93 be83 	vldrh.u16	q5, [r3, #6]
3418906c:	ed93 9e84 	vldrh.u16	q4, [r3, #8]
34189070:	ed93 1e85 	vldrh.u16	q0, [r3, #10]
34189074:	ed93 3e86 	vldrh.u16	q1, [r3, #12]
34189078:	ed93 5e87 	vldrh.u16	q2, [r3, #14]
3418907c:	ecb3 7e81 	vldrh.u16	q3, [r3], #2
34189080:	ed93 fe80 	vldrh.u16	q7, [r3, #0]
34189084:	fe37 6e6b 	vmul.f16	q3, q3, fp
34189088:	fe3f 6e4a 	vfma.f16	q3, q7, sl
3418908c:	fe3d 6e49 	vfma.f16	q3, q6, r9
34189090:	fe3b 6e48 	vfma.f16	q3, q5, r8
34189094:	fe39 6e4c 	vfma.f16	q3, q4, ip
34189098:	fe31 6e47 	vfma.f16	q3, q0, r7
3418909c:	fe33 6e46 	vfma.f16	q3, q1, r6
341890a0:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
341890a2:	fe35 6e45 	vfma.f16	q3, q2, r5
341890a6:	f012 e801 	vctp.16	r2
341890aa:	fe71 0f4d 	vpst
341890ae:	ed80 7e80 	vstrht.16	q3, [r0, #0]
341890b2:	e657      	b.n	34188d64 <arm_fir_f16+0xec>
341890b4:	6861      	ldr	r1, [r4, #4]
341890b6:	6820      	ldr	r0, [r4, #0]
341890b8:	18f2      	adds	r2, r6, r3
341890ba:	ab12      	add	r3, sp, #72	@ 0x48
341890bc:	c303      	stmia	r3!, {r0, r1}
341890be:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
341890c0:	08d9      	lsrs	r1, r3, #3
341890c2:	f000 8197 	beq.w	341893f4 <arm_fir_f16+0x77c>
341890c6:	f240 0300 	movw	r3, #0
341890ca:	4617      	mov	r7, r2
341890cc:	eea8 3b30 	vdup.16	q4, r3
341890d0:	462c      	mov	r4, r5
341890d2:	4633      	mov	r3, r6
341890d4:	f041 e001 	dls	lr, r1
341890d8:	f8dd c03c 	ldr.w	ip, [sp, #60]	@ 0x3c
341890dc:	f8bd b048 	ldrh.w	fp, [sp, #72]	@ 0x48
341890e0:	f8bd a04a 	ldrh.w	sl, [sp, #74]	@ 0x4a
341890e4:	f8bd 904c 	ldrh.w	r9, [sp, #76]	@ 0x4c
341890e8:	f8bd 804e 	ldrh.w	r8, [sp, #78]	@ 0x4e
341890ec:	9600      	str	r6, [sp, #0]
341890ee:	9105      	str	r1, [sp, #20]
341890f0:	ecb4 7e88 	vldrh.u16	q3, [r4], #16
341890f4:	4619      	mov	r1, r3
341890f6:	eca7 7e88 	vstrh.16	q3, [r7], #16
341890fa:	ef28 6158 	vmov	q3, q4
341890fe:	ecb1 be81 	vldrh.u16	q5, [r1], #2
34189102:	ed91 1e80 	vldrh.u16	q0, [r1, #0]
34189106:	fe3b 6e4b 	vfma.f16	q3, q5, fp
3418910a:	ed93 3e82 	vldrh.u16	q1, [r3, #4]
3418910e:	fe31 6e4a 	vfma.f16	q3, q0, sl
34189112:	ed93 5e83 	vldrh.u16	q2, [r3, #6]
34189116:	fe33 6e49 	vfma.f16	q3, q1, r9
3418911a:	fe35 6e48 	vfma.f16	q3, q2, r8
3418911e:	3310      	adds	r3, #16
34189120:	ecac 7e88 	vstrh.16	q3, [ip], #16
34189124:	f00f c01d 	le	lr, 341890f0 <arm_fir_f16+0x478>
34189128:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418912a:	9905      	ldr	r1, [sp, #20]
3418912c:	3310      	adds	r3, #16
3418912e:	3901      	subs	r1, #1
34189130:	eb03 1301 	add.w	r3, r3, r1, lsl #4
34189134:	9e00      	ldr	r6, [sp, #0]
34189136:	3510      	adds	r5, #16
34189138:	930f      	str	r3, [sp, #60]	@ 0x3c
3418913a:	010b      	lsls	r3, r1, #4
3418913c:	441d      	add	r5, r3
3418913e:	3310      	adds	r3, #16
34189140:	441a      	add	r2, r3
34189142:	f106 0310 	add.w	r3, r6, #16
34189146:	eb03 1301 	add.w	r3, r3, r1, lsl #4
3418914a:	990e      	ldr	r1, [sp, #56]	@ 0x38
3418914c:	f011 0107 	ands.w	r1, r1, #7
34189150:	d027      	beq.n	341891a2 <arm_fir_f16+0x52a>
34189152:	ed95 7e80 	vldrh.u16	q3, [r5, #0]
34189156:	ed82 7e80 	vstrh.16	q3, [r2, #0]
3418915a:	461a      	mov	r2, r3
3418915c:	f011 e801 	vctp.16	r1
34189160:	f240 0100 	movw	r1, #0
34189164:	ecb2 3e81 	vldrh.u16	q1, [r2], #2
34189168:	eea6 1b30 	vdup.16	q3, r1
3418916c:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
34189170:	f8bd 2048 	ldrh.w	r2, [sp, #72]	@ 0x48
34189174:	fe33 6e42 	vfma.f16	q3, q1, r2
34189178:	f8bd 204a 	ldrh.w	r2, [sp, #74]	@ 0x4a
3418917c:	ed93 3e82 	vldrh.u16	q1, [r3, #4]
34189180:	fe35 6e42 	vfma.f16	q3, q2, r2
34189184:	ed93 5e83 	vldrh.u16	q2, [r3, #6]
34189188:	f8bd 304c 	ldrh.w	r3, [sp, #76]	@ 0x4c
3418918c:	fe33 6e43 	vfma.f16	q3, q1, r3
34189190:	f8bd 304e 	ldrh.w	r3, [sp, #78]	@ 0x4e
34189194:	fe35 6e43 	vfma.f16	q3, q2, r3
34189198:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418919a:	fe71 0f4d 	vpst
3418919e:	ed83 7e80 	vstrht.16	q3, [r3, #0]
341891a2:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
341891a4:	2a00      	cmp	r2, #0
341891a6:	f43f af0e 	beq.w	34188fc6 <arm_fir_f16+0x34e>
341891aa:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
341891ac:	f012 e801 	vctp.16	r2
341891b0:	eb06 0343 	add.w	r3, r6, r3, lsl #1
341891b4:	ed93 7e80 	vldrh.u16	q3, [r3, #0]
341891b8:	fe71 0f4d 	vpst
341891bc:	ed86 7e80 	vstrht.16	q3, [r6, #0]
341891c0:	b017      	add	sp, #92	@ 0x5c
341891c2:	ecbd 8b10 	vpop	{d8-d15}
341891c6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341891ca:	f013 e801 	vctp.16	r3
341891ce:	4613      	mov	r3, r2
341891d0:	ecb3 7e81 	vldrh.u16	q3, [r3], #2
341891d4:	ed93 be80 	vldrh.u16	q5, [r3, #0]
341891d8:	fe37 6e66 	vmul.f16	q3, q3, r6
341891dc:	ed92 9e82 	vldrh.u16	q4, [r2, #4]
341891e0:	fe3b 6e45 	vfma.f16	q3, q5, r5
341891e4:	ed92 1e83 	vldrh.u16	q0, [r2, #6]
341891e8:	fe39 6e44 	vfma.f16	q3, q4, r4
341891ec:	ed92 3e84 	vldrh.u16	q1, [r2, #8]
341891f0:	fe31 6e40 	vfma.f16	q3, q0, r0
341891f4:	ed92 9e85 	vldrh.u16	q4, [r2, #10]
341891f8:	fe33 6e4a 	vfma.f16	q3, q1, sl
341891fc:	ed91 5e80 	vldrh.u16	q2, [r1, #0]
34189200:	fe39 6e49 	vfma.f16	q3, q4, r9
34189204:	ed92 1e86 	vldrh.u16	q0, [r2, #12]
34189208:	f102 070a 	add.w	r7, r2, #10
3418920c:	f102 010c 	add.w	r1, r2, #12
34189210:	ed92 3e87 	vldrh.u16	q1, [r2, #14]
34189214:	fe31 6e48 	vfma.f16	q3, q0, r8
34189218:	fe33 6e4b 	vfma.f16	q3, q1, fp
3418921c:	ef16 6d44 	vadd.f16	q3, q3, q2
34189220:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
34189222:	320e      	adds	r2, #14
34189224:	fe71 0f4d 	vpst
34189228:	ed83 7e80 	vstrht.16	q3, [r3, #0]
3418922c:	e6a3      	b.n	34188f76 <arm_fir_f16+0x2fe>
3418922e:	6861      	ldr	r1, [r4, #4]
34189230:	6820      	ldr	r0, [r4, #0]
34189232:	68a2      	ldr	r2, [r4, #8]
34189234:	18f7      	adds	r7, r6, r3
34189236:	68e3      	ldr	r3, [r4, #12]
34189238:	ac12      	add	r4, sp, #72	@ 0x48
3418923a:	c40f      	stmia	r4!, {r0, r1, r2, r3}
3418923c:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
3418923e:	08d9      	lsrs	r1, r3, #3
34189240:	f000 80da 	beq.w	341893f8 <arm_fir_f16+0x780>
34189244:	eddd 7924 	vldr.16	s15, [sp, #72]	@ 0x48
34189248:	edcd 7900 	vstr.16	s15, [sp]
3418924c:	eddd 7925 	vldr.16	s15, [sp, #74]	@ 0x4a
34189250:	edcd 790a 	vstr.16	s15, [sp, #20]
34189254:	eddd 7926 	vldr.16	s15, [sp, #76]	@ 0x4c
34189258:	edcd 790c 	vstr.16	s15, [sp, #24]
3418925c:	eddd 7927 	vldr.16	s15, [sp, #78]	@ 0x4e
34189260:	edcd 790e 	vstr.16	s15, [sp, #28]
34189264:	eddd 7928 	vldr.16	s15, [sp, #80]	@ 0x50
34189268:	edcd 7910 	vstr.16	s15, [sp, #32]
3418926c:	eddd 7929 	vldr.16	s15, [sp, #82]	@ 0x52
34189270:	edcd 7912 	vstr.16	s15, [sp, #36]	@ 0x24
34189274:	eddd 792a 	vldr.16	s15, [sp, #84]	@ 0x54
34189278:	ee17 2990 	vmov.f16	r2, s15
3418927c:	eddd 792b 	vldr.16	s15, [sp, #86]	@ 0x56
34189280:	f240 0300 	movw	r3, #0
34189284:	ee17 0990 	vmov.f16	r0, s15
34189288:	eea4 3b30 	vdup.16	q2, r3
3418928c:	46ba      	mov	sl, r7
3418928e:	4633      	mov	r3, r6
34189290:	46a9      	mov	r9, r5
34189292:	f041 e001 	dls	lr, r1
34189296:	4694      	mov	ip, r2
34189298:	4680      	mov	r8, r0
3418929a:	e9cd 610a 	strd	r6, r1, [sp, #40]	@ 0x28
3418929e:	f8dd b03c 	ldr.w	fp, [sp, #60]	@ 0x3c
341892a2:	970c      	str	r7, [sp, #48]	@ 0x30
341892a4:	9510      	str	r5, [sp, #64]	@ 0x40
341892a6:	ecb9 7e88 	vldrh.u16	q3, [r9], #16
341892aa:	4618      	mov	r0, r3
341892ac:	ecaa 7e88 	vstrh.16	q3, [sl], #16
341892b0:	ef24 6154 	vmov	q3, q2
341892b4:	ecb0 de81 	vldrh.u16	q6, [r0], #2
341892b8:	f8bd 4000 	ldrh.w	r4, [sp]
341892bc:	ed93 be82 	vldrh.u16	q5, [r3, #4]
341892c0:	fe3d 6e44 	vfma.f16	q3, q6, r4
341892c4:	ed90 de80 	vldrh.u16	q6, [r0, #0]
341892c8:	f8bd 0014 	ldrh.w	r0, [sp, #20]
341892cc:	ed93 9e83 	vldrh.u16	q4, [r3, #6]
341892d0:	fe3d 6e40 	vfma.f16	q3, q6, r0
341892d4:	f8bd 0018 	ldrh.w	r0, [sp, #24]
341892d8:	ed93 1e84 	vldrh.u16	q0, [r3, #8]
341892dc:	fe3b 6e40 	vfma.f16	q3, q5, r0
341892e0:	f8bd 001c 	ldrh.w	r0, [sp, #28]
341892e4:	f8bd 1020 	ldrh.w	r1, [sp, #32]
341892e8:	fe39 6e40 	vfma.f16	q3, q4, r0
341892ec:	ed93 3e85 	vldrh.u16	q1, [r3, #10]
341892f0:	fe31 6e41 	vfma.f16	q3, q0, r1
341892f4:	f8bd 2024 	ldrh.w	r2, [sp, #36]	@ 0x24
341892f8:	ed93 9e86 	vldrh.u16	q4, [r3, #12]
341892fc:	fe33 6e42 	vfma.f16	q3, q1, r2
34189300:	ed93 1e87 	vldrh.u16	q0, [r3, #14]
34189304:	fe39 6e4c 	vfma.f16	q3, q4, ip
34189308:	fe31 6e48 	vfma.f16	q3, q0, r8
3418930c:	3310      	adds	r3, #16
3418930e:	ecab 7e88 	vstrh.16	q3, [fp], #16
34189312:	f00f c039 	le	lr, 341892a6 <arm_fir_f16+0x62e>
34189316:	e9dd 610a 	ldrd	r6, r1, [sp, #40]	@ 0x28
3418931a:	e9dd 350f 	ldrd	r3, r5, [sp, #60]	@ 0x3c
3418931e:	9f0c      	ldr	r7, [sp, #48]	@ 0x30
34189320:	eb03 1301 	add.w	r3, r3, r1, lsl #4
34189324:	930f      	str	r3, [sp, #60]	@ 0x3c
34189326:	eb05 1501 	add.w	r5, r5, r1, lsl #4
3418932a:	eb07 1701 	add.w	r7, r7, r1, lsl #4
3418932e:	eb06 1301 	add.w	r3, r6, r1, lsl #4
34189332:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189334:	f012 0207 	ands.w	r2, r2, #7
34189338:	d03f      	beq.n	341893ba <arm_fir_f16+0x742>
3418933a:	ed95 7e80 	vldrh.u16	q3, [r5, #0]
3418933e:	f012 e801 	vctp.16	r2
34189342:	ed87 7e80 	vstrh.16	q3, [r7, #0]
34189346:	461a      	mov	r2, r3
34189348:	f240 0100 	movw	r1, #0
3418934c:	ecb2 3e81 	vldrh.u16	q1, [r2], #2
34189350:	eea6 1b30 	vdup.16	q3, r1
34189354:	ed92 5e80 	vldrh.u16	q2, [r2, #0]
34189358:	f8bd 2048 	ldrh.w	r2, [sp, #72]	@ 0x48
3418935c:	fe33 6e42 	vfma.f16	q3, q1, r2
34189360:	f8bd 204a 	ldrh.w	r2, [sp, #74]	@ 0x4a
34189364:	ed93 3e86 	vldrh.u16	q1, [r3, #12]
34189368:	fe35 6e42 	vfma.f16	q3, q2, r2
3418936c:	ed93 5e82 	vldrh.u16	q2, [r3, #4]
34189370:	f8bd 204c 	ldrh.w	r2, [sp, #76]	@ 0x4c
34189374:	fe35 6e42 	vfma.f16	q3, q2, r2
34189378:	ed93 5e83 	vldrh.u16	q2, [r3, #6]
3418937c:	f8bd 204e 	ldrh.w	r2, [sp, #78]	@ 0x4e
34189380:	fe35 6e42 	vfma.f16	q3, q2, r2
34189384:	ed93 5e84 	vldrh.u16	q2, [r3, #8]
34189388:	f8bd 2050 	ldrh.w	r2, [sp, #80]	@ 0x50
3418938c:	fe35 6e42 	vfma.f16	q3, q2, r2
34189390:	ed93 5e85 	vldrh.u16	q2, [r3, #10]
34189394:	f8bd 2052 	ldrh.w	r2, [sp, #82]	@ 0x52
34189398:	fe35 6e42 	vfma.f16	q3, q2, r2
3418939c:	ed93 5e87 	vldrh.u16	q2, [r3, #14]
341893a0:	f8bd 3054 	ldrh.w	r3, [sp, #84]	@ 0x54
341893a4:	fe33 6e43 	vfma.f16	q3, q1, r3
341893a8:	f8bd 3056 	ldrh.w	r3, [sp, #86]	@ 0x56
341893ac:	fe35 6e43 	vfma.f16	q3, q2, r3
341893b0:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
341893b2:	fe71 0f4d 	vpst
341893b6:	ed83 7e80 	vstrht.16	q3, [r3, #0]
341893ba:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
341893bc:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
341893be:	08d2      	lsrs	r2, r2, #3
341893c0:	eb06 0343 	add.w	r3, r6, r3, lsl #1
341893c4:	d008      	beq.n	341893d8 <arm_fir_f16+0x760>
341893c6:	ed93 7e80 	vldrh.u16	q3, [r3, #0]
341893ca:	ed86 7e80 	vstrh.16	q3, [r6, #0]
341893ce:	b017      	add	sp, #92	@ 0x5c
341893d0:	ecbd 8b10 	vpop	{d8-d15}
341893d4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341893d8:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
341893da:	ed93 7e80 	vldrh.u16	q3, [r3, #0]
341893de:	f012 e801 	vctp.16	r2
341893e2:	fe71 0f4d 	vpst
341893e6:	ed86 7e80 	vstrht.16	q3, [r6, #0]
341893ea:	e5ec      	b.n	34188fc6 <arm_fir_f16+0x34e>
341893ec:	9b10      	ldr	r3, [sp, #64]	@ 0x40
341893ee:	e4b3      	b.n	34188d58 <arm_fir_f16+0xe0>
341893f0:	2310      	movs	r3, #16
341893f2:	e569      	b.n	34188ec8 <arm_fir_f16+0x250>
341893f4:	4633      	mov	r3, r6
341893f6:	e6a8      	b.n	3418914a <arm_fir_f16+0x4d2>
341893f8:	4633      	mov	r3, r6
341893fa:	e79a      	b.n	34189332 <arm_fir_f16+0x6ba>

341893fc <arm_fir_f32>:
341893fc:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189400:	ed2d 8b10 	vpush	{d8-d15}
34189404:	b097      	sub	sp, #92	@ 0x5c
34189406:	4604      	mov	r4, r0
34189408:	9009      	str	r0, [sp, #36]	@ 0x24
3418940a:	4618      	mov	r0, r3
3418940c:	460e      	mov	r6, r1
3418940e:	9304      	str	r3, [sp, #16]
34189410:	e9d4 3501 	ldrd	r3, r5, [r4, #4]
34189414:	eb03 0180 	add.w	r1, r3, r0, lsl #2
34189418:	0083      	lsls	r3, r0, #2
3418941a:	9311      	str	r3, [sp, #68]	@ 0x44
3418941c:	8823      	ldrh	r3, [r4, #0]
3418941e:	920f      	str	r2, [sp, #60]	@ 0x3c
34189420:	f103 4480 	add.w	r4, r3, #1073741824	@ 0x40000000
34189424:	3c01      	subs	r4, #1
34189426:	2b04      	cmp	r3, #4
34189428:	910b      	str	r1, [sp, #44]	@ 0x2c
3418942a:	930e      	str	r3, [sp, #56]	@ 0x38
3418942c:	eb01 0484 	add.w	r4, r1, r4, lsl #2
34189430:	f240 823a 	bls.w	341898a8 <arm_fir_f32+0x4ac>
34189434:	2b08      	cmp	r3, #8
34189436:	f240 82ed 	bls.w	34189a14 <arm_fir_f32+0x618>
3418943a:	f020 e001 	dlstp.32	lr, r0
3418943e:	ecb6 7f04 	vldrw.u32	q3, [r6], #16
34189442:	eca4 7f04 	vstrw.32	q3, [r4], #16
34189446:	f01f c007 	letp	lr, 3418943e <arm_fir_f32+0x42>
3418944a:	edd5 7a07 	vldr	s15, [r5, #28]
3418944e:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189450:	edcd 7a05 	vstr	s15, [sp, #20]
34189454:	685c      	ldr	r4, [r3, #4]
34189456:	f105 0320 	add.w	r3, r5, #32
3418945a:	9310      	str	r3, [sp, #64]	@ 0x40
3418945c:	9b04      	ldr	r3, [sp, #16]
3418945e:	f8d5 b000 	ldr.w	fp, [r5]
34189462:	0899      	lsrs	r1, r3, #2
34189464:	f8d5 a004 	ldr.w	sl, [r5, #4]
34189468:	f8d5 9008 	ldr.w	r9, [r5, #8]
3418946c:	f8d5 800c 	ldr.w	r8, [r5, #12]
34189470:	f8d5 c010 	ldr.w	ip, [r5, #16]
34189474:	696f      	ldr	r7, [r5, #20]
34189476:	69ae      	ldr	r6, [r5, #24]
34189478:	9400      	str	r4, [sp, #0]
3418947a:	9108      	str	r1, [sp, #32]
3418947c:	f000 836b 	beq.w	34189b56 <arm_fir_f32+0x75a>
34189480:	9506      	str	r5, [sp, #24]
34189482:	ee17 5a90 	vmov	r5, s15
34189486:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34189488:	f041 e001 	dls	lr, r1
3418948c:	4613      	mov	r3, r2
3418948e:	1d10      	adds	r0, r2, #4
34189490:	f102 0108 	add.w	r1, r2, #8
34189494:	320c      	adds	r2, #12
34189496:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
3418949a:	ed90 5f00 	vldrw.u32	q2, [r0, #0]
3418949e:	ee37 6e6b 	vmul.f32	q3, q3, fp
341894a2:	ed91 df00 	vldrw.u32	q6, [r1, #0]
341894a6:	ee35 6e4a 	vfma.f32	q3, q2, sl
341894aa:	edb3 9f04 	vldrw.u32	q4, [r3, #16]!
341894ae:	ed92 bf00 	vldrw.u32	q5, [r2, #0]
341894b2:	ee3d 6e49 	vfma.f32	q3, q6, r9
341894b6:	4618      	mov	r0, r3
341894b8:	ee3b 6e48 	vfma.f32	q3, q5, r8
341894bc:	edb0 1f01 	vldrw.u32	q0, [r0, #4]!
341894c0:	4619      	mov	r1, r3
341894c2:	ee39 6e4c 	vfma.f32	q3, q4, ip
341894c6:	edb1 3f02 	vldrw.u32	q1, [r1, #8]!
341894ca:	461a      	mov	r2, r3
341894cc:	ee31 6e47 	vfma.f32	q3, q0, r7
341894d0:	edb2 5f03 	vldrw.u32	q2, [r2, #12]!
341894d4:	ee33 6e46 	vfma.f32	q3, q1, r6
341894d8:	ee35 6e45 	vfma.f32	q3, q2, r5
341894dc:	eca4 7f04 	vstrw.32	q3, [r4], #16
341894e0:	f00f c827 	le	lr, 34189496 <arm_fir_f32+0x9a>
341894e4:	9a00      	ldr	r2, [sp, #0]
341894e6:	9b08      	ldr	r3, [sp, #32]
341894e8:	9d06      	ldr	r5, [sp, #24]
341894ea:	eb02 1203 	add.w	r2, r2, r3, lsl #4
341894ee:	9200      	str	r2, [sp, #0]
341894f0:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
341894f2:	eb02 1303 	add.w	r3, r2, r3, lsl #4
341894f6:	9a04      	ldr	r2, [sp, #16]
341894f8:	f012 0003 	ands.w	r0, r2, #3
341894fc:	900a      	str	r0, [sp, #40]	@ 0x28
341894fe:	f040 81aa 	bne.w	34189856 <arm_fir_f32+0x45a>
34189502:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34189504:	f1a3 0e08 	sub.w	lr, r3, #8
34189508:	f1be 0f08 	cmp.w	lr, #8
3418950c:	f240 8325 	bls.w	34189b5a <arm_fir_f32+0x75e>
34189510:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189512:	9a08      	ldr	r2, [sp, #32]
34189514:	f023 e801 	vctp.32	r3
34189518:	1e53      	subs	r3, r2, #1
3418951a:	011b      	lsls	r3, r3, #4
3418951c:	930d      	str	r3, [sp, #52]	@ 0x34
3418951e:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189520:	3540      	adds	r5, #64	@ 0x40
34189522:	3320      	adds	r3, #32
34189524:	9304      	str	r3, [sp, #16]
34189526:	0113      	lsls	r3, r2, #4
34189528:	930c      	str	r3, [sp, #48]	@ 0x30
3418952a:	f8cd e018 	str.w	lr, [sp, #24]
3418952e:	ed55 7a01 	vldr	s15, [r5, #-4]
34189532:	9909      	ldr	r1, [sp, #36]	@ 0x24
34189534:	9a04      	ldr	r2, [sp, #16]
34189536:	6849      	ldr	r1, [r1, #4]
34189538:	9808      	ldr	r0, [sp, #32]
3418953a:	edcd 7a05 	vstr	s15, [sp, #20]
3418953e:	4613      	mov	r3, r2
34189540:	f855 bc20 	ldr.w	fp, [r5, #-32]
34189544:	f855 ac1c 	ldr.w	sl, [r5, #-28]
34189548:	f855 9c18 	ldr.w	r9, [r5, #-24]
3418954c:	f855 8c14 	ldr.w	r8, [r5, #-20]
34189550:	f855 cc10 	ldr.w	ip, [r5, #-16]
34189554:	f855 7c0c 	ldr.w	r7, [r5, #-12]
34189558:	f855 6c08 	ldr.w	r6, [r5, #-8]
3418955c:	9100      	str	r1, [sp, #0]
3418955e:	2800      	cmp	r0, #0
34189560:	d03d      	beq.n	341895de <arm_fir_f32+0x1e2>
34189562:	9507      	str	r5, [sp, #28]
34189564:	ee17 5a90 	vmov	r5, s15
34189568:	460c      	mov	r4, r1
3418956a:	f040 e001 	dls	lr, r0
3418956e:	f102 0108 	add.w	r1, r2, #8
34189572:	1d10      	adds	r0, r2, #4
34189574:	320c      	adds	r2, #12
34189576:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
3418957a:	ed90 3f00 	vldrw.u32	q1, [r0, #0]
3418957e:	ee37 6e6b 	vmul.f32	q3, q3, fp
34189582:	ed91 ff00 	vldrw.u32	q7, [r1, #0]
34189586:	ee33 6e4a 	vfma.f32	q3, q1, sl
3418958a:	edb3 bf04 	vldrw.u32	q5, [r3, #16]!
3418958e:	ed92 df00 	vldrw.u32	q6, [r2, #0]
34189592:	ee3f 6e49 	vfma.f32	q3, q7, r9
34189596:	4618      	mov	r0, r3
34189598:	ee3d 6e48 	vfma.f32	q3, q6, r8
3418959c:	edb0 9f01 	vldrw.u32	q4, [r0, #4]!
341895a0:	4619      	mov	r1, r3
341895a2:	ee3b 6e4c 	vfma.f32	q3, q5, ip
341895a6:	edb1 1f02 	vldrw.u32	q0, [r1, #8]!
341895aa:	461a      	mov	r2, r3
341895ac:	ee39 6e47 	vfma.f32	q3, q4, r7
341895b0:	edb2 3f03 	vldrw.u32	q1, [r2, #12]!
341895b4:	ee31 6e46 	vfma.f32	q3, q0, r6
341895b8:	ed94 5f00 	vldrw.u32	q2, [r4, #0]
341895bc:	ee33 6e45 	vfma.f32	q3, q1, r5
341895c0:	ef04 4d46 	vadd.f32	q2, q2, q3
341895c4:	eca4 5f04 	vstrw.32	q2, [r4], #16
341895c8:	f00f c82b 	le	lr, 34189576 <arm_fir_f32+0x17a>
341895cc:	9b00      	ldr	r3, [sp, #0]
341895ce:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
341895d0:	3310      	adds	r3, #16
341895d2:	4413      	add	r3, r2
341895d4:	9300      	str	r3, [sp, #0]
341895d6:	9a04      	ldr	r2, [sp, #16]
341895d8:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
341895da:	9d07      	ldr	r5, [sp, #28]
341895dc:	4413      	add	r3, r2
341895de:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
341895e0:	b36a      	cbz	r2, 3418963e <arm_fir_f32+0x242>
341895e2:	9900      	ldr	r1, [sp, #0]
341895e4:	ed91 7f00 	vldrw.u32	q3, [r1, #0]
341895e8:	ed8d 7f00 	vstrw.32	q3, [sp, #0]
341895ec:	ed93 5f07 	vldrw.u32	q2, [r3, #28]
341895f0:	ed93 df02 	vldrw.u32	q6, [r3, #8]
341895f4:	ed93 bf03 	vldrw.u32	q5, [r3, #12]
341895f8:	ed93 9f04 	vldrw.u32	q4, [r3, #16]
341895fc:	ed93 1f05 	vldrw.u32	q0, [r3, #20]
34189600:	ed93 3f06 	vldrw.u32	q1, [r3, #24]
34189604:	ecb3 7f01 	vldrw.u32	q3, [r3], #4
34189608:	ed93 ff00 	vldrw.u32	q7, [r3, #0]
3418960c:	ee37 6e6b 	vmul.f32	q3, q3, fp
34189610:	ee3f 6e4a 	vfma.f32	q3, q7, sl
34189614:	ee3d 6e49 	vfma.f32	q3, q6, r9
34189618:	ee3b 6e48 	vfma.f32	q3, q5, r8
3418961c:	ee39 6e4c 	vfma.f32	q3, q4, ip
34189620:	ee31 6e47 	vfma.f32	q3, q0, r7
34189624:	ee33 6e46 	vfma.f32	q3, q1, r6
34189628:	9b05      	ldr	r3, [sp, #20]
3418962a:	ee35 6e43 	vfma.f32	q3, q2, r3
3418962e:	ed9d 5f00 	vldrw.u32	q2, [sp, #0]
34189632:	ef04 6d46 	vadd.f32	q3, q2, q3
34189636:	fe71 0f4d 	vpst
3418963a:	ed81 7f00 	vstrwt.32	q3, [r1, #0]
3418963e:	9b06      	ldr	r3, [sp, #24]
34189640:	9a04      	ldr	r2, [sp, #16]
34189642:	3b08      	subs	r3, #8
34189644:	3220      	adds	r2, #32
34189646:	2b08      	cmp	r3, #8
34189648:	9306      	str	r3, [sp, #24]
3418964a:	f105 0520 	add.w	r5, r5, #32
3418964e:	9204      	str	r2, [sp, #16]
34189650:	f73f af6d 	bgt.w	3418952e <arm_fir_f32+0x132>
34189654:	980e      	ldr	r0, [sp, #56]	@ 0x38
34189656:	9910      	ldr	r1, [sp, #64]	@ 0x40
34189658:	f1a0 0311 	sub.w	r3, r0, #17
3418965c:	08da      	lsrs	r2, r3, #3
3418965e:	3120      	adds	r1, #32
34189660:	f023 0307 	bic.w	r3, r3, #7
34189664:	eb01 1142 	add.w	r1, r1, r2, lsl #5
34189668:	3310      	adds	r3, #16
3418966a:	ebc2 7242 	rsb	r2, r2, r2, lsl #29
3418966e:	f1a0 0e10 	sub.w	lr, r0, #16
34189672:	9110      	str	r1, [sp, #64]	@ 0x40
34189674:	009b      	lsls	r3, r3, #2
34189676:	eb0e 0ec2 	add.w	lr, lr, r2, lsl #3
3418967a:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418967c:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418967e:	6852      	ldr	r2, [r2, #4]
34189680:	eb01 0903 	add.w	r9, r1, r3
34189684:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34189686:	f1be 0f04 	cmp.w	lr, #4
3418968a:	681f      	ldr	r7, [r3, #0]
3418968c:	685e      	ldr	r6, [r3, #4]
3418968e:	689d      	ldr	r5, [r3, #8]
34189690:	68dc      	ldr	r4, [r3, #12]
34189692:	9206      	str	r2, [sp, #24]
34189694:	f340 8092 	ble.w	341897bc <arm_fir_f32+0x3c0>
34189698:	edd3 7a05 	vldr	s15, [r3, #20]
3418969c:	edcd 7a05 	vstr	s15, [sp, #20]
341896a0:	edd3 7a07 	vldr	s15, [r3, #28]
341896a4:	9908      	ldr	r1, [sp, #32]
341896a6:	edcd 7a07 	vstr	s15, [sp, #28]
341896aa:	f8d3 a010 	ldr.w	sl, [r3, #16]
341896ae:	f8d3 b018 	ldr.w	fp, [r3, #24]
341896b2:	2900      	cmp	r1, #0
341896b4:	d052      	beq.n	3418975c <arm_fir_f32+0x360>
341896b6:	4690      	mov	r8, r2
341896b8:	464b      	mov	r3, r9
341896ba:	f041 e001 	dls	lr, r1
341896be:	f109 0004 	add.w	r0, r9, #4
341896c2:	f109 0108 	add.w	r1, r9, #8
341896c6:	f109 020c 	add.w	r2, r9, #12
341896ca:	f8cd 9024 	str.w	r9, [sp, #36]	@ 0x24
341896ce:	ee17 9a90 	vmov	r9, s15
341896d2:	f8dd c03c 	ldr.w	ip, [sp, #60]	@ 0x3c
341896d6:	9400      	str	r4, [sp, #0]
341896d8:	f8cd c010 	str.w	ip, [sp, #16]
341896dc:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
341896e0:	ed90 1f00 	vldrw.u32	q0, [r0, #0]
341896e4:	ee37 6e67 	vmul.f32	q3, q3, r7
341896e8:	ed91 3f00 	vldrw.u32	q1, [r1, #0]
341896ec:	ee31 6e46 	vfma.f32	q3, q0, r6
341896f0:	edb3 bf04 	vldrw.u32	q5, [r3, #16]!
341896f4:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
341896f8:	ee33 6e45 	vfma.f32	q3, q1, r5
341896fc:	9c00      	ldr	r4, [sp, #0]
341896fe:	4618      	mov	r0, r3
34189700:	ee35 6e44 	vfma.f32	q3, q2, r4
34189704:	edb0 9f01 	vldrw.u32	q4, [r0, #4]!
34189708:	4619      	mov	r1, r3
3418970a:	ee3b 6e4a 	vfma.f32	q3, q5, sl
3418970e:	f8dd c014 	ldr.w	ip, [sp, #20]
34189712:	edb1 1f02 	vldrw.u32	q0, [r1, #8]!
34189716:	ee39 6e4c 	vfma.f32	q3, q4, ip
3418971a:	461a      	mov	r2, r3
3418971c:	ee31 6e4b 	vfma.f32	q3, q0, fp
34189720:	edb2 3f03 	vldrw.u32	q1, [r2, #12]!
34189724:	ecb8 5f04 	vldrw.u32	q2, [r8], #16
34189728:	ee33 6e49 	vfma.f32	q3, q1, r9
3418972c:	9c04      	ldr	r4, [sp, #16]
3418972e:	ef06 6d44 	vadd.f32	q3, q3, q2
34189732:	46a4      	mov	ip, r4
34189734:	3410      	adds	r4, #16
34189736:	ed8c 7f00 	vstrw.32	q3, [ip, #0]
3418973a:	9404      	str	r4, [sp, #16]
3418973c:	f00f c033 	le	lr, 341896dc <arm_fir_f32+0x2e0>
34189740:	9b08      	ldr	r3, [sp, #32]
34189742:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
34189744:	f8dd 9024 	ldr.w	r9, [sp, #36]	@ 0x24
34189748:	eb02 1203 	add.w	r2, r2, r3, lsl #4
3418974c:	920f      	str	r2, [sp, #60]	@ 0x3c
3418974e:	9a06      	ldr	r2, [sp, #24]
34189750:	9c00      	ldr	r4, [sp, #0]
34189752:	eb02 1203 	add.w	r2, r2, r3, lsl #4
34189756:	9206      	str	r2, [sp, #24]
34189758:	eb09 1903 	add.w	r9, r9, r3, lsl #4
3418975c:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418975e:	2b00      	cmp	r3, #0
34189760:	f040 8122 	bne.w	341899a8 <arm_fir_f32+0x5ac>
34189764:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34189766:	9911      	ldr	r1, [sp, #68]	@ 0x44
34189768:	0898      	lsrs	r0, r3, #2
3418976a:	ea4f 1e00 	mov.w	lr, r0, lsl #4
3418976e:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34189770:	f1ae 0e10 	sub.w	lr, lr, #16
34189774:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
34189778:	4411      	add	r1, r2
3418977a:	f10e 0e01 	add.w	lr, lr, #1
3418977e:	460b      	mov	r3, r1
34189780:	f04e e001 	dls	lr, lr
34189784:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
34189788:	eca2 7f04 	vstrw.32	q3, [r2], #16
3418978c:	f00f c007 	le	lr, 34189784 <arm_fir_f32+0x388>
34189790:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34189792:	f013 0303 	ands.w	r3, r3, #3
34189796:	d00c      	beq.n	341897b2 <arm_fir_f32+0x3b6>
34189798:	eb01 1100 	add.w	r1, r1, r0, lsl #4
3418979c:	f023 e801 	vctp.32	r3
341897a0:	ed91 7f00 	vldrw.u32	q3, [r1, #0]
341897a4:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
341897a6:	eb03 1000 	add.w	r0, r3, r0, lsl #4
341897aa:	fe71 0f4d 	vpst
341897ae:	ed80 7f00 	vstrwt.32	q3, [r0, #0]
341897b2:	b017      	add	sp, #92	@ 0x5c
341897b4:	ecbd 8b10 	vpop	{d8-d15}
341897b8:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341897bc:	9a08      	ldr	r2, [sp, #32]
341897be:	b34a      	cbz	r2, 34189814 <arm_fir_f32+0x418>
341897c0:	464b      	mov	r3, r9
341897c2:	f042 e001 	dls	lr, r2
341897c6:	9806      	ldr	r0, [sp, #24]
341897c8:	990f      	ldr	r1, [sp, #60]	@ 0x3c
341897ca:	461a      	mov	r2, r3
341897cc:	ecb2 7f01 	vldrw.u32	q3, [r2], #4
341897d0:	ed92 9f00 	vldrw.u32	q4, [r2, #0]
341897d4:	ee37 6e67 	vmul.f32	q3, q3, r7
341897d8:	ed93 1f02 	vldrw.u32	q0, [r3, #8]
341897dc:	ee39 6e46 	vfma.f32	q3, q4, r6
341897e0:	ed93 3f03 	vldrw.u32	q1, [r3, #12]
341897e4:	ee31 6e45 	vfma.f32	q3, q0, r5
341897e8:	ecb0 5f04 	vldrw.u32	q2, [r0], #16
341897ec:	ee33 6e44 	vfma.f32	q3, q1, r4
341897f0:	ef06 6d44 	vadd.f32	q3, q3, q2
341897f4:	3310      	adds	r3, #16
341897f6:	eca1 7f04 	vstrw.32	q3, [r1], #16
341897fa:	f00f c01b 	le	lr, 341897ca <arm_fir_f32+0x3ce>
341897fe:	9b08      	ldr	r3, [sp, #32]
34189800:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
34189802:	eb09 1903 	add.w	r9, r9, r3, lsl #4
34189806:	eb02 1203 	add.w	r2, r2, r3, lsl #4
3418980a:	920f      	str	r2, [sp, #60]	@ 0x3c
3418980c:	9a06      	ldr	r2, [sp, #24]
3418980e:	eb02 1203 	add.w	r2, r2, r3, lsl #4
34189812:	9206      	str	r2, [sp, #24]
34189814:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189816:	2b00      	cmp	r3, #0
34189818:	d0a4      	beq.n	34189764 <arm_fir_f32+0x368>
3418981a:	f023 e801 	vctp.32	r3
3418981e:	464b      	mov	r3, r9
34189820:	ecb3 7f01 	vldrw.u32	q3, [r3], #4
34189824:	ed93 9f00 	vldrw.u32	q4, [r3, #0]
34189828:	ee37 6e67 	vmul.f32	q3, q3, r7
3418982c:	ed99 1f02 	vldrw.u32	q0, [r9, #8]
34189830:	ee39 6e46 	vfma.f32	q3, q4, r6
34189834:	ed99 3f03 	vldrw.u32	q1, [r9, #12]
34189838:	ee31 6e45 	vfma.f32	q3, q0, r5
3418983c:	9a06      	ldr	r2, [sp, #24]
3418983e:	ee33 6e44 	vfma.f32	q3, q1, r4
34189842:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34189846:	ef06 6d44 	vadd.f32	q3, q3, q2
3418984a:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418984c:	fe71 0f4d 	vpst
34189850:	ed83 7f00 	vstrwt.32	q3, [r3, #0]
34189854:	e786      	b.n	34189764 <arm_fir_f32+0x368>
34189856:	ed93 df02 	vldrw.u32	q6, [r3, #8]
3418985a:	ed93 bf03 	vldrw.u32	q5, [r3, #12]
3418985e:	ed93 9f04 	vldrw.u32	q4, [r3, #16]
34189862:	ed93 1f05 	vldrw.u32	q0, [r3, #20]
34189866:	ed93 3f06 	vldrw.u32	q1, [r3, #24]
3418986a:	ed93 5f07 	vldrw.u32	q2, [r3, #28]
3418986e:	ecb3 7f01 	vldrw.u32	q3, [r3], #4
34189872:	ed93 ff00 	vldrw.u32	q7, [r3, #0]
34189876:	ee37 6e6b 	vmul.f32	q3, q3, fp
3418987a:	ee3f 6e4a 	vfma.f32	q3, q7, sl
3418987e:	ee3d 6e49 	vfma.f32	q3, q6, r9
34189882:	ee3b 6e48 	vfma.f32	q3, q5, r8
34189886:	ee39 6e4c 	vfma.f32	q3, q4, ip
3418988a:	ee31 6e47 	vfma.f32	q3, q0, r7
3418988e:	ee33 6e46 	vfma.f32	q3, q1, r6
34189892:	9b05      	ldr	r3, [sp, #20]
34189894:	f020 e801 	vctp.32	r0
34189898:	ee35 6e43 	vfma.f32	q3, q2, r3
3418989c:	9b00      	ldr	r3, [sp, #0]
3418989e:	fe71 0f4d 	vpst
341898a2:	ed83 7f00 	vstrwt.32	q3, [r3, #0]
341898a6:	e62c      	b.n	34189502 <arm_fir_f32+0x106>
341898a8:	6869      	ldr	r1, [r5, #4]
341898aa:	68eb      	ldr	r3, [r5, #12]
341898ac:	6828      	ldr	r0, [r5, #0]
341898ae:	68aa      	ldr	r2, [r5, #8]
341898b0:	ad12      	add	r5, sp, #72	@ 0x48
341898b2:	c50f      	stmia	r5!, {r0, r1, r2, r3}
341898b4:	9b04      	ldr	r3, [sp, #16]
341898b6:	0899      	lsrs	r1, r3, #2
341898b8:	f000 8151 	beq.w	34189b5e <arm_fir_f32+0x762>
341898bc:	2300      	movs	r3, #0
341898be:	4627      	mov	r7, r4
341898c0:	4635      	mov	r5, r6
341898c2:	f041 e001 	dls	lr, r1
341898c6:	eea8 3b10 	vdup.32	q4, r3
341898ca:	f8dd c03c 	ldr.w	ip, [sp, #60]	@ 0x3c
341898ce:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
341898d0:	f8dd b048 	ldr.w	fp, [sp, #72]	@ 0x48
341898d4:	f8dd a04c 	ldr.w	sl, [sp, #76]	@ 0x4c
341898d8:	f8dd 9050 	ldr.w	r9, [sp, #80]	@ 0x50
341898dc:	f8dd 8054 	ldr.w	r8, [sp, #84]	@ 0x54
341898e0:	9400      	str	r4, [sp, #0]
341898e2:	ecb5 7f04 	vldrw.u32	q3, [r5], #16
341898e6:	461a      	mov	r2, r3
341898e8:	eca7 7f04 	vstrw.32	q3, [r7], #16
341898ec:	ef28 6158 	vmov	q3, q4
341898f0:	ecb2 bf01 	vldrw.u32	q5, [r2], #4
341898f4:	ed92 1f00 	vldrw.u32	q0, [r2, #0]
341898f8:	ee3b 6e4b 	vfma.f32	q3, q5, fp
341898fc:	ed93 3f02 	vldrw.u32	q1, [r3, #8]
34189900:	ee31 6e4a 	vfma.f32	q3, q0, sl
34189904:	ed93 5f03 	vldrw.u32	q2, [r3, #12]
34189908:	ee33 6e49 	vfma.f32	q3, q1, r9
3418990c:	ee35 6e48 	vfma.f32	q3, q2, r8
34189910:	3310      	adds	r3, #16
34189912:	ecac 7f04 	vstrw.32	q3, [ip], #16
34189916:	f00f c01d 	le	lr, 341898e2 <arm_fir_f32+0x4e6>
3418991a:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418991c:	9c00      	ldr	r4, [sp, #0]
3418991e:	eb03 1301 	add.w	r3, r3, r1, lsl #4
34189922:	930f      	str	r3, [sp, #60]	@ 0x3c
34189924:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189926:	eb06 1601 	add.w	r6, r6, r1, lsl #4
3418992a:	eb04 1401 	add.w	r4, r4, r1, lsl #4
3418992e:	eb03 1301 	add.w	r3, r3, r1, lsl #4
34189932:	9a04      	ldr	r2, [sp, #16]
34189934:	f012 0203 	ands.w	r2, r2, #3
34189938:	d022      	beq.n	34189980 <arm_fir_f32+0x584>
3418993a:	ed96 7f00 	vldrw.u32	q3, [r6, #0]
3418993e:	f022 e801 	vctp.32	r2
34189942:	ed84 7f00 	vstrw.32	q3, [r4, #0]
34189946:	461a      	mov	r2, r3
34189948:	2100      	movs	r1, #0
3418994a:	ecb2 3f01 	vldrw.u32	q1, [r2], #4
3418994e:	eea6 1b10 	vdup.32	q3, r1
34189952:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34189956:	9a12      	ldr	r2, [sp, #72]	@ 0x48
34189958:	ee33 6e42 	vfma.f32	q3, q1, r2
3418995c:	9a13      	ldr	r2, [sp, #76]	@ 0x4c
3418995e:	ed93 3f02 	vldrw.u32	q1, [r3, #8]
34189962:	ee35 6e42 	vfma.f32	q3, q2, r2
34189966:	9a14      	ldr	r2, [sp, #80]	@ 0x50
34189968:	ed93 5f03 	vldrw.u32	q2, [r3, #12]
3418996c:	ee33 6e42 	vfma.f32	q3, q1, r2
34189970:	9b15      	ldr	r3, [sp, #84]	@ 0x54
34189972:	ee35 6e43 	vfma.f32	q3, q2, r3
34189976:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
34189978:	fe71 0f4d 	vpst
3418997c:	ed83 7f00 	vstrwt.32	q3, [r3, #0]
34189980:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
34189982:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34189984:	3b01      	subs	r3, #1
34189986:	f023 e801 	vctp.32	r3
3418998a:	9b11      	ldr	r3, [sp, #68]	@ 0x44
3418998c:	4413      	add	r3, r2
3418998e:	fe71 0f4d 	vpst
34189992:	ed93 7f00 	vldrwt.u32	q3, [r3, #0]
34189996:	fe71 0f4d 	vpst
3418999a:	ed82 7f00 	vstrwt.32	q3, [r2, #0]
3418999e:	b017      	add	sp, #92	@ 0x5c
341899a0:	ecbd 8b10 	vpop	{d8-d15}
341899a4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341899a8:	f023 e801 	vctp.32	r3
341899ac:	464b      	mov	r3, r9
341899ae:	ecb3 7f01 	vldrw.u32	q3, [r3], #4
341899b2:	ed93 bf00 	vldrw.u32	q5, [r3, #0]
341899b6:	ee37 6e67 	vmul.f32	q3, q3, r7
341899ba:	ed99 9f02 	vldrw.u32	q4, [r9, #8]
341899be:	ee3b 6e46 	vfma.f32	q3, q5, r6
341899c2:	ed99 1f03 	vldrw.u32	q0, [r9, #12]
341899c6:	ee39 6e45 	vfma.f32	q3, q4, r5
341899ca:	ed99 3f04 	vldrw.u32	q1, [r9, #16]
341899ce:	ee31 6e44 	vfma.f32	q3, q0, r4
341899d2:	ed99 9f05 	vldrw.u32	q4, [r9, #20]
341899d6:	ee33 6e4a 	vfma.f32	q3, q1, sl
341899da:	9b05      	ldr	r3, [sp, #20]
341899dc:	ed99 1f06 	vldrw.u32	q0, [r9, #24]
341899e0:	ee39 6e43 	vfma.f32	q3, q4, r3
341899e4:	9a06      	ldr	r2, [sp, #24]
341899e6:	ee31 6e4b 	vfma.f32	q3, q0, fp
341899ea:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
341899ee:	ed99 3f07 	vldrw.u32	q1, [r9, #28]
341899f2:	9b07      	ldr	r3, [sp, #28]
341899f4:	f109 0014 	add.w	r0, r9, #20
341899f8:	ee33 6e43 	vfma.f32	q3, q1, r3
341899fc:	ef06 6d44 	vadd.f32	q3, q3, q2
34189a00:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
34189a02:	f109 0118 	add.w	r1, r9, #24
34189a06:	f109 021c 	add.w	r2, r9, #28
34189a0a:	fe71 0f4d 	vpst
34189a0e:	ed83 7f00 	vstrwt.32	q3, [r3, #0]
34189a12:	e6a7      	b.n	34189764 <arm_fir_f32+0x368>
34189a14:	f020 e001 	dlstp.32	lr, r0
34189a18:	ecb6 7f04 	vldrw.u32	q3, [r6], #16
34189a1c:	eca4 7f04 	vstrw.32	q3, [r4], #16
34189a20:	f01f c007 	letp	lr, 34189a18 <arm_fir_f32+0x61c>
34189a24:	9b04      	ldr	r3, [sp, #16]
34189a26:	f8d5 a000 	ldr.w	sl, [r5]
34189a2a:	0899      	lsrs	r1, r3, #2
34189a2c:	f8d5 9004 	ldr.w	r9, [r5, #4]
34189a30:	f8d5 8008 	ldr.w	r8, [r5, #8]
34189a34:	f8d5 c00c 	ldr.w	ip, [r5, #12]
34189a38:	692f      	ldr	r7, [r5, #16]
34189a3a:	696e      	ldr	r6, [r5, #20]
34189a3c:	69ac      	ldr	r4, [r5, #24]
34189a3e:	f8d5 b01c 	ldr.w	fp, [r5, #28]
34189a42:	9100      	str	r1, [sp, #0]
34189a44:	f000 809e 	beq.w	34189b84 <arm_fir_f32+0x788>
34189a48:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34189a4a:	9d0f      	ldr	r5, [sp, #60]	@ 0x3c
34189a4c:	4613      	mov	r3, r2
34189a4e:	f041 e001 	dls	lr, r1
34189a52:	1d10      	adds	r0, r2, #4
34189a54:	f102 0108 	add.w	r1, r2, #8
34189a58:	320c      	adds	r2, #12
34189a5a:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
34189a5e:	ed90 1f00 	vldrw.u32	q0, [r0, #0]
34189a62:	ee37 6e6a 	vmul.f32	q3, q3, sl
34189a66:	ed91 9f00 	vldrw.u32	q4, [r1, #0]
34189a6a:	ee31 6e49 	vfma.f32	q3, q0, r9
34189a6e:	edb3 3f04 	vldrw.u32	q1, [r3, #16]!
34189a72:	ed92 5f00 	vldrw.u32	q2, [r2, #0]
34189a76:	ee39 6e48 	vfma.f32	q3, q4, r8
34189a7a:	4618      	mov	r0, r3
34189a7c:	ee35 6e4c 	vfma.f32	q3, q2, ip
34189a80:	edb0 1f01 	vldrw.u32	q0, [r0, #4]!
34189a84:	4619      	mov	r1, r3
34189a86:	ee33 6e47 	vfma.f32	q3, q1, r7
34189a8a:	edb1 9f02 	vldrw.u32	q4, [r1, #8]!
34189a8e:	461a      	mov	r2, r3
34189a90:	ee31 6e46 	vfma.f32	q3, q0, r6
34189a94:	edb2 5f03 	vldrw.u32	q2, [r2, #12]!
34189a98:	ee39 6e44 	vfma.f32	q3, q4, r4
34189a9c:	ee35 6e4b 	vfma.f32	q3, q2, fp
34189aa0:	eca5 7f04 	vstrw.32	q3, [r5], #16
34189aa4:	f00f c827 	le	lr, 34189a5a <arm_fir_f32+0x65e>
34189aa8:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
34189aaa:	9b00      	ldr	r3, [sp, #0]
34189aac:	eb02 1203 	add.w	r2, r2, r3, lsl #4
34189ab0:	920f      	str	r2, [sp, #60]	@ 0x3c
34189ab2:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
34189ab4:	eb02 1303 	add.w	r3, r2, r3, lsl #4
34189ab8:	9a04      	ldr	r2, [sp, #16]
34189aba:	f012 0203 	ands.w	r2, r2, #3
34189abe:	d02a      	beq.n	34189b16 <arm_fir_f32+0x71a>
34189ac0:	ed93 1f03 	vldrw.u32	q0, [r3, #12]
34189ac4:	ed93 9f02 	vldrw.u32	q4, [r3, #8]
34189ac8:	ed93 3f04 	vldrw.u32	q1, [r3, #16]
34189acc:	f022 e801 	vctp.32	r2
34189ad0:	ed93 5f05 	vldrw.u32	q2, [r3, #20]
34189ad4:	f103 0118 	add.w	r1, r3, #24
34189ad8:	f103 021c 	add.w	r2, r3, #28
34189adc:	ecb3 7f01 	vldrw.u32	q3, [r3], #4
34189ae0:	ed93 bf00 	vldrw.u32	q5, [r3, #0]
34189ae4:	ee37 6e6a 	vmul.f32	q3, q3, sl
34189ae8:	ee3b 6e49 	vfma.f32	q3, q5, r9
34189aec:	ee39 6e48 	vfma.f32	q3, q4, r8
34189af0:	ee31 6e4c 	vfma.f32	q3, q0, ip
34189af4:	ee33 6e47 	vfma.f32	q3, q1, r7
34189af8:	ed91 1f00 	vldrw.u32	q0, [r1, #0]
34189afc:	ee35 6e46 	vfma.f32	q3, q2, r6
34189b00:	ed92 3f00 	vldrw.u32	q1, [r2, #0]
34189b04:	ee31 6e44 	vfma.f32	q3, q0, r4
34189b08:	ee33 6e4b 	vfma.f32	q3, q1, fp
34189b0c:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
34189b0e:	fe71 0f4d 	vpst
34189b12:	ed83 7f00 	vstrwt.32	q3, [r3, #0]
34189b16:	9c0e      	ldr	r4, [sp, #56]	@ 0x38
34189b18:	990b      	ldr	r1, [sp, #44]	@ 0x2c
34189b1a:	9811      	ldr	r0, [sp, #68]	@ 0x44
34189b1c:	2c06      	cmp	r4, #6
34189b1e:	eb01 0300 	add.w	r3, r1, r0
34189b22:	dd1e      	ble.n	34189b62 <arm_fir_f32+0x766>
34189b24:	f06f 0203 	mvn.w	r2, #3
34189b28:	1a12      	subs	r2, r2, r0
34189b2a:	2a08      	cmp	r2, #8
34189b2c:	d92c      	bls.n	34189b88 <arm_fir_f32+0x78c>
34189b2e:	ed93 7f00 	vldrw.u32	q3, [r3, #0]
34189b32:	08a2      	lsrs	r2, r4, #2
34189b34:	2a02      	cmp	r2, #2
34189b36:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34189b3a:	d105      	bne.n	34189b48 <arm_fir_f32+0x74c>
34189b3c:	ed93 7f04 	vldrw.u32	q3, [r3, #16]
34189b40:	3110      	adds	r1, #16
34189b42:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34189b46:	e634      	b.n	341897b2 <arm_fir_f32+0x3b6>
34189b48:	691a      	ldr	r2, [r3, #16]
34189b4a:	610a      	str	r2, [r1, #16]
34189b4c:	695a      	ldr	r2, [r3, #20]
34189b4e:	614a      	str	r2, [r1, #20]
34189b50:	699b      	ldr	r3, [r3, #24]
34189b52:	618b      	str	r3, [r1, #24]
34189b54:	e62d      	b.n	341897b2 <arm_fir_f32+0x3b6>
34189b56:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189b58:	e4cd      	b.n	341894f6 <arm_fir_f32+0xfa>
34189b5a:	2320      	movs	r3, #32
34189b5c:	e58d      	b.n	3418967a <arm_fir_f32+0x27e>
34189b5e:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189b60:	e6e7      	b.n	34189932 <arm_fir_f32+0x536>
34189b62:	681a      	ldr	r2, [r3, #0]
34189b64:	600a      	str	r2, [r1, #0]
34189b66:	685a      	ldr	r2, [r3, #4]
34189b68:	604a      	str	r2, [r1, #4]
34189b6a:	689a      	ldr	r2, [r3, #8]
34189b6c:	608a      	str	r2, [r1, #8]
34189b6e:	68da      	ldr	r2, [r3, #12]
34189b70:	60ca      	str	r2, [r1, #12]
34189b72:	691a      	ldr	r2, [r3, #16]
34189b74:	610a      	str	r2, [r1, #16]
34189b76:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189b78:	2a05      	cmp	r2, #5
34189b7a:	f43f ae1a 	beq.w	341897b2 <arm_fir_f32+0x3b6>
34189b7e:	695b      	ldr	r3, [r3, #20]
34189b80:	614b      	str	r3, [r1, #20]
34189b82:	e616      	b.n	341897b2 <arm_fir_f32+0x3b6>
34189b84:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189b86:	e797      	b.n	34189ab8 <arm_fir_f32+0x6bc>
34189b88:	681a      	ldr	r2, [r3, #0]
34189b8a:	600a      	str	r2, [r1, #0]
34189b8c:	685a      	ldr	r2, [r3, #4]
34189b8e:	604a      	str	r2, [r1, #4]
34189b90:	689a      	ldr	r2, [r3, #8]
34189b92:	608a      	str	r2, [r1, #8]
34189b94:	68da      	ldr	r2, [r3, #12]
34189b96:	60ca      	str	r2, [r1, #12]
34189b98:	691a      	ldr	r2, [r3, #16]
34189b9a:	610a      	str	r2, [r1, #16]
34189b9c:	695a      	ldr	r2, [r3, #20]
34189b9e:	614a      	str	r2, [r1, #20]
34189ba0:	699a      	ldr	r2, [r3, #24]
34189ba2:	618a      	str	r2, [r1, #24]
34189ba4:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189ba6:	2a07      	cmp	r2, #7
34189ba8:	f43f ae03 	beq.w	341897b2 <arm_fir_f32+0x3b6>
34189bac:	69db      	ldr	r3, [r3, #28]
34189bae:	61cb      	str	r3, [r1, #28]
34189bb0:	e5ff      	b.n	341897b2 <arm_fir_f32+0x3b6>
34189bb2:	bf00      	nop

34189bb4 <arm_fir_init_f16>:
34189bb4:	b510      	push	{r4, lr}
34189bb6:	468e      	mov	lr, r1
34189bb8:	9902      	ldr	r1, [sp, #8]
34189bba:	6082      	str	r2, [r0, #8]
34189bbc:	f101 0c07 	add.w	ip, r1, #7
34189bc0:	f02c 0c07 	bic.w	ip, ip, #7
34189bc4:	3901      	subs	r1, #1
34189bc6:	448c      	add	ip, r1
34189bc8:	44f4      	add	ip, lr
34189bca:	4604      	mov	r4, r0
34189bcc:	f8a0 e000 	strh.w	lr, [r0]
34189bd0:	2100      	movs	r1, #0
34189bd2:	4618      	mov	r0, r3
34189bd4:	ea4f 024c 	mov.w	r2, ip, lsl #1
34189bd8:	f000 fe62 	bl	3418a8a0 <memset>
34189bdc:	6060      	str	r0, [r4, #4]
34189bde:	bd10      	pop	{r4, pc}

34189be0 <arm_fir_init_f32>:
34189be0:	b510      	push	{r4, lr}
34189be2:	468e      	mov	lr, r1
34189be4:	4604      	mov	r4, r0
34189be6:	9802      	ldr	r0, [sp, #8]
34189be8:	60a2      	str	r2, [r4, #8]
34189bea:	eb0e 0c40 	add.w	ip, lr, r0, lsl #1
34189bee:	f10c 3cff 	add.w	ip, ip, #4294967295	@ 0xffffffff
34189bf2:	2100      	movs	r1, #0
34189bf4:	4618      	mov	r0, r3
34189bf6:	f8a4 e000 	strh.w	lr, [r4]
34189bfa:	ea4f 028c 	mov.w	r2, ip, lsl #2
34189bfe:	f000 fe4f 	bl	3418a8a0 <memset>
34189c02:	6060      	str	r0, [r4, #4]
34189c04:	bd10      	pop	{r4, pc}
34189c06:	bf00      	nop

34189c08 <__cvt>:
34189c08:	b5f0      	push	{r4, r5, r6, r7, lr}
34189c0a:	ed2d 8b02 	vpush	{d8}
34189c0e:	eeb0 8b40 	vmov.f64	d8, d0
34189c12:	b085      	sub	sp, #20
34189c14:	4617      	mov	r7, r2
34189c16:	460c      	mov	r4, r1
34189c18:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
34189c1a:	ee18 2a90 	vmov	r2, s17
34189c1e:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189c20:	f025 0520 	bic.w	r5, r5, #32
34189c24:	2a00      	cmp	r2, #0
34189c26:	bfb6      	itet	lt
34189c28:	222d      	movlt	r2, #45	@ 0x2d
34189c2a:	2200      	movge	r2, #0
34189c2c:	eeb1 8b40 	vneglt.f64	d8, d0
34189c30:	2d46      	cmp	r5, #70	@ 0x46
34189c32:	701a      	strb	r2, [r3, #0]
34189c34:	d004      	beq.n	34189c40 <__cvt+0x38>
34189c36:	2d45      	cmp	r5, #69	@ 0x45
34189c38:	d100      	bne.n	34189c3c <__cvt+0x34>
34189c3a:	3401      	adds	r4, #1
34189c3c:	2102      	movs	r1, #2
34189c3e:	e000      	b.n	34189c42 <__cvt+0x3a>
34189c40:	2103      	movs	r1, #3
34189c42:	ab03      	add	r3, sp, #12
34189c44:	eeb0 0b48 	vmov.f64	d0, d8
34189c48:	4622      	mov	r2, r4
34189c4a:	9301      	str	r3, [sp, #4]
34189c4c:	ab02      	add	r3, sp, #8
34189c4e:	9300      	str	r3, [sp, #0]
34189c50:	4633      	mov	r3, r6
34189c52:	f000 ff4d 	bl	3418aaf0 <_dtoa_r>
34189c56:	2d47      	cmp	r5, #71	@ 0x47
34189c58:	d114      	bne.n	34189c84 <__cvt+0x7c>
34189c5a:	07fb      	lsls	r3, r7, #31
34189c5c:	d50a      	bpl.n	34189c74 <__cvt+0x6c>
34189c5e:	1902      	adds	r2, r0, r4
34189c60:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189c64:	2130      	movs	r1, #48	@ 0x30
34189c66:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189c6a:	bf08      	it	eq
34189c6c:	9203      	streq	r2, [sp, #12]
34189c6e:	9b03      	ldr	r3, [sp, #12]
34189c70:	4293      	cmp	r3, r2
34189c72:	d319      	bcc.n	34189ca8 <__cvt+0xa0>
34189c74:	9b03      	ldr	r3, [sp, #12]
34189c76:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189c78:	1a1b      	subs	r3, r3, r0
34189c7a:	6013      	str	r3, [r2, #0]
34189c7c:	b005      	add	sp, #20
34189c7e:	ecbd 8b02 	vpop	{d8}
34189c82:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189c84:	2d46      	cmp	r5, #70	@ 0x46
34189c86:	eb00 0204 	add.w	r2, r0, r4
34189c8a:	d1e9      	bne.n	34189c60 <__cvt+0x58>
34189c8c:	7803      	ldrb	r3, [r0, #0]
34189c8e:	2b30      	cmp	r3, #48	@ 0x30
34189c90:	d107      	bne.n	34189ca2 <__cvt+0x9a>
34189c92:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189c96:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189c9a:	bf1c      	itt	ne
34189c9c:	f1c4 0401 	rsbne	r4, r4, #1
34189ca0:	6034      	strne	r4, [r6, #0]
34189ca2:	6833      	ldr	r3, [r6, #0]
34189ca4:	441a      	add	r2, r3
34189ca6:	e7db      	b.n	34189c60 <__cvt+0x58>
34189ca8:	1c5c      	adds	r4, r3, #1
34189caa:	9403      	str	r4, [sp, #12]
34189cac:	7019      	strb	r1, [r3, #0]
34189cae:	e7de      	b.n	34189c6e <__cvt+0x66>

34189cb0 <__exponent>:
34189cb0:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
34189cb2:	2900      	cmp	r1, #0
34189cb4:	7002      	strb	r2, [r0, #0]
34189cb6:	bfba      	itte	lt
34189cb8:	4249      	neglt	r1, r1
34189cba:	232d      	movlt	r3, #45	@ 0x2d
34189cbc:	232b      	movge	r3, #43	@ 0x2b
34189cbe:	2909      	cmp	r1, #9
34189cc0:	7043      	strb	r3, [r0, #1]
34189cc2:	dd28      	ble.n	34189d16 <__exponent+0x66>
34189cc4:	f10d 0407 	add.w	r4, sp, #7
34189cc8:	270a      	movs	r7, #10
34189cca:	4625      	mov	r5, r4
34189ccc:	4622      	mov	r2, r4
34189cce:	3c01      	subs	r4, #1
34189cd0:	fbb1 f6f7 	udiv	r6, r1, r7
34189cd4:	fb07 1316 	mls	r3, r7, r6, r1
34189cd8:	3330      	adds	r3, #48	@ 0x30
34189cda:	f802 3c01 	strb.w	r3, [r2, #-1]
34189cde:	460b      	mov	r3, r1
34189ce0:	4631      	mov	r1, r6
34189ce2:	2b63      	cmp	r3, #99	@ 0x63
34189ce4:	dcf2      	bgt.n	34189ccc <__exponent+0x1c>
34189ce6:	3130      	adds	r1, #48	@ 0x30
34189ce8:	1e93      	subs	r3, r2, #2
34189cea:	f804 1c01 	strb.w	r1, [r4, #-1]
34189cee:	1c41      	adds	r1, r0, #1
34189cf0:	461c      	mov	r4, r3
34189cf2:	42ab      	cmp	r3, r5
34189cf4:	d30a      	bcc.n	34189d0c <__exponent+0x5c>
34189cf6:	f10d 0309 	add.w	r3, sp, #9
34189cfa:	1a9b      	subs	r3, r3, r2
34189cfc:	1c82      	adds	r2, r0, #2
34189cfe:	42a5      	cmp	r5, r4
34189d00:	bf38      	it	cc
34189d02:	2300      	movcc	r3, #0
34189d04:	4413      	add	r3, r2
34189d06:	1a18      	subs	r0, r3, r0
34189d08:	b003      	add	sp, #12
34189d0a:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189d0c:	f813 6b01 	ldrb.w	r6, [r3], #1
34189d10:	f801 6f01 	strb.w	r6, [r1, #1]!
34189d14:	e7ed      	b.n	34189cf2 <__exponent+0x42>
34189d16:	2330      	movs	r3, #48	@ 0x30
34189d18:	3130      	adds	r1, #48	@ 0x30
34189d1a:	7083      	strb	r3, [r0, #2]
34189d1c:	1d03      	adds	r3, r0, #4
34189d1e:	70c1      	strb	r1, [r0, #3]
34189d20:	e7f1      	b.n	34189d06 <__exponent+0x56>
34189d22:	0000      	movs	r0, r0
34189d24:	0000      	movs	r0, r0
	...

34189d28 <_printf_float>:
34189d28:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189d2c:	b08d      	sub	sp, #52	@ 0x34
34189d2e:	460c      	mov	r4, r1
34189d30:	4616      	mov	r6, r2
34189d32:	461f      	mov	r7, r3
34189d34:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
34189d38:	4605      	mov	r5, r0
34189d3a:	f000 fdb9 	bl	3418a8b0 <_localeconv_r>
34189d3e:	f8d0 b000 	ldr.w	fp, [r0]
34189d42:	4658      	mov	r0, fp
34189d44:	f7f6 fee4 	bl	34180b10 <strlen>
34189d48:	2300      	movs	r3, #0
34189d4a:	f894 9018 	ldrb.w	r9, [r4, #24]
34189d4e:	930a      	str	r3, [sp, #40]	@ 0x28
34189d50:	f8d8 3000 	ldr.w	r3, [r8]
34189d54:	6822      	ldr	r2, [r4, #0]
34189d56:	3307      	adds	r3, #7
34189d58:	9005      	str	r0, [sp, #20]
34189d5a:	f023 0307 	bic.w	r3, r3, #7
34189d5e:	ecb3 0b02 	vldmia	r3!, {d0}
34189d62:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 34189fc8 <_printf_float+0x2a0>
34189d66:	eeb0 6bc0 	vabs.f64	d6, d0
34189d6a:	f8c8 3000 	str.w	r3, [r8]
34189d6e:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
34189d72:	eeb4 6b47 	vcmp.f64	d6, d7
34189d76:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189d7a:	dd24      	ble.n	34189dc6 <_printf_float+0x9e>
34189d7c:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
34189d80:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189d84:	d502      	bpl.n	34189d8c <_printf_float+0x64>
34189d86:	232d      	movs	r3, #45	@ 0x2d
34189d88:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189d8c:	4990      	ldr	r1, [pc, #576]	@ (34189fd0 <_printf_float+0x2a8>)
34189d8e:	4b91      	ldr	r3, [pc, #580]	@ (34189fd4 <_printf_float+0x2ac>)
34189d90:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
34189d94:	bf8c      	ite	hi
34189d96:	4688      	movhi	r8, r1
34189d98:	4698      	movls	r8, r3
34189d9a:	f022 0204 	bic.w	r2, r2, #4
34189d9e:	2303      	movs	r3, #3
34189da0:	f04f 0a00 	mov.w	sl, #0
34189da4:	6022      	str	r2, [r4, #0]
34189da6:	6123      	str	r3, [r4, #16]
34189da8:	4633      	mov	r3, r6
34189daa:	aa0b      	add	r2, sp, #44	@ 0x2c
34189dac:	4621      	mov	r1, r4
34189dae:	4628      	mov	r0, r5
34189db0:	9700      	str	r7, [sp, #0]
34189db2:	f000 f9d3 	bl	3418a15c <_printf_common>
34189db6:	3001      	adds	r0, #1
34189db8:	f040 8089 	bne.w	34189ece <_printf_float+0x1a6>
34189dbc:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189dc0:	b00d      	add	sp, #52	@ 0x34
34189dc2:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189dc6:	eeb4 0b40 	vcmp.f64	d0, d0
34189dca:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189dce:	d709      	bvc.n	34189de4 <_printf_float+0xbc>
34189dd0:	ee10 3a90 	vmov	r3, s1
34189dd4:	4980      	ldr	r1, [pc, #512]	@ (34189fd8 <_printf_float+0x2b0>)
34189dd6:	2b00      	cmp	r3, #0
34189dd8:	bfbc      	itt	lt
34189dda:	232d      	movlt	r3, #45	@ 0x2d
34189ddc:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
34189de0:	4b7e      	ldr	r3, [pc, #504]	@ (34189fdc <_printf_float+0x2b4>)
34189de2:	e7d5      	b.n	34189d90 <_printf_float+0x68>
34189de4:	6863      	ldr	r3, [r4, #4]
34189de6:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
34189dea:	1c59      	adds	r1, r3, #1
34189dec:	d139      	bne.n	34189e62 <_printf_float+0x13a>
34189dee:	2306      	movs	r3, #6
34189df0:	6063      	str	r3, [r4, #4]
34189df2:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
34189df6:	2300      	movs	r3, #0
34189df8:	4628      	mov	r0, r5
34189dfa:	6022      	str	r2, [r4, #0]
34189dfc:	9303      	str	r3, [sp, #12]
34189dfe:	ab0a      	add	r3, sp, #40	@ 0x28
34189e00:	e9cd 9301 	strd	r9, r3, [sp, #4]
34189e04:	ab09      	add	r3, sp, #36	@ 0x24
34189e06:	9300      	str	r3, [sp, #0]
34189e08:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
34189e0c:	6861      	ldr	r1, [r4, #4]
34189e0e:	f7ff fefb 	bl	34189c08 <__cvt>
34189e12:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34189e16:	4680      	mov	r8, r0
34189e18:	9909      	ldr	r1, [sp, #36]	@ 0x24
34189e1a:	d129      	bne.n	34189e70 <_printf_float+0x148>
34189e1c:	1cc8      	adds	r0, r1, #3
34189e1e:	db02      	blt.n	34189e26 <_printf_float+0xfe>
34189e20:	6863      	ldr	r3, [r4, #4]
34189e22:	428b      	cmp	r3, r1
34189e24:	da41      	bge.n	34189eaa <_printf_float+0x182>
34189e26:	f1a9 0902 	sub.w	r9, r9, #2
34189e2a:	fa5f f989 	uxtb.w	r9, r9
34189e2e:	3901      	subs	r1, #1
34189e30:	464a      	mov	r2, r9
34189e32:	f104 0050 	add.w	r0, r4, #80	@ 0x50
34189e36:	9109      	str	r1, [sp, #36]	@ 0x24
34189e38:	f7ff ff3a 	bl	34189cb0 <__exponent>
34189e3c:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
34189e3e:	4682      	mov	sl, r0
34189e40:	1813      	adds	r3, r2, r0
34189e42:	2a01      	cmp	r2, #1
34189e44:	6123      	str	r3, [r4, #16]
34189e46:	dc02      	bgt.n	34189e4e <_printf_float+0x126>
34189e48:	6822      	ldr	r2, [r4, #0]
34189e4a:	07d2      	lsls	r2, r2, #31
34189e4c:	d501      	bpl.n	34189e52 <_printf_float+0x12a>
34189e4e:	3301      	adds	r3, #1
34189e50:	6123      	str	r3, [r4, #16]
34189e52:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
34189e56:	2b00      	cmp	r3, #0
34189e58:	d0a6      	beq.n	34189da8 <_printf_float+0x80>
34189e5a:	232d      	movs	r3, #45	@ 0x2d
34189e5c:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189e60:	e7a2      	b.n	34189da8 <_printf_float+0x80>
34189e62:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34189e66:	d1c4      	bne.n	34189df2 <_printf_float+0xca>
34189e68:	2b00      	cmp	r3, #0
34189e6a:	d1c2      	bne.n	34189df2 <_printf_float+0xca>
34189e6c:	2301      	movs	r3, #1
34189e6e:	e7bf      	b.n	34189df0 <_printf_float+0xc8>
34189e70:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189e74:	d9db      	bls.n	34189e2e <_printf_float+0x106>
34189e76:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
34189e7a:	d118      	bne.n	34189eae <_printf_float+0x186>
34189e7c:	2900      	cmp	r1, #0
34189e7e:	6863      	ldr	r3, [r4, #4]
34189e80:	dd0b      	ble.n	34189e9a <_printf_float+0x172>
34189e82:	6121      	str	r1, [r4, #16]
34189e84:	b913      	cbnz	r3, 34189e8c <_printf_float+0x164>
34189e86:	6822      	ldr	r2, [r4, #0]
34189e88:	07d0      	lsls	r0, r2, #31
34189e8a:	d502      	bpl.n	34189e92 <_printf_float+0x16a>
34189e8c:	3301      	adds	r3, #1
34189e8e:	440b      	add	r3, r1
34189e90:	6123      	str	r3, [r4, #16]
34189e92:	f04f 0a00 	mov.w	sl, #0
34189e96:	65a1      	str	r1, [r4, #88]	@ 0x58
34189e98:	e7db      	b.n	34189e52 <_printf_float+0x12a>
34189e9a:	b913      	cbnz	r3, 34189ea2 <_printf_float+0x17a>
34189e9c:	6822      	ldr	r2, [r4, #0]
34189e9e:	07d2      	lsls	r2, r2, #31
34189ea0:	d501      	bpl.n	34189ea6 <_printf_float+0x17e>
34189ea2:	3302      	adds	r3, #2
34189ea4:	e7f4      	b.n	34189e90 <_printf_float+0x168>
34189ea6:	2301      	movs	r3, #1
34189ea8:	e7f2      	b.n	34189e90 <_printf_float+0x168>
34189eaa:	f04f 0967 	mov.w	r9, #103	@ 0x67
34189eae:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189eb0:	428b      	cmp	r3, r1
34189eb2:	dc05      	bgt.n	34189ec0 <_printf_float+0x198>
34189eb4:	6823      	ldr	r3, [r4, #0]
34189eb6:	6121      	str	r1, [r4, #16]
34189eb8:	07d8      	lsls	r0, r3, #31
34189eba:	d5ea      	bpl.n	34189e92 <_printf_float+0x16a>
34189ebc:	1c4b      	adds	r3, r1, #1
34189ebe:	e7e7      	b.n	34189e90 <_printf_float+0x168>
34189ec0:	2900      	cmp	r1, #0
34189ec2:	bfd4      	ite	le
34189ec4:	f1c1 0202 	rsble	r2, r1, #2
34189ec8:	2201      	movgt	r2, #1
34189eca:	4413      	add	r3, r2
34189ecc:	e7e0      	b.n	34189e90 <_printf_float+0x168>
34189ece:	6823      	ldr	r3, [r4, #0]
34189ed0:	055a      	lsls	r2, r3, #21
34189ed2:	d407      	bmi.n	34189ee4 <_printf_float+0x1bc>
34189ed4:	6923      	ldr	r3, [r4, #16]
34189ed6:	4642      	mov	r2, r8
34189ed8:	4631      	mov	r1, r6
34189eda:	4628      	mov	r0, r5
34189edc:	47b8      	blx	r7
34189ede:	3001      	adds	r0, #1
34189ee0:	d12a      	bne.n	34189f38 <_printf_float+0x210>
34189ee2:	e76b      	b.n	34189dbc <_printf_float+0x94>
34189ee4:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189ee8:	f240 80e2 	bls.w	3418a0b0 <_printf_float+0x388>
34189eec:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
34189ef0:	eeb5 7b40 	vcmp.f64	d7, #0.0
34189ef4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189ef8:	d133      	bne.n	34189f62 <_printf_float+0x23a>
34189efa:	2301      	movs	r3, #1
34189efc:	4a38      	ldr	r2, [pc, #224]	@ (34189fe0 <_printf_float+0x2b8>)
34189efe:	4631      	mov	r1, r6
34189f00:	4628      	mov	r0, r5
34189f02:	47b8      	blx	r7
34189f04:	3001      	adds	r0, #1
34189f06:	f43f af59 	beq.w	34189dbc <_printf_float+0x94>
34189f0a:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
34189f0e:	4543      	cmp	r3, r8
34189f10:	db02      	blt.n	34189f18 <_printf_float+0x1f0>
34189f12:	6823      	ldr	r3, [r4, #0]
34189f14:	07d8      	lsls	r0, r3, #31
34189f16:	d50f      	bpl.n	34189f38 <_printf_float+0x210>
34189f18:	9b05      	ldr	r3, [sp, #20]
34189f1a:	465a      	mov	r2, fp
34189f1c:	4631      	mov	r1, r6
34189f1e:	4628      	mov	r0, r5
34189f20:	47b8      	blx	r7
34189f22:	3001      	adds	r0, #1
34189f24:	f43f af4a 	beq.w	34189dbc <_printf_float+0x94>
34189f28:	f04f 0900 	mov.w	r9, #0
34189f2c:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189f30:	f104 0a1a 	add.w	sl, r4, #26
34189f34:	45c8      	cmp	r8, r9
34189f36:	dc09      	bgt.n	34189f4c <_printf_float+0x224>
34189f38:	6823      	ldr	r3, [r4, #0]
34189f3a:	079b      	lsls	r3, r3, #30
34189f3c:	f100 8109 	bmi.w	3418a152 <_printf_float+0x42a>
34189f40:	68e0      	ldr	r0, [r4, #12]
34189f42:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189f44:	4298      	cmp	r0, r3
34189f46:	bfb8      	it	lt
34189f48:	4618      	movlt	r0, r3
34189f4a:	e739      	b.n	34189dc0 <_printf_float+0x98>
34189f4c:	2301      	movs	r3, #1
34189f4e:	4652      	mov	r2, sl
34189f50:	4631      	mov	r1, r6
34189f52:	4628      	mov	r0, r5
34189f54:	47b8      	blx	r7
34189f56:	3001      	adds	r0, #1
34189f58:	f43f af30 	beq.w	34189dbc <_printf_float+0x94>
34189f5c:	f109 0901 	add.w	r9, r9, #1
34189f60:	e7e8      	b.n	34189f34 <_printf_float+0x20c>
34189f62:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189f64:	2b00      	cmp	r3, #0
34189f66:	dc3d      	bgt.n	34189fe4 <_printf_float+0x2bc>
34189f68:	2301      	movs	r3, #1
34189f6a:	4a1d      	ldr	r2, [pc, #116]	@ (34189fe0 <_printf_float+0x2b8>)
34189f6c:	4631      	mov	r1, r6
34189f6e:	4628      	mov	r0, r5
34189f70:	47b8      	blx	r7
34189f72:	3001      	adds	r0, #1
34189f74:	f43f af22 	beq.w	34189dbc <_printf_float+0x94>
34189f78:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
34189f7c:	ea59 0303 	orrs.w	r3, r9, r3
34189f80:	d102      	bne.n	34189f88 <_printf_float+0x260>
34189f82:	6823      	ldr	r3, [r4, #0]
34189f84:	07d9      	lsls	r1, r3, #31
34189f86:	d5d7      	bpl.n	34189f38 <_printf_float+0x210>
34189f88:	9b05      	ldr	r3, [sp, #20]
34189f8a:	465a      	mov	r2, fp
34189f8c:	4631      	mov	r1, r6
34189f8e:	4628      	mov	r0, r5
34189f90:	47b8      	blx	r7
34189f92:	3001      	adds	r0, #1
34189f94:	f43f af12 	beq.w	34189dbc <_printf_float+0x94>
34189f98:	f04f 0a00 	mov.w	sl, #0
34189f9c:	f104 0b1a 	add.w	fp, r4, #26
34189fa0:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189fa2:	425b      	negs	r3, r3
34189fa4:	4553      	cmp	r3, sl
34189fa6:	dc01      	bgt.n	34189fac <_printf_float+0x284>
34189fa8:	464b      	mov	r3, r9
34189faa:	e794      	b.n	34189ed6 <_printf_float+0x1ae>
34189fac:	2301      	movs	r3, #1
34189fae:	465a      	mov	r2, fp
34189fb0:	4631      	mov	r1, r6
34189fb2:	4628      	mov	r0, r5
34189fb4:	47b8      	blx	r7
34189fb6:	3001      	adds	r0, #1
34189fb8:	f43f af00 	beq.w	34189dbc <_printf_float+0x94>
34189fbc:	f10a 0a01 	add.w	sl, sl, #1
34189fc0:	e7ee      	b.n	34189fa0 <_printf_float+0x278>
34189fc2:	bf00      	nop
34189fc4:	f3af 8000 	nop.w
34189fc8:	ffffffff 	.word	0xffffffff
34189fcc:	7fefffff 	.word	0x7fefffff
34189fd0:	3418c6ce 	.word	0x3418c6ce
34189fd4:	3418c6ca 	.word	0x3418c6ca
34189fd8:	3418c6d6 	.word	0x3418c6d6
34189fdc:	3418c6d2 	.word	0x3418c6d2
34189fe0:	3418c6da 	.word	0x3418c6da
34189fe4:	6da3      	ldr	r3, [r4, #88]	@ 0x58
34189fe6:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
34189fea:	4553      	cmp	r3, sl
34189fec:	bfa8      	it	ge
34189fee:	4653      	movge	r3, sl
34189ff0:	2b00      	cmp	r3, #0
34189ff2:	4699      	mov	r9, r3
34189ff4:	dc37      	bgt.n	3418a066 <_printf_float+0x33e>
34189ff6:	2300      	movs	r3, #0
34189ff8:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
34189ffc:	f104 021a 	add.w	r2, r4, #26
3418a000:	9307      	str	r3, [sp, #28]
3418a002:	6da3      	ldr	r3, [r4, #88]	@ 0x58
3418a004:	9907      	ldr	r1, [sp, #28]
3418a006:	9306      	str	r3, [sp, #24]
3418a008:	eba3 0309 	sub.w	r3, r3, r9
3418a00c:	428b      	cmp	r3, r1
3418a00e:	dc31      	bgt.n	3418a074 <_printf_float+0x34c>
3418a010:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a012:	459a      	cmp	sl, r3
3418a014:	dc3b      	bgt.n	3418a08e <_printf_float+0x366>
3418a016:	6823      	ldr	r3, [r4, #0]
3418a018:	07da      	lsls	r2, r3, #31
3418a01a:	d438      	bmi.n	3418a08e <_printf_float+0x366>
3418a01c:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a01e:	ebaa 0903 	sub.w	r9, sl, r3
3418a022:	9b06      	ldr	r3, [sp, #24]
3418a024:	ebaa 0303 	sub.w	r3, sl, r3
3418a028:	4599      	cmp	r9, r3
3418a02a:	bfa8      	it	ge
3418a02c:	4699      	movge	r9, r3
3418a02e:	f1b9 0f00 	cmp.w	r9, #0
3418a032:	dc34      	bgt.n	3418a09e <_printf_float+0x376>
3418a034:	f04f 0800 	mov.w	r8, #0
3418a038:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
3418a03c:	f104 0b1a 	add.w	fp, r4, #26
3418a040:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a042:	ebaa 0303 	sub.w	r3, sl, r3
3418a046:	eba3 0309 	sub.w	r3, r3, r9
3418a04a:	4543      	cmp	r3, r8
3418a04c:	f77f af74 	ble.w	34189f38 <_printf_float+0x210>
3418a050:	2301      	movs	r3, #1
3418a052:	465a      	mov	r2, fp
3418a054:	4631      	mov	r1, r6
3418a056:	4628      	mov	r0, r5
3418a058:	47b8      	blx	r7
3418a05a:	3001      	adds	r0, #1
3418a05c:	f43f aeae 	beq.w	34189dbc <_printf_float+0x94>
3418a060:	f108 0801 	add.w	r8, r8, #1
3418a064:	e7ec      	b.n	3418a040 <_printf_float+0x318>
3418a066:	4642      	mov	r2, r8
3418a068:	4631      	mov	r1, r6
3418a06a:	4628      	mov	r0, r5
3418a06c:	47b8      	blx	r7
3418a06e:	3001      	adds	r0, #1
3418a070:	d1c1      	bne.n	34189ff6 <_printf_float+0x2ce>
3418a072:	e6a3      	b.n	34189dbc <_printf_float+0x94>
3418a074:	2301      	movs	r3, #1
3418a076:	4631      	mov	r1, r6
3418a078:	4628      	mov	r0, r5
3418a07a:	9206      	str	r2, [sp, #24]
3418a07c:	47b8      	blx	r7
3418a07e:	3001      	adds	r0, #1
3418a080:	f43f ae9c 	beq.w	34189dbc <_printf_float+0x94>
3418a084:	9b07      	ldr	r3, [sp, #28]
3418a086:	9a06      	ldr	r2, [sp, #24]
3418a088:	3301      	adds	r3, #1
3418a08a:	9307      	str	r3, [sp, #28]
3418a08c:	e7b9      	b.n	3418a002 <_printf_float+0x2da>
3418a08e:	9b05      	ldr	r3, [sp, #20]
3418a090:	465a      	mov	r2, fp
3418a092:	4631      	mov	r1, r6
3418a094:	4628      	mov	r0, r5
3418a096:	47b8      	blx	r7
3418a098:	3001      	adds	r0, #1
3418a09a:	d1bf      	bne.n	3418a01c <_printf_float+0x2f4>
3418a09c:	e68e      	b.n	34189dbc <_printf_float+0x94>
3418a09e:	9a06      	ldr	r2, [sp, #24]
3418a0a0:	464b      	mov	r3, r9
3418a0a2:	4631      	mov	r1, r6
3418a0a4:	4628      	mov	r0, r5
3418a0a6:	4442      	add	r2, r8
3418a0a8:	47b8      	blx	r7
3418a0aa:	3001      	adds	r0, #1
3418a0ac:	d1c2      	bne.n	3418a034 <_printf_float+0x30c>
3418a0ae:	e685      	b.n	34189dbc <_printf_float+0x94>
3418a0b0:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
3418a0b4:	f1b9 0f01 	cmp.w	r9, #1
3418a0b8:	dc01      	bgt.n	3418a0be <_printf_float+0x396>
3418a0ba:	07db      	lsls	r3, r3, #31
3418a0bc:	d536      	bpl.n	3418a12c <_printf_float+0x404>
3418a0be:	2301      	movs	r3, #1
3418a0c0:	4642      	mov	r2, r8
3418a0c2:	4631      	mov	r1, r6
3418a0c4:	4628      	mov	r0, r5
3418a0c6:	47b8      	blx	r7
3418a0c8:	3001      	adds	r0, #1
3418a0ca:	f43f ae77 	beq.w	34189dbc <_printf_float+0x94>
3418a0ce:	9b05      	ldr	r3, [sp, #20]
3418a0d0:	465a      	mov	r2, fp
3418a0d2:	4631      	mov	r1, r6
3418a0d4:	4628      	mov	r0, r5
3418a0d6:	47b8      	blx	r7
3418a0d8:	3001      	adds	r0, #1
3418a0da:	f43f ae6f 	beq.w	34189dbc <_printf_float+0x94>
3418a0de:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
3418a0e2:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
3418a0e6:	eeb5 7b40 	vcmp.f64	d7, #0.0
3418a0ea:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a0ee:	d018      	beq.n	3418a122 <_printf_float+0x3fa>
3418a0f0:	464b      	mov	r3, r9
3418a0f2:	f108 0201 	add.w	r2, r8, #1
3418a0f6:	4631      	mov	r1, r6
3418a0f8:	4628      	mov	r0, r5
3418a0fa:	47b8      	blx	r7
3418a0fc:	3001      	adds	r0, #1
3418a0fe:	d10c      	bne.n	3418a11a <_printf_float+0x3f2>
3418a100:	e65c      	b.n	34189dbc <_printf_float+0x94>
3418a102:	2301      	movs	r3, #1
3418a104:	465a      	mov	r2, fp
3418a106:	4631      	mov	r1, r6
3418a108:	4628      	mov	r0, r5
3418a10a:	47b8      	blx	r7
3418a10c:	3001      	adds	r0, #1
3418a10e:	f43f ae55 	beq.w	34189dbc <_printf_float+0x94>
3418a112:	f108 0801 	add.w	r8, r8, #1
3418a116:	45c8      	cmp	r8, r9
3418a118:	dbf3      	blt.n	3418a102 <_printf_float+0x3da>
3418a11a:	4653      	mov	r3, sl
3418a11c:	f104 0250 	add.w	r2, r4, #80	@ 0x50
3418a120:	e6da      	b.n	34189ed8 <_printf_float+0x1b0>
3418a122:	f04f 0800 	mov.w	r8, #0
3418a126:	f104 0b1a 	add.w	fp, r4, #26
3418a12a:	e7f4      	b.n	3418a116 <_printf_float+0x3ee>
3418a12c:	2301      	movs	r3, #1
3418a12e:	4642      	mov	r2, r8
3418a130:	e7e1      	b.n	3418a0f6 <_printf_float+0x3ce>
3418a132:	2301      	movs	r3, #1
3418a134:	464a      	mov	r2, r9
3418a136:	4631      	mov	r1, r6
3418a138:	4628      	mov	r0, r5
3418a13a:	47b8      	blx	r7
3418a13c:	3001      	adds	r0, #1
3418a13e:	f43f ae3d 	beq.w	34189dbc <_printf_float+0x94>
3418a142:	f108 0801 	add.w	r8, r8, #1
3418a146:	68e3      	ldr	r3, [r4, #12]
3418a148:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418a14a:	1a5b      	subs	r3, r3, r1
3418a14c:	4543      	cmp	r3, r8
3418a14e:	dcf0      	bgt.n	3418a132 <_printf_float+0x40a>
3418a150:	e6f6      	b.n	34189f40 <_printf_float+0x218>
3418a152:	f04f 0800 	mov.w	r8, #0
3418a156:	f104 0919 	add.w	r9, r4, #25
3418a15a:	e7f4      	b.n	3418a146 <_printf_float+0x41e>

3418a15c <_printf_common>:
3418a15c:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418a160:	4616      	mov	r6, r2
3418a162:	4698      	mov	r8, r3
3418a164:	688a      	ldr	r2, [r1, #8]
3418a166:	4607      	mov	r7, r0
3418a168:	690b      	ldr	r3, [r1, #16]
3418a16a:	460c      	mov	r4, r1
3418a16c:	f8dd 9020 	ldr.w	r9, [sp, #32]
3418a170:	4293      	cmp	r3, r2
3418a172:	bfb8      	it	lt
3418a174:	4613      	movlt	r3, r2
3418a176:	6033      	str	r3, [r6, #0]
3418a178:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
3418a17c:	b10a      	cbz	r2, 3418a182 <_printf_common+0x26>
3418a17e:	3301      	adds	r3, #1
3418a180:	6033      	str	r3, [r6, #0]
3418a182:	6823      	ldr	r3, [r4, #0]
3418a184:	0699      	lsls	r1, r3, #26
3418a186:	bf42      	ittt	mi
3418a188:	6833      	ldrmi	r3, [r6, #0]
3418a18a:	3302      	addmi	r3, #2
3418a18c:	6033      	strmi	r3, [r6, #0]
3418a18e:	6825      	ldr	r5, [r4, #0]
3418a190:	f015 0506 	ands.w	r5, r5, #6
3418a194:	d106      	bne.n	3418a1a4 <_printf_common+0x48>
3418a196:	f104 0a19 	add.w	sl, r4, #25
3418a19a:	68e3      	ldr	r3, [r4, #12]
3418a19c:	6832      	ldr	r2, [r6, #0]
3418a19e:	1a9b      	subs	r3, r3, r2
3418a1a0:	42ab      	cmp	r3, r5
3418a1a2:	dc2b      	bgt.n	3418a1fc <_printf_common+0xa0>
3418a1a4:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
3418a1a8:	6822      	ldr	r2, [r4, #0]
3418a1aa:	3b00      	subs	r3, #0
3418a1ac:	bf18      	it	ne
3418a1ae:	2301      	movne	r3, #1
3418a1b0:	0692      	lsls	r2, r2, #26
3418a1b2:	d430      	bmi.n	3418a216 <_printf_common+0xba>
3418a1b4:	f104 0243 	add.w	r2, r4, #67	@ 0x43
3418a1b8:	4641      	mov	r1, r8
3418a1ba:	4638      	mov	r0, r7
3418a1bc:	47c8      	blx	r9
3418a1be:	3001      	adds	r0, #1
3418a1c0:	d023      	beq.n	3418a20a <_printf_common+0xae>
3418a1c2:	6823      	ldr	r3, [r4, #0]
3418a1c4:	341a      	adds	r4, #26
3418a1c6:	f854 2c0a 	ldr.w	r2, [r4, #-10]
3418a1ca:	f003 0306 	and.w	r3, r3, #6
3418a1ce:	2b04      	cmp	r3, #4
3418a1d0:	bf0a      	itet	eq
3418a1d2:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
3418a1d6:	2500      	movne	r5, #0
3418a1d8:	6833      	ldreq	r3, [r6, #0]
3418a1da:	f04f 0600 	mov.w	r6, #0
3418a1de:	bf08      	it	eq
3418a1e0:	1aed      	subeq	r5, r5, r3
3418a1e2:	f854 3c12 	ldr.w	r3, [r4, #-18]
3418a1e6:	bf08      	it	eq
3418a1e8:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
3418a1ec:	4293      	cmp	r3, r2
3418a1ee:	bfc4      	itt	gt
3418a1f0:	1a9b      	subgt	r3, r3, r2
3418a1f2:	18ed      	addgt	r5, r5, r3
3418a1f4:	42b5      	cmp	r5, r6
3418a1f6:	d11a      	bne.n	3418a22e <_printf_common+0xd2>
3418a1f8:	2000      	movs	r0, #0
3418a1fa:	e008      	b.n	3418a20e <_printf_common+0xb2>
3418a1fc:	2301      	movs	r3, #1
3418a1fe:	4652      	mov	r2, sl
3418a200:	4641      	mov	r1, r8
3418a202:	4638      	mov	r0, r7
3418a204:	47c8      	blx	r9
3418a206:	3001      	adds	r0, #1
3418a208:	d103      	bne.n	3418a212 <_printf_common+0xb6>
3418a20a:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a20e:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418a212:	3501      	adds	r5, #1
3418a214:	e7c1      	b.n	3418a19a <_printf_common+0x3e>
3418a216:	18e1      	adds	r1, r4, r3
3418a218:	1c5a      	adds	r2, r3, #1
3418a21a:	2030      	movs	r0, #48	@ 0x30
3418a21c:	3302      	adds	r3, #2
3418a21e:	4422      	add	r2, r4
3418a220:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
3418a224:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
3418a228:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
3418a22c:	e7c2      	b.n	3418a1b4 <_printf_common+0x58>
3418a22e:	2301      	movs	r3, #1
3418a230:	4622      	mov	r2, r4
3418a232:	4641      	mov	r1, r8
3418a234:	4638      	mov	r0, r7
3418a236:	47c8      	blx	r9
3418a238:	3001      	adds	r0, #1
3418a23a:	d0e6      	beq.n	3418a20a <_printf_common+0xae>
3418a23c:	3601      	adds	r6, #1
3418a23e:	e7d9      	b.n	3418a1f4 <_printf_common+0x98>

3418a240 <_printf_i>:
3418a240:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
3418a244:	7e0d      	ldrb	r5, [r1, #24]
3418a246:	b085      	sub	sp, #20
3418a248:	4690      	mov	r8, r2
3418a24a:	4607      	mov	r7, r0
3418a24c:	2d78      	cmp	r5, #120	@ 0x78
3418a24e:	460c      	mov	r4, r1
3418a250:	4699      	mov	r9, r3
3418a252:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
3418a254:	f101 0243 	add.w	r2, r1, #67	@ 0x43
3418a258:	d807      	bhi.n	3418a26a <_printf_i+0x2a>
3418a25a:	2d62      	cmp	r5, #98	@ 0x62
3418a25c:	d80a      	bhi.n	3418a274 <_printf_i+0x34>
3418a25e:	2d00      	cmp	r5, #0
3418a260:	f000 80d7 	beq.w	3418a412 <_printf_i+0x1d2>
3418a264:	2d58      	cmp	r5, #88	@ 0x58
3418a266:	f000 80bc 	beq.w	3418a3e2 <_printf_i+0x1a2>
3418a26a:	f104 0642 	add.w	r6, r4, #66	@ 0x42
3418a26e:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
3418a272:	e03b      	b.n	3418a2ec <_printf_i+0xac>
3418a274:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
3418a278:	2b15      	cmp	r3, #21
3418a27a:	d8f6      	bhi.n	3418a26a <_printf_i+0x2a>
3418a27c:	a101      	add	r1, pc, #4	@ (adr r1, 3418a284 <_printf_i+0x44>)
3418a27e:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
3418a282:	bf00      	nop
3418a284:	3418a2dd 	.word	0x3418a2dd
3418a288:	3418a2f1 	.word	0x3418a2f1
3418a28c:	3418a26b 	.word	0x3418a26b
3418a290:	3418a26b 	.word	0x3418a26b
3418a294:	3418a26b 	.word	0x3418a26b
3418a298:	3418a26b 	.word	0x3418a26b
3418a29c:	3418a2f1 	.word	0x3418a2f1
3418a2a0:	3418a26b 	.word	0x3418a26b
3418a2a4:	3418a26b 	.word	0x3418a26b
3418a2a8:	3418a26b 	.word	0x3418a26b
3418a2ac:	3418a26b 	.word	0x3418a26b
3418a2b0:	3418a3f9 	.word	0x3418a3f9
3418a2b4:	3418a31b 	.word	0x3418a31b
3418a2b8:	3418a3ab 	.word	0x3418a3ab
3418a2bc:	3418a26b 	.word	0x3418a26b
3418a2c0:	3418a26b 	.word	0x3418a26b
3418a2c4:	3418a41b 	.word	0x3418a41b
3418a2c8:	3418a26b 	.word	0x3418a26b
3418a2cc:	3418a31b 	.word	0x3418a31b
3418a2d0:	3418a26b 	.word	0x3418a26b
3418a2d4:	3418a26b 	.word	0x3418a26b
3418a2d8:	3418a3b3 	.word	0x3418a3b3
3418a2dc:	6833      	ldr	r3, [r6, #0]
3418a2de:	1d1a      	adds	r2, r3, #4
3418a2e0:	681b      	ldr	r3, [r3, #0]
3418a2e2:	6032      	str	r2, [r6, #0]
3418a2e4:	f104 0642 	add.w	r6, r4, #66	@ 0x42
3418a2e8:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
3418a2ec:	2301      	movs	r3, #1
3418a2ee:	e0a1      	b.n	3418a434 <_printf_i+0x1f4>
3418a2f0:	6833      	ldr	r3, [r6, #0]
3418a2f2:	6820      	ldr	r0, [r4, #0]
3418a2f4:	1d19      	adds	r1, r3, #4
3418a2f6:	6031      	str	r1, [r6, #0]
3418a2f8:	0606      	lsls	r6, r0, #24
3418a2fa:	d501      	bpl.n	3418a300 <_printf_i+0xc0>
3418a2fc:	681d      	ldr	r5, [r3, #0]
3418a2fe:	e003      	b.n	3418a308 <_printf_i+0xc8>
3418a300:	0645      	lsls	r5, r0, #25
3418a302:	d5fb      	bpl.n	3418a2fc <_printf_i+0xbc>
3418a304:	f9b3 5000 	ldrsh.w	r5, [r3]
3418a308:	2d00      	cmp	r5, #0
3418a30a:	da03      	bge.n	3418a314 <_printf_i+0xd4>
3418a30c:	232d      	movs	r3, #45	@ 0x2d
3418a30e:	426d      	negs	r5, r5
3418a310:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418a314:	485b      	ldr	r0, [pc, #364]	@ (3418a484 <_printf_i+0x244>)
3418a316:	230a      	movs	r3, #10
3418a318:	e011      	b.n	3418a33e <_printf_i+0xfe>
3418a31a:	6821      	ldr	r1, [r4, #0]
3418a31c:	6833      	ldr	r3, [r6, #0]
3418a31e:	0608      	lsls	r0, r1, #24
3418a320:	f853 5b04 	ldr.w	r5, [r3], #4
3418a324:	d402      	bmi.n	3418a32c <_printf_i+0xec>
3418a326:	0649      	lsls	r1, r1, #25
3418a328:	bf48      	it	mi
3418a32a:	b2ad      	uxthmi	r5, r5
3418a32c:	6033      	str	r3, [r6, #0]
3418a32e:	7e23      	ldrb	r3, [r4, #24]
3418a330:	4854      	ldr	r0, [pc, #336]	@ (3418a484 <_printf_i+0x244>)
3418a332:	2b6f      	cmp	r3, #111	@ 0x6f
3418a334:	d15c      	bne.n	3418a3f0 <_printf_i+0x1b0>
3418a336:	2308      	movs	r3, #8
3418a338:	2100      	movs	r1, #0
3418a33a:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
3418a33e:	6866      	ldr	r6, [r4, #4]
3418a340:	2e00      	cmp	r6, #0
3418a342:	60a6      	str	r6, [r4, #8]
3418a344:	db05      	blt.n	3418a352 <_printf_i+0x112>
3418a346:	6821      	ldr	r1, [r4, #0]
3418a348:	432e      	orrs	r6, r5
3418a34a:	f021 0104 	bic.w	r1, r1, #4
3418a34e:	6021      	str	r1, [r4, #0]
3418a350:	d050      	beq.n	3418a3f4 <_printf_i+0x1b4>
3418a352:	4616      	mov	r6, r2
3418a354:	fbb5 f1f3 	udiv	r1, r5, r3
3418a358:	fb03 5c11 	mls	ip, r3, r1, r5
3418a35c:	f810 c00c 	ldrb.w	ip, [r0, ip]
3418a360:	f806 cd01 	strb.w	ip, [r6, #-1]!
3418a364:	46ac      	mov	ip, r5
3418a366:	460d      	mov	r5, r1
3418a368:	4563      	cmp	r3, ip
3418a36a:	d9f3      	bls.n	3418a354 <_printf_i+0x114>
3418a36c:	2b08      	cmp	r3, #8
3418a36e:	d10b      	bne.n	3418a388 <_printf_i+0x148>
3418a370:	6823      	ldr	r3, [r4, #0]
3418a372:	07db      	lsls	r3, r3, #31
3418a374:	d508      	bpl.n	3418a388 <_printf_i+0x148>
3418a376:	6923      	ldr	r3, [r4, #16]
3418a378:	6861      	ldr	r1, [r4, #4]
3418a37a:	4299      	cmp	r1, r3
3418a37c:	bfde      	ittt	le
3418a37e:	2330      	movle	r3, #48	@ 0x30
3418a380:	f806 3c01 	strble.w	r3, [r6, #-1]
3418a384:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
3418a388:	1b92      	subs	r2, r2, r6
3418a38a:	6122      	str	r2, [r4, #16]
3418a38c:	4643      	mov	r3, r8
3418a38e:	aa03      	add	r2, sp, #12
3418a390:	4621      	mov	r1, r4
3418a392:	4638      	mov	r0, r7
3418a394:	f8cd 9000 	str.w	r9, [sp]
3418a398:	f7ff fee0 	bl	3418a15c <_printf_common>
3418a39c:	3001      	adds	r0, #1
3418a39e:	d14e      	bne.n	3418a43e <_printf_i+0x1fe>
3418a3a0:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a3a4:	b005      	add	sp, #20
3418a3a6:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418a3aa:	6823      	ldr	r3, [r4, #0]
3418a3ac:	f043 0320 	orr.w	r3, r3, #32
3418a3b0:	6023      	str	r3, [r4, #0]
3418a3b2:	2578      	movs	r5, #120	@ 0x78
3418a3b4:	4834      	ldr	r0, [pc, #208]	@ (3418a488 <_printf_i+0x248>)
3418a3b6:	6823      	ldr	r3, [r4, #0]
3418a3b8:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
3418a3bc:	f013 0f80 	tst.w	r3, #128	@ 0x80
3418a3c0:	6831      	ldr	r1, [r6, #0]
3418a3c2:	f851 5b04 	ldr.w	r5, [r1], #4
3418a3c6:	d103      	bne.n	3418a3d0 <_printf_i+0x190>
3418a3c8:	f013 0f40 	tst.w	r3, #64	@ 0x40
3418a3cc:	bf18      	it	ne
3418a3ce:	b2ad      	uxthne	r5, r5
3418a3d0:	6031      	str	r1, [r6, #0]
3418a3d2:	07d9      	lsls	r1, r3, #31
3418a3d4:	bf44      	itt	mi
3418a3d6:	f043 0320 	orrmi.w	r3, r3, #32
3418a3da:	6023      	strmi	r3, [r4, #0]
3418a3dc:	b11d      	cbz	r5, 3418a3e6 <_printf_i+0x1a6>
3418a3de:	2310      	movs	r3, #16
3418a3e0:	e7aa      	b.n	3418a338 <_printf_i+0xf8>
3418a3e2:	4828      	ldr	r0, [pc, #160]	@ (3418a484 <_printf_i+0x244>)
3418a3e4:	e7e7      	b.n	3418a3b6 <_printf_i+0x176>
3418a3e6:	6823      	ldr	r3, [r4, #0]
3418a3e8:	f023 0320 	bic.w	r3, r3, #32
3418a3ec:	6023      	str	r3, [r4, #0]
3418a3ee:	e7f6      	b.n	3418a3de <_printf_i+0x19e>
3418a3f0:	230a      	movs	r3, #10
3418a3f2:	e7a1      	b.n	3418a338 <_printf_i+0xf8>
3418a3f4:	4616      	mov	r6, r2
3418a3f6:	e7b9      	b.n	3418a36c <_printf_i+0x12c>
3418a3f8:	6833      	ldr	r3, [r6, #0]
3418a3fa:	6825      	ldr	r5, [r4, #0]
3418a3fc:	1d18      	adds	r0, r3, #4
3418a3fe:	6961      	ldr	r1, [r4, #20]
3418a400:	6030      	str	r0, [r6, #0]
3418a402:	062e      	lsls	r6, r5, #24
3418a404:	681b      	ldr	r3, [r3, #0]
3418a406:	d501      	bpl.n	3418a40c <_printf_i+0x1cc>
3418a408:	6019      	str	r1, [r3, #0]
3418a40a:	e002      	b.n	3418a412 <_printf_i+0x1d2>
3418a40c:	0668      	lsls	r0, r5, #25
3418a40e:	d5fb      	bpl.n	3418a408 <_printf_i+0x1c8>
3418a410:	8019      	strh	r1, [r3, #0]
3418a412:	2300      	movs	r3, #0
3418a414:	4616      	mov	r6, r2
3418a416:	6123      	str	r3, [r4, #16]
3418a418:	e7b8      	b.n	3418a38c <_printf_i+0x14c>
3418a41a:	6833      	ldr	r3, [r6, #0]
3418a41c:	2100      	movs	r1, #0
3418a41e:	1d1a      	adds	r2, r3, #4
3418a420:	6032      	str	r2, [r6, #0]
3418a422:	681e      	ldr	r6, [r3, #0]
3418a424:	6862      	ldr	r2, [r4, #4]
3418a426:	4630      	mov	r0, r6
3418a428:	f000 fab9 	bl	3418a99e <memchr>
3418a42c:	b108      	cbz	r0, 3418a432 <_printf_i+0x1f2>
3418a42e:	1b80      	subs	r0, r0, r6
3418a430:	6060      	str	r0, [r4, #4]
3418a432:	6863      	ldr	r3, [r4, #4]
3418a434:	6123      	str	r3, [r4, #16]
3418a436:	2300      	movs	r3, #0
3418a438:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418a43c:	e7a6      	b.n	3418a38c <_printf_i+0x14c>
3418a43e:	6923      	ldr	r3, [r4, #16]
3418a440:	4632      	mov	r2, r6
3418a442:	4641      	mov	r1, r8
3418a444:	4638      	mov	r0, r7
3418a446:	47c8      	blx	r9
3418a448:	3001      	adds	r0, #1
3418a44a:	d0a9      	beq.n	3418a3a0 <_printf_i+0x160>
3418a44c:	6823      	ldr	r3, [r4, #0]
3418a44e:	079b      	lsls	r3, r3, #30
3418a450:	d413      	bmi.n	3418a47a <_printf_i+0x23a>
3418a452:	68e0      	ldr	r0, [r4, #12]
3418a454:	9b03      	ldr	r3, [sp, #12]
3418a456:	4298      	cmp	r0, r3
3418a458:	bfb8      	it	lt
3418a45a:	4618      	movlt	r0, r3
3418a45c:	e7a2      	b.n	3418a3a4 <_printf_i+0x164>
3418a45e:	2301      	movs	r3, #1
3418a460:	4632      	mov	r2, r6
3418a462:	4641      	mov	r1, r8
3418a464:	4638      	mov	r0, r7
3418a466:	47c8      	blx	r9
3418a468:	3001      	adds	r0, #1
3418a46a:	d099      	beq.n	3418a3a0 <_printf_i+0x160>
3418a46c:	3501      	adds	r5, #1
3418a46e:	68e3      	ldr	r3, [r4, #12]
3418a470:	9903      	ldr	r1, [sp, #12]
3418a472:	1a5b      	subs	r3, r3, r1
3418a474:	42ab      	cmp	r3, r5
3418a476:	dcf2      	bgt.n	3418a45e <_printf_i+0x21e>
3418a478:	e7eb      	b.n	3418a452 <_printf_i+0x212>
3418a47a:	2500      	movs	r5, #0
3418a47c:	f104 0619 	add.w	r6, r4, #25
3418a480:	e7f5      	b.n	3418a46e <_printf_i+0x22e>
3418a482:	bf00      	nop
3418a484:	3418c6dc 	.word	0x3418c6dc
3418a488:	3418c6ed 	.word	0x3418c6ed

3418a48c <std>:
3418a48c:	2300      	movs	r3, #0
3418a48e:	b510      	push	{r4, lr}
3418a490:	4604      	mov	r4, r0
3418a492:	6083      	str	r3, [r0, #8]
3418a494:	8181      	strh	r1, [r0, #12]
3418a496:	4619      	mov	r1, r3
3418a498:	6643      	str	r3, [r0, #100]	@ 0x64
3418a49a:	81c2      	strh	r2, [r0, #14]
3418a49c:	2208      	movs	r2, #8
3418a49e:	6183      	str	r3, [r0, #24]
3418a4a0:	e9c0 3300 	strd	r3, r3, [r0]
3418a4a4:	e9c0 3304 	strd	r3, r3, [r0, #16]
3418a4a8:	305c      	adds	r0, #92	@ 0x5c
3418a4aa:	f000 f9f9 	bl	3418a8a0 <memset>
3418a4ae:	4b0d      	ldr	r3, [pc, #52]	@ (3418a4e4 <std+0x58>)
3418a4b0:	6224      	str	r4, [r4, #32]
3418a4b2:	6263      	str	r3, [r4, #36]	@ 0x24
3418a4b4:	4b0c      	ldr	r3, [pc, #48]	@ (3418a4e8 <std+0x5c>)
3418a4b6:	62a3      	str	r3, [r4, #40]	@ 0x28
3418a4b8:	4b0c      	ldr	r3, [pc, #48]	@ (3418a4ec <std+0x60>)
3418a4ba:	62e3      	str	r3, [r4, #44]	@ 0x2c
3418a4bc:	4b0c      	ldr	r3, [pc, #48]	@ (3418a4f0 <std+0x64>)
3418a4be:	6323      	str	r3, [r4, #48]	@ 0x30
3418a4c0:	4b0c      	ldr	r3, [pc, #48]	@ (3418a4f4 <std+0x68>)
3418a4c2:	429c      	cmp	r4, r3
3418a4c4:	d006      	beq.n	3418a4d4 <std+0x48>
3418a4c6:	f103 0268 	add.w	r2, r3, #104	@ 0x68
3418a4ca:	4294      	cmp	r4, r2
3418a4cc:	d002      	beq.n	3418a4d4 <std+0x48>
3418a4ce:	33d0      	adds	r3, #208	@ 0xd0
3418a4d0:	429c      	cmp	r4, r3
3418a4d2:	d105      	bne.n	3418a4e0 <std+0x54>
3418a4d4:	f104 0058 	add.w	r0, r4, #88	@ 0x58
3418a4d8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a4dc:	f000 ba5c 	b.w	3418a998 <__retarget_lock_init_recursive>
3418a4e0:	bd10      	pop	{r4, pc}
3418a4e2:	bf00      	nop
3418a4e4:	3418a6f5 	.word	0x3418a6f5
3418a4e8:	3418a717 	.word	0x3418a717
3418a4ec:	3418a74f 	.word	0x3418a74f
3418a4f0:	3418a775 	.word	0x3418a775
3418a4f4:	341cb7e8 	.word	0x341cb7e8

3418a4f8 <stdio_exit_handler>:
3418a4f8:	4a02      	ldr	r2, [pc, #8]	@ (3418a504 <stdio_exit_handler+0xc>)
3418a4fa:	4903      	ldr	r1, [pc, #12]	@ (3418a508 <stdio_exit_handler+0x10>)
3418a4fc:	4803      	ldr	r0, [pc, #12]	@ (3418a50c <stdio_exit_handler+0x14>)
3418a4fe:	f000 b86b 	b.w	3418a5d8 <_fwalk_sglue>
3418a502:	bf00      	nop
3418a504:	341c198c 	.word	0x341c198c
3418a508:	3418c219 	.word	0x3418c219
3418a50c:	341c199c 	.word	0x341c199c

3418a510 <cleanup_stdio>:
3418a510:	6841      	ldr	r1, [r0, #4]
3418a512:	4b0c      	ldr	r3, [pc, #48]	@ (3418a544 <cleanup_stdio+0x34>)
3418a514:	4299      	cmp	r1, r3
3418a516:	b510      	push	{r4, lr}
3418a518:	4604      	mov	r4, r0
3418a51a:	d001      	beq.n	3418a520 <cleanup_stdio+0x10>
3418a51c:	f001 fe7c 	bl	3418c218 <_fflush_r>
3418a520:	68a1      	ldr	r1, [r4, #8]
3418a522:	4b09      	ldr	r3, [pc, #36]	@ (3418a548 <cleanup_stdio+0x38>)
3418a524:	4299      	cmp	r1, r3
3418a526:	d002      	beq.n	3418a52e <cleanup_stdio+0x1e>
3418a528:	4620      	mov	r0, r4
3418a52a:	f001 fe75 	bl	3418c218 <_fflush_r>
3418a52e:	68e1      	ldr	r1, [r4, #12]
3418a530:	4b06      	ldr	r3, [pc, #24]	@ (3418a54c <cleanup_stdio+0x3c>)
3418a532:	4299      	cmp	r1, r3
3418a534:	d004      	beq.n	3418a540 <cleanup_stdio+0x30>
3418a536:	4620      	mov	r0, r4
3418a538:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a53c:	f001 be6c 	b.w	3418c218 <_fflush_r>
3418a540:	bd10      	pop	{r4, pc}
3418a542:	bf00      	nop
3418a544:	341cb7e8 	.word	0x341cb7e8
3418a548:	341cb850 	.word	0x341cb850
3418a54c:	341cb8b8 	.word	0x341cb8b8

3418a550 <global_stdio_init.part.0>:
3418a550:	4b0c      	ldr	r3, [pc, #48]	@ (3418a584 <global_stdio_init.part.0+0x34>)
3418a552:	2104      	movs	r1, #4
3418a554:	4a0c      	ldr	r2, [pc, #48]	@ (3418a588 <global_stdio_init.part.0+0x38>)
3418a556:	480d      	ldr	r0, [pc, #52]	@ (3418a58c <global_stdio_init.part.0+0x3c>)
3418a558:	b510      	push	{r4, lr}
3418a55a:	601a      	str	r2, [r3, #0]
3418a55c:	2200      	movs	r2, #0
3418a55e:	f7ff ff95 	bl	3418a48c <std>
3418a562:	4b0a      	ldr	r3, [pc, #40]	@ (3418a58c <global_stdio_init.part.0+0x3c>)
3418a564:	2201      	movs	r2, #1
3418a566:	2109      	movs	r1, #9
3418a568:	461c      	mov	r4, r3
3418a56a:	f103 0068 	add.w	r0, r3, #104	@ 0x68
3418a56e:	f7ff ff8d 	bl	3418a48c <std>
3418a572:	2202      	movs	r2, #2
3418a574:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
3418a578:	2112      	movs	r1, #18
3418a57a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a57e:	f7ff bf85 	b.w	3418a48c <std>
3418a582:	bf00      	nop
3418a584:	341cb920 	.word	0x341cb920
3418a588:	3418a4f9 	.word	0x3418a4f9
3418a58c:	341cb7e8 	.word	0x341cb7e8

3418a590 <__sfp_lock_acquire>:
3418a590:	4801      	ldr	r0, [pc, #4]	@ (3418a598 <__sfp_lock_acquire+0x8>)
3418a592:	f000 ba02 	b.w	3418a99a <__retarget_lock_acquire_recursive>
3418a596:	bf00      	nop
3418a598:	341cb929 	.word	0x341cb929

3418a59c <__sfp_lock_release>:
3418a59c:	4801      	ldr	r0, [pc, #4]	@ (3418a5a4 <__sfp_lock_release+0x8>)
3418a59e:	f000 b9fd 	b.w	3418a99c <__retarget_lock_release_recursive>
3418a5a2:	bf00      	nop
3418a5a4:	341cb929 	.word	0x341cb929

3418a5a8 <__sinit>:
3418a5a8:	b510      	push	{r4, lr}
3418a5aa:	4604      	mov	r4, r0
3418a5ac:	f7ff fff0 	bl	3418a590 <__sfp_lock_acquire>
3418a5b0:	6a23      	ldr	r3, [r4, #32]
3418a5b2:	b11b      	cbz	r3, 3418a5bc <__sinit+0x14>
3418a5b4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418a5b8:	f7ff bff0 	b.w	3418a59c <__sfp_lock_release>
3418a5bc:	4b04      	ldr	r3, [pc, #16]	@ (3418a5d0 <__sinit+0x28>)
3418a5be:	6223      	str	r3, [r4, #32]
3418a5c0:	4b04      	ldr	r3, [pc, #16]	@ (3418a5d4 <__sinit+0x2c>)
3418a5c2:	681b      	ldr	r3, [r3, #0]
3418a5c4:	2b00      	cmp	r3, #0
3418a5c6:	d1f5      	bne.n	3418a5b4 <__sinit+0xc>
3418a5c8:	f7ff ffc2 	bl	3418a550 <global_stdio_init.part.0>
3418a5cc:	e7f2      	b.n	3418a5b4 <__sinit+0xc>
3418a5ce:	bf00      	nop
3418a5d0:	3418a511 	.word	0x3418a511
3418a5d4:	341cb920 	.word	0x341cb920

3418a5d8 <_fwalk_sglue>:
3418a5d8:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418a5dc:	4607      	mov	r7, r0
3418a5de:	4688      	mov	r8, r1
3418a5e0:	4614      	mov	r4, r2
3418a5e2:	2600      	movs	r6, #0
3418a5e4:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
3418a5e8:	f1b9 0901 	subs.w	r9, r9, #1
3418a5ec:	d505      	bpl.n	3418a5fa <_fwalk_sglue+0x22>
3418a5ee:	6824      	ldr	r4, [r4, #0]
3418a5f0:	2c00      	cmp	r4, #0
3418a5f2:	d1f7      	bne.n	3418a5e4 <_fwalk_sglue+0xc>
3418a5f4:	4630      	mov	r0, r6
3418a5f6:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418a5fa:	89ab      	ldrh	r3, [r5, #12]
3418a5fc:	2b01      	cmp	r3, #1
3418a5fe:	d907      	bls.n	3418a610 <_fwalk_sglue+0x38>
3418a600:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
3418a604:	3301      	adds	r3, #1
3418a606:	d003      	beq.n	3418a610 <_fwalk_sglue+0x38>
3418a608:	4629      	mov	r1, r5
3418a60a:	4638      	mov	r0, r7
3418a60c:	47c0      	blx	r8
3418a60e:	4306      	orrs	r6, r0
3418a610:	3568      	adds	r5, #104	@ 0x68
3418a612:	e7e9      	b.n	3418a5e8 <_fwalk_sglue+0x10>

3418a614 <iprintf>:
3418a614:	b40f      	push	{r0, r1, r2, r3}
3418a616:	b507      	push	{r0, r1, r2, lr}
3418a618:	4906      	ldr	r1, [pc, #24]	@ (3418a634 <iprintf+0x20>)
3418a61a:	ab04      	add	r3, sp, #16
3418a61c:	6808      	ldr	r0, [r1, #0]
3418a61e:	f853 2b04 	ldr.w	r2, [r3], #4
3418a622:	6881      	ldr	r1, [r0, #8]
3418a624:	9301      	str	r3, [sp, #4]
3418a626:	f001 fc63 	bl	3418bef0 <_vfiprintf_r>
3418a62a:	b003      	add	sp, #12
3418a62c:	f85d eb04 	ldr.w	lr, [sp], #4
3418a630:	b004      	add	sp, #16
3418a632:	4770      	bx	lr
3418a634:	341c1998 	.word	0x341c1998

3418a638 <_puts_r>:
3418a638:	6a03      	ldr	r3, [r0, #32]
3418a63a:	b570      	push	{r4, r5, r6, lr}
3418a63c:	4605      	mov	r5, r0
3418a63e:	460e      	mov	r6, r1
3418a640:	6884      	ldr	r4, [r0, #8]
3418a642:	b90b      	cbnz	r3, 3418a648 <_puts_r+0x10>
3418a644:	f7ff ffb0 	bl	3418a5a8 <__sinit>
3418a648:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418a64a:	07db      	lsls	r3, r3, #31
3418a64c:	d405      	bmi.n	3418a65a <_puts_r+0x22>
3418a64e:	89a3      	ldrh	r3, [r4, #12]
3418a650:	0598      	lsls	r0, r3, #22
3418a652:	d402      	bmi.n	3418a65a <_puts_r+0x22>
3418a654:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418a656:	f000 f9a0 	bl	3418a99a <__retarget_lock_acquire_recursive>
3418a65a:	89a3      	ldrh	r3, [r4, #12]
3418a65c:	0719      	lsls	r1, r3, #28
3418a65e:	d502      	bpl.n	3418a666 <_puts_r+0x2e>
3418a660:	6923      	ldr	r3, [r4, #16]
3418a662:	2b00      	cmp	r3, #0
3418a664:	d135      	bne.n	3418a6d2 <_puts_r+0x9a>
3418a666:	4621      	mov	r1, r4
3418a668:	4628      	mov	r0, r5
3418a66a:	f000 f8c5 	bl	3418a7f8 <__swsetup_r>
3418a66e:	b380      	cbz	r0, 3418a6d2 <_puts_r+0x9a>
3418a670:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
3418a674:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418a676:	07da      	lsls	r2, r3, #31
3418a678:	d405      	bmi.n	3418a686 <_puts_r+0x4e>
3418a67a:	89a3      	ldrh	r3, [r4, #12]
3418a67c:	059b      	lsls	r3, r3, #22
3418a67e:	d402      	bmi.n	3418a686 <_puts_r+0x4e>
3418a680:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418a682:	f000 f98b 	bl	3418a99c <__retarget_lock_release_recursive>
3418a686:	4628      	mov	r0, r5
3418a688:	bd70      	pop	{r4, r5, r6, pc}
3418a68a:	2b00      	cmp	r3, #0
3418a68c:	da04      	bge.n	3418a698 <_puts_r+0x60>
3418a68e:	69a2      	ldr	r2, [r4, #24]
3418a690:	4293      	cmp	r3, r2
3418a692:	db17      	blt.n	3418a6c4 <_puts_r+0x8c>
3418a694:	290a      	cmp	r1, #10
3418a696:	d015      	beq.n	3418a6c4 <_puts_r+0x8c>
3418a698:	6823      	ldr	r3, [r4, #0]
3418a69a:	1c5a      	adds	r2, r3, #1
3418a69c:	6022      	str	r2, [r4, #0]
3418a69e:	7019      	strb	r1, [r3, #0]
3418a6a0:	68a3      	ldr	r3, [r4, #8]
3418a6a2:	f816 1f01 	ldrb.w	r1, [r6, #1]!
3418a6a6:	3b01      	subs	r3, #1
3418a6a8:	60a3      	str	r3, [r4, #8]
3418a6aa:	2900      	cmp	r1, #0
3418a6ac:	d1ed      	bne.n	3418a68a <_puts_r+0x52>
3418a6ae:	2b00      	cmp	r3, #0
3418a6b0:	da11      	bge.n	3418a6d6 <_puts_r+0x9e>
3418a6b2:	4622      	mov	r2, r4
3418a6b4:	210a      	movs	r1, #10
3418a6b6:	4628      	mov	r0, r5
3418a6b8:	f000 f860 	bl	3418a77c <__swbuf_r>
3418a6bc:	3001      	adds	r0, #1
3418a6be:	d0d7      	beq.n	3418a670 <_puts_r+0x38>
3418a6c0:	250a      	movs	r5, #10
3418a6c2:	e7d7      	b.n	3418a674 <_puts_r+0x3c>
3418a6c4:	4622      	mov	r2, r4
3418a6c6:	4628      	mov	r0, r5
3418a6c8:	f000 f858 	bl	3418a77c <__swbuf_r>
3418a6cc:	3001      	adds	r0, #1
3418a6ce:	d1e7      	bne.n	3418a6a0 <_puts_r+0x68>
3418a6d0:	e7ce      	b.n	3418a670 <_puts_r+0x38>
3418a6d2:	3e01      	subs	r6, #1
3418a6d4:	e7e4      	b.n	3418a6a0 <_puts_r+0x68>
3418a6d6:	6823      	ldr	r3, [r4, #0]
3418a6d8:	1c5a      	adds	r2, r3, #1
3418a6da:	6022      	str	r2, [r4, #0]
3418a6dc:	220a      	movs	r2, #10
3418a6de:	701a      	strb	r2, [r3, #0]
3418a6e0:	e7ee      	b.n	3418a6c0 <_puts_r+0x88>
	...

3418a6e4 <puts>:
3418a6e4:	4b02      	ldr	r3, [pc, #8]	@ (3418a6f0 <puts+0xc>)
3418a6e6:	4601      	mov	r1, r0
3418a6e8:	6818      	ldr	r0, [r3, #0]
3418a6ea:	f7ff bfa5 	b.w	3418a638 <_puts_r>
3418a6ee:	bf00      	nop
3418a6f0:	341c1998 	.word	0x341c1998

3418a6f4 <__sread>:
3418a6f4:	b510      	push	{r4, lr}
3418a6f6:	460c      	mov	r4, r1
3418a6f8:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a6fc:	f000 f8fe 	bl	3418a8fc <_read_r>
3418a700:	2800      	cmp	r0, #0
3418a702:	bfab      	itete	ge
3418a704:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
3418a706:	89a3      	ldrhlt	r3, [r4, #12]
3418a708:	181b      	addge	r3, r3, r0
3418a70a:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
3418a70e:	bfac      	ite	ge
3418a710:	6563      	strge	r3, [r4, #84]	@ 0x54
3418a712:	81a3      	strhlt	r3, [r4, #12]
3418a714:	bd10      	pop	{r4, pc}

3418a716 <__swrite>:
3418a716:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418a71a:	461f      	mov	r7, r3
3418a71c:	898b      	ldrh	r3, [r1, #12]
3418a71e:	4605      	mov	r5, r0
3418a720:	460c      	mov	r4, r1
3418a722:	05db      	lsls	r3, r3, #23
3418a724:	4616      	mov	r6, r2
3418a726:	d505      	bpl.n	3418a734 <__swrite+0x1e>
3418a728:	2302      	movs	r3, #2
3418a72a:	2200      	movs	r2, #0
3418a72c:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a730:	f000 f8d2 	bl	3418a8d8 <_lseek_r>
3418a734:	89a3      	ldrh	r3, [r4, #12]
3418a736:	4632      	mov	r2, r6
3418a738:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418a73c:	4628      	mov	r0, r5
3418a73e:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
3418a742:	81a3      	strh	r3, [r4, #12]
3418a744:	463b      	mov	r3, r7
3418a746:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
3418a74a:	f000 b8e9 	b.w	3418a920 <_write_r>

3418a74e <__sseek>:
3418a74e:	b510      	push	{r4, lr}
3418a750:	460c      	mov	r4, r1
3418a752:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a756:	f000 f8bf 	bl	3418a8d8 <_lseek_r>
3418a75a:	1c42      	adds	r2, r0, #1
3418a75c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a760:	bf15      	itete	ne
3418a762:	6560      	strne	r0, [r4, #84]	@ 0x54
3418a764:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
3418a768:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
3418a76c:	81a3      	strheq	r3, [r4, #12]
3418a76e:	bf18      	it	ne
3418a770:	81a3      	strhne	r3, [r4, #12]
3418a772:	bd10      	pop	{r4, pc}

3418a774 <__sclose>:
3418a774:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a778:	f000 b89e 	b.w	3418a8b8 <_close_r>

3418a77c <__swbuf_r>:
3418a77c:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418a77e:	460e      	mov	r6, r1
3418a780:	4614      	mov	r4, r2
3418a782:	4605      	mov	r5, r0
3418a784:	b118      	cbz	r0, 3418a78e <__swbuf_r+0x12>
3418a786:	6a03      	ldr	r3, [r0, #32]
3418a788:	b90b      	cbnz	r3, 3418a78e <__swbuf_r+0x12>
3418a78a:	f7ff ff0d 	bl	3418a5a8 <__sinit>
3418a78e:	69a3      	ldr	r3, [r4, #24]
3418a790:	60a3      	str	r3, [r4, #8]
3418a792:	89a3      	ldrh	r3, [r4, #12]
3418a794:	071a      	lsls	r2, r3, #28
3418a796:	d501      	bpl.n	3418a79c <__swbuf_r+0x20>
3418a798:	6923      	ldr	r3, [r4, #16]
3418a79a:	b943      	cbnz	r3, 3418a7ae <__swbuf_r+0x32>
3418a79c:	4621      	mov	r1, r4
3418a79e:	4628      	mov	r0, r5
3418a7a0:	f000 f82a 	bl	3418a7f8 <__swsetup_r>
3418a7a4:	b118      	cbz	r0, 3418a7ae <__swbuf_r+0x32>
3418a7a6:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
3418a7aa:	4638      	mov	r0, r7
3418a7ac:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
3418a7ae:	6823      	ldr	r3, [r4, #0]
3418a7b0:	b2f6      	uxtb	r6, r6
3418a7b2:	6922      	ldr	r2, [r4, #16]
3418a7b4:	4637      	mov	r7, r6
3418a7b6:	1a98      	subs	r0, r3, r2
3418a7b8:	6963      	ldr	r3, [r4, #20]
3418a7ba:	4283      	cmp	r3, r0
3418a7bc:	dc05      	bgt.n	3418a7ca <__swbuf_r+0x4e>
3418a7be:	4621      	mov	r1, r4
3418a7c0:	4628      	mov	r0, r5
3418a7c2:	f001 fd29 	bl	3418c218 <_fflush_r>
3418a7c6:	2800      	cmp	r0, #0
3418a7c8:	d1ed      	bne.n	3418a7a6 <__swbuf_r+0x2a>
3418a7ca:	68a3      	ldr	r3, [r4, #8]
3418a7cc:	3b01      	subs	r3, #1
3418a7ce:	60a3      	str	r3, [r4, #8]
3418a7d0:	6823      	ldr	r3, [r4, #0]
3418a7d2:	1c5a      	adds	r2, r3, #1
3418a7d4:	6022      	str	r2, [r4, #0]
3418a7d6:	701e      	strb	r6, [r3, #0]
3418a7d8:	1c43      	adds	r3, r0, #1
3418a7da:	6962      	ldr	r2, [r4, #20]
3418a7dc:	429a      	cmp	r2, r3
3418a7de:	d004      	beq.n	3418a7ea <__swbuf_r+0x6e>
3418a7e0:	89a3      	ldrh	r3, [r4, #12]
3418a7e2:	07db      	lsls	r3, r3, #31
3418a7e4:	d5e1      	bpl.n	3418a7aa <__swbuf_r+0x2e>
3418a7e6:	2e0a      	cmp	r6, #10
3418a7e8:	d1df      	bne.n	3418a7aa <__swbuf_r+0x2e>
3418a7ea:	4621      	mov	r1, r4
3418a7ec:	4628      	mov	r0, r5
3418a7ee:	f001 fd13 	bl	3418c218 <_fflush_r>
3418a7f2:	2800      	cmp	r0, #0
3418a7f4:	d0d9      	beq.n	3418a7aa <__swbuf_r+0x2e>
3418a7f6:	e7d6      	b.n	3418a7a6 <__swbuf_r+0x2a>

3418a7f8 <__swsetup_r>:
3418a7f8:	b538      	push	{r3, r4, r5, lr}
3418a7fa:	4b28      	ldr	r3, [pc, #160]	@ (3418a89c <__swsetup_r+0xa4>)
3418a7fc:	4605      	mov	r5, r0
3418a7fe:	460c      	mov	r4, r1
3418a800:	6818      	ldr	r0, [r3, #0]
3418a802:	b118      	cbz	r0, 3418a80c <__swsetup_r+0x14>
3418a804:	6a03      	ldr	r3, [r0, #32]
3418a806:	b90b      	cbnz	r3, 3418a80c <__swsetup_r+0x14>
3418a808:	f7ff fece 	bl	3418a5a8 <__sinit>
3418a80c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a810:	071a      	lsls	r2, r3, #28
3418a812:	d421      	bmi.n	3418a858 <__swsetup_r+0x60>
3418a814:	06d8      	lsls	r0, r3, #27
3418a816:	d407      	bmi.n	3418a828 <__swsetup_r+0x30>
3418a818:	2209      	movs	r2, #9
3418a81a:	602a      	str	r2, [r5, #0]
3418a81c:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418a820:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a824:	81a3      	strh	r3, [r4, #12]
3418a826:	e030      	b.n	3418a88a <__swsetup_r+0x92>
3418a828:	0759      	lsls	r1, r3, #29
3418a82a:	d512      	bpl.n	3418a852 <__swsetup_r+0x5a>
3418a82c:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418a82e:	b141      	cbz	r1, 3418a842 <__swsetup_r+0x4a>
3418a830:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418a834:	4299      	cmp	r1, r3
3418a836:	d002      	beq.n	3418a83e <__swsetup_r+0x46>
3418a838:	4628      	mov	r0, r5
3418a83a:	f000 fea3 	bl	3418b584 <_free_r>
3418a83e:	2300      	movs	r3, #0
3418a840:	6363      	str	r3, [r4, #52]	@ 0x34
3418a842:	2200      	movs	r2, #0
3418a844:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a848:	6062      	str	r2, [r4, #4]
3418a84a:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
3418a84e:	6922      	ldr	r2, [r4, #16]
3418a850:	6022      	str	r2, [r4, #0]
3418a852:	f043 0308 	orr.w	r3, r3, #8
3418a856:	81a3      	strh	r3, [r4, #12]
3418a858:	6922      	ldr	r2, [r4, #16]
3418a85a:	b93a      	cbnz	r2, 3418a86c <__swsetup_r+0x74>
3418a85c:	059a      	lsls	r2, r3, #22
3418a85e:	d501      	bpl.n	3418a864 <__swsetup_r+0x6c>
3418a860:	0618      	lsls	r0, r3, #24
3418a862:	d503      	bpl.n	3418a86c <__swsetup_r+0x74>
3418a864:	4621      	mov	r1, r4
3418a866:	4628      	mov	r0, r5
3418a868:	f001 fd22 	bl	3418c2b0 <__smakebuf_r>
3418a86c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a870:	f013 0201 	ands.w	r2, r3, #1
3418a874:	d00a      	beq.n	3418a88c <__swsetup_r+0x94>
3418a876:	2200      	movs	r2, #0
3418a878:	60a2      	str	r2, [r4, #8]
3418a87a:	6962      	ldr	r2, [r4, #20]
3418a87c:	4252      	negs	r2, r2
3418a87e:	61a2      	str	r2, [r4, #24]
3418a880:	6922      	ldr	r2, [r4, #16]
3418a882:	b942      	cbnz	r2, 3418a896 <__swsetup_r+0x9e>
3418a884:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
3418a888:	d1c8      	bne.n	3418a81c <__swsetup_r+0x24>
3418a88a:	bd38      	pop	{r3, r4, r5, pc}
3418a88c:	0799      	lsls	r1, r3, #30
3418a88e:	bf58      	it	pl
3418a890:	6962      	ldrpl	r2, [r4, #20]
3418a892:	60a2      	str	r2, [r4, #8]
3418a894:	e7f4      	b.n	3418a880 <__swsetup_r+0x88>
3418a896:	2000      	movs	r0, #0
3418a898:	e7f7      	b.n	3418a88a <__swsetup_r+0x92>
3418a89a:	bf00      	nop
3418a89c:	341c1998 	.word	0x341c1998

3418a8a0 <memset>:
3418a8a0:	4402      	add	r2, r0
3418a8a2:	4603      	mov	r3, r0
3418a8a4:	4293      	cmp	r3, r2
3418a8a6:	d100      	bne.n	3418a8aa <memset+0xa>
3418a8a8:	4770      	bx	lr
3418a8aa:	f803 1b01 	strb.w	r1, [r3], #1
3418a8ae:	e7f9      	b.n	3418a8a4 <memset+0x4>

3418a8b0 <_localeconv_r>:
3418a8b0:	4800      	ldr	r0, [pc, #0]	@ (3418a8b4 <_localeconv_r+0x4>)
3418a8b2:	4770      	bx	lr
3418a8b4:	341c1ad8 	.word	0x341c1ad8

3418a8b8 <_close_r>:
3418a8b8:	b538      	push	{r3, r4, r5, lr}
3418a8ba:	2300      	movs	r3, #0
3418a8bc:	4d05      	ldr	r5, [pc, #20]	@ (3418a8d4 <_close_r+0x1c>)
3418a8be:	4604      	mov	r4, r0
3418a8c0:	4608      	mov	r0, r1
3418a8c2:	602b      	str	r3, [r5, #0]
3418a8c4:	f7fd fed6 	bl	34188674 <_close>
3418a8c8:	1c43      	adds	r3, r0, #1
3418a8ca:	d102      	bne.n	3418a8d2 <_close_r+0x1a>
3418a8cc:	682b      	ldr	r3, [r5, #0]
3418a8ce:	b103      	cbz	r3, 3418a8d2 <_close_r+0x1a>
3418a8d0:	6023      	str	r3, [r4, #0]
3418a8d2:	bd38      	pop	{r3, r4, r5, pc}
3418a8d4:	341cb924 	.word	0x341cb924

3418a8d8 <_lseek_r>:
3418a8d8:	b538      	push	{r3, r4, r5, lr}
3418a8da:	4604      	mov	r4, r0
3418a8dc:	4d06      	ldr	r5, [pc, #24]	@ (3418a8f8 <_lseek_r+0x20>)
3418a8de:	4608      	mov	r0, r1
3418a8e0:	4611      	mov	r1, r2
3418a8e2:	2200      	movs	r2, #0
3418a8e4:	602a      	str	r2, [r5, #0]
3418a8e6:	461a      	mov	r2, r3
3418a8e8:	f7fd fed0 	bl	3418868c <_lseek>
3418a8ec:	1c43      	adds	r3, r0, #1
3418a8ee:	d102      	bne.n	3418a8f6 <_lseek_r+0x1e>
3418a8f0:	682b      	ldr	r3, [r5, #0]
3418a8f2:	b103      	cbz	r3, 3418a8f6 <_lseek_r+0x1e>
3418a8f4:	6023      	str	r3, [r4, #0]
3418a8f6:	bd38      	pop	{r3, r4, r5, pc}
3418a8f8:	341cb924 	.word	0x341cb924

3418a8fc <_read_r>:
3418a8fc:	b538      	push	{r3, r4, r5, lr}
3418a8fe:	4604      	mov	r4, r0
3418a900:	4d06      	ldr	r5, [pc, #24]	@ (3418a91c <_read_r+0x20>)
3418a902:	4608      	mov	r0, r1
3418a904:	4611      	mov	r1, r2
3418a906:	2200      	movs	r2, #0
3418a908:	602a      	str	r2, [r5, #0]
3418a90a:	461a      	mov	r2, r3
3418a90c:	f7fd fe96 	bl	3418863c <_read>
3418a910:	1c43      	adds	r3, r0, #1
3418a912:	d102      	bne.n	3418a91a <_read_r+0x1e>
3418a914:	682b      	ldr	r3, [r5, #0]
3418a916:	b103      	cbz	r3, 3418a91a <_read_r+0x1e>
3418a918:	6023      	str	r3, [r4, #0]
3418a91a:	bd38      	pop	{r3, r4, r5, pc}
3418a91c:	341cb924 	.word	0x341cb924

3418a920 <_write_r>:
3418a920:	b538      	push	{r3, r4, r5, lr}
3418a922:	4604      	mov	r4, r0
3418a924:	4d06      	ldr	r5, [pc, #24]	@ (3418a940 <_write_r+0x20>)
3418a926:	4608      	mov	r0, r1
3418a928:	4611      	mov	r1, r2
3418a92a:	2200      	movs	r2, #0
3418a92c:	602a      	str	r2, [r5, #0]
3418a92e:	461a      	mov	r2, r3
3418a930:	f7fd fe92 	bl	34188658 <_write>
3418a934:	1c43      	adds	r3, r0, #1
3418a936:	d102      	bne.n	3418a93e <_write_r+0x1e>
3418a938:	682b      	ldr	r3, [r5, #0]
3418a93a:	b103      	cbz	r3, 3418a93e <_write_r+0x1e>
3418a93c:	6023      	str	r3, [r4, #0]
3418a93e:	bd38      	pop	{r3, r4, r5, pc}
3418a940:	341cb924 	.word	0x341cb924

3418a944 <__errno>:
3418a944:	4b01      	ldr	r3, [pc, #4]	@ (3418a94c <__errno+0x8>)
3418a946:	6818      	ldr	r0, [r3, #0]
3418a948:	4770      	bx	lr
3418a94a:	bf00      	nop
3418a94c:	341c1998 	.word	0x341c1998

3418a950 <__libc_init_array>:
3418a950:	b570      	push	{r4, r5, r6, lr}
3418a952:	4b0d      	ldr	r3, [pc, #52]	@ (3418a988 <__libc_init_array+0x38>)
3418a954:	2600      	movs	r6, #0
3418a956:	4d0d      	ldr	r5, [pc, #52]	@ (3418a98c <__libc_init_array+0x3c>)
3418a958:	1b5b      	subs	r3, r3, r5
3418a95a:	109c      	asrs	r4, r3, #2
3418a95c:	42a6      	cmp	r6, r4
3418a95e:	d109      	bne.n	3418a974 <__libc_init_array+0x24>
3418a960:	4d0b      	ldr	r5, [pc, #44]	@ (3418a990 <__libc_init_array+0x40>)
3418a962:	f001 fdc1 	bl	3418c4e8 <_init>
3418a966:	4b0b      	ldr	r3, [pc, #44]	@ (3418a994 <__libc_init_array+0x44>)
3418a968:	2600      	movs	r6, #0
3418a96a:	1b5b      	subs	r3, r3, r5
3418a96c:	109c      	asrs	r4, r3, #2
3418a96e:	42a6      	cmp	r6, r4
3418a970:	d105      	bne.n	3418a97e <__libc_init_array+0x2e>
3418a972:	bd70      	pop	{r4, r5, r6, pc}
3418a974:	f855 3b04 	ldr.w	r3, [r5], #4
3418a978:	3601      	adds	r6, #1
3418a97a:	4798      	blx	r3
3418a97c:	e7ee      	b.n	3418a95c <__libc_init_array+0xc>
3418a97e:	f855 3b04 	ldr.w	r3, [r5], #4
3418a982:	3601      	adds	r6, #1
3418a984:	4798      	blx	r3
3418a986:	e7f2      	b.n	3418a96e <__libc_init_array+0x1e>
3418a988:	3418ca44 	.word	0x3418ca44
3418a98c:	3418ca44 	.word	0x3418ca44
3418a990:	3418ca44 	.word	0x3418ca44
3418a994:	3418ca48 	.word	0x3418ca48

3418a998 <__retarget_lock_init_recursive>:
3418a998:	4770      	bx	lr

3418a99a <__retarget_lock_acquire_recursive>:
3418a99a:	4770      	bx	lr

3418a99c <__retarget_lock_release_recursive>:
3418a99c:	4770      	bx	lr

3418a99e <memchr>:
3418a99e:	b2c9      	uxtb	r1, r1
3418a9a0:	4603      	mov	r3, r0
3418a9a2:	4402      	add	r2, r0
3418a9a4:	b510      	push	{r4, lr}
3418a9a6:	4293      	cmp	r3, r2
3418a9a8:	4618      	mov	r0, r3
3418a9aa:	d101      	bne.n	3418a9b0 <memchr+0x12>
3418a9ac:	2000      	movs	r0, #0
3418a9ae:	e003      	b.n	3418a9b8 <memchr+0x1a>
3418a9b0:	7804      	ldrb	r4, [r0, #0]
3418a9b2:	3301      	adds	r3, #1
3418a9b4:	428c      	cmp	r4, r1
3418a9b6:	d1f6      	bne.n	3418a9a6 <memchr+0x8>
3418a9b8:	bd10      	pop	{r4, pc}

3418a9ba <memcpy>:
3418a9ba:	440a      	add	r2, r1
3418a9bc:	1e43      	subs	r3, r0, #1
3418a9be:	4291      	cmp	r1, r2
3418a9c0:	d100      	bne.n	3418a9c4 <memcpy+0xa>
3418a9c2:	4770      	bx	lr
3418a9c4:	b510      	push	{r4, lr}
3418a9c6:	f811 4b01 	ldrb.w	r4, [r1], #1
3418a9ca:	4291      	cmp	r1, r2
3418a9cc:	f803 4f01 	strb.w	r4, [r3, #1]!
3418a9d0:	d1f9      	bne.n	3418a9c6 <memcpy+0xc>
3418a9d2:	bd10      	pop	{r4, pc}

3418a9d4 <quorem>:
3418a9d4:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418a9d8:	6903      	ldr	r3, [r0, #16]
3418a9da:	4607      	mov	r7, r0
3418a9dc:	690c      	ldr	r4, [r1, #16]
3418a9de:	42a3      	cmp	r3, r4
3418a9e0:	f2c0 8083 	blt.w	3418aaea <quorem+0x116>
3418a9e4:	3c01      	subs	r4, #1
3418a9e6:	f100 0514 	add.w	r5, r0, #20
3418a9ea:	f101 0814 	add.w	r8, r1, #20
3418a9ee:	00a3      	lsls	r3, r4, #2
3418a9f0:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418a9f4:	eb08 0984 	add.w	r9, r8, r4, lsl #2
3418a9f8:	9300      	str	r3, [sp, #0]
3418a9fa:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418a9fe:	9301      	str	r3, [sp, #4]
3418aa00:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
3418aa04:	3301      	adds	r3, #1
3418aa06:	429a      	cmp	r2, r3
3418aa08:	fbb2 f6f3 	udiv	r6, r2, r3
3418aa0c:	d331      	bcc.n	3418aa72 <quorem+0x9e>
3418aa0e:	f04f 0a00 	mov.w	sl, #0
3418aa12:	46c4      	mov	ip, r8
3418aa14:	46ae      	mov	lr, r5
3418aa16:	46d3      	mov	fp, sl
3418aa18:	f85c 3b04 	ldr.w	r3, [ip], #4
3418aa1c:	b298      	uxth	r0, r3
3418aa1e:	45e1      	cmp	r9, ip
3418aa20:	ea4f 4313 	mov.w	r3, r3, lsr #16
3418aa24:	fb06 a000 	mla	r0, r6, r0, sl
3418aa28:	ea4f 4210 	mov.w	r2, r0, lsr #16
3418aa2c:	b280      	uxth	r0, r0
3418aa2e:	fb06 2303 	mla	r3, r6, r3, r2
3418aa32:	f8de 2000 	ldr.w	r2, [lr]
3418aa36:	b292      	uxth	r2, r2
3418aa38:	ea4f 4a13 	mov.w	sl, r3, lsr #16
3418aa3c:	eba2 0200 	sub.w	r2, r2, r0
3418aa40:	b29b      	uxth	r3, r3
3418aa42:	f8de 0000 	ldr.w	r0, [lr]
3418aa46:	445a      	add	r2, fp
3418aa48:	ebc3 4322 	rsb	r3, r3, r2, asr #16
3418aa4c:	b292      	uxth	r2, r2
3418aa4e:	eb03 4310 	add.w	r3, r3, r0, lsr #16
3418aa52:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
3418aa56:	ea4f 4b23 	mov.w	fp, r3, asr #16
3418aa5a:	f84e 2b04 	str.w	r2, [lr], #4
3418aa5e:	d2db      	bcs.n	3418aa18 <quorem+0x44>
3418aa60:	9b00      	ldr	r3, [sp, #0]
3418aa62:	58eb      	ldr	r3, [r5, r3]
3418aa64:	b92b      	cbnz	r3, 3418aa72 <quorem+0x9e>
3418aa66:	9b01      	ldr	r3, [sp, #4]
3418aa68:	3b04      	subs	r3, #4
3418aa6a:	429d      	cmp	r5, r3
3418aa6c:	461a      	mov	r2, r3
3418aa6e:	d330      	bcc.n	3418aad2 <quorem+0xfe>
3418aa70:	613c      	str	r4, [r7, #16]
3418aa72:	4638      	mov	r0, r7
3418aa74:	f001 f902 	bl	3418bc7c <__mcmp>
3418aa78:	2800      	cmp	r0, #0
3418aa7a:	db26      	blt.n	3418aaca <quorem+0xf6>
3418aa7c:	4629      	mov	r1, r5
3418aa7e:	2000      	movs	r0, #0
3418aa80:	f858 2b04 	ldr.w	r2, [r8], #4
3418aa84:	f8d1 c000 	ldr.w	ip, [r1]
3418aa88:	fa1f fe82 	uxth.w	lr, r2
3418aa8c:	45c1      	cmp	r9, r8
3418aa8e:	fa1f f38c 	uxth.w	r3, ip
3418aa92:	ea4f 4212 	mov.w	r2, r2, lsr #16
3418aa96:	eba3 030e 	sub.w	r3, r3, lr
3418aa9a:	4403      	add	r3, r0
3418aa9c:	ebc2 4223 	rsb	r2, r2, r3, asr #16
3418aaa0:	b29b      	uxth	r3, r3
3418aaa2:	eb02 421c 	add.w	r2, r2, ip, lsr #16
3418aaa6:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
3418aaaa:	ea4f 4022 	mov.w	r0, r2, asr #16
3418aaae:	f841 3b04 	str.w	r3, [r1], #4
3418aab2:	d2e5      	bcs.n	3418aa80 <quorem+0xac>
3418aab4:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418aab8:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418aabc:	b922      	cbnz	r2, 3418aac8 <quorem+0xf4>
3418aabe:	3b04      	subs	r3, #4
3418aac0:	429d      	cmp	r5, r3
3418aac2:	461a      	mov	r2, r3
3418aac4:	d30b      	bcc.n	3418aade <quorem+0x10a>
3418aac6:	613c      	str	r4, [r7, #16]
3418aac8:	3601      	adds	r6, #1
3418aaca:	4630      	mov	r0, r6
3418aacc:	b003      	add	sp, #12
3418aace:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418aad2:	6812      	ldr	r2, [r2, #0]
3418aad4:	3b04      	subs	r3, #4
3418aad6:	2a00      	cmp	r2, #0
3418aad8:	d1ca      	bne.n	3418aa70 <quorem+0x9c>
3418aada:	3c01      	subs	r4, #1
3418aadc:	e7c5      	b.n	3418aa6a <quorem+0x96>
3418aade:	6812      	ldr	r2, [r2, #0]
3418aae0:	3b04      	subs	r3, #4
3418aae2:	2a00      	cmp	r2, #0
3418aae4:	d1ef      	bne.n	3418aac6 <quorem+0xf2>
3418aae6:	3c01      	subs	r4, #1
3418aae8:	e7ea      	b.n	3418aac0 <quorem+0xec>
3418aaea:	2000      	movs	r0, #0
3418aaec:	e7ee      	b.n	3418aacc <quorem+0xf8>
	...

3418aaf0 <_dtoa_r>:
3418aaf0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418aaf4:	ed2d 8b02 	vpush	{d8}
3418aaf8:	b091      	sub	sp, #68	@ 0x44
3418aafa:	4681      	mov	r9, r0
3418aafc:	9207      	str	r2, [sp, #28]
3418aafe:	69c2      	ldr	r2, [r0, #28]
3418ab00:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
3418ab02:	9105      	str	r1, [sp, #20]
3418ab04:	930d      	str	r3, [sp, #52]	@ 0x34
3418ab06:	ec55 4b10 	vmov	r4, r5, d0
3418ab0a:	ed8d 0b08 	vstr	d0, [sp, #32]
3418ab0e:	b982      	cbnz	r2, 3418ab32 <_dtoa_r+0x42>
3418ab10:	2010      	movs	r0, #16
3418ab12:	f000 fd81 	bl	3418b618 <malloc>
3418ab16:	4602      	mov	r2, r0
3418ab18:	f8c9 001c 	str.w	r0, [r9, #28]
3418ab1c:	b920      	cbnz	r0, 3418ab28 <_dtoa_r+0x38>
3418ab1e:	4b9e      	ldr	r3, [pc, #632]	@ (3418ad98 <_dtoa_r+0x2a8>)
3418ab20:	21ef      	movs	r1, #239	@ 0xef
3418ab22:	489e      	ldr	r0, [pc, #632]	@ (3418ad9c <_dtoa_r+0x2ac>)
3418ab24:	f001 fc30 	bl	3418c388 <__assert_func>
3418ab28:	2300      	movs	r3, #0
3418ab2a:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418ab2e:	6003      	str	r3, [r0, #0]
3418ab30:	60c3      	str	r3, [r0, #12]
3418ab32:	6811      	ldr	r1, [r2, #0]
3418ab34:	b159      	cbz	r1, 3418ab4e <_dtoa_r+0x5e>
3418ab36:	6852      	ldr	r2, [r2, #4]
3418ab38:	2301      	movs	r3, #1
3418ab3a:	4648      	mov	r0, r9
3418ab3c:	4093      	lsls	r3, r2
3418ab3e:	604a      	str	r2, [r1, #4]
3418ab40:	608b      	str	r3, [r1, #8]
3418ab42:	f000 fe5d 	bl	3418b800 <_Bfree>
3418ab46:	f8d9 301c 	ldr.w	r3, [r9, #28]
3418ab4a:	2200      	movs	r2, #0
3418ab4c:	601a      	str	r2, [r3, #0]
3418ab4e:	1e2f      	subs	r7, r5, #0
3418ab50:	bfb7      	itett	lt
3418ab52:	2301      	movlt	r3, #1
3418ab54:	2300      	movge	r3, #0
3418ab56:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
3418ab5a:	6033      	strlt	r3, [r6, #0]
3418ab5c:	bfa8      	it	ge
3418ab5e:	6033      	strge	r3, [r6, #0]
3418ab60:	4b8f      	ldr	r3, [pc, #572]	@ (3418ada0 <_dtoa_r+0x2b0>)
3418ab62:	bfb8      	it	lt
3418ab64:	9709      	strlt	r7, [sp, #36]	@ 0x24
3418ab66:	43bb      	bics	r3, r7
3418ab68:	d110      	bne.n	3418ab8c <_dtoa_r+0x9c>
3418ab6a:	f3c7 0713 	ubfx	r7, r7, #0, #20
3418ab6e:	f242 730f 	movw	r3, #9999	@ 0x270f
3418ab72:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418ab74:	4327      	orrs	r7, r4
3418ab76:	6013      	str	r3, [r2, #0]
3418ab78:	f000 84d3 	beq.w	3418b522 <_dtoa_r+0xa32>
3418ab7c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418ab7e:	4f89      	ldr	r7, [pc, #548]	@ (3418ada4 <_dtoa_r+0x2b4>)
3418ab80:	2b00      	cmp	r3, #0
3418ab82:	f000 84d5 	beq.w	3418b530 <_dtoa_r+0xa40>
3418ab86:	1cfb      	adds	r3, r7, #3
3418ab88:	f000 bcd0 	b.w	3418b52c <_dtoa_r+0xa3c>
3418ab8c:	ed9d 8b08 	vldr	d8, [sp, #32]
3418ab90:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418ab94:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ab98:	d10a      	bne.n	3418abb0 <_dtoa_r+0xc0>
3418ab9a:	2301      	movs	r3, #1
3418ab9c:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418ab9e:	6013      	str	r3, [r2, #0]
3418aba0:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418aba2:	b113      	cbz	r3, 3418abaa <_dtoa_r+0xba>
3418aba4:	4b80      	ldr	r3, [pc, #512]	@ (3418ada8 <_dtoa_r+0x2b8>)
3418aba6:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418aba8:	6013      	str	r3, [r2, #0]
3418abaa:	4f80      	ldr	r7, [pc, #512]	@ (3418adac <_dtoa_r+0x2bc>)
3418abac:	f000 bcc0 	b.w	3418b530 <_dtoa_r+0xa40>
3418abb0:	aa0e      	add	r2, sp, #56	@ 0x38
3418abb2:	eeb0 0b48 	vmov.f64	d0, d8
3418abb6:	a90f      	add	r1, sp, #60	@ 0x3c
3418abb8:	4648      	mov	r0, r9
3418abba:	f001 f917 	bl	3418bdec <__d2b>
3418abbe:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418abc0:	0d3b      	lsrs	r3, r7, #20
3418abc2:	9001      	str	r0, [sp, #4]
3418abc4:	d046      	beq.n	3418ac54 <_dtoa_r+0x164>
3418abc6:	ee18 1a90 	vmov	r1, s17
3418abca:	eeb0 7b48 	vmov.f64	d7, d8
3418abce:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
3418abd2:	2000      	movs	r0, #0
3418abd4:	f3c1 0113 	ubfx	r1, r1, #0, #20
3418abd8:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
3418abdc:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
3418abe0:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
3418abe4:	ee07 1a90 	vmov	s15, r1
3418abe8:	900b      	str	r0, [sp, #44]	@ 0x2c
3418abea:	ee37 7b46 	vsub.f64	d7, d7, d6
3418abee:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 3418ad80 <_dtoa_r+0x290>
3418abf2:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 3418ad88 <_dtoa_r+0x298>
3418abf6:	eea7 6b05 	vfma.f64	d6, d7, d5
3418abfa:	ee07 3a90 	vmov	s15, r3
3418abfe:	eeb8 4be7 	vcvt.f64.s32	d4, s15
3418ac02:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 3418ad90 <_dtoa_r+0x2a0>
3418ac06:	eeb0 7b46 	vmov.f64	d7, d6
3418ac0a:	eea4 7b05 	vfma.f64	d7, d4, d5
3418ac0e:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
3418ac12:	eefd 6bc7 	vcvt.s32.f64	s13, d7
3418ac16:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ac1a:	ee16 8a90 	vmov	r8, s13
3418ac1e:	d508      	bpl.n	3418ac32 <_dtoa_r+0x142>
3418ac20:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418ac24:	eeb4 6b47 	vcmp.f64	d6, d7
3418ac28:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ac2c:	bf18      	it	ne
3418ac2e:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
3418ac32:	f1b8 0f16 	cmp.w	r8, #22
3418ac36:	d82d      	bhi.n	3418ac94 <_dtoa_r+0x1a4>
3418ac38:	495d      	ldr	r1, [pc, #372]	@ (3418adb0 <_dtoa_r+0x2c0>)
3418ac3a:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
3418ac3e:	ed91 7b00 	vldr	d7, [r1]
3418ac42:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418ac46:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ac4a:	d501      	bpl.n	3418ac50 <_dtoa_r+0x160>
3418ac4c:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
3418ac50:	2100      	movs	r1, #0
3418ac52:	e020      	b.n	3418ac96 <_dtoa_r+0x1a6>
3418ac54:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418ac56:	2001      	movs	r0, #1
3418ac58:	4413      	add	r3, r2
3418ac5a:	f203 4132 	addw	r1, r3, #1074	@ 0x432
3418ac5e:	2920      	cmp	r1, #32
3418ac60:	bfc9      	itett	gt
3418ac62:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
3418ac66:	f1c1 0120 	rsble	r1, r1, #32
3418ac6a:	408f      	lslgt	r7, r1
3418ac6c:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
3418ac70:	bfd8      	it	le
3418ac72:	fa04 f101 	lslle.w	r1, r4, r1
3418ac76:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
3418ac7a:	bfc4      	itt	gt
3418ac7c:	fa24 f101 	lsrgt.w	r1, r4, r1
3418ac80:	4339      	orrgt	r1, r7
3418ac82:	ee07 1a90 	vmov	s15, r1
3418ac86:	eeb8 7b67 	vcvt.f64.u32	d7, s15
3418ac8a:	ee17 1a90 	vmov	r1, s15
3418ac8e:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
3418ac92:	e7a5      	b.n	3418abe0 <_dtoa_r+0xf0>
3418ac94:	2101      	movs	r1, #1
3418ac96:	1ad2      	subs	r2, r2, r3
3418ac98:	910c      	str	r1, [sp, #48]	@ 0x30
3418ac9a:	1e53      	subs	r3, r2, #1
3418ac9c:	9304      	str	r3, [sp, #16]
3418ac9e:	bf49      	itett	mi
3418aca0:	f1c2 0301 	rsbmi	r3, r2, #1
3418aca4:	2300      	movpl	r3, #0
3418aca6:	9302      	strmi	r3, [sp, #8]
3418aca8:	2300      	movmi	r3, #0
3418acaa:	bf54      	ite	pl
3418acac:	9302      	strpl	r3, [sp, #8]
3418acae:	9304      	strmi	r3, [sp, #16]
3418acb0:	f1b8 0f00 	cmp.w	r8, #0
3418acb4:	db16      	blt.n	3418ace4 <_dtoa_r+0x1f4>
3418acb6:	9b04      	ldr	r3, [sp, #16]
3418acb8:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
3418acbc:	4443      	add	r3, r8
3418acbe:	9304      	str	r3, [sp, #16]
3418acc0:	2300      	movs	r3, #0
3418acc2:	9a05      	ldr	r2, [sp, #20]
3418acc4:	2a09      	cmp	r2, #9
3418acc6:	d843      	bhi.n	3418ad50 <_dtoa_r+0x260>
3418acc8:	2a05      	cmp	r2, #5
3418acca:	bfc5      	ittet	gt
3418accc:	3a04      	subgt	r2, #4
3418acce:	2400      	movgt	r4, #0
3418acd0:	2401      	movle	r4, #1
3418acd2:	9205      	strgt	r2, [sp, #20]
3418acd4:	9a05      	ldr	r2, [sp, #20]
3418acd6:	3a02      	subs	r2, #2
3418acd8:	2a03      	cmp	r2, #3
3418acda:	d844      	bhi.n	3418ad66 <_dtoa_r+0x276>
3418acdc:	e8df f002 	tbb	[pc, r2]
3418ace0:	0b173634 	.word	0x0b173634
3418ace4:	9b02      	ldr	r3, [sp, #8]
3418ace6:	2200      	movs	r2, #0
3418ace8:	eba3 0308 	sub.w	r3, r3, r8
3418acec:	920a      	str	r2, [sp, #40]	@ 0x28
3418acee:	9302      	str	r3, [sp, #8]
3418acf0:	f1c8 0300 	rsb	r3, r8, #0
3418acf4:	e7e5      	b.n	3418acc2 <_dtoa_r+0x1d2>
3418acf6:	2201      	movs	r2, #1
3418acf8:	9206      	str	r2, [sp, #24]
3418acfa:	9a07      	ldr	r2, [sp, #28]
3418acfc:	eb08 0b02 	add.w	fp, r8, r2
3418ad00:	f10b 0a01 	add.w	sl, fp, #1
3418ad04:	4652      	mov	r2, sl
3418ad06:	2a01      	cmp	r2, #1
3418ad08:	bfb8      	it	lt
3418ad0a:	2201      	movlt	r2, #1
3418ad0c:	e006      	b.n	3418ad1c <_dtoa_r+0x22c>
3418ad0e:	2201      	movs	r2, #1
3418ad10:	9206      	str	r2, [sp, #24]
3418ad12:	9a07      	ldr	r2, [sp, #28]
3418ad14:	2a00      	cmp	r2, #0
3418ad16:	dd29      	ble.n	3418ad6c <_dtoa_r+0x27c>
3418ad18:	4693      	mov	fp, r2
3418ad1a:	4692      	mov	sl, r2
3418ad1c:	f8d9 501c 	ldr.w	r5, [r9, #28]
3418ad20:	2100      	movs	r1, #0
3418ad22:	2004      	movs	r0, #4
3418ad24:	f100 0614 	add.w	r6, r0, #20
3418ad28:	4296      	cmp	r6, r2
3418ad2a:	d926      	bls.n	3418ad7a <_dtoa_r+0x28a>
3418ad2c:	4648      	mov	r0, r9
3418ad2e:	6069      	str	r1, [r5, #4]
3418ad30:	9303      	str	r3, [sp, #12]
3418ad32:	f000 fd27 	bl	3418b784 <_Balloc>
3418ad36:	9b03      	ldr	r3, [sp, #12]
3418ad38:	4607      	mov	r7, r0
3418ad3a:	2800      	cmp	r0, #0
3418ad3c:	d13c      	bne.n	3418adb8 <_dtoa_r+0x2c8>
3418ad3e:	4b1d      	ldr	r3, [pc, #116]	@ (3418adb4 <_dtoa_r+0x2c4>)
3418ad40:	4602      	mov	r2, r0
3418ad42:	f240 11af 	movw	r1, #431	@ 0x1af
3418ad46:	e6ec      	b.n	3418ab22 <_dtoa_r+0x32>
3418ad48:	2200      	movs	r2, #0
3418ad4a:	e7e1      	b.n	3418ad10 <_dtoa_r+0x220>
3418ad4c:	2200      	movs	r2, #0
3418ad4e:	e7d3      	b.n	3418acf8 <_dtoa_r+0x208>
3418ad50:	2401      	movs	r4, #1
3418ad52:	2200      	movs	r2, #0
3418ad54:	e9cd 2405 	strd	r2, r4, [sp, #20]
3418ad58:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
3418ad5c:	2100      	movs	r1, #0
3418ad5e:	2212      	movs	r2, #18
3418ad60:	46da      	mov	sl, fp
3418ad62:	9107      	str	r1, [sp, #28]
3418ad64:	e7da      	b.n	3418ad1c <_dtoa_r+0x22c>
3418ad66:	2201      	movs	r2, #1
3418ad68:	9206      	str	r2, [sp, #24]
3418ad6a:	e7f5      	b.n	3418ad58 <_dtoa_r+0x268>
3418ad6c:	f04f 0b01 	mov.w	fp, #1
3418ad70:	46da      	mov	sl, fp
3418ad72:	465a      	mov	r2, fp
3418ad74:	f8cd b01c 	str.w	fp, [sp, #28]
3418ad78:	e7d0      	b.n	3418ad1c <_dtoa_r+0x22c>
3418ad7a:	3101      	adds	r1, #1
3418ad7c:	0040      	lsls	r0, r0, #1
3418ad7e:	e7d1      	b.n	3418ad24 <_dtoa_r+0x234>
3418ad80:	636f4361 	.word	0x636f4361
3418ad84:	3fd287a7 	.word	0x3fd287a7
3418ad88:	8b60c8b3 	.word	0x8b60c8b3
3418ad8c:	3fc68a28 	.word	0x3fc68a28
3418ad90:	509f79fb 	.word	0x509f79fb
3418ad94:	3fd34413 	.word	0x3fd34413
3418ad98:	3418c70b 	.word	0x3418c70b
3418ad9c:	3418c722 	.word	0x3418c722
3418ada0:	7ff00000 	.word	0x7ff00000
3418ada4:	3418c707 	.word	0x3418c707
3418ada8:	3418c6db 	.word	0x3418c6db
3418adac:	3418c6da 	.word	0x3418c6da
3418adb0:	3418c870 	.word	0x3418c870
3418adb4:	3418c77a 	.word	0x3418c77a
3418adb8:	f8d9 201c 	ldr.w	r2, [r9, #28]
3418adbc:	f1ba 0f0e 	cmp.w	sl, #14
3418adc0:	6010      	str	r0, [r2, #0]
3418adc2:	d860      	bhi.n	3418ae86 <_dtoa_r+0x396>
3418adc4:	2c00      	cmp	r4, #0
3418adc6:	d05e      	beq.n	3418ae86 <_dtoa_r+0x396>
3418adc8:	f1b8 0f00 	cmp.w	r8, #0
3418adcc:	f340 80a5 	ble.w	3418af1a <_dtoa_r+0x42a>
3418add0:	f008 010f 	and.w	r1, r8, #15
3418add4:	4abd      	ldr	r2, [pc, #756]	@ (3418b0cc <_dtoa_r+0x5dc>)
3418add6:	f418 7f80 	tst.w	r8, #256	@ 0x100
3418adda:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
3418adde:	ea4f 1128 	mov.w	r1, r8, asr #4
3418ade2:	ed92 6b00 	vldr	d6, [r2]
3418ade6:	f000 808a 	beq.w	3418aefe <_dtoa_r+0x40e>
3418adea:	4ab9      	ldr	r2, [pc, #740]	@ (3418b0d0 <_dtoa_r+0x5e0>)
3418adec:	f001 010f 	and.w	r1, r1, #15
3418adf0:	ed92 7b08 	vldr	d7, [r2, #32]
3418adf4:	2203      	movs	r2, #3
3418adf6:	ee88 5b07 	vdiv.f64	d5, d8, d7
3418adfa:	48b5      	ldr	r0, [pc, #724]	@ (3418b0d0 <_dtoa_r+0x5e0>)
3418adfc:	2900      	cmp	r1, #0
3418adfe:	f040 8082 	bne.w	3418af06 <_dtoa_r+0x416>
3418ae02:	ee85 7b06 	vdiv.f64	d7, d5, d6
3418ae06:	990c      	ldr	r1, [sp, #48]	@ 0x30
3418ae08:	2900      	cmp	r1, #0
3418ae0a:	f000 80ac 	beq.w	3418af66 <_dtoa_r+0x476>
3418ae0e:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
3418ae12:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418ae16:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ae1a:	f140 80a4 	bpl.w	3418af66 <_dtoa_r+0x476>
3418ae1e:	f1ba 0f00 	cmp.w	sl, #0
3418ae22:	f000 80a0 	beq.w	3418af66 <_dtoa_r+0x476>
3418ae26:	f1bb 0f00 	cmp.w	fp, #0
3418ae2a:	dd2c      	ble.n	3418ae86 <_dtoa_r+0x396>
3418ae2c:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
3418ae30:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
3418ae34:	3201      	adds	r2, #1
3418ae36:	465e      	mov	r6, fp
3418ae38:	9103      	str	r1, [sp, #12]
3418ae3a:	ee27 7b06 	vmul.f64	d7, d7, d6
3418ae3e:	ee06 2a90 	vmov	s13, r2
3418ae42:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
3418ae46:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418ae4a:	eea6 5b07 	vfma.f64	d5, d6, d7
3418ae4e:	ee15 2a90 	vmov	r2, s11
3418ae52:	ec51 0b15 	vmov	r0, r1, d5
3418ae56:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
3418ae5a:	ec41 0b16 	vmov	d6, r0, r1
3418ae5e:	2e00      	cmp	r6, #0
3418ae60:	f040 8085 	bne.w	3418af6e <_dtoa_r+0x47e>
3418ae64:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
3418ae68:	ee37 7b45 	vsub.f64	d7, d7, d5
3418ae6c:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418ae70:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ae74:	f300 8263 	bgt.w	3418b33e <_dtoa_r+0x84e>
3418ae78:	eeb1 6b46 	vneg.f64	d6, d6
3418ae7c:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418ae80:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418ae84:	d41f      	bmi.n	3418aec6 <_dtoa_r+0x3d6>
3418ae86:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
3418ae88:	2a00      	cmp	r2, #0
3418ae8a:	f2c0 8123 	blt.w	3418b0d4 <_dtoa_r+0x5e4>
3418ae8e:	f1b8 0f0e 	cmp.w	r8, #14
3418ae92:	f300 811f 	bgt.w	3418b0d4 <_dtoa_r+0x5e4>
3418ae96:	4b8d      	ldr	r3, [pc, #564]	@ (3418b0cc <_dtoa_r+0x5dc>)
3418ae98:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
3418ae9c:	ed93 7b00 	vldr	d7, [r3]
3418aea0:	9b07      	ldr	r3, [sp, #28]
3418aea2:	2b00      	cmp	r3, #0
3418aea4:	f280 80c5 	bge.w	3418b032 <_dtoa_r+0x542>
3418aea8:	f1ba 0f00 	cmp.w	sl, #0
3418aeac:	f300 80c1 	bgt.w	3418b032 <_dtoa_r+0x542>
3418aeb0:	d109      	bne.n	3418aec6 <_dtoa_r+0x3d6>
3418aeb2:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
3418aeb6:	ee27 7b06 	vmul.f64	d7, d7, d6
3418aeba:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418aebe:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418aec2:	f200 8239 	bhi.w	3418b338 <_dtoa_r+0x848>
3418aec6:	2600      	movs	r6, #0
3418aec8:	4634      	mov	r4, r6
3418aeca:	9b07      	ldr	r3, [sp, #28]
3418aecc:	463d      	mov	r5, r7
3418aece:	43db      	mvns	r3, r3
3418aed0:	9303      	str	r3, [sp, #12]
3418aed2:	46a0      	mov	r8, r4
3418aed4:	2400      	movs	r4, #0
3418aed6:	4631      	mov	r1, r6
3418aed8:	4648      	mov	r0, r9
3418aeda:	f000 fc91 	bl	3418b800 <_Bfree>
3418aede:	f1b8 0f00 	cmp.w	r8, #0
3418aee2:	f000 80a0 	beq.w	3418b026 <_dtoa_r+0x536>
3418aee6:	b12c      	cbz	r4, 3418aef4 <_dtoa_r+0x404>
3418aee8:	4544      	cmp	r4, r8
3418aeea:	d003      	beq.n	3418aef4 <_dtoa_r+0x404>
3418aeec:	4621      	mov	r1, r4
3418aeee:	4648      	mov	r0, r9
3418aef0:	f000 fc86 	bl	3418b800 <_Bfree>
3418aef4:	4641      	mov	r1, r8
3418aef6:	4648      	mov	r0, r9
3418aef8:	f000 fc82 	bl	3418b800 <_Bfree>
3418aefc:	e093      	b.n	3418b026 <_dtoa_r+0x536>
3418aefe:	eeb0 5b48 	vmov.f64	d5, d8
3418af02:	2202      	movs	r2, #2
3418af04:	e779      	b.n	3418adfa <_dtoa_r+0x30a>
3418af06:	07ce      	lsls	r6, r1, #31
3418af08:	d504      	bpl.n	3418af14 <_dtoa_r+0x424>
3418af0a:	3201      	adds	r2, #1
3418af0c:	ed90 7b00 	vldr	d7, [r0]
3418af10:	ee26 6b07 	vmul.f64	d6, d6, d7
3418af14:	1049      	asrs	r1, r1, #1
3418af16:	3008      	adds	r0, #8
3418af18:	e770      	b.n	3418adfc <_dtoa_r+0x30c>
3418af1a:	d020      	beq.n	3418af5e <_dtoa_r+0x46e>
3418af1c:	f1c8 0100 	rsb	r1, r8, #0
3418af20:	4a6a      	ldr	r2, [pc, #424]	@ (3418b0cc <_dtoa_r+0x5dc>)
3418af22:	2400      	movs	r4, #0
3418af24:	f001 000f 	and.w	r0, r1, #15
3418af28:	1109      	asrs	r1, r1, #4
3418af2a:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
3418af2e:	4868      	ldr	r0, [pc, #416]	@ (3418b0d0 <_dtoa_r+0x5e0>)
3418af30:	ed92 7b00 	vldr	d7, [r2]
3418af34:	2202      	movs	r2, #2
3418af36:	ee28 7b07 	vmul.f64	d7, d8, d7
3418af3a:	eeb0 6b47 	vmov.f64	d6, d7
3418af3e:	b919      	cbnz	r1, 3418af48 <_dtoa_r+0x458>
3418af40:	2c00      	cmp	r4, #0
3418af42:	fe07 7b06 	vseleq.f64	d7, d7, d6
3418af46:	e75e      	b.n	3418ae06 <_dtoa_r+0x316>
3418af48:	07cd      	lsls	r5, r1, #31
3418af4a:	d505      	bpl.n	3418af58 <_dtoa_r+0x468>
3418af4c:	3201      	adds	r2, #1
3418af4e:	2401      	movs	r4, #1
3418af50:	ed90 5b00 	vldr	d5, [r0]
3418af54:	ee26 6b05 	vmul.f64	d6, d6, d5
3418af58:	1049      	asrs	r1, r1, #1
3418af5a:	3008      	adds	r0, #8
3418af5c:	e7ef      	b.n	3418af3e <_dtoa_r+0x44e>
3418af5e:	eeb0 7b48 	vmov.f64	d7, d8
3418af62:	2202      	movs	r2, #2
3418af64:	e74f      	b.n	3418ae06 <_dtoa_r+0x316>
3418af66:	4656      	mov	r6, sl
3418af68:	f8cd 800c 	str.w	r8, [sp, #12]
3418af6c:	e767      	b.n	3418ae3e <_dtoa_r+0x34e>
3418af6e:	4a57      	ldr	r2, [pc, #348]	@ (3418b0cc <_dtoa_r+0x5dc>)
3418af70:	19b9      	adds	r1, r7, r6
3418af72:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
3418af76:	ed12 4b02 	vldr	d4, [r2, #-8]
3418af7a:	9a06      	ldr	r2, [sp, #24]
3418af7c:	b34a      	cbz	r2, 3418afd2 <_dtoa_r+0x4e2>
3418af7e:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
3418af82:	463d      	mov	r5, r7
3418af84:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
3418af88:	ee83 5b04 	vdiv.f64	d5, d3, d4
3418af8c:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418af90:	ee35 6b46 	vsub.f64	d6, d5, d6
3418af94:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418af98:	eeb8 5be4 	vcvt.f64.s32	d5, s9
3418af9c:	ee14 2a90 	vmov	r2, s9
3418afa0:	3230      	adds	r2, #48	@ 0x30
3418afa2:	ee37 7b45 	vsub.f64	d7, d7, d5
3418afa6:	f805 2b01 	strb.w	r2, [r5], #1
3418afaa:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418afae:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418afb2:	d438      	bmi.n	3418b026 <_dtoa_r+0x536>
3418afb4:	ee32 5b47 	vsub.f64	d5, d2, d7
3418afb8:	eeb4 5bc6 	vcmpe.f64	d5, d6
3418afbc:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418afc0:	d46c      	bmi.n	3418b09c <_dtoa_r+0x5ac>
3418afc2:	428d      	cmp	r5, r1
3418afc4:	f43f af5f 	beq.w	3418ae86 <_dtoa_r+0x396>
3418afc8:	ee26 6b03 	vmul.f64	d6, d6, d3
3418afcc:	ee27 7b03 	vmul.f64	d7, d7, d3
3418afd0:	e7e0      	b.n	3418af94 <_dtoa_r+0x4a4>
3418afd2:	ee24 5b06 	vmul.f64	d5, d4, d6
3418afd6:	4638      	mov	r0, r7
3418afd8:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418afdc:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418afe0:	ee14 2a90 	vmov	r2, s9
3418afe4:	eeb8 6be4 	vcvt.f64.s32	d6, s9
3418afe8:	3230      	adds	r2, #48	@ 0x30
3418afea:	ee37 7b46 	vsub.f64	d7, d7, d6
3418afee:	f800 2b01 	strb.w	r2, [r0], #1
3418aff2:	4288      	cmp	r0, r1
3418aff4:	d11a      	bne.n	3418b02c <_dtoa_r+0x53c>
3418aff6:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
3418affa:	19bd      	adds	r5, r7, r6
3418affc:	ee35 4b06 	vadd.f64	d4, d5, d6
3418b000:	eeb4 7bc4 	vcmpe.f64	d7, d4
3418b004:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b008:	dc48      	bgt.n	3418b09c <_dtoa_r+0x5ac>
3418b00a:	ee36 6b45 	vsub.f64	d6, d6, d5
3418b00e:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418b012:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b016:	f57f af36 	bpl.w	3418ae86 <_dtoa_r+0x396>
3418b01a:	462b      	mov	r3, r5
3418b01c:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
3418b020:	2a30      	cmp	r2, #48	@ 0x30
3418b022:	d0fa      	beq.n	3418b01a <_dtoa_r+0x52a>
3418b024:	461d      	mov	r5, r3
3418b026:	f8dd 800c 	ldr.w	r8, [sp, #12]
3418b02a:	e025      	b.n	3418b078 <_dtoa_r+0x588>
3418b02c:	ee27 7b03 	vmul.f64	d7, d7, d3
3418b030:	e7d4      	b.n	3418afdc <_dtoa_r+0x4ec>
3418b032:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418b036:	463d      	mov	r5, r7
3418b038:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418b03c:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418b040:	ee16 3a10 	vmov	r3, s12
3418b044:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418b048:	3330      	adds	r3, #48	@ 0x30
3418b04a:	eea4 8b47 	vfms.f64	d8, d4, d7
3418b04e:	f805 3b01 	strb.w	r3, [r5], #1
3418b052:	1beb      	subs	r3, r5, r7
3418b054:	459a      	cmp	sl, r3
3418b056:	d130      	bne.n	3418b0ba <_dtoa_r+0x5ca>
3418b058:	ee38 8b08 	vadd.f64	d8, d8, d8
3418b05c:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418b060:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b064:	dc18      	bgt.n	3418b098 <_dtoa_r+0x5a8>
3418b066:	eeb4 8b47 	vcmp.f64	d8, d7
3418b06a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b06e:	d103      	bne.n	3418b078 <_dtoa_r+0x588>
3418b070:	ee16 3a10 	vmov	r3, s12
3418b074:	07db      	lsls	r3, r3, #31
3418b076:	d40f      	bmi.n	3418b098 <_dtoa_r+0x5a8>
3418b078:	9901      	ldr	r1, [sp, #4]
3418b07a:	4648      	mov	r0, r9
3418b07c:	f000 fbc0 	bl	3418b800 <_Bfree>
3418b080:	2300      	movs	r3, #0
3418b082:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418b084:	702b      	strb	r3, [r5, #0]
3418b086:	f108 0301 	add.w	r3, r8, #1
3418b08a:	6013      	str	r3, [r2, #0]
3418b08c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418b08e:	2b00      	cmp	r3, #0
3418b090:	f000 824e 	beq.w	3418b530 <_dtoa_r+0xa40>
3418b094:	601d      	str	r5, [r3, #0]
3418b096:	e24b      	b.n	3418b530 <_dtoa_r+0xa40>
3418b098:	f8cd 800c 	str.w	r8, [sp, #12]
3418b09c:	462b      	mov	r3, r5
3418b09e:	461d      	mov	r5, r3
3418b0a0:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418b0a4:	2a39      	cmp	r2, #57	@ 0x39
3418b0a6:	d105      	bne.n	3418b0b4 <_dtoa_r+0x5c4>
3418b0a8:	429f      	cmp	r7, r3
3418b0aa:	d1f8      	bne.n	3418b09e <_dtoa_r+0x5ae>
3418b0ac:	9a03      	ldr	r2, [sp, #12]
3418b0ae:	3201      	adds	r2, #1
3418b0b0:	9203      	str	r2, [sp, #12]
3418b0b2:	2230      	movs	r2, #48	@ 0x30
3418b0b4:	3201      	adds	r2, #1
3418b0b6:	701a      	strb	r2, [r3, #0]
3418b0b8:	e7b5      	b.n	3418b026 <_dtoa_r+0x536>
3418b0ba:	ee28 8b05 	vmul.f64	d8, d8, d5
3418b0be:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418b0c2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418b0c6:	d1b7      	bne.n	3418b038 <_dtoa_r+0x548>
3418b0c8:	e7d6      	b.n	3418b078 <_dtoa_r+0x588>
3418b0ca:	bf00      	nop
3418b0cc:	3418c870 	.word	0x3418c870
3418b0d0:	3418c848 	.word	0x3418c848
3418b0d4:	9906      	ldr	r1, [sp, #24]
3418b0d6:	2900      	cmp	r1, #0
3418b0d8:	f000 80ea 	beq.w	3418b2b0 <_dtoa_r+0x7c0>
3418b0dc:	9905      	ldr	r1, [sp, #20]
3418b0de:	2901      	cmp	r1, #1
3418b0e0:	f300 80cc 	bgt.w	3418b27c <_dtoa_r+0x78c>
3418b0e4:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418b0e6:	2900      	cmp	r1, #0
3418b0e8:	f000 80c4 	beq.w	3418b274 <_dtoa_r+0x784>
3418b0ec:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418b0f0:	461e      	mov	r6, r3
3418b0f2:	9d02      	ldr	r5, [sp, #8]
3418b0f4:	9303      	str	r3, [sp, #12]
3418b0f6:	2101      	movs	r1, #1
3418b0f8:	9b02      	ldr	r3, [sp, #8]
3418b0fa:	4648      	mov	r0, r9
3418b0fc:	4413      	add	r3, r2
3418b0fe:	9302      	str	r3, [sp, #8]
3418b100:	9b04      	ldr	r3, [sp, #16]
3418b102:	4413      	add	r3, r2
3418b104:	9304      	str	r3, [sp, #16]
3418b106:	f000 fc31 	bl	3418b96c <__i2b>
3418b10a:	9b03      	ldr	r3, [sp, #12]
3418b10c:	4604      	mov	r4, r0
3418b10e:	b165      	cbz	r5, 3418b12a <_dtoa_r+0x63a>
3418b110:	9a04      	ldr	r2, [sp, #16]
3418b112:	2a00      	cmp	r2, #0
3418b114:	dd09      	ble.n	3418b12a <_dtoa_r+0x63a>
3418b116:	42aa      	cmp	r2, r5
3418b118:	9902      	ldr	r1, [sp, #8]
3418b11a:	bfa8      	it	ge
3418b11c:	462a      	movge	r2, r5
3418b11e:	1a89      	subs	r1, r1, r2
3418b120:	1aad      	subs	r5, r5, r2
3418b122:	9102      	str	r1, [sp, #8]
3418b124:	9904      	ldr	r1, [sp, #16]
3418b126:	1a8a      	subs	r2, r1, r2
3418b128:	9204      	str	r2, [sp, #16]
3418b12a:	b30b      	cbz	r3, 3418b170 <_dtoa_r+0x680>
3418b12c:	9a06      	ldr	r2, [sp, #24]
3418b12e:	2a00      	cmp	r2, #0
3418b130:	f000 80c5 	beq.w	3418b2be <_dtoa_r+0x7ce>
3418b134:	2e00      	cmp	r6, #0
3418b136:	f000 80bf 	beq.w	3418b2b8 <_dtoa_r+0x7c8>
3418b13a:	4621      	mov	r1, r4
3418b13c:	4632      	mov	r2, r6
3418b13e:	4648      	mov	r0, r9
3418b140:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b142:	f000 fcd3 	bl	3418baec <__pow5mult>
3418b146:	9a01      	ldr	r2, [sp, #4]
3418b148:	4601      	mov	r1, r0
3418b14a:	4604      	mov	r4, r0
3418b14c:	4648      	mov	r0, r9
3418b14e:	f000 fc23 	bl	3418b998 <__multiply>
3418b152:	9901      	ldr	r1, [sp, #4]
3418b154:	9003      	str	r0, [sp, #12]
3418b156:	4648      	mov	r0, r9
3418b158:	f000 fb52 	bl	3418b800 <_Bfree>
3418b15c:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418b15e:	1b9b      	subs	r3, r3, r6
3418b160:	f000 80b0 	beq.w	3418b2c4 <_dtoa_r+0x7d4>
3418b164:	461a      	mov	r2, r3
3418b166:	9903      	ldr	r1, [sp, #12]
3418b168:	4648      	mov	r0, r9
3418b16a:	f000 fcbf 	bl	3418baec <__pow5mult>
3418b16e:	9001      	str	r0, [sp, #4]
3418b170:	2101      	movs	r1, #1
3418b172:	4648      	mov	r0, r9
3418b174:	f000 fbfa 	bl	3418b96c <__i2b>
3418b178:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b17a:	4606      	mov	r6, r0
3418b17c:	2b00      	cmp	r3, #0
3418b17e:	f000 81dd 	beq.w	3418b53c <_dtoa_r+0xa4c>
3418b182:	461a      	mov	r2, r3
3418b184:	4601      	mov	r1, r0
3418b186:	4648      	mov	r0, r9
3418b188:	f000 fcb0 	bl	3418baec <__pow5mult>
3418b18c:	9b05      	ldr	r3, [sp, #20]
3418b18e:	4606      	mov	r6, r0
3418b190:	2b01      	cmp	r3, #1
3418b192:	f300 80a0 	bgt.w	3418b2d6 <_dtoa_r+0x7e6>
3418b196:	9b08      	ldr	r3, [sp, #32]
3418b198:	2b00      	cmp	r3, #0
3418b19a:	f040 8096 	bne.w	3418b2ca <_dtoa_r+0x7da>
3418b19e:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b1a0:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418b1a4:	2a00      	cmp	r2, #0
3418b1a6:	f040 8092 	bne.w	3418b2ce <_dtoa_r+0x7de>
3418b1aa:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418b1ae:	0d12      	lsrs	r2, r2, #20
3418b1b0:	0512      	lsls	r2, r2, #20
3418b1b2:	2a00      	cmp	r2, #0
3418b1b4:	f000 808d 	beq.w	3418b2d2 <_dtoa_r+0x7e2>
3418b1b8:	9b02      	ldr	r3, [sp, #8]
3418b1ba:	3301      	adds	r3, #1
3418b1bc:	9302      	str	r3, [sp, #8]
3418b1be:	9b04      	ldr	r3, [sp, #16]
3418b1c0:	3301      	adds	r3, #1
3418b1c2:	9304      	str	r3, [sp, #16]
3418b1c4:	2301      	movs	r3, #1
3418b1c6:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b1c8:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b1ca:	2b00      	cmp	r3, #0
3418b1cc:	f000 81bc 	beq.w	3418b548 <_dtoa_r+0xa58>
3418b1d0:	6932      	ldr	r2, [r6, #16]
3418b1d2:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418b1d6:	6910      	ldr	r0, [r2, #16]
3418b1d8:	f000 fb7c 	bl	3418b8d4 <__hi0bits>
3418b1dc:	f1c0 0020 	rsb	r0, r0, #32
3418b1e0:	9b04      	ldr	r3, [sp, #16]
3418b1e2:	4418      	add	r0, r3
3418b1e4:	f010 001f 	ands.w	r0, r0, #31
3418b1e8:	f000 8081 	beq.w	3418b2ee <_dtoa_r+0x7fe>
3418b1ec:	f1c0 0220 	rsb	r2, r0, #32
3418b1f0:	2a04      	cmp	r2, #4
3418b1f2:	dd73      	ble.n	3418b2dc <_dtoa_r+0x7ec>
3418b1f4:	f1c0 001c 	rsb	r0, r0, #28
3418b1f8:	9b02      	ldr	r3, [sp, #8]
3418b1fa:	4403      	add	r3, r0
3418b1fc:	4405      	add	r5, r0
3418b1fe:	9302      	str	r3, [sp, #8]
3418b200:	9b04      	ldr	r3, [sp, #16]
3418b202:	4403      	add	r3, r0
3418b204:	9304      	str	r3, [sp, #16]
3418b206:	9b02      	ldr	r3, [sp, #8]
3418b208:	2b00      	cmp	r3, #0
3418b20a:	dd05      	ble.n	3418b218 <_dtoa_r+0x728>
3418b20c:	461a      	mov	r2, r3
3418b20e:	9901      	ldr	r1, [sp, #4]
3418b210:	4648      	mov	r0, r9
3418b212:	f000 fcc7 	bl	3418bba4 <__lshift>
3418b216:	9001      	str	r0, [sp, #4]
3418b218:	9b04      	ldr	r3, [sp, #16]
3418b21a:	2b00      	cmp	r3, #0
3418b21c:	dd05      	ble.n	3418b22a <_dtoa_r+0x73a>
3418b21e:	4631      	mov	r1, r6
3418b220:	461a      	mov	r2, r3
3418b222:	4648      	mov	r0, r9
3418b224:	f000 fcbe 	bl	3418bba4 <__lshift>
3418b228:	4606      	mov	r6, r0
3418b22a:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418b22c:	2b00      	cmp	r3, #0
3418b22e:	d060      	beq.n	3418b2f2 <_dtoa_r+0x802>
3418b230:	4631      	mov	r1, r6
3418b232:	9801      	ldr	r0, [sp, #4]
3418b234:	f000 fd22 	bl	3418bc7c <__mcmp>
3418b238:	2800      	cmp	r0, #0
3418b23a:	da5a      	bge.n	3418b2f2 <_dtoa_r+0x802>
3418b23c:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418b240:	220a      	movs	r2, #10
3418b242:	9901      	ldr	r1, [sp, #4]
3418b244:	4648      	mov	r0, r9
3418b246:	9303      	str	r3, [sp, #12]
3418b248:	2300      	movs	r3, #0
3418b24a:	f000 fafb 	bl	3418b844 <__multadd>
3418b24e:	9b06      	ldr	r3, [sp, #24]
3418b250:	9001      	str	r0, [sp, #4]
3418b252:	2b00      	cmp	r3, #0
3418b254:	f000 817a 	beq.w	3418b54c <_dtoa_r+0xa5c>
3418b258:	4621      	mov	r1, r4
3418b25a:	2300      	movs	r3, #0
3418b25c:	220a      	movs	r2, #10
3418b25e:	4648      	mov	r0, r9
3418b260:	f000 faf0 	bl	3418b844 <__multadd>
3418b264:	f1bb 0f00 	cmp.w	fp, #0
3418b268:	4604      	mov	r4, r0
3418b26a:	dc6e      	bgt.n	3418b34a <_dtoa_r+0x85a>
3418b26c:	9b05      	ldr	r3, [sp, #20]
3418b26e:	2b02      	cmp	r3, #2
3418b270:	dc48      	bgt.n	3418b304 <_dtoa_r+0x814>
3418b272:	e06a      	b.n	3418b34a <_dtoa_r+0x85a>
3418b274:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418b276:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418b27a:	e739      	b.n	3418b0f0 <_dtoa_r+0x600>
3418b27c:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418b280:	42b3      	cmp	r3, r6
3418b282:	db07      	blt.n	3418b294 <_dtoa_r+0x7a4>
3418b284:	f1ba 0f00 	cmp.w	sl, #0
3418b288:	eba3 0606 	sub.w	r6, r3, r6
3418b28c:	db0b      	blt.n	3418b2a6 <_dtoa_r+0x7b6>
3418b28e:	9d02      	ldr	r5, [sp, #8]
3418b290:	4652      	mov	r2, sl
3418b292:	e72f      	b.n	3418b0f4 <_dtoa_r+0x604>
3418b294:	1af2      	subs	r2, r6, r3
3418b296:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b298:	9d02      	ldr	r5, [sp, #8]
3418b29a:	4413      	add	r3, r2
3418b29c:	4652      	mov	r2, sl
3418b29e:	930a      	str	r3, [sp, #40]	@ 0x28
3418b2a0:	4633      	mov	r3, r6
3418b2a2:	2600      	movs	r6, #0
3418b2a4:	e726      	b.n	3418b0f4 <_dtoa_r+0x604>
3418b2a6:	9a02      	ldr	r2, [sp, #8]
3418b2a8:	eba2 050a 	sub.w	r5, r2, sl
3418b2ac:	2200      	movs	r2, #0
3418b2ae:	e721      	b.n	3418b0f4 <_dtoa_r+0x604>
3418b2b0:	461e      	mov	r6, r3
3418b2b2:	9d02      	ldr	r5, [sp, #8]
3418b2b4:	9c06      	ldr	r4, [sp, #24]
3418b2b6:	e72a      	b.n	3418b10e <_dtoa_r+0x61e>
3418b2b8:	9a01      	ldr	r2, [sp, #4]
3418b2ba:	9203      	str	r2, [sp, #12]
3418b2bc:	e752      	b.n	3418b164 <_dtoa_r+0x674>
3418b2be:	461a      	mov	r2, r3
3418b2c0:	9901      	ldr	r1, [sp, #4]
3418b2c2:	e751      	b.n	3418b168 <_dtoa_r+0x678>
3418b2c4:	9b03      	ldr	r3, [sp, #12]
3418b2c6:	9301      	str	r3, [sp, #4]
3418b2c8:	e752      	b.n	3418b170 <_dtoa_r+0x680>
3418b2ca:	2300      	movs	r3, #0
3418b2cc:	e77b      	b.n	3418b1c6 <_dtoa_r+0x6d6>
3418b2ce:	9b08      	ldr	r3, [sp, #32]
3418b2d0:	e779      	b.n	3418b1c6 <_dtoa_r+0x6d6>
3418b2d2:	920b      	str	r2, [sp, #44]	@ 0x2c
3418b2d4:	e778      	b.n	3418b1c8 <_dtoa_r+0x6d8>
3418b2d6:	2300      	movs	r3, #0
3418b2d8:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b2da:	e779      	b.n	3418b1d0 <_dtoa_r+0x6e0>
3418b2dc:	d093      	beq.n	3418b206 <_dtoa_r+0x716>
3418b2de:	321c      	adds	r2, #28
3418b2e0:	9b02      	ldr	r3, [sp, #8]
3418b2e2:	4413      	add	r3, r2
3418b2e4:	4415      	add	r5, r2
3418b2e6:	9302      	str	r3, [sp, #8]
3418b2e8:	9b04      	ldr	r3, [sp, #16]
3418b2ea:	4413      	add	r3, r2
3418b2ec:	e78a      	b.n	3418b204 <_dtoa_r+0x714>
3418b2ee:	4602      	mov	r2, r0
3418b2f0:	e7f5      	b.n	3418b2de <_dtoa_r+0x7ee>
3418b2f2:	f1ba 0f00 	cmp.w	sl, #0
3418b2f6:	46d3      	mov	fp, sl
3418b2f8:	f8cd 800c 	str.w	r8, [sp, #12]
3418b2fc:	dc21      	bgt.n	3418b342 <_dtoa_r+0x852>
3418b2fe:	9b05      	ldr	r3, [sp, #20]
3418b300:	2b02      	cmp	r3, #2
3418b302:	dd1e      	ble.n	3418b342 <_dtoa_r+0x852>
3418b304:	f1bb 0f00 	cmp.w	fp, #0
3418b308:	f47f addf 	bne.w	3418aeca <_dtoa_r+0x3da>
3418b30c:	4631      	mov	r1, r6
3418b30e:	465b      	mov	r3, fp
3418b310:	2205      	movs	r2, #5
3418b312:	4648      	mov	r0, r9
3418b314:	f000 fa96 	bl	3418b844 <__multadd>
3418b318:	4601      	mov	r1, r0
3418b31a:	4606      	mov	r6, r0
3418b31c:	9801      	ldr	r0, [sp, #4]
3418b31e:	f000 fcad 	bl	3418bc7c <__mcmp>
3418b322:	2800      	cmp	r0, #0
3418b324:	f77f add1 	ble.w	3418aeca <_dtoa_r+0x3da>
3418b328:	2331      	movs	r3, #49	@ 0x31
3418b32a:	463d      	mov	r5, r7
3418b32c:	f805 3b01 	strb.w	r3, [r5], #1
3418b330:	9b03      	ldr	r3, [sp, #12]
3418b332:	3301      	adds	r3, #1
3418b334:	9303      	str	r3, [sp, #12]
3418b336:	e5cc      	b.n	3418aed2 <_dtoa_r+0x3e2>
3418b338:	4656      	mov	r6, sl
3418b33a:	f8cd 800c 	str.w	r8, [sp, #12]
3418b33e:	4634      	mov	r4, r6
3418b340:	e7f2      	b.n	3418b328 <_dtoa_r+0x838>
3418b342:	9b06      	ldr	r3, [sp, #24]
3418b344:	2b00      	cmp	r3, #0
3418b346:	f000 8105 	beq.w	3418b554 <_dtoa_r+0xa64>
3418b34a:	2d00      	cmp	r5, #0
3418b34c:	dd05      	ble.n	3418b35a <_dtoa_r+0x86a>
3418b34e:	4621      	mov	r1, r4
3418b350:	462a      	mov	r2, r5
3418b352:	4648      	mov	r0, r9
3418b354:	f000 fc26 	bl	3418bba4 <__lshift>
3418b358:	4604      	mov	r4, r0
3418b35a:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418b35c:	2b00      	cmp	r3, #0
3418b35e:	d057      	beq.n	3418b410 <_dtoa_r+0x920>
3418b360:	6861      	ldr	r1, [r4, #4]
3418b362:	4648      	mov	r0, r9
3418b364:	f000 fa0e 	bl	3418b784 <_Balloc>
3418b368:	4605      	mov	r5, r0
3418b36a:	b928      	cbnz	r0, 3418b378 <_dtoa_r+0x888>
3418b36c:	4b83      	ldr	r3, [pc, #524]	@ (3418b57c <_dtoa_r+0xa8c>)
3418b36e:	4602      	mov	r2, r0
3418b370:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418b374:	f7ff bbd5 	b.w	3418ab22 <_dtoa_r+0x32>
3418b378:	6922      	ldr	r2, [r4, #16]
3418b37a:	f104 010c 	add.w	r1, r4, #12
3418b37e:	300c      	adds	r0, #12
3418b380:	3202      	adds	r2, #2
3418b382:	0092      	lsls	r2, r2, #2
3418b384:	f7ff fb19 	bl	3418a9ba <memcpy>
3418b388:	2201      	movs	r2, #1
3418b38a:	4629      	mov	r1, r5
3418b38c:	4648      	mov	r0, r9
3418b38e:	f000 fc09 	bl	3418bba4 <__lshift>
3418b392:	4680      	mov	r8, r0
3418b394:	1c7b      	adds	r3, r7, #1
3418b396:	9302      	str	r3, [sp, #8]
3418b398:	eb07 030b 	add.w	r3, r7, fp
3418b39c:	930a      	str	r3, [sp, #40]	@ 0x28
3418b39e:	9b08      	ldr	r3, [sp, #32]
3418b3a0:	f003 0301 	and.w	r3, r3, #1
3418b3a4:	9307      	str	r3, [sp, #28]
3418b3a6:	9b02      	ldr	r3, [sp, #8]
3418b3a8:	4631      	mov	r1, r6
3418b3aa:	9801      	ldr	r0, [sp, #4]
3418b3ac:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418b3b0:	f7ff fb10 	bl	3418a9d4 <quorem>
3418b3b4:	4621      	mov	r1, r4
3418b3b6:	9004      	str	r0, [sp, #16]
3418b3b8:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418b3bc:	9801      	ldr	r0, [sp, #4]
3418b3be:	f000 fc5d 	bl	3418bc7c <__mcmp>
3418b3c2:	4642      	mov	r2, r8
3418b3c4:	9006      	str	r0, [sp, #24]
3418b3c6:	4631      	mov	r1, r6
3418b3c8:	4648      	mov	r0, r9
3418b3ca:	f000 fc73 	bl	3418bcb4 <__mdiff>
3418b3ce:	68c2      	ldr	r2, [r0, #12]
3418b3d0:	4605      	mov	r5, r0
3418b3d2:	b9fa      	cbnz	r2, 3418b414 <_dtoa_r+0x924>
3418b3d4:	4601      	mov	r1, r0
3418b3d6:	9801      	ldr	r0, [sp, #4]
3418b3d8:	f000 fc50 	bl	3418bc7c <__mcmp>
3418b3dc:	4602      	mov	r2, r0
3418b3de:	4629      	mov	r1, r5
3418b3e0:	4648      	mov	r0, r9
3418b3e2:	9208      	str	r2, [sp, #32]
3418b3e4:	f000 fa0c 	bl	3418b800 <_Bfree>
3418b3e8:	9b05      	ldr	r3, [sp, #20]
3418b3ea:	9a08      	ldr	r2, [sp, #32]
3418b3ec:	9d02      	ldr	r5, [sp, #8]
3418b3ee:	ea42 0103 	orr.w	r1, r2, r3
3418b3f2:	9b07      	ldr	r3, [sp, #28]
3418b3f4:	4319      	orrs	r1, r3
3418b3f6:	d10f      	bne.n	3418b418 <_dtoa_r+0x928>
3418b3f8:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418b3fc:	d028      	beq.n	3418b450 <_dtoa_r+0x960>
3418b3fe:	9b06      	ldr	r3, [sp, #24]
3418b400:	2b00      	cmp	r3, #0
3418b402:	dd02      	ble.n	3418b40a <_dtoa_r+0x91a>
3418b404:	9b04      	ldr	r3, [sp, #16]
3418b406:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418b40a:	f88b a000 	strb.w	sl, [fp]
3418b40e:	e562      	b.n	3418aed6 <_dtoa_r+0x3e6>
3418b410:	46a0      	mov	r8, r4
3418b412:	e7bf      	b.n	3418b394 <_dtoa_r+0x8a4>
3418b414:	2201      	movs	r2, #1
3418b416:	e7e2      	b.n	3418b3de <_dtoa_r+0x8ee>
3418b418:	9b06      	ldr	r3, [sp, #24]
3418b41a:	2b00      	cmp	r3, #0
3418b41c:	db04      	blt.n	3418b428 <_dtoa_r+0x938>
3418b41e:	9905      	ldr	r1, [sp, #20]
3418b420:	430b      	orrs	r3, r1
3418b422:	9907      	ldr	r1, [sp, #28]
3418b424:	430b      	orrs	r3, r1
3418b426:	d120      	bne.n	3418b46a <_dtoa_r+0x97a>
3418b428:	2a00      	cmp	r2, #0
3418b42a:	ddee      	ble.n	3418b40a <_dtoa_r+0x91a>
3418b42c:	2201      	movs	r2, #1
3418b42e:	9901      	ldr	r1, [sp, #4]
3418b430:	4648      	mov	r0, r9
3418b432:	f000 fbb7 	bl	3418bba4 <__lshift>
3418b436:	4631      	mov	r1, r6
3418b438:	9001      	str	r0, [sp, #4]
3418b43a:	f000 fc1f 	bl	3418bc7c <__mcmp>
3418b43e:	2800      	cmp	r0, #0
3418b440:	dc03      	bgt.n	3418b44a <_dtoa_r+0x95a>
3418b442:	d1e2      	bne.n	3418b40a <_dtoa_r+0x91a>
3418b444:	f01a 0f01 	tst.w	sl, #1
3418b448:	d0df      	beq.n	3418b40a <_dtoa_r+0x91a>
3418b44a:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418b44e:	d1d9      	bne.n	3418b404 <_dtoa_r+0x914>
3418b450:	2339      	movs	r3, #57	@ 0x39
3418b452:	f88b 3000 	strb.w	r3, [fp]
3418b456:	462b      	mov	r3, r5
3418b458:	461d      	mov	r5, r3
3418b45a:	3b01      	subs	r3, #1
3418b45c:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418b460:	2a39      	cmp	r2, #57	@ 0x39
3418b462:	d056      	beq.n	3418b512 <_dtoa_r+0xa22>
3418b464:	3201      	adds	r2, #1
3418b466:	701a      	strb	r2, [r3, #0]
3418b468:	e535      	b.n	3418aed6 <_dtoa_r+0x3e6>
3418b46a:	2a00      	cmp	r2, #0
3418b46c:	dd07      	ble.n	3418b47e <_dtoa_r+0x98e>
3418b46e:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418b472:	d0ed      	beq.n	3418b450 <_dtoa_r+0x960>
3418b474:	f10a 0301 	add.w	r3, sl, #1
3418b478:	f88b 3000 	strb.w	r3, [fp]
3418b47c:	e52b      	b.n	3418aed6 <_dtoa_r+0x3e6>
3418b47e:	9b02      	ldr	r3, [sp, #8]
3418b480:	9a02      	ldr	r2, [sp, #8]
3418b482:	f803 ac01 	strb.w	sl, [r3, #-1]
3418b486:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b488:	4293      	cmp	r3, r2
3418b48a:	d02c      	beq.n	3418b4e6 <_dtoa_r+0x9f6>
3418b48c:	2300      	movs	r3, #0
3418b48e:	220a      	movs	r2, #10
3418b490:	9901      	ldr	r1, [sp, #4]
3418b492:	4648      	mov	r0, r9
3418b494:	f000 f9d6 	bl	3418b844 <__multadd>
3418b498:	4544      	cmp	r4, r8
3418b49a:	9001      	str	r0, [sp, #4]
3418b49c:	f04f 0300 	mov.w	r3, #0
3418b4a0:	f04f 020a 	mov.w	r2, #10
3418b4a4:	4621      	mov	r1, r4
3418b4a6:	4648      	mov	r0, r9
3418b4a8:	d107      	bne.n	3418b4ba <_dtoa_r+0x9ca>
3418b4aa:	f000 f9cb 	bl	3418b844 <__multadd>
3418b4ae:	4604      	mov	r4, r0
3418b4b0:	4680      	mov	r8, r0
3418b4b2:	9b02      	ldr	r3, [sp, #8]
3418b4b4:	3301      	adds	r3, #1
3418b4b6:	9302      	str	r3, [sp, #8]
3418b4b8:	e775      	b.n	3418b3a6 <_dtoa_r+0x8b6>
3418b4ba:	f000 f9c3 	bl	3418b844 <__multadd>
3418b4be:	4641      	mov	r1, r8
3418b4c0:	4604      	mov	r4, r0
3418b4c2:	2300      	movs	r3, #0
3418b4c4:	220a      	movs	r2, #10
3418b4c6:	4648      	mov	r0, r9
3418b4c8:	f000 f9bc 	bl	3418b844 <__multadd>
3418b4cc:	4680      	mov	r8, r0
3418b4ce:	e7f0      	b.n	3418b4b2 <_dtoa_r+0x9c2>
3418b4d0:	f1bb 0f00 	cmp.w	fp, #0
3418b4d4:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418b4d8:	f107 0201 	add.w	r2, r7, #1
3418b4dc:	46a0      	mov	r8, r4
3418b4de:	bfd8      	it	le
3418b4e0:	2500      	movle	r5, #0
3418b4e2:	2400      	movs	r4, #0
3418b4e4:	4415      	add	r5, r2
3418b4e6:	2201      	movs	r2, #1
3418b4e8:	9901      	ldr	r1, [sp, #4]
3418b4ea:	4648      	mov	r0, r9
3418b4ec:	f000 fb5a 	bl	3418bba4 <__lshift>
3418b4f0:	4631      	mov	r1, r6
3418b4f2:	9001      	str	r0, [sp, #4]
3418b4f4:	f000 fbc2 	bl	3418bc7c <__mcmp>
3418b4f8:	2800      	cmp	r0, #0
3418b4fa:	dcac      	bgt.n	3418b456 <_dtoa_r+0x966>
3418b4fc:	d102      	bne.n	3418b504 <_dtoa_r+0xa14>
3418b4fe:	f01a 0f01 	tst.w	sl, #1
3418b502:	d1a8      	bne.n	3418b456 <_dtoa_r+0x966>
3418b504:	462b      	mov	r3, r5
3418b506:	461d      	mov	r5, r3
3418b508:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418b50c:	2a30      	cmp	r2, #48	@ 0x30
3418b50e:	d0fa      	beq.n	3418b506 <_dtoa_r+0xa16>
3418b510:	e4e1      	b.n	3418aed6 <_dtoa_r+0x3e6>
3418b512:	429f      	cmp	r7, r3
3418b514:	d1a0      	bne.n	3418b458 <_dtoa_r+0x968>
3418b516:	9b03      	ldr	r3, [sp, #12]
3418b518:	3301      	adds	r3, #1
3418b51a:	9303      	str	r3, [sp, #12]
3418b51c:	2331      	movs	r3, #49	@ 0x31
3418b51e:	703b      	strb	r3, [r7, #0]
3418b520:	e4d9      	b.n	3418aed6 <_dtoa_r+0x3e6>
3418b522:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418b524:	4f16      	ldr	r7, [pc, #88]	@ (3418b580 <_dtoa_r+0xa90>)
3418b526:	b11b      	cbz	r3, 3418b530 <_dtoa_r+0xa40>
3418b528:	f107 0308 	add.w	r3, r7, #8
3418b52c:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418b52e:	6013      	str	r3, [r2, #0]
3418b530:	4638      	mov	r0, r7
3418b532:	b011      	add	sp, #68	@ 0x44
3418b534:	ecbd 8b02 	vpop	{d8}
3418b538:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b53c:	9b05      	ldr	r3, [sp, #20]
3418b53e:	2b01      	cmp	r3, #1
3418b540:	f77f ae29 	ble.w	3418b196 <_dtoa_r+0x6a6>
3418b544:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418b546:	930b      	str	r3, [sp, #44]	@ 0x2c
3418b548:	2001      	movs	r0, #1
3418b54a:	e649      	b.n	3418b1e0 <_dtoa_r+0x6f0>
3418b54c:	f1bb 0f00 	cmp.w	fp, #0
3418b550:	f77f aed5 	ble.w	3418b2fe <_dtoa_r+0x80e>
3418b554:	463d      	mov	r5, r7
3418b556:	4631      	mov	r1, r6
3418b558:	9801      	ldr	r0, [sp, #4]
3418b55a:	f7ff fa3b 	bl	3418a9d4 <quorem>
3418b55e:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418b562:	f805 ab01 	strb.w	sl, [r5], #1
3418b566:	1bea      	subs	r2, r5, r7
3418b568:	4593      	cmp	fp, r2
3418b56a:	ddb1      	ble.n	3418b4d0 <_dtoa_r+0x9e0>
3418b56c:	2300      	movs	r3, #0
3418b56e:	220a      	movs	r2, #10
3418b570:	9901      	ldr	r1, [sp, #4]
3418b572:	4648      	mov	r0, r9
3418b574:	f000 f966 	bl	3418b844 <__multadd>
3418b578:	9001      	str	r0, [sp, #4]
3418b57a:	e7ec      	b.n	3418b556 <_dtoa_r+0xa66>
3418b57c:	3418c77a 	.word	0x3418c77a
3418b580:	3418c6fe 	.word	0x3418c6fe

3418b584 <_free_r>:
3418b584:	b538      	push	{r3, r4, r5, lr}
3418b586:	4605      	mov	r5, r0
3418b588:	2900      	cmp	r1, #0
3418b58a:	d041      	beq.n	3418b610 <_free_r+0x8c>
3418b58c:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418b590:	1f0c      	subs	r4, r1, #4
3418b592:	2b00      	cmp	r3, #0
3418b594:	bfb8      	it	lt
3418b596:	18e4      	addlt	r4, r4, r3
3418b598:	f000 f8e8 	bl	3418b76c <__malloc_lock>
3418b59c:	4a1d      	ldr	r2, [pc, #116]	@ (3418b614 <_free_r+0x90>)
3418b59e:	6813      	ldr	r3, [r2, #0]
3418b5a0:	b933      	cbnz	r3, 3418b5b0 <_free_r+0x2c>
3418b5a2:	6063      	str	r3, [r4, #4]
3418b5a4:	6014      	str	r4, [r2, #0]
3418b5a6:	4628      	mov	r0, r5
3418b5a8:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418b5ac:	f000 b8e4 	b.w	3418b778 <__malloc_unlock>
3418b5b0:	42a3      	cmp	r3, r4
3418b5b2:	d908      	bls.n	3418b5c6 <_free_r+0x42>
3418b5b4:	6820      	ldr	r0, [r4, #0]
3418b5b6:	1821      	adds	r1, r4, r0
3418b5b8:	428b      	cmp	r3, r1
3418b5ba:	bf01      	itttt	eq
3418b5bc:	6819      	ldreq	r1, [r3, #0]
3418b5be:	685b      	ldreq	r3, [r3, #4]
3418b5c0:	1809      	addeq	r1, r1, r0
3418b5c2:	6021      	streq	r1, [r4, #0]
3418b5c4:	e7ed      	b.n	3418b5a2 <_free_r+0x1e>
3418b5c6:	461a      	mov	r2, r3
3418b5c8:	685b      	ldr	r3, [r3, #4]
3418b5ca:	b10b      	cbz	r3, 3418b5d0 <_free_r+0x4c>
3418b5cc:	42a3      	cmp	r3, r4
3418b5ce:	d9fa      	bls.n	3418b5c6 <_free_r+0x42>
3418b5d0:	6811      	ldr	r1, [r2, #0]
3418b5d2:	1850      	adds	r0, r2, r1
3418b5d4:	42a0      	cmp	r0, r4
3418b5d6:	d10b      	bne.n	3418b5f0 <_free_r+0x6c>
3418b5d8:	6820      	ldr	r0, [r4, #0]
3418b5da:	4401      	add	r1, r0
3418b5dc:	1850      	adds	r0, r2, r1
3418b5de:	6011      	str	r1, [r2, #0]
3418b5e0:	4283      	cmp	r3, r0
3418b5e2:	d1e0      	bne.n	3418b5a6 <_free_r+0x22>
3418b5e4:	6818      	ldr	r0, [r3, #0]
3418b5e6:	685b      	ldr	r3, [r3, #4]
3418b5e8:	4408      	add	r0, r1
3418b5ea:	6053      	str	r3, [r2, #4]
3418b5ec:	6010      	str	r0, [r2, #0]
3418b5ee:	e7da      	b.n	3418b5a6 <_free_r+0x22>
3418b5f0:	d902      	bls.n	3418b5f8 <_free_r+0x74>
3418b5f2:	230c      	movs	r3, #12
3418b5f4:	602b      	str	r3, [r5, #0]
3418b5f6:	e7d6      	b.n	3418b5a6 <_free_r+0x22>
3418b5f8:	6820      	ldr	r0, [r4, #0]
3418b5fa:	1821      	adds	r1, r4, r0
3418b5fc:	428b      	cmp	r3, r1
3418b5fe:	bf02      	ittt	eq
3418b600:	6819      	ldreq	r1, [r3, #0]
3418b602:	685b      	ldreq	r3, [r3, #4]
3418b604:	1809      	addeq	r1, r1, r0
3418b606:	6063      	str	r3, [r4, #4]
3418b608:	bf08      	it	eq
3418b60a:	6021      	streq	r1, [r4, #0]
3418b60c:	6054      	str	r4, [r2, #4]
3418b60e:	e7ca      	b.n	3418b5a6 <_free_r+0x22>
3418b610:	bd38      	pop	{r3, r4, r5, pc}
3418b612:	bf00      	nop
3418b614:	341cb930 	.word	0x341cb930

3418b618 <malloc>:
3418b618:	4b02      	ldr	r3, [pc, #8]	@ (3418b624 <malloc+0xc>)
3418b61a:	4601      	mov	r1, r0
3418b61c:	6818      	ldr	r0, [r3, #0]
3418b61e:	f000 b825 	b.w	3418b66c <_malloc_r>
3418b622:	bf00      	nop
3418b624:	341c1998 	.word	0x341c1998

3418b628 <sbrk_aligned>:
3418b628:	b570      	push	{r4, r5, r6, lr}
3418b62a:	4e0f      	ldr	r6, [pc, #60]	@ (3418b668 <sbrk_aligned+0x40>)
3418b62c:	460c      	mov	r4, r1
3418b62e:	4605      	mov	r5, r0
3418b630:	6831      	ldr	r1, [r6, #0]
3418b632:	b911      	cbnz	r1, 3418b63a <sbrk_aligned+0x12>
3418b634:	f000 fe98 	bl	3418c368 <_sbrk_r>
3418b638:	6030      	str	r0, [r6, #0]
3418b63a:	4621      	mov	r1, r4
3418b63c:	4628      	mov	r0, r5
3418b63e:	f000 fe93 	bl	3418c368 <_sbrk_r>
3418b642:	1c43      	adds	r3, r0, #1
3418b644:	d103      	bne.n	3418b64e <sbrk_aligned+0x26>
3418b646:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418b64a:	4620      	mov	r0, r4
3418b64c:	bd70      	pop	{r4, r5, r6, pc}
3418b64e:	1cc4      	adds	r4, r0, #3
3418b650:	f024 0403 	bic.w	r4, r4, #3
3418b654:	42a0      	cmp	r0, r4
3418b656:	d0f8      	beq.n	3418b64a <sbrk_aligned+0x22>
3418b658:	1a21      	subs	r1, r4, r0
3418b65a:	4628      	mov	r0, r5
3418b65c:	f000 fe84 	bl	3418c368 <_sbrk_r>
3418b660:	3001      	adds	r0, #1
3418b662:	d1f2      	bne.n	3418b64a <sbrk_aligned+0x22>
3418b664:	e7ef      	b.n	3418b646 <sbrk_aligned+0x1e>
3418b666:	bf00      	nop
3418b668:	341cb92c 	.word	0x341cb92c

3418b66c <_malloc_r>:
3418b66c:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418b670:	1ccd      	adds	r5, r1, #3
3418b672:	4606      	mov	r6, r0
3418b674:	f025 0503 	bic.w	r5, r5, #3
3418b678:	3508      	adds	r5, #8
3418b67a:	2d0c      	cmp	r5, #12
3418b67c:	bf38      	it	cc
3418b67e:	250c      	movcc	r5, #12
3418b680:	2d00      	cmp	r5, #0
3418b682:	db01      	blt.n	3418b688 <_malloc_r+0x1c>
3418b684:	42a9      	cmp	r1, r5
3418b686:	d904      	bls.n	3418b692 <_malloc_r+0x26>
3418b688:	230c      	movs	r3, #12
3418b68a:	6033      	str	r3, [r6, #0]
3418b68c:	2000      	movs	r0, #0
3418b68e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418b692:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418b768 <_malloc_r+0xfc>
3418b696:	f000 f869 	bl	3418b76c <__malloc_lock>
3418b69a:	f8d8 3000 	ldr.w	r3, [r8]
3418b69e:	461c      	mov	r4, r3
3418b6a0:	bb44      	cbnz	r4, 3418b6f4 <_malloc_r+0x88>
3418b6a2:	4629      	mov	r1, r5
3418b6a4:	4630      	mov	r0, r6
3418b6a6:	f7ff ffbf 	bl	3418b628 <sbrk_aligned>
3418b6aa:	1c43      	adds	r3, r0, #1
3418b6ac:	4604      	mov	r4, r0
3418b6ae:	d158      	bne.n	3418b762 <_malloc_r+0xf6>
3418b6b0:	f8d8 4000 	ldr.w	r4, [r8]
3418b6b4:	4627      	mov	r7, r4
3418b6b6:	2f00      	cmp	r7, #0
3418b6b8:	d143      	bne.n	3418b742 <_malloc_r+0xd6>
3418b6ba:	2c00      	cmp	r4, #0
3418b6bc:	d04b      	beq.n	3418b756 <_malloc_r+0xea>
3418b6be:	6823      	ldr	r3, [r4, #0]
3418b6c0:	4639      	mov	r1, r7
3418b6c2:	4630      	mov	r0, r6
3418b6c4:	eb04 0903 	add.w	r9, r4, r3
3418b6c8:	f000 fe4e 	bl	3418c368 <_sbrk_r>
3418b6cc:	4581      	cmp	r9, r0
3418b6ce:	d142      	bne.n	3418b756 <_malloc_r+0xea>
3418b6d0:	6821      	ldr	r1, [r4, #0]
3418b6d2:	4630      	mov	r0, r6
3418b6d4:	1a6d      	subs	r5, r5, r1
3418b6d6:	4629      	mov	r1, r5
3418b6d8:	f7ff ffa6 	bl	3418b628 <sbrk_aligned>
3418b6dc:	3001      	adds	r0, #1
3418b6de:	d03a      	beq.n	3418b756 <_malloc_r+0xea>
3418b6e0:	6823      	ldr	r3, [r4, #0]
3418b6e2:	442b      	add	r3, r5
3418b6e4:	6023      	str	r3, [r4, #0]
3418b6e6:	f8d8 3000 	ldr.w	r3, [r8]
3418b6ea:	685a      	ldr	r2, [r3, #4]
3418b6ec:	bb62      	cbnz	r2, 3418b748 <_malloc_r+0xdc>
3418b6ee:	f8c8 7000 	str.w	r7, [r8]
3418b6f2:	e00f      	b.n	3418b714 <_malloc_r+0xa8>
3418b6f4:	6822      	ldr	r2, [r4, #0]
3418b6f6:	1b52      	subs	r2, r2, r5
3418b6f8:	d420      	bmi.n	3418b73c <_malloc_r+0xd0>
3418b6fa:	2a0b      	cmp	r2, #11
3418b6fc:	d917      	bls.n	3418b72e <_malloc_r+0xc2>
3418b6fe:	1961      	adds	r1, r4, r5
3418b700:	42a3      	cmp	r3, r4
3418b702:	6025      	str	r5, [r4, #0]
3418b704:	bf18      	it	ne
3418b706:	6059      	strne	r1, [r3, #4]
3418b708:	6863      	ldr	r3, [r4, #4]
3418b70a:	bf08      	it	eq
3418b70c:	f8c8 1000 	streq.w	r1, [r8]
3418b710:	5162      	str	r2, [r4, r5]
3418b712:	604b      	str	r3, [r1, #4]
3418b714:	4630      	mov	r0, r6
3418b716:	f000 f82f 	bl	3418b778 <__malloc_unlock>
3418b71a:	f104 000b 	add.w	r0, r4, #11
3418b71e:	1d23      	adds	r3, r4, #4
3418b720:	f020 0007 	bic.w	r0, r0, #7
3418b724:	1ac2      	subs	r2, r0, r3
3418b726:	bf1c      	itt	ne
3418b728:	1a1b      	subne	r3, r3, r0
3418b72a:	50a3      	strne	r3, [r4, r2]
3418b72c:	e7af      	b.n	3418b68e <_malloc_r+0x22>
3418b72e:	6862      	ldr	r2, [r4, #4]
3418b730:	42a3      	cmp	r3, r4
3418b732:	bf0c      	ite	eq
3418b734:	f8c8 2000 	streq.w	r2, [r8]
3418b738:	605a      	strne	r2, [r3, #4]
3418b73a:	e7eb      	b.n	3418b714 <_malloc_r+0xa8>
3418b73c:	4623      	mov	r3, r4
3418b73e:	6864      	ldr	r4, [r4, #4]
3418b740:	e7ae      	b.n	3418b6a0 <_malloc_r+0x34>
3418b742:	463c      	mov	r4, r7
3418b744:	687f      	ldr	r7, [r7, #4]
3418b746:	e7b6      	b.n	3418b6b6 <_malloc_r+0x4a>
3418b748:	461a      	mov	r2, r3
3418b74a:	685b      	ldr	r3, [r3, #4]
3418b74c:	42a3      	cmp	r3, r4
3418b74e:	d1fb      	bne.n	3418b748 <_malloc_r+0xdc>
3418b750:	2300      	movs	r3, #0
3418b752:	6053      	str	r3, [r2, #4]
3418b754:	e7de      	b.n	3418b714 <_malloc_r+0xa8>
3418b756:	230c      	movs	r3, #12
3418b758:	4630      	mov	r0, r6
3418b75a:	6033      	str	r3, [r6, #0]
3418b75c:	f000 f80c 	bl	3418b778 <__malloc_unlock>
3418b760:	e794      	b.n	3418b68c <_malloc_r+0x20>
3418b762:	6005      	str	r5, [r0, #0]
3418b764:	e7d6      	b.n	3418b714 <_malloc_r+0xa8>
3418b766:	bf00      	nop
3418b768:	341cb930 	.word	0x341cb930

3418b76c <__malloc_lock>:
3418b76c:	4801      	ldr	r0, [pc, #4]	@ (3418b774 <__malloc_lock+0x8>)
3418b76e:	f7ff b914 	b.w	3418a99a <__retarget_lock_acquire_recursive>
3418b772:	bf00      	nop
3418b774:	341cb928 	.word	0x341cb928

3418b778 <__malloc_unlock>:
3418b778:	4801      	ldr	r0, [pc, #4]	@ (3418b780 <__malloc_unlock+0x8>)
3418b77a:	f7ff b90f 	b.w	3418a99c <__retarget_lock_release_recursive>
3418b77e:	bf00      	nop
3418b780:	341cb928 	.word	0x341cb928

3418b784 <_Balloc>:
3418b784:	b570      	push	{r4, r5, r6, lr}
3418b786:	69c4      	ldr	r4, [r0, #28]
3418b788:	4605      	mov	r5, r0
3418b78a:	460e      	mov	r6, r1
3418b78c:	b984      	cbnz	r4, 3418b7b0 <_Balloc+0x2c>
3418b78e:	2010      	movs	r0, #16
3418b790:	f7ff ff42 	bl	3418b618 <malloc>
3418b794:	4604      	mov	r4, r0
3418b796:	61e8      	str	r0, [r5, #28]
3418b798:	b928      	cbnz	r0, 3418b7a6 <_Balloc+0x22>
3418b79a:	4602      	mov	r2, r0
3418b79c:	4b16      	ldr	r3, [pc, #88]	@ (3418b7f8 <_Balloc+0x74>)
3418b79e:	216b      	movs	r1, #107	@ 0x6b
3418b7a0:	4816      	ldr	r0, [pc, #88]	@ (3418b7fc <_Balloc+0x78>)
3418b7a2:	f000 fdf1 	bl	3418c388 <__assert_func>
3418b7a6:	2300      	movs	r3, #0
3418b7a8:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b7ac:	6003      	str	r3, [r0, #0]
3418b7ae:	60c3      	str	r3, [r0, #12]
3418b7b0:	68e3      	ldr	r3, [r4, #12]
3418b7b2:	b953      	cbnz	r3, 3418b7ca <_Balloc+0x46>
3418b7b4:	2221      	movs	r2, #33	@ 0x21
3418b7b6:	2104      	movs	r1, #4
3418b7b8:	4628      	mov	r0, r5
3418b7ba:	f000 fe03 	bl	3418c3c4 <_calloc_r>
3418b7be:	69eb      	ldr	r3, [r5, #28]
3418b7c0:	60e0      	str	r0, [r4, #12]
3418b7c2:	68db      	ldr	r3, [r3, #12]
3418b7c4:	b90b      	cbnz	r3, 3418b7ca <_Balloc+0x46>
3418b7c6:	2000      	movs	r0, #0
3418b7c8:	bd70      	pop	{r4, r5, r6, pc}
3418b7ca:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418b7ce:	b130      	cbz	r0, 3418b7de <_Balloc+0x5a>
3418b7d0:	6802      	ldr	r2, [r0, #0]
3418b7d2:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418b7d6:	2300      	movs	r3, #0
3418b7d8:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418b7dc:	e7f4      	b.n	3418b7c8 <_Balloc+0x44>
3418b7de:	2101      	movs	r1, #1
3418b7e0:	4628      	mov	r0, r5
3418b7e2:	fa01 f406 	lsl.w	r4, r1, r6
3418b7e6:	1d62      	adds	r2, r4, #5
3418b7e8:	0092      	lsls	r2, r2, #2
3418b7ea:	f000 fdeb 	bl	3418c3c4 <_calloc_r>
3418b7ee:	2800      	cmp	r0, #0
3418b7f0:	d0e9      	beq.n	3418b7c6 <_Balloc+0x42>
3418b7f2:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418b7f6:	e7ee      	b.n	3418b7d6 <_Balloc+0x52>
3418b7f8:	3418c70b 	.word	0x3418c70b
3418b7fc:	3418c78b 	.word	0x3418c78b

3418b800 <_Bfree>:
3418b800:	b570      	push	{r4, r5, r6, lr}
3418b802:	69c6      	ldr	r6, [r0, #28]
3418b804:	4605      	mov	r5, r0
3418b806:	460c      	mov	r4, r1
3418b808:	b976      	cbnz	r6, 3418b828 <_Bfree+0x28>
3418b80a:	2010      	movs	r0, #16
3418b80c:	f7ff ff04 	bl	3418b618 <malloc>
3418b810:	4602      	mov	r2, r0
3418b812:	61e8      	str	r0, [r5, #28]
3418b814:	b920      	cbnz	r0, 3418b820 <_Bfree+0x20>
3418b816:	4b09      	ldr	r3, [pc, #36]	@ (3418b83c <_Bfree+0x3c>)
3418b818:	218f      	movs	r1, #143	@ 0x8f
3418b81a:	4809      	ldr	r0, [pc, #36]	@ (3418b840 <_Bfree+0x40>)
3418b81c:	f000 fdb4 	bl	3418c388 <__assert_func>
3418b820:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418b824:	6006      	str	r6, [r0, #0]
3418b826:	60c6      	str	r6, [r0, #12]
3418b828:	b13c      	cbz	r4, 3418b83a <_Bfree+0x3a>
3418b82a:	69eb      	ldr	r3, [r5, #28]
3418b82c:	6862      	ldr	r2, [r4, #4]
3418b82e:	68db      	ldr	r3, [r3, #12]
3418b830:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418b834:	6021      	str	r1, [r4, #0]
3418b836:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418b83a:	bd70      	pop	{r4, r5, r6, pc}
3418b83c:	3418c70b 	.word	0x3418c70b
3418b840:	3418c78b 	.word	0x3418c78b

3418b844 <__multadd>:
3418b844:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b848:	f101 0c14 	add.w	ip, r1, #20
3418b84c:	4607      	mov	r7, r0
3418b84e:	460c      	mov	r4, r1
3418b850:	461e      	mov	r6, r3
3418b852:	690d      	ldr	r5, [r1, #16]
3418b854:	2000      	movs	r0, #0
3418b856:	f8dc 3000 	ldr.w	r3, [ip]
3418b85a:	3001      	adds	r0, #1
3418b85c:	b299      	uxth	r1, r3
3418b85e:	4285      	cmp	r5, r0
3418b860:	fb02 6101 	mla	r1, r2, r1, r6
3418b864:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b868:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418b86c:	b289      	uxth	r1, r1
3418b86e:	fb02 3306 	mla	r3, r2, r6, r3
3418b872:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418b876:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b87a:	f84c 1b04 	str.w	r1, [ip], #4
3418b87e:	dcea      	bgt.n	3418b856 <__multadd+0x12>
3418b880:	b30e      	cbz	r6, 3418b8c6 <__multadd+0x82>
3418b882:	68a3      	ldr	r3, [r4, #8]
3418b884:	42ab      	cmp	r3, r5
3418b886:	dc19      	bgt.n	3418b8bc <__multadd+0x78>
3418b888:	6861      	ldr	r1, [r4, #4]
3418b88a:	4638      	mov	r0, r7
3418b88c:	3101      	adds	r1, #1
3418b88e:	f7ff ff79 	bl	3418b784 <_Balloc>
3418b892:	4680      	mov	r8, r0
3418b894:	b928      	cbnz	r0, 3418b8a2 <__multadd+0x5e>
3418b896:	4602      	mov	r2, r0
3418b898:	4b0c      	ldr	r3, [pc, #48]	@ (3418b8cc <__multadd+0x88>)
3418b89a:	21ba      	movs	r1, #186	@ 0xba
3418b89c:	480c      	ldr	r0, [pc, #48]	@ (3418b8d0 <__multadd+0x8c>)
3418b89e:	f000 fd73 	bl	3418c388 <__assert_func>
3418b8a2:	6922      	ldr	r2, [r4, #16]
3418b8a4:	f104 010c 	add.w	r1, r4, #12
3418b8a8:	300c      	adds	r0, #12
3418b8aa:	3202      	adds	r2, #2
3418b8ac:	0092      	lsls	r2, r2, #2
3418b8ae:	f7ff f884 	bl	3418a9ba <memcpy>
3418b8b2:	4621      	mov	r1, r4
3418b8b4:	4644      	mov	r4, r8
3418b8b6:	4638      	mov	r0, r7
3418b8b8:	f7ff ffa2 	bl	3418b800 <_Bfree>
3418b8bc:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418b8c0:	3501      	adds	r5, #1
3418b8c2:	615e      	str	r6, [r3, #20]
3418b8c4:	6125      	str	r5, [r4, #16]
3418b8c6:	4620      	mov	r0, r4
3418b8c8:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b8cc:	3418c77a 	.word	0x3418c77a
3418b8d0:	3418c78b 	.word	0x3418c78b

3418b8d4 <__hi0bits>:
3418b8d4:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418b8d8:	4603      	mov	r3, r0
3418b8da:	bf36      	itet	cc
3418b8dc:	0403      	lslcc	r3, r0, #16
3418b8de:	2000      	movcs	r0, #0
3418b8e0:	2010      	movcc	r0, #16
3418b8e2:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418b8e6:	bf3c      	itt	cc
3418b8e8:	021b      	lslcc	r3, r3, #8
3418b8ea:	3008      	addcc	r0, #8
3418b8ec:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418b8f0:	bf3c      	itt	cc
3418b8f2:	011b      	lslcc	r3, r3, #4
3418b8f4:	3004      	addcc	r0, #4
3418b8f6:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418b8fa:	bf3c      	itt	cc
3418b8fc:	009b      	lslcc	r3, r3, #2
3418b8fe:	3002      	addcc	r0, #2
3418b900:	2b00      	cmp	r3, #0
3418b902:	db05      	blt.n	3418b910 <__hi0bits+0x3c>
3418b904:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418b908:	f100 0001 	add.w	r0, r0, #1
3418b90c:	bf08      	it	eq
3418b90e:	2020      	moveq	r0, #32
3418b910:	4770      	bx	lr

3418b912 <__lo0bits>:
3418b912:	6803      	ldr	r3, [r0, #0]
3418b914:	4602      	mov	r2, r0
3418b916:	f013 0007 	ands.w	r0, r3, #7
3418b91a:	d00b      	beq.n	3418b934 <__lo0bits+0x22>
3418b91c:	07d9      	lsls	r1, r3, #31
3418b91e:	d421      	bmi.n	3418b964 <__lo0bits+0x52>
3418b920:	0798      	lsls	r0, r3, #30
3418b922:	bf47      	ittee	mi
3418b924:	085b      	lsrmi	r3, r3, #1
3418b926:	2001      	movmi	r0, #1
3418b928:	089b      	lsrpl	r3, r3, #2
3418b92a:	2002      	movpl	r0, #2
3418b92c:	bf4c      	ite	mi
3418b92e:	6013      	strmi	r3, [r2, #0]
3418b930:	6013      	strpl	r3, [r2, #0]
3418b932:	4770      	bx	lr
3418b934:	b299      	uxth	r1, r3
3418b936:	b909      	cbnz	r1, 3418b93c <__lo0bits+0x2a>
3418b938:	0c1b      	lsrs	r3, r3, #16
3418b93a:	2010      	movs	r0, #16
3418b93c:	b2d9      	uxtb	r1, r3
3418b93e:	b909      	cbnz	r1, 3418b944 <__lo0bits+0x32>
3418b940:	3008      	adds	r0, #8
3418b942:	0a1b      	lsrs	r3, r3, #8
3418b944:	0719      	lsls	r1, r3, #28
3418b946:	bf04      	itt	eq
3418b948:	091b      	lsreq	r3, r3, #4
3418b94a:	3004      	addeq	r0, #4
3418b94c:	0799      	lsls	r1, r3, #30
3418b94e:	bf04      	itt	eq
3418b950:	089b      	lsreq	r3, r3, #2
3418b952:	3002      	addeq	r0, #2
3418b954:	07d9      	lsls	r1, r3, #31
3418b956:	d403      	bmi.n	3418b960 <__lo0bits+0x4e>
3418b958:	085b      	lsrs	r3, r3, #1
3418b95a:	f100 0001 	add.w	r0, r0, #1
3418b95e:	d003      	beq.n	3418b968 <__lo0bits+0x56>
3418b960:	6013      	str	r3, [r2, #0]
3418b962:	4770      	bx	lr
3418b964:	2000      	movs	r0, #0
3418b966:	4770      	bx	lr
3418b968:	2020      	movs	r0, #32
3418b96a:	4770      	bx	lr

3418b96c <__i2b>:
3418b96c:	b510      	push	{r4, lr}
3418b96e:	460c      	mov	r4, r1
3418b970:	2101      	movs	r1, #1
3418b972:	f7ff ff07 	bl	3418b784 <_Balloc>
3418b976:	4602      	mov	r2, r0
3418b978:	b928      	cbnz	r0, 3418b986 <__i2b+0x1a>
3418b97a:	4b05      	ldr	r3, [pc, #20]	@ (3418b990 <__i2b+0x24>)
3418b97c:	f240 1145 	movw	r1, #325	@ 0x145
3418b980:	4804      	ldr	r0, [pc, #16]	@ (3418b994 <__i2b+0x28>)
3418b982:	f000 fd01 	bl	3418c388 <__assert_func>
3418b986:	2301      	movs	r3, #1
3418b988:	6144      	str	r4, [r0, #20]
3418b98a:	6103      	str	r3, [r0, #16]
3418b98c:	bd10      	pop	{r4, pc}
3418b98e:	bf00      	nop
3418b990:	3418c77a 	.word	0x3418c77a
3418b994:	3418c78b 	.word	0x3418c78b

3418b998 <__multiply>:
3418b998:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b99c:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418b9a0:	b085      	sub	sp, #20
3418b9a2:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418b9a6:	4688      	mov	r8, r1
3418b9a8:	4614      	mov	r4, r2
3418b9aa:	45d1      	cmp	r9, sl
3418b9ac:	db04      	blt.n	3418b9b8 <__multiply+0x20>
3418b9ae:	4653      	mov	r3, sl
3418b9b0:	460c      	mov	r4, r1
3418b9b2:	46ca      	mov	sl, r9
3418b9b4:	4690      	mov	r8, r2
3418b9b6:	4699      	mov	r9, r3
3418b9b8:	eb0a 0609 	add.w	r6, sl, r9
3418b9bc:	68a3      	ldr	r3, [r4, #8]
3418b9be:	6861      	ldr	r1, [r4, #4]
3418b9c0:	42b3      	cmp	r3, r6
3418b9c2:	bfb8      	it	lt
3418b9c4:	3101      	addlt	r1, #1
3418b9c6:	f7ff fedd 	bl	3418b784 <_Balloc>
3418b9ca:	b930      	cbnz	r0, 3418b9da <__multiply+0x42>
3418b9cc:	4602      	mov	r2, r0
3418b9ce:	4b45      	ldr	r3, [pc, #276]	@ (3418bae4 <__multiply+0x14c>)
3418b9d0:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418b9d4:	4844      	ldr	r0, [pc, #272]	@ (3418bae8 <__multiply+0x150>)
3418b9d6:	f000 fcd7 	bl	3418c388 <__assert_func>
3418b9da:	f100 0514 	add.w	r5, r0, #20
3418b9de:	2200      	movs	r2, #0
3418b9e0:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418b9e4:	462b      	mov	r3, r5
3418b9e6:	42bb      	cmp	r3, r7
3418b9e8:	d31f      	bcc.n	3418ba2a <__multiply+0x92>
3418b9ea:	f104 0c14 	add.w	ip, r4, #20
3418b9ee:	f108 0114 	add.w	r1, r8, #20
3418b9f2:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418b9f6:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418b9fa:	9202      	str	r2, [sp, #8]
3418b9fc:	1b1a      	subs	r2, r3, r4
3418b9fe:	3415      	adds	r4, #21
3418ba00:	3a15      	subs	r2, #21
3418ba02:	f022 0203 	bic.w	r2, r2, #3
3418ba06:	429c      	cmp	r4, r3
3418ba08:	bf88      	it	hi
3418ba0a:	2200      	movhi	r2, #0
3418ba0c:	9201      	str	r2, [sp, #4]
3418ba0e:	9a02      	ldr	r2, [sp, #8]
3418ba10:	9103      	str	r1, [sp, #12]
3418ba12:	428a      	cmp	r2, r1
3418ba14:	d80c      	bhi.n	3418ba30 <__multiply+0x98>
3418ba16:	2e00      	cmp	r6, #0
3418ba18:	dd03      	ble.n	3418ba22 <__multiply+0x8a>
3418ba1a:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418ba1e:	2b00      	cmp	r3, #0
3418ba20:	d05d      	beq.n	3418bade <__multiply+0x146>
3418ba22:	6106      	str	r6, [r0, #16]
3418ba24:	b005      	add	sp, #20
3418ba26:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418ba2a:	f843 2b04 	str.w	r2, [r3], #4
3418ba2e:	e7da      	b.n	3418b9e6 <__multiply+0x4e>
3418ba30:	f8b1 a000 	ldrh.w	sl, [r1]
3418ba34:	f1ba 0f00 	cmp.w	sl, #0
3418ba38:	d024      	beq.n	3418ba84 <__multiply+0xec>
3418ba3a:	46e0      	mov	r8, ip
3418ba3c:	46a9      	mov	r9, r5
3418ba3e:	f04f 0e00 	mov.w	lr, #0
3418ba42:	f858 2b04 	ldr.w	r2, [r8], #4
3418ba46:	f8d9 4000 	ldr.w	r4, [r9]
3418ba4a:	fa1f fb82 	uxth.w	fp, r2
3418ba4e:	4543      	cmp	r3, r8
3418ba50:	b2a4      	uxth	r4, r4
3418ba52:	fb0a 440b 	mla	r4, sl, fp, r4
3418ba56:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418ba5a:	f8d9 2000 	ldr.w	r2, [r9]
3418ba5e:	4474      	add	r4, lr
3418ba60:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418ba64:	fb0a e20b 	mla	r2, sl, fp, lr
3418ba68:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418ba6c:	b2a4      	uxth	r4, r4
3418ba6e:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418ba72:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418ba76:	f849 4b04 	str.w	r4, [r9], #4
3418ba7a:	d8e2      	bhi.n	3418ba42 <__multiply+0xaa>
3418ba7c:	9a01      	ldr	r2, [sp, #4]
3418ba7e:	18aa      	adds	r2, r5, r2
3418ba80:	f8c2 e004 	str.w	lr, [r2, #4]
3418ba84:	9a03      	ldr	r2, [sp, #12]
3418ba86:	3104      	adds	r1, #4
3418ba88:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418ba8c:	f1b8 0f00 	cmp.w	r8, #0
3418ba90:	d023      	beq.n	3418bada <__multiply+0x142>
3418ba92:	682a      	ldr	r2, [r5, #0]
3418ba94:	46e6      	mov	lr, ip
3418ba96:	46aa      	mov	sl, r5
3418ba98:	f04f 0b00 	mov.w	fp, #0
3418ba9c:	4691      	mov	r9, r2
3418ba9e:	f8be 4000 	ldrh.w	r4, [lr]
3418baa2:	b292      	uxth	r2, r2
3418baa4:	fb08 b404 	mla	r4, r8, r4, fp
3418baa8:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418baac:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418bab0:	f84a 2b04 	str.w	r2, [sl], #4
3418bab4:	f85e 2b04 	ldr.w	r2, [lr], #4
3418bab8:	f8da 9000 	ldr.w	r9, [sl]
3418babc:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418bac0:	4573      	cmp	r3, lr
3418bac2:	fa1f f289 	uxth.w	r2, r9
3418bac6:	fb08 220b 	mla	r2, r8, fp, r2
3418baca:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418bace:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418bad2:	d8e4      	bhi.n	3418ba9e <__multiply+0x106>
3418bad4:	9c01      	ldr	r4, [sp, #4]
3418bad6:	192c      	adds	r4, r5, r4
3418bad8:	6062      	str	r2, [r4, #4]
3418bada:	3504      	adds	r5, #4
3418badc:	e797      	b.n	3418ba0e <__multiply+0x76>
3418bade:	3e01      	subs	r6, #1
3418bae0:	e799      	b.n	3418ba16 <__multiply+0x7e>
3418bae2:	bf00      	nop
3418bae4:	3418c77a 	.word	0x3418c77a
3418bae8:	3418c78b 	.word	0x3418c78b

3418baec <__pow5mult>:
3418baec:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418baf0:	4617      	mov	r7, r2
3418baf2:	f012 0203 	ands.w	r2, r2, #3
3418baf6:	4680      	mov	r8, r0
3418baf8:	460d      	mov	r5, r1
3418bafa:	d007      	beq.n	3418bb0c <__pow5mult+0x20>
3418bafc:	3a01      	subs	r2, #1
3418bafe:	4c26      	ldr	r4, [pc, #152]	@ (3418bb98 <__pow5mult+0xac>)
3418bb00:	2300      	movs	r3, #0
3418bb02:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418bb06:	f7ff fe9d 	bl	3418b844 <__multadd>
3418bb0a:	4605      	mov	r5, r0
3418bb0c:	10bf      	asrs	r7, r7, #2
3418bb0e:	d03f      	beq.n	3418bb90 <__pow5mult+0xa4>
3418bb10:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418bb14:	b994      	cbnz	r4, 3418bb3c <__pow5mult+0x50>
3418bb16:	2010      	movs	r0, #16
3418bb18:	f7ff fd7e 	bl	3418b618 <malloc>
3418bb1c:	4604      	mov	r4, r0
3418bb1e:	f8c8 001c 	str.w	r0, [r8, #28]
3418bb22:	b930      	cbnz	r0, 3418bb32 <__pow5mult+0x46>
3418bb24:	4602      	mov	r2, r0
3418bb26:	4b1d      	ldr	r3, [pc, #116]	@ (3418bb9c <__pow5mult+0xb0>)
3418bb28:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418bb2c:	481c      	ldr	r0, [pc, #112]	@ (3418bba0 <__pow5mult+0xb4>)
3418bb2e:	f000 fc2b 	bl	3418c388 <__assert_func>
3418bb32:	2300      	movs	r3, #0
3418bb34:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418bb38:	6003      	str	r3, [r0, #0]
3418bb3a:	60c3      	str	r3, [r0, #12]
3418bb3c:	68a6      	ldr	r6, [r4, #8]
3418bb3e:	b946      	cbnz	r6, 3418bb52 <__pow5mult+0x66>
3418bb40:	f240 2171 	movw	r1, #625	@ 0x271
3418bb44:	4640      	mov	r0, r8
3418bb46:	f7ff ff11 	bl	3418b96c <__i2b>
3418bb4a:	2300      	movs	r3, #0
3418bb4c:	4606      	mov	r6, r0
3418bb4e:	60a0      	str	r0, [r4, #8]
3418bb50:	6003      	str	r3, [r0, #0]
3418bb52:	462c      	mov	r4, r5
3418bb54:	f04f 0900 	mov.w	r9, #0
3418bb58:	f007 0301 	and.w	r3, r7, #1
3418bb5c:	107f      	asrs	r7, r7, #1
3418bb5e:	b153      	cbz	r3, 3418bb76 <__pow5mult+0x8a>
3418bb60:	4629      	mov	r1, r5
3418bb62:	4632      	mov	r2, r6
3418bb64:	4640      	mov	r0, r8
3418bb66:	f7ff ff17 	bl	3418b998 <__multiply>
3418bb6a:	4621      	mov	r1, r4
3418bb6c:	4605      	mov	r5, r0
3418bb6e:	4640      	mov	r0, r8
3418bb70:	f7ff fe46 	bl	3418b800 <_Bfree>
3418bb74:	b167      	cbz	r7, 3418bb90 <__pow5mult+0xa4>
3418bb76:	6830      	ldr	r0, [r6, #0]
3418bb78:	b938      	cbnz	r0, 3418bb8a <__pow5mult+0x9e>
3418bb7a:	4632      	mov	r2, r6
3418bb7c:	4631      	mov	r1, r6
3418bb7e:	4640      	mov	r0, r8
3418bb80:	f7ff ff0a 	bl	3418b998 <__multiply>
3418bb84:	6030      	str	r0, [r6, #0]
3418bb86:	f8c0 9000 	str.w	r9, [r0]
3418bb8a:	4606      	mov	r6, r0
3418bb8c:	462c      	mov	r4, r5
3418bb8e:	e7e3      	b.n	3418bb58 <__pow5mult+0x6c>
3418bb90:	4628      	mov	r0, r5
3418bb92:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418bb96:	bf00      	nop
3418bb98:	3418c83c 	.word	0x3418c83c
3418bb9c:	3418c70b 	.word	0x3418c70b
3418bba0:	3418c78b 	.word	0x3418c78b

3418bba4 <__lshift>:
3418bba4:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418bba8:	460c      	mov	r4, r1
3418bbaa:	4607      	mov	r7, r0
3418bbac:	4615      	mov	r5, r2
3418bbae:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418bbb2:	6923      	ldr	r3, [r4, #16]
3418bbb4:	6849      	ldr	r1, [r1, #4]
3418bbb6:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418bbba:	68a3      	ldr	r3, [r4, #8]
3418bbbc:	f108 0901 	add.w	r9, r8, #1
3418bbc0:	454b      	cmp	r3, r9
3418bbc2:	db0b      	blt.n	3418bbdc <__lshift+0x38>
3418bbc4:	4638      	mov	r0, r7
3418bbc6:	f7ff fddd 	bl	3418b784 <_Balloc>
3418bbca:	4606      	mov	r6, r0
3418bbcc:	b948      	cbnz	r0, 3418bbe2 <__lshift+0x3e>
3418bbce:	4602      	mov	r2, r0
3418bbd0:	4b28      	ldr	r3, [pc, #160]	@ (3418bc74 <__lshift+0xd0>)
3418bbd2:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418bbd6:	4828      	ldr	r0, [pc, #160]	@ (3418bc78 <__lshift+0xd4>)
3418bbd8:	f000 fbd6 	bl	3418c388 <__assert_func>
3418bbdc:	3101      	adds	r1, #1
3418bbde:	005b      	lsls	r3, r3, #1
3418bbe0:	e7ee      	b.n	3418bbc0 <__lshift+0x1c>
3418bbe2:	2300      	movs	r3, #0
3418bbe4:	f100 0c14 	add.w	ip, r0, #20
3418bbe8:	f100 0210 	add.w	r2, r0, #16
3418bbec:	4619      	mov	r1, r3
3418bbee:	4553      	cmp	r3, sl
3418bbf0:	db34      	blt.n	3418bc5c <__lshift+0xb8>
3418bbf2:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418bbf6:	f104 0314 	add.w	r3, r4, #20
3418bbfa:	6922      	ldr	r2, [r4, #16]
3418bbfc:	f015 0e1f 	ands.w	lr, r5, #31
3418bc00:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418bc04:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418bc08:	4661      	mov	r1, ip
3418bc0a:	d02b      	beq.n	3418bc64 <__lshift+0xc0>
3418bc0c:	f1ce 0a20 	rsb	sl, lr, #32
3418bc10:	2500      	movs	r5, #0
3418bc12:	6818      	ldr	r0, [r3, #0]
3418bc14:	468b      	mov	fp, r1
3418bc16:	3104      	adds	r1, #4
3418bc18:	fa00 f00e 	lsl.w	r0, r0, lr
3418bc1c:	4328      	orrs	r0, r5
3418bc1e:	f8cb 0000 	str.w	r0, [fp]
3418bc22:	f853 5b04 	ldr.w	r5, [r3], #4
3418bc26:	429a      	cmp	r2, r3
3418bc28:	fa25 f50a 	lsr.w	r5, r5, sl
3418bc2c:	d8f1      	bhi.n	3418bc12 <__lshift+0x6e>
3418bc2e:	1b13      	subs	r3, r2, r4
3418bc30:	f104 0115 	add.w	r1, r4, #21
3418bc34:	3b15      	subs	r3, #21
3418bc36:	f023 0303 	bic.w	r3, r3, #3
3418bc3a:	428a      	cmp	r2, r1
3418bc3c:	bf38      	it	cc
3418bc3e:	2300      	movcc	r3, #0
3418bc40:	449c      	add	ip, r3
3418bc42:	f8cc 5004 	str.w	r5, [ip, #4]
3418bc46:	b905      	cbnz	r5, 3418bc4a <__lshift+0xa6>
3418bc48:	46c1      	mov	r9, r8
3418bc4a:	4638      	mov	r0, r7
3418bc4c:	4621      	mov	r1, r4
3418bc4e:	f8c6 9010 	str.w	r9, [r6, #16]
3418bc52:	f7ff fdd5 	bl	3418b800 <_Bfree>
3418bc56:	4630      	mov	r0, r6
3418bc58:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418bc5c:	3301      	adds	r3, #1
3418bc5e:	f842 1f04 	str.w	r1, [r2, #4]!
3418bc62:	e7c4      	b.n	3418bbee <__lshift+0x4a>
3418bc64:	f853 5b04 	ldr.w	r5, [r3], #4
3418bc68:	3104      	adds	r1, #4
3418bc6a:	429a      	cmp	r2, r3
3418bc6c:	f841 5c04 	str.w	r5, [r1, #-4]
3418bc70:	d8f8      	bhi.n	3418bc64 <__lshift+0xc0>
3418bc72:	e7e9      	b.n	3418bc48 <__lshift+0xa4>
3418bc74:	3418c77a 	.word	0x3418c77a
3418bc78:	3418c78b 	.word	0x3418c78b

3418bc7c <__mcmp>:
3418bc7c:	4603      	mov	r3, r0
3418bc7e:	690a      	ldr	r2, [r1, #16]
3418bc80:	6900      	ldr	r0, [r0, #16]
3418bc82:	1a80      	subs	r0, r0, r2
3418bc84:	b530      	push	{r4, r5, lr}
3418bc86:	d10e      	bne.n	3418bca6 <__mcmp+0x2a>
3418bc88:	3314      	adds	r3, #20
3418bc8a:	3114      	adds	r1, #20
3418bc8c:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418bc90:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418bc94:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418bc98:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418bc9c:	4295      	cmp	r5, r2
3418bc9e:	d003      	beq.n	3418bca8 <__mcmp+0x2c>
3418bca0:	d205      	bcs.n	3418bcae <__mcmp+0x32>
3418bca2:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bca6:	bd30      	pop	{r4, r5, pc}
3418bca8:	42a3      	cmp	r3, r4
3418bcaa:	d3f3      	bcc.n	3418bc94 <__mcmp+0x18>
3418bcac:	e7fb      	b.n	3418bca6 <__mcmp+0x2a>
3418bcae:	2001      	movs	r0, #1
3418bcb0:	e7f9      	b.n	3418bca6 <__mcmp+0x2a>
	...

3418bcb4 <__mdiff>:
3418bcb4:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418bcb8:	468a      	mov	sl, r1
3418bcba:	4606      	mov	r6, r0
3418bcbc:	4611      	mov	r1, r2
3418bcbe:	4614      	mov	r4, r2
3418bcc0:	4650      	mov	r0, sl
3418bcc2:	f7ff ffdb 	bl	3418bc7c <__mcmp>
3418bcc6:	1e05      	subs	r5, r0, #0
3418bcc8:	d112      	bne.n	3418bcf0 <__mdiff+0x3c>
3418bcca:	4629      	mov	r1, r5
3418bccc:	4630      	mov	r0, r6
3418bcce:	f7ff fd59 	bl	3418b784 <_Balloc>
3418bcd2:	4602      	mov	r2, r0
3418bcd4:	b928      	cbnz	r0, 3418bce2 <__mdiff+0x2e>
3418bcd6:	4b43      	ldr	r3, [pc, #268]	@ (3418bde4 <__mdiff+0x130>)
3418bcd8:	f240 2137 	movw	r1, #567	@ 0x237
3418bcdc:	4842      	ldr	r0, [pc, #264]	@ (3418bde8 <__mdiff+0x134>)
3418bcde:	f000 fb53 	bl	3418c388 <__assert_func>
3418bce2:	2301      	movs	r3, #1
3418bce4:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418bce8:	4610      	mov	r0, r2
3418bcea:	b003      	add	sp, #12
3418bcec:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418bcf0:	bfbc      	itt	lt
3418bcf2:	4653      	movlt	r3, sl
3418bcf4:	46a2      	movlt	sl, r4
3418bcf6:	4630      	mov	r0, r6
3418bcf8:	bfb8      	it	lt
3418bcfa:	2501      	movlt	r5, #1
3418bcfc:	f8da 1004 	ldr.w	r1, [sl, #4]
3418bd00:	bfb4      	ite	lt
3418bd02:	461c      	movlt	r4, r3
3418bd04:	2500      	movge	r5, #0
3418bd06:	f7ff fd3d 	bl	3418b784 <_Balloc>
3418bd0a:	4602      	mov	r2, r0
3418bd0c:	b918      	cbnz	r0, 3418bd16 <__mdiff+0x62>
3418bd0e:	4b35      	ldr	r3, [pc, #212]	@ (3418bde4 <__mdiff+0x130>)
3418bd10:	f240 2145 	movw	r1, #581	@ 0x245
3418bd14:	e7e2      	b.n	3418bcdc <__mdiff+0x28>
3418bd16:	f8da 7010 	ldr.w	r7, [sl, #16]
3418bd1a:	f10a 0914 	add.w	r9, sl, #20
3418bd1e:	f104 0e14 	add.w	lr, r4, #20
3418bd22:	6926      	ldr	r6, [r4, #16]
3418bd24:	60c5      	str	r5, [r0, #12]
3418bd26:	f100 0514 	add.w	r5, r0, #20
3418bd2a:	f10a 0310 	add.w	r3, sl, #16
3418bd2e:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418bd32:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418bd36:	46ab      	mov	fp, r5
3418bd38:	f04f 0c00 	mov.w	ip, #0
3418bd3c:	9301      	str	r3, [sp, #4]
3418bd3e:	9b01      	ldr	r3, [sp, #4]
3418bd40:	f85e 0b04 	ldr.w	r0, [lr], #4
3418bd44:	f853 af04 	ldr.w	sl, [r3, #4]!
3418bd48:	4576      	cmp	r6, lr
3418bd4a:	9301      	str	r3, [sp, #4]
3418bd4c:	fa1f f38a 	uxth.w	r3, sl
3418bd50:	4619      	mov	r1, r3
3418bd52:	b283      	uxth	r3, r0
3418bd54:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418bd58:	eba1 0303 	sub.w	r3, r1, r3
3418bd5c:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418bd60:	4463      	add	r3, ip
3418bd62:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418bd66:	b29b      	uxth	r3, r3
3418bd68:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418bd6c:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418bd70:	f84b 3b04 	str.w	r3, [fp], #4
3418bd74:	d8e3      	bhi.n	3418bd3e <__mdiff+0x8a>
3418bd76:	1b33      	subs	r3, r6, r4
3418bd78:	3415      	adds	r4, #21
3418bd7a:	3b15      	subs	r3, #21
3418bd7c:	f023 0303 	bic.w	r3, r3, #3
3418bd80:	42a6      	cmp	r6, r4
3418bd82:	bf38      	it	cc
3418bd84:	2300      	movcc	r3, #0
3418bd86:	18e8      	adds	r0, r5, r3
3418bd88:	444b      	add	r3, r9
3418bd8a:	eba5 0509 	sub.w	r5, r5, r9
3418bd8e:	1d1c      	adds	r4, r3, #4
3418bd90:	3004      	adds	r0, #4
3418bd92:	4626      	mov	r6, r4
3418bd94:	4546      	cmp	r6, r8
3418bd96:	eb06 0e05 	add.w	lr, r6, r5
3418bd9a:	d30e      	bcc.n	3418bdba <__mdiff+0x106>
3418bd9c:	f108 0103 	add.w	r1, r8, #3
3418bda0:	3301      	adds	r3, #1
3418bda2:	1b09      	subs	r1, r1, r4
3418bda4:	f021 0103 	bic.w	r1, r1, #3
3418bda8:	4598      	cmp	r8, r3
3418bdaa:	bf38      	it	cc
3418bdac:	2100      	movcc	r1, #0
3418bdae:	4401      	add	r1, r0
3418bdb0:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418bdb4:	b1a3      	cbz	r3, 3418bde0 <__mdiff+0x12c>
3418bdb6:	6117      	str	r7, [r2, #16]
3418bdb8:	e796      	b.n	3418bce8 <__mdiff+0x34>
3418bdba:	f856 1b04 	ldr.w	r1, [r6], #4
3418bdbe:	46e2      	mov	sl, ip
3418bdc0:	fa1f fc81 	uxth.w	ip, r1
3418bdc4:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418bdc8:	4451      	add	r1, sl
3418bdca:	44d4      	add	ip, sl
3418bdcc:	b289      	uxth	r1, r1
3418bdce:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418bdd2:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418bdd6:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418bdda:	f8ce 1000 	str.w	r1, [lr]
3418bdde:	e7d9      	b.n	3418bd94 <__mdiff+0xe0>
3418bde0:	3f01      	subs	r7, #1
3418bde2:	e7e5      	b.n	3418bdb0 <__mdiff+0xfc>
3418bde4:	3418c77a 	.word	0x3418c77a
3418bde8:	3418c78b 	.word	0x3418c78b

3418bdec <__d2b>:
3418bdec:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418bdf0:	460f      	mov	r7, r1
3418bdf2:	2101      	movs	r1, #1
3418bdf4:	4616      	mov	r6, r2
3418bdf6:	ec59 8b10 	vmov	r8, r9, d0
3418bdfa:	f7ff fcc3 	bl	3418b784 <_Balloc>
3418bdfe:	4604      	mov	r4, r0
3418be00:	b930      	cbnz	r0, 3418be10 <__d2b+0x24>
3418be02:	4602      	mov	r2, r0
3418be04:	4b23      	ldr	r3, [pc, #140]	@ (3418be94 <__d2b+0xa8>)
3418be06:	f240 310f 	movw	r1, #783	@ 0x30f
3418be0a:	4823      	ldr	r0, [pc, #140]	@ (3418be98 <__d2b+0xac>)
3418be0c:	f000 fabc 	bl	3418c388 <__assert_func>
3418be10:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418be14:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418be18:	b10d      	cbz	r5, 3418be1e <__d2b+0x32>
3418be1a:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418be1e:	9301      	str	r3, [sp, #4]
3418be20:	f1b8 0300 	subs.w	r3, r8, #0
3418be24:	d023      	beq.n	3418be6e <__d2b+0x82>
3418be26:	4668      	mov	r0, sp
3418be28:	9300      	str	r3, [sp, #0]
3418be2a:	f7ff fd72 	bl	3418b912 <__lo0bits>
3418be2e:	9900      	ldr	r1, [sp, #0]
3418be30:	b1d8      	cbz	r0, 3418be6a <__d2b+0x7e>
3418be32:	9a01      	ldr	r2, [sp, #4]
3418be34:	f1c0 0320 	rsb	r3, r0, #32
3418be38:	fa02 f303 	lsl.w	r3, r2, r3
3418be3c:	40c2      	lsrs	r2, r0
3418be3e:	430b      	orrs	r3, r1
3418be40:	9201      	str	r2, [sp, #4]
3418be42:	6163      	str	r3, [r4, #20]
3418be44:	9b01      	ldr	r3, [sp, #4]
3418be46:	2b00      	cmp	r3, #0
3418be48:	61a3      	str	r3, [r4, #24]
3418be4a:	bf0c      	ite	eq
3418be4c:	2201      	moveq	r2, #1
3418be4e:	2202      	movne	r2, #2
3418be50:	6122      	str	r2, [r4, #16]
3418be52:	b1a5      	cbz	r5, 3418be7e <__d2b+0x92>
3418be54:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418be58:	4405      	add	r5, r0
3418be5a:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418be5e:	603d      	str	r5, [r7, #0]
3418be60:	6030      	str	r0, [r6, #0]
3418be62:	4620      	mov	r0, r4
3418be64:	b003      	add	sp, #12
3418be66:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418be6a:	6161      	str	r1, [r4, #20]
3418be6c:	e7ea      	b.n	3418be44 <__d2b+0x58>
3418be6e:	a801      	add	r0, sp, #4
3418be70:	f7ff fd4f 	bl	3418b912 <__lo0bits>
3418be74:	9b01      	ldr	r3, [sp, #4]
3418be76:	3020      	adds	r0, #32
3418be78:	2201      	movs	r2, #1
3418be7a:	6163      	str	r3, [r4, #20]
3418be7c:	e7e8      	b.n	3418be50 <__d2b+0x64>
3418be7e:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418be82:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418be86:	6038      	str	r0, [r7, #0]
3418be88:	6918      	ldr	r0, [r3, #16]
3418be8a:	f7ff fd23 	bl	3418b8d4 <__hi0bits>
3418be8e:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418be92:	e7e5      	b.n	3418be60 <__d2b+0x74>
3418be94:	3418c77a 	.word	0x3418c77a
3418be98:	3418c78b 	.word	0x3418c78b

3418be9c <__sfputc_r>:
3418be9c:	6893      	ldr	r3, [r2, #8]
3418be9e:	3b01      	subs	r3, #1
3418bea0:	2b00      	cmp	r3, #0
3418bea2:	b410      	push	{r4}
3418bea4:	6093      	str	r3, [r2, #8]
3418bea6:	da08      	bge.n	3418beba <__sfputc_r+0x1e>
3418bea8:	6994      	ldr	r4, [r2, #24]
3418beaa:	42a3      	cmp	r3, r4
3418beac:	db01      	blt.n	3418beb2 <__sfputc_r+0x16>
3418beae:	290a      	cmp	r1, #10
3418beb0:	d103      	bne.n	3418beba <__sfputc_r+0x1e>
3418beb2:	f85d 4b04 	ldr.w	r4, [sp], #4
3418beb6:	f7fe bc61 	b.w	3418a77c <__swbuf_r>
3418beba:	6813      	ldr	r3, [r2, #0]
3418bebc:	1c58      	adds	r0, r3, #1
3418bebe:	6010      	str	r0, [r2, #0]
3418bec0:	4608      	mov	r0, r1
3418bec2:	7019      	strb	r1, [r3, #0]
3418bec4:	f85d 4b04 	ldr.w	r4, [sp], #4
3418bec8:	4770      	bx	lr

3418beca <__sfputs_r>:
3418beca:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418becc:	4606      	mov	r6, r0
3418bece:	460f      	mov	r7, r1
3418bed0:	4614      	mov	r4, r2
3418bed2:	18d5      	adds	r5, r2, r3
3418bed4:	42ac      	cmp	r4, r5
3418bed6:	d101      	bne.n	3418bedc <__sfputs_r+0x12>
3418bed8:	2000      	movs	r0, #0
3418beda:	e007      	b.n	3418beec <__sfputs_r+0x22>
3418bedc:	463a      	mov	r2, r7
3418bede:	f814 1b01 	ldrb.w	r1, [r4], #1
3418bee2:	4630      	mov	r0, r6
3418bee4:	f7ff ffda 	bl	3418be9c <__sfputc_r>
3418bee8:	1c43      	adds	r3, r0, #1
3418beea:	d1f3      	bne.n	3418bed4 <__sfputs_r+0xa>
3418beec:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418bef0 <_vfiprintf_r>:
3418bef0:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418bef4:	460d      	mov	r5, r1
3418bef6:	b09c      	sub	sp, #112	@ 0x70
3418bef8:	4614      	mov	r4, r2
3418befa:	461f      	mov	r7, r3
3418befc:	4606      	mov	r6, r0
3418befe:	b118      	cbz	r0, 3418bf08 <_vfiprintf_r+0x18>
3418bf00:	6a03      	ldr	r3, [r0, #32]
3418bf02:	b90b      	cbnz	r3, 3418bf08 <_vfiprintf_r+0x18>
3418bf04:	f7fe fb50 	bl	3418a5a8 <__sinit>
3418bf08:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418bf0a:	07d9      	lsls	r1, r3, #31
3418bf0c:	d405      	bmi.n	3418bf1a <_vfiprintf_r+0x2a>
3418bf0e:	89ab      	ldrh	r3, [r5, #12]
3418bf10:	059a      	lsls	r2, r3, #22
3418bf12:	d402      	bmi.n	3418bf1a <_vfiprintf_r+0x2a>
3418bf14:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418bf16:	f7fe fd40 	bl	3418a99a <__retarget_lock_acquire_recursive>
3418bf1a:	89ab      	ldrh	r3, [r5, #12]
3418bf1c:	071b      	lsls	r3, r3, #28
3418bf1e:	d501      	bpl.n	3418bf24 <_vfiprintf_r+0x34>
3418bf20:	692b      	ldr	r3, [r5, #16]
3418bf22:	b99b      	cbnz	r3, 3418bf4c <_vfiprintf_r+0x5c>
3418bf24:	4629      	mov	r1, r5
3418bf26:	4630      	mov	r0, r6
3418bf28:	f7fe fc66 	bl	3418a7f8 <__swsetup_r>
3418bf2c:	b170      	cbz	r0, 3418bf4c <_vfiprintf_r+0x5c>
3418bf2e:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418bf30:	07dc      	lsls	r4, r3, #31
3418bf32:	d504      	bpl.n	3418bf3e <_vfiprintf_r+0x4e>
3418bf34:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bf38:	b01c      	add	sp, #112	@ 0x70
3418bf3a:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418bf3e:	89ab      	ldrh	r3, [r5, #12]
3418bf40:	0598      	lsls	r0, r3, #22
3418bf42:	d4f7      	bmi.n	3418bf34 <_vfiprintf_r+0x44>
3418bf44:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418bf46:	f7fe fd29 	bl	3418a99c <__retarget_lock_release_recursive>
3418bf4a:	e7f3      	b.n	3418bf34 <_vfiprintf_r+0x44>
3418bf4c:	2300      	movs	r3, #0
3418bf4e:	9703      	str	r7, [sp, #12]
3418bf50:	f04f 0801 	mov.w	r8, #1
3418bf54:	4f6b      	ldr	r7, [pc, #428]	@ (3418c104 <_vfiprintf_r+0x214>)
3418bf56:	9309      	str	r3, [sp, #36]	@ 0x24
3418bf58:	2320      	movs	r3, #32
3418bf5a:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418bf5e:	2330      	movs	r3, #48	@ 0x30
3418bf60:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418bf64:	4623      	mov	r3, r4
3418bf66:	4699      	mov	r9, r3
3418bf68:	f813 2b01 	ldrb.w	r2, [r3], #1
3418bf6c:	b10a      	cbz	r2, 3418bf72 <_vfiprintf_r+0x82>
3418bf6e:	2a25      	cmp	r2, #37	@ 0x25
3418bf70:	d1f9      	bne.n	3418bf66 <_vfiprintf_r+0x76>
3418bf72:	ebb9 0a04 	subs.w	sl, r9, r4
3418bf76:	d00b      	beq.n	3418bf90 <_vfiprintf_r+0xa0>
3418bf78:	4653      	mov	r3, sl
3418bf7a:	4622      	mov	r2, r4
3418bf7c:	4629      	mov	r1, r5
3418bf7e:	4630      	mov	r0, r6
3418bf80:	f7ff ffa3 	bl	3418beca <__sfputs_r>
3418bf84:	3001      	adds	r0, #1
3418bf86:	f000 80a4 	beq.w	3418c0d2 <_vfiprintf_r+0x1e2>
3418bf8a:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418bf8c:	4452      	add	r2, sl
3418bf8e:	9209      	str	r2, [sp, #36]	@ 0x24
3418bf90:	f899 3000 	ldrb.w	r3, [r9]
3418bf94:	2b00      	cmp	r3, #0
3418bf96:	f000 809c 	beq.w	3418c0d2 <_vfiprintf_r+0x1e2>
3418bf9a:	2300      	movs	r3, #0
3418bf9c:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418bfa0:	f109 0901 	add.w	r9, r9, #1
3418bfa4:	9304      	str	r3, [sp, #16]
3418bfa6:	9307      	str	r3, [sp, #28]
3418bfa8:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418bfac:	931a      	str	r3, [sp, #104]	@ 0x68
3418bfae:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418bfb2:	464c      	mov	r4, r9
3418bfb4:	2205      	movs	r2, #5
3418bfb6:	4853      	ldr	r0, [pc, #332]	@ (3418c104 <_vfiprintf_r+0x214>)
3418bfb8:	f814 1b01 	ldrb.w	r1, [r4], #1
3418bfbc:	f7fe fcef 	bl	3418a99e <memchr>
3418bfc0:	9b04      	ldr	r3, [sp, #16]
3418bfc2:	b9d0      	cbnz	r0, 3418bffa <_vfiprintf_r+0x10a>
3418bfc4:	06d9      	lsls	r1, r3, #27
3418bfc6:	bf44      	itt	mi
3418bfc8:	2220      	movmi	r2, #32
3418bfca:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418bfce:	071a      	lsls	r2, r3, #28
3418bfd0:	bf44      	itt	mi
3418bfd2:	222b      	movmi	r2, #43	@ 0x2b
3418bfd4:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418bfd8:	f899 2000 	ldrb.w	r2, [r9]
3418bfdc:	2a2a      	cmp	r2, #42	@ 0x2a
3418bfde:	d013      	beq.n	3418c008 <_vfiprintf_r+0x118>
3418bfe0:	9a07      	ldr	r2, [sp, #28]
3418bfe2:	464c      	mov	r4, r9
3418bfe4:	2000      	movs	r0, #0
3418bfe6:	f04f 0c0a 	mov.w	ip, #10
3418bfea:	4621      	mov	r1, r4
3418bfec:	f811 3b01 	ldrb.w	r3, [r1], #1
3418bff0:	3b30      	subs	r3, #48	@ 0x30
3418bff2:	2b09      	cmp	r3, #9
3418bff4:	d949      	bls.n	3418c08a <_vfiprintf_r+0x19a>
3418bff6:	b968      	cbnz	r0, 3418c014 <_vfiprintf_r+0x124>
3418bff8:	e013      	b.n	3418c022 <_vfiprintf_r+0x132>
3418bffa:	1bc0      	subs	r0, r0, r7
3418bffc:	46a1      	mov	r9, r4
3418bffe:	fa08 f000 	lsl.w	r0, r8, r0
3418c002:	4318      	orrs	r0, r3
3418c004:	9004      	str	r0, [sp, #16]
3418c006:	e7d4      	b.n	3418bfb2 <_vfiprintf_r+0xc2>
3418c008:	9a03      	ldr	r2, [sp, #12]
3418c00a:	1d11      	adds	r1, r2, #4
3418c00c:	6812      	ldr	r2, [r2, #0]
3418c00e:	2a00      	cmp	r2, #0
3418c010:	9103      	str	r1, [sp, #12]
3418c012:	db01      	blt.n	3418c018 <_vfiprintf_r+0x128>
3418c014:	9207      	str	r2, [sp, #28]
3418c016:	e004      	b.n	3418c022 <_vfiprintf_r+0x132>
3418c018:	4252      	negs	r2, r2
3418c01a:	f043 0302 	orr.w	r3, r3, #2
3418c01e:	9207      	str	r2, [sp, #28]
3418c020:	9304      	str	r3, [sp, #16]
3418c022:	7823      	ldrb	r3, [r4, #0]
3418c024:	2b2e      	cmp	r3, #46	@ 0x2e
3418c026:	d10a      	bne.n	3418c03e <_vfiprintf_r+0x14e>
3418c028:	7863      	ldrb	r3, [r4, #1]
3418c02a:	2b2a      	cmp	r3, #42	@ 0x2a
3418c02c:	d132      	bne.n	3418c094 <_vfiprintf_r+0x1a4>
3418c02e:	9b03      	ldr	r3, [sp, #12]
3418c030:	3402      	adds	r4, #2
3418c032:	1d1a      	adds	r2, r3, #4
3418c034:	681b      	ldr	r3, [r3, #0]
3418c036:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418c03a:	9203      	str	r2, [sp, #12]
3418c03c:	9305      	str	r3, [sp, #20]
3418c03e:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418c114 <_vfiprintf_r+0x224>
3418c042:	2203      	movs	r2, #3
3418c044:	7821      	ldrb	r1, [r4, #0]
3418c046:	4648      	mov	r0, r9
3418c048:	f7fe fca9 	bl	3418a99e <memchr>
3418c04c:	b138      	cbz	r0, 3418c05e <_vfiprintf_r+0x16e>
3418c04e:	eba0 0009 	sub.w	r0, r0, r9
3418c052:	2240      	movs	r2, #64	@ 0x40
3418c054:	9b04      	ldr	r3, [sp, #16]
3418c056:	3401      	adds	r4, #1
3418c058:	4082      	lsls	r2, r0
3418c05a:	4313      	orrs	r3, r2
3418c05c:	9304      	str	r3, [sp, #16]
3418c05e:	f814 1b01 	ldrb.w	r1, [r4], #1
3418c062:	2206      	movs	r2, #6
3418c064:	4828      	ldr	r0, [pc, #160]	@ (3418c108 <_vfiprintf_r+0x218>)
3418c066:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418c06a:	f7fe fc98 	bl	3418a99e <memchr>
3418c06e:	2800      	cmp	r0, #0
3418c070:	d03e      	beq.n	3418c0f0 <_vfiprintf_r+0x200>
3418c072:	4826      	ldr	r0, [pc, #152]	@ (3418c10c <_vfiprintf_r+0x21c>)
3418c074:	bb18      	cbnz	r0, 3418c0be <_vfiprintf_r+0x1ce>
3418c076:	9b03      	ldr	r3, [sp, #12]
3418c078:	3307      	adds	r3, #7
3418c07a:	f023 0307 	bic.w	r3, r3, #7
3418c07e:	3308      	adds	r3, #8
3418c080:	9303      	str	r3, [sp, #12]
3418c082:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418c084:	4403      	add	r3, r0
3418c086:	9309      	str	r3, [sp, #36]	@ 0x24
3418c088:	e76c      	b.n	3418bf64 <_vfiprintf_r+0x74>
3418c08a:	fb0c 3202 	mla	r2, ip, r2, r3
3418c08e:	460c      	mov	r4, r1
3418c090:	2001      	movs	r0, #1
3418c092:	e7aa      	b.n	3418bfea <_vfiprintf_r+0xfa>
3418c094:	2300      	movs	r3, #0
3418c096:	3401      	adds	r4, #1
3418c098:	f04f 0c0a 	mov.w	ip, #10
3418c09c:	4619      	mov	r1, r3
3418c09e:	9305      	str	r3, [sp, #20]
3418c0a0:	4620      	mov	r0, r4
3418c0a2:	f810 2b01 	ldrb.w	r2, [r0], #1
3418c0a6:	3a30      	subs	r2, #48	@ 0x30
3418c0a8:	2a09      	cmp	r2, #9
3418c0aa:	d903      	bls.n	3418c0b4 <_vfiprintf_r+0x1c4>
3418c0ac:	2b00      	cmp	r3, #0
3418c0ae:	d0c6      	beq.n	3418c03e <_vfiprintf_r+0x14e>
3418c0b0:	9105      	str	r1, [sp, #20]
3418c0b2:	e7c4      	b.n	3418c03e <_vfiprintf_r+0x14e>
3418c0b4:	fb0c 2101 	mla	r1, ip, r1, r2
3418c0b8:	4604      	mov	r4, r0
3418c0ba:	2301      	movs	r3, #1
3418c0bc:	e7f0      	b.n	3418c0a0 <_vfiprintf_r+0x1b0>
3418c0be:	ab03      	add	r3, sp, #12
3418c0c0:	462a      	mov	r2, r5
3418c0c2:	a904      	add	r1, sp, #16
3418c0c4:	4630      	mov	r0, r6
3418c0c6:	9300      	str	r3, [sp, #0]
3418c0c8:	4b11      	ldr	r3, [pc, #68]	@ (3418c110 <_vfiprintf_r+0x220>)
3418c0ca:	f7fd fe2d 	bl	34189d28 <_printf_float>
3418c0ce:	1c43      	adds	r3, r0, #1
3418c0d0:	d1d7      	bne.n	3418c082 <_vfiprintf_r+0x192>
3418c0d2:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418c0d4:	07d9      	lsls	r1, r3, #31
3418c0d6:	d405      	bmi.n	3418c0e4 <_vfiprintf_r+0x1f4>
3418c0d8:	89ab      	ldrh	r3, [r5, #12]
3418c0da:	059a      	lsls	r2, r3, #22
3418c0dc:	d402      	bmi.n	3418c0e4 <_vfiprintf_r+0x1f4>
3418c0de:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418c0e0:	f7fe fc5c 	bl	3418a99c <__retarget_lock_release_recursive>
3418c0e4:	89ab      	ldrh	r3, [r5, #12]
3418c0e6:	065b      	lsls	r3, r3, #25
3418c0e8:	f53f af24 	bmi.w	3418bf34 <_vfiprintf_r+0x44>
3418c0ec:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418c0ee:	e723      	b.n	3418bf38 <_vfiprintf_r+0x48>
3418c0f0:	ab03      	add	r3, sp, #12
3418c0f2:	462a      	mov	r2, r5
3418c0f4:	a904      	add	r1, sp, #16
3418c0f6:	4630      	mov	r0, r6
3418c0f8:	9300      	str	r3, [sp, #0]
3418c0fa:	4b05      	ldr	r3, [pc, #20]	@ (3418c110 <_vfiprintf_r+0x220>)
3418c0fc:	f7fe f8a0 	bl	3418a240 <_printf_i>
3418c100:	e7e5      	b.n	3418c0ce <_vfiprintf_r+0x1de>
3418c102:	bf00      	nop
3418c104:	3418c7e4 	.word	0x3418c7e4
3418c108:	3418c7ee 	.word	0x3418c7ee
3418c10c:	34189d29 	.word	0x34189d29
3418c110:	3418becb 	.word	0x3418becb
3418c114:	3418c7ea 	.word	0x3418c7ea

3418c118 <__sflush_r>:
3418c118:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418c11c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418c120:	0716      	lsls	r6, r2, #28
3418c122:	4605      	mov	r5, r0
3418c124:	460c      	mov	r4, r1
3418c126:	d451      	bmi.n	3418c1cc <__sflush_r+0xb4>
3418c128:	684b      	ldr	r3, [r1, #4]
3418c12a:	2b00      	cmp	r3, #0
3418c12c:	dc02      	bgt.n	3418c134 <__sflush_r+0x1c>
3418c12e:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418c130:	2b00      	cmp	r3, #0
3418c132:	dd49      	ble.n	3418c1c8 <__sflush_r+0xb0>
3418c134:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418c136:	2e00      	cmp	r6, #0
3418c138:	d046      	beq.n	3418c1c8 <__sflush_r+0xb0>
3418c13a:	2300      	movs	r3, #0
3418c13c:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418c140:	682f      	ldr	r7, [r5, #0]
3418c142:	602b      	str	r3, [r5, #0]
3418c144:	d031      	beq.n	3418c1aa <__sflush_r+0x92>
3418c146:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418c148:	89a3      	ldrh	r3, [r4, #12]
3418c14a:	0759      	lsls	r1, r3, #29
3418c14c:	d505      	bpl.n	3418c15a <__sflush_r+0x42>
3418c14e:	6863      	ldr	r3, [r4, #4]
3418c150:	1ad2      	subs	r2, r2, r3
3418c152:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418c154:	b10b      	cbz	r3, 3418c15a <__sflush_r+0x42>
3418c156:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418c158:	1ad2      	subs	r2, r2, r3
3418c15a:	2300      	movs	r3, #0
3418c15c:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418c15e:	6a21      	ldr	r1, [r4, #32]
3418c160:	4628      	mov	r0, r5
3418c162:	47b0      	blx	r6
3418c164:	1c42      	adds	r2, r0, #1
3418c166:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c16a:	d106      	bne.n	3418c17a <__sflush_r+0x62>
3418c16c:	6829      	ldr	r1, [r5, #0]
3418c16e:	291d      	cmp	r1, #29
3418c170:	d845      	bhi.n	3418c1fe <__sflush_r+0xe6>
3418c172:	4a28      	ldr	r2, [pc, #160]	@ (3418c214 <__sflush_r+0xfc>)
3418c174:	40ca      	lsrs	r2, r1
3418c176:	07d6      	lsls	r6, r2, #31
3418c178:	d541      	bpl.n	3418c1fe <__sflush_r+0xe6>
3418c17a:	2200      	movs	r2, #0
3418c17c:	04d9      	lsls	r1, r3, #19
3418c17e:	6062      	str	r2, [r4, #4]
3418c180:	6922      	ldr	r2, [r4, #16]
3418c182:	6022      	str	r2, [r4, #0]
3418c184:	d504      	bpl.n	3418c190 <__sflush_r+0x78>
3418c186:	1c42      	adds	r2, r0, #1
3418c188:	d101      	bne.n	3418c18e <__sflush_r+0x76>
3418c18a:	682b      	ldr	r3, [r5, #0]
3418c18c:	b903      	cbnz	r3, 3418c190 <__sflush_r+0x78>
3418c18e:	6560      	str	r0, [r4, #84]	@ 0x54
3418c190:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418c192:	602f      	str	r7, [r5, #0]
3418c194:	b1c1      	cbz	r1, 3418c1c8 <__sflush_r+0xb0>
3418c196:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418c19a:	4299      	cmp	r1, r3
3418c19c:	d002      	beq.n	3418c1a4 <__sflush_r+0x8c>
3418c19e:	4628      	mov	r0, r5
3418c1a0:	f7ff f9f0 	bl	3418b584 <_free_r>
3418c1a4:	2300      	movs	r3, #0
3418c1a6:	6363      	str	r3, [r4, #52]	@ 0x34
3418c1a8:	e00e      	b.n	3418c1c8 <__sflush_r+0xb0>
3418c1aa:	2301      	movs	r3, #1
3418c1ac:	6a21      	ldr	r1, [r4, #32]
3418c1ae:	4628      	mov	r0, r5
3418c1b0:	47b0      	blx	r6
3418c1b2:	4602      	mov	r2, r0
3418c1b4:	1c50      	adds	r0, r2, #1
3418c1b6:	d1c7      	bne.n	3418c148 <__sflush_r+0x30>
3418c1b8:	682b      	ldr	r3, [r5, #0]
3418c1ba:	2b00      	cmp	r3, #0
3418c1bc:	d0c4      	beq.n	3418c148 <__sflush_r+0x30>
3418c1be:	2b1d      	cmp	r3, #29
3418c1c0:	d001      	beq.n	3418c1c6 <__sflush_r+0xae>
3418c1c2:	2b16      	cmp	r3, #22
3418c1c4:	d119      	bne.n	3418c1fa <__sflush_r+0xe2>
3418c1c6:	602f      	str	r7, [r5, #0]
3418c1c8:	2000      	movs	r0, #0
3418c1ca:	e01d      	b.n	3418c208 <__sflush_r+0xf0>
3418c1cc:	690f      	ldr	r7, [r1, #16]
3418c1ce:	2f00      	cmp	r7, #0
3418c1d0:	d0fa      	beq.n	3418c1c8 <__sflush_r+0xb0>
3418c1d2:	0793      	lsls	r3, r2, #30
3418c1d4:	680e      	ldr	r6, [r1, #0]
3418c1d6:	600f      	str	r7, [r1, #0]
3418c1d8:	bf0c      	ite	eq
3418c1da:	694b      	ldreq	r3, [r1, #20]
3418c1dc:	2300      	movne	r3, #0
3418c1de:	eba6 0807 	sub.w	r8, r6, r7
3418c1e2:	608b      	str	r3, [r1, #8]
3418c1e4:	f1b8 0f00 	cmp.w	r8, #0
3418c1e8:	ddee      	ble.n	3418c1c8 <__sflush_r+0xb0>
3418c1ea:	4643      	mov	r3, r8
3418c1ec:	463a      	mov	r2, r7
3418c1ee:	6a21      	ldr	r1, [r4, #32]
3418c1f0:	4628      	mov	r0, r5
3418c1f2:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418c1f4:	47b0      	blx	r6
3418c1f6:	2800      	cmp	r0, #0
3418c1f8:	dc08      	bgt.n	3418c20c <__sflush_r+0xf4>
3418c1fa:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c1fe:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418c202:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418c206:	81a3      	strh	r3, [r4, #12]
3418c208:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418c20c:	4407      	add	r7, r0
3418c20e:	eba8 0800 	sub.w	r8, r8, r0
3418c212:	e7e7      	b.n	3418c1e4 <__sflush_r+0xcc>
3418c214:	20400001 	.word	0x20400001

3418c218 <_fflush_r>:
3418c218:	b538      	push	{r3, r4, r5, lr}
3418c21a:	690b      	ldr	r3, [r1, #16]
3418c21c:	4605      	mov	r5, r0
3418c21e:	460c      	mov	r4, r1
3418c220:	b913      	cbnz	r3, 3418c228 <_fflush_r+0x10>
3418c222:	2500      	movs	r5, #0
3418c224:	4628      	mov	r0, r5
3418c226:	bd38      	pop	{r3, r4, r5, pc}
3418c228:	b118      	cbz	r0, 3418c232 <_fflush_r+0x1a>
3418c22a:	6a03      	ldr	r3, [r0, #32]
3418c22c:	b90b      	cbnz	r3, 3418c232 <_fflush_r+0x1a>
3418c22e:	f7fe f9bb 	bl	3418a5a8 <__sinit>
3418c232:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c236:	2b00      	cmp	r3, #0
3418c238:	d0f3      	beq.n	3418c222 <_fflush_r+0xa>
3418c23a:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418c23c:	07d0      	lsls	r0, r2, #31
3418c23e:	d404      	bmi.n	3418c24a <_fflush_r+0x32>
3418c240:	0599      	lsls	r1, r3, #22
3418c242:	d402      	bmi.n	3418c24a <_fflush_r+0x32>
3418c244:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418c246:	f7fe fba8 	bl	3418a99a <__retarget_lock_acquire_recursive>
3418c24a:	4628      	mov	r0, r5
3418c24c:	4621      	mov	r1, r4
3418c24e:	f7ff ff63 	bl	3418c118 <__sflush_r>
3418c252:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418c254:	4605      	mov	r5, r0
3418c256:	07da      	lsls	r2, r3, #31
3418c258:	d4e4      	bmi.n	3418c224 <_fflush_r+0xc>
3418c25a:	89a3      	ldrh	r3, [r4, #12]
3418c25c:	059b      	lsls	r3, r3, #22
3418c25e:	d4e1      	bmi.n	3418c224 <_fflush_r+0xc>
3418c260:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418c262:	f7fe fb9b 	bl	3418a99c <__retarget_lock_release_recursive>
3418c266:	e7dd      	b.n	3418c224 <_fflush_r+0xc>

3418c268 <__swhatbuf_r>:
3418c268:	b570      	push	{r4, r5, r6, lr}
3418c26a:	460c      	mov	r4, r1
3418c26c:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418c270:	b096      	sub	sp, #88	@ 0x58
3418c272:	4615      	mov	r5, r2
3418c274:	2900      	cmp	r1, #0
3418c276:	461e      	mov	r6, r3
3418c278:	da0a      	bge.n	3418c290 <__swhatbuf_r+0x28>
3418c27a:	89a1      	ldrh	r1, [r4, #12]
3418c27c:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418c280:	d113      	bne.n	3418c2aa <__swhatbuf_r+0x42>
3418c282:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418c286:	2000      	movs	r0, #0
3418c288:	6031      	str	r1, [r6, #0]
3418c28a:	602a      	str	r2, [r5, #0]
3418c28c:	b016      	add	sp, #88	@ 0x58
3418c28e:	bd70      	pop	{r4, r5, r6, pc}
3418c290:	466a      	mov	r2, sp
3418c292:	f000 f847 	bl	3418c324 <_fstat_r>
3418c296:	2800      	cmp	r0, #0
3418c298:	dbef      	blt.n	3418c27a <__swhatbuf_r+0x12>
3418c29a:	9901      	ldr	r1, [sp, #4]
3418c29c:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418c2a0:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418c2a4:	4259      	negs	r1, r3
3418c2a6:	4159      	adcs	r1, r3
3418c2a8:	e7eb      	b.n	3418c282 <__swhatbuf_r+0x1a>
3418c2aa:	2100      	movs	r1, #0
3418c2ac:	2240      	movs	r2, #64	@ 0x40
3418c2ae:	e7ea      	b.n	3418c286 <__swhatbuf_r+0x1e>

3418c2b0 <__smakebuf_r>:
3418c2b0:	898b      	ldrh	r3, [r1, #12]
3418c2b2:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418c2b4:	079e      	lsls	r6, r3, #30
3418c2b6:	4605      	mov	r5, r0
3418c2b8:	460c      	mov	r4, r1
3418c2ba:	d507      	bpl.n	3418c2cc <__smakebuf_r+0x1c>
3418c2bc:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418c2c0:	6023      	str	r3, [r4, #0]
3418c2c2:	6123      	str	r3, [r4, #16]
3418c2c4:	2301      	movs	r3, #1
3418c2c6:	6163      	str	r3, [r4, #20]
3418c2c8:	b002      	add	sp, #8
3418c2ca:	bd70      	pop	{r4, r5, r6, pc}
3418c2cc:	ab01      	add	r3, sp, #4
3418c2ce:	466a      	mov	r2, sp
3418c2d0:	f7ff ffca 	bl	3418c268 <__swhatbuf_r>
3418c2d4:	9e00      	ldr	r6, [sp, #0]
3418c2d6:	4628      	mov	r0, r5
3418c2d8:	4631      	mov	r1, r6
3418c2da:	f7ff f9c7 	bl	3418b66c <_malloc_r>
3418c2de:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418c2e2:	b938      	cbnz	r0, 3418c2f4 <__smakebuf_r+0x44>
3418c2e4:	059a      	lsls	r2, r3, #22
3418c2e6:	d4ef      	bmi.n	3418c2c8 <__smakebuf_r+0x18>
3418c2e8:	f023 0303 	bic.w	r3, r3, #3
3418c2ec:	f043 0302 	orr.w	r3, r3, #2
3418c2f0:	81a3      	strh	r3, [r4, #12]
3418c2f2:	e7e3      	b.n	3418c2bc <__smakebuf_r+0xc>
3418c2f4:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418c2f8:	6020      	str	r0, [r4, #0]
3418c2fa:	81a3      	strh	r3, [r4, #12]
3418c2fc:	9b01      	ldr	r3, [sp, #4]
3418c2fe:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418c302:	2b00      	cmp	r3, #0
3418c304:	d0e0      	beq.n	3418c2c8 <__smakebuf_r+0x18>
3418c306:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418c30a:	4628      	mov	r0, r5
3418c30c:	f000 f81c 	bl	3418c348 <_isatty_r>
3418c310:	2800      	cmp	r0, #0
3418c312:	d0d9      	beq.n	3418c2c8 <__smakebuf_r+0x18>
3418c314:	89a3      	ldrh	r3, [r4, #12]
3418c316:	f023 0303 	bic.w	r3, r3, #3
3418c31a:	f043 0301 	orr.w	r3, r3, #1
3418c31e:	81a3      	strh	r3, [r4, #12]
3418c320:	e7d2      	b.n	3418c2c8 <__smakebuf_r+0x18>
	...

3418c324 <_fstat_r>:
3418c324:	b538      	push	{r3, r4, r5, lr}
3418c326:	2300      	movs	r3, #0
3418c328:	4d06      	ldr	r5, [pc, #24]	@ (3418c344 <_fstat_r+0x20>)
3418c32a:	4604      	mov	r4, r0
3418c32c:	4608      	mov	r0, r1
3418c32e:	4611      	mov	r1, r2
3418c330:	602b      	str	r3, [r5, #0]
3418c332:	f7fc f9a3 	bl	3418867c <_fstat>
3418c336:	1c43      	adds	r3, r0, #1
3418c338:	d102      	bne.n	3418c340 <_fstat_r+0x1c>
3418c33a:	682b      	ldr	r3, [r5, #0]
3418c33c:	b103      	cbz	r3, 3418c340 <_fstat_r+0x1c>
3418c33e:	6023      	str	r3, [r4, #0]
3418c340:	bd38      	pop	{r3, r4, r5, pc}
3418c342:	bf00      	nop
3418c344:	341cb924 	.word	0x341cb924

3418c348 <_isatty_r>:
3418c348:	b538      	push	{r3, r4, r5, lr}
3418c34a:	2300      	movs	r3, #0
3418c34c:	4d05      	ldr	r5, [pc, #20]	@ (3418c364 <_isatty_r+0x1c>)
3418c34e:	4604      	mov	r4, r0
3418c350:	4608      	mov	r0, r1
3418c352:	602b      	str	r3, [r5, #0]
3418c354:	f7fc f998 	bl	34188688 <_isatty>
3418c358:	1c43      	adds	r3, r0, #1
3418c35a:	d102      	bne.n	3418c362 <_isatty_r+0x1a>
3418c35c:	682b      	ldr	r3, [r5, #0]
3418c35e:	b103      	cbz	r3, 3418c362 <_isatty_r+0x1a>
3418c360:	6023      	str	r3, [r4, #0]
3418c362:	bd38      	pop	{r3, r4, r5, pc}
3418c364:	341cb924 	.word	0x341cb924

3418c368 <_sbrk_r>:
3418c368:	b538      	push	{r3, r4, r5, lr}
3418c36a:	2300      	movs	r3, #0
3418c36c:	4d05      	ldr	r5, [pc, #20]	@ (3418c384 <_sbrk_r+0x1c>)
3418c36e:	4604      	mov	r4, r0
3418c370:	4608      	mov	r0, r1
3418c372:	602b      	str	r3, [r5, #0]
3418c374:	f7fc f98c 	bl	34188690 <_sbrk>
3418c378:	1c43      	adds	r3, r0, #1
3418c37a:	d102      	bne.n	3418c382 <_sbrk_r+0x1a>
3418c37c:	682b      	ldr	r3, [r5, #0]
3418c37e:	b103      	cbz	r3, 3418c382 <_sbrk_r+0x1a>
3418c380:	6023      	str	r3, [r4, #0]
3418c382:	bd38      	pop	{r3, r4, r5, pc}
3418c384:	341cb924 	.word	0x341cb924

3418c388 <__assert_func>:
3418c388:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418c38a:	4614      	mov	r4, r2
3418c38c:	461a      	mov	r2, r3
3418c38e:	4b09      	ldr	r3, [pc, #36]	@ (3418c3b4 <__assert_func+0x2c>)
3418c390:	4605      	mov	r5, r0
3418c392:	681b      	ldr	r3, [r3, #0]
3418c394:	68d8      	ldr	r0, [r3, #12]
3418c396:	b14c      	cbz	r4, 3418c3ac <__assert_func+0x24>
3418c398:	4b07      	ldr	r3, [pc, #28]	@ (3418c3b8 <__assert_func+0x30>)
3418c39a:	9100      	str	r1, [sp, #0]
3418c39c:	4907      	ldr	r1, [pc, #28]	@ (3418c3bc <__assert_func+0x34>)
3418c39e:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418c3a2:	462b      	mov	r3, r5
3418c3a4:	f000 f842 	bl	3418c42c <fiprintf>
3418c3a8:	f000 f852 	bl	3418c450 <abort>
3418c3ac:	4b04      	ldr	r3, [pc, #16]	@ (3418c3c0 <__assert_func+0x38>)
3418c3ae:	461c      	mov	r4, r3
3418c3b0:	e7f3      	b.n	3418c39a <__assert_func+0x12>
3418c3b2:	bf00      	nop
3418c3b4:	341c1998 	.word	0x341c1998
3418c3b8:	3418c7ff 	.word	0x3418c7ff
3418c3bc:	3418c80c 	.word	0x3418c80c
3418c3c0:	3418c83a 	.word	0x3418c83a

3418c3c4 <_calloc_r>:
3418c3c4:	b570      	push	{r4, r5, r6, lr}
3418c3c6:	fba1 5402 	umull	r5, r4, r1, r2
3418c3ca:	b934      	cbnz	r4, 3418c3da <_calloc_r+0x16>
3418c3cc:	4629      	mov	r1, r5
3418c3ce:	f7ff f94d 	bl	3418b66c <_malloc_r>
3418c3d2:	4606      	mov	r6, r0
3418c3d4:	b928      	cbnz	r0, 3418c3e2 <_calloc_r+0x1e>
3418c3d6:	4630      	mov	r0, r6
3418c3d8:	bd70      	pop	{r4, r5, r6, pc}
3418c3da:	220c      	movs	r2, #12
3418c3dc:	2600      	movs	r6, #0
3418c3de:	6002      	str	r2, [r0, #0]
3418c3e0:	e7f9      	b.n	3418c3d6 <_calloc_r+0x12>
3418c3e2:	462a      	mov	r2, r5
3418c3e4:	4621      	mov	r1, r4
3418c3e6:	f7fe fa5b 	bl	3418a8a0 <memset>
3418c3ea:	e7f4      	b.n	3418c3d6 <_calloc_r+0x12>

3418c3ec <__ascii_mbtowc>:
3418c3ec:	b082      	sub	sp, #8
3418c3ee:	b901      	cbnz	r1, 3418c3f2 <__ascii_mbtowc+0x6>
3418c3f0:	a901      	add	r1, sp, #4
3418c3f2:	b142      	cbz	r2, 3418c406 <__ascii_mbtowc+0x1a>
3418c3f4:	b14b      	cbz	r3, 3418c40a <__ascii_mbtowc+0x1e>
3418c3f6:	7813      	ldrb	r3, [r2, #0]
3418c3f8:	600b      	str	r3, [r1, #0]
3418c3fa:	7812      	ldrb	r2, [r2, #0]
3418c3fc:	1e10      	subs	r0, r2, #0
3418c3fe:	bf18      	it	ne
3418c400:	2001      	movne	r0, #1
3418c402:	b002      	add	sp, #8
3418c404:	4770      	bx	lr
3418c406:	4610      	mov	r0, r2
3418c408:	e7fb      	b.n	3418c402 <__ascii_mbtowc+0x16>
3418c40a:	f06f 0001 	mvn.w	r0, #1
3418c40e:	e7f8      	b.n	3418c402 <__ascii_mbtowc+0x16>

3418c410 <__ascii_wctomb>:
3418c410:	4603      	mov	r3, r0
3418c412:	4608      	mov	r0, r1
3418c414:	b141      	cbz	r1, 3418c428 <__ascii_wctomb+0x18>
3418c416:	2aff      	cmp	r2, #255	@ 0xff
3418c418:	d904      	bls.n	3418c424 <__ascii_wctomb+0x14>
3418c41a:	228a      	movs	r2, #138	@ 0x8a
3418c41c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418c420:	601a      	str	r2, [r3, #0]
3418c422:	4770      	bx	lr
3418c424:	2001      	movs	r0, #1
3418c426:	700a      	strb	r2, [r1, #0]
3418c428:	4770      	bx	lr
	...

3418c42c <fiprintf>:
3418c42c:	b40e      	push	{r1, r2, r3}
3418c42e:	b503      	push	{r0, r1, lr}
3418c430:	ab03      	add	r3, sp, #12
3418c432:	4601      	mov	r1, r0
3418c434:	4805      	ldr	r0, [pc, #20]	@ (3418c44c <fiprintf+0x20>)
3418c436:	f853 2b04 	ldr.w	r2, [r3], #4
3418c43a:	6800      	ldr	r0, [r0, #0]
3418c43c:	9301      	str	r3, [sp, #4]
3418c43e:	f7ff fd57 	bl	3418bef0 <_vfiprintf_r>
3418c442:	b002      	add	sp, #8
3418c444:	f85d eb04 	ldr.w	lr, [sp], #4
3418c448:	b003      	add	sp, #12
3418c44a:	4770      	bx	lr
3418c44c:	341c1998 	.word	0x341c1998

3418c450 <abort>:
3418c450:	2006      	movs	r0, #6
3418c452:	b508      	push	{r3, lr}
3418c454:	f000 f82c 	bl	3418c4b0 <raise>
3418c458:	2001      	movs	r0, #1
3418c45a:	f7fc f8e9 	bl	34188630 <_exit>

3418c45e <_raise_r>:
3418c45e:	291f      	cmp	r1, #31
3418c460:	b538      	push	{r3, r4, r5, lr}
3418c462:	4605      	mov	r5, r0
3418c464:	460c      	mov	r4, r1
3418c466:	d904      	bls.n	3418c472 <_raise_r+0x14>
3418c468:	2316      	movs	r3, #22
3418c46a:	6003      	str	r3, [r0, #0]
3418c46c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418c470:	bd38      	pop	{r3, r4, r5, pc}
3418c472:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418c474:	b112      	cbz	r2, 3418c47c <_raise_r+0x1e>
3418c476:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418c47a:	b94b      	cbnz	r3, 3418c490 <_raise_r+0x32>
3418c47c:	4628      	mov	r0, r5
3418c47e:	f000 f831 	bl	3418c4e4 <_getpid_r>
3418c482:	4622      	mov	r2, r4
3418c484:	4601      	mov	r1, r0
3418c486:	4628      	mov	r0, r5
3418c488:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418c48c:	f000 b818 	b.w	3418c4c0 <_kill_r>
3418c490:	2b01      	cmp	r3, #1
3418c492:	d00a      	beq.n	3418c4aa <_raise_r+0x4c>
3418c494:	1c59      	adds	r1, r3, #1
3418c496:	d103      	bne.n	3418c4a0 <_raise_r+0x42>
3418c498:	2316      	movs	r3, #22
3418c49a:	6003      	str	r3, [r0, #0]
3418c49c:	2001      	movs	r0, #1
3418c49e:	e7e7      	b.n	3418c470 <_raise_r+0x12>
3418c4a0:	2100      	movs	r1, #0
3418c4a2:	4620      	mov	r0, r4
3418c4a4:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418c4a8:	4798      	blx	r3
3418c4aa:	2000      	movs	r0, #0
3418c4ac:	e7e0      	b.n	3418c470 <_raise_r+0x12>
	...

3418c4b0 <raise>:
3418c4b0:	4b02      	ldr	r3, [pc, #8]	@ (3418c4bc <raise+0xc>)
3418c4b2:	4601      	mov	r1, r0
3418c4b4:	6818      	ldr	r0, [r3, #0]
3418c4b6:	f7ff bfd2 	b.w	3418c45e <_raise_r>
3418c4ba:	bf00      	nop
3418c4bc:	341c1998 	.word	0x341c1998

3418c4c0 <_kill_r>:
3418c4c0:	b538      	push	{r3, r4, r5, lr}
3418c4c2:	2300      	movs	r3, #0
3418c4c4:	4d06      	ldr	r5, [pc, #24]	@ (3418c4e0 <_kill_r+0x20>)
3418c4c6:	4604      	mov	r4, r0
3418c4c8:	4608      	mov	r0, r1
3418c4ca:	4611      	mov	r1, r2
3418c4cc:	602b      	str	r3, [r5, #0]
3418c4ce:	f7fc f8a5 	bl	3418861c <_kill>
3418c4d2:	1c43      	adds	r3, r0, #1
3418c4d4:	d102      	bne.n	3418c4dc <_kill_r+0x1c>
3418c4d6:	682b      	ldr	r3, [r5, #0]
3418c4d8:	b103      	cbz	r3, 3418c4dc <_kill_r+0x1c>
3418c4da:	6023      	str	r3, [r4, #0]
3418c4dc:	bd38      	pop	{r3, r4, r5, pc}
3418c4de:	bf00      	nop
3418c4e0:	341cb924 	.word	0x341cb924

3418c4e4 <_getpid_r>:
3418c4e4:	f7fc b898 	b.w	34188618 <_getpid>

3418c4e8 <_init>:
3418c4e8:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418c4ea:	bf00      	nop
3418c4ec:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418c4ee:	bc08      	pop	{r3}
3418c4f0:	469e      	mov	lr, r3
3418c4f2:	4770      	bx	lr

3418c4f4 <_fini>:
3418c4f4:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418c4f6:	bf00      	nop
3418c4f8:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418c4fa:	bc08      	pop	{r3}
3418c4fc:	469e      	mov	lr, r3
3418c4fe:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

3418e5a0 <SECURE_SystemCoreClockUpdate>:
3418e5a0:	e97f e97f 	sg
3418e5a4:	f7fa ba44 	b.w	34188a30 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
