
build_board/SVM_LINEAR.elf:     file format elf32-littlearm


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
34180768:	341c8120 	.word	0x341c8120
3418076c:	00000000 	.word	0x00000000
34180770:	3418b4b8 	.word	0x3418b4b8

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341c8124 	.word	0x341c8124
3418078c:	3418b4b8 	.word	0x3418b4b8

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
34180b58:	f008 fd44 	bl	341895e4 <iprintf>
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
34180c78:	f008 fcb4 	bl	341895e4 <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f008 fca6 	bl	341895e4 <iprintf>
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
34180dd4:	f008 fc06 	bl	341895e4 <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f008 fbff 	bl	341895e4 <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f008 fbf2 	bl	341895e4 <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f008 fbe8 	bl	341895e4 <iprintf>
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
34180e48:	3418b4d0 	.word	0x3418b4d0
34180e4c:	3418b4d8 	.word	0x3418b4d8
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418b534 	.word	0x3418b534
34180e5c:	3418b550 	.word	0x3418b550
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341c8140 	.word	0x341c8140
34180e68:	3418b548 	.word	0x3418b548
34180e6c:	3418b5f4 	.word	0x3418b5f4
34180e70:	3418b63c 	.word	0x3418b63c
34180e74:	3418b5e8 	.word	0x3418b5e8

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f006 fb92 	bl	341875b0 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341cbd40 	.word	0x341cbd40

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f006 ffda 	bl	34187e54 <BSP_LED_On>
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
34180eb2:	f008 fcdd 	bl	34189870 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f008 fcd8 	bl	34189870 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f000 fe03 	bl	34181acc <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f000 fe19 	bl	34181b00 <HAL_PWREx_ControlVoltageScaling>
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
34180eea:	f000 ff67 	bl	34181dbc <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f001 fe34 	bl	34182b60 <HAL_RCC_GetClockConfig>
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
34180f2a:	f000 ff47 	bl	34181dbc <HAL_RCC_OscConfig>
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
34180f5e:	f001 fc35 	bl	341827cc <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f001 fc29 	bl	341827cc <HAL_RCC_ClockConfig>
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
3418106c:	f000 faa4 	bl	341815b8 <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f006 febb 	bl	34187df0 <BSP_LED_Init>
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
3418109c:	f000 fd10 	bl	34181ac0 <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f000 fb0b 	bl	341816cc <HAL_GPIO_Init>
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
341810de:	f006 fc7f 	bl	341879e0 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f006 fdfa 	bl	34187ce0 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f006 fe39 	bl	34187d68 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f006 fdd3 	bl	34187ca4 <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f008 fad7 	bl	341896b4 <puts>
34181106:	f001 fb11 	bl	3418272c <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f008 fa69 	bl	341895e4 <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f008 facc 	bl	341896b4 <puts>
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
34181164:	341cbd40 	.word	0x341cbd40
34181168:	52001000 	.word	0x52001000
3418116c:	3418b560 	.word	0x3418b560
34181170:	3418b56c 	.word	0x3418b56c
34181174:	3418b584 	.word	0x3418b584

34181178 <out>:
34181178:	4b03      	ldr	r3, [pc, #12]	@ (34181188 <out+0x10>)
3418117a:	eb03 0380 	add.w	r3, r3, r0, lsl #2
3418117e:	ed93 0a00 	vldr	s0, [r3]
34181182:	eeb8 0ac0 	vcvt.f32.s32	s0, s0
34181186:	4770      	bx	lr
34181188:	341cbe20 	.word	0x341cbe20

3418118c <run_cmsis>:
3418118c:	b570      	push	{r4, r5, r6, lr}
3418118e:	4c07      	ldr	r4, [pc, #28]	@ (341811ac <run_cmsis+0x20>)
34181190:	4d07      	ldr	r5, [pc, #28]	@ (341811b0 <run_cmsis+0x24>)
34181192:	4e08      	ldr	r6, [pc, #32]	@ (341811b4 <run_cmsis+0x28>)
34181194:	462a      	mov	r2, r5
34181196:	4621      	mov	r1, r4
34181198:	4807      	ldr	r0, [pc, #28]	@ (341811b8 <run_cmsis+0x2c>)
3418119a:	343c      	adds	r4, #60	@ 0x3c
3418119c:	f007 fa14 	bl	341885c8 <arm_svm_linear_predict_f16>
341811a0:	42b4      	cmp	r4, r6
341811a2:	f105 0504 	add.w	r5, r5, #4
341811a6:	d1f5      	bne.n	34181194 <run_cmsis+0x8>
341811a8:	bd70      	pop	{r4, r5, r6, pc}
341811aa:	bf00      	nop
341811ac:	341c0040 	.word	0x341c0040
341811b0:	341cbe20 	.word	0x341cbe20
341811b4:	341c2a70 	.word	0x341c2a70
341811b8:	341cbdd4 	.word	0x341cbdd4

341811bc <prepare>:
341811bc:	b570      	push	{r4, r5, r6, lr}
341811be:	f240 0300 	movw	r3, #0
341811c2:	2600      	movs	r6, #0
341811c4:	2101      	movs	r1, #1
341811c6:	221e      	movs	r2, #30
341811c8:	24b4      	movs	r4, #180	@ 0xb4
341811ca:	2502      	movs	r5, #2
341811cc:	480e      	ldr	r0, [pc, #56]	@ (34181208 <prepare+0x4c>)
341811ce:	b082      	sub	sp, #8
341811d0:	6046      	str	r6, [r0, #4]
341811d2:	8183      	strh	r3, [r0, #12]
341811d4:	4b0d      	ldr	r3, [pc, #52]	@ (3418120c <prepare+0x50>)
341811d6:	6144      	str	r4, [r0, #20]
341811d8:	ed93 0900 	vldr.16	s0, [r3]
341811dc:	61c1      	str	r1, [r0, #28]
341811de:	4b0c      	ldr	r3, [pc, #48]	@ (34181210 <prepare+0x54>)
341811e0:	6202      	str	r2, [r0, #32]
341811e2:	6245      	str	r5, [r0, #36]	@ 0x24
341811e4:	4d0b      	ldr	r5, [pc, #44]	@ (34181214 <prepare+0x58>)
341811e6:	9301      	str	r3, [sp, #4]
341811e8:	9500      	str	r5, [sp, #0]
341811ea:	4b0b      	ldr	r3, [pc, #44]	@ (34181218 <prepare+0x5c>)
341811ec:	6284      	str	r4, [r0, #40]	@ 0x28
341811ee:	480b      	ldr	r0, [pc, #44]	@ (3418121c <prepare+0x60>)
341811f0:	f007 f9d6 	bl	341885a0 <arm_svm_linear_init_f16>
341811f4:	f44f 7234 	mov.w	r2, #720	@ 0x2d0
341811f8:	21ff      	movs	r1, #255	@ 0xff
341811fa:	4809      	ldr	r0, [pc, #36]	@ (34181220 <prepare+0x64>)
341811fc:	b002      	add	sp, #8
341811fe:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34181202:	f008 bb35 	b.w	34189870 <memset>
34181206:	bf00      	nop
34181208:	341cbdec 	.word	0x341cbdec
3418120c:	341c0000 	.word	0x341c0000
34181210:	3418b634 	.word	0x3418b634
34181214:	341c0004 	.word	0x341c0004
34181218:	3418b630 	.word	0x3418b630
3418121c:	341cbdd4 	.word	0x341cbdd4
34181220:	341cbe20 	.word	0x341cbe20

34181224 <tl_svm_linear_lin_f16>:
34181224:	b084      	sub	sp, #16
34181226:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418122a:	b087      	sub	sp, #28
3418122c:	ac10      	add	r4, sp, #64	@ 0x40
3418122e:	e884 000f 	stmia.w	r4, {r0, r1, r2, r3}
34181232:	9b15      	ldr	r3, [sp, #84]	@ 0x54
34181234:	9d1f      	ldr	r5, [sp, #124]	@ 0x7c
34181236:	2b00      	cmp	r3, #0
34181238:	f8dd 9060 	ldr.w	r9, [sp, #96]	@ 0x60
3418123c:	9303      	str	r3, [sp, #12]
3418123e:	9c19      	ldr	r4, [sp, #100]	@ 0x64
34181240:	dd6f      	ble.n	34181322 <tl_svm_linear_lin_f16+0xfe>
34181242:	f04f 0800 	mov.w	r8, #0
34181246:	4647      	mov	r7, r8
34181248:	3c01      	subs	r4, #1
3418124a:	f109 33ff 	add.w	r3, r9, #4294967295	@ 0xffffffff
3418124e:	fb04 f303 	mul.w	r3, r4, r3
34181252:	9a20      	ldr	r2, [sp, #128]	@ 0x80
34181254:	991d      	ldr	r1, [sp, #116]	@ 0x74
34181256:	eb05 0343 	add.w	r3, r5, r3, lsl #1
3418125a:	ea4f 0a49 	mov.w	sl, r9, lsl #1
3418125e:	9304      	str	r3, [sp, #16]
34181260:	f1aa 0302 	sub.w	r3, sl, #2
34181264:	edd2 6900 	vldr.16	s13, [r2]
34181268:	18cb      	adds	r3, r1, r3
3418126a:	f009 0201 	and.w	r2, r9, #1
3418126e:	9e1e      	ldr	r6, [sp, #120]	@ 0x78
34181270:	ea4f 0c84 	mov.w	ip, r4, lsl #2
34181274:	9202      	str	r2, [sp, #8]
34181276:	f029 0b01 	bic.w	fp, r9, #1
3418127a:	eb05 0444 	add.w	r4, r5, r4, lsl #1
3418127e:	9305      	str	r3, [sp, #20]
34181280:	1c88      	adds	r0, r1, #2
34181282:	f240 0300 	movw	r3, #0
34181286:	f1b9 0f01 	cmp.w	r9, #1
3418128a:	ee07 3990 	vmov.f16	s15, r3
3418128e:	d928      	bls.n	341812e2 <tl_svm_linear_lin_f16+0xbe>
34181290:	f10b 0301 	add.w	r3, fp, #1
34181294:	f10b 3eff 	add.w	lr, fp, #4294967295	@ 0xffffffff
34181298:	2b01      	cmp	r3, #1
3418129a:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
3418129e:	f10e 0e01 	add.w	lr, lr, #1
341812a2:	f04f 0300 	mov.w	r3, #0
341812a6:	bf98      	it	ls
341812a8:	f04f 0e01 	movls.w	lr, #1
341812ac:	461a      	mov	r2, r3
341812ae:	f04e e001 	dls	lr, lr
341812b2:	9601      	str	r6, [sp, #4]
341812b4:	eb01 0642 	add.w	r6, r1, r2, lsl #1
341812b8:	ed96 6900 	vldr.16	s12, [r6]
341812bc:	18ee      	adds	r6, r5, r3
341812be:	ed96 7900 	vldr.16	s14, [r6]
341812c2:	eb00 0642 	add.w	r6, r0, r2, lsl #1
341812c6:	edd6 5900 	vldr.16	s11, [r6]
341812ca:	18e6      	adds	r6, r4, r3
341812cc:	eee6 7907 	vfma.f16	s15, s12, s14
341812d0:	ed96 7900 	vldr.16	s14, [r6]
341812d4:	3202      	adds	r2, #2
341812d6:	eee5 7987 	vfma.f16	s15, s11, s14
341812da:	4463      	add	r3, ip
341812dc:	f00f c017 	le	lr, 341812b4 <tl_svm_linear_lin_f16+0x90>
341812e0:	9e01      	ldr	r6, [sp, #4]
341812e2:	9b02      	ldr	r3, [sp, #8]
341812e4:	3701      	adds	r7, #1
341812e6:	b14b      	cbz	r3, 341812fc <tl_svm_linear_lin_f16+0xd8>
341812e8:	9b05      	ldr	r3, [sp, #20]
341812ea:	eb03 0348 	add.w	r3, r3, r8, lsl #1
341812ee:	ed93 6900 	vldr.16	s12, [r3]
341812f2:	9b04      	ldr	r3, [sp, #16]
341812f4:	ed93 7900 	vldr.16	s14, [r3]
341812f8:	eee6 7907 	vfma.f16	s15, s12, s14
341812fc:	ee76 79a7 	vadd.f16	s15, s13, s15
34181300:	eef2 7a67 	vcvtb.f32.f16	s15, s15
34181304:	eef5 7ac0 	vcmpe.f32	s15, #0.0
34181308:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418130c:	bfb4      	ite	lt
3418130e:	2300      	movlt	r3, #0
34181310:	2301      	movge	r3, #1
34181312:	6033      	str	r3, [r6, #0]
34181314:	9b03      	ldr	r3, [sp, #12]
34181316:	44c8      	add	r8, r9
34181318:	42bb      	cmp	r3, r7
3418131a:	4466      	add	r6, ip
3418131c:	4451      	add	r1, sl
3418131e:	4450      	add	r0, sl
34181320:	d1af      	bne.n	34181282 <tl_svm_linear_lin_f16+0x5e>
34181322:	b007      	add	sp, #28
34181324:	e8bd 4ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181328:	b004      	add	sp, #16
3418132a:	4770      	bx	lr

3418132c <run_translib>:
3418132c:	b530      	push	{r4, r5, lr}
3418132e:	b08f      	sub	sp, #60	@ 0x3c
34181330:	46ec      	mov	ip, sp
34181332:	480e      	ldr	r0, [pc, #56]	@ (3418136c <run_translib+0x40>)
34181334:	490e      	ldr	r1, [pc, #56]	@ (34181370 <run_translib+0x44>)
34181336:	4a0f      	ldr	r2, [pc, #60]	@ (34181374 <run_translib+0x48>)
34181338:	4b0f      	ldr	r3, [pc, #60]	@ (34181378 <run_translib+0x4c>)
3418133a:	e9cd 100b 	strd	r1, r0, [sp, #44]	@ 0x2c
3418133e:	e9cd 3209 	strd	r3, r2, [sp, #36]	@ 0x24
34181342:	4c0e      	ldr	r4, [pc, #56]	@ (3418137c <run_translib+0x50>)
34181344:	f104 0e10 	add.w	lr, r4, #16
34181348:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
3418134c:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
34181350:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
34181354:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
34181358:	f8de 5000 	ldr.w	r5, [lr]
3418135c:	e894 000f 	ldmia.w	r4, {r0, r1, r2, r3}
34181360:	f8cc 5000 	str.w	r5, [ip]
34181364:	f7ff ff5e 	bl	34181224 <tl_svm_linear_lin_f16>
34181368:	b00f      	add	sp, #60	@ 0x3c
3418136a:	bd30      	pop	{r4, r5, pc}
3418136c:	341c0000 	.word	0x341c0000
34181370:	341c0004 	.word	0x341c0004
34181374:	341cbe20 	.word	0x341cbe20
34181378:	341c0040 	.word	0x341c0040
3418137c:	341cbdec 	.word	0x341cbdec

34181380 <out>:
34181380:	4b03      	ldr	r3, [pc, #12]	@ (34181390 <out+0x10>)
34181382:	eb03 0380 	add.w	r3, r3, r0, lsl #2
34181386:	ed93 0a00 	vldr	s0, [r3]
3418138a:	eeb8 0ac0 	vcvt.f32.s32	s0, s0
3418138e:	4770      	bx	lr
34181390:	341cc13c 	.word	0x341cc13c

34181394 <run_cmsis>:
34181394:	b570      	push	{r4, r5, r6, lr}
34181396:	4c07      	ldr	r4, [pc, #28]	@ (341813b4 <run_cmsis+0x20>)
34181398:	4d07      	ldr	r5, [pc, #28]	@ (341813b8 <run_cmsis+0x24>)
3418139a:	4e08      	ldr	r6, [pc, #32]	@ (341813bc <run_cmsis+0x28>)
3418139c:	462a      	mov	r2, r5
3418139e:	4621      	mov	r1, r4
341813a0:	4807      	ldr	r0, [pc, #28]	@ (341813c0 <run_cmsis+0x2c>)
341813a2:	3478      	adds	r4, #120	@ 0x78
341813a4:	f007 fa92 	bl	341888cc <arm_svm_linear_predict_f32>
341813a8:	42b4      	cmp	r4, r6
341813aa:	f105 0504 	add.w	r5, r5, #4
341813ae:	d1f5      	bne.n	3418139c <run_cmsis+0x8>
341813b0:	bd70      	pop	{r4, r5, r6, pc}
341813b2:	bf00      	nop
341813b4:	341c2aec 	.word	0x341c2aec
341813b8:	341cc13c 	.word	0x341cc13c
341813bc:	341c7f4c 	.word	0x341c7f4c
341813c0:	341cc0f0 	.word	0x341cc0f0

341813c4 <prepare>:
341813c4:	b570      	push	{r4, r5, r6, lr}
341813c6:	2300      	movs	r3, #0
341813c8:	2600      	movs	r6, #0
341813ca:	2101      	movs	r1, #1
341813cc:	221e      	movs	r2, #30
341813ce:	24b4      	movs	r4, #180	@ 0xb4
341813d0:	2502      	movs	r5, #2
341813d2:	480e      	ldr	r0, [pc, #56]	@ (3418140c <prepare+0x48>)
341813d4:	b082      	sub	sp, #8
341813d6:	6046      	str	r6, [r0, #4]
341813d8:	60c3      	str	r3, [r0, #12]
341813da:	4b0d      	ldr	r3, [pc, #52]	@ (34181410 <prepare+0x4c>)
341813dc:	6144      	str	r4, [r0, #20]
341813de:	ed93 0a00 	vldr	s0, [r3]
341813e2:	61c1      	str	r1, [r0, #28]
341813e4:	4b0b      	ldr	r3, [pc, #44]	@ (34181414 <prepare+0x50>)
341813e6:	6202      	str	r2, [r0, #32]
341813e8:	6245      	str	r5, [r0, #36]	@ 0x24
341813ea:	4d0b      	ldr	r5, [pc, #44]	@ (34181418 <prepare+0x54>)
341813ec:	9301      	str	r3, [sp, #4]
341813ee:	9500      	str	r5, [sp, #0]
341813f0:	4b0a      	ldr	r3, [pc, #40]	@ (3418141c <prepare+0x58>)
341813f2:	6284      	str	r4, [r0, #40]	@ 0x28
341813f4:	480a      	ldr	r0, [pc, #40]	@ (34181420 <prepare+0x5c>)
341813f6:	f007 f8dd 	bl	341885b4 <arm_svm_linear_init_f32>
341813fa:	f44f 7234 	mov.w	r2, #720	@ 0x2d0
341813fe:	21ff      	movs	r1, #255	@ 0xff
34181400:	4808      	ldr	r0, [pc, #32]	@ (34181424 <prepare+0x60>)
34181402:	b002      	add	sp, #8
34181404:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34181408:	f008 ba32 	b.w	34189870 <memset>
3418140c:	341cc108 	.word	0x341cc108
34181410:	341c2a70 	.word	0x341c2a70
34181414:	3418b678 	.word	0x3418b678
34181418:	341c2a74 	.word	0x341c2a74
3418141c:	3418b674 	.word	0x3418b674
34181420:	341cc0f0 	.word	0x341cc0f0
34181424:	341cc13c 	.word	0x341cc13c

34181428 <tl_svm_linear_lin_f32>:
34181428:	b084      	sub	sp, #16
3418142a:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418142e:	b083      	sub	sp, #12
34181430:	ac0c      	add	r4, sp, #48	@ 0x30
34181432:	e884 000f 	stmia.w	r4, {r0, r1, r2, r3}
34181436:	f8dd 9044 	ldr.w	r9, [sp, #68]	@ 0x44
3418143a:	f8dd 8064 	ldr.w	r8, [sp, #100]	@ 0x64
3418143e:	f1b9 0f00 	cmp.w	r9, #0
34181442:	9f14      	ldr	r7, [sp, #80]	@ 0x50
34181444:	9b15      	ldr	r3, [sp, #84]	@ 0x54
34181446:	dd55      	ble.n	341814f4 <tl_svm_linear_lin_f32+0xcc>
34181448:	2400      	movs	r4, #0
3418144a:	f103 3cff 	add.w	ip, r3, #4294967295	@ 0xffffffff
3418144e:	9b1c      	ldr	r3, [sp, #112]	@ 0x70
34181450:	4626      	mov	r6, r4
34181452:	edd3 6a00 	vldr	s13, [r3]
34181456:	f027 0301 	bic.w	r3, r7, #1
3418145a:	2b00      	cmp	r3, #0
3418145c:	bf08      	it	eq
3418145e:	f04f 0a01 	moveq.w	sl, #1
34181462:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
34181466:	ea4f 0353 	mov.w	r3, r3, lsr #1
3418146a:	f107 3bff 	add.w	fp, r7, #4294967295	@ 0xffffffff
3418146e:	fb0c fb0b 	mul.w	fp, ip, fp
34181472:	f103 0301 	add.w	r3, r3, #1
34181476:	bf18      	it	ne
34181478:	469a      	movne	sl, r3
3418147a:	f007 0301 	and.w	r3, r7, #1
3418147e:	9301      	str	r3, [sp, #4]
34181480:	9b1b      	ldr	r3, [sp, #108]	@ 0x6c
34181482:	9d1a      	ldr	r5, [sp, #104]	@ 0x68
34181484:	ea4f 008c 	mov.w	r0, ip, lsl #2
34181488:	eb03 0b8b 	add.w	fp, r3, fp, lsl #2
3418148c:	ea4f 0ccc 	mov.w	ip, ip, lsl #3
34181490:	2f01      	cmp	r7, #1
34181492:	eddf 7a20 	vldr	s15, [pc, #128]	@ 34181514 <tl_svm_linear_lin_f32+0xec>
34181496:	d915      	bls.n	341814c4 <tl_svm_linear_lin_f32+0x9c>
34181498:	f04a e001 	dls	lr, sl
3418149c:	9a1b      	ldr	r2, [sp, #108]	@ 0x6c
3418149e:	eb08 0384 	add.w	r3, r8, r4, lsl #2
341814a2:	edd3 5a00 	vldr	s11, [r3]
341814a6:	ed92 6a00 	vldr	s12, [r2]
341814aa:	1811      	adds	r1, r2, r0
341814ac:	ed93 5a01 	vldr	s10, [r3, #4]
341814b0:	ed91 7a00 	vldr	s14, [r1]
341814b4:	eee5 7a86 	vfma.f32	s15, s11, s12
341814b8:	3308      	adds	r3, #8
341814ba:	eee5 7a07 	vfma.f32	s15, s10, s14
341814be:	4462      	add	r2, ip
341814c0:	f00f c811 	le	lr, 341814a2 <tl_svm_linear_lin_f32+0x7a>
341814c4:	9b01      	ldr	r3, [sp, #4]
341814c6:	3601      	adds	r6, #1
341814c8:	443c      	add	r4, r7
341814ca:	b13b      	cbz	r3, 341814dc <tl_svm_linear_lin_f32+0xb4>
341814cc:	eb08 0384 	add.w	r3, r8, r4, lsl #2
341814d0:	ed9b 7a00 	vldr	s14, [fp]
341814d4:	ed13 6a01 	vldr	s12, [r3, #-4]
341814d8:	eee6 7a07 	vfma.f32	s15, s12, s14
341814dc:	ee76 7aa7 	vadd.f32	s15, s13, s15
341814e0:	eef5 7ac0 	vcmpe.f32	s15, #0.0
341814e4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341814e8:	db09      	blt.n	341814fe <tl_svm_linear_lin_f32+0xd6>
341814ea:	2301      	movs	r3, #1
341814ec:	45b1      	cmp	r9, r6
341814ee:	602b      	str	r3, [r5, #0]
341814f0:	4405      	add	r5, r0
341814f2:	d1cd      	bne.n	34181490 <tl_svm_linear_lin_f32+0x68>
341814f4:	b003      	add	sp, #12
341814f6:	e8bd 4ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341814fa:	b004      	add	sp, #16
341814fc:	4770      	bx	lr
341814fe:	2300      	movs	r3, #0
34181500:	45b1      	cmp	r9, r6
34181502:	602b      	str	r3, [r5, #0]
34181504:	4405      	add	r5, r0
34181506:	d1c3      	bne.n	34181490 <tl_svm_linear_lin_f32+0x68>
34181508:	b003      	add	sp, #12
3418150a:	e8bd 4ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418150e:	b004      	add	sp, #16
34181510:	4770      	bx	lr
34181512:	bf00      	nop
34181514:	00000000 	.word	0x00000000

34181518 <run_translib>:
34181518:	b530      	push	{r4, r5, lr}
3418151a:	b08f      	sub	sp, #60	@ 0x3c
3418151c:	46ec      	mov	ip, sp
3418151e:	480e      	ldr	r0, [pc, #56]	@ (34181558 <run_translib+0x40>)
34181520:	490e      	ldr	r1, [pc, #56]	@ (3418155c <run_translib+0x44>)
34181522:	4a0f      	ldr	r2, [pc, #60]	@ (34181560 <run_translib+0x48>)
34181524:	4b0f      	ldr	r3, [pc, #60]	@ (34181564 <run_translib+0x4c>)
34181526:	e9cd 100b 	strd	r1, r0, [sp, #44]	@ 0x2c
3418152a:	e9cd 3209 	strd	r3, r2, [sp, #36]	@ 0x24
3418152e:	4c0e      	ldr	r4, [pc, #56]	@ (34181568 <run_translib+0x50>)
34181530:	f104 0e10 	add.w	lr, r4, #16
34181534:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
34181538:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
3418153c:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
34181540:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
34181544:	f8de 5000 	ldr.w	r5, [lr]
34181548:	e894 000f 	ldmia.w	r4, {r0, r1, r2, r3}
3418154c:	f8cc 5000 	str.w	r5, [ip]
34181550:	f7ff ff6a 	bl	34181428 <tl_svm_linear_lin_f32>
34181554:	b00f      	add	sp, #60	@ 0x3c
34181556:	bd30      	pop	{r4, r5, pc}
34181558:	341c2a70 	.word	0x341c2a70
3418155c:	341c2a74 	.word	0x341c2a74
34181560:	341cc13c 	.word	0x341cc13c
34181564:	341c2aec 	.word	0x341c2aec
34181568:	341cc108 	.word	0x341cc108

3418156c <HAL_InitTick>:
3418156c:	b538      	push	{r3, r4, r5, lr}
3418156e:	4b0f      	ldr	r3, [pc, #60]	@ (341815ac <HAL_InitTick+0x40>)
34181570:	781b      	ldrb	r3, [r3, #0]
34181572:	b90b      	cbnz	r3, 34181578 <HAL_InitTick+0xc>
34181574:	2001      	movs	r0, #1
34181576:	bd38      	pop	{r3, r4, r5, pc}
34181578:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
3418157c:	fbb2 f3f3 	udiv	r3, r2, r3
34181580:	490b      	ldr	r1, [pc, #44]	@ (341815b0 <HAL_InitTick+0x44>)
34181582:	4605      	mov	r5, r0
34181584:	6808      	ldr	r0, [r1, #0]
34181586:	fbb0 f0f3 	udiv	r0, r0, r3
3418158a:	f000 f885 	bl	34181698 <HAL_SYSTICK_Config>
3418158e:	4604      	mov	r4, r0
34181590:	2800      	cmp	r0, #0
34181592:	d1ef      	bne.n	34181574 <HAL_InitTick+0x8>
34181594:	2d0f      	cmp	r5, #15
34181596:	d8ed      	bhi.n	34181574 <HAL_InitTick+0x8>
34181598:	4602      	mov	r2, r0
3418159a:	4629      	mov	r1, r5
3418159c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341815a0:	f000 f840 	bl	34181624 <HAL_NVIC_SetPriority>
341815a4:	4b03      	ldr	r3, [pc, #12]	@ (341815b4 <HAL_InitTick+0x48>)
341815a6:	4620      	mov	r0, r4
341815a8:	601d      	str	r5, [r3, #0]
341815aa:	bd38      	pop	{r3, r4, r5, pc}
341815ac:	341c7f4c 	.word	0x341c7f4c
341815b0:	341c7f54 	.word	0x341c7f54
341815b4:	341c7f50 	.word	0x341c7f50

341815b8 <HAL_Init>:
341815b8:	2003      	movs	r0, #3
341815ba:	b510      	push	{r4, lr}
341815bc:	f000 f820 	bl	34181600 <HAL_NVIC_SetPriorityGrouping>
341815c0:	f006 fdd4 	bl	3418816c <SystemCoreClockUpdate>
341815c4:	200f      	movs	r0, #15
341815c6:	f7ff ffd1 	bl	3418156c <HAL_InitTick>
341815ca:	b110      	cbz	r0, 341815d2 <HAL_Init+0x1a>
341815cc:	2401      	movs	r4, #1
341815ce:	4620      	mov	r0, r4
341815d0:	bd10      	pop	{r4, pc}
341815d2:	4604      	mov	r4, r0
341815d4:	f006 fc4e 	bl	34187e74 <HAL_MspInit>
341815d8:	4620      	mov	r0, r4
341815da:	bd10      	pop	{r4, pc}

341815dc <HAL_IncTick>:
341815dc:	4a03      	ldr	r2, [pc, #12]	@ (341815ec <HAL_IncTick+0x10>)
341815de:	4b04      	ldr	r3, [pc, #16]	@ (341815f0 <HAL_IncTick+0x14>)
341815e0:	6811      	ldr	r1, [r2, #0]
341815e2:	781b      	ldrb	r3, [r3, #0]
341815e4:	440b      	add	r3, r1
341815e6:	6013      	str	r3, [r2, #0]
341815e8:	4770      	bx	lr
341815ea:	bf00      	nop
341815ec:	341cc40c 	.word	0x341cc40c
341815f0:	341c7f4c 	.word	0x341c7f4c

341815f4 <HAL_GetTick>:
341815f4:	4b01      	ldr	r3, [pc, #4]	@ (341815fc <HAL_GetTick+0x8>)
341815f6:	6818      	ldr	r0, [r3, #0]
341815f8:	4770      	bx	lr
341815fa:	bf00      	nop
341815fc:	341cc40c 	.word	0x341cc40c

34181600 <HAL_NVIC_SetPriorityGrouping>:
34181600:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
34181604:	4906      	ldr	r1, [pc, #24]	@ (34181620 <HAL_NVIC_SetPriorityGrouping+0x20>)
34181606:	0203      	lsls	r3, r0, #8
34181608:	68ca      	ldr	r2, [r1, #12]
3418160a:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
3418160e:	ea02 020c 	and.w	r2, r2, ip
34181612:	4313      	orrs	r3, r2
34181614:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
34181618:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
3418161c:	60cb      	str	r3, [r1, #12]
3418161e:	4770      	bx	lr
34181620:	e000ed00 	.word	0xe000ed00

34181624 <HAL_NVIC_SetPriority>:
34181624:	4b1a      	ldr	r3, [pc, #104]	@ (34181690 <HAL_NVIC_SetPriority+0x6c>)
34181626:	b510      	push	{r4, lr}
34181628:	68db      	ldr	r3, [r3, #12]
3418162a:	f3c3 2302 	ubfx	r3, r3, #8, #3
3418162e:	f1c3 0e07 	rsb	lr, r3, #7
34181632:	f1be 0f04 	cmp.w	lr, #4
34181636:	f103 0404 	add.w	r4, r3, #4
3418163a:	bf28      	it	cs
3418163c:	f04f 0e04 	movcs.w	lr, #4
34181640:	2c06      	cmp	r4, #6
34181642:	d91b      	bls.n	3418167c <HAL_NVIC_SetPriority+0x58>
34181644:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
34181648:	f1a3 0c03 	sub.w	ip, r3, #3
3418164c:	fa04 f30c 	lsl.w	r3, r4, ip
34181650:	ea22 0203 	bic.w	r2, r2, r3
34181654:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
34181658:	fa03 f30e 	lsl.w	r3, r3, lr
3418165c:	ea21 0303 	bic.w	r3, r1, r3
34181660:	fa03 f30c 	lsl.w	r3, r3, ip
34181664:	4313      	orrs	r3, r2
34181666:	011b      	lsls	r3, r3, #4
34181668:	2800      	cmp	r0, #0
3418166a:	b2db      	uxtb	r3, r3
3418166c:	db09      	blt.n	34181682 <HAL_NVIC_SetPriority+0x5e>
3418166e:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
34181672:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
34181676:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
3418167a:	bd10      	pop	{r4, pc}
3418167c:	2200      	movs	r2, #0
3418167e:	4694      	mov	ip, r2
34181680:	e7e8      	b.n	34181654 <HAL_NVIC_SetPriority+0x30>
34181682:	4a04      	ldr	r2, [pc, #16]	@ (34181694 <HAL_NVIC_SetPriority+0x70>)
34181684:	f000 000f 	and.w	r0, r0, #15
34181688:	4402      	add	r2, r0
3418168a:	7613      	strb	r3, [r2, #24]
3418168c:	bd10      	pop	{r4, pc}
3418168e:	bf00      	nop
34181690:	e000ed00 	.word	0xe000ed00
34181694:	e000ecfc 	.word	0xe000ecfc

34181698 <HAL_SYSTICK_Config>:
34181698:	3801      	subs	r0, #1
3418169a:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
3418169e:	d301      	bcc.n	341816a4 <HAL_SYSTICK_Config+0xc>
341816a0:	2001      	movs	r0, #1
341816a2:	4770      	bx	lr
341816a4:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
341816a8:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
341816ac:	2200      	movs	r2, #0
341816ae:	2107      	movs	r1, #7
341816b0:	b410      	push	{r4}
341816b2:	4c05      	ldr	r4, [pc, #20]	@ (341816c8 <HAL_SYSTICK_Config+0x30>)
341816b4:	6158      	str	r0, [r3, #20]
341816b6:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
341816ba:	4610      	mov	r0, r2
341816bc:	619a      	str	r2, [r3, #24]
341816be:	f85d 4b04 	ldr.w	r4, [sp], #4
341816c2:	6119      	str	r1, [r3, #16]
341816c4:	4770      	bx	lr
341816c6:	bf00      	nop
341816c8:	e000ed00 	.word	0xe000ed00

341816cc <HAL_GPIO_Init>:
341816cc:	680b      	ldr	r3, [r1, #0]
341816ce:	2b00      	cmp	r3, #0
341816d0:	f000 81d1 	beq.w	34181a76 <HAL_GPIO_Init+0x3aa>
341816d4:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341816d8:	4a81      	ldr	r2, [pc, #516]	@ (341818e0 <HAL_GPIO_Init+0x214>)
341816da:	b083      	sub	sp, #12
341816dc:	4290      	cmp	r0, r2
341816de:	f04f 0200 	mov.w	r2, #0
341816e2:	f000 80f9 	beq.w	341818d8 <HAL_GPIO_Init+0x20c>
341816e6:	f04f 0b01 	mov.w	fp, #1
341816ea:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 341818ec <HAL_GPIO_Init+0x220>
341816ee:	9100      	str	r1, [sp, #0]
341816f0:	fa0b fc02 	lsl.w	ip, fp, r2
341816f4:	ea1c 0903 	ands.w	r9, ip, r3
341816f8:	f000 80a3 	beq.w	34181842 <HAL_GPIO_Init+0x176>
341816fc:	9900      	ldr	r1, [sp, #0]
341816fe:	0054      	lsls	r4, r2, #1
34181700:	684d      	ldr	r5, [r1, #4]
34181702:	2103      	movs	r1, #3
34181704:	f005 0703 	and.w	r7, r5, #3
34181708:	fa01 f604 	lsl.w	r6, r1, r4
3418170c:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
34181710:	9900      	ldr	r1, [sp, #0]
34181712:	f1be 0f01 	cmp.w	lr, #1
34181716:	ea6f 0606 	mvn.w	r6, r6
3418171a:	f8d1 a008 	ldr.w	sl, [r1, #8]
3418171e:	f240 8098 	bls.w	34181852 <HAL_GPIO_Init+0x186>
34181722:	2f03      	cmp	r7, #3
34181724:	d102      	bne.n	3418172c <HAL_GPIO_Init+0x60>
34181726:	f1ba 0f01 	cmp.w	sl, #1
3418172a:	d009      	beq.n	34181740 <HAL_GPIO_Init+0x74>
3418172c:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34181730:	fa0a fa04 	lsl.w	sl, sl, r4
34181734:	ea0c 0c06 	and.w	ip, ip, r6
34181738:	ea4a 0a0c 	orr.w	sl, sl, ip
3418173c:	f8c0 a00c 	str.w	sl, [r0, #12]
34181740:	fa07 f404 	lsl.w	r4, r7, r4
34181744:	6807      	ldr	r7, [r0, #0]
34181746:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
3418174a:	ea06 0607 	and.w	r6, r6, r7
3418174e:	ea44 0406 	orr.w	r4, r4, r6
34181752:	6004      	str	r4, [r0, #0]
34181754:	d075      	beq.n	34181842 <HAL_GPIO_Init+0x176>
34181756:	210f      	movs	r1, #15
34181758:	f022 0403 	bic.w	r4, r2, #3
3418175c:	f002 0703 	and.w	r7, r2, #3
34181760:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34181764:	00ff      	lsls	r7, r7, #3
34181766:	fa01 fc07 	lsl.w	ip, r1, r7
3418176a:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
3418176e:	495d      	ldr	r1, [pc, #372]	@ (341818e4 <HAL_GPIO_Init+0x218>)
34181770:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34181772:	4288      	cmp	r0, r1
34181774:	ea26 060c 	bic.w	r6, r6, ip
34181778:	f000 80a8 	beq.w	341818cc <HAL_GPIO_Init+0x200>
3418177c:	495a      	ldr	r1, [pc, #360]	@ (341818e8 <HAL_GPIO_Init+0x21c>)
3418177e:	4288      	cmp	r0, r1
34181780:	d033      	beq.n	341817ea <HAL_GPIO_Init+0x11e>
34181782:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 341818f0 <HAL_GPIO_Init+0x224>
34181786:	4560      	cmp	r0, ip
34181788:	f000 816f 	beq.w	34181a6a <HAL_GPIO_Init+0x39e>
3418178c:	f8df c164 	ldr.w	ip, [pc, #356]	@ 341818f4 <HAL_GPIO_Init+0x228>
34181790:	4560      	cmp	r0, ip
34181792:	f000 8171 	beq.w	34181a78 <HAL_GPIO_Init+0x3ac>
34181796:	f8df c160 	ldr.w	ip, [pc, #352]	@ 341818f8 <HAL_GPIO_Init+0x22c>
3418179a:	4560      	cmp	r0, ip
3418179c:	f000 815f 	beq.w	34181a5e <HAL_GPIO_Init+0x392>
341817a0:	f8df c158 	ldr.w	ip, [pc, #344]	@ 341818fc <HAL_GPIO_Init+0x230>
341817a4:	4560      	cmp	r0, ip
341817a6:	f000 8173 	beq.w	34181a90 <HAL_GPIO_Init+0x3c4>
341817aa:	f8df c154 	ldr.w	ip, [pc, #340]	@ 34181900 <HAL_GPIO_Init+0x234>
341817ae:	4560      	cmp	r0, ip
341817b0:	f000 8174 	beq.w	34181a9c <HAL_GPIO_Init+0x3d0>
341817b4:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 34181904 <HAL_GPIO_Init+0x238>
341817b8:	4560      	cmp	r0, ip
341817ba:	f000 8175 	beq.w	34181aa8 <HAL_GPIO_Init+0x3dc>
341817be:	f8df c148 	ldr.w	ip, [pc, #328]	@ 34181908 <HAL_GPIO_Init+0x23c>
341817c2:	4560      	cmp	r0, ip
341817c4:	f000 815e 	beq.w	34181a84 <HAL_GPIO_Init+0x3b8>
341817c8:	f8df c140 	ldr.w	ip, [pc, #320]	@ 3418190c <HAL_GPIO_Init+0x240>
341817cc:	4560      	cmp	r0, ip
341817ce:	f000 8171 	beq.w	34181ab4 <HAL_GPIO_Init+0x3e8>
341817d2:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 34181910 <HAL_GPIO_Init+0x244>
341817d6:	4560      	cmp	r0, ip
341817d8:	bf0c      	ite	eq
341817da:	f04f 0c0b 	moveq.w	ip, #11
341817de:	f04f 0c10 	movne.w	ip, #16
341817e2:	fa0c f707 	lsl.w	r7, ip, r7
341817e6:	433e      	orrs	r6, r7
341817e8:	e004      	b.n	341817f4 <HAL_GPIO_Init+0x128>
341817ea:	f04f 0c02 	mov.w	ip, #2
341817ee:	fa0c f707 	lsl.w	r7, ip, r7
341817f2:	433e      	orrs	r6, r7
341817f4:	6626      	str	r6, [r4, #96]	@ 0x60
341817f6:	ea6f 0609 	mvn.w	r6, r9
341817fa:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
341817fe:	03ef      	lsls	r7, r5, #15
34181800:	bf54      	ite	pl
34181802:	4034      	andpl	r4, r6
34181804:	ea49 0404 	orrmi.w	r4, r9, r4
34181808:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
3418180c:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181810:	03a9      	lsls	r1, r5, #14
34181812:	bf54      	ite	pl
34181814:	4034      	andpl	r4, r6
34181816:	ea49 0404 	orrmi.w	r4, r9, r4
3418181a:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
3418181e:	f8d8 4000 	ldr.w	r4, [r8]
34181822:	02ef      	lsls	r7, r5, #11
34181824:	bf54      	ite	pl
34181826:	4034      	andpl	r4, r6
34181828:	ea49 0404 	orrmi.w	r4, r9, r4
3418182c:	f8c8 4000 	str.w	r4, [r8]
34181830:	f8d8 4004 	ldr.w	r4, [r8, #4]
34181834:	02a9      	lsls	r1, r5, #10
34181836:	bf54      	ite	pl
34181838:	4034      	andpl	r4, r6
3418183a:	ea49 0404 	orrmi.w	r4, r9, r4
3418183e:	f8c8 4004 	str.w	r4, [r8, #4]
34181842:	3201      	adds	r2, #1
34181844:	fa33 f402 	lsrs.w	r4, r3, r2
34181848:	f47f af52 	bne.w	341816f0 <HAL_GPIO_Init+0x24>
3418184c:	b003      	add	sp, #12
3418184e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181852:	f8d0 e008 	ldr.w	lr, [r0, #8]
34181856:	68c9      	ldr	r1, [r1, #12]
34181858:	ea0e 0e06 	and.w	lr, lr, r6
3418185c:	40a1      	lsls	r1, r4
3418185e:	ea41 0e0e 	orr.w	lr, r1, lr
34181862:	f8c0 e008 	str.w	lr, [r0, #8]
34181866:	f8d0 e004 	ldr.w	lr, [r0, #4]
3418186a:	fa0a fa04 	lsl.w	sl, sl, r4
3418186e:	ea2e 0e0c 	bic.w	lr, lr, ip
34181872:	f3c5 1c00 	ubfx	ip, r5, #4, #1
34181876:	fa0c fc02 	lsl.w	ip, ip, r2
3418187a:	ea4c 0c0e 	orr.w	ip, ip, lr
3418187e:	f8c0 c004 	str.w	ip, [r0, #4]
34181882:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34181886:	2f02      	cmp	r7, #2
34181888:	ea0c 0c06 	and.w	ip, ip, r6
3418188c:	ea4a 0a0c 	orr.w	sl, sl, ip
34181890:	f8c0 a00c 	str.w	sl, [r0, #12]
34181894:	f47f af54 	bne.w	34181740 <HAL_GPIO_Init+0x74>
34181898:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
3418189c:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
341818a0:	f8de 1020 	ldr.w	r1, [lr, #32]
341818a4:	f002 0c07 	and.w	ip, r2, #7
341818a8:	9101      	str	r1, [sp, #4]
341818aa:	9900      	ldr	r1, [sp, #0]
341818ac:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
341818b0:	6909      	ldr	r1, [r1, #16]
341818b2:	fa01 fa0c 	lsl.w	sl, r1, ip
341818b6:	210f      	movs	r1, #15
341818b8:	fa01 fc0c 	lsl.w	ip, r1, ip
341818bc:	9901      	ldr	r1, [sp, #4]
341818be:	ea21 0c0c 	bic.w	ip, r1, ip
341818c2:	ea4a 0a0c 	orr.w	sl, sl, ip
341818c6:	f8ce a020 	str.w	sl, [lr, #32]
341818ca:	e739      	b.n	34181740 <HAL_GPIO_Init+0x74>
341818cc:	f04f 0c01 	mov.w	ip, #1
341818d0:	fa0c f707 	lsl.w	r7, ip, r7
341818d4:	433e      	orrs	r6, r7
341818d6:	e78d      	b.n	341817f4 <HAL_GPIO_Init+0x128>
341818d8:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 341818ec <HAL_GPIO_Init+0x220>
341818dc:	e062      	b.n	341819a4 <HAL_GPIO_Init+0x2d8>
341818de:	bf00      	nop
341818e0:	56020000 	.word	0x56020000
341818e4:	56020400 	.word	0x56020400
341818e8:	56020800 	.word	0x56020800
341818ec:	56025000 	.word	0x56025000
341818f0:	56020c00 	.word	0x56020c00
341818f4:	56021000 	.word	0x56021000
341818f8:	56021400 	.word	0x56021400
341818fc:	56021800 	.word	0x56021800
34181900:	56021c00 	.word	0x56021c00
34181904:	56023400 	.word	0x56023400
34181908:	56023800 	.word	0x56023800
3418190c:	56023c00 	.word	0x56023c00
34181910:	56024000 	.word	0x56024000
34181914:	2c03      	cmp	r4, #3
34181916:	d101      	bne.n	3418191c <HAL_GPIO_Init+0x250>
34181918:	2e01      	cmp	r6, #1
3418191a:	d006      	beq.n	3418192a <HAL_GPIO_Init+0x25e>
3418191c:	68c5      	ldr	r5, [r0, #12]
3418191e:	fa06 f60e 	lsl.w	r6, r6, lr
34181922:	ea0c 0505 	and.w	r5, ip, r5
34181926:	432e      	orrs	r6, r5
34181928:	60c6      	str	r6, [r0, #12]
3418192a:	6805      	ldr	r5, [r0, #0]
3418192c:	fa04 f40e 	lsl.w	r4, r4, lr
34181930:	ea05 050c 	and.w	r5, r5, ip
34181934:	432c      	orrs	r4, r5
34181936:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
3418193a:	6004      	str	r4, [r0, #0]
3418193c:	d02d      	beq.n	3418199a <HAL_GPIO_Init+0x2ce>
3418193e:	260f      	movs	r6, #15
34181940:	f022 0403 	bic.w	r4, r2, #3
34181944:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34181948:	f002 0503 	and.w	r5, r2, #3
3418194c:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
34181950:	00ed      	lsls	r5, r5, #3
34181952:	fa06 f505 	lsl.w	r5, r6, r5
34181956:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34181958:	ea26 0505 	bic.w	r5, r6, r5
3418195c:	6625      	str	r5, [r4, #96]	@ 0x60
3418195e:	03fe      	lsls	r6, r7, #15
34181960:	ea6f 0509 	mvn.w	r5, r9
34181964:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34181968:	d476      	bmi.n	34181a58 <HAL_GPIO_Init+0x38c>
3418196a:	402c      	ands	r4, r5
3418196c:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34181970:	03be      	lsls	r6, r7, #14
34181972:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181976:	d46c      	bmi.n	34181a52 <HAL_GPIO_Init+0x386>
34181978:	402c      	ands	r4, r5
3418197a:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
3418197e:	02fe      	lsls	r6, r7, #11
34181980:	f8d8 4000 	ldr.w	r4, [r8]
34181984:	d462      	bmi.n	34181a4c <HAL_GPIO_Init+0x380>
34181986:	402c      	ands	r4, r5
34181988:	f8c8 4000 	str.w	r4, [r8]
3418198c:	02be      	lsls	r6, r7, #10
3418198e:	f8d8 4004 	ldr.w	r4, [r8, #4]
34181992:	d458      	bmi.n	34181a46 <HAL_GPIO_Init+0x37a>
34181994:	402c      	ands	r4, r5
34181996:	f8c8 4004 	str.w	r4, [r8, #4]
3418199a:	3201      	adds	r2, #1
3418199c:	fa33 f402 	lsrs.w	r4, r3, r2
341819a0:	f43f af54 	beq.w	3418184c <HAL_GPIO_Init+0x180>
341819a4:	2401      	movs	r4, #1
341819a6:	fa04 f502 	lsl.w	r5, r4, r2
341819aa:	ea13 0905 	ands.w	r9, r3, r5
341819ae:	d0f4      	beq.n	3418199a <HAL_GPIO_Init+0x2ce>
341819b0:	2603      	movs	r6, #3
341819b2:	684f      	ldr	r7, [r1, #4]
341819b4:	fa02 fe04 	lsl.w	lr, r2, r4
341819b8:	f007 0403 	and.w	r4, r7, #3
341819bc:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
341819c0:	fa06 fc0e 	lsl.w	ip, r6, lr
341819c4:	f1ba 0f01 	cmp.w	sl, #1
341819c8:	ea6f 0c0c 	mvn.w	ip, ip
341819cc:	688e      	ldr	r6, [r1, #8]
341819ce:	d8a1      	bhi.n	34181914 <HAL_GPIO_Init+0x248>
341819d0:	fa06 f60e 	lsl.w	r6, r6, lr
341819d4:	f8d0 b008 	ldr.w	fp, [r0, #8]
341819d8:	9600      	str	r6, [sp, #0]
341819da:	68ce      	ldr	r6, [r1, #12]
341819dc:	ea0c 0b0b 	and.w	fp, ip, fp
341819e0:	fa06 fa0e 	lsl.w	sl, r6, lr
341819e4:	ea4a 0a0b 	orr.w	sl, sl, fp
341819e8:	f8c0 a008 	str.w	sl, [r0, #8]
341819ec:	f8d0 a004 	ldr.w	sl, [r0, #4]
341819f0:	9e00      	ldr	r6, [sp, #0]
341819f2:	ea2a 0a05 	bic.w	sl, sl, r5
341819f6:	f3c7 1500 	ubfx	r5, r7, #4, #1
341819fa:	4095      	lsls	r5, r2
341819fc:	ea45 050a 	orr.w	r5, r5, sl
34181a00:	6045      	str	r5, [r0, #4]
34181a02:	68c5      	ldr	r5, [r0, #12]
34181a04:	2c02      	cmp	r4, #2
34181a06:	ea0c 0505 	and.w	r5, ip, r5
34181a0a:	ea46 0605 	orr.w	r6, r6, r5
34181a0e:	60c6      	str	r6, [r0, #12]
34181a10:	d18b      	bne.n	3418192a <HAL_GPIO_Init+0x25e>
34181a12:	690d      	ldr	r5, [r1, #16]
34181a14:	f002 0a07 	and.w	sl, r2, #7
34181a18:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
34181a1c:	fa05 f50a 	lsl.w	r5, r5, sl
34181a20:	9500      	str	r5, [sp, #0]
34181a22:	250f      	movs	r5, #15
34181a24:	08d6      	lsrs	r6, r2, #3
34181a26:	00b6      	lsls	r6, r6, #2
34181a28:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
34181a2c:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
34181a30:	f8d6 b020 	ldr.w	fp, [r6, #32]
34181a34:	fa05 fa0a 	lsl.w	sl, r5, sl
34181a38:	9d00      	ldr	r5, [sp, #0]
34181a3a:	ea2b 0b0a 	bic.w	fp, fp, sl
34181a3e:	ea45 050b 	orr.w	r5, r5, fp
34181a42:	6235      	str	r5, [r6, #32]
34181a44:	e771      	b.n	3418192a <HAL_GPIO_Init+0x25e>
34181a46:	ea49 0404 	orr.w	r4, r9, r4
34181a4a:	e7a4      	b.n	34181996 <HAL_GPIO_Init+0x2ca>
34181a4c:	ea44 0409 	orr.w	r4, r4, r9
34181a50:	e79a      	b.n	34181988 <HAL_GPIO_Init+0x2bc>
34181a52:	ea44 0409 	orr.w	r4, r4, r9
34181a56:	e790      	b.n	3418197a <HAL_GPIO_Init+0x2ae>
34181a58:	ea44 0409 	orr.w	r4, r4, r9
34181a5c:	e786      	b.n	3418196c <HAL_GPIO_Init+0x2a0>
34181a5e:	f04f 0c05 	mov.w	ip, #5
34181a62:	fa0c f707 	lsl.w	r7, ip, r7
34181a66:	433e      	orrs	r6, r7
34181a68:	e6c4      	b.n	341817f4 <HAL_GPIO_Init+0x128>
34181a6a:	f04f 0c03 	mov.w	ip, #3
34181a6e:	fa0c f707 	lsl.w	r7, ip, r7
34181a72:	433e      	orrs	r6, r7
34181a74:	e6be      	b.n	341817f4 <HAL_GPIO_Init+0x128>
34181a76:	4770      	bx	lr
34181a78:	f04f 0c04 	mov.w	ip, #4
34181a7c:	fa0c f707 	lsl.w	r7, ip, r7
34181a80:	433e      	orrs	r6, r7
34181a82:	e6b7      	b.n	341817f4 <HAL_GPIO_Init+0x128>
34181a84:	f04f 0c09 	mov.w	ip, #9
34181a88:	fa0c f707 	lsl.w	r7, ip, r7
34181a8c:	433e      	orrs	r6, r7
34181a8e:	e6b1      	b.n	341817f4 <HAL_GPIO_Init+0x128>
34181a90:	f04f 0c06 	mov.w	ip, #6
34181a94:	fa0c f707 	lsl.w	r7, ip, r7
34181a98:	433e      	orrs	r6, r7
34181a9a:	e6ab      	b.n	341817f4 <HAL_GPIO_Init+0x128>
34181a9c:	f04f 0c07 	mov.w	ip, #7
34181aa0:	fa0c f707 	lsl.w	r7, ip, r7
34181aa4:	433e      	orrs	r6, r7
34181aa6:	e6a5      	b.n	341817f4 <HAL_GPIO_Init+0x128>
34181aa8:	f04f 0c08 	mov.w	ip, #8
34181aac:	fa0c f707 	lsl.w	r7, ip, r7
34181ab0:	433e      	orrs	r6, r7
34181ab2:	e69f      	b.n	341817f4 <HAL_GPIO_Init+0x128>
34181ab4:	f04f 0c0a 	mov.w	ip, #10
34181ab8:	fa0c f707 	lsl.w	r7, ip, r7
34181abc:	433e      	orrs	r6, r7
34181abe:	e699      	b.n	341817f4 <HAL_GPIO_Init+0x128>

34181ac0 <HAL_GPIO_WritePin>:
34181ac0:	b10a      	cbz	r2, 34181ac6 <HAL_GPIO_WritePin+0x6>
34181ac2:	6181      	str	r1, [r0, #24]
34181ac4:	4770      	bx	lr
34181ac6:	6281      	str	r1, [r0, #40]	@ 0x28
34181ac8:	4770      	bx	lr
34181aca:	bf00      	nop

34181acc <HAL_PWREx_ConfigSupply>:
34181acc:	b538      	push	{r3, r4, r5, lr}
34181ace:	4c0b      	ldr	r4, [pc, #44]	@ (34181afc <HAL_PWREx_ConfigSupply+0x30>)
34181ad0:	6823      	ldr	r3, [r4, #0]
34181ad2:	f023 0304 	bic.w	r3, r3, #4
34181ad6:	4303      	orrs	r3, r0
34181ad8:	6023      	str	r3, [r4, #0]
34181ada:	f7ff fd8b 	bl	341815f4 <HAL_GetTick>
34181ade:	4605      	mov	r5, r0
34181ae0:	e005      	b.n	34181aee <HAL_PWREx_ConfigSupply+0x22>
34181ae2:	f7ff fd87 	bl	341815f4 <HAL_GetTick>
34181ae6:	1b40      	subs	r0, r0, r5
34181ae8:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181aec:	d804      	bhi.n	34181af8 <HAL_PWREx_ConfigSupply+0x2c>
34181aee:	6a23      	ldr	r3, [r4, #32]
34181af0:	039b      	lsls	r3, r3, #14
34181af2:	d5f6      	bpl.n	34181ae2 <HAL_PWREx_ConfigSupply+0x16>
34181af4:	2000      	movs	r0, #0
34181af6:	bd38      	pop	{r3, r4, r5, pc}
34181af8:	2001      	movs	r0, #1
34181afa:	bd38      	pop	{r3, r4, r5, pc}
34181afc:	56024800 	.word	0x56024800

34181b00 <HAL_PWREx_ControlVoltageScaling>:
34181b00:	b538      	push	{r3, r4, r5, lr}
34181b02:	4c0b      	ldr	r4, [pc, #44]	@ (34181b30 <HAL_PWREx_ControlVoltageScaling+0x30>)
34181b04:	6a23      	ldr	r3, [r4, #32]
34181b06:	f023 0301 	bic.w	r3, r3, #1
34181b0a:	4303      	orrs	r3, r0
34181b0c:	6223      	str	r3, [r4, #32]
34181b0e:	f7ff fd71 	bl	341815f4 <HAL_GetTick>
34181b12:	4605      	mov	r5, r0
34181b14:	e005      	b.n	34181b22 <HAL_PWREx_ControlVoltageScaling+0x22>
34181b16:	f7ff fd6d 	bl	341815f4 <HAL_GetTick>
34181b1a:	1b40      	subs	r0, r0, r5
34181b1c:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181b20:	d804      	bhi.n	34181b2c <HAL_PWREx_ControlVoltageScaling+0x2c>
34181b22:	6a23      	ldr	r3, [r4, #32]
34181b24:	079b      	lsls	r3, r3, #30
34181b26:	d5f6      	bpl.n	34181b16 <HAL_PWREx_ControlVoltageScaling+0x16>
34181b28:	2000      	movs	r0, #0
34181b2a:	bd38      	pop	{r3, r4, r5, pc}
34181b2c:	2001      	movs	r0, #1
34181b2e:	bd38      	pop	{r3, r4, r5, pc}
34181b30:	56024800 	.word	0x56024800

34181b34 <RCC_IC_CheckPLLSources>:
34181b34:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34181b38:	d042      	beq.n	34181bc0 <RCC_IC_CheckPLLSources+0x8c>
34181b3a:	d813      	bhi.n	34181b64 <RCC_IC_CheckPLLSources+0x30>
34181b3c:	2800      	cmp	r0, #0
34181b3e:	d048      	beq.n	34181bd2 <RCC_IC_CheckPLLSources+0x9e>
34181b40:	4b2e      	ldr	r3, [pc, #184]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181b42:	685a      	ldr	r2, [r3, #4]
34181b44:	0590      	lsls	r0, r2, #22
34181b46:	d554      	bpl.n	34181bf2 <RCC_IC_CheckPLLSources+0xbe>
34181b48:	2001      	movs	r0, #1
34181b4a:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181b4e:	d017      	beq.n	34181b80 <RCC_IC_CheckPLLSources+0x4c>
34181b50:	d81f      	bhi.n	34181b92 <RCC_IC_CheckPLLSources+0x5e>
34181b52:	b361      	cbz	r1, 34181bae <RCC_IC_CheckPLLSources+0x7a>
34181b54:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34181b58:	d127      	bne.n	34181baa <RCC_IC_CheckPLLSources+0x76>
34181b5a:	4b28      	ldr	r3, [pc, #160]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181b5c:	685a      	ldr	r2, [r3, #4]
34181b5e:	0592      	lsls	r2, r2, #22
34181b60:	d540      	bpl.n	34181be4 <RCC_IC_CheckPLLSources+0xb0>
34181b62:	4770      	bx	lr
34181b64:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34181b68:	d141      	bne.n	34181bee <RCC_IC_CheckPLLSources+0xba>
34181b6a:	4b24      	ldr	r3, [pc, #144]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181b6c:	685a      	ldr	r2, [r3, #4]
34181b6e:	0510      	lsls	r0, r2, #20
34181b70:	d4ea      	bmi.n	34181b48 <RCC_IC_CheckPLLSources+0x14>
34181b72:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
34181b76:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181b7a:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181b7e:	d1e7      	bne.n	34181b50 <RCC_IC_CheckPLLSources+0x1c>
34181b80:	4b1e      	ldr	r3, [pc, #120]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181b82:	685a      	ldr	r2, [r3, #4]
34181b84:	0551      	lsls	r1, r2, #21
34181b86:	d4ec      	bmi.n	34181b62 <RCC_IC_CheckPLLSources+0x2e>
34181b88:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
34181b8c:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181b90:	4770      	bx	lr
34181b92:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34181b96:	d108      	bne.n	34181baa <RCC_IC_CheckPLLSources+0x76>
34181b98:	4b18      	ldr	r3, [pc, #96]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181b9a:	685a      	ldr	r2, [r3, #4]
34181b9c:	0512      	lsls	r2, r2, #20
34181b9e:	bf5c      	itt	pl
34181ba0:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
34181ba4:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
34181ba8:	4770      	bx	lr
34181baa:	2000      	movs	r0, #0
34181bac:	4770      	bx	lr
34181bae:	4b13      	ldr	r3, [pc, #76]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181bb0:	685a      	ldr	r2, [r3, #4]
34181bb2:	05d1      	lsls	r1, r2, #23
34181bb4:	d4d5      	bmi.n	34181b62 <RCC_IC_CheckPLLSources+0x2e>
34181bb6:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
34181bba:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181bbe:	4770      	bx	lr
34181bc0:	4b0e      	ldr	r3, [pc, #56]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181bc2:	685a      	ldr	r2, [r3, #4]
34181bc4:	0552      	lsls	r2, r2, #21
34181bc6:	d4bf      	bmi.n	34181b48 <RCC_IC_CheckPLLSources+0x14>
34181bc8:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
34181bcc:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181bd0:	e7bb      	b.n	34181b4a <RCC_IC_CheckPLLSources+0x16>
34181bd2:	4b0a      	ldr	r3, [pc, #40]	@ (34181bfc <RCC_IC_CheckPLLSources+0xc8>)
34181bd4:	685a      	ldr	r2, [r3, #4]
34181bd6:	05d2      	lsls	r2, r2, #23
34181bd8:	d4b6      	bmi.n	34181b48 <RCC_IC_CheckPLLSources+0x14>
34181bda:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
34181bde:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181be2:	e7b2      	b.n	34181b4a <RCC_IC_CheckPLLSources+0x16>
34181be4:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
34181be8:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181bec:	4770      	bx	lr
34181bee:	2000      	movs	r0, #0
34181bf0:	e7ab      	b.n	34181b4a <RCC_IC_CheckPLLSources+0x16>
34181bf2:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
34181bf6:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181bfa:	e7a6      	b.n	34181b4a <RCC_IC_CheckPLLSources+0x16>
34181bfc:	56028000 	.word	0x56028000

34181c00 <RCC_PLL_Config>:
34181c00:	680b      	ldr	r3, [r1, #0]
34181c02:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34181c06:	2b02      	cmp	r3, #2
34181c08:	460c      	mov	r4, r1
34181c0a:	4e66      	ldr	r6, [pc, #408]	@ (34181da4 <RCC_PLL_Config+0x1a4>)
34181c0c:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 34181db8 <RCC_PLL_Config+0x1b8>
34181c10:	ea4f 1700 	mov.w	r7, r0, lsl #4
34181c14:	d007      	beq.n	34181c26 <RCC_PLL_Config+0x26>
34181c16:	2b03      	cmp	r3, #3
34181c18:	d06b      	beq.n	34181cf2 <RCC_PLL_Config+0xf2>
34181c1a:	2b01      	cmp	r3, #1
34181c1c:	f000 8091 	beq.w	34181d42 <RCC_PLL_Config+0x142>
34181c20:	2000      	movs	r0, #0
34181c22:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181c26:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181c2a:	4b5f      	ldr	r3, [pc, #380]	@ (34181da8 <RCC_PLL_Config+0x1a8>)
34181c2c:	4085      	lsls	r5, r0
34181c2e:	601d      	str	r5, [r3, #0]
34181c30:	f7ff fce0 	bl	341815f4 <HAL_GetTick>
34181c34:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 34181db4 <RCC_PLL_Config+0x1b4>
34181c38:	4680      	mov	r8, r0
34181c3a:	e005      	b.n	34181c48 <RCC_PLL_Config+0x48>
34181c3c:	f7ff fcda 	bl	341815f4 <HAL_GetTick>
34181c40:	eba0 0308 	sub.w	r3, r0, r8
34181c44:	2b01      	cmp	r3, #1
34181c46:	d851      	bhi.n	34181cec <RCC_PLL_Config+0xec>
34181c48:	f8da 3004 	ldr.w	r3, [sl, #4]
34181c4c:	ea35 0303 	bics.w	r3, r5, r3
34181c50:	d0f4      	beq.n	34181c3c <RCC_PLL_Config+0x3c>
34181c52:	f857 3009 	ldr.w	r3, [r7, r9]
34181c56:	4a55      	ldr	r2, [pc, #340]	@ (34181dac <RCC_PLL_Config+0x1ac>)
34181c58:	f043 0304 	orr.w	r3, r3, #4
34181c5c:	f847 3009 	str.w	r3, [r7, r9]
34181c60:	59bb      	ldr	r3, [r7, r6]
34181c62:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181c66:	51bb      	str	r3, [r7, r6]
34181c68:	6923      	ldr	r3, [r4, #16]
34181c6a:	68a1      	ldr	r1, [r4, #8]
34181c6c:	021b      	lsls	r3, r3, #8
34181c6e:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
34181c72:	6861      	ldr	r1, [r4, #4]
34181c74:	59b8      	ldr	r0, [r7, r6]
34181c76:	430b      	orrs	r3, r1
34181c78:	494d      	ldr	r1, [pc, #308]	@ (34181db0 <RCC_PLL_Config+0x1b0>)
34181c7a:	4001      	ands	r1, r0
34181c7c:	430b      	orrs	r3, r1
34181c7e:	51bb      	str	r3, [r7, r6]
34181c80:	69a3      	ldr	r3, [r4, #24]
34181c82:	f857 1009 	ldr.w	r1, [r7, r9]
34181c86:	6960      	ldr	r0, [r4, #20]
34181c88:	061b      	lsls	r3, r3, #24
34181c8a:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
34181c8e:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34181c92:	430b      	orrs	r3, r1
34181c94:	f847 3009 	str.w	r3, [r7, r9]
34181c98:	58bb      	ldr	r3, [r7, r2]
34181c9a:	68e1      	ldr	r1, [r4, #12]
34181c9c:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
34181ca0:	430b      	orrs	r3, r1
34181ca2:	50bb      	str	r3, [r7, r2]
34181ca4:	f857 3009 	ldr.w	r3, [r7, r9]
34181ca8:	f023 0308 	bic.w	r3, r3, #8
34181cac:	f847 3009 	str.w	r3, [r7, r9]
34181cb0:	68e3      	ldr	r3, [r4, #12]
34181cb2:	b12b      	cbz	r3, 34181cc0 <RCC_PLL_Config+0xc0>
34181cb4:	f857 3009 	ldr.w	r3, [r7, r9]
34181cb8:	f043 030a 	orr.w	r3, r3, #10
34181cbc:	f847 3009 	str.w	r3, [r7, r9]
34181cc0:	f857 3009 	ldr.w	r3, [r7, r9]
34181cc4:	4e3b      	ldr	r6, [pc, #236]	@ (34181db4 <RCC_PLL_Config+0x1b4>)
34181cc6:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
34181cca:	f043 0301 	orr.w	r3, r3, #1
34181cce:	f847 3009 	str.w	r3, [r7, r9]
34181cd2:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
34181cd6:	f7ff fc8d 	bl	341815f4 <HAL_GetTick>
34181cda:	4604      	mov	r4, r0
34181cdc:	6873      	ldr	r3, [r6, #4]
34181cde:	421d      	tst	r5, r3
34181ce0:	d19e      	bne.n	34181c20 <RCC_PLL_Config+0x20>
34181ce2:	f7ff fc87 	bl	341815f4 <HAL_GetTick>
34181ce6:	1b00      	subs	r0, r0, r4
34181ce8:	2801      	cmp	r0, #1
34181cea:	d9f7      	bls.n	34181cdc <RCC_PLL_Config+0xdc>
34181cec:	2003      	movs	r0, #3
34181cee:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181cf2:	684b      	ldr	r3, [r1, #4]
34181cf4:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34181cf8:	d04e      	beq.n	34181d98 <RCC_PLL_Config+0x198>
34181cfa:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181cfe:	d046      	beq.n	34181d8e <RCC_PLL_Config+0x18e>
34181d00:	2b00      	cmp	r3, #0
34181d02:	d03e      	beq.n	34181d82 <RCC_PLL_Config+0x182>
34181d04:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181d08:	4b27      	ldr	r3, [pc, #156]	@ (34181da8 <RCC_PLL_Config+0x1a8>)
34181d0a:	4085      	lsls	r5, r0
34181d0c:	601d      	str	r5, [r3, #0]
34181d0e:	f7ff fc71 	bl	341815f4 <HAL_GetTick>
34181d12:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 34181db4 <RCC_PLL_Config+0x1b4>
34181d16:	4680      	mov	r8, r0
34181d18:	e005      	b.n	34181d26 <RCC_PLL_Config+0x126>
34181d1a:	f7ff fc6b 	bl	341815f4 <HAL_GetTick>
34181d1e:	eba0 0308 	sub.w	r3, r0, r8
34181d22:	2b01      	cmp	r3, #1
34181d24:	d8e2      	bhi.n	34181cec <RCC_PLL_Config+0xec>
34181d26:	f8d9 3004 	ldr.w	r3, [r9, #4]
34181d2a:	ea35 0303 	bics.w	r3, r5, r3
34181d2e:	d0f4      	beq.n	34181d1a <RCC_PLL_Config+0x11a>
34181d30:	59bb      	ldr	r3, [r7, r6]
34181d32:	6862      	ldr	r2, [r4, #4]
34181d34:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
34181d38:	4313      	orrs	r3, r2
34181d3a:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
34181d3e:	51bb      	str	r3, [r7, r6]
34181d40:	e76e      	b.n	34181c20 <RCC_PLL_Config+0x20>
34181d42:	f44f 7480 	mov.w	r4, #256	@ 0x100
34181d46:	f857 3009 	ldr.w	r3, [r7, r9]
34181d4a:	4084      	lsls	r4, r0
34181d4c:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
34181d50:	f847 3009 	str.w	r3, [r7, r9]
34181d54:	4b14      	ldr	r3, [pc, #80]	@ (34181da8 <RCC_PLL_Config+0x1a8>)
34181d56:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 34181db4 <RCC_PLL_Config+0x1b4>
34181d5a:	601c      	str	r4, [r3, #0]
34181d5c:	f7ff fc4a 	bl	341815f4 <HAL_GetTick>
34181d60:	4605      	mov	r5, r0
34181d62:	e004      	b.n	34181d6e <RCC_PLL_Config+0x16e>
34181d64:	f7ff fc46 	bl	341815f4 <HAL_GetTick>
34181d68:	1b43      	subs	r3, r0, r5
34181d6a:	2b01      	cmp	r3, #1
34181d6c:	d8be      	bhi.n	34181cec <RCC_PLL_Config+0xec>
34181d6e:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181d72:	ea34 0303 	bics.w	r3, r4, r3
34181d76:	d0f5      	beq.n	34181d64 <RCC_PLL_Config+0x164>
34181d78:	59bb      	ldr	r3, [r7, r6]
34181d7a:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181d7e:	51bb      	str	r3, [r7, r6]
34181d80:	e74e      	b.n	34181c20 <RCC_PLL_Config+0x20>
34181d82:	4b0c      	ldr	r3, [pc, #48]	@ (34181db4 <RCC_PLL_Config+0x1b4>)
34181d84:	685b      	ldr	r3, [r3, #4]
34181d86:	0719      	lsls	r1, r3, #28
34181d88:	d4bc      	bmi.n	34181d04 <RCC_PLL_Config+0x104>
34181d8a:	2001      	movs	r0, #1
34181d8c:	e749      	b.n	34181c22 <RCC_PLL_Config+0x22>
34181d8e:	4b09      	ldr	r3, [pc, #36]	@ (34181db4 <RCC_PLL_Config+0x1b4>)
34181d90:	685b      	ldr	r3, [r3, #4]
34181d92:	06db      	lsls	r3, r3, #27
34181d94:	d4b6      	bmi.n	34181d04 <RCC_PLL_Config+0x104>
34181d96:	e7f8      	b.n	34181d8a <RCC_PLL_Config+0x18a>
34181d98:	4b06      	ldr	r3, [pc, #24]	@ (34181db4 <RCC_PLL_Config+0x1b4>)
34181d9a:	685b      	ldr	r3, [r3, #4]
34181d9c:	075a      	lsls	r2, r3, #29
34181d9e:	d4b1      	bmi.n	34181d04 <RCC_PLL_Config+0x104>
34181da0:	e7f3      	b.n	34181d8a <RCC_PLL_Config+0x18a>
34181da2:	bf00      	nop
34181da4:	56028080 	.word	0x56028080
34181da8:	56029000 	.word	0x56029000
34181dac:	56028084 	.word	0x56028084
34181db0:	8c0000ff 	.word	0x8c0000ff
34181db4:	56028000 	.word	0x56028000
34181db8:	56028088 	.word	0x56028088

34181dbc <HAL_RCC_OscConfig>:
34181dbc:	2800      	cmp	r0, #0
34181dbe:	f000 8291 	beq.w	341822e4 <HAL_RCC_OscConfig+0x528>
34181dc2:	4b9a      	ldr	r3, [pc, #616]	@ (3418202c <HAL_RCC_OscConfig+0x270>)
34181dc4:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181dc8:	6a1d      	ldr	r5, [r3, #32]
34181dca:	6a1e      	ldr	r6, [r3, #32]
34181dcc:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
34181dd0:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34181dd4:	b083      	sub	sp, #12
34181dd6:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
34181dda:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34181dde:	4604      	mov	r4, r0
34181de0:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
34181de4:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34181de8:	685b      	ldr	r3, [r3, #4]
34181dea:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
34181dee:	9300      	str	r3, [sp, #0]
34181df0:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
34181df4:	9301      	str	r3, [sp, #4]
34181df6:	6803      	ldr	r3, [r0, #0]
34181df8:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
34181dfc:	07d9      	lsls	r1, r3, #31
34181dfe:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
34181e02:	d53c      	bpl.n	34181e7e <HAL_RCC_OscConfig+0xc2>
34181e04:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34181e08:	f000 80dd 	beq.w	34181fc6 <HAL_RCC_OscConfig+0x20a>
34181e0c:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
34181e10:	f000 80d9 	beq.w	34181fc6 <HAL_RCC_OscConfig+0x20a>
34181e14:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
34181e18:	f000 80d1 	beq.w	34181fbe <HAL_RCC_OscConfig+0x202>
34181e1c:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
34181e20:	f000 8276 	beq.w	34182310 <HAL_RCC_OscConfig+0x554>
34181e24:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
34181e28:	f000 82f1 	beq.w	3418240e <HAL_RCC_OscConfig+0x652>
34181e2c:	9b01      	ldr	r3, [sp, #4]
34181e2e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181e32:	f000 82f1 	beq.w	34182418 <HAL_RCC_OscConfig+0x65c>
34181e36:	6863      	ldr	r3, [r4, #4]
34181e38:	2b10      	cmp	r3, #16
34181e3a:	f000 833e 	beq.w	341824ba <HAL_RCC_OscConfig+0x6fe>
34181e3e:	2b00      	cmp	r3, #0
34181e40:	f040 827c 	bne.w	3418233c <HAL_RCC_OscConfig+0x580>
34181e44:	2210      	movs	r2, #16
34181e46:	4b7a      	ldr	r3, [pc, #488]	@ (34182030 <HAL_RCC_OscConfig+0x274>)
34181e48:	601a      	str	r2, [r3, #0]
34181e4a:	4a78      	ldr	r2, [pc, #480]	@ (3418202c <HAL_RCC_OscConfig+0x270>)
34181e4c:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34181e4e:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
34181e52:	6553      	str	r3, [r2, #84]	@ 0x54
34181e54:	f7ff fbce 	bl	341815f4 <HAL_GetTick>
34181e58:	6863      	ldr	r3, [r4, #4]
34181e5a:	4681      	mov	r9, r0
34181e5c:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 3418202c <HAL_RCC_OscConfig+0x270>
34181e60:	2b00      	cmp	r3, #0
34181e62:	f000 8266 	beq.w	34182332 <HAL_RCC_OscConfig+0x576>
34181e66:	e005      	b.n	34181e74 <HAL_RCC_OscConfig+0xb8>
34181e68:	f7ff fbc4 	bl	341815f4 <HAL_GetTick>
34181e6c:	eba0 0009 	sub.w	r0, r0, r9
34181e70:	2864      	cmp	r0, #100	@ 0x64
34181e72:	d83c      	bhi.n	34181eee <HAL_RCC_OscConfig+0x132>
34181e74:	f8da 3004 	ldr.w	r3, [sl, #4]
34181e78:	06db      	lsls	r3, r3, #27
34181e7a:	d5f5      	bpl.n	34181e68 <HAL_RCC_OscConfig+0xac>
34181e7c:	6823      	ldr	r3, [r4, #0]
34181e7e:	0799      	lsls	r1, r3, #30
34181e80:	d439      	bmi.n	34181ef6 <HAL_RCC_OscConfig+0x13a>
34181e82:	06d9      	lsls	r1, r3, #27
34181e84:	d553      	bpl.n	34181f2e <HAL_RCC_OscConfig+0x172>
34181e86:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34181e8a:	f000 8189 	beq.w	341821a0 <HAL_RCC_OscConfig+0x3e4>
34181e8e:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
34181e92:	f000 8185 	beq.w	341821a0 <HAL_RCC_OscConfig+0x3e4>
34181e96:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
34181e9a:	f000 817d 	beq.w	34182198 <HAL_RCC_OscConfig+0x3dc>
34181e9e:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
34181ea2:	f000 830e 	beq.w	341824c2 <HAL_RCC_OscConfig+0x706>
34181ea6:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
34181eaa:	f000 8288 	beq.w	341823be <HAL_RCC_OscConfig+0x602>
34181eae:	9a01      	ldr	r2, [sp, #4]
34181eb0:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34181eb4:	f000 8288 	beq.w	341823c8 <HAL_RCC_OscConfig+0x60c>
34181eb8:	69e3      	ldr	r3, [r4, #28]
34181eba:	2b00      	cmp	r3, #0
34181ebc:	f000 832c 	beq.w	34182518 <HAL_RCC_OscConfig+0x75c>
34181ec0:	2204      	movs	r2, #4
34181ec2:	4f5a      	ldr	r7, [pc, #360]	@ (3418202c <HAL_RCC_OscConfig+0x270>)
34181ec4:	6a21      	ldr	r1, [r4, #32]
34181ec6:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34181ec8:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
34181ecc:	430b      	orrs	r3, r1
34181ece:	647b      	str	r3, [r7, #68]	@ 0x44
34181ed0:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
34181ed4:	f7ff fb8e 	bl	341815f4 <HAL_GetTick>
34181ed8:	4680      	mov	r8, r0
34181eda:	687b      	ldr	r3, [r7, #4]
34181edc:	075a      	lsls	r2, r3, #29
34181ede:	f100 8329 	bmi.w	34182534 <HAL_RCC_OscConfig+0x778>
34181ee2:	f7ff fb87 	bl	341815f4 <HAL_GetTick>
34181ee6:	eba0 0308 	sub.w	r3, r0, r8
34181eea:	2b01      	cmp	r3, #1
34181eec:	d9f5      	bls.n	34181eda <HAL_RCC_OscConfig+0x11e>
34181eee:	2003      	movs	r0, #3
34181ef0:	b003      	add	sp, #12
34181ef2:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181ef6:	b13d      	cbz	r5, 34181f08 <HAL_RCC_OscConfig+0x14c>
34181ef8:	b136      	cbz	r6, 34181f08 <HAL_RCC_OscConfig+0x14c>
34181efa:	2f00      	cmp	r7, #0
34181efc:	f040 81bd 	bne.w	3418227a <HAL_RCC_OscConfig+0x4be>
34181f00:	9a00      	ldr	r2, [sp, #0]
34181f02:	05d2      	lsls	r2, r2, #23
34181f04:	f140 81b9 	bpl.w	3418227a <HAL_RCC_OscConfig+0x4be>
34181f08:	68e2      	ldr	r2, [r4, #12]
34181f0a:	2a00      	cmp	r2, #0
34181f0c:	d05d      	beq.n	34181fca <HAL_RCC_OscConfig+0x20e>
34181f0e:	4947      	ldr	r1, [pc, #284]	@ (3418202c <HAL_RCC_OscConfig+0x270>)
34181f10:	6920      	ldr	r0, [r4, #16]
34181f12:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34181f14:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
34181f18:	4302      	orrs	r2, r0
34181f1a:	648a      	str	r2, [r1, #72]	@ 0x48
34181f1c:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34181f1e:	6960      	ldr	r0, [r4, #20]
34181f20:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
34181f24:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34181f28:	648a      	str	r2, [r1, #72]	@ 0x48
34181f2a:	06d9      	lsls	r1, r3, #27
34181f2c:	d4ab      	bmi.n	34181e86 <HAL_RCC_OscConfig+0xca>
34181f2e:	071f      	lsls	r7, r3, #28
34181f30:	d516      	bpl.n	34181f60 <HAL_RCC_OscConfig+0x1a4>
34181f32:	69a3      	ldr	r3, [r4, #24]
34181f34:	2b00      	cmp	r3, #0
34181f36:	f000 81d7 	beq.w	341822e8 <HAL_RCC_OscConfig+0x52c>
34181f3a:	2301      	movs	r3, #1
34181f3c:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 3418202c <HAL_RCC_OscConfig+0x270>
34181f40:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
34181f44:	f7ff fb56 	bl	341815f4 <HAL_GetTick>
34181f48:	4607      	mov	r7, r0
34181f4a:	e004      	b.n	34181f56 <HAL_RCC_OscConfig+0x19a>
34181f4c:	f7ff fb52 	bl	341815f4 <HAL_GetTick>
34181f50:	1bc0      	subs	r0, r0, r7
34181f52:	2801      	cmp	r0, #1
34181f54:	d8cb      	bhi.n	34181eee <HAL_RCC_OscConfig+0x132>
34181f56:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181f5a:	07d8      	lsls	r0, r3, #31
34181f5c:	d5f6      	bpl.n	34181f4c <HAL_RCC_OscConfig+0x190>
34181f5e:	6823      	ldr	r3, [r4, #0]
34181f60:	075a      	lsls	r2, r3, #29
34181f62:	d536      	bpl.n	34181fd2 <HAL_RCC_OscConfig+0x216>
34181f64:	68a3      	ldr	r3, [r4, #8]
34181f66:	2b02      	cmp	r3, #2
34181f68:	f000 824d 	beq.w	34182406 <HAL_RCC_OscConfig+0x64a>
34181f6c:	2b00      	cmp	r3, #0
34181f6e:	f000 8168 	beq.w	34182242 <HAL_RCC_OscConfig+0x486>
34181f72:	f248 0202 	movw	r2, #32770	@ 0x8002
34181f76:	4293      	cmp	r3, r2
34181f78:	f000 82eb 	beq.w	34182552 <HAL_RCC_OscConfig+0x796>
34181f7c:	4a2d      	ldr	r2, [pc, #180]	@ (34182034 <HAL_RCC_OscConfig+0x278>)
34181f7e:	2102      	movs	r1, #2
34181f80:	4293      	cmp	r3, r2
34181f82:	f000 82f3 	beq.w	3418256c <HAL_RCC_OscConfig+0x7b0>
34181f86:	4a2a      	ldr	r2, [pc, #168]	@ (34182030 <HAL_RCC_OscConfig+0x274>)
34181f88:	4b28      	ldr	r3, [pc, #160]	@ (3418202c <HAL_RCC_OscConfig+0x270>)
34181f8a:	6011      	str	r1, [r2, #0]
34181f8c:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34181f8e:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
34181f92:	641a      	str	r2, [r3, #64]	@ 0x40
34181f94:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34181f96:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34181f9a:	641a      	str	r2, [r3, #64]	@ 0x40
34181f9c:	f7ff fb2a 	bl	341815f4 <HAL_GetTick>
34181fa0:	4607      	mov	r7, r0
34181fa2:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 3418202c <HAL_RCC_OscConfig+0x270>
34181fa6:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181faa:	079b      	lsls	r3, r3, #30
34181fac:	d411      	bmi.n	34181fd2 <HAL_RCC_OscConfig+0x216>
34181fae:	f7ff fb21 	bl	341815f4 <HAL_GetTick>
34181fb2:	f241 3388 	movw	r3, #5000	@ 0x1388
34181fb6:	1bc0      	subs	r0, r0, r7
34181fb8:	4298      	cmp	r0, r3
34181fba:	d9f4      	bls.n	34181fa6 <HAL_RCC_OscConfig+0x1ea>
34181fbc:	e797      	b.n	34181eee <HAL_RCC_OscConfig+0x132>
34181fbe:	9b00      	ldr	r3, [sp, #0]
34181fc0:	05da      	lsls	r2, r3, #23
34181fc2:	f57f af2b 	bpl.w	34181e1c <HAL_RCC_OscConfig+0x60>
34181fc6:	6863      	ldr	r3, [r4, #4]
34181fc8:	b9a3      	cbnz	r3, 34181ff4 <HAL_RCC_OscConfig+0x238>
34181fca:	2001      	movs	r0, #1
34181fcc:	b003      	add	sp, #12
34181fce:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181fd2:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34181fd4:	bb82      	cbnz	r2, 34182038 <HAL_RCC_OscConfig+0x27c>
34181fd6:	6c62      	ldr	r2, [r4, #68]	@ 0x44
34181fd8:	2a00      	cmp	r2, #0
34181fda:	d161      	bne.n	341820a0 <HAL_RCC_OscConfig+0x2e4>
34181fdc:	6e22      	ldr	r2, [r4, #96]	@ 0x60
34181fde:	2a00      	cmp	r2, #0
34181fe0:	f040 809c 	bne.w	3418211c <HAL_RCC_OscConfig+0x360>
34181fe4:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
34181fe6:	2a00      	cmp	r2, #0
34181fe8:	f040 80ea 	bne.w	341821c0 <HAL_RCC_OscConfig+0x404>
34181fec:	2000      	movs	r0, #0
34181fee:	b003      	add	sp, #12
34181ff0:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181ff4:	f7ff fafe 	bl	341815f4 <HAL_GetTick>
34181ff8:	f8df a030 	ldr.w	sl, [pc, #48]	@ 3418202c <HAL_RCC_OscConfig+0x270>
34181ffc:	4681      	mov	r9, r0
34181ffe:	e006      	b.n	3418200e <HAL_RCC_OscConfig+0x252>
34182000:	f7ff faf8 	bl	341815f4 <HAL_GetTick>
34182004:	eba0 0009 	sub.w	r0, r0, r9
34182008:	2864      	cmp	r0, #100	@ 0x64
3418200a:	f63f af70 	bhi.w	34181eee <HAL_RCC_OscConfig+0x132>
3418200e:	f8da 3004 	ldr.w	r3, [sl, #4]
34182012:	06da      	lsls	r2, r3, #27
34182014:	d5f4      	bpl.n	34182000 <HAL_RCC_OscConfig+0x244>
34182016:	f7ff faed 	bl	341815f4 <HAL_GetTick>
3418201a:	4681      	mov	r9, r0
3418201c:	f7ff faea 	bl	341815f4 <HAL_GetTick>
34182020:	eba0 0009 	sub.w	r0, r0, r9
34182024:	2801      	cmp	r0, #1
34182026:	d9f9      	bls.n	3418201c <HAL_RCC_OscConfig+0x260>
34182028:	e728      	b.n	34181e7c <HAL_RCC_OscConfig+0xc0>
3418202a:	bf00      	nop
3418202c:	56028000 	.word	0x56028000
34182030:	56029000 	.word	0x56029000
34182034:	00018002 	.word	0x00018002
34182038:	4fb8      	ldr	r7, [pc, #736]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
3418203a:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
3418203c:	6b20      	ldr	r0, [r4, #48]	@ 0x30
3418203e:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
34182042:	021b      	lsls	r3, r3, #8
34182044:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182048:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
3418204a:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
3418204e:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182052:	4303      	orrs	r3, r0
34182054:	4299      	cmp	r1, r3
34182056:	f000 81e4 	beq.w	34182422 <HAL_RCC_OscConfig+0x666>
3418205a:	4bb0      	ldr	r3, [pc, #704]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
3418205c:	685b      	ldr	r3, [r3, #4]
3418205e:	4baf      	ldr	r3, [pc, #700]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
34182060:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182064:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
34182068:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
3418206c:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
34182070:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182074:	f000 81ad 	beq.w	341823d2 <HAL_RCC_OscConfig+0x616>
34182078:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
3418207c:	d108      	bne.n	34182090 <HAL_RCC_OscConfig+0x2d4>
3418207e:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
34182082:	d0a2      	beq.n	34181fca <HAL_RCC_OscConfig+0x20e>
34182084:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
34182088:	d09f      	beq.n	34181fca <HAL_RCC_OscConfig+0x20e>
3418208a:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
3418208e:	d09c      	beq.n	34181fca <HAL_RCC_OscConfig+0x20e>
34182090:	2000      	movs	r0, #0
34182092:	f104 0128 	add.w	r1, r4, #40	@ 0x28
34182096:	f7ff fdb3 	bl	34181c00 <RCC_PLL_Config>
3418209a:	2800      	cmp	r0, #0
3418209c:	d09b      	beq.n	34181fd6 <HAL_RCC_OscConfig+0x21a>
3418209e:	e794      	b.n	34181fca <HAL_RCC_OscConfig+0x20e>
341820a0:	4f9e      	ldr	r7, [pc, #632]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
341820a2:	6d63      	ldr	r3, [r4, #84]	@ 0x54
341820a4:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
341820a6:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
341820aa:	021b      	lsls	r3, r3, #8
341820ac:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341820b0:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341820b2:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341820b6:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341820ba:	4303      	orrs	r3, r0
341820bc:	4299      	cmp	r1, r3
341820be:	f000 81d6 	beq.w	3418246e <HAL_RCC_OscConfig+0x6b2>
341820c2:	4b96      	ldr	r3, [pc, #600]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
341820c4:	685b      	ldr	r3, [r3, #4]
341820c6:	4b95      	ldr	r3, [pc, #596]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
341820c8:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341820cc:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
341820d0:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341820d4:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
341820d8:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341820dc:	f000 817e 	beq.w	341823dc <HAL_RCC_OscConfig+0x620>
341820e0:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341820e4:	d111      	bne.n	3418210a <HAL_RCC_OscConfig+0x34e>
341820e6:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341820ea:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
341820ee:	f43f af6c 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
341820f2:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
341820f6:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
341820fa:	f43f af66 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
341820fe:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182102:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34182106:	f43f af60 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
3418210a:	2001      	movs	r0, #1
3418210c:	f104 0144 	add.w	r1, r4, #68	@ 0x44
34182110:	f7ff fd76 	bl	34181c00 <RCC_PLL_Config>
34182114:	2800      	cmp	r0, #0
34182116:	f43f af61 	beq.w	34181fdc <HAL_RCC_OscConfig+0x220>
3418211a:	e756      	b.n	34181fca <HAL_RCC_OscConfig+0x20e>
3418211c:	4f7f      	ldr	r7, [pc, #508]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
3418211e:	6f23      	ldr	r3, [r4, #112]	@ 0x70
34182120:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34182122:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
34182126:	021b      	lsls	r3, r3, #8
34182128:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
3418212c:	6e60      	ldr	r0, [r4, #100]	@ 0x64
3418212e:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182132:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182136:	4303      	orrs	r3, r0
34182138:	4299      	cmp	r1, r3
3418213a:	f000 81c7 	beq.w	341824cc <HAL_RCC_OscConfig+0x710>
3418213e:	4b77      	ldr	r3, [pc, #476]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
34182140:	685b      	ldr	r3, [r3, #4]
34182142:	4b76      	ldr	r3, [pc, #472]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
34182144:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182148:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
3418214c:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182150:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182154:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182158:	f000 8147 	beq.w	341823ea <HAL_RCC_OscConfig+0x62e>
3418215c:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182160:	d111      	bne.n	34182186 <HAL_RCC_OscConfig+0x3ca>
34182162:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182166:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
3418216a:	f43f af2e 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
3418216e:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182172:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182176:	f43f af28 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
3418217a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418217e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182182:	f43f af22 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
34182186:	2002      	movs	r0, #2
34182188:	f104 0160 	add.w	r1, r4, #96	@ 0x60
3418218c:	f7ff fd38 	bl	34181c00 <RCC_PLL_Config>
34182190:	2800      	cmp	r0, #0
34182192:	f43f af27 	beq.w	34181fe4 <HAL_RCC_OscConfig+0x228>
34182196:	e718      	b.n	34181fca <HAL_RCC_OscConfig+0x20e>
34182198:	9a00      	ldr	r2, [sp, #0]
3418219a:	05d2      	lsls	r2, r2, #23
3418219c:	f57f ae7f 	bpl.w	34181e9e <HAL_RCC_OscConfig+0xe2>
341821a0:	69e2      	ldr	r2, [r4, #28]
341821a2:	2a00      	cmp	r2, #0
341821a4:	f43f af11 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
341821a8:	495c      	ldr	r1, [pc, #368]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
341821aa:	6a60      	ldr	r0, [r4, #36]	@ 0x24
341821ac:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
341821ae:	071f      	lsls	r7, r3, #28
341821b0:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
341821b4:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
341821b8:	644a      	str	r2, [r1, #68]	@ 0x44
341821ba:	f57f aed1 	bpl.w	34181f60 <HAL_RCC_OscConfig+0x1a4>
341821be:	e6b8      	b.n	34181f32 <HAL_RCC_OscConfig+0x176>
341821c0:	4f56      	ldr	r7, [pc, #344]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
341821c2:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
341821c6:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
341821ca:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
341821ce:	021b      	lsls	r3, r3, #8
341821d0:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341821d4:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
341821d8:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341821dc:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341821e0:	4303      	orrs	r3, r0
341821e2:	4299      	cmp	r1, r3
341821e4:	f000 80bc 	beq.w	34182360 <HAL_RCC_OscConfig+0x5a4>
341821e8:	4b4c      	ldr	r3, [pc, #304]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
341821ea:	685b      	ldr	r3, [r3, #4]
341821ec:	4b4b      	ldr	r3, [pc, #300]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
341821ee:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
341821f2:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
341821f6:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341821fa:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
341821fe:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182202:	f000 80f9 	beq.w	341823f8 <HAL_RCC_OscConfig+0x63c>
34182206:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
3418220a:	d111      	bne.n	34182230 <HAL_RCC_OscConfig+0x474>
3418220c:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182210:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34182214:	f43f aed9 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
34182218:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
3418221c:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182220:	f43f aed3 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
34182224:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182228:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418222c:	f43f aecd 	beq.w	34181fca <HAL_RCC_OscConfig+0x20e>
34182230:	2003      	movs	r0, #3
34182232:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
34182236:	f7ff fce3 	bl	34181c00 <RCC_PLL_Config>
3418223a:	3800      	subs	r0, #0
3418223c:	bf18      	it	ne
3418223e:	2001      	movne	r0, #1
34182240:	e6c4      	b.n	34181fcc <HAL_RCC_OscConfig+0x210>
34182242:	2202      	movs	r2, #2
34182244:	4b36      	ldr	r3, [pc, #216]	@ (34182320 <HAL_RCC_OscConfig+0x564>)
34182246:	4f35      	ldr	r7, [pc, #212]	@ (3418231c <HAL_RCC_OscConfig+0x560>)
34182248:	601a      	str	r2, [r3, #0]
3418224a:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
3418224c:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
34182250:	643b      	str	r3, [r7, #64]	@ 0x40
34182252:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182254:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
34182258:	643b      	str	r3, [r7, #64]	@ 0x40
3418225a:	f7ff f9cb 	bl	341815f4 <HAL_GetTick>
3418225e:	4680      	mov	r8, r0
34182260:	687b      	ldr	r3, [r7, #4]
34182262:	0798      	lsls	r0, r3, #30
34182264:	f57f aeb5 	bpl.w	34181fd2 <HAL_RCC_OscConfig+0x216>
34182268:	f7ff f9c4 	bl	341815f4 <HAL_GetTick>
3418226c:	f241 3388 	movw	r3, #5000	@ 0x1388
34182270:	eba0 0008 	sub.w	r0, r0, r8
34182274:	4298      	cmp	r0, r3
34182276:	d9f3      	bls.n	34182260 <HAL_RCC_OscConfig+0x4a4>
34182278:	e639      	b.n	34181eee <HAL_RCC_OscConfig+0x132>
3418227a:	f1b8 0f00 	cmp.w	r8, #0
3418227e:	f000 8099 	beq.w	341823b4 <HAL_RCC_OscConfig+0x5f8>
34182282:	f1bb 0f00 	cmp.w	fp, #0
34182286:	d103      	bne.n	34182290 <HAL_RCC_OscConfig+0x4d4>
34182288:	9a00      	ldr	r2, [sp, #0]
3418228a:	0551      	lsls	r1, r2, #21
3418228c:	f53f ae3c 	bmi.w	34181f08 <HAL_RCC_OscConfig+0x14c>
34182290:	9a01      	ldr	r2, [sp, #4]
34182292:	b91a      	cbnz	r2, 3418229c <HAL_RCC_OscConfig+0x4e0>
34182294:	9a00      	ldr	r2, [sp, #0]
34182296:	0512      	lsls	r2, r2, #20
34182298:	f53f ae36 	bmi.w	34181f08 <HAL_RCC_OscConfig+0x14c>
3418229c:	68e3      	ldr	r3, [r4, #12]
3418229e:	2b00      	cmp	r3, #0
341822a0:	f000 8170 	beq.w	34182584 <HAL_RCC_OscConfig+0x7c8>
341822a4:	2308      	movs	r3, #8
341822a6:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 3418231c <HAL_RCC_OscConfig+0x560>
341822aa:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
341822ae:	f7ff f9a1 	bl	341815f4 <HAL_GetTick>
341822b2:	4682      	mov	sl, r0
341822b4:	f8d9 3004 	ldr.w	r3, [r9, #4]
341822b8:	071b      	lsls	r3, r3, #28
341822ba:	f140 8171 	bpl.w	341825a0 <HAL_RCC_OscConfig+0x7e4>
341822be:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
341822c2:	6922      	ldr	r2, [r4, #16]
341822c4:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
341822c8:	4313      	orrs	r3, r2
341822ca:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
341822ce:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
341822d2:	6962      	ldr	r2, [r4, #20]
341822d4:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
341822d8:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
341822dc:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
341822e0:	6823      	ldr	r3, [r4, #0]
341822e2:	e5ce      	b.n	34181e82 <HAL_RCC_OscConfig+0xc6>
341822e4:	2001      	movs	r0, #1
341822e6:	4770      	bx	lr
341822e8:	2201      	movs	r2, #1
341822ea:	4b0d      	ldr	r3, [pc, #52]	@ (34182320 <HAL_RCC_OscConfig+0x564>)
341822ec:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 3418231c <HAL_RCC_OscConfig+0x560>
341822f0:	601a      	str	r2, [r3, #0]
341822f2:	f7ff f97f 	bl	341815f4 <HAL_GetTick>
341822f6:	4607      	mov	r7, r0
341822f8:	e005      	b.n	34182306 <HAL_RCC_OscConfig+0x54a>
341822fa:	f7ff f97b 	bl	341815f4 <HAL_GetTick>
341822fe:	1bc0      	subs	r0, r0, r7
34182300:	2801      	cmp	r0, #1
34182302:	f63f adf4 	bhi.w	34181eee <HAL_RCC_OscConfig+0x132>
34182306:	f8d8 3004 	ldr.w	r3, [r8, #4]
3418230a:	07d9      	lsls	r1, r3, #31
3418230c:	d4f5      	bmi.n	341822fa <HAL_RCC_OscConfig+0x53e>
3418230e:	e626      	b.n	34181f5e <HAL_RCC_OscConfig+0x1a2>
34182310:	9b00      	ldr	r3, [sp, #0]
34182312:	059b      	lsls	r3, r3, #22
34182314:	f53f ae57 	bmi.w	34181fc6 <HAL_RCC_OscConfig+0x20a>
34182318:	e584      	b.n	34181e24 <HAL_RCC_OscConfig+0x68>
3418231a:	bf00      	nop
3418231c:	56028000 	.word	0x56028000
34182320:	56029000 	.word	0x56029000
34182324:	f7ff f966 	bl	341815f4 <HAL_GetTick>
34182328:	eba0 0009 	sub.w	r0, r0, r9
3418232c:	2864      	cmp	r0, #100	@ 0x64
3418232e:	f63f adde 	bhi.w	34181eee <HAL_RCC_OscConfig+0x132>
34182332:	f8da 3004 	ldr.w	r3, [sl, #4]
34182336:	06d8      	lsls	r0, r3, #27
34182338:	d4f4      	bmi.n	34182324 <HAL_RCC_OscConfig+0x568>
3418233a:	e59f      	b.n	34181e7c <HAL_RCC_OscConfig+0xc0>
3418233c:	f248 0210 	movw	r2, #32784	@ 0x8010
34182340:	4293      	cmp	r3, r2
34182342:	f000 813c 	beq.w	341825be <HAL_RCC_OscConfig+0x802>
34182346:	4aaf      	ldr	r2, [pc, #700]	@ (34182604 <HAL_RCC_OscConfig+0x848>)
34182348:	4293      	cmp	r3, r2
3418234a:	f47f ad7b 	bne.w	34181e44 <HAL_RCC_OscConfig+0x88>
3418234e:	2110      	movs	r1, #16
34182350:	4bad      	ldr	r3, [pc, #692]	@ (34182608 <HAL_RCC_OscConfig+0x84c>)
34182352:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182354:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
34182358:	655a      	str	r2, [r3, #84]	@ 0x54
3418235a:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
3418235e:	e579      	b.n	34181e54 <HAL_RCC_OscConfig+0x98>
34182360:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
34182364:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
34182368:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
3418236c:	428b      	cmp	r3, r1
3418236e:	f47f af3b 	bne.w	341821e8 <HAL_RCC_OscConfig+0x42c>
34182372:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
34182376:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
3418237a:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
3418237e:	061b      	lsls	r3, r3, #24
34182380:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182384:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182388:	4299      	cmp	r1, r3
3418238a:	f47f af2d 	bne.w	341821e8 <HAL_RCC_OscConfig+0x42c>
3418238e:	687b      	ldr	r3, [r7, #4]
34182390:	0518      	lsls	r0, r3, #20
34182392:	f100 818d 	bmi.w	341826b0 <HAL_RCC_OscConfig+0x8f4>
34182396:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
3418239a:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
3418239e:	687b      	ldr	r3, [r7, #4]
341823a0:	f040 8166 	bne.w	34182670 <HAL_RCC_OscConfig+0x8b4>
341823a4:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341823a8:	f040 81be 	bne.w	34182728 <HAL_RCC_OscConfig+0x96c>
341823ac:	2a01      	cmp	r2, #1
341823ae:	f43f ae1d 	beq.w	34181fec <HAL_RCC_OscConfig+0x230>
341823b2:	e71b      	b.n	341821ec <HAL_RCC_OscConfig+0x430>
341823b4:	9a00      	ldr	r2, [sp, #0]
341823b6:	0590      	lsls	r0, r2, #22
341823b8:	f53f ada6 	bmi.w	34181f08 <HAL_RCC_OscConfig+0x14c>
341823bc:	e761      	b.n	34182282 <HAL_RCC_OscConfig+0x4c6>
341823be:	9a00      	ldr	r2, [sp, #0]
341823c0:	0550      	lsls	r0, r2, #21
341823c2:	f53f aeed 	bmi.w	341821a0 <HAL_RCC_OscConfig+0x3e4>
341823c6:	e572      	b.n	34181eae <HAL_RCC_OscConfig+0xf2>
341823c8:	9a00      	ldr	r2, [sp, #0]
341823ca:	0511      	lsls	r1, r2, #20
341823cc:	f57f ad74 	bpl.w	34181eb8 <HAL_RCC_OscConfig+0xfc>
341823d0:	e6e6      	b.n	341821a0 <HAL_RCC_OscConfig+0x3e4>
341823d2:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
341823d6:	f47f ae4f 	bne.w	34182078 <HAL_RCC_OscConfig+0x2bc>
341823da:	e5f6      	b.n	34181fca <HAL_RCC_OscConfig+0x20e>
341823dc:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341823e0:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
341823e4:	f47f ae7c 	bne.w	341820e0 <HAL_RCC_OscConfig+0x324>
341823e8:	e5ef      	b.n	34181fca <HAL_RCC_OscConfig+0x20e>
341823ea:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341823ee:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341823f2:	f47f aeb3 	bne.w	3418215c <HAL_RCC_OscConfig+0x3a0>
341823f6:	e5e8      	b.n	34181fca <HAL_RCC_OscConfig+0x20e>
341823f8:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341823fc:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182400:	f47f af01 	bne.w	34182206 <HAL_RCC_OscConfig+0x44a>
34182404:	e5e1      	b.n	34181fca <HAL_RCC_OscConfig+0x20e>
34182406:	4a80      	ldr	r2, [pc, #512]	@ (34182608 <HAL_RCC_OscConfig+0x84c>)
34182408:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
3418240c:	e5c6      	b.n	34181f9c <HAL_RCC_OscConfig+0x1e0>
3418240e:	9b00      	ldr	r3, [sp, #0]
34182410:	0558      	lsls	r0, r3, #21
34182412:	f53f add8 	bmi.w	34181fc6 <HAL_RCC_OscConfig+0x20a>
34182416:	e509      	b.n	34181e2c <HAL_RCC_OscConfig+0x70>
34182418:	9b00      	ldr	r3, [sp, #0]
3418241a:	0519      	lsls	r1, r3, #20
3418241c:	f57f ad0b 	bpl.w	34181e36 <HAL_RCC_OscConfig+0x7a>
34182420:	e5d1      	b.n	34181fc6 <HAL_RCC_OscConfig+0x20a>
34182422:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
34182426:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34182428:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
3418242c:	428b      	cmp	r3, r1
3418242e:	f47f ae14 	bne.w	3418205a <HAL_RCC_OscConfig+0x29e>
34182432:	6c23      	ldr	r3, [r4, #64]	@ 0x40
34182434:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
34182438:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
3418243a:	061b      	lsls	r3, r3, #24
3418243c:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182440:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182444:	4299      	cmp	r1, r3
34182446:	f47f ae08 	bne.w	3418205a <HAL_RCC_OscConfig+0x29e>
3418244a:	687b      	ldr	r3, [r7, #4]
3418244c:	05d9      	lsls	r1, r3, #23
3418244e:	f100 80f0 	bmi.w	34182632 <HAL_RCC_OscConfig+0x876>
34182452:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
34182456:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
3418245a:	687b      	ldr	r3, [r7, #4]
3418245c:	f040 80e3 	bne.w	34182626 <HAL_RCC_OscConfig+0x86a>
34182460:	05d8      	lsls	r0, r3, #23
34182462:	f100 8149 	bmi.w	341826f8 <HAL_RCC_OscConfig+0x93c>
34182466:	2a01      	cmp	r2, #1
34182468:	f43f adb5 	beq.w	34181fd6 <HAL_RCC_OscConfig+0x21a>
3418246c:	e5f7      	b.n	3418205e <HAL_RCC_OscConfig+0x2a2>
3418246e:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
34182472:	6d21      	ldr	r1, [r4, #80]	@ 0x50
34182474:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182478:	428b      	cmp	r3, r1
3418247a:	f47f ae22 	bne.w	341820c2 <HAL_RCC_OscConfig+0x306>
3418247e:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
34182480:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
34182484:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34182486:	061b      	lsls	r3, r3, #24
34182488:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
3418248c:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182490:	4299      	cmp	r1, r3
34182492:	f47f ae16 	bne.w	341820c2 <HAL_RCC_OscConfig+0x306>
34182496:	687b      	ldr	r3, [r7, #4]
34182498:	059b      	lsls	r3, r3, #22
3418249a:	f100 80a4 	bmi.w	341825e6 <HAL_RCC_OscConfig+0x82a>
3418249e:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
341824a2:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
341824a6:	687b      	ldr	r3, [r7, #4]
341824a8:	f040 8096 	bne.w	341825d8 <HAL_RCC_OscConfig+0x81c>
341824ac:	059f      	lsls	r7, r3, #22
341824ae:	f100 811c 	bmi.w	341826ea <HAL_RCC_OscConfig+0x92e>
341824b2:	2a01      	cmp	r2, #1
341824b4:	f43f ad92 	beq.w	34181fdc <HAL_RCC_OscConfig+0x220>
341824b8:	e605      	b.n	341820c6 <HAL_RCC_OscConfig+0x30a>
341824ba:	4a53      	ldr	r2, [pc, #332]	@ (34182608 <HAL_RCC_OscConfig+0x84c>)
341824bc:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
341824c0:	e4c8      	b.n	34181e54 <HAL_RCC_OscConfig+0x98>
341824c2:	9a00      	ldr	r2, [sp, #0]
341824c4:	0597      	lsls	r7, r2, #22
341824c6:	f53f ae6b 	bmi.w	341821a0 <HAL_RCC_OscConfig+0x3e4>
341824ca:	e4ec      	b.n	34181ea6 <HAL_RCC_OscConfig+0xea>
341824cc:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
341824d0:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
341824d2:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
341824d6:	428b      	cmp	r3, r1
341824d8:	f47f ae31 	bne.w	3418213e <HAL_RCC_OscConfig+0x382>
341824dc:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
341824de:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
341824e2:	6f60      	ldr	r0, [r4, #116]	@ 0x74
341824e4:	061b      	lsls	r3, r3, #24
341824e6:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341824ea:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341824ee:	4299      	cmp	r1, r3
341824f0:	f47f ae25 	bne.w	3418213e <HAL_RCC_OscConfig+0x382>
341824f4:	687b      	ldr	r3, [r7, #4]
341824f6:	055b      	lsls	r3, r3, #21
341824f8:	f100 80c1 	bmi.w	3418267e <HAL_RCC_OscConfig+0x8c2>
341824fc:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182500:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182504:	687b      	ldr	r3, [r7, #4]
34182506:	f040 80ad 	bne.w	34182664 <HAL_RCC_OscConfig+0x8a8>
3418250a:	055f      	lsls	r7, r3, #21
3418250c:	f100 80ef 	bmi.w	341826ee <HAL_RCC_OscConfig+0x932>
34182510:	2a01      	cmp	r2, #1
34182512:	f43f ad67 	beq.w	34181fe4 <HAL_RCC_OscConfig+0x228>
34182516:	e614      	b.n	34182142 <HAL_RCC_OscConfig+0x386>
34182518:	2204      	movs	r2, #4
3418251a:	4b3c      	ldr	r3, [pc, #240]	@ (3418260c <HAL_RCC_OscConfig+0x850>)
3418251c:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 34182608 <HAL_RCC_OscConfig+0x84c>
34182520:	601a      	str	r2, [r3, #0]
34182522:	f7ff f867 	bl	341815f4 <HAL_GetTick>
34182526:	4607      	mov	r7, r0
34182528:	f8d8 3004 	ldr.w	r3, [r8, #4]
3418252c:	075b      	lsls	r3, r3, #29
3418252e:	d40a      	bmi.n	34182546 <HAL_RCC_OscConfig+0x78a>
34182530:	6823      	ldr	r3, [r4, #0]
34182532:	e4fc      	b.n	34181f2e <HAL_RCC_OscConfig+0x172>
34182534:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182536:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34182538:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
3418253c:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182540:	647b      	str	r3, [r7, #68]	@ 0x44
34182542:	6823      	ldr	r3, [r4, #0]
34182544:	e4f3      	b.n	34181f2e <HAL_RCC_OscConfig+0x172>
34182546:	f7ff f855 	bl	341815f4 <HAL_GetTick>
3418254a:	1bc3      	subs	r3, r0, r7
3418254c:	2b01      	cmp	r3, #1
3418254e:	d9eb      	bls.n	34182528 <HAL_RCC_OscConfig+0x76c>
34182550:	e4cd      	b.n	34181eee <HAL_RCC_OscConfig+0x132>
34182552:	2102      	movs	r1, #2
34182554:	4b2c      	ldr	r3, [pc, #176]	@ (34182608 <HAL_RCC_OscConfig+0x84c>)
34182556:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182558:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
3418255c:	641a      	str	r2, [r3, #64]	@ 0x40
3418255e:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182560:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182564:	641a      	str	r2, [r3, #64]	@ 0x40
34182566:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
3418256a:	e517      	b.n	34181f9c <HAL_RCC_OscConfig+0x1e0>
3418256c:	4b26      	ldr	r3, [pc, #152]	@ (34182608 <HAL_RCC_OscConfig+0x84c>)
3418256e:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182570:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182574:	641a      	str	r2, [r3, #64]	@ 0x40
34182576:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182578:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
3418257c:	641a      	str	r2, [r3, #64]	@ 0x40
3418257e:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182582:	e50b      	b.n	34181f9c <HAL_RCC_OscConfig+0x1e0>
34182584:	2208      	movs	r2, #8
34182586:	4b21      	ldr	r3, [pc, #132]	@ (3418260c <HAL_RCC_OscConfig+0x850>)
34182588:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 34182608 <HAL_RCC_OscConfig+0x84c>
3418258c:	601a      	str	r2, [r3, #0]
3418258e:	f7ff f831 	bl	341815f4 <HAL_GetTick>
34182592:	4681      	mov	r9, r0
34182594:	f8da 3004 	ldr.w	r3, [sl, #4]
34182598:	0718      	lsls	r0, r3, #28
3418259a:	d409      	bmi.n	341825b0 <HAL_RCC_OscConfig+0x7f4>
3418259c:	6823      	ldr	r3, [r4, #0]
3418259e:	e470      	b.n	34181e82 <HAL_RCC_OscConfig+0xc6>
341825a0:	f7ff f828 	bl	341815f4 <HAL_GetTick>
341825a4:	eba0 030a 	sub.w	r3, r0, sl
341825a8:	2b01      	cmp	r3, #1
341825aa:	f67f ae83 	bls.w	341822b4 <HAL_RCC_OscConfig+0x4f8>
341825ae:	e49e      	b.n	34181eee <HAL_RCC_OscConfig+0x132>
341825b0:	f7ff f820 	bl	341815f4 <HAL_GetTick>
341825b4:	eba0 0309 	sub.w	r3, r0, r9
341825b8:	2b01      	cmp	r3, #1
341825ba:	d9eb      	bls.n	34182594 <HAL_RCC_OscConfig+0x7d8>
341825bc:	e497      	b.n	34181eee <HAL_RCC_OscConfig+0x132>
341825be:	2110      	movs	r1, #16
341825c0:	4b11      	ldr	r3, [pc, #68]	@ (34182608 <HAL_RCC_OscConfig+0x84c>)
341825c2:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
341825c4:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341825c8:	655a      	str	r2, [r3, #84]	@ 0x54
341825ca:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
341825cc:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
341825d0:	655a      	str	r2, [r3, #84]	@ 0x54
341825d2:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341825d6:	e43d      	b.n	34181e54 <HAL_RCC_OscConfig+0x98>
341825d8:	0598      	lsls	r0, r3, #22
341825da:	f100 8081 	bmi.w	341826e0 <HAL_RCC_OscConfig+0x924>
341825de:	2a03      	cmp	r2, #3
341825e0:	f43f acfc 	beq.w	34181fdc <HAL_RCC_OscConfig+0x220>
341825e4:	e56f      	b.n	341820c6 <HAL_RCC_OscConfig+0x30a>
341825e6:	687b      	ldr	r3, [r7, #4]
341825e8:	0599      	lsls	r1, r3, #22
341825ea:	f100 808a 	bmi.w	34182702 <HAL_RCC_OscConfig+0x946>
341825ee:	2a02      	cmp	r2, #2
341825f0:	f47f ad69 	bne.w	341820c6 <HAL_RCC_OscConfig+0x30a>
341825f4:	f44f 7300 	mov.w	r3, #512	@ 0x200
341825f8:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341825fc:	f7fe fffa 	bl	341815f4 <HAL_GetTick>
34182600:	4680      	mov	r8, r0
34182602:	e00c      	b.n	3418261e <HAL_RCC_OscConfig+0x862>
34182604:	00018010 	.word	0x00018010
34182608:	56028000 	.word	0x56028000
3418260c:	56029000 	.word	0x56029000
34182610:	f7fe fff0 	bl	341815f4 <HAL_GetTick>
34182614:	eba0 0008 	sub.w	r0, r0, r8
34182618:	2801      	cmp	r0, #1
3418261a:	f63f acd6 	bhi.w	34181fca <HAL_RCC_OscConfig+0x20e>
3418261e:	687b      	ldr	r3, [r7, #4]
34182620:	059a      	lsls	r2, r3, #22
34182622:	d5f5      	bpl.n	34182610 <HAL_RCC_OscConfig+0x854>
34182624:	e4da      	b.n	34181fdc <HAL_RCC_OscConfig+0x220>
34182626:	05d9      	lsls	r1, r3, #23
34182628:	d46d      	bmi.n	34182706 <HAL_RCC_OscConfig+0x94a>
3418262a:	2a03      	cmp	r2, #3
3418262c:	f43f acd3 	beq.w	34181fd6 <HAL_RCC_OscConfig+0x21a>
34182630:	e515      	b.n	3418205e <HAL_RCC_OscConfig+0x2a2>
34182632:	687b      	ldr	r3, [r7, #4]
34182634:	05db      	lsls	r3, r3, #23
34182636:	d468      	bmi.n	3418270a <HAL_RCC_OscConfig+0x94e>
34182638:	2a02      	cmp	r2, #2
3418263a:	f47f ad10 	bne.w	3418205e <HAL_RCC_OscConfig+0x2a2>
3418263e:	f44f 7380 	mov.w	r3, #256	@ 0x100
34182642:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182646:	f7fe ffd5 	bl	341815f4 <HAL_GetTick>
3418264a:	4680      	mov	r8, r0
3418264c:	e006      	b.n	3418265c <HAL_RCC_OscConfig+0x8a0>
3418264e:	f7fe ffd1 	bl	341815f4 <HAL_GetTick>
34182652:	eba0 0008 	sub.w	r0, r0, r8
34182656:	2801      	cmp	r0, #1
34182658:	f63f acb7 	bhi.w	34181fca <HAL_RCC_OscConfig+0x20e>
3418265c:	687b      	ldr	r3, [r7, #4]
3418265e:	05da      	lsls	r2, r3, #23
34182660:	d5f5      	bpl.n	3418264e <HAL_RCC_OscConfig+0x892>
34182662:	e4b8      	b.n	34181fd6 <HAL_RCC_OscConfig+0x21a>
34182664:	0558      	lsls	r0, r3, #21
34182666:	d452      	bmi.n	3418270e <HAL_RCC_OscConfig+0x952>
34182668:	2a03      	cmp	r2, #3
3418266a:	f43f acbb 	beq.w	34181fe4 <HAL_RCC_OscConfig+0x228>
3418266e:	e568      	b.n	34182142 <HAL_RCC_OscConfig+0x386>
34182670:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182674:	d14f      	bne.n	34182716 <HAL_RCC_OscConfig+0x95a>
34182676:	2a03      	cmp	r2, #3
34182678:	f43f acb8 	beq.w	34181fec <HAL_RCC_OscConfig+0x230>
3418267c:	e5b6      	b.n	341821ec <HAL_RCC_OscConfig+0x430>
3418267e:	687b      	ldr	r3, [r7, #4]
34182680:	0559      	lsls	r1, r3, #21
34182682:	d446      	bmi.n	34182712 <HAL_RCC_OscConfig+0x956>
34182684:	2a02      	cmp	r2, #2
34182686:	f47f ad5c 	bne.w	34182142 <HAL_RCC_OscConfig+0x386>
3418268a:	f44f 6380 	mov.w	r3, #1024	@ 0x400
3418268e:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182692:	f7fe ffaf 	bl	341815f4 <HAL_GetTick>
34182696:	4680      	mov	r8, r0
34182698:	e006      	b.n	341826a8 <HAL_RCC_OscConfig+0x8ec>
3418269a:	f7fe ffab 	bl	341815f4 <HAL_GetTick>
3418269e:	eba0 0008 	sub.w	r0, r0, r8
341826a2:	2801      	cmp	r0, #1
341826a4:	f63f ac91 	bhi.w	34181fca <HAL_RCC_OscConfig+0x20e>
341826a8:	687b      	ldr	r3, [r7, #4]
341826aa:	055b      	lsls	r3, r3, #21
341826ac:	d5f5      	bpl.n	3418269a <HAL_RCC_OscConfig+0x8de>
341826ae:	e499      	b.n	34181fe4 <HAL_RCC_OscConfig+0x228>
341826b0:	687b      	ldr	r3, [r7, #4]
341826b2:	0519      	lsls	r1, r3, #20
341826b4:	d436      	bmi.n	34182724 <HAL_RCC_OscConfig+0x968>
341826b6:	2a02      	cmp	r2, #2
341826b8:	f47f ad98 	bne.w	341821ec <HAL_RCC_OscConfig+0x430>
341826bc:	f44f 6300 	mov.w	r3, #2048	@ 0x800
341826c0:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341826c4:	f7fe ff96 	bl	341815f4 <HAL_GetTick>
341826c8:	4604      	mov	r4, r0
341826ca:	e005      	b.n	341826d8 <HAL_RCC_OscConfig+0x91c>
341826cc:	f7fe ff92 	bl	341815f4 <HAL_GetTick>
341826d0:	1b00      	subs	r0, r0, r4
341826d2:	2801      	cmp	r0, #1
341826d4:	f63f ac79 	bhi.w	34181fca <HAL_RCC_OscConfig+0x20e>
341826d8:	687b      	ldr	r3, [r7, #4]
341826da:	051b      	lsls	r3, r3, #20
341826dc:	d5f6      	bpl.n	341826cc <HAL_RCC_OscConfig+0x910>
341826de:	e485      	b.n	34181fec <HAL_RCC_OscConfig+0x230>
341826e0:	2303      	movs	r3, #3
341826e2:	429a      	cmp	r2, r3
341826e4:	f43f ac7a 	beq.w	34181fdc <HAL_RCC_OscConfig+0x220>
341826e8:	e4ed      	b.n	341820c6 <HAL_RCC_OscConfig+0x30a>
341826ea:	2301      	movs	r3, #1
341826ec:	e7f9      	b.n	341826e2 <HAL_RCC_OscConfig+0x926>
341826ee:	2301      	movs	r3, #1
341826f0:	429a      	cmp	r2, r3
341826f2:	f43f ac77 	beq.w	34181fe4 <HAL_RCC_OscConfig+0x228>
341826f6:	e524      	b.n	34182142 <HAL_RCC_OscConfig+0x386>
341826f8:	2301      	movs	r3, #1
341826fa:	429a      	cmp	r2, r3
341826fc:	f43f ac6b 	beq.w	34181fd6 <HAL_RCC_OscConfig+0x21a>
34182700:	e4ad      	b.n	3418205e <HAL_RCC_OscConfig+0x2a2>
34182702:	2302      	movs	r3, #2
34182704:	e7ed      	b.n	341826e2 <HAL_RCC_OscConfig+0x926>
34182706:	2303      	movs	r3, #3
34182708:	e7f7      	b.n	341826fa <HAL_RCC_OscConfig+0x93e>
3418270a:	2302      	movs	r3, #2
3418270c:	e7f5      	b.n	341826fa <HAL_RCC_OscConfig+0x93e>
3418270e:	2303      	movs	r3, #3
34182710:	e7ee      	b.n	341826f0 <HAL_RCC_OscConfig+0x934>
34182712:	2302      	movs	r3, #2
34182714:	e7ec      	b.n	341826f0 <HAL_RCC_OscConfig+0x934>
34182716:	2303      	movs	r3, #3
34182718:	429a      	cmp	r2, r3
3418271a:	f04f 0000 	mov.w	r0, #0
3418271e:	f43f ac55 	beq.w	34181fcc <HAL_RCC_OscConfig+0x210>
34182722:	e563      	b.n	341821ec <HAL_RCC_OscConfig+0x430>
34182724:	2302      	movs	r3, #2
34182726:	e7f7      	b.n	34182718 <HAL_RCC_OscConfig+0x95c>
34182728:	2301      	movs	r3, #1
3418272a:	e7f5      	b.n	34182718 <HAL_RCC_OscConfig+0x95c>

3418272c <HAL_RCC_GetCpuClockFreq>:
3418272c:	4a22      	ldr	r2, [pc, #136]	@ (341827b8 <HAL_RCC_GetCpuClockFreq+0x8c>)
3418272e:	6a13      	ldr	r3, [r2, #32]
34182730:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34182734:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34182738:	d01e      	beq.n	34182778 <HAL_RCC_GetCpuClockFreq+0x4c>
3418273a:	d805      	bhi.n	34182748 <HAL_RCC_GetCpuClockFreq+0x1c>
3418273c:	b1f3      	cbz	r3, 3418277c <HAL_RCC_GetCpuClockFreq+0x50>
3418273e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182740:	059b      	lsls	r3, r3, #22
34182742:	d523      	bpl.n	3418278c <HAL_RCC_GetCpuClockFreq+0x60>
34182744:	481d      	ldr	r0, [pc, #116]	@ (341827bc <HAL_RCC_GetCpuClockFreq+0x90>)
34182746:	4770      	bx	lr
34182748:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
3418274c:	d11c      	bne.n	34182788 <HAL_RCC_GetCpuClockFreq+0x5c>
3418274e:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
34182752:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34182756:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418275a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418275e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182762:	b510      	push	{r4, lr}
34182764:	f100 0401 	add.w	r4, r0, #1
34182768:	d01a      	beq.n	341827a0 <HAL_RCC_GetCpuClockFreq+0x74>
3418276a:	d811      	bhi.n	34182790 <HAL_RCC_GetCpuClockFreq+0x64>
3418276c:	b1fb      	cbz	r3, 341827ae <HAL_RCC_GetCpuClockFreq+0x82>
3418276e:	f002 fae5 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34182772:	fbb0 f0f4 	udiv	r0, r0, r4
34182776:	bd10      	pop	{r4, pc}
34182778:	4811      	ldr	r0, [pc, #68]	@ (341827c0 <HAL_RCC_GetCpuClockFreq+0x94>)
3418277a:	4770      	bx	lr
3418277c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418277e:	4811      	ldr	r0, [pc, #68]	@ (341827c4 <HAL_RCC_GetCpuClockFreq+0x98>)
34182780:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34182784:	40d8      	lsrs	r0, r3
34182786:	4770      	bx	lr
34182788:	2000      	movs	r0, #0
3418278a:	4770      	bx	lr
3418278c:	480e      	ldr	r0, [pc, #56]	@ (341827c8 <HAL_RCC_GetCpuClockFreq+0x9c>)
3418278e:	4770      	bx	lr
34182790:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182794:	d109      	bne.n	341827aa <HAL_RCC_GetCpuClockFreq+0x7e>
34182796:	f002 fc45 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
3418279a:	fbb0 f0f4 	udiv	r0, r0, r4
3418279e:	bd10      	pop	{r4, pc}
341827a0:	f002 fb86 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341827a4:	fbb0 f0f4 	udiv	r0, r0, r4
341827a8:	bd10      	pop	{r4, pc}
341827aa:	2000      	movs	r0, #0
341827ac:	bd10      	pop	{r4, pc}
341827ae:	f002 fa0b 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
341827b2:	fbb0 f0f4 	udiv	r0, r0, r4
341827b6:	bd10      	pop	{r4, pc}
341827b8:	56028000 	.word	0x56028000
341827bc:	00f42400 	.word	0x00f42400
341827c0:	02dc6c00 	.word	0x02dc6c00
341827c4:	03d09000 	.word	0x03d09000
341827c8:	003d0900 	.word	0x003d0900

341827cc <HAL_RCC_ClockConfig>:
341827cc:	2800      	cmp	r0, #0
341827ce:	f000 811b 	beq.w	34182a08 <HAL_RCC_ClockConfig+0x23c>
341827d2:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341827d6:	6803      	ldr	r3, [r0, #0]
341827d8:	4604      	mov	r4, r0
341827da:	f013 0108 	ands.w	r1, r3, #8
341827de:	d00b      	beq.n	341827f8 <HAL_RCC_ClockConfig+0x2c>
341827e0:	4896      	ldr	r0, [pc, #600]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
341827e2:	6925      	ldr	r5, [r4, #16]
341827e4:	6a42      	ldr	r2, [r0, #36]	@ 0x24
341827e6:	f002 0207 	and.w	r2, r2, #7
341827ea:	4295      	cmp	r5, r2
341827ec:	d904      	bls.n	341827f8 <HAL_RCC_ClockConfig+0x2c>
341827ee:	6a42      	ldr	r2, [r0, #36]	@ 0x24
341827f0:	f022 0207 	bic.w	r2, r2, #7
341827f4:	432a      	orrs	r2, r5
341827f6:	6242      	str	r2, [r0, #36]	@ 0x24
341827f8:	f013 0010 	ands.w	r0, r3, #16
341827fc:	d00b      	beq.n	34182816 <HAL_RCC_ClockConfig+0x4a>
341827fe:	4d8f      	ldr	r5, [pc, #572]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182800:	6966      	ldr	r6, [r4, #20]
34182802:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34182804:	f002 0270 	and.w	r2, r2, #112	@ 0x70
34182808:	4296      	cmp	r6, r2
3418280a:	d904      	bls.n	34182816 <HAL_RCC_ClockConfig+0x4a>
3418280c:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
3418280e:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
34182812:	4332      	orrs	r2, r6
34182814:	626a      	str	r2, [r5, #36]	@ 0x24
34182816:	f013 0520 	ands.w	r5, r3, #32
3418281a:	d00b      	beq.n	34182834 <HAL_RCC_ClockConfig+0x68>
3418281c:	4e87      	ldr	r6, [pc, #540]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
3418281e:	69a7      	ldr	r7, [r4, #24]
34182820:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34182822:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
34182826:	4297      	cmp	r7, r2
34182828:	d904      	bls.n	34182834 <HAL_RCC_ClockConfig+0x68>
3418282a:	6a72      	ldr	r2, [r6, #36]	@ 0x24
3418282c:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
34182830:	433a      	orrs	r2, r7
34182832:	6272      	str	r2, [r6, #36]	@ 0x24
34182834:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
34182838:	d00d      	beq.n	34182856 <HAL_RCC_ClockConfig+0x8a>
3418283a:	4f80      	ldr	r7, [pc, #512]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
3418283c:	f8d4 c01c 	ldr.w	ip, [r4, #28]
34182840:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182842:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34182846:	4594      	cmp	ip, r2
34182848:	d905      	bls.n	34182856 <HAL_RCC_ClockConfig+0x8a>
3418284a:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
3418284c:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
34182850:	ea42 020c 	orr.w	r2, r2, ip
34182854:	627a      	str	r2, [r7, #36]	@ 0x24
34182856:	075f      	lsls	r7, r3, #29
34182858:	d53e      	bpl.n	341828d8 <HAL_RCC_ClockConfig+0x10c>
3418285a:	4f78      	ldr	r7, [pc, #480]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
3418285c:	f8d4 c00c 	ldr.w	ip, [r4, #12]
34182860:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182862:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
34182866:	4594      	cmp	ip, r2
34182868:	d905      	bls.n	34182876 <HAL_RCC_ClockConfig+0xaa>
3418286a:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
3418286c:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
34182870:	ea42 020c 	orr.w	r2, r2, ip
34182874:	627a      	str	r2, [r7, #36]	@ 0x24
34182876:	07df      	lsls	r7, r3, #31
34182878:	d46c      	bmi.n	34182954 <HAL_RCC_ClockConfig+0x188>
3418287a:	079b      	lsls	r3, r3, #30
3418287c:	f140 80a2 	bpl.w	341829c4 <HAL_RCC_ClockConfig+0x1f8>
34182880:	68a6      	ldr	r6, [r4, #8]
34182882:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
34182886:	f000 80ac 	beq.w	341829e2 <HAL_RCC_ClockConfig+0x216>
3418288a:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
3418288e:	f000 80db 	beq.w	34182a48 <HAL_RCC_ClockConfig+0x27c>
34182892:	4b6a      	ldr	r3, [pc, #424]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182894:	685b      	ldr	r3, [r3, #4]
34182896:	2e00      	cmp	r6, #0
34182898:	f040 80b8 	bne.w	34182a0c <HAL_RCC_ClockConfig+0x240>
3418289c:	0718      	lsls	r0, r3, #28
3418289e:	f140 80a5 	bpl.w	341829ec <HAL_RCC_ClockConfig+0x220>
341828a2:	4d66      	ldr	r5, [pc, #408]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
341828a4:	f241 3788 	movw	r7, #5000	@ 0x1388
341828a8:	6a2b      	ldr	r3, [r5, #32]
341828aa:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
341828ae:	4333      	orrs	r3, r6
341828b0:	622b      	str	r3, [r5, #32]
341828b2:	f7fe fe9f 	bl	341815f4 <HAL_GetTick>
341828b6:	4606      	mov	r6, r0
341828b8:	e005      	b.n	341828c6 <HAL_RCC_ClockConfig+0xfa>
341828ba:	f7fe fe9b 	bl	341815f4 <HAL_GetTick>
341828be:	1b80      	subs	r0, r0, r6
341828c0:	42b8      	cmp	r0, r7
341828c2:	f200 8099 	bhi.w	341829f8 <HAL_RCC_ClockConfig+0x22c>
341828c6:	6a2b      	ldr	r3, [r5, #32]
341828c8:	68a2      	ldr	r2, [r4, #8]
341828ca:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341828ce:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
341828d2:	d1f2      	bne.n	341828ba <HAL_RCC_ClockConfig+0xee>
341828d4:	6823      	ldr	r3, [r4, #0]
341828d6:	e06b      	b.n	341829b0 <HAL_RCC_ClockConfig+0x1e4>
341828d8:	07da      	lsls	r2, r3, #31
341828da:	d43b      	bmi.n	34182954 <HAL_RCC_ClockConfig+0x188>
341828dc:	079b      	lsls	r3, r3, #30
341828de:	d4cf      	bmi.n	34182880 <HAL_RCC_ClockConfig+0xb4>
341828e0:	b159      	cbz	r1, 341828fa <HAL_RCC_ClockConfig+0x12e>
341828e2:	4a56      	ldr	r2, [pc, #344]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
341828e4:	6921      	ldr	r1, [r4, #16]
341828e6:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341828e8:	f003 0307 	and.w	r3, r3, #7
341828ec:	4299      	cmp	r1, r3
341828ee:	d204      	bcs.n	341828fa <HAL_RCC_ClockConfig+0x12e>
341828f0:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341828f2:	f023 0307 	bic.w	r3, r3, #7
341828f6:	430b      	orrs	r3, r1
341828f8:	6253      	str	r3, [r2, #36]	@ 0x24
341828fa:	b158      	cbz	r0, 34182914 <HAL_RCC_ClockConfig+0x148>
341828fc:	4a4f      	ldr	r2, [pc, #316]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
341828fe:	6961      	ldr	r1, [r4, #20]
34182900:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182902:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34182906:	4299      	cmp	r1, r3
34182908:	d204      	bcs.n	34182914 <HAL_RCC_ClockConfig+0x148>
3418290a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418290c:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
34182910:	430b      	orrs	r3, r1
34182912:	6253      	str	r3, [r2, #36]	@ 0x24
34182914:	b15d      	cbz	r5, 3418292e <HAL_RCC_ClockConfig+0x162>
34182916:	4a49      	ldr	r2, [pc, #292]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182918:	69a1      	ldr	r1, [r4, #24]
3418291a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418291c:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
34182920:	4299      	cmp	r1, r3
34182922:	d204      	bcs.n	3418292e <HAL_RCC_ClockConfig+0x162>
34182924:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182926:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
3418292a:	430b      	orrs	r3, r1
3418292c:	6253      	str	r3, [r2, #36]	@ 0x24
3418292e:	b15e      	cbz	r6, 34182948 <HAL_RCC_ClockConfig+0x17c>
34182930:	4a42      	ldr	r2, [pc, #264]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182932:	69e1      	ldr	r1, [r4, #28]
34182934:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182936:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
3418293a:	4299      	cmp	r1, r3
3418293c:	d204      	bcs.n	34182948 <HAL_RCC_ClockConfig+0x17c>
3418293e:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182940:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
34182944:	430b      	orrs	r3, r1
34182946:	6253      	str	r3, [r2, #36]	@ 0x24
34182948:	4b3d      	ldr	r3, [pc, #244]	@ (34182a40 <HAL_RCC_ClockConfig+0x274>)
3418294a:	6818      	ldr	r0, [r3, #0]
3418294c:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34182950:	f7fe be0c 	b.w	3418156c <HAL_InitTick>
34182954:	6866      	ldr	r6, [r4, #4]
34182956:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
3418295a:	d050      	beq.n	341829fe <HAL_RCC_ClockConfig+0x232>
3418295c:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
34182960:	d057      	beq.n	34182a12 <HAL_RCC_ClockConfig+0x246>
34182962:	4b36      	ldr	r3, [pc, #216]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182964:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
34182968:	685b      	ldr	r3, [r3, #4]
3418296a:	d042      	beq.n	341829f2 <HAL_RCC_ClockConfig+0x226>
3418296c:	071f      	lsls	r7, r3, #28
3418296e:	d53d      	bpl.n	341829ec <HAL_RCC_ClockConfig+0x220>
34182970:	4d32      	ldr	r5, [pc, #200]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182972:	f241 3788 	movw	r7, #5000	@ 0x1388
34182976:	6a2b      	ldr	r3, [r5, #32]
34182978:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
3418297c:	4333      	orrs	r3, r6
3418297e:	622b      	str	r3, [r5, #32]
34182980:	f7fe fe38 	bl	341815f4 <HAL_GetTick>
34182984:	4606      	mov	r6, r0
34182986:	e004      	b.n	34182992 <HAL_RCC_ClockConfig+0x1c6>
34182988:	f7fe fe34 	bl	341815f4 <HAL_GetTick>
3418298c:	1b80      	subs	r0, r0, r6
3418298e:	42b8      	cmp	r0, r7
34182990:	d832      	bhi.n	341829f8 <HAL_RCC_ClockConfig+0x22c>
34182992:	6a2b      	ldr	r3, [r5, #32]
34182994:	6862      	ldr	r2, [r4, #4]
34182996:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
3418299a:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
3418299e:	d1f3      	bne.n	34182988 <HAL_RCC_ClockConfig+0x1bc>
341829a0:	f7ff fec4 	bl	3418272c <HAL_RCC_GetCpuClockFreq>
341829a4:	6823      	ldr	r3, [r4, #0]
341829a6:	4a27      	ldr	r2, [pc, #156]	@ (34182a44 <HAL_RCC_ClockConfig+0x278>)
341829a8:	079e      	lsls	r6, r3, #30
341829aa:	6010      	str	r0, [r2, #0]
341829ac:	f53f af68 	bmi.w	34182880 <HAL_RCC_ClockConfig+0xb4>
341829b0:	075a      	lsls	r2, r3, #29
341829b2:	f003 0108 	and.w	r1, r3, #8
341829b6:	f003 0010 	and.w	r0, r3, #16
341829ba:	f003 0520 	and.w	r5, r3, #32
341829be:	f003 0640 	and.w	r6, r3, #64	@ 0x40
341829c2:	d58d      	bpl.n	341828e0 <HAL_RCC_ClockConfig+0x114>
341829c4:	4a1d      	ldr	r2, [pc, #116]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
341829c6:	68e7      	ldr	r7, [r4, #12]
341829c8:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341829ca:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
341829ce:	429f      	cmp	r7, r3
341829d0:	d286      	bcs.n	341828e0 <HAL_RCC_ClockConfig+0x114>
341829d2:	6a53      	ldr	r3, [r2, #36]	@ 0x24
341829d4:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
341829d8:	433b      	orrs	r3, r7
341829da:	6253      	str	r3, [r2, #36]	@ 0x24
341829dc:	2900      	cmp	r1, #0
341829de:	d08c      	beq.n	341828fa <HAL_RCC_ClockConfig+0x12e>
341829e0:	e77f      	b.n	341828e2 <HAL_RCC_ClockConfig+0x116>
341829e2:	4b16      	ldr	r3, [pc, #88]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
341829e4:	685b      	ldr	r3, [r3, #4]
341829e6:	06dd      	lsls	r5, r3, #27
341829e8:	f53f af5b 	bmi.w	341828a2 <HAL_RCC_ClockConfig+0xd6>
341829ec:	2001      	movs	r0, #1
341829ee:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341829f2:	075b      	lsls	r3, r3, #29
341829f4:	d4bc      	bmi.n	34182970 <HAL_RCC_ClockConfig+0x1a4>
341829f6:	e7f9      	b.n	341829ec <HAL_RCC_ClockConfig+0x220>
341829f8:	2003      	movs	r0, #3
341829fa:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341829fe:	4b0f      	ldr	r3, [pc, #60]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182a00:	685b      	ldr	r3, [r3, #4]
34182a02:	06da      	lsls	r2, r3, #27
34182a04:	d4b4      	bmi.n	34182970 <HAL_RCC_ClockConfig+0x1a4>
34182a06:	e7f1      	b.n	341829ec <HAL_RCC_ClockConfig+0x220>
34182a08:	2001      	movs	r0, #1
34182a0a:	4770      	bx	lr
34182a0c:	0759      	lsls	r1, r3, #29
34182a0e:	d5ed      	bpl.n	341829ec <HAL_RCC_ClockConfig+0x220>
34182a10:	e747      	b.n	341828a2 <HAL_RCC_ClockConfig+0xd6>
34182a12:	4f0a      	ldr	r7, [pc, #40]	@ (34182a3c <HAL_RCC_ClockConfig+0x270>)
34182a14:	6a25      	ldr	r5, [r4, #32]
34182a16:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
34182a1a:	4629      	mov	r1, r5
34182a1c:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182a20:	f7ff f888 	bl	34181b34 <RCC_IC_CheckPLLSources>
34182a24:	2801      	cmp	r0, #1
34182a26:	d1e1      	bne.n	341829ec <HAL_RCC_ClockConfig+0x220>
34182a28:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34182a2a:	3b01      	subs	r3, #1
34182a2c:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
34182a30:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
34182a34:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
34182a38:	e79a      	b.n	34182970 <HAL_RCC_ClockConfig+0x1a4>
34182a3a:	bf00      	nop
34182a3c:	56028000 	.word	0x56028000
34182a40:	341c7f50 	.word	0x341c7f50
34182a44:	341c7f54 	.word	0x341c7f54
34182a48:	4d1b      	ldr	r5, [pc, #108]	@ (34182ab8 <HAL_RCC_ClockConfig+0x2ec>)
34182a4a:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
34182a4c:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
34182a50:	4639      	mov	r1, r7
34182a52:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182a56:	f7ff f86d 	bl	34181b34 <RCC_IC_CheckPLLSources>
34182a5a:	2801      	cmp	r0, #1
34182a5c:	d1c6      	bne.n	341829ec <HAL_RCC_ClockConfig+0x220>
34182a5e:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
34182a62:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
34182a66:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182a6a:	4641      	mov	r1, r8
34182a6c:	f7ff f862 	bl	34181b34 <RCC_IC_CheckPLLSources>
34182a70:	2801      	cmp	r0, #1
34182a72:	d1bb      	bne.n	341829ec <HAL_RCC_ClockConfig+0x220>
34182a74:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
34182a78:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
34182a7c:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182a80:	4649      	mov	r1, r9
34182a82:	f7ff f857 	bl	34181b34 <RCC_IC_CheckPLLSources>
34182a86:	2801      	cmp	r0, #1
34182a88:	d1b0      	bne.n	341829ec <HAL_RCC_ClockConfig+0x220>
34182a8a:	f240 4222 	movw	r2, #1058	@ 0x422
34182a8e:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
34182a90:	3b01      	subs	r3, #1
34182a92:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
34182a96:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
34182a9a:	6b63      	ldr	r3, [r4, #52]	@ 0x34
34182a9c:	3b01      	subs	r3, #1
34182a9e:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
34182aa2:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
34182aa6:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
34182aa8:	3b01      	subs	r3, #1
34182aaa:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
34182aae:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
34182ab2:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
34182ab6:	e6f4      	b.n	341828a2 <HAL_RCC_ClockConfig+0xd6>
34182ab8:	56028000 	.word	0x56028000

34182abc <HAL_RCC_GetSysClockFreq>:
34182abc:	4a22      	ldr	r2, [pc, #136]	@ (34182b48 <HAL_RCC_GetSysClockFreq+0x8c>)
34182abe:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
34182ac2:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
34182ac6:	6a13      	ldr	r3, [r2, #32]
34182ac8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182acc:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182ad0:	d01a      	beq.n	34182b08 <HAL_RCC_GetSysClockFreq+0x4c>
34182ad2:	d805      	bhi.n	34182ae0 <HAL_RCC_GetSysClockFreq+0x24>
34182ad4:	b1d3      	cbz	r3, 34182b0c <HAL_RCC_GetSysClockFreq+0x50>
34182ad6:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182ad8:	059b      	lsls	r3, r3, #22
34182ada:	d51f      	bpl.n	34182b1c <HAL_RCC_GetSysClockFreq+0x60>
34182adc:	481b      	ldr	r0, [pc, #108]	@ (34182b4c <HAL_RCC_GetSysClockFreq+0x90>)
34182ade:	4770      	bx	lr
34182ae0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182ae4:	d118      	bne.n	34182b18 <HAL_RCC_GetSysClockFreq+0x5c>
34182ae6:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182aea:	f3c0 4007 	ubfx	r0, r0, #16, #8
34182aee:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182af2:	b510      	push	{r4, lr}
34182af4:	f100 0401 	add.w	r4, r0, #1
34182af8:	d01a      	beq.n	34182b30 <HAL_RCC_GetSysClockFreq+0x74>
34182afa:	d811      	bhi.n	34182b20 <HAL_RCC_GetSysClockFreq+0x64>
34182afc:	b1f9      	cbz	r1, 34182b3e <HAL_RCC_GetSysClockFreq+0x82>
34182afe:	f002 f91d 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34182b02:	fbb0 f0f4 	udiv	r0, r0, r4
34182b06:	bd10      	pop	{r4, pc}
34182b08:	4811      	ldr	r0, [pc, #68]	@ (34182b50 <HAL_RCC_GetSysClockFreq+0x94>)
34182b0a:	4770      	bx	lr
34182b0c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34182b0e:	4811      	ldr	r0, [pc, #68]	@ (34182b54 <HAL_RCC_GetSysClockFreq+0x98>)
34182b10:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34182b14:	40d8      	lsrs	r0, r3
34182b16:	4770      	bx	lr
34182b18:	2000      	movs	r0, #0
34182b1a:	4770      	bx	lr
34182b1c:	480e      	ldr	r0, [pc, #56]	@ (34182b58 <HAL_RCC_GetSysClockFreq+0x9c>)
34182b1e:	4770      	bx	lr
34182b20:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182b24:	d109      	bne.n	34182b3a <HAL_RCC_GetSysClockFreq+0x7e>
34182b26:	f002 fa7d 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34182b2a:	fbb0 f0f4 	udiv	r0, r0, r4
34182b2e:	bd10      	pop	{r4, pc}
34182b30:	f002 f9be 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34182b34:	fbb0 f0f4 	udiv	r0, r0, r4
34182b38:	bd10      	pop	{r4, pc}
34182b3a:	2000      	movs	r0, #0
34182b3c:	bd10      	pop	{r4, pc}
34182b3e:	f002 f843 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34182b42:	fbb0 f0f4 	udiv	r0, r0, r4
34182b46:	bd10      	pop	{r4, pc}
34182b48:	56028000 	.word	0x56028000
34182b4c:	00f42400 	.word	0x00f42400
34182b50:	02dc6c00 	.word	0x02dc6c00
34182b54:	03d09000 	.word	0x03d09000
34182b58:	003d0900 	.word	0x003d0900
34182b5c:	00000000 	.word	0x00000000

34182b60 <HAL_RCC_GetClockConfig>:
34182b60:	227f      	movs	r2, #127	@ 0x7f
34182b62:	4b25      	ldr	r3, [pc, #148]	@ (34182bf8 <HAL_RCC_GetClockConfig+0x98>)
34182b64:	b410      	push	{r4}
34182b66:	6002      	str	r2, [r0, #0]
34182b68:	6a1a      	ldr	r2, [r3, #32]
34182b6a:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34182be8 <HAL_RCC_GetClockConfig+0x88>
34182b6e:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34182bf0 <HAL_RCC_GetClockConfig+0x90>
34182b72:	0912      	lsrs	r2, r2, #4
34182b74:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
34182b78:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
34182b7c:	e9c0 4201 	strd	r4, r2, [r0, #4]
34182b80:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34182b82:	f85d 4b04 	ldr.w	r4, [sp], #4
34182b86:	eea6 2b10 	vdup.32	q3, r2
34182b8a:	ef06 6154 	vand	q3, q3, q2
34182b8e:	ed80 7f03 	vstrw.32	q3, [r0, #12]
34182b92:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34182b96:	61c2      	str	r2, [r0, #28]
34182b98:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
34182b9c:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182ba0:	3101      	adds	r1, #1
34182ba2:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182ba6:	e9c0 2108 	strd	r2, r1, [r0, #32]
34182baa:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182bae:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182bb2:	3101      	adds	r1, #1
34182bb4:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182bb8:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
34182bbc:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34182bc0:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182bc4:	3101      	adds	r1, #1
34182bc6:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182bca:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
34182bce:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182bd2:	f3c3 4207 	ubfx	r2, r3, #16, #8
34182bd6:	3201      	adds	r2, #1
34182bd8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182bdc:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
34182be0:	4770      	bx	lr
34182be2:	bf00      	nop
34182be4:	f3af 8000 	nop.w
34182be8:	00700000 	.word	0x00700000
34182bec:	00000007 	.word	0x00000007
34182bf0:	00000070 	.word	0x00000070
34182bf4:	00007000 	.word	0x00007000
34182bf8:	56028000 	.word	0x56028000

34182bfc <HAL_RCCEx_PeriphCLKConfig>:
34182bfc:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34182c00:	e9d0 3200 	ldrd	r3, r2, [r0]
34182c04:	011e      	lsls	r6, r3, #4
34182c06:	4604      	mov	r4, r0
34182c08:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
34182c0c:	d51c      	bpl.n	34182c48 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34182c0e:	4915      	ldr	r1, [pc, #84]	@ (34182c64 <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182c10:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
34182c14:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
34182c18:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
34182c1c:	f040 879d 	bne.w	34183b5a <HAL_RCCEx_PeriphCLKConfig+0xf5e>
34182c20:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
34182c24:	f001 87b3 	beq.w	34184b8e <HAL_RCCEx_PeriphCLKConfig+0x1f92>
34182c28:	f400 7640 	and.w	r6, r0, #768	@ 0x300
34182c2c:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
34182c30:	f001 80cc 	beq.w	34183dcc <HAL_RCCEx_PeriphCLKConfig+0x11d0>
34182c34:	f04f 0800 	mov.w	r8, #0
34182c38:	4d0a      	ldr	r5, [pc, #40]	@ (34182c64 <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182c3a:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182c3e:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
34182c42:	4331      	orrs	r1, r6
34182c44:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182c48:	0759      	lsls	r1, r3, #29
34182c4a:	d528      	bpl.n	34182c9e <HAL_RCCEx_PeriphCLKConfig+0xa2>
34182c4c:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
34182c50:	1ef1      	subs	r1, r6, #3
34182c52:	2904      	cmp	r1, #4
34182c54:	d81b      	bhi.n	34182c8e <HAL_RCCEx_PeriphCLKConfig+0x92>
34182c56:	e8df f011 	tbh	[pc, r1, lsl #1]
34182c5a:	07d3      	.short	0x07d3
34182c5c:	07920007 	.word	0x07920007
34182c60:	07bc07a7 	.word	0x07bc07a7
34182c64:	56028000 	.word	0x56028000
34182c68:	f04f 0c10 	mov.w	ip, #16
34182c6c:	4dbe      	ldr	r5, [pc, #760]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182c6e:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34182c70:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
34182c74:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34182c76:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182c7a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34182c7e:	3f01      	subs	r7, #1
34182c80:	4301      	orrs	r1, r0
34182c82:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34182c86:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
34182c8a:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34182c8e:	4db6      	ldr	r5, [pc, #728]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182c90:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182c94:	f021 0107 	bic.w	r1, r1, #7
34182c98:	4331      	orrs	r1, r6
34182c9a:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182c9e:	0257      	lsls	r7, r2, #9
34182ca0:	d51e      	bpl.n	34182ce0 <HAL_RCCEx_PeriphCLKConfig+0xe4>
34182ca2:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
34182ca6:	4db1      	ldr	r5, [pc, #708]	@ (34182f6c <HAL_RCCEx_PeriphCLKConfig+0x370>)
34182ca8:	42a9      	cmp	r1, r5
34182caa:	f001 813f 	beq.w	34183f2c <HAL_RCCEx_PeriphCLKConfig+0x1330>
34182cae:	4db0      	ldr	r5, [pc, #704]	@ (34182f70 <HAL_RCCEx_PeriphCLKConfig+0x374>)
34182cb0:	42a9      	cmp	r1, r5
34182cb2:	f001 8684 	beq.w	341849be <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
34182cb6:	4daf      	ldr	r5, [pc, #700]	@ (34182f74 <HAL_RCCEx_PeriphCLKConfig+0x378>)
34182cb8:	42a9      	cmp	r1, r5
34182cba:	f000 87e8 	beq.w	34183c8e <HAL_RCCEx_PeriphCLKConfig+0x1092>
34182cbe:	4eae      	ldr	r6, [pc, #696]	@ (34182f78 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182cc0:	b2cf      	uxtb	r7, r1
34182cc2:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182cc6:	59bd      	ldr	r5, [r7, r6]
34182cc8:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182ccc:	fa0c fc0e 	lsl.w	ip, ip, lr
34182cd0:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182cd4:	ea25 050c 	bic.w	r5, r5, ip
34182cd8:	fa01 f10e 	lsl.w	r1, r1, lr
34182cdc:	4329      	orrs	r1, r5
34182cde:	51b9      	str	r1, [r7, r6]
34182ce0:	0216      	lsls	r6, r2, #8
34182ce2:	d51e      	bpl.n	34182d22 <HAL_RCCEx_PeriphCLKConfig+0x126>
34182ce4:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
34182ce8:	4da4      	ldr	r5, [pc, #656]	@ (34182f7c <HAL_RCCEx_PeriphCLKConfig+0x380>)
34182cea:	42a9      	cmp	r1, r5
34182cec:	f001 8133 	beq.w	34183f56 <HAL_RCCEx_PeriphCLKConfig+0x135a>
34182cf0:	4da3      	ldr	r5, [pc, #652]	@ (34182f80 <HAL_RCCEx_PeriphCLKConfig+0x384>)
34182cf2:	42a9      	cmp	r1, r5
34182cf4:	f001 8678 	beq.w	341849e8 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
34182cf8:	4da2      	ldr	r5, [pc, #648]	@ (34182f84 <HAL_RCCEx_PeriphCLKConfig+0x388>)
34182cfa:	42a9      	cmp	r1, r5
34182cfc:	f000 87cd 	beq.w	34183c9a <HAL_RCCEx_PeriphCLKConfig+0x109e>
34182d00:	4e9d      	ldr	r6, [pc, #628]	@ (34182f78 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182d02:	b2cf      	uxtb	r7, r1
34182d04:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182d08:	59bd      	ldr	r5, [r7, r6]
34182d0a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182d0e:	fa0c fc0e 	lsl.w	ip, ip, lr
34182d12:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182d16:	ea25 050c 	bic.w	r5, r5, ip
34182d1a:	fa01 f10e 	lsl.w	r1, r1, lr
34182d1e:	4329      	orrs	r1, r5
34182d20:	51b9      	str	r1, [r7, r6]
34182d22:	01d5      	lsls	r5, r2, #7
34182d24:	d51e      	bpl.n	34182d64 <HAL_RCCEx_PeriphCLKConfig+0x168>
34182d26:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
34182d2a:	4d97      	ldr	r5, [pc, #604]	@ (34182f88 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
34182d2c:	42a9      	cmp	r1, r5
34182d2e:	f001 8165 	beq.w	34183ffc <HAL_RCCEx_PeriphCLKConfig+0x1400>
34182d32:	4d96      	ldr	r5, [pc, #600]	@ (34182f8c <HAL_RCCEx_PeriphCLKConfig+0x390>)
34182d34:	42a9      	cmp	r1, r5
34182d36:	f001 862d 	beq.w	34184994 <HAL_RCCEx_PeriphCLKConfig+0x1d98>
34182d3a:	4d95      	ldr	r5, [pc, #596]	@ (34182f90 <HAL_RCCEx_PeriphCLKConfig+0x394>)
34182d3c:	42a9      	cmp	r1, r5
34182d3e:	f000 8794 	beq.w	34183c6a <HAL_RCCEx_PeriphCLKConfig+0x106e>
34182d42:	4e8d      	ldr	r6, [pc, #564]	@ (34182f78 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182d44:	b2cf      	uxtb	r7, r1
34182d46:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182d4a:	59bd      	ldr	r5, [r7, r6]
34182d4c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182d50:	fa0c fc0e 	lsl.w	ip, ip, lr
34182d54:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182d58:	ea25 050c 	bic.w	r5, r5, ip
34182d5c:	fa01 f10e 	lsl.w	r1, r1, lr
34182d60:	4329      	orrs	r1, r5
34182d62:	51b9      	str	r1, [r7, r6]
34182d64:	0518      	lsls	r0, r3, #20
34182d66:	d512      	bpl.n	34182d8e <HAL_RCCEx_PeriphCLKConfig+0x192>
34182d68:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
34182d6c:	2d20      	cmp	r5, #32
34182d6e:	f001 825b 	beq.w	34184228 <HAL_RCCEx_PeriphCLKConfig+0x162c>
34182d72:	2d30      	cmp	r5, #48	@ 0x30
34182d74:	f001 84a6 	beq.w	341846c4 <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
34182d78:	2d10      	cmp	r5, #16
34182d7a:	f000 87a0 	beq.w	34183cbe <HAL_RCCEx_PeriphCLKConfig+0x10c2>
34182d7e:	4e7a      	ldr	r6, [pc, #488]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182d80:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34182d84:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34182d88:	4329      	orrs	r1, r5
34182d8a:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34182d8e:	0059      	lsls	r1, r3, #1
34182d90:	d51e      	bpl.n	34182dd0 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
34182d92:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
34182d96:	4d7f      	ldr	r5, [pc, #508]	@ (34182f94 <HAL_RCCEx_PeriphCLKConfig+0x398>)
34182d98:	42a9      	cmp	r1, r5
34182d9a:	f001 811a 	beq.w	34183fd2 <HAL_RCCEx_PeriphCLKConfig+0x13d6>
34182d9e:	4d7e      	ldr	r5, [pc, #504]	@ (34182f98 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
34182da0:	42a9      	cmp	r1, r5
34182da2:	f001 85e2 	beq.w	3418496a <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
34182da6:	4d7d      	ldr	r5, [pc, #500]	@ (34182f9c <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
34182da8:	42a9      	cmp	r1, r5
34182daa:	f000 8758 	beq.w	34183c5e <HAL_RCCEx_PeriphCLKConfig+0x1062>
34182dae:	4e72      	ldr	r6, [pc, #456]	@ (34182f78 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182db0:	b2cf      	uxtb	r7, r1
34182db2:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182db6:	59bd      	ldr	r5, [r7, r6]
34182db8:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182dbc:	fa0c fc0e 	lsl.w	ip, ip, lr
34182dc0:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182dc4:	ea25 050c 	bic.w	r5, r5, ip
34182dc8:	fa01 f10e 	lsl.w	r1, r1, lr
34182dcc:	4329      	orrs	r1, r5
34182dce:	51b9      	str	r1, [r7, r6]
34182dd0:	2b00      	cmp	r3, #0
34182dd2:	da1e      	bge.n	34182e12 <HAL_RCCEx_PeriphCLKConfig+0x216>
34182dd4:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
34182dd8:	4d71      	ldr	r5, [pc, #452]	@ (34182fa0 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
34182dda:	42a9      	cmp	r1, r5
34182ddc:	f001 807c 	beq.w	34183ed8 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
34182de0:	4d70      	ldr	r5, [pc, #448]	@ (34182fa4 <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
34182de2:	42a9      	cmp	r1, r5
34182de4:	f001 867d 	beq.w	34184ae2 <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
34182de8:	4d6f      	ldr	r5, [pc, #444]	@ (34182fa8 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
34182dea:	42a9      	cmp	r1, r5
34182dec:	f000 875b 	beq.w	34183ca6 <HAL_RCCEx_PeriphCLKConfig+0x10aa>
34182df0:	4e61      	ldr	r6, [pc, #388]	@ (34182f78 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182df2:	b2cf      	uxtb	r7, r1
34182df4:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182df8:	59bd      	ldr	r5, [r7, r6]
34182dfa:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182dfe:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e02:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e06:	ea25 050c 	bic.w	r5, r5, ip
34182e0a:	fa01 f10e 	lsl.w	r1, r1, lr
34182e0e:	4329      	orrs	r1, r5
34182e10:	51b9      	str	r1, [r7, r6]
34182e12:	07df      	lsls	r7, r3, #31
34182e14:	d51a      	bpl.n	34182e4c <HAL_RCCEx_PeriphCLKConfig+0x250>
34182e16:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
34182e1a:	2d20      	cmp	r5, #32
34182e1c:	f001 8230 	beq.w	34184280 <HAL_RCCEx_PeriphCLKConfig+0x1684>
34182e20:	2d30      	cmp	r5, #48	@ 0x30
34182e22:	f001 84a3 	beq.w	3418476c <HAL_RCCEx_PeriphCLKConfig+0x1b70>
34182e26:	2d10      	cmp	r5, #16
34182e28:	f000 8725 	beq.w	34183c76 <HAL_RCCEx_PeriphCLKConfig+0x107a>
34182e2c:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
34182e30:	4e4d      	ldr	r6, [pc, #308]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182e32:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
34182e36:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182e3a:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
34182e3e:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
34182e42:	4329      	orrs	r1, r5
34182e44:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
34182e48:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182e4c:	079e      	lsls	r6, r3, #30
34182e4e:	d512      	bpl.n	34182e76 <HAL_RCCEx_PeriphCLKConfig+0x27a>
34182e50:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
34182e54:	2d02      	cmp	r5, #2
34182e56:	f001 81bd 	beq.w	341841d4 <HAL_RCCEx_PeriphCLKConfig+0x15d8>
34182e5a:	2d03      	cmp	r5, #3
34182e5c:	f001 8447 	beq.w	341846ee <HAL_RCCEx_PeriphCLKConfig+0x1af2>
34182e60:	2d01      	cmp	r5, #1
34182e62:	f000 8732 	beq.w	34183cca <HAL_RCCEx_PeriphCLKConfig+0x10ce>
34182e66:	4e40      	ldr	r6, [pc, #256]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182e68:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182e6c:	f021 0107 	bic.w	r1, r1, #7
34182e70:	4329      	orrs	r1, r5
34182e72:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182e76:	071d      	lsls	r5, r3, #28
34182e78:	d515      	bpl.n	34182ea6 <HAL_RCCEx_PeriphCLKConfig+0x2aa>
34182e7a:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
34182e7e:	4d3a      	ldr	r5, [pc, #232]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182e80:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
34182e84:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
34182e88:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
34182e8c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182e90:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
34182e94:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34182e98:	4331      	orrs	r1, r6
34182e9a:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34182e9e:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
34182ea2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34182ea6:	06d8      	lsls	r0, r3, #27
34182ea8:	d514      	bpl.n	34182ed4 <HAL_RCCEx_PeriphCLKConfig+0x2d8>
34182eaa:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
34182eae:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34182eb2:	f001 80cd 	beq.w	34184050 <HAL_RCCEx_PeriphCLKConfig+0x1454>
34182eb6:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34182eba:	d103      	bne.n	34182ec4 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34182ebc:	2640      	movs	r6, #64	@ 0x40
34182ebe:	492a      	ldr	r1, [pc, #168]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ec0:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34182ec4:	4e28      	ldr	r6, [pc, #160]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ec6:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182eca:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
34182ece:	4329      	orrs	r1, r5
34182ed0:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182ed4:	0699      	lsls	r1, r3, #26
34182ed6:	d514      	bpl.n	34182f02 <HAL_RCCEx_PeriphCLKConfig+0x306>
34182ed8:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
34182edc:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
34182ee0:	f001 80a1 	beq.w	34184026 <HAL_RCCEx_PeriphCLKConfig+0x142a>
34182ee4:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34182ee8:	d103      	bne.n	34182ef2 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34182eea:	2640      	movs	r6, #64	@ 0x40
34182eec:	491e      	ldr	r1, [pc, #120]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182eee:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34182ef2:	4e1d      	ldr	r6, [pc, #116]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ef4:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
34182ef8:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
34182efc:	4329      	orrs	r1, r5
34182efe:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
34182f02:	065f      	lsls	r7, r3, #25
34182f04:	d509      	bpl.n	34182f1a <HAL_RCCEx_PeriphCLKConfig+0x31e>
34182f06:	4d18      	ldr	r5, [pc, #96]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f08:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
34182f0c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34182f10:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34182f14:	4331      	orrs	r1, r6
34182f16:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34182f1a:	061e      	lsls	r6, r3, #24
34182f1c:	d509      	bpl.n	34182f32 <HAL_RCCEx_PeriphCLKConfig+0x336>
34182f1e:	4d12      	ldr	r5, [pc, #72]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f20:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
34182f24:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34182f28:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
34182f2c:	4331      	orrs	r1, r6
34182f2e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34182f32:	05dd      	lsls	r5, r3, #23
34182f34:	d509      	bpl.n	34182f4a <HAL_RCCEx_PeriphCLKConfig+0x34e>
34182f36:	4d0c      	ldr	r5, [pc, #48]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f38:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
34182f3c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34182f40:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
34182f44:	4331      	orrs	r1, r6
34182f46:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34182f4a:	0598      	lsls	r0, r3, #22
34182f4c:	d53b      	bpl.n	34182fc6 <HAL_RCCEx_PeriphCLKConfig+0x3ca>
34182f4e:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
34182f52:	2e02      	cmp	r6, #2
34182f54:	f001 8093 	beq.w	3418407e <HAL_RCCEx_PeriphCLKConfig+0x1482>
34182f58:	2e01      	cmp	r6, #1
34182f5a:	d127      	bne.n	34182fac <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34182f5c:	2540      	movs	r5, #64	@ 0x40
34182f5e:	4902      	ldr	r1, [pc, #8]	@ (34182f68 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f60:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34182f64:	e022      	b.n	34182fac <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34182f66:	bf00      	nop
34182f68:	56028000 	.word	0x56028000
34182f6c:	03020014 	.word	0x03020014
34182f70:	03030014 	.word	0x03030014
34182f74:	03010014 	.word	0x03010014
34182f78:	56028144 	.word	0x56028144
34182f7c:	03020414 	.word	0x03020414
34182f80:	03030414 	.word	0x03030414
34182f84:	03010414 	.word	0x03010414
34182f88:	03020814 	.word	0x03020814
34182f8c:	03030814 	.word	0x03030814
34182f90:	03010814 	.word	0x03010814
34182f94:	0302001c 	.word	0x0302001c
34182f98:	0303001c 	.word	0x0303001c
34182f9c:	0301001c 	.word	0x0301001c
34182fa0:	0302041c 	.word	0x0302041c
34182fa4:	0303041c 	.word	0x0303041c
34182fa8:	0301041c 	.word	0x0301041c
34182fac:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
34182fb0:	4fb6      	ldr	r7, [pc, #728]	@ (3418328c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34182fb2:	1e4d      	subs	r5, r1, #1
34182fb4:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
34182fb8:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
34182fbc:	4331      	orrs	r1, r6
34182fbe:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
34182fc2:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
34182fc6:	0559      	lsls	r1, r3, #21
34182fc8:	d512      	bpl.n	34182ff0 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
34182fca:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
34182fce:	2d02      	cmp	r5, #2
34182fd0:	f001 813f 	beq.w	34184252 <HAL_RCCEx_PeriphCLKConfig+0x1656>
34182fd4:	2d01      	cmp	r5, #1
34182fd6:	d103      	bne.n	34182fe0 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34182fd8:	2640      	movs	r6, #64	@ 0x40
34182fda:	49ac      	ldr	r1, [pc, #688]	@ (3418328c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34182fdc:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34182fe0:	4eaa      	ldr	r6, [pc, #680]	@ (3418328c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34182fe2:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34182fe6:	f021 0103 	bic.w	r1, r1, #3
34182fea:	4329      	orrs	r1, r5
34182fec:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34182ff0:	04df      	lsls	r7, r3, #19
34182ff2:	d51e      	bpl.n	34183032 <HAL_RCCEx_PeriphCLKConfig+0x436>
34182ff4:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
34182ff8:	4da5      	ldr	r5, [pc, #660]	@ (34183290 <HAL_RCCEx_PeriphCLKConfig+0x694>)
34182ffa:	42a9      	cmp	r1, r5
34182ffc:	f001 806b 	beq.w	341840d6 <HAL_RCCEx_PeriphCLKConfig+0x14da>
34183000:	4da4      	ldr	r5, [pc, #656]	@ (34183294 <HAL_RCCEx_PeriphCLKConfig+0x698>)
34183002:	42a9      	cmp	r1, r5
34183004:	f001 8487 	beq.w	34184916 <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
34183008:	4da3      	ldr	r5, [pc, #652]	@ (34183298 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
3418300a:	42a9      	cmp	r1, r5
3418300c:	f000 860f 	beq.w	34183c2e <HAL_RCCEx_PeriphCLKConfig+0x1032>
34183010:	4ea2      	ldr	r6, [pc, #648]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183012:	b2cf      	uxtb	r7, r1
34183014:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183018:	59bd      	ldr	r5, [r7, r6]
3418301a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418301e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183022:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183026:	ea25 050c 	bic.w	r5, r5, ip
3418302a:	fa01 f10e 	lsl.w	r1, r1, lr
3418302e:	4329      	orrs	r1, r5
34183030:	51b9      	str	r1, [r7, r6]
34183032:	049e      	lsls	r6, r3, #18
34183034:	d51e      	bpl.n	34183074 <HAL_RCCEx_PeriphCLKConfig+0x478>
34183036:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
3418303a:	4d99      	ldr	r5, [pc, #612]	@ (341832a0 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
3418303c:	42a9      	cmp	r1, r5
3418303e:	f001 8134 	beq.w	341842aa <HAL_RCCEx_PeriphCLKConfig+0x16ae>
34183042:	4d98      	ldr	r5, [pc, #608]	@ (341832a4 <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
34183044:	42a9      	cmp	r1, r5
34183046:	f001 83a9 	beq.w	3418479c <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
3418304a:	4d97      	ldr	r5, [pc, #604]	@ (341832a8 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
3418304c:	42a9      	cmp	r1, r5
3418304e:	f000 8600 	beq.w	34183c52 <HAL_RCCEx_PeriphCLKConfig+0x1056>
34183052:	4e92      	ldr	r6, [pc, #584]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183054:	b2cf      	uxtb	r7, r1
34183056:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418305a:	59bd      	ldr	r5, [r7, r6]
3418305c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183060:	fa0c fc0e 	lsl.w	ip, ip, lr
34183064:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183068:	ea25 050c 	bic.w	r5, r5, ip
3418306c:	fa01 f10e 	lsl.w	r1, r1, lr
34183070:	4329      	orrs	r1, r5
34183072:	51b9      	str	r1, [r7, r6]
34183074:	045d      	lsls	r5, r3, #17
34183076:	d51e      	bpl.n	341830b6 <HAL_RCCEx_PeriphCLKConfig+0x4ba>
34183078:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
3418307c:	4d8b      	ldr	r5, [pc, #556]	@ (341832ac <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
3418307e:	42a9      	cmp	r1, r5
34183080:	f001 803e 	beq.w	34184100 <HAL_RCCEx_PeriphCLKConfig+0x1504>
34183084:	4d8a      	ldr	r5, [pc, #552]	@ (341832b0 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
34183086:	42a9      	cmp	r1, r5
34183088:	f001 845a 	beq.w	34184940 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
3418308c:	4d89      	ldr	r5, [pc, #548]	@ (341832b4 <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
3418308e:	42a9      	cmp	r1, r5
34183090:	f000 85d9 	beq.w	34183c46 <HAL_RCCEx_PeriphCLKConfig+0x104a>
34183094:	4e81      	ldr	r6, [pc, #516]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183096:	b2cf      	uxtb	r7, r1
34183098:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418309c:	59bd      	ldr	r5, [r7, r6]
3418309e:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341830a2:	fa0c fc0e 	lsl.w	ip, ip, lr
341830a6:	f3c1 4107 	ubfx	r1, r1, #16, #8
341830aa:	ea25 050c 	bic.w	r5, r5, ip
341830ae:	fa01 f10e 	lsl.w	r1, r1, lr
341830b2:	4329      	orrs	r1, r5
341830b4:	51b9      	str	r1, [r7, r6]
341830b6:	0418      	lsls	r0, r3, #16
341830b8:	d51e      	bpl.n	341830f8 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
341830ba:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
341830be:	4d7e      	ldr	r5, [pc, #504]	@ (341832b8 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
341830c0:	42a9      	cmp	r1, r5
341830c2:	f001 8072 	beq.w	341841aa <HAL_RCCEx_PeriphCLKConfig+0x15ae>
341830c6:	4d7d      	ldr	r5, [pc, #500]	@ (341832bc <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
341830c8:	42a9      	cmp	r1, r5
341830ca:	f001 82e6 	beq.w	3418469a <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
341830ce:	4d7c      	ldr	r5, [pc, #496]	@ (341832c0 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
341830d0:	42a9      	cmp	r1, r5
341830d2:	f000 85ee 	beq.w	34183cb2 <HAL_RCCEx_PeriphCLKConfig+0x10b6>
341830d6:	4e71      	ldr	r6, [pc, #452]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341830d8:	b2cf      	uxtb	r7, r1
341830da:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341830de:	59bd      	ldr	r5, [r7, r6]
341830e0:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341830e4:	fa0c fc0e 	lsl.w	ip, ip, lr
341830e8:	f3c1 4107 	ubfx	r1, r1, #16, #8
341830ec:	ea25 050c 	bic.w	r5, r5, ip
341830f0:	fa01 f10e 	lsl.w	r1, r1, lr
341830f4:	4329      	orrs	r1, r5
341830f6:	51b9      	str	r1, [r7, r6]
341830f8:	03d9      	lsls	r1, r3, #15
341830fa:	d51e      	bpl.n	3418313a <HAL_RCCEx_PeriphCLKConfig+0x53e>
341830fc:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
34183100:	4d70      	ldr	r5, [pc, #448]	@ (341832c4 <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
34183102:	42a9      	cmp	r1, r5
34183104:	f000 8750 	beq.w	34183fa8 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
34183108:	4d6f      	ldr	r5, [pc, #444]	@ (341832c8 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
3418310a:	42a9      	cmp	r1, r5
3418310c:	f001 8481 	beq.w	34184a12 <HAL_RCCEx_PeriphCLKConfig+0x1e16>
34183110:	4d6e      	ldr	r5, [pc, #440]	@ (341832cc <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
34183112:	42a9      	cmp	r1, r5
34183114:	f000 8591 	beq.w	34183c3a <HAL_RCCEx_PeriphCLKConfig+0x103e>
34183118:	4e60      	ldr	r6, [pc, #384]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418311a:	b2cf      	uxtb	r7, r1
3418311c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183120:	59bd      	ldr	r5, [r7, r6]
34183122:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183126:	fa0c fc0e 	lsl.w	ip, ip, lr
3418312a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418312e:	ea25 050c 	bic.w	r5, r5, ip
34183132:	fa01 f10e 	lsl.w	r1, r1, lr
34183136:	4329      	orrs	r1, r5
34183138:	51b9      	str	r1, [r7, r6]
3418313a:	039f      	lsls	r7, r3, #14
3418313c:	d51e      	bpl.n	3418317c <HAL_RCCEx_PeriphCLKConfig+0x580>
3418313e:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
34183142:	4d63      	ldr	r5, [pc, #396]	@ (341832d0 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
34183144:	42a9      	cmp	r1, r5
34183146:	f000 86dc 	beq.w	34183f02 <HAL_RCCEx_PeriphCLKConfig+0x1306>
3418314a:	4d62      	ldr	r5, [pc, #392]	@ (341832d4 <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
3418314c:	42a9      	cmp	r1, r5
3418314e:	f001 84df 	beq.w	34184b10 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
34183152:	4d61      	ldr	r5, [pc, #388]	@ (341832d8 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
34183154:	42a9      	cmp	r1, r5
34183156:	f000 8594 	beq.w	34183c82 <HAL_RCCEx_PeriphCLKConfig+0x1086>
3418315a:	4e50      	ldr	r6, [pc, #320]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418315c:	b2cf      	uxtb	r7, r1
3418315e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183162:	59bd      	ldr	r5, [r7, r6]
34183164:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183168:	fa0c fc0e 	lsl.w	ip, ip, lr
3418316c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183170:	ea25 050c 	bic.w	r5, r5, ip
34183174:	fa01 f10e 	lsl.w	r1, r1, lr
34183178:	4329      	orrs	r1, r5
3418317a:	51b9      	str	r1, [r7, r6]
3418317c:	035e      	lsls	r6, r3, #13
3418317e:	d51d      	bpl.n	341831bc <HAL_RCCEx_PeriphCLKConfig+0x5c0>
34183180:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
34183184:	4d55      	ldr	r5, [pc, #340]	@ (341832dc <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
34183186:	42a9      	cmp	r1, r5
34183188:	f000 8790 	beq.w	341840ac <HAL_RCCEx_PeriphCLKConfig+0x14b0>
3418318c:	4d54      	ldr	r5, [pc, #336]	@ (341832e0 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
3418318e:	42a9      	cmp	r1, r5
34183190:	d103      	bne.n	3418319a <HAL_RCCEx_PeriphCLKConfig+0x59e>
34183192:	2640      	movs	r6, #64	@ 0x40
34183194:	4d3d      	ldr	r5, [pc, #244]	@ (3418328c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183196:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418319a:	4e40      	ldr	r6, [pc, #256]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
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
341831bc:	031d      	lsls	r5, r3, #12
341831be:	d51d      	bpl.n	341831fc <HAL_RCCEx_PeriphCLKConfig+0x600>
341831c0:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
341831c4:	4d47      	ldr	r5, [pc, #284]	@ (341832e4 <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
341831c6:	42a9      	cmp	r1, r5
341831c8:	f001 8019 	beq.w	341841fe <HAL_RCCEx_PeriphCLKConfig+0x1602>
341831cc:	4d46      	ldr	r5, [pc, #280]	@ (341832e8 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
341831ce:	42a9      	cmp	r1, r5
341831d0:	d103      	bne.n	341831da <HAL_RCCEx_PeriphCLKConfig+0x5de>
341831d2:	2640      	movs	r6, #64	@ 0x40
341831d4:	4d2d      	ldr	r5, [pc, #180]	@ (3418328c <HAL_RCCEx_PeriphCLKConfig+0x690>)
341831d6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341831da:	4e30      	ldr	r6, [pc, #192]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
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
341831fc:	02d8      	lsls	r0, r3, #11
341831fe:	d51d      	bpl.n	3418323c <HAL_RCCEx_PeriphCLKConfig+0x640>
34183200:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
34183204:	4d39      	ldr	r5, [pc, #228]	@ (341832ec <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
34183206:	42a9      	cmp	r1, r5
34183208:	f000 878f 	beq.w	3418412a <HAL_RCCEx_PeriphCLKConfig+0x152e>
3418320c:	4d38      	ldr	r5, [pc, #224]	@ (341832f0 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
3418320e:	42a9      	cmp	r1, r5
34183210:	d103      	bne.n	3418321a <HAL_RCCEx_PeriphCLKConfig+0x61e>
34183212:	2640      	movs	r6, #64	@ 0x40
34183214:	4d1d      	ldr	r5, [pc, #116]	@ (3418328c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183216:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418321a:	4e20      	ldr	r6, [pc, #128]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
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
3418323c:	0299      	lsls	r1, r3, #10
3418323e:	d51d      	bpl.n	3418327c <HAL_RCCEx_PeriphCLKConfig+0x680>
34183240:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
34183244:	4d2b      	ldr	r5, [pc, #172]	@ (341832f4 <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
34183246:	42a9      	cmp	r1, r5
34183248:	f000 85f4 	beq.w	34183e34 <HAL_RCCEx_PeriphCLKConfig+0x1238>
3418324c:	4d2a      	ldr	r5, [pc, #168]	@ (341832f8 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
3418324e:	42a9      	cmp	r1, r5
34183250:	d103      	bne.n	3418325a <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183252:	2640      	movs	r6, #64	@ 0x40
34183254:	4d0d      	ldr	r5, [pc, #52]	@ (3418328c <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183256:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418325a:	4e10      	ldr	r6, [pc, #64]	@ (3418329c <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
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
3418327c:	025f      	lsls	r7, r3, #9
3418327e:	d559      	bpl.n	34183334 <HAL_RCCEx_PeriphCLKConfig+0x738>
34183280:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
34183284:	4d1d      	ldr	r5, [pc, #116]	@ (341832fc <HAL_RCCEx_PeriphCLKConfig+0x700>)
34183286:	42a9      	cmp	r1, r5
34183288:	e03a      	b.n	34183300 <HAL_RCCEx_PeriphCLKConfig+0x704>
3418328a:	bf00      	nop
3418328c:	56028000 	.word	0x56028000
34183290:	0702000c 	.word	0x0702000c
34183294:	0703000c 	.word	0x0703000c
34183298:	0701000c 	.word	0x0701000c
3418329c:	56028144 	.word	0x56028144
341832a0:	0702040c 	.word	0x0702040c
341832a4:	0703040c 	.word	0x0703040c
341832a8:	0701040c 	.word	0x0701040c
341832ac:	0702080c 	.word	0x0702080c
341832b0:	0703080c 	.word	0x0703080c
341832b4:	0701080c 	.word	0x0701080c
341832b8:	07020c0c 	.word	0x07020c0c
341832bc:	07030c0c 	.word	0x07030c0c
341832c0:	07010c0c 	.word	0x07010c0c
341832c4:	0702100c 	.word	0x0702100c
341832c8:	0703100c 	.word	0x0703100c
341832cc:	0701100c 	.word	0x0701100c
341832d0:	0702140c 	.word	0x0702140c
341832d4:	0703140c 	.word	0x0703140c
341832d8:	0701140c 	.word	0x0701140c
341832dc:	0702082c 	.word	0x0702082c
341832e0:	0701082c 	.word	0x0701082c
341832e4:	07020c2c 	.word	0x07020c2c
341832e8:	07010c2c 	.word	0x07010c2c
341832ec:	0702102c 	.word	0x0702102c
341832f0:	0701102c 	.word	0x0701102c
341832f4:	0702142c 	.word	0x0702142c
341832f8:	0701142c 	.word	0x0701142c
341832fc:	0702182c 	.word	0x0702182c
34183300:	f001 807b 	beq.w	341843fa <HAL_RCCEx_PeriphCLKConfig+0x17fe>
34183304:	4dbf      	ldr	r5, [pc, #764]	@ (34183604 <HAL_RCCEx_PeriphCLKConfig+0xa08>)
34183306:	42a9      	cmp	r1, r5
34183308:	d103      	bne.n	34183312 <HAL_RCCEx_PeriphCLKConfig+0x716>
3418330a:	2640      	movs	r6, #64	@ 0x40
3418330c:	4dbe      	ldr	r5, [pc, #760]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
3418330e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183312:	4ebe      	ldr	r6, [pc, #760]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183314:	b2cf      	uxtb	r7, r1
34183316:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418331a:	59bd      	ldr	r5, [r7, r6]
3418331c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183320:	fa0c fc0e 	lsl.w	ip, ip, lr
34183324:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183328:	ea25 050c 	bic.w	r5, r5, ip
3418332c:	fa01 f10e 	lsl.w	r1, r1, lr
34183330:	4329      	orrs	r1, r5
34183332:	51b9      	str	r1, [r7, r6]
34183334:	021e      	lsls	r6, r3, #8
34183336:	d515      	bpl.n	34183364 <HAL_RCCEx_PeriphCLKConfig+0x768>
34183338:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
3418333c:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34183340:	f001 80c7 	beq.w	341844d2 <HAL_RCCEx_PeriphCLKConfig+0x18d6>
34183344:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
34183348:	f001 8291 	beq.w	3418486e <HAL_RCCEx_PeriphCLKConfig+0x1c72>
3418334c:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34183350:	f000 84e8 	beq.w	34183d24 <HAL_RCCEx_PeriphCLKConfig+0x1128>
34183354:	4eac      	ldr	r6, [pc, #688]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183356:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
3418335a:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
3418335e:	4329      	orrs	r1, r5
34183360:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
34183364:	01dd      	lsls	r5, r3, #7
34183366:	d514      	bpl.n	34183392 <HAL_RCCEx_PeriphCLKConfig+0x796>
34183368:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
3418336c:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
34183370:	f000 86f0 	beq.w	34184154 <HAL_RCCEx_PeriphCLKConfig+0x1558>
34183374:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
34183378:	d103      	bne.n	34183382 <HAL_RCCEx_PeriphCLKConfig+0x786>
3418337a:	2640      	movs	r6, #64	@ 0x40
3418337c:	49a2      	ldr	r1, [pc, #648]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
3418337e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183382:	4ea1      	ldr	r6, [pc, #644]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183384:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
34183388:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
3418338c:	4329      	orrs	r1, r5
3418338e:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
34183392:	0198      	lsls	r0, r3, #6
34183394:	d515      	bpl.n	341833c2 <HAL_RCCEx_PeriphCLKConfig+0x7c6>
34183396:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
3418339a:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
3418339e:	f001 8017 	beq.w	341843d0 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
341833a2:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
341833a6:	f001 8349 	beq.w	34184a3c <HAL_RCCEx_PeriphCLKConfig+0x1e40>
341833aa:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
341833ae:	f000 84ae 	beq.w	34183d0e <HAL_RCCEx_PeriphCLKConfig+0x1112>
341833b2:	4e95      	ldr	r6, [pc, #596]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341833b4:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
341833b8:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
341833bc:	4329      	orrs	r1, r5
341833be:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
341833c2:	0159      	lsls	r1, r3, #5
341833c4:	d512      	bpl.n	341833ec <HAL_RCCEx_PeriphCLKConfig+0x7f0>
341833c6:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
341833ca:	2d20      	cmp	r5, #32
341833cc:	f001 802c 	beq.w	34184428 <HAL_RCCEx_PeriphCLKConfig+0x182c>
341833d0:	2d10      	cmp	r5, #16
341833d2:	d103      	bne.n	341833dc <HAL_RCCEx_PeriphCLKConfig+0x7e0>
341833d4:	2640      	movs	r6, #64	@ 0x40
341833d6:	498c      	ldr	r1, [pc, #560]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341833d8:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341833dc:	4e8a      	ldr	r6, [pc, #552]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341833de:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
341833e2:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
341833e6:	4329      	orrs	r1, r5
341833e8:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
341833ec:	00df      	lsls	r7, r3, #3
341833ee:	d521      	bpl.n	34183434 <HAL_RCCEx_PeriphCLKConfig+0x838>
341833f0:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
341833f4:	4d86      	ldr	r5, [pc, #536]	@ (34183610 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
341833f6:	42a9      	cmp	r1, r5
341833f8:	f001 80d2 	beq.w	341845a0 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
341833fc:	4d85      	ldr	r5, [pc, #532]	@ (34183614 <HAL_RCCEx_PeriphCLKConfig+0xa18>)
341833fe:	42a9      	cmp	r1, r5
34183400:	f001 81e1 	beq.w	341847c6 <HAL_RCCEx_PeriphCLKConfig+0x1bca>
34183404:	4d84      	ldr	r5, [pc, #528]	@ (34183618 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
34183406:	42a9      	cmp	r1, r5
34183408:	f000 8498 	beq.w	34183d3c <HAL_RCCEx_PeriphCLKConfig+0x1140>
3418340c:	4e7f      	ldr	r6, [pc, #508]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418340e:	fa5f fe81 	uxtb.w	lr, r1
34183412:	f3c1 2704 	ubfx	r7, r1, #8, #5
34183416:	f85e 5006 	ldr.w	r5, [lr, r6]
3418341a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418341e:	fa0c fc07 	lsl.w	ip, ip, r7
34183422:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183426:	ea25 0c0c 	bic.w	ip, r5, ip
3418342a:	40b9      	lsls	r1, r7
3418342c:	ea4c 0101 	orr.w	r1, ip, r1
34183430:	f84e 1006 	str.w	r1, [lr, r6]
34183434:	009e      	lsls	r6, r3, #2
34183436:	d520      	bpl.n	3418347a <HAL_RCCEx_PeriphCLKConfig+0x87e>
34183438:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
3418343c:	4977      	ldr	r1, [pc, #476]	@ (3418361c <HAL_RCCEx_PeriphCLKConfig+0xa20>)
3418343e:	428b      	cmp	r3, r1
34183440:	f000 869f 	beq.w	34184182 <HAL_RCCEx_PeriphCLKConfig+0x1586>
34183444:	4976      	ldr	r1, [pc, #472]	@ (34183620 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
34183446:	428b      	cmp	r3, r1
34183448:	f001 8113 	beq.w	34184672 <HAL_RCCEx_PeriphCLKConfig+0x1a76>
3418344c:	4975      	ldr	r1, [pc, #468]	@ (34183624 <HAL_RCCEx_PeriphCLKConfig+0xa28>)
3418344e:	428b      	cmp	r3, r1
34183450:	f000 8441 	beq.w	34183cd6 <HAL_RCCEx_PeriphCLKConfig+0x10da>
34183454:	4e6d      	ldr	r6, [pc, #436]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183456:	fa5f fc83 	uxtb.w	ip, r3
3418345a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418345e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183462:	0e1d      	lsrs	r5, r3, #24
34183464:	fa05 f50e 	lsl.w	r5, r5, lr
34183468:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418346c:	ea21 0105 	bic.w	r1, r1, r5
34183470:	fa03 f30e 	lsl.w	r3, r3, lr
34183474:	430b      	orrs	r3, r1
34183476:	f84c 3006 	str.w	r3, [ip, r6]
3418347a:	07d5      	lsls	r5, r2, #31
3418347c:	d512      	bpl.n	341834a4 <HAL_RCCEx_PeriphCLKConfig+0x8a8>
3418347e:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
34183482:	2902      	cmp	r1, #2
34183484:	f000 84eb 	beq.w	34183e5e <HAL_RCCEx_PeriphCLKConfig+0x1262>
34183488:	2903      	cmp	r1, #3
3418348a:	f001 82ec 	beq.w	34184a66 <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
3418348e:	2901      	cmp	r1, #1
34183490:	f000 8437 	beq.w	34183d02 <HAL_RCCEx_PeriphCLKConfig+0x1106>
34183494:	4d5c      	ldr	r5, [pc, #368]	@ (34183608 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183496:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
3418349a:	f023 0307 	bic.w	r3, r3, #7
3418349e:	430b      	orrs	r3, r1
341834a0:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
341834a4:	0790      	lsls	r0, r2, #30
341834a6:	d520      	bpl.n	341834ea <HAL_RCCEx_PeriphCLKConfig+0x8ee>
341834a8:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
341834ac:	495e      	ldr	r1, [pc, #376]	@ (34183628 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
341834ae:	428b      	cmp	r3, r1
341834b0:	f000 87d1 	beq.w	34184456 <HAL_RCCEx_PeriphCLKConfig+0x185a>
341834b4:	495d      	ldr	r1, [pc, #372]	@ (3418362c <HAL_RCCEx_PeriphCLKConfig+0xa30>)
341834b6:	428b      	cmp	r3, r1
341834b8:	f001 81ee 	beq.w	34184898 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
341834bc:	495c      	ldr	r1, [pc, #368]	@ (34183630 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
341834be:	428b      	cmp	r3, r1
341834c0:	f000 8414 	beq.w	34183cec <HAL_RCCEx_PeriphCLKConfig+0x10f0>
341834c4:	4e51      	ldr	r6, [pc, #324]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341834c6:	fa5f fc83 	uxtb.w	ip, r3
341834ca:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341834ce:	f85c 1006 	ldr.w	r1, [ip, r6]
341834d2:	0e1d      	lsrs	r5, r3, #24
341834d4:	fa05 f50e 	lsl.w	r5, r5, lr
341834d8:	f3c3 4307 	ubfx	r3, r3, #16, #8
341834dc:	ea21 0105 	bic.w	r1, r1, r5
341834e0:	fa03 f30e 	lsl.w	r3, r3, lr
341834e4:	430b      	orrs	r3, r1
341834e6:	f84c 3006 	str.w	r3, [ip, r6]
341834ea:	0751      	lsls	r1, r2, #29
341834ec:	d520      	bpl.n	34183530 <HAL_RCCEx_PeriphCLKConfig+0x934>
341834ee:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
341834f2:	4950      	ldr	r1, [pc, #320]	@ (34183634 <HAL_RCCEx_PeriphCLKConfig+0xa38>)
341834f4:	428b      	cmp	r3, r1
341834f6:	f001 8001 	beq.w	341844fc <HAL_RCCEx_PeriphCLKConfig+0x1900>
341834fa:	494f      	ldr	r1, [pc, #316]	@ (34183638 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
341834fc:	428b      	cmp	r3, r1
341834fe:	f001 8177 	beq.w	341847f0 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
34183502:	494e      	ldr	r1, [pc, #312]	@ (3418363c <HAL_RCCEx_PeriphCLKConfig+0xa40>)
34183504:	428b      	cmp	r3, r1
34183506:	f000 8413 	beq.w	34183d30 <HAL_RCCEx_PeriphCLKConfig+0x1134>
3418350a:	4e40      	ldr	r6, [pc, #256]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418350c:	fa5f fc83 	uxtb.w	ip, r3
34183510:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183514:	f85c 1006 	ldr.w	r1, [ip, r6]
34183518:	0e1d      	lsrs	r5, r3, #24
3418351a:	fa05 f50e 	lsl.w	r5, r5, lr
3418351e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183522:	ea21 0105 	bic.w	r1, r1, r5
34183526:	fa03 f30e 	lsl.w	r3, r3, lr
3418352a:	430b      	orrs	r3, r1
3418352c:	f84c 3006 	str.w	r3, [ip, r6]
34183530:	0713      	lsls	r3, r2, #28
34183532:	d520      	bpl.n	34183576 <HAL_RCCEx_PeriphCLKConfig+0x97a>
34183534:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
34183538:	4941      	ldr	r1, [pc, #260]	@ (34183640 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
3418353a:	428b      	cmp	r3, r1
3418353c:	f000 84a3 	beq.w	34183e86 <HAL_RCCEx_PeriphCLKConfig+0x128a>
34183540:	4940      	ldr	r1, [pc, #256]	@ (34183644 <HAL_RCCEx_PeriphCLKConfig+0xa48>)
34183542:	428b      	cmp	r3, r1
34183544:	f001 82f9 	beq.w	34184b3a <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
34183548:	493f      	ldr	r1, [pc, #252]	@ (34183648 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
3418354a:	428b      	cmp	r3, r1
3418354c:	f000 83c9 	beq.w	34183ce2 <HAL_RCCEx_PeriphCLKConfig+0x10e6>
34183550:	4e2e      	ldr	r6, [pc, #184]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183552:	fa5f fc83 	uxtb.w	ip, r3
34183556:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418355a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418355e:	0e1d      	lsrs	r5, r3, #24
34183560:	fa05 f50e 	lsl.w	r5, r5, lr
34183564:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183568:	ea21 0105 	bic.w	r1, r1, r5
3418356c:	fa03 f30e 	lsl.w	r3, r3, lr
34183570:	430b      	orrs	r3, r1
34183572:	f84c 3006 	str.w	r3, [ip, r6]
34183576:	06d7      	lsls	r7, r2, #27
34183578:	d520      	bpl.n	341835bc <HAL_RCCEx_PeriphCLKConfig+0x9c0>
3418357a:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
3418357e:	4933      	ldr	r1, [pc, #204]	@ (3418364c <HAL_RCCEx_PeriphCLKConfig+0xa50>)
34183580:	428b      	cmp	r3, r1
34183582:	f000 8710 	beq.w	341843a6 <HAL_RCCEx_PeriphCLKConfig+0x17aa>
34183586:	4932      	ldr	r1, [pc, #200]	@ (34183650 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
34183588:	428b      	cmp	r3, r1
3418358a:	f001 81af 	beq.w	341848ec <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
3418358e:	4931      	ldr	r1, [pc, #196]	@ (34183654 <HAL_RCCEx_PeriphCLKConfig+0xa58>)
34183590:	428b      	cmp	r3, r1
34183592:	f000 83c2 	beq.w	34183d1a <HAL_RCCEx_PeriphCLKConfig+0x111e>
34183596:	4e1d      	ldr	r6, [pc, #116]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183598:	fa5f fc83 	uxtb.w	ip, r3
3418359c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341835a0:	f85c 1006 	ldr.w	r1, [ip, r6]
341835a4:	0e1d      	lsrs	r5, r3, #24
341835a6:	fa05 f50e 	lsl.w	r5, r5, lr
341835aa:	f3c3 4307 	ubfx	r3, r3, #16, #8
341835ae:	ea21 0105 	bic.w	r1, r1, r5
341835b2:	fa03 f30e 	lsl.w	r3, r3, lr
341835b6:	430b      	orrs	r3, r1
341835b8:	f84c 3006 	str.w	r3, [ip, r6]
341835bc:	0696      	lsls	r6, r2, #26
341835be:	d551      	bpl.n	34183664 <HAL_RCCEx_PeriphCLKConfig+0xa68>
341835c0:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
341835c4:	4924      	ldr	r1, [pc, #144]	@ (34183658 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
341835c6:	428b      	cmp	r3, r1
341835c8:	f000 8471 	beq.w	34183eae <HAL_RCCEx_PeriphCLKConfig+0x12b2>
341835cc:	4923      	ldr	r1, [pc, #140]	@ (3418365c <HAL_RCCEx_PeriphCLKConfig+0xa60>)
341835ce:	428b      	cmp	r3, r1
341835d0:	f001 82c8 	beq.w	34184b64 <HAL_RCCEx_PeriphCLKConfig+0x1f68>
341835d4:	4922      	ldr	r1, [pc, #136]	@ (34183660 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
341835d6:	428b      	cmp	r3, r1
341835d8:	f000 838e 	beq.w	34183cf8 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
341835dc:	4e0b      	ldr	r6, [pc, #44]	@ (3418360c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341835de:	fa5f fc83 	uxtb.w	ip, r3
341835e2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341835e6:	f85c 1006 	ldr.w	r1, [ip, r6]
341835ea:	0e1d      	lsrs	r5, r3, #24
341835ec:	fa05 f50e 	lsl.w	r5, r5, lr
341835f0:	f3c3 4307 	ubfx	r3, r3, #16, #8
341835f4:	ea21 0105 	bic.w	r1, r1, r5
341835f8:	fa03 f30e 	lsl.w	r3, r3, lr
341835fc:	430b      	orrs	r3, r1
341835fe:	f84c 3006 	str.w	r3, [ip, r6]
34183602:	e02f      	b.n	34183664 <HAL_RCCEx_PeriphCLKConfig+0xa68>
34183604:	0701182c 	.word	0x0701182c
34183608:	56028000 	.word	0x56028000
3418360c:	56028144 	.word	0x56028144
34183610:	07021418 	.word	0x07021418
34183614:	07031418 	.word	0x07031418
34183618:	07011418 	.word	0x07011418
3418361c:	07021818 	.word	0x07021818
34183620:	07031818 	.word	0x07031818
34183624:	07011818 	.word	0x07011818
34183628:	07020420 	.word	0x07020420
3418362c:	07030420 	.word	0x07030420
34183630:	07010420 	.word	0x07010420
34183634:	07020820 	.word	0x07020820
34183638:	07030820 	.word	0x07030820
3418363c:	07010820 	.word	0x07010820
34183640:	07020c20 	.word	0x07020c20
34183644:	07030c20 	.word	0x07030c20
34183648:	07010c20 	.word	0x07010c20
3418364c:	07021020 	.word	0x07021020
34183650:	07031020 	.word	0x07031020
34183654:	07011020 	.word	0x07011020
34183658:	07021420 	.word	0x07021420
3418365c:	07031420 	.word	0x07031420
34183660:	07011420 	.word	0x07011420
34183664:	0655      	lsls	r5, r2, #25
34183666:	d520      	bpl.n	341836aa <HAL_RCCEx_PeriphCLKConfig+0xaae>
34183668:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
3418366c:	49c4      	ldr	r1, [pc, #784]	@ (34183980 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
3418366e:	428b      	cmp	r3, r1
34183670:	f000 8782 	beq.w	34184578 <HAL_RCCEx_PeriphCLKConfig+0x197c>
34183674:	49c3      	ldr	r1, [pc, #780]	@ (34183984 <HAL_RCCEx_PeriphCLKConfig+0xd88>)
34183676:	428b      	cmp	r3, r1
34183678:	f000 87a7 	beq.w	341845ca <HAL_RCCEx_PeriphCLKConfig+0x19ce>
3418367c:	49c2      	ldr	r1, [pc, #776]	@ (34183988 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
3418367e:	428b      	cmp	r3, r1
34183680:	f000 8362 	beq.w	34183d48 <HAL_RCCEx_PeriphCLKConfig+0x114c>
34183684:	4ec1      	ldr	r6, [pc, #772]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183686:	fa5f fc83 	uxtb.w	ip, r3
3418368a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418368e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183692:	0e1d      	lsrs	r5, r3, #24
34183694:	fa05 f50e 	lsl.w	r5, r5, lr
34183698:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418369c:	ea21 0105 	bic.w	r1, r1, r5
341836a0:	fa03 f30e 	lsl.w	r3, r3, lr
341836a4:	430b      	orrs	r3, r1
341836a6:	f84c 3006 	str.w	r3, [ip, r6]
341836aa:	05d0      	lsls	r0, r2, #23
341836ac:	d520      	bpl.n	341836f0 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
341836ae:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
341836b2:	49b7      	ldr	r1, [pc, #732]	@ (34183990 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
341836b4:	428b      	cmp	r3, r1
341836b6:	f000 8735 	beq.w	34184524 <HAL_RCCEx_PeriphCLKConfig+0x1928>
341836ba:	49b6      	ldr	r1, [pc, #728]	@ (34183994 <HAL_RCCEx_PeriphCLKConfig+0xd98>)
341836bc:	428b      	cmp	r3, r1
341836be:	f000 8799 	beq.w	341845f4 <HAL_RCCEx_PeriphCLKConfig+0x19f8>
341836c2:	49b5      	ldr	r1, [pc, #724]	@ (34183998 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
341836c4:	428b      	cmp	r3, r1
341836c6:	f000 834f 	beq.w	34183d68 <HAL_RCCEx_PeriphCLKConfig+0x116c>
341836ca:	4eb0      	ldr	r6, [pc, #704]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341836cc:	fa5f fc83 	uxtb.w	ip, r3
341836d0:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341836d4:	f85c 1006 	ldr.w	r1, [ip, r6]
341836d8:	0e1d      	lsrs	r5, r3, #24
341836da:	fa05 f50e 	lsl.w	r5, r5, lr
341836de:	f3c3 4307 	ubfx	r3, r3, #16, #8
341836e2:	ea21 0105 	bic.w	r1, r1, r5
341836e6:	fa03 f30e 	lsl.w	r3, r3, lr
341836ea:	430b      	orrs	r3, r1
341836ec:	f84c 3006 	str.w	r3, [ip, r6]
341836f0:	0591      	lsls	r1, r2, #22
341836f2:	d520      	bpl.n	34183736 <HAL_RCCEx_PeriphCLKConfig+0xb3a>
341836f4:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
341836f8:	49a8      	ldr	r1, [pc, #672]	@ (3418399c <HAL_RCCEx_PeriphCLKConfig+0xda0>)
341836fa:	428b      	cmp	r3, r1
341836fc:	f000 8372 	beq.w	34183de4 <HAL_RCCEx_PeriphCLKConfig+0x11e8>
34183700:	49a7      	ldr	r1, [pc, #668]	@ (341839a0 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
34183702:	428b      	cmp	r3, r1
34183704:	f001 809e 	beq.w	34184844 <HAL_RCCEx_PeriphCLKConfig+0x1c48>
34183708:	49a6      	ldr	r1, [pc, #664]	@ (341839a4 <HAL_RCCEx_PeriphCLKConfig+0xda8>)
3418370a:	428b      	cmp	r3, r1
3418370c:	f000 8340 	beq.w	34183d90 <HAL_RCCEx_PeriphCLKConfig+0x1194>
34183710:	4e9e      	ldr	r6, [pc, #632]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183712:	fa5f fc83 	uxtb.w	ip, r3
34183716:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418371a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418371e:	0e1d      	lsrs	r5, r3, #24
34183720:	fa05 f50e 	lsl.w	r5, r5, lr
34183724:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183728:	ea21 0105 	bic.w	r1, r1, r5
3418372c:	fa03 f30e 	lsl.w	r3, r3, lr
34183730:	430b      	orrs	r3, r1
34183732:	f84c 3006 	str.w	r3, [ip, r6]
34183736:	0553      	lsls	r3, r2, #21
34183738:	d520      	bpl.n	3418377c <HAL_RCCEx_PeriphCLKConfig+0xb80>
3418373a:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
3418373e:	499a      	ldr	r1, [pc, #616]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
34183740:	428b      	cmp	r3, r1
34183742:	f000 86b1 	beq.w	341844a8 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
34183746:	4999      	ldr	r1, [pc, #612]	@ (341839ac <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
34183748:	428b      	cmp	r3, r1
3418374a:	f000 8768 	beq.w	3418461e <HAL_RCCEx_PeriphCLKConfig+0x1a22>
3418374e:	4998      	ldr	r1, [pc, #608]	@ (341839b0 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
34183750:	428b      	cmp	r3, r1
34183752:	f000 8313 	beq.w	34183d7c <HAL_RCCEx_PeriphCLKConfig+0x1180>
34183756:	4e8d      	ldr	r6, [pc, #564]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183758:	fa5f fc83 	uxtb.w	ip, r3
3418375c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183760:	f85c 1006 	ldr.w	r1, [ip, r6]
34183764:	0e1d      	lsrs	r5, r3, #24
34183766:	fa05 f50e 	lsl.w	r5, r5, lr
3418376a:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418376e:	ea21 0105 	bic.w	r1, r1, r5
34183772:	fa03 f30e 	lsl.w	r3, r3, lr
34183776:	430b      	orrs	r3, r1
34183778:	f84c 3006 	str.w	r3, [ip, r6]
3418377c:	0517      	lsls	r7, r2, #20
3418377e:	d520      	bpl.n	341837c2 <HAL_RCCEx_PeriphCLKConfig+0xbc6>
34183780:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
34183784:	498b      	ldr	r1, [pc, #556]	@ (341839b4 <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
34183786:	428b      	cmp	r3, r1
34183788:	f000 85b9 	beq.w	341842fe <HAL_RCCEx_PeriphCLKConfig+0x1702>
3418378c:	498a      	ldr	r1, [pc, #552]	@ (341839b8 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
3418378e:	428b      	cmp	r3, r1
34183790:	f001 817d 	beq.w	34184a8e <HAL_RCCEx_PeriphCLKConfig+0x1e92>
34183794:	4989      	ldr	r1, [pc, #548]	@ (341839bc <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
34183796:	428b      	cmp	r3, r1
34183798:	f000 8304 	beq.w	34183da4 <HAL_RCCEx_PeriphCLKConfig+0x11a8>
3418379c:	4e7b      	ldr	r6, [pc, #492]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418379e:	fa5f fc83 	uxtb.w	ip, r3
341837a2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341837a6:	f85c 1006 	ldr.w	r1, [ip, r6]
341837aa:	0e1d      	lsrs	r5, r3, #24
341837ac:	fa05 f50e 	lsl.w	r5, r5, lr
341837b0:	f3c3 4307 	ubfx	r3, r3, #16, #8
341837b4:	ea21 0105 	bic.w	r1, r1, r5
341837b8:	fa03 f30e 	lsl.w	r3, r3, lr
341837bc:	430b      	orrs	r3, r1
341837be:	f84c 3006 	str.w	r3, [ip, r6]
341837c2:	04d6      	lsls	r6, r2, #19
341837c4:	d520      	bpl.n	34183808 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
341837c6:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
341837ca:	497d      	ldr	r1, [pc, #500]	@ (341839c0 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
341837cc:	428b      	cmp	r3, r1
341837ce:	f000 86be 	beq.w	3418454e <HAL_RCCEx_PeriphCLKConfig+0x1952>
341837d2:	497c      	ldr	r1, [pc, #496]	@ (341839c4 <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
341837d4:	428b      	cmp	r3, r1
341837d6:	f000 8737 	beq.w	34184648 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
341837da:	497b      	ldr	r1, [pc, #492]	@ (341839c8 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
341837dc:	428b      	cmp	r3, r1
341837de:	f000 82c8 	beq.w	34183d72 <HAL_RCCEx_PeriphCLKConfig+0x1176>
341837e2:	4e6a      	ldr	r6, [pc, #424]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341837e4:	fa5f fc83 	uxtb.w	ip, r3
341837e8:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341837ec:	f85c 1006 	ldr.w	r1, [ip, r6]
341837f0:	0e1d      	lsrs	r5, r3, #24
341837f2:	fa05 f50e 	lsl.w	r5, r5, lr
341837f6:	f3c3 4307 	ubfx	r3, r3, #16, #8
341837fa:	ea21 0105 	bic.w	r1, r1, r5
341837fe:	fa03 f30e 	lsl.w	r3, r3, lr
34183802:	430b      	orrs	r3, r1
34183804:	f84c 3006 	str.w	r3, [ip, r6]
34183808:	0495      	lsls	r5, r2, #18
3418380a:	d520      	bpl.n	3418384e <HAL_RCCEx_PeriphCLKConfig+0xc52>
3418380c:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
34183810:	496e      	ldr	r1, [pc, #440]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
34183812:	428b      	cmp	r3, r1
34183814:	f000 82fa 	beq.w	34183e0c <HAL_RCCEx_PeriphCLKConfig+0x1210>
34183818:	496d      	ldr	r1, [pc, #436]	@ (341839d0 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
3418381a:	428b      	cmp	r3, r1
3418381c:	f001 814c 	beq.w	34184ab8 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
34183820:	496c      	ldr	r1, [pc, #432]	@ (341839d4 <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
34183822:	428b      	cmp	r3, r1
34183824:	f000 82b9 	beq.w	34183d9a <HAL_RCCEx_PeriphCLKConfig+0x119e>
34183828:	4e58      	ldr	r6, [pc, #352]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418382a:	fa5f fc83 	uxtb.w	ip, r3
3418382e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183832:	f85c 1006 	ldr.w	r1, [ip, r6]
34183836:	0e1d      	lsrs	r5, r3, #24
34183838:	fa05 f50e 	lsl.w	r5, r5, lr
3418383c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183840:	ea21 0105 	bic.w	r1, r1, r5
34183844:	fa03 f30e 	lsl.w	r3, r3, lr
34183848:	430b      	orrs	r3, r1
3418384a:	f84c 3006 	str.w	r3, [ip, r6]
3418384e:	0450      	lsls	r0, r2, #17
34183850:	d520      	bpl.n	34183894 <HAL_RCCEx_PeriphCLKConfig+0xc98>
34183852:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
34183856:	4960      	ldr	r1, [pc, #384]	@ (341839d8 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
34183858:	428b      	cmp	r3, r1
3418385a:	f000 8610 	beq.w	3418447e <HAL_RCCEx_PeriphCLKConfig+0x1882>
3418385e:	495f      	ldr	r1, [pc, #380]	@ (341839dc <HAL_RCCEx_PeriphCLKConfig+0xde0>)
34183860:	428b      	cmp	r3, r1
34183862:	f000 87da 	beq.w	3418481a <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
34183866:	495e      	ldr	r1, [pc, #376]	@ (341839e0 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
34183868:	428b      	cmp	r3, r1
3418386a:	f000 828c 	beq.w	34183d86 <HAL_RCCEx_PeriphCLKConfig+0x118a>
3418386e:	4e47      	ldr	r6, [pc, #284]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183870:	fa5f fc83 	uxtb.w	ip, r3
34183874:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183878:	f85c 1006 	ldr.w	r1, [ip, r6]
3418387c:	0e1d      	lsrs	r5, r3, #24
3418387e:	fa05 f50e 	lsl.w	r5, r5, lr
34183882:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183886:	ea21 0105 	bic.w	r1, r1, r5
3418388a:	fa03 f30e 	lsl.w	r3, r3, lr
3418388e:	430b      	orrs	r3, r1
34183890:	f84c 3006 	str.w	r3, [ip, r6]
34183894:	0411      	lsls	r1, r2, #16
34183896:	d520      	bpl.n	341838da <HAL_RCCEx_PeriphCLKConfig+0xcde>
34183898:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
3418389c:	4951      	ldr	r1, [pc, #324]	@ (341839e4 <HAL_RCCEx_PeriphCLKConfig+0xde8>)
3418389e:	428b      	cmp	r3, r1
341838a0:	f000 8518 	beq.w	341842d4 <HAL_RCCEx_PeriphCLKConfig+0x16d8>
341838a4:	4950      	ldr	r1, [pc, #320]	@ (341839e8 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
341838a6:	428b      	cmp	r3, r1
341838a8:	f000 8736 	beq.w	34184718 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
341838ac:	494f      	ldr	r1, [pc, #316]	@ (341839ec <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
341838ae:	428b      	cmp	r3, r1
341838b0:	f000 827d 	beq.w	34183dae <HAL_RCCEx_PeriphCLKConfig+0x11b2>
341838b4:	4e35      	ldr	r6, [pc, #212]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341838b6:	fa5f fc83 	uxtb.w	ip, r3
341838ba:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341838be:	f85c 1006 	ldr.w	r1, [ip, r6]
341838c2:	0e1d      	lsrs	r5, r3, #24
341838c4:	fa05 f50e 	lsl.w	r5, r5, lr
341838c8:	f3c3 4307 	ubfx	r3, r3, #16, #8
341838cc:	ea21 0105 	bic.w	r1, r1, r5
341838d0:	fa03 f30e 	lsl.w	r3, r3, lr
341838d4:	430b      	orrs	r3, r1
341838d6:	f84c 3006 	str.w	r3, [ip, r6]
341838da:	03d3      	lsls	r3, r2, #15
341838dc:	d520      	bpl.n	34183920 <HAL_RCCEx_PeriphCLKConfig+0xd24>
341838de:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
341838e2:	4943      	ldr	r1, [pc, #268]	@ (341839f0 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
341838e4:	428b      	cmp	r3, r1
341838e6:	f000 834b 	beq.w	34183f80 <HAL_RCCEx_PeriphCLKConfig+0x1384>
341838ea:	4942      	ldr	r1, [pc, #264]	@ (341839f4 <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
341838ec:	428b      	cmp	r3, r1
341838ee:	f000 8728 	beq.w	34184742 <HAL_RCCEx_PeriphCLKConfig+0x1b46>
341838f2:	4941      	ldr	r1, [pc, #260]	@ (341839f8 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
341838f4:	428b      	cmp	r3, r1
341838f6:	f000 825f 	beq.w	34183db8 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
341838fa:	4e24      	ldr	r6, [pc, #144]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341838fc:	fa5f fc83 	uxtb.w	ip, r3
34183900:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183904:	f85c 1006 	ldr.w	r1, [ip, r6]
34183908:	0e1d      	lsrs	r5, r3, #24
3418390a:	fa05 f50e 	lsl.w	r5, r5, lr
3418390e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183912:	ea21 0105 	bic.w	r1, r1, r5
34183916:	fa03 f30e 	lsl.w	r3, r3, lr
3418391a:	430b      	orrs	r3, r1
3418391c:	f84c 3006 	str.w	r3, [ip, r6]
34183920:	0397      	lsls	r7, r2, #14
34183922:	d520      	bpl.n	34183966 <HAL_RCCEx_PeriphCLKConfig+0xd6a>
34183924:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
34183928:	4934      	ldr	r1, [pc, #208]	@ (341839fc <HAL_RCCEx_PeriphCLKConfig+0xe00>)
3418392a:	428b      	cmp	r3, r1
3418392c:	f000 84fc 	beq.w	34184328 <HAL_RCCEx_PeriphCLKConfig+0x172c>
34183930:	4933      	ldr	r1, [pc, #204]	@ (34183a00 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
34183932:	428b      	cmp	r3, r1
34183934:	f000 87c5 	beq.w	341848c2 <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
34183938:	4932      	ldr	r1, [pc, #200]	@ (34183a04 <HAL_RCCEx_PeriphCLKConfig+0xe08>)
3418393a:	428b      	cmp	r3, r1
3418393c:	f000 8241 	beq.w	34183dc2 <HAL_RCCEx_PeriphCLKConfig+0x11c6>
34183940:	4e12      	ldr	r6, [pc, #72]	@ (3418398c <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183942:	fa5f fc83 	uxtb.w	ip, r3
34183946:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418394a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418394e:	0e1d      	lsrs	r5, r3, #24
34183950:	fa05 f50e 	lsl.w	r5, r5, lr
34183954:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183958:	ea21 0105 	bic.w	r1, r1, r5
3418395c:	fa03 f30e 	lsl.w	r3, r3, lr
34183960:	430b      	orrs	r3, r1
34183962:	f84c 3006 	str.w	r3, [ip, r6]
34183966:	0356      	lsls	r6, r2, #13
34183968:	d575      	bpl.n	34183a56 <HAL_RCCEx_PeriphCLKConfig+0xe5a>
3418396a:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
3418396e:	4926      	ldr	r1, [pc, #152]	@ (34183a08 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
34183970:	428b      	cmp	r3, r1
34183972:	f000 84ee 	beq.w	34184352 <HAL_RCCEx_PeriphCLKConfig+0x1756>
34183976:	4925      	ldr	r1, [pc, #148]	@ (34183a0c <HAL_RCCEx_PeriphCLKConfig+0xe10>)
34183978:	428b      	cmp	r3, r1
3418397a:	d14d      	bne.n	34183a18 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
3418397c:	e048      	b.n	34183a10 <HAL_RCCEx_PeriphCLKConfig+0xe14>
3418397e:	bf00      	nop
34183980:	07021820 	.word	0x07021820
34183984:	07031820 	.word	0x07031820
34183988:	07011820 	.word	0x07011820
3418398c:	56028144 	.word	0x56028144
34183990:	07020030 	.word	0x07020030
34183994:	07030030 	.word	0x07030030
34183998:	07010030 	.word	0x07010030
3418399c:	07020430 	.word	0x07020430
341839a0:	07030430 	.word	0x07030430
341839a4:	07010430 	.word	0x07010430
341839a8:	07020830 	.word	0x07020830
341839ac:	07030830 	.word	0x07030830
341839b0:	07010830 	.word	0x07010830
341839b4:	07020c30 	.word	0x07020c30
341839b8:	07030c30 	.word	0x07030c30
341839bc:	07010c30 	.word	0x07010c30
341839c0:	07021030 	.word	0x07021030
341839c4:	07031030 	.word	0x07031030
341839c8:	07011030 	.word	0x07011030
341839cc:	07021430 	.word	0x07021430
341839d0:	07031430 	.word	0x07031430
341839d4:	07011430 	.word	0x07011430
341839d8:	07021830 	.word	0x07021830
341839dc:	07031830 	.word	0x07031830
341839e0:	07011830 	.word	0x07011830
341839e4:	07021c30 	.word	0x07021c30
341839e8:	07031c30 	.word	0x07031c30
341839ec:	07011c30 	.word	0x07011c30
341839f0:	07020034 	.word	0x07020034
341839f4:	07030034 	.word	0x07030034
341839f8:	07010034 	.word	0x07010034
341839fc:	07020434 	.word	0x07020434
34183a00:	07030434 	.word	0x07030434
34183a04:	07010434 	.word	0x07010434
34183a08:	03020c14 	.word	0x03020c14
34183a0c:	03010c14 	.word	0x03010c14
34183a10:	2540      	movs	r5, #64	@ 0x40
34183a12:	49d0      	ldr	r1, [pc, #832]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183a14:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183a18:	4ecf      	ldr	r6, [pc, #828]	@ (34183d58 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183a1a:	fa5f fc83 	uxtb.w	ip, r3
34183a1e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183a22:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183a26:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183a2a:	fa05 f50e 	lsl.w	r5, r5, lr
34183a2e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a32:	ea21 0105 	bic.w	r1, r1, r5
34183a36:	fa03 f30e 	lsl.w	r3, r3, lr
34183a3a:	430b      	orrs	r3, r1
34183a3c:	f84c 3006 	str.w	r3, [ip, r6]
34183a40:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34183a44:	49c3      	ldr	r1, [pc, #780]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183a46:	2b00      	cmp	r3, #0
34183a48:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183a4a:	bfb4      	ite	lt
34183a4c:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183a50:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183a54:	654b      	str	r3, [r1, #84]	@ 0x54
34183a56:	02d5      	lsls	r5, r2, #11
34183a58:	d52b      	bpl.n	34183ab2 <HAL_RCCEx_PeriphCLKConfig+0xeb6>
34183a5a:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183a5e:	49bf      	ldr	r1, [pc, #764]	@ (34183d5c <HAL_RCCEx_PeriphCLKConfig+0x1160>)
34183a60:	428b      	cmp	r3, r1
34183a62:	f000 848b 	beq.w	3418437c <HAL_RCCEx_PeriphCLKConfig+0x1780>
34183a66:	49be      	ldr	r1, [pc, #760]	@ (34183d60 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
34183a68:	428b      	cmp	r3, r1
34183a6a:	d103      	bne.n	34183a74 <HAL_RCCEx_PeriphCLKConfig+0xe78>
34183a6c:	2540      	movs	r5, #64	@ 0x40
34183a6e:	49b9      	ldr	r1, [pc, #740]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183a70:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183a74:	4eb8      	ldr	r6, [pc, #736]	@ (34183d58 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183a76:	fa5f fc83 	uxtb.w	ip, r3
34183a7a:	f85c 1006 	ldr.w	r1, [ip, r6]
34183a7e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183a82:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183a86:	fa05 f50e 	lsl.w	r5, r5, lr
34183a8a:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a8e:	ea21 0105 	bic.w	r1, r1, r5
34183a92:	fa03 f30e 	lsl.w	r3, r3, lr
34183a96:	430b      	orrs	r3, r1
34183a98:	f84c 3006 	str.w	r3, [ip, r6]
34183a9c:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183aa0:	49ac      	ldr	r1, [pc, #688]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183aa2:	2b00      	cmp	r3, #0
34183aa4:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183aa6:	bfb4      	ite	lt
34183aa8:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183aac:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183ab0:	654b      	str	r3, [r1, #84]	@ 0x54
34183ab2:	0310      	lsls	r0, r2, #12
34183ab4:	d520      	bpl.n	34183af8 <HAL_RCCEx_PeriphCLKConfig+0xefc>
34183ab6:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183aba:	4ea7      	ldr	r6, [pc, #668]	@ (34183d58 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183abc:	fa5f fc83 	uxtb.w	ip, r3
34183ac0:	f85c 1006 	ldr.w	r1, [ip, r6]
34183ac4:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183ac8:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183acc:	fa05 f50e 	lsl.w	r5, r5, lr
34183ad0:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183ad4:	ea21 0105 	bic.w	r1, r1, r5
34183ad8:	fa03 f30e 	lsl.w	r3, r3, lr
34183adc:	430b      	orrs	r3, r1
34183ade:	f84c 3006 	str.w	r3, [ip, r6]
34183ae2:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183ae6:	499b      	ldr	r1, [pc, #620]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ae8:	2b00      	cmp	r3, #0
34183aea:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183aec:	bfb4      	ite	lt
34183aee:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183af2:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183af6:	654b      	str	r3, [r1, #84]	@ 0x54
34183af8:	0291      	lsls	r1, r2, #10
34183afa:	d520      	bpl.n	34183b3e <HAL_RCCEx_PeriphCLKConfig+0xf42>
34183afc:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183b00:	4e95      	ldr	r6, [pc, #596]	@ (34183d58 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183b02:	fa5f fc83 	uxtb.w	ip, r3
34183b06:	f85c 1006 	ldr.w	r1, [ip, r6]
34183b0a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183b0e:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183b12:	fa05 f50e 	lsl.w	r5, r5, lr
34183b16:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183b1a:	ea21 0105 	bic.w	r1, r1, r5
34183b1e:	fa03 f30e 	lsl.w	r3, r3, lr
34183b22:	430b      	orrs	r3, r1
34183b24:	f84c 3006 	str.w	r3, [ip, r6]
34183b28:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183b2c:	4989      	ldr	r1, [pc, #548]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b2e:	2b00      	cmp	r3, #0
34183b30:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183b32:	bfb4      	ite	lt
34183b34:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183b38:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183b3c:	654b      	str	r3, [r1, #84]	@ 0x54
34183b3e:	0613      	lsls	r3, r2, #24
34183b40:	d508      	bpl.n	34183b54 <HAL_RCCEx_PeriphCLKConfig+0xf58>
34183b42:	4a84      	ldr	r2, [pc, #528]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b44:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
34183b48:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183b4a:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34183b4e:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
34183b52:	6253      	str	r3, [r2, #36]	@ 0x24
34183b54:	4640      	mov	r0, r8
34183b56:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
34183b5a:	f400 7540 	and.w	r5, r0, #768	@ 0x300
34183b5e:	428d      	cmp	r5, r1
34183b60:	f43f a85e 	beq.w	34182c20 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183b64:	497f      	ldr	r1, [pc, #508]	@ (34183d64 <HAL_RCCEx_PeriphCLKConfig+0x1168>)
34183b66:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
34183b68:	f045 0501 	orr.w	r5, r5, #1
34183b6c:	62cd      	str	r5, [r1, #44]	@ 0x2c
34183b6e:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
34183b70:	07cd      	lsls	r5, r1, #31
34183b72:	f53f a855 	bmi.w	34182c20 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183b76:	f04f 0801 	mov.w	r8, #1
34183b7a:	f7ff b865 	b.w	34182c48 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34183b7e:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183b82:	4d74      	ldr	r5, [pc, #464]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b84:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183b86:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
34183b8a:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183b8c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183b90:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183b94:	3f01      	subs	r7, #1
34183b96:	4301      	orrs	r1, r0
34183b98:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183b9c:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
34183ba0:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183ba4:	f7ff b873 	b.w	34182c8e <HAL_RCCEx_PeriphCLKConfig+0x92>
34183ba8:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183bac:	4d69      	ldr	r5, [pc, #420]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183bae:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183bb0:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34183bb4:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183bb6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183bba:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183bbe:	3f01      	subs	r7, #1
34183bc0:	4301      	orrs	r1, r0
34183bc2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183bc6:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34183bca:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183bce:	f7ff b85e 	b.w	34182c8e <HAL_RCCEx_PeriphCLKConfig+0x92>
34183bd2:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34183bd6:	4d5f      	ldr	r5, [pc, #380]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183bd8:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34183bdc:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
34183be0:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34183be4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183be8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183bec:	3f01      	subs	r7, #1
34183bee:	4301      	orrs	r1, r0
34183bf0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183bf4:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
34183bf8:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183bfc:	f7ff b847 	b.w	34182c8e <HAL_RCCEx_PeriphCLKConfig+0x92>
34183c00:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34183c04:	4d53      	ldr	r5, [pc, #332]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c06:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34183c0a:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
34183c0e:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34183c12:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183c16:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183c1a:	3f01      	subs	r7, #1
34183c1c:	4301      	orrs	r1, r0
34183c1e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183c22:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
34183c26:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183c2a:	f7ff b830 	b.w	34182c8e <HAL_RCCEx_PeriphCLKConfig+0x92>
34183c2e:	2640      	movs	r6, #64	@ 0x40
34183c30:	4d48      	ldr	r5, [pc, #288]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c32:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c36:	f7ff b9eb 	b.w	34183010 <HAL_RCCEx_PeriphCLKConfig+0x414>
34183c3a:	2640      	movs	r6, #64	@ 0x40
34183c3c:	4d45      	ldr	r5, [pc, #276]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c3e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c42:	f7ff ba69 	b.w	34183118 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34183c46:	2640      	movs	r6, #64	@ 0x40
34183c48:	4d42      	ldr	r5, [pc, #264]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c4a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c4e:	f7ff ba21 	b.w	34183094 <HAL_RCCEx_PeriphCLKConfig+0x498>
34183c52:	2640      	movs	r6, #64	@ 0x40
34183c54:	4d3f      	ldr	r5, [pc, #252]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c56:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c5a:	f7ff b9fa 	b.w	34183052 <HAL_RCCEx_PeriphCLKConfig+0x456>
34183c5e:	2640      	movs	r6, #64	@ 0x40
34183c60:	4d3c      	ldr	r5, [pc, #240]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c62:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c66:	f7ff b8a2 	b.w	34182dae <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34183c6a:	2640      	movs	r6, #64	@ 0x40
34183c6c:	4d39      	ldr	r5, [pc, #228]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c6e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c72:	f7ff b866 	b.w	34182d42 <HAL_RCCEx_PeriphCLKConfig+0x146>
34183c76:	2640      	movs	r6, #64	@ 0x40
34183c78:	4936      	ldr	r1, [pc, #216]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c7a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183c7e:	f7ff b8d5 	b.w	34182e2c <HAL_RCCEx_PeriphCLKConfig+0x230>
34183c82:	2640      	movs	r6, #64	@ 0x40
34183c84:	4d33      	ldr	r5, [pc, #204]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c86:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c8a:	f7ff ba66 	b.w	3418315a <HAL_RCCEx_PeriphCLKConfig+0x55e>
34183c8e:	2640      	movs	r6, #64	@ 0x40
34183c90:	4d30      	ldr	r5, [pc, #192]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c92:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c96:	f7ff b812 	b.w	34182cbe <HAL_RCCEx_PeriphCLKConfig+0xc2>
34183c9a:	2640      	movs	r6, #64	@ 0x40
34183c9c:	4d2d      	ldr	r5, [pc, #180]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c9e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183ca2:	f7ff b82d 	b.w	34182d00 <HAL_RCCEx_PeriphCLKConfig+0x104>
34183ca6:	2640      	movs	r6, #64	@ 0x40
34183ca8:	4d2a      	ldr	r5, [pc, #168]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183caa:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cae:	f7ff b89f 	b.w	34182df0 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34183cb2:	2640      	movs	r6, #64	@ 0x40
34183cb4:	4d27      	ldr	r5, [pc, #156]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cb6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183cba:	f7ff ba0c 	b.w	341830d6 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34183cbe:	2640      	movs	r6, #64	@ 0x40
34183cc0:	4924      	ldr	r1, [pc, #144]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cc2:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183cc6:	f7ff b85a 	b.w	34182d7e <HAL_RCCEx_PeriphCLKConfig+0x182>
34183cca:	2640      	movs	r6, #64	@ 0x40
34183ccc:	4921      	ldr	r1, [pc, #132]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cce:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183cd2:	f7ff b8c8 	b.w	34182e66 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34183cd6:	2540      	movs	r5, #64	@ 0x40
34183cd8:	491e      	ldr	r1, [pc, #120]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cda:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183cde:	f7ff bbb9 	b.w	34183454 <HAL_RCCEx_PeriphCLKConfig+0x858>
34183ce2:	2540      	movs	r5, #64	@ 0x40
34183ce4:	491b      	ldr	r1, [pc, #108]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ce6:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183cea:	e431      	b.n	34183550 <HAL_RCCEx_PeriphCLKConfig+0x954>
34183cec:	2540      	movs	r5, #64	@ 0x40
34183cee:	4919      	ldr	r1, [pc, #100]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cf0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183cf4:	f7ff bbe6 	b.w	341834c4 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34183cf8:	2540      	movs	r5, #64	@ 0x40
34183cfa:	4916      	ldr	r1, [pc, #88]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cfc:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d00:	e46c      	b.n	341835dc <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34183d02:	2540      	movs	r5, #64	@ 0x40
34183d04:	4b13      	ldr	r3, [pc, #76]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d06:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
34183d0a:	f7ff bbc3 	b.w	34183494 <HAL_RCCEx_PeriphCLKConfig+0x898>
34183d0e:	2640      	movs	r6, #64	@ 0x40
34183d10:	4910      	ldr	r1, [pc, #64]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d12:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d16:	f7ff bb4c 	b.w	341833b2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34183d1a:	2540      	movs	r5, #64	@ 0x40
34183d1c:	490d      	ldr	r1, [pc, #52]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d1e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d22:	e438      	b.n	34183596 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34183d24:	2640      	movs	r6, #64	@ 0x40
34183d26:	490b      	ldr	r1, [pc, #44]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d28:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183d2c:	f7ff bb12 	b.w	34183354 <HAL_RCCEx_PeriphCLKConfig+0x758>
34183d30:	2540      	movs	r5, #64	@ 0x40
34183d32:	4908      	ldr	r1, [pc, #32]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d34:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d38:	f7ff bbe7 	b.w	3418350a <HAL_RCCEx_PeriphCLKConfig+0x90e>
34183d3c:	2640      	movs	r6, #64	@ 0x40
34183d3e:	4d05      	ldr	r5, [pc, #20]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d40:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d44:	f7ff bb62 	b.w	3418340c <HAL_RCCEx_PeriphCLKConfig+0x810>
34183d48:	2540      	movs	r5, #64	@ 0x40
34183d4a:	4902      	ldr	r1, [pc, #8]	@ (34183d54 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d4c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d50:	e498      	b.n	34183684 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34183d52:	bf00      	nop
34183d54:	56028000 	.word	0x56028000
34183d58:	56028144 	.word	0x56028144
34183d5c:	03021414 	.word	0x03021414
34183d60:	03011414 	.word	0x03011414
34183d64:	56024800 	.word	0x56024800
34183d68:	2540      	movs	r5, #64	@ 0x40
34183d6a:	49cf      	ldr	r1, [pc, #828]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183d6c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d70:	e4ab      	b.n	341836ca <HAL_RCCEx_PeriphCLKConfig+0xace>
34183d72:	2540      	movs	r5, #64	@ 0x40
34183d74:	49cc      	ldr	r1, [pc, #816]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183d76:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d7a:	e532      	b.n	341837e2 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34183d7c:	2540      	movs	r5, #64	@ 0x40
34183d7e:	49ca      	ldr	r1, [pc, #808]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183d80:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d84:	e4e7      	b.n	34183756 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34183d86:	2540      	movs	r5, #64	@ 0x40
34183d88:	49c7      	ldr	r1, [pc, #796]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183d8a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d8e:	e56e      	b.n	3418386e <HAL_RCCEx_PeriphCLKConfig+0xc72>
34183d90:	2540      	movs	r5, #64	@ 0x40
34183d92:	49c5      	ldr	r1, [pc, #788]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183d94:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183d98:	e4ba      	b.n	34183710 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183d9a:	2540      	movs	r5, #64	@ 0x40
34183d9c:	49c2      	ldr	r1, [pc, #776]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183d9e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183da2:	e541      	b.n	34183828 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183da4:	2540      	movs	r5, #64	@ 0x40
34183da6:	49c0      	ldr	r1, [pc, #768]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183da8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dac:	e4f6      	b.n	3418379c <HAL_RCCEx_PeriphCLKConfig+0xba0>
34183dae:	2540      	movs	r5, #64	@ 0x40
34183db0:	49bd      	ldr	r1, [pc, #756]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183db2:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183db6:	e57d      	b.n	341838b4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34183db8:	2540      	movs	r5, #64	@ 0x40
34183dba:	49bb      	ldr	r1, [pc, #748]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dbc:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dc0:	e59b      	b.n	341838fa <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34183dc2:	2540      	movs	r5, #64	@ 0x40
34183dc4:	49b8      	ldr	r1, [pc, #736]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dc6:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183dca:	e5b9      	b.n	34183940 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34183dcc:	4db6      	ldr	r5, [pc, #728]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dce:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
34183dd2:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34183dd6:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
34183dda:	4308      	orrs	r0, r1
34183ddc:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
34183de0:	f7fe bf28 	b.w	34182c34 <HAL_RCCEx_PeriphCLKConfig+0x38>
34183de4:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183de8:	4daf      	ldr	r5, [pc, #700]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183dea:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183dec:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183df0:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183df2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183df6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183dfa:	3e01      	subs	r6, #1
34183dfc:	4301      	orrs	r1, r0
34183dfe:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183e02:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183e06:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183e0a:	e481      	b.n	34183710 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183e0c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183e10:	4da5      	ldr	r5, [pc, #660]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e12:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183e14:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183e18:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183e1a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183e1e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183e22:	3e01      	subs	r6, #1
34183e24:	4301      	orrs	r1, r0
34183e26:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183e2a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183e2e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183e32:	e4f9      	b.n	34183828 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183e34:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183e38:	4e9b      	ldr	r6, [pc, #620]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e3a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183e3c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34183e40:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183e42:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183e46:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183e4a:	3f01      	subs	r7, #1
34183e4c:	4305      	orrs	r5, r0
34183e4e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183e52:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34183e56:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183e5a:	f7ff b9fe 	b.w	3418325a <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183e5e:	2740      	movs	r7, #64	@ 0x40
34183e60:	4d91      	ldr	r5, [pc, #580]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e62:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34183e64:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
34183e68:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34183e6a:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34183e6e:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34183e72:	3e01      	subs	r6, #1
34183e74:	4303      	orrs	r3, r0
34183e76:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34183e7a:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
34183e7e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183e82:	f7ff bb07 	b.w	34183494 <HAL_RCCEx_PeriphCLKConfig+0x898>
34183e86:	2780      	movs	r7, #128	@ 0x80
34183e88:	4d87      	ldr	r5, [pc, #540]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183e8a:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34183e8c:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34183e90:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34183e92:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183e96:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183e9a:	3e01      	subs	r6, #1
34183e9c:	4301      	orrs	r1, r0
34183e9e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183ea2:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34183ea6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183eaa:	f7ff bb51 	b.w	34183550 <HAL_RCCEx_PeriphCLKConfig+0x954>
34183eae:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183eb2:	4d7d      	ldr	r5, [pc, #500]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183eb4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183eb6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183eba:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183ebc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183ec0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183ec4:	3e01      	subs	r6, #1
34183ec6:	4301      	orrs	r1, r0
34183ec8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183ecc:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183ed0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183ed4:	f7ff bb82 	b.w	341835dc <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34183ed8:	f04f 0c08 	mov.w	ip, #8
34183edc:	4e72      	ldr	r6, [pc, #456]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ede:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34183ee0:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34183ee4:	6a20      	ldr	r0, [r4, #32]
34183ee6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183eea:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183eee:	3f01      	subs	r7, #1
34183ef0:	4305      	orrs	r5, r0
34183ef2:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183ef6:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34183efa:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183efe:	f7fe bf77 	b.w	34182df0 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34183f02:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183f06:	4e68      	ldr	r6, [pc, #416]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f08:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183f0a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34183f0e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183f10:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183f14:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183f18:	3f01      	subs	r7, #1
34183f1a:	4305      	orrs	r5, r0
34183f1c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183f20:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34183f24:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183f28:	f7ff b917 	b.w	3418315a <HAL_RCCEx_PeriphCLKConfig+0x55e>
34183f2c:	f04f 0c04 	mov.w	ip, #4
34183f30:	4e5d      	ldr	r6, [pc, #372]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f32:	69e7      	ldr	r7, [r4, #28]
34183f34:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34183f38:	69a0      	ldr	r0, [r4, #24]
34183f3a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183f3e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183f42:	3f01      	subs	r7, #1
34183f44:	4305      	orrs	r5, r0
34183f46:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183f4a:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34183f4e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183f52:	f7fe beb4 	b.w	34182cbe <HAL_RCCEx_PeriphCLKConfig+0xc2>
34183f56:	f04f 0c04 	mov.w	ip, #4
34183f5a:	4e53      	ldr	r6, [pc, #332]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f5c:	69e7      	ldr	r7, [r4, #28]
34183f5e:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34183f62:	69a0      	ldr	r0, [r4, #24]
34183f64:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183f68:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183f6c:	3f01      	subs	r7, #1
34183f6e:	4305      	orrs	r5, r0
34183f70:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183f74:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34183f78:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183f7c:	f7fe bec0 	b.w	34182d00 <HAL_RCCEx_PeriphCLKConfig+0x104>
34183f80:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183f84:	4d48      	ldr	r5, [pc, #288]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f86:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183f88:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183f8c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183f8e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183f92:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183f96:	3e01      	subs	r6, #1
34183f98:	4301      	orrs	r1, r0
34183f9a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183f9e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183fa2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183fa6:	e4a8      	b.n	341838fa <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34183fa8:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183fac:	4e3e      	ldr	r6, [pc, #248]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fae:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183fb0:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34183fb4:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183fb6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183fba:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183fbe:	3f01      	subs	r7, #1
34183fc0:	4305      	orrs	r5, r0
34183fc2:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183fc6:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34183fca:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183fce:	f7ff b8a3 	b.w	34183118 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34183fd2:	f04f 0c08 	mov.w	ip, #8
34183fd6:	4e34      	ldr	r6, [pc, #208]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fd8:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34183fda:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34183fde:	6a20      	ldr	r0, [r4, #32]
34183fe0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183fe4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183fe8:	3f01      	subs	r7, #1
34183fea:	4305      	orrs	r5, r0
34183fec:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183ff0:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34183ff4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183ff8:	f7fe bed9 	b.w	34182dae <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34183ffc:	f04f 0c04 	mov.w	ip, #4
34184000:	4e29      	ldr	r6, [pc, #164]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184002:	69e7      	ldr	r7, [r4, #28]
34184004:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184008:	69a0      	ldr	r0, [r4, #24]
3418400a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418400e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184012:	3f01      	subs	r7, #1
34184014:	4305      	orrs	r5, r0
34184016:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418401a:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
3418401e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184022:	f7fe be8e 	b.w	34182d42 <HAL_RCCEx_PeriphCLKConfig+0x146>
34184026:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
3418402a:	4e1f      	ldr	r6, [pc, #124]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418402c:	6e67      	ldr	r7, [r4, #100]	@ 0x64
3418402e:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
34184032:	6e20      	ldr	r0, [r4, #96]	@ 0x60
34184034:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184038:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418403c:	3f01      	subs	r7, #1
3418403e:	4301      	orrs	r1, r0
34184040:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184044:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
34184048:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418404c:	f7fe bf51 	b.w	34182ef2 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34184050:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
34184054:	4e14      	ldr	r6, [pc, #80]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184056:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
3418405a:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
3418405e:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
34184062:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184066:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418406a:	3f01      	subs	r7, #1
3418406c:	4301      	orrs	r1, r0
3418406e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184072:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
34184076:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418407a:	f7fe bf23 	b.w	34182ec4 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
3418407e:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
34184082:	4d09      	ldr	r5, [pc, #36]	@ (341840a8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184084:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
34184086:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
3418408a:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
3418408c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184090:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184094:	3f01      	subs	r7, #1
34184096:	4301      	orrs	r1, r0
34184098:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418409c:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
341840a0:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341840a4:	f7fe bf82 	b.w	34182fac <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341840a8:	56028000 	.word	0x56028000
341840ac:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341840b0:	4edc      	ldr	r6, [pc, #880]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341840b2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341840b4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341840b8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341840ba:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341840be:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341840c2:	3f01      	subs	r7, #1
341840c4:	4305      	orrs	r5, r0
341840c6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341840ca:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341840ce:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341840d2:	f7ff b862 	b.w	3418319a <HAL_RCCEx_PeriphCLKConfig+0x59e>
341840d6:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341840da:	4ed2      	ldr	r6, [pc, #840]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341840dc:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341840de:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341840e2:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341840e4:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341840e8:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341840ec:	3f01      	subs	r7, #1
341840ee:	4305      	orrs	r5, r0
341840f0:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341840f4:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341840f8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341840fc:	f7fe bf88 	b.w	34183010 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184100:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184104:	4ec7      	ldr	r6, [pc, #796]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184106:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184108:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418410c:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418410e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184112:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184116:	3f01      	subs	r7, #1
34184118:	4305      	orrs	r5, r0
3418411a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418411e:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184122:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184126:	f7fe bfb5 	b.w	34183094 <HAL_RCCEx_PeriphCLKConfig+0x498>
3418412a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418412e:	4ebd      	ldr	r6, [pc, #756]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184130:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184132:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184136:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184138:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418413c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184140:	3f01      	subs	r7, #1
34184142:	4305      	orrs	r5, r0
34184144:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184148:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418414c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184150:	f7ff b863 	b.w	3418321a <HAL_RCCEx_PeriphCLKConfig+0x61e>
34184154:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
34184158:	4eb2      	ldr	r6, [pc, #712]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418415a:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
3418415e:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
34184162:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34184166:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418416a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418416e:	3f01      	subs	r7, #1
34184170:	4301      	orrs	r1, r0
34184172:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184176:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
3418417a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418417e:	f7ff b900 	b.w	34183382 <HAL_RCCEx_PeriphCLKConfig+0x786>
34184182:	2740      	movs	r7, #64	@ 0x40
34184184:	4da7      	ldr	r5, [pc, #668]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184186:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34184188:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
3418418c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
3418418e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184192:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184196:	3e01      	subs	r6, #1
34184198:	4301      	orrs	r1, r0
3418419a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418419e:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
341841a2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341841a6:	f7ff b955 	b.w	34183454 <HAL_RCCEx_PeriphCLKConfig+0x858>
341841aa:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341841ae:	4e9d      	ldr	r6, [pc, #628]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341841b0:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341841b2:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341841b6:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341841b8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341841bc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341841c0:	3f01      	subs	r7, #1
341841c2:	4305      	orrs	r5, r0
341841c4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341841c8:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341841cc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341841d0:	f7fe bf81 	b.w	341830d6 <HAL_RCCEx_PeriphCLKConfig+0x4da>
341841d4:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341841d8:	4e92      	ldr	r6, [pc, #584]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341841da:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341841dc:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
341841e0:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341841e2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341841e6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841ea:	3f01      	subs	r7, #1
341841ec:	4301      	orrs	r1, r0
341841ee:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341841f2:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
341841f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341841fa:	f7fe be34 	b.w	34182e66 <HAL_RCCEx_PeriphCLKConfig+0x26a>
341841fe:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184202:	4e88      	ldr	r6, [pc, #544]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184204:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184206:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418420a:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418420c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184210:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184214:	3f01      	subs	r7, #1
34184216:	4305      	orrs	r5, r0
34184218:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418421c:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184220:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184224:	f7fe bfd9 	b.w	341831da <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184228:	f04f 0c04 	mov.w	ip, #4
3418422c:	4e7d      	ldr	r6, [pc, #500]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418422e:	69e7      	ldr	r7, [r4, #28]
34184230:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
34184234:	69a0      	ldr	r0, [r4, #24]
34184236:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418423a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418423e:	3f01      	subs	r7, #1
34184240:	4301      	orrs	r1, r0
34184242:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184246:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
3418424a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418424e:	f7fe bd96 	b.w	34182d7e <HAL_RCCEx_PeriphCLKConfig+0x182>
34184252:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34184256:	4e73      	ldr	r6, [pc, #460]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184258:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
3418425c:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
34184260:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34184264:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184268:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418426c:	3f01      	subs	r7, #1
3418426e:	4301      	orrs	r1, r0
34184270:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184274:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
34184278:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418427c:	f7fe beb0 	b.w	34182fe0 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34184280:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184284:	4e67      	ldr	r6, [pc, #412]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184286:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184288:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
3418428c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
3418428e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184292:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184296:	3f01      	subs	r7, #1
34184298:	4301      	orrs	r1, r0
3418429a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418429e:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
341842a2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341842a6:	f7fe bdc1 	b.w	34182e2c <HAL_RCCEx_PeriphCLKConfig+0x230>
341842aa:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341842ae:	4e5d      	ldr	r6, [pc, #372]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842b0:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341842b2:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341842b6:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341842b8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341842bc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341842c0:	3f01      	subs	r7, #1
341842c2:	4305      	orrs	r5, r0
341842c4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341842c8:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
341842cc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341842d0:	f7fe bebf 	b.w	34183052 <HAL_RCCEx_PeriphCLKConfig+0x456>
341842d4:	f44f 7780 	mov.w	r7, #256	@ 0x100
341842d8:	4d52      	ldr	r5, [pc, #328]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842da:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341842dc:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341842e0:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341842e2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842e6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842ea:	3e01      	subs	r6, #1
341842ec:	4301      	orrs	r1, r0
341842ee:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341842f2:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341842f6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341842fa:	f7ff badb 	b.w	341838b4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
341842fe:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184302:	4d48      	ldr	r5, [pc, #288]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184304:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184306:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418430a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418430c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184310:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184314:	3e01      	subs	r6, #1
34184316:	4301      	orrs	r1, r0
34184318:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418431c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184320:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184324:	f7ff ba3a 	b.w	3418379c <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184328:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418432c:	4d3d      	ldr	r5, [pc, #244]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418432e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184330:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184334:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184336:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418433a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418433e:	3e01      	subs	r6, #1
34184340:	4301      	orrs	r1, r0
34184342:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184346:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418434a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418434e:	f7ff baf7 	b.w	34183940 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184352:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184356:	4d33      	ldr	r5, [pc, #204]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184358:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
3418435a:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
3418435e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184360:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184364:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184368:	3e01      	subs	r6, #1
3418436a:	4301      	orrs	r1, r0
3418436c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184370:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184374:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184378:	f7ff bb4e 	b.w	34183a18 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
3418437c:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184380:	4d28      	ldr	r5, [pc, #160]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184382:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184384:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184388:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418438a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418438e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184392:	3e01      	subs	r6, #1
34184394:	4301      	orrs	r1, r0
34184396:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418439a:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
3418439e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341843a2:	f7ff bb67 	b.w	34183a74 <HAL_RCCEx_PeriphCLKConfig+0xe78>
341843a6:	f44f 7780 	mov.w	r7, #256	@ 0x100
341843aa:	4d1e      	ldr	r5, [pc, #120]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843ac:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341843ae:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341843b2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341843b4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843b8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843bc:	3e01      	subs	r6, #1
341843be:	4301      	orrs	r1, r0
341843c0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341843c4:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341843c8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341843cc:	f7ff b8e3 	b.w	34183596 <HAL_RCCEx_PeriphCLKConfig+0x99a>
341843d0:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341843d4:	4e13      	ldr	r6, [pc, #76]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843d6:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341843d8:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
341843dc:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341843de:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843e2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843e6:	3f01      	subs	r7, #1
341843e8:	4301      	orrs	r1, r0
341843ea:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341843ee:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
341843f2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341843f6:	f7fe bfdc 	b.w	341833b2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
341843fa:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341843fe:	4e09      	ldr	r6, [pc, #36]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184400:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184402:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184406:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184408:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418440c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184410:	3f01      	subs	r7, #1
34184412:	4305      	orrs	r5, r0
34184414:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184418:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
3418441c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184420:	f7fe bf77 	b.w	34183312 <HAL_RCCEx_PeriphCLKConfig+0x716>
34184424:	56028000 	.word	0x56028000
34184428:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
3418442c:	4eda      	ldr	r6, [pc, #872]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418442e:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34184432:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
34184436:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
3418443a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418443e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184442:	3f01      	subs	r7, #1
34184444:	4301      	orrs	r1, r0
34184446:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418444a:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
3418444e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184452:	f7fe bfc3 	b.w	341833dc <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34184456:	2780      	movs	r7, #128	@ 0x80
34184458:	4dcf      	ldr	r5, [pc, #828]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418445a:	6c66      	ldr	r6, [r4, #68]	@ 0x44
3418445c:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184460:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184462:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184466:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418446a:	3e01      	subs	r6, #1
3418446c:	4301      	orrs	r1, r0
3418446e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184472:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184476:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418447a:	f7ff b823 	b.w	341834c4 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
3418447e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184482:	4dc5      	ldr	r5, [pc, #788]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184484:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184486:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418448a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418448c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184490:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184494:	3e01      	subs	r6, #1
34184496:	4301      	orrs	r1, r0
34184498:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418449c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341844a0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844a4:	f7ff b9e3 	b.w	3418386e <HAL_RCCEx_PeriphCLKConfig+0xc72>
341844a8:	f44f 7780 	mov.w	r7, #256	@ 0x100
341844ac:	4dba      	ldr	r5, [pc, #744]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341844ae:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341844b0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341844b4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341844b6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844ba:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844be:	3e01      	subs	r6, #1
341844c0:	4301      	orrs	r1, r0
341844c2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844c6:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341844ca:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844ce:	f7ff b942 	b.w	34183756 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
341844d2:	f44f 7c80 	mov.w	ip, #256	@ 0x100
341844d6:	4eb0      	ldr	r6, [pc, #704]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341844d8:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
341844da:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
341844de:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341844e0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844e4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844e8:	3f01      	subs	r7, #1
341844ea:	4301      	orrs	r1, r0
341844ec:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341844f0:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
341844f4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341844f8:	f7fe bf2c 	b.w	34183354 <HAL_RCCEx_PeriphCLKConfig+0x758>
341844fc:	2780      	movs	r7, #128	@ 0x80
341844fe:	4da6      	ldr	r5, [pc, #664]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184500:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184502:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184506:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184508:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418450c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184510:	3e01      	subs	r6, #1
34184512:	4301      	orrs	r1, r0
34184514:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184518:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
3418451c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184520:	f7fe bff3 	b.w	3418350a <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184524:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184528:	4d9b      	ldr	r5, [pc, #620]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418452a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418452c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184530:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184532:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184536:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418453a:	3e01      	subs	r6, #1
3418453c:	4301      	orrs	r1, r0
3418453e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184542:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184546:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418454a:	f7ff b8be 	b.w	341836ca <HAL_RCCEx_PeriphCLKConfig+0xace>
3418454e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184552:	4d91      	ldr	r5, [pc, #580]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184554:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184556:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418455a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418455c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184560:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184564:	3e01      	subs	r6, #1
34184566:	4301      	orrs	r1, r0
34184568:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418456c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184570:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184574:	f7ff b935 	b.w	341837e2 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184578:	2780      	movs	r7, #128	@ 0x80
3418457a:	4d87      	ldr	r5, [pc, #540]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418457c:	6c66      	ldr	r6, [r4, #68]	@ 0x44
3418457e:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184582:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184584:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184588:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418458c:	3e01      	subs	r6, #1
3418458e:	4301      	orrs	r1, r0
34184590:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184594:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184598:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418459c:	f7ff b872 	b.w	34183684 <HAL_RCCEx_PeriphCLKConfig+0xa88>
341845a0:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341845a4:	4e7c      	ldr	r6, [pc, #496]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845a6:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341845a8:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
341845ac:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341845ae:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341845b2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341845b6:	3f01      	subs	r7, #1
341845b8:	4305      	orrs	r5, r0
341845ba:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341845be:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
341845c2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341845c6:	f7fe bf21 	b.w	3418340c <HAL_RCCEx_PeriphCLKConfig+0x810>
341845ca:	f44f 7780 	mov.w	r7, #256	@ 0x100
341845ce:	4d72      	ldr	r5, [pc, #456]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845d0:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341845d2:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341845d6:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341845d8:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845dc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845e0:	3e01      	subs	r6, #1
341845e2:	4301      	orrs	r1, r0
341845e4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845e8:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341845ec:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341845f0:	f7ff b848 	b.w	34183684 <HAL_RCCEx_PeriphCLKConfig+0xa88>
341845f4:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341845f8:	4d67      	ldr	r5, [pc, #412]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845fa:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341845fc:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184600:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184602:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184606:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418460a:	3e01      	subs	r6, #1
3418460c:	4301      	orrs	r1, r0
3418460e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184612:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184616:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418461a:	f7ff b856 	b.w	341836ca <HAL_RCCEx_PeriphCLKConfig+0xace>
3418461e:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184622:	4d5d      	ldr	r5, [pc, #372]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184624:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184626:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418462a:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418462c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184630:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184634:	3e01      	subs	r6, #1
34184636:	4301      	orrs	r1, r0
34184638:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418463c:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184640:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184644:	f7ff b887 	b.w	34183756 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184648:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418464c:	4d52      	ldr	r5, [pc, #328]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418464e:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184650:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184654:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184656:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418465a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418465e:	3e01      	subs	r6, #1
34184660:	4301      	orrs	r1, r0
34184662:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184666:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418466a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418466e:	f7ff b8b8 	b.w	341837e2 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184672:	2780      	movs	r7, #128	@ 0x80
34184674:	4d48      	ldr	r5, [pc, #288]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184676:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184678:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
3418467c:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418467e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184682:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184686:	3e01      	subs	r6, #1
34184688:	4301      	orrs	r1, r0
3418468a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418468e:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184692:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184696:	f7fe bedd 	b.w	34183454 <HAL_RCCEx_PeriphCLKConfig+0x858>
3418469a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418469e:	4e3e      	ldr	r6, [pc, #248]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846a0:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341846a2:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341846a6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341846a8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341846ac:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341846b0:	3f01      	subs	r7, #1
341846b2:	4305      	orrs	r5, r0
341846b4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341846b8:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341846bc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341846c0:	f7fe bd09 	b.w	341830d6 <HAL_RCCEx_PeriphCLKConfig+0x4da>
341846c4:	f04f 0c08 	mov.w	ip, #8
341846c8:	4e33      	ldr	r6, [pc, #204]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846ca:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341846cc:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
341846d0:	6a20      	ldr	r0, [r4, #32]
341846d2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341846d6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341846da:	3f01      	subs	r7, #1
341846dc:	4301      	orrs	r1, r0
341846de:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341846e2:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
341846e6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341846ea:	f7fe bb48 	b.w	34182d7e <HAL_RCCEx_PeriphCLKConfig+0x182>
341846ee:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341846f2:	4e29      	ldr	r6, [pc, #164]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846f4:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341846f6:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341846fa:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341846fc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184700:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184704:	3f01      	subs	r7, #1
34184706:	4301      	orrs	r1, r0
34184708:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418470c:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184710:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184714:	f7fe bba7 	b.w	34182e66 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184718:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418471c:	4d1e      	ldr	r5, [pc, #120]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418471e:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184720:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184724:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184726:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418472a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418472e:	3e01      	subs	r6, #1
34184730:	4301      	orrs	r1, r0
34184732:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184736:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418473a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418473e:	f7ff b8b9 	b.w	341838b4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184742:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184746:	4d14      	ldr	r5, [pc, #80]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184748:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418474a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418474e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184750:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184754:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184758:	3e01      	subs	r6, #1
3418475a:	4301      	orrs	r1, r0
3418475c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184760:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184764:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184768:	f7ff b8c7 	b.w	341838fa <HAL_RCCEx_PeriphCLKConfig+0xcfe>
3418476c:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184770:	4e09      	ldr	r6, [pc, #36]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184772:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184774:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184778:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418477a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418477e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184782:	3f01      	subs	r7, #1
34184784:	4301      	orrs	r1, r0
34184786:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418478a:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
3418478e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184792:	f7fe bb4b 	b.w	34182e2c <HAL_RCCEx_PeriphCLKConfig+0x230>
34184796:	bf00      	nop
34184798:	56028000 	.word	0x56028000
3418479c:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341847a0:	4eda      	ldr	r6, [pc, #872]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341847a2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341847a4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341847a8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341847aa:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847ae:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847b2:	3f01      	subs	r7, #1
341847b4:	4305      	orrs	r5, r0
341847b6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847ba:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341847be:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847c2:	f7fe bc46 	b.w	34183052 <HAL_RCCEx_PeriphCLKConfig+0x456>
341847c6:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341847ca:	4ed0      	ldr	r6, [pc, #832]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341847cc:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341847ce:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
341847d2:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341847d4:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847d8:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847dc:	3f01      	subs	r7, #1
341847de:	4305      	orrs	r5, r0
341847e0:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847e4:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
341847e8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847ec:	f7fe be0e 	b.w	3418340c <HAL_RCCEx_PeriphCLKConfig+0x810>
341847f0:	f44f 7780 	mov.w	r7, #256	@ 0x100
341847f4:	4dc5      	ldr	r5, [pc, #788]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341847f6:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341847f8:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341847fc:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341847fe:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184802:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184806:	3e01      	subs	r6, #1
34184808:	4301      	orrs	r1, r0
3418480a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418480e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184812:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184816:	f7fe be78 	b.w	3418350a <HAL_RCCEx_PeriphCLKConfig+0x90e>
3418481a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418481e:	4dbb      	ldr	r5, [pc, #748]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184820:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184822:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184826:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184828:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418482c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184830:	3e01      	subs	r6, #1
34184832:	4301      	orrs	r1, r0
34184834:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184838:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418483c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184840:	f7ff b815 	b.w	3418386e <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184844:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184848:	4db0      	ldr	r5, [pc, #704]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418484a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418484c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184850:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184852:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184856:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418485a:	3e01      	subs	r6, #1
3418485c:	4301      	orrs	r1, r0
3418485e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184862:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184866:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418486a:	f7fe bf51 	b.w	34183710 <HAL_RCCEx_PeriphCLKConfig+0xb14>
3418486e:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
34184872:	4ea6      	ldr	r6, [pc, #664]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184874:	6f67      	ldr	r7, [r4, #116]	@ 0x74
34184876:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
3418487a:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418487c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184880:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184884:	3f01      	subs	r7, #1
34184886:	4301      	orrs	r1, r0
34184888:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418488c:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
34184890:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184894:	f7fe bd5e 	b.w	34183354 <HAL_RCCEx_PeriphCLKConfig+0x758>
34184898:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418489c:	4d9b      	ldr	r5, [pc, #620]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418489e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341848a0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341848a4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341848a6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848aa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848ae:	3e01      	subs	r6, #1
341848b0:	4301      	orrs	r1, r0
341848b2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341848b6:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341848ba:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848be:	f7fe be01 	b.w	341834c4 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
341848c2:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341848c6:	4d91      	ldr	r5, [pc, #580]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341848c8:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341848ca:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341848ce:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341848d0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848d4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848d8:	3e01      	subs	r6, #1
341848da:	4301      	orrs	r1, r0
341848dc:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341848e0:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341848e4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848e8:	f7ff b82a 	b.w	34183940 <HAL_RCCEx_PeriphCLKConfig+0xd44>
341848ec:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341848f0:	4d86      	ldr	r5, [pc, #536]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341848f2:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341848f4:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341848f8:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341848fa:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848fe:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184902:	3e01      	subs	r6, #1
34184904:	4301      	orrs	r1, r0
34184906:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418490a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418490e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184912:	f7fe be40 	b.w	34183596 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184916:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418491a:	4e7c      	ldr	r6, [pc, #496]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418491c:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418491e:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184922:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184924:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184928:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418492c:	3f01      	subs	r7, #1
3418492e:	4305      	orrs	r5, r0
34184930:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184934:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184938:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418493c:	f7fe bb68 	b.w	34183010 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184940:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184944:	4e71      	ldr	r6, [pc, #452]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184946:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184948:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418494c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418494e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184952:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184956:	3f01      	subs	r7, #1
34184958:	4305      	orrs	r5, r0
3418495a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418495e:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184962:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184966:	f7fe bb95 	b.w	34183094 <HAL_RCCEx_PeriphCLKConfig+0x498>
3418496a:	f04f 0c10 	mov.w	ip, #16
3418496e:	4e67      	ldr	r6, [pc, #412]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184970:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34184972:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34184976:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34184978:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418497c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184980:	3f01      	subs	r7, #1
34184982:	4305      	orrs	r5, r0
34184984:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184988:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
3418498c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184990:	f7fe ba0d 	b.w	34182dae <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184994:	f04f 0c08 	mov.w	ip, #8
34184998:	4e5c      	ldr	r6, [pc, #368]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418499a:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418499c:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341849a0:	6a20      	ldr	r0, [r4, #32]
341849a2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849a6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849aa:	3f01      	subs	r7, #1
341849ac:	4305      	orrs	r5, r0
341849ae:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341849b2:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341849b6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849ba:	f7fe b9c2 	b.w	34182d42 <HAL_RCCEx_PeriphCLKConfig+0x146>
341849be:	f04f 0c08 	mov.w	ip, #8
341849c2:	4e52      	ldr	r6, [pc, #328]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849c4:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341849c6:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341849ca:	6a20      	ldr	r0, [r4, #32]
341849cc:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849d0:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849d4:	3f01      	subs	r7, #1
341849d6:	4305      	orrs	r5, r0
341849d8:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341849dc:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341849e0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849e4:	f7fe b96b 	b.w	34182cbe <HAL_RCCEx_PeriphCLKConfig+0xc2>
341849e8:	f04f 0c08 	mov.w	ip, #8
341849ec:	4e47      	ldr	r6, [pc, #284]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849ee:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341849f0:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341849f4:	6a20      	ldr	r0, [r4, #32]
341849f6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849fa:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849fe:	3f01      	subs	r7, #1
34184a00:	4305      	orrs	r5, r0
34184a02:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a06:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184a0a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a0e:	f7fe b977 	b.w	34182d00 <HAL_RCCEx_PeriphCLKConfig+0x104>
34184a12:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a16:	4e3d      	ldr	r6, [pc, #244]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a18:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a1a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a1e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a20:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a24:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a28:	3f01      	subs	r7, #1
34184a2a:	4305      	orrs	r5, r0
34184a2c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a30:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184a34:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a38:	f7fe bb6e 	b.w	34183118 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184a3c:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184a40:	4e32      	ldr	r6, [pc, #200]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a42:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184a44:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184a48:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184a4a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a4e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a52:	3f01      	subs	r7, #1
34184a54:	4301      	orrs	r1, r0
34184a56:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184a5a:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184a5e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a62:	f7fe bca6 	b.w	341833b2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184a66:	2780      	movs	r7, #128	@ 0x80
34184a68:	4d28      	ldr	r5, [pc, #160]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a6a:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184a6c:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
34184a70:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184a72:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34184a76:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34184a7a:	3e01      	subs	r6, #1
34184a7c:	4303      	orrs	r3, r0
34184a7e:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34184a82:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
34184a86:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a8a:	f7fe bd03 	b.w	34183494 <HAL_RCCEx_PeriphCLKConfig+0x898>
34184a8e:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184a92:	4d1e      	ldr	r5, [pc, #120]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a94:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184a96:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184a9a:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184a9c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184aa0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184aa4:	3e01      	subs	r6, #1
34184aa6:	4301      	orrs	r1, r0
34184aa8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184aac:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184ab0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ab4:	f7fe be72 	b.w	3418379c <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184ab8:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184abc:	4d13      	ldr	r5, [pc, #76]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184abe:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184ac0:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184ac4:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184ac6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184aca:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ace:	3e01      	subs	r6, #1
34184ad0:	4301      	orrs	r1, r0
34184ad2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184ad6:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184ada:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ade:	f7fe bea3 	b.w	34183828 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34184ae2:	f04f 0c10 	mov.w	ip, #16
34184ae6:	4e09      	ldr	r6, [pc, #36]	@ (34184b0c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ae8:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34184aea:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34184aee:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34184af0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184af4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184af8:	3f01      	subs	r7, #1
34184afa:	4305      	orrs	r5, r0
34184afc:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b00:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34184b04:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b08:	f7fe b972 	b.w	34182df0 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34184b0c:	56028000 	.word	0x56028000
34184b10:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184b14:	4e2b      	ldr	r6, [pc, #172]	@ (34184bc4 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184b16:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184b18:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184b1c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184b1e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b22:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b26:	3f01      	subs	r7, #1
34184b28:	4305      	orrs	r5, r0
34184b2a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b2e:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184b32:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b36:	f7fe bb10 	b.w	3418315a <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184b3a:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184b3e:	4d21      	ldr	r5, [pc, #132]	@ (34184bc4 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184b40:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184b42:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184b46:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184b48:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b4c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b50:	3e01      	subs	r6, #1
34184b52:	4301      	orrs	r1, r0
34184b54:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b58:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184b5c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184b60:	f7fe bcf6 	b.w	34183550 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184b64:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184b68:	4d16      	ldr	r5, [pc, #88]	@ (34184bc4 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184b6a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184b6c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184b70:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184b72:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b76:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b7a:	3e01      	subs	r6, #1
34184b7c:	4301      	orrs	r1, r0
34184b7e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184b82:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184b86:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184b8a:	f7fe bd27 	b.w	341835dc <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184b8e:	f7fc fd31 	bl	341815f4 <HAL_GetTick>
34184b92:	4605      	mov	r5, r0
34184b94:	4e0b      	ldr	r6, [pc, #44]	@ (34184bc4 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184b96:	6873      	ldr	r3, [r6, #4]
34184b98:	0798      	lsls	r0, r3, #30
34184b9a:	d505      	bpl.n	34184ba8 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
34184b9c:	e9d4 3200 	ldrd	r3, r2, [r4]
34184ba0:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
34184ba4:	f7fe b840 	b.w	34182c28 <HAL_RCCEx_PeriphCLKConfig+0x2c>
34184ba8:	f7fc fd24 	bl	341815f4 <HAL_GetTick>
34184bac:	f241 3388 	movw	r3, #5000	@ 0x1388
34184bb0:	1b40      	subs	r0, r0, r5
34184bb2:	4298      	cmp	r0, r3
34184bb4:	d9ef      	bls.n	34184b96 <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
34184bb6:	f04f 0801 	mov.w	r8, #1
34184bba:	e9d4 3200 	ldrd	r3, r2, [r4]
34184bbe:	f7fe b843 	b.w	34182c48 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34184bc2:	bf00      	nop
34184bc4:	56028000 	.word	0x56028000

34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>:
34184bc8:	4a55      	ldr	r2, [pc, #340]	@ (34184d20 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184bca:	6853      	ldr	r3, [r2, #4]
34184bcc:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
34184bd0:	d019      	beq.n	34184c06 <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
34184bd2:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
34184bd6:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184bda:	d02d      	beq.n	34184c38 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
34184bdc:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34184be0:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184be4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184be8:	d02d      	beq.n	34184c46 <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
34184bea:	d837      	bhi.n	34184c5c <HAL_RCCEx_GetPLL1CLKFreq+0x94>
34184bec:	2b00      	cmp	r3, #0
34184bee:	f000 8085 	beq.w	34184cfc <HAL_RCCEx_GetPLL1CLKFreq+0x134>
34184bf2:	6850      	ldr	r0, [r2, #4]
34184bf4:	f010 0004 	ands.w	r0, r0, #4
34184bf8:	d024      	beq.n	34184c44 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184bfa:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184bfc:	059a      	lsls	r2, r3, #22
34184bfe:	f140 808c 	bpl.w	34184d1a <HAL_RCCEx_GetPLL1CLKFreq+0x152>
34184c02:	4948      	ldr	r1, [pc, #288]	@ (34184d24 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184c04:	e02e      	b.n	34184c64 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184c06:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
34184c0a:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184c0e:	d012      	beq.n	34184c36 <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
34184c10:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
34184c14:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184c18:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184c1c:	d00d      	beq.n	34184c3a <HAL_RCCEx_GetPLL1CLKFreq+0x72>
34184c1e:	d818      	bhi.n	34184c52 <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
34184c20:	2900      	cmp	r1, #0
34184c22:	d061      	beq.n	34184ce8 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
34184c24:	6850      	ldr	r0, [r2, #4]
34184c26:	f010 0004 	ands.w	r0, r0, #4
34184c2a:	d00b      	beq.n	34184c44 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184c2c:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184c2e:	059b      	lsls	r3, r3, #22
34184c30:	d471      	bmi.n	34184d16 <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
34184c32:	483d      	ldr	r0, [pc, #244]	@ (34184d28 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184c34:	4770      	bx	lr
34184c36:	4770      	bx	lr
34184c38:	4770      	bx	lr
34184c3a:	6850      	ldr	r0, [r2, #4]
34184c3c:	f010 0010 	ands.w	r0, r0, #16
34184c40:	d068      	beq.n	34184d14 <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
34184c42:	483a      	ldr	r0, [pc, #232]	@ (34184d2c <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184c44:	4770      	bx	lr
34184c46:	6850      	ldr	r0, [r2, #4]
34184c48:	f010 0010 	ands.w	r0, r0, #16
34184c4c:	d0fa      	beq.n	34184c44 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184c4e:	4937      	ldr	r1, [pc, #220]	@ (34184d2c <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184c50:	e008      	b.n	34184c64 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184c52:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184c56:	d15b      	bne.n	34184d10 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184c58:	4835      	ldr	r0, [pc, #212]	@ (34184d30 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184c5a:	4770      	bx	lr
34184c5c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184c60:	d156      	bne.n	34184d10 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184c62:	4933      	ldr	r1, [pc, #204]	@ (34184d30 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184c64:	4b2e      	ldr	r3, [pc, #184]	@ (34184d20 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184c66:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184c6a:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184c6e:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184c72:	4660      	mov	r0, ip
34184c74:	d0e6      	beq.n	34184c44 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184c76:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184c7a:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
34184c7e:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184c82:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184c86:	ee07 0a10 	vmov	s14, r0
34184c8a:	ee07 2a90 	vmov	s15, r2
34184c8e:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184c92:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34184d34 <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
34184c96:	ee07 1a10 	vmov	s14, r1
34184c9a:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184c9e:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184ca2:	eee5 7a24 	vfma.f32	s15, s10, s9
34184ca6:	ee06 ca90 	vmov	s13, ip
34184caa:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34184cae:	ee67 7a27 	vmul.f32	s15, s14, s15
34184cb2:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184cb6:	ee06 2a10 	vmov	s12, r2
34184cba:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184cbe:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
34184cc2:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184cc6:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184cca:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184cce:	ee06 3a10 	vmov	s12, r3
34184cd2:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184cd6:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184cda:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184cde:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184ce2:	ee17 0a90 	vmov	r0, s15
34184ce6:	4770      	bx	lr
34184ce8:	6850      	ldr	r0, [r2, #4]
34184cea:	f010 0008 	ands.w	r0, r0, #8
34184cee:	d0a9      	beq.n	34184c44 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184cf0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184cf2:	4811      	ldr	r0, [pc, #68]	@ (34184d38 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184cf4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184cf8:	40d8      	lsrs	r0, r3
34184cfa:	4770      	bx	lr
34184cfc:	6850      	ldr	r0, [r2, #4]
34184cfe:	f010 0008 	ands.w	r0, r0, #8
34184d02:	d09f      	beq.n	34184c44 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d04:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184d06:	490c      	ldr	r1, [pc, #48]	@ (34184d38 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184d08:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184d0c:	40d9      	lsrs	r1, r3
34184d0e:	e7a9      	b.n	34184c64 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184d10:	2000      	movs	r0, #0
34184d12:	4770      	bx	lr
34184d14:	4770      	bx	lr
34184d16:	4803      	ldr	r0, [pc, #12]	@ (34184d24 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184d18:	4770      	bx	lr
34184d1a:	4903      	ldr	r1, [pc, #12]	@ (34184d28 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184d1c:	e7a2      	b.n	34184c64 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184d1e:	bf00      	nop
34184d20:	56028000 	.word	0x56028000
34184d24:	00f42400 	.word	0x00f42400
34184d28:	003d0900 	.word	0x003d0900
34184d2c:	02dc6c00 	.word	0x02dc6c00
34184d30:	00bb8000 	.word	0x00bb8000
34184d34:	33800000 	.word	0x33800000
34184d38:	03d09000 	.word	0x03d09000

34184d3c <HAL_RCCEx_GetPLL2CLKFreq>:
34184d3c:	4a55      	ldr	r2, [pc, #340]	@ (34184e94 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184d3e:	6853      	ldr	r3, [r2, #4]
34184d40:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
34184d44:	d019      	beq.n	34184d7a <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
34184d46:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
34184d4a:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184d4e:	d02d      	beq.n	34184dac <HAL_RCCEx_GetPLL2CLKFreq+0x70>
34184d50:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34184d54:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184d58:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184d5c:	d02d      	beq.n	34184dba <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
34184d5e:	d837      	bhi.n	34184dd0 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
34184d60:	2b00      	cmp	r3, #0
34184d62:	f000 8085 	beq.w	34184e70 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
34184d66:	6850      	ldr	r0, [r2, #4]
34184d68:	f010 0004 	ands.w	r0, r0, #4
34184d6c:	d024      	beq.n	34184db8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184d6e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184d70:	059a      	lsls	r2, r3, #22
34184d72:	f140 808c 	bpl.w	34184e8e <HAL_RCCEx_GetPLL2CLKFreq+0x152>
34184d76:	4948      	ldr	r1, [pc, #288]	@ (34184e98 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184d78:	e02e      	b.n	34184dd8 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184d7a:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
34184d7e:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184d82:	d012      	beq.n	34184daa <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
34184d84:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
34184d88:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184d8c:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184d90:	d00d      	beq.n	34184dae <HAL_RCCEx_GetPLL2CLKFreq+0x72>
34184d92:	d818      	bhi.n	34184dc6 <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
34184d94:	2900      	cmp	r1, #0
34184d96:	d061      	beq.n	34184e5c <HAL_RCCEx_GetPLL2CLKFreq+0x120>
34184d98:	6850      	ldr	r0, [r2, #4]
34184d9a:	f010 0004 	ands.w	r0, r0, #4
34184d9e:	d00b      	beq.n	34184db8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184da0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184da2:	059b      	lsls	r3, r3, #22
34184da4:	d471      	bmi.n	34184e8a <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
34184da6:	483d      	ldr	r0, [pc, #244]	@ (34184e9c <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184da8:	4770      	bx	lr
34184daa:	4770      	bx	lr
34184dac:	4770      	bx	lr
34184dae:	6850      	ldr	r0, [r2, #4]
34184db0:	f010 0010 	ands.w	r0, r0, #16
34184db4:	d068      	beq.n	34184e88 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
34184db6:	483a      	ldr	r0, [pc, #232]	@ (34184ea0 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184db8:	4770      	bx	lr
34184dba:	6850      	ldr	r0, [r2, #4]
34184dbc:	f010 0010 	ands.w	r0, r0, #16
34184dc0:	d0fa      	beq.n	34184db8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184dc2:	4937      	ldr	r1, [pc, #220]	@ (34184ea0 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184dc4:	e008      	b.n	34184dd8 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184dc6:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184dca:	d15b      	bne.n	34184e84 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184dcc:	4835      	ldr	r0, [pc, #212]	@ (34184ea4 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184dce:	4770      	bx	lr
34184dd0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184dd4:	d156      	bne.n	34184e84 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184dd6:	4933      	ldr	r1, [pc, #204]	@ (34184ea4 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184dd8:	4b2e      	ldr	r3, [pc, #184]	@ (34184e94 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184dda:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184dde:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184de2:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184de6:	4660      	mov	r0, ip
34184de8:	d0e6      	beq.n	34184db8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184dea:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184dee:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
34184df2:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184df6:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184dfa:	ee07 0a10 	vmov	s14, r0
34184dfe:	ee07 2a90 	vmov	s15, r2
34184e02:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184e06:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34184ea8 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
34184e0a:	ee07 1a10 	vmov	s14, r1
34184e0e:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184e12:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184e16:	eee5 7a24 	vfma.f32	s15, s10, s9
34184e1a:	ee06 ca90 	vmov	s13, ip
34184e1e:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
34184e22:	ee67 7a27 	vmul.f32	s15, s14, s15
34184e26:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184e2a:	ee06 2a10 	vmov	s12, r2
34184e2e:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184e32:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
34184e36:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184e3a:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184e3e:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184e42:	ee06 3a10 	vmov	s12, r3
34184e46:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184e4a:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184e4e:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184e52:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184e56:	ee17 0a90 	vmov	r0, s15
34184e5a:	4770      	bx	lr
34184e5c:	6850      	ldr	r0, [r2, #4]
34184e5e:	f010 0008 	ands.w	r0, r0, #8
34184e62:	d0a9      	beq.n	34184db8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184e64:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184e66:	4811      	ldr	r0, [pc, #68]	@ (34184eac <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184e68:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184e6c:	40d8      	lsrs	r0, r3
34184e6e:	4770      	bx	lr
34184e70:	6850      	ldr	r0, [r2, #4]
34184e72:	f010 0008 	ands.w	r0, r0, #8
34184e76:	d09f      	beq.n	34184db8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184e78:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184e7a:	490c      	ldr	r1, [pc, #48]	@ (34184eac <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184e7c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184e80:	40d9      	lsrs	r1, r3
34184e82:	e7a9      	b.n	34184dd8 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184e84:	2000      	movs	r0, #0
34184e86:	4770      	bx	lr
34184e88:	4770      	bx	lr
34184e8a:	4803      	ldr	r0, [pc, #12]	@ (34184e98 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184e8c:	4770      	bx	lr
34184e8e:	4903      	ldr	r1, [pc, #12]	@ (34184e9c <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184e90:	e7a2      	b.n	34184dd8 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184e92:	bf00      	nop
34184e94:	56028000 	.word	0x56028000
34184e98:	00f42400 	.word	0x00f42400
34184e9c:	003d0900 	.word	0x003d0900
34184ea0:	02dc6c00 	.word	0x02dc6c00
34184ea4:	00bb8000 	.word	0x00bb8000
34184ea8:	33800000 	.word	0x33800000
34184eac:	03d09000 	.word	0x03d09000

34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>:
34184eb0:	4a55      	ldr	r2, [pc, #340]	@ (34185008 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34184eb2:	6853      	ldr	r3, [r2, #4]
34184eb4:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
34184eb8:	d019      	beq.n	34184eee <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
34184eba:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
34184ebe:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184ec2:	d02d      	beq.n	34184f20 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
34184ec4:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34184ec8:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184ecc:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184ed0:	d02d      	beq.n	34184f2e <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
34184ed2:	d837      	bhi.n	34184f44 <HAL_RCCEx_GetPLL3CLKFreq+0x94>
34184ed4:	2b00      	cmp	r3, #0
34184ed6:	f000 8085 	beq.w	34184fe4 <HAL_RCCEx_GetPLL3CLKFreq+0x134>
34184eda:	6850      	ldr	r0, [r2, #4]
34184edc:	f010 0004 	ands.w	r0, r0, #4
34184ee0:	d024      	beq.n	34184f2c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184ee2:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184ee4:	059a      	lsls	r2, r3, #22
34184ee6:	f140 808c 	bpl.w	34185002 <HAL_RCCEx_GetPLL3CLKFreq+0x152>
34184eea:	4948      	ldr	r1, [pc, #288]	@ (3418500c <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34184eec:	e02e      	b.n	34184f4c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34184eee:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
34184ef2:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184ef6:	d012      	beq.n	34184f1e <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
34184ef8:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
34184efc:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184f00:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184f04:	d00d      	beq.n	34184f22 <HAL_RCCEx_GetPLL3CLKFreq+0x72>
34184f06:	d818      	bhi.n	34184f3a <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
34184f08:	2900      	cmp	r1, #0
34184f0a:	d061      	beq.n	34184fd0 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
34184f0c:	6850      	ldr	r0, [r2, #4]
34184f0e:	f010 0004 	ands.w	r0, r0, #4
34184f12:	d00b      	beq.n	34184f2c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184f14:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184f16:	059b      	lsls	r3, r3, #22
34184f18:	d471      	bmi.n	34184ffe <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
34184f1a:	483d      	ldr	r0, [pc, #244]	@ (34185010 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34184f1c:	4770      	bx	lr
34184f1e:	4770      	bx	lr
34184f20:	4770      	bx	lr
34184f22:	6850      	ldr	r0, [r2, #4]
34184f24:	f010 0010 	ands.w	r0, r0, #16
34184f28:	d068      	beq.n	34184ffc <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
34184f2a:	483a      	ldr	r0, [pc, #232]	@ (34185014 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34184f2c:	4770      	bx	lr
34184f2e:	6850      	ldr	r0, [r2, #4]
34184f30:	f010 0010 	ands.w	r0, r0, #16
34184f34:	d0fa      	beq.n	34184f2c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184f36:	4937      	ldr	r1, [pc, #220]	@ (34185014 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34184f38:	e008      	b.n	34184f4c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34184f3a:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184f3e:	d15b      	bne.n	34184ff8 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34184f40:	4835      	ldr	r0, [pc, #212]	@ (34185018 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
34184f42:	4770      	bx	lr
34184f44:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184f48:	d156      	bne.n	34184ff8 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34184f4a:	4933      	ldr	r1, [pc, #204]	@ (34185018 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
34184f4c:	4b2e      	ldr	r3, [pc, #184]	@ (34185008 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34184f4e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34184f52:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184f56:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184f5a:	4660      	mov	r0, ip
34184f5c:	d0e6      	beq.n	34184f2c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184f5e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34184f62:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
34184f66:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184f6a:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184f6e:	ee07 0a10 	vmov	s14, r0
34184f72:	ee07 2a90 	vmov	s15, r2
34184f76:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184f7a:	eddf 4a28 	vldr	s9, [pc, #160]	@ 3418501c <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
34184f7e:	ee07 1a10 	vmov	s14, r1
34184f82:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184f86:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184f8a:	eee5 7a24 	vfma.f32	s15, s10, s9
34184f8e:	ee06 ca90 	vmov	s13, ip
34184f92:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
34184f96:	ee67 7a27 	vmul.f32	s15, s14, s15
34184f9a:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184f9e:	ee06 2a10 	vmov	s12, r2
34184fa2:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184fa6:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
34184faa:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184fae:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184fb2:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184fb6:	ee06 3a10 	vmov	s12, r3
34184fba:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184fbe:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184fc2:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184fc6:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184fca:	ee17 0a90 	vmov	r0, s15
34184fce:	4770      	bx	lr
34184fd0:	6850      	ldr	r0, [r2, #4]
34184fd2:	f010 0008 	ands.w	r0, r0, #8
34184fd6:	d0a9      	beq.n	34184f2c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184fd8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184fda:	4811      	ldr	r0, [pc, #68]	@ (34185020 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34184fdc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184fe0:	40d8      	lsrs	r0, r3
34184fe2:	4770      	bx	lr
34184fe4:	6850      	ldr	r0, [r2, #4]
34184fe6:	f010 0008 	ands.w	r0, r0, #8
34184fea:	d09f      	beq.n	34184f2c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34184fec:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184fee:	490c      	ldr	r1, [pc, #48]	@ (34185020 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34184ff0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184ff4:	40d9      	lsrs	r1, r3
34184ff6:	e7a9      	b.n	34184f4c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34184ff8:	2000      	movs	r0, #0
34184ffa:	4770      	bx	lr
34184ffc:	4770      	bx	lr
34184ffe:	4803      	ldr	r0, [pc, #12]	@ (3418500c <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185000:	4770      	bx	lr
34185002:	4903      	ldr	r1, [pc, #12]	@ (34185010 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34185004:	e7a2      	b.n	34184f4c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185006:	bf00      	nop
34185008:	56028000 	.word	0x56028000
3418500c:	00f42400 	.word	0x00f42400
34185010:	003d0900 	.word	0x003d0900
34185014:	02dc6c00 	.word	0x02dc6c00
34185018:	00bb8000 	.word	0x00bb8000
3418501c:	33800000 	.word	0x33800000
34185020:	03d09000 	.word	0x03d09000

34185024 <HAL_RCCEx_GetPLL4CLKFreq>:
34185024:	4a55      	ldr	r2, [pc, #340]	@ (3418517c <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
34185026:	6853      	ldr	r3, [r2, #4]
34185028:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
3418502c:	d019      	beq.n	34185062 <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
3418502e:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
34185032:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34185036:	d02d      	beq.n	34185094 <HAL_RCCEx_GetPLL4CLKFreq+0x70>
34185038:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
3418503c:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185040:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185044:	d02d      	beq.n	341850a2 <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
34185046:	d837      	bhi.n	341850b8 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
34185048:	2b00      	cmp	r3, #0
3418504a:	f000 8085 	beq.w	34185158 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
3418504e:	6850      	ldr	r0, [r2, #4]
34185050:	f010 0004 	ands.w	r0, r0, #4
34185054:	d024      	beq.n	341850a0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185056:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185058:	059a      	lsls	r2, r3, #22
3418505a:	f140 808c 	bpl.w	34185176 <HAL_RCCEx_GetPLL4CLKFreq+0x152>
3418505e:	4948      	ldr	r1, [pc, #288]	@ (34185180 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185060:	e02e      	b.n	341850c0 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185062:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
34185066:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
3418506a:	d012      	beq.n	34185092 <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
3418506c:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
34185070:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185074:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185078:	d00d      	beq.n	34185096 <HAL_RCCEx_GetPLL4CLKFreq+0x72>
3418507a:	d818      	bhi.n	341850ae <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
3418507c:	2900      	cmp	r1, #0
3418507e:	d061      	beq.n	34185144 <HAL_RCCEx_GetPLL4CLKFreq+0x120>
34185080:	6850      	ldr	r0, [r2, #4]
34185082:	f010 0004 	ands.w	r0, r0, #4
34185086:	d00b      	beq.n	341850a0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185088:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418508a:	059b      	lsls	r3, r3, #22
3418508c:	d471      	bmi.n	34185172 <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
3418508e:	483d      	ldr	r0, [pc, #244]	@ (34185184 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185090:	4770      	bx	lr
34185092:	4770      	bx	lr
34185094:	4770      	bx	lr
34185096:	6850      	ldr	r0, [r2, #4]
34185098:	f010 0010 	ands.w	r0, r0, #16
3418509c:	d068      	beq.n	34185170 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
3418509e:	483a      	ldr	r0, [pc, #232]	@ (34185188 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
341850a0:	4770      	bx	lr
341850a2:	6850      	ldr	r0, [r2, #4]
341850a4:	f010 0010 	ands.w	r0, r0, #16
341850a8:	d0fa      	beq.n	341850a0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341850aa:	4937      	ldr	r1, [pc, #220]	@ (34185188 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
341850ac:	e008      	b.n	341850c0 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341850ae:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341850b2:	d15b      	bne.n	3418516c <HAL_RCCEx_GetPLL4CLKFreq+0x148>
341850b4:	4835      	ldr	r0, [pc, #212]	@ (3418518c <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
341850b6:	4770      	bx	lr
341850b8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341850bc:	d156      	bne.n	3418516c <HAL_RCCEx_GetPLL4CLKFreq+0x148>
341850be:	4933      	ldr	r1, [pc, #204]	@ (3418518c <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
341850c0:	4b2e      	ldr	r3, [pc, #184]	@ (3418517c <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
341850c2:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
341850c6:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341850ca:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341850ce:	4660      	mov	r0, ip
341850d0:	d0e6      	beq.n	341850a0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341850d2:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
341850d6:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
341850da:	f3c2 220b 	ubfx	r2, r2, #8, #12
341850de:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341850e2:	ee07 0a10 	vmov	s14, r0
341850e6:	ee07 2a90 	vmov	s15, r2
341850ea:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341850ee:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185190 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
341850f2:	ee07 1a10 	vmov	s14, r1
341850f6:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341850fa:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341850fe:	eee5 7a24 	vfma.f32	s15, s10, s9
34185102:	ee06 ca90 	vmov	s13, ip
34185106:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
3418510a:	ee67 7a27 	vmul.f32	s15, s14, s15
3418510e:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185112:	ee06 2a10 	vmov	s12, r2
34185116:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418511a:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
3418511e:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185122:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185126:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418512a:	ee06 3a10 	vmov	s12, r3
3418512e:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185132:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185136:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418513a:	eefc 7ae7 	vcvt.u32.f32	s15, s15
3418513e:	ee17 0a90 	vmov	r0, s15
34185142:	4770      	bx	lr
34185144:	6850      	ldr	r0, [r2, #4]
34185146:	f010 0008 	ands.w	r0, r0, #8
3418514a:	d0a9      	beq.n	341850a0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
3418514c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418514e:	4811      	ldr	r0, [pc, #68]	@ (34185194 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185150:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185154:	40d8      	lsrs	r0, r3
34185156:	4770      	bx	lr
34185158:	6850      	ldr	r0, [r2, #4]
3418515a:	f010 0008 	ands.w	r0, r0, #8
3418515e:	d09f      	beq.n	341850a0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185160:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185162:	490c      	ldr	r1, [pc, #48]	@ (34185194 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185164:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185168:	40d9      	lsrs	r1, r3
3418516a:	e7a9      	b.n	341850c0 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
3418516c:	2000      	movs	r0, #0
3418516e:	4770      	bx	lr
34185170:	4770      	bx	lr
34185172:	4803      	ldr	r0, [pc, #12]	@ (34185180 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185174:	4770      	bx	lr
34185176:	4903      	ldr	r1, [pc, #12]	@ (34185184 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185178:	e7a2      	b.n	341850c0 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
3418517a:	bf00      	nop
3418517c:	56028000 	.word	0x56028000
34185180:	00f42400 	.word	0x00f42400
34185184:	003d0900 	.word	0x003d0900
34185188:	02dc6c00 	.word	0x02dc6c00
3418518c:	00bb8000 	.word	0x00bb8000
34185190:	33800000 	.word	0x33800000
34185194:	03d09000 	.word	0x03d09000

34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>:
34185198:	4b43      	ldr	r3, [pc, #268]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418519a:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
3418519e:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341851a2:	d00d      	beq.n	341851c0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
341851a4:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
341851a8:	b510      	push	{r4, lr}
341851aa:	f003 0307 	and.w	r3, r3, #7
341851ae:	3b01      	subs	r3, #1
341851b0:	2b06      	cmp	r3, #6
341851b2:	d86c      	bhi.n	3418528e <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
341851b4:	e8df f003 	tbb	[pc, r3]
341851b8:	291e1710 	.word	0x291e1710
341851bc:	3f34      	.short	0x3f34
341851be:	05          	.byte	0x05
341851bf:	00          	.byte	0x00
341851c0:	4770      	bx	lr
341851c2:	4b39      	ldr	r3, [pc, #228]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341851c4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341851c8:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
341851cc:	d00a      	beq.n	341851e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341851ce:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
341851d2:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
341851d6:	e038      	b.n	3418524a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
341851d8:	4b33      	ldr	r3, [pc, #204]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341851da:	6858      	ldr	r0, [r3, #4]
341851dc:	f010 0004 	ands.w	r0, r0, #4
341851e0:	d000      	beq.n	341851e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341851e2:	4832      	ldr	r0, [pc, #200]	@ (341852ac <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
341851e4:	bd10      	pop	{r4, pc}
341851e6:	4b30      	ldr	r3, [pc, #192]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341851e8:	6858      	ldr	r0, [r3, #4]
341851ea:	f010 0010 	ands.w	r0, r0, #16
341851ee:	d0f9      	beq.n	341851e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
341851f0:	482f      	ldr	r0, [pc, #188]	@ (341852b0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
341851f2:	bd10      	pop	{r4, pc}
341851f4:	4b2c      	ldr	r3, [pc, #176]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341851f6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341851fa:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
341851fe:	d0f1      	beq.n	341851e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185200:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
34185204:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
34185208:	e01f      	b.n	3418524a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
3418520a:	4b27      	ldr	r3, [pc, #156]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418520c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185210:	f010 0010 	ands.w	r0, r0, #16
34185214:	d0e6      	beq.n	341851e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185216:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
3418521a:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
3418521e:	e014      	b.n	3418524a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185220:	4b21      	ldr	r3, [pc, #132]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185222:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185226:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
3418522a:	d0db      	beq.n	341851e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418522c:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185230:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34185234:	e009      	b.n	3418524a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185236:	4b1c      	ldr	r3, [pc, #112]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185238:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418523c:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185240:	d0d0      	beq.n	341851e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185242:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185246:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
3418524a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418524e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185252:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185256:	f100 0401 	add.w	r4, r0, #1
3418525a:	d00e      	beq.n	3418527a <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
3418525c:	d805      	bhi.n	3418526a <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
3418525e:	b18b      	cbz	r3, 34185284 <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
34185260:	f7ff fd6c 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185264:	fbb0 f0f4 	udiv	r0, r0, r4
34185268:	bd10      	pop	{r4, pc}
3418526a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418526e:	d113      	bne.n	34185298 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
34185270:	f7ff fed8 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34185274:	fbb0 f0f4 	udiv	r0, r0, r4
34185278:	bd10      	pop	{r4, pc}
3418527a:	f7ff fe19 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
3418527e:	fbb0 f0f4 	udiv	r0, r0, r4
34185282:	bd10      	pop	{r4, pc}
34185284:	f7ff fca0 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34185288:	fbb0 f0f4 	udiv	r0, r0, r4
3418528c:	bd10      	pop	{r4, pc}
3418528e:	4a06      	ldr	r2, [pc, #24]	@ (341852a8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185290:	6853      	ldr	r3, [r2, #4]
34185292:	f013 0308 	ands.w	r3, r3, #8
34185296:	d101      	bne.n	3418529c <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
34185298:	2000      	movs	r0, #0
3418529a:	bd10      	pop	{r4, pc}
3418529c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418529e:	4805      	ldr	r0, [pc, #20]	@ (341852b4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
341852a0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341852a4:	40d8      	lsrs	r0, r3
341852a6:	bd10      	pop	{r4, pc}
341852a8:	56028000 	.word	0x56028000
341852ac:	003d0900 	.word	0x003d0900
341852b0:	02dc6c00 	.word	0x02dc6c00
341852b4:	03d09000 	.word	0x03d09000

341852b8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
341852b8:	4b35      	ldr	r3, [pc, #212]	@ (34185390 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341852ba:	b510      	push	{r4, lr}
341852bc:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
341852c0:	f003 0307 	and.w	r3, r3, #7
341852c4:	2b06      	cmp	r3, #6
341852c6:	d860      	bhi.n	3418538a <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
341852c8:	e8df f003 	tbb	[pc, r3]
341852cc:	30161206 	.word	0x30161206
341852d0:	423b      	.short	0x423b
341852d2:	04          	.byte	0x04
341852d3:	00          	.byte	0x00
341852d4:	482f      	ldr	r0, [pc, #188]	@ (34185394 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
341852d6:	bd10      	pop	{r4, pc}
341852d8:	f7fd fbf0 	bl	34182abc <HAL_RCC_GetSysClockFreq>
341852dc:	4b2c      	ldr	r3, [pc, #176]	@ (34185390 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341852de:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341852e0:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341852e2:	f3c2 5202 	ubfx	r2, r2, #20, #3
341852e6:	f003 0307 	and.w	r3, r3, #7
341852ea:	40d0      	lsrs	r0, r2
341852ec:	40d8      	lsrs	r0, r3
341852ee:	bd10      	pop	{r4, pc}
341852f0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341852f4:	f7ff bf50 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
341852f8:	4b25      	ldr	r3, [pc, #148]	@ (34185390 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341852fa:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341852fe:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185302:	d0e8      	beq.n	341852d6 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185304:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185308:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
3418530c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185310:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185314:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185318:	f100 0401 	add.w	r4, r0, #1
3418531c:	d030      	beq.n	34185380 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
3418531e:	d827      	bhi.n	34185370 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
34185320:	b30b      	cbz	r3, 34185366 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
34185322:	f7ff fd0b 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185326:	fbb0 f0f4 	udiv	r0, r0, r4
3418532a:	bd10      	pop	{r4, pc}
3418532c:	4b18      	ldr	r3, [pc, #96]	@ (34185390 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
3418532e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185332:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185336:	d0ce      	beq.n	341852d6 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185338:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
3418533c:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185340:	e7e4      	b.n	3418530c <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
34185342:	4b13      	ldr	r3, [pc, #76]	@ (34185390 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185344:	6858      	ldr	r0, [r3, #4]
34185346:	f010 0004 	ands.w	r0, r0, #4
3418534a:	d0c4      	beq.n	341852d6 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
3418534c:	4812      	ldr	r0, [pc, #72]	@ (34185398 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
3418534e:	bd10      	pop	{r4, pc}
34185350:	4b0f      	ldr	r3, [pc, #60]	@ (34185390 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185352:	6858      	ldr	r0, [r3, #4]
34185354:	f010 0008 	ands.w	r0, r0, #8
34185358:	d0bd      	beq.n	341852d6 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
3418535a:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418535c:	480f      	ldr	r0, [pc, #60]	@ (3418539c <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
3418535e:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185362:	40d8      	lsrs	r0, r3
34185364:	bd10      	pop	{r4, pc}
34185366:	f7ff fc2f 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
3418536a:	fbb0 f0f4 	udiv	r0, r0, r4
3418536e:	bd10      	pop	{r4, pc}
34185370:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185374:	d109      	bne.n	3418538a <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185376:	f7ff fe55 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
3418537a:	fbb0 f0f4 	udiv	r0, r0, r4
3418537e:	bd10      	pop	{r4, pc}
34185380:	f7ff fd96 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34185384:	fbb0 f0f4 	udiv	r0, r0, r4
34185388:	bd10      	pop	{r4, pc}
3418538a:	2000      	movs	r0, #0
3418538c:	bd10      	pop	{r4, pc}
3418538e:	bf00      	nop
34185390:	56028000 	.word	0x56028000
34185394:	00bb8000 	.word	0x00bb8000
34185398:	003d0900 	.word	0x003d0900
3418539c:	03d09000 	.word	0x03d09000

341853a0 <RCCEx_GetXSPICLKFreq>:
341853a0:	2303      	movs	r3, #3
341853a2:	4a3e      	ldr	r2, [pc, #248]	@ (3418549c <RCCEx_GetXSPICLKFreq+0xfc>)
341853a4:	b510      	push	{r4, lr}
341853a6:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
341853aa:	f3c0 2204 	ubfx	r2, r0, #8, #5
341853ae:	4093      	lsls	r3, r2
341853b0:	4023      	ands	r3, r4
341853b2:	493b      	ldr	r1, [pc, #236]	@ (341854a0 <RCCEx_GetXSPICLKFreq+0x100>)
341853b4:	40d3      	lsrs	r3, r2
341853b6:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341853ba:	4288      	cmp	r0, r1
341853bc:	d02b      	beq.n	34185416 <RCCEx_GetXSPICLKFreq+0x76>
341853be:	d815      	bhi.n	341853ec <RCCEx_GetXSPICLKFreq+0x4c>
341853c0:	4b38      	ldr	r3, [pc, #224]	@ (341854a4 <RCCEx_GetXSPICLKFreq+0x104>)
341853c2:	4298      	cmp	r0, r3
341853c4:	d039      	beq.n	3418543a <RCCEx_GetXSPICLKFreq+0x9a>
341853c6:	d831      	bhi.n	3418542c <RCCEx_GetXSPICLKFreq+0x8c>
341853c8:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341853cc:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341853d0:	429a      	cmp	r2, r3
341853d2:	d003      	beq.n	341853dc <RCCEx_GetXSPICLKFreq+0x3c>
341853d4:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
341853d8:	4298      	cmp	r0, r3
341853da:	d112      	bne.n	34185402 <RCCEx_GetXSPICLKFreq+0x62>
341853dc:	f7fd fb6e 	bl	34182abc <HAL_RCC_GetSysClockFreq>
341853e0:	4b2e      	ldr	r3, [pc, #184]	@ (3418549c <RCCEx_GetXSPICLKFreq+0xfc>)
341853e2:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341853e4:	f3c3 5302 	ubfx	r3, r3, #20, #3
341853e8:	40d8      	lsrs	r0, r3
341853ea:	bd10      	pop	{r4, pc}
341853ec:	4b2e      	ldr	r3, [pc, #184]	@ (341854a8 <RCCEx_GetXSPICLKFreq+0x108>)
341853ee:	4298      	cmp	r0, r3
341853f0:	d027      	beq.n	34185442 <RCCEx_GetXSPICLKFreq+0xa2>
341853f2:	d908      	bls.n	34185406 <RCCEx_GetXSPICLKFreq+0x66>
341853f4:	4b2d      	ldr	r3, [pc, #180]	@ (341854ac <RCCEx_GetXSPICLKFreq+0x10c>)
341853f6:	4298      	cmp	r0, r3
341853f8:	d023      	beq.n	34185442 <RCCEx_GetXSPICLKFreq+0xa2>
341853fa:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341853fe:	4298      	cmp	r0, r3
34185400:	d01f      	beq.n	34185442 <RCCEx_GetXSPICLKFreq+0xa2>
34185402:	2000      	movs	r0, #0
34185404:	bd10      	pop	{r4, pc}
34185406:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
3418540a:	4298      	cmp	r0, r3
3418540c:	d003      	beq.n	34185416 <RCCEx_GetXSPICLKFreq+0x76>
3418540e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185412:	4298      	cmp	r0, r3
34185414:	d1f5      	bne.n	34185402 <RCCEx_GetXSPICLKFreq+0x62>
34185416:	4b21      	ldr	r3, [pc, #132]	@ (3418549c <RCCEx_GetXSPICLKFreq+0xfc>)
34185418:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418541c:	f010 0004 	ands.w	r0, r0, #4
34185420:	d0e3      	beq.n	341853ea <RCCEx_GetXSPICLKFreq+0x4a>
34185422:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
34185426:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
3418542a:	e014      	b.n	34185456 <RCCEx_GetXSPICLKFreq+0xb6>
3418542c:	4b20      	ldr	r3, [pc, #128]	@ (341854b0 <RCCEx_GetXSPICLKFreq+0x110>)
3418542e:	4298      	cmp	r0, r3
34185430:	d003      	beq.n	3418543a <RCCEx_GetXSPICLKFreq+0x9a>
34185432:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185436:	4298      	cmp	r0, r3
34185438:	d1e3      	bne.n	34185402 <RCCEx_GetXSPICLKFreq+0x62>
3418543a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418543e:	f7ff beab 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185442:	4b16      	ldr	r3, [pc, #88]	@ (3418549c <RCCEx_GetXSPICLKFreq+0xfc>)
34185444:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185448:	f010 0008 	ands.w	r0, r0, #8
3418544c:	d0cd      	beq.n	341853ea <RCCEx_GetXSPICLKFreq+0x4a>
3418544e:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34185452:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34185456:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418545a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418545e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185462:	f100 0401 	add.w	r4, r0, #1
34185466:	d013      	beq.n	34185490 <RCCEx_GetXSPICLKFreq+0xf0>
34185468:	d805      	bhi.n	34185476 <RCCEx_GetXSPICLKFreq+0xd6>
3418546a:	b163      	cbz	r3, 34185486 <RCCEx_GetXSPICLKFreq+0xe6>
3418546c:	f7ff fc66 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185470:	fbb0 f0f4 	udiv	r0, r0, r4
34185474:	bd10      	pop	{r4, pc}
34185476:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418547a:	d1c2      	bne.n	34185402 <RCCEx_GetXSPICLKFreq+0x62>
3418547c:	f7ff fdd2 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34185480:	fbb0 f0f4 	udiv	r0, r0, r4
34185484:	bd10      	pop	{r4, pc}
34185486:	f7ff fb9f 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
3418548a:	fbb0 f0f4 	udiv	r0, r0, r4
3418548e:	bd10      	pop	{r4, pc}
34185490:	f7ff fd0e 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34185494:	fbb0 f0f4 	udiv	r0, r0, r4
34185498:	bd10      	pop	{r4, pc}
3418549a:	bf00      	nop
3418549c:	56028000 	.word	0x56028000
341854a0:	03020014 	.word	0x03020014
341854a4:	03010014 	.word	0x03010014
341854a8:	03030014 	.word	0x03030014
341854ac:	03030414 	.word	0x03030414
341854b0:	03010414 	.word	0x03010414

341854b4 <RCCEx_GetOTGPHYCLKFreq>:
341854b4:	2303      	movs	r3, #3
341854b6:	4a36      	ldr	r2, [pc, #216]	@ (34185590 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
341854b8:	b510      	push	{r4, lr}
341854ba:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
341854be:	f3c0 2204 	ubfx	r2, r0, #8, #5
341854c2:	4093      	lsls	r3, r2
341854c4:	4023      	ands	r3, r4
341854c6:	4933      	ldr	r1, [pc, #204]	@ (34185594 <RCCEx_GetOTGPHYCLKFreq+0xe0>)
341854c8:	40d3      	lsrs	r3, r2
341854ca:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341854ce:	4288      	cmp	r0, r1
341854d0:	d020      	beq.n	34185514 <RCCEx_GetOTGPHYCLKFreq+0x60>
341854d2:	d812      	bhi.n	341854fa <RCCEx_GetOTGPHYCLKFreq+0x46>
341854d4:	4b30      	ldr	r3, [pc, #192]	@ (34185598 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
341854d6:	4298      	cmp	r0, r3
341854d8:	d043      	beq.n	34185562 <RCCEx_GetOTGPHYCLKFreq+0xae>
341854da:	d83f      	bhi.n	3418555c <RCCEx_GetOTGPHYCLKFreq+0xa8>
341854dc:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341854e0:	4298      	cmp	r0, r3
341854e2:	d003      	beq.n	341854ec <RCCEx_GetOTGPHYCLKFreq+0x38>
341854e4:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
341854e8:	4298      	cmp	r0, r3
341854ea:	d111      	bne.n	34185510 <RCCEx_GetOTGPHYCLKFreq+0x5c>
341854ec:	4b28      	ldr	r3, [pc, #160]	@ (34185590 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
341854ee:	6858      	ldr	r0, [r3, #4]
341854f0:	f010 0010 	ands.w	r0, r0, #16
341854f4:	d000      	beq.n	341854f8 <RCCEx_GetOTGPHYCLKFreq+0x44>
341854f6:	4829      	ldr	r0, [pc, #164]	@ (3418559c <RCCEx_GetOTGPHYCLKFreq+0xe8>)
341854f8:	bd10      	pop	{r4, pc}
341854fa:	4b29      	ldr	r3, [pc, #164]	@ (341855a0 <RCCEx_GetOTGPHYCLKFreq+0xec>)
341854fc:	4298      	cmp	r0, r3
341854fe:	d023      	beq.n	34185548 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185500:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185504:	4298      	cmp	r0, r3
34185506:	d01f      	beq.n	34185548 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185508:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418550c:	4298      	cmp	r0, r3
3418550e:	d001      	beq.n	34185514 <RCCEx_GetOTGPHYCLKFreq+0x60>
34185510:	2000      	movs	r0, #0
34185512:	bd10      	pop	{r4, pc}
34185514:	4b1e      	ldr	r3, [pc, #120]	@ (34185590 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185516:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418551a:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
3418551e:	d0eb      	beq.n	341854f8 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185520:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185524:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185528:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418552c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185530:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185534:	f100 0401 	add.w	r4, r0, #1
34185538:	d024      	beq.n	34185584 <RCCEx_GetOTGPHYCLKFreq+0xd0>
3418553a:	d81b      	bhi.n	34185574 <RCCEx_GetOTGPHYCLKFreq+0xc0>
3418553c:	b1ab      	cbz	r3, 3418556a <RCCEx_GetOTGPHYCLKFreq+0xb6>
3418553e:	f7ff fbfd 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185542:	fbb0 f0f4 	udiv	r0, r0, r4
34185546:	bd10      	pop	{r4, pc}
34185548:	4b11      	ldr	r3, [pc, #68]	@ (34185590 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
3418554a:	6858      	ldr	r0, [r3, #4]
3418554c:	f010 0010 	ands.w	r0, r0, #16
34185550:	d0d2      	beq.n	341854f8 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185552:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
34185554:	065b      	lsls	r3, r3, #25
34185556:	d4ce      	bmi.n	341854f6 <RCCEx_GetOTGPHYCLKFreq+0x42>
34185558:	4812      	ldr	r0, [pc, #72]	@ (341855a4 <RCCEx_GetOTGPHYCLKFreq+0xf0>)
3418555a:	bd10      	pop	{r4, pc}
3418555c:	4b12      	ldr	r3, [pc, #72]	@ (341855a8 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
3418555e:	4298      	cmp	r0, r3
34185560:	d1d6      	bne.n	34185510 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185562:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185566:	f7ff be17 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418556a:	f7ff fb2d 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
3418556e:	fbb0 f0f4 	udiv	r0, r0, r4
34185572:	bd10      	pop	{r4, pc}
34185574:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185578:	d1ca      	bne.n	34185510 <RCCEx_GetOTGPHYCLKFreq+0x5c>
3418557a:	f7ff fd53 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
3418557e:	fbb0 f0f4 	udiv	r0, r0, r4
34185582:	bd10      	pop	{r4, pc}
34185584:	f7ff fc94 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34185588:	fbb0 f0f4 	udiv	r0, r0, r4
3418558c:	bd10      	pop	{r4, pc}
3418558e:	bf00      	nop
34185590:	56028000 	.word	0x56028000
34185594:	03020c14 	.word	0x03020c14
34185598:	03010c14 	.word	0x03010c14
3418559c:	016e3600 	.word	0x016e3600
341855a0:	03030c14 	.word	0x03030c14
341855a4:	02dc6c00 	.word	0x02dc6c00
341855a8:	03011414 	.word	0x03011414

341855ac <RCCEx_GetUSARTCLKFreq>:
341855ac:	2307      	movs	r3, #7
341855ae:	4a86      	ldr	r2, [pc, #536]	@ (341857c8 <RCCEx_GetUSARTCLKFreq+0x21c>)
341855b0:	b510      	push	{r4, lr}
341855b2:	b2c4      	uxtb	r4, r0
341855b4:	58a4      	ldr	r4, [r4, r2]
341855b6:	f3c0 2204 	ubfx	r2, r0, #8, #5
341855ba:	4093      	lsls	r3, r2
341855bc:	4023      	ands	r3, r4
341855be:	4983      	ldr	r1, [pc, #524]	@ (341857cc <RCCEx_GetUSARTCLKFreq+0x220>)
341855c0:	40d3      	lsrs	r3, r2
341855c2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341855c6:	4288      	cmp	r0, r1
341855c8:	d063      	beq.n	34185692 <RCCEx_GetUSARTCLKFreq+0xe6>
341855ca:	d91a      	bls.n	34185602 <RCCEx_GetUSARTCLKFreq+0x56>
341855cc:	4b80      	ldr	r3, [pc, #512]	@ (341857d0 <RCCEx_GetUSARTCLKFreq+0x224>)
341855ce:	4298      	cmp	r0, r3
341855d0:	f000 8094 	beq.w	341856fc <RCCEx_GetUSARTCLKFreq+0x150>
341855d4:	d834      	bhi.n	34185640 <RCCEx_GetUSARTCLKFreq+0x94>
341855d6:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341855da:	4298      	cmp	r0, r3
341855dc:	d06e      	beq.n	341856bc <RCCEx_GetUSARTCLKFreq+0x110>
341855de:	d863      	bhi.n	341856a8 <RCCEx_GetUSARTCLKFreq+0xfc>
341855e0:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
341855e4:	3bfc      	subs	r3, #252	@ 0xfc
341855e6:	4298      	cmp	r0, r3
341855e8:	f000 80a4 	beq.w	34185734 <RCCEx_GetUSARTCLKFreq+0x188>
341855ec:	f200 809a 	bhi.w	34185724 <RCCEx_GetUSARTCLKFreq+0x178>
341855f0:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
341855f4:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341855f8:	4298      	cmp	r0, r3
341855fa:	f000 809b 	beq.w	34185734 <RCCEx_GetUSARTCLKFreq+0x188>
341855fe:	2000      	movs	r0, #0
34185600:	bd10      	pop	{r4, pc}
34185602:	4b74      	ldr	r3, [pc, #464]	@ (341857d4 <RCCEx_GetUSARTCLKFreq+0x228>)
34185604:	4298      	cmp	r0, r3
34185606:	f000 8081 	beq.w	3418570c <RCCEx_GetUSARTCLKFreq+0x160>
3418560a:	d833      	bhi.n	34185674 <RCCEx_GetUSARTCLKFreq+0xc8>
3418560c:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185610:	4298      	cmp	r0, r3
34185612:	d07b      	beq.n	3418570c <RCCEx_GetUSARTCLKFreq+0x160>
34185614:	f200 80a9 	bhi.w	3418576a <RCCEx_GetUSARTCLKFreq+0x1be>
34185618:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418561c:	4298      	cmp	r0, r3
3418561e:	d075      	beq.n	3418570c <RCCEx_GetUSARTCLKFreq+0x160>
34185620:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185624:	4298      	cmp	r0, r3
34185626:	d1ea      	bne.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
34185628:	f7fd fa48 	bl	34182abc <HAL_RCC_GetSysClockFreq>
3418562c:	4b6a      	ldr	r3, [pc, #424]	@ (341857d8 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418562e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185630:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185632:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185636:	f003 0307 	and.w	r3, r3, #7
3418563a:	40d0      	lsrs	r0, r2
3418563c:	40d8      	lsrs	r0, r3
3418563e:	bd10      	pop	{r4, pc}
34185640:	4b66      	ldr	r3, [pc, #408]	@ (341857dc <RCCEx_GetUSARTCLKFreq+0x230>)
34185642:	4298      	cmp	r0, r3
34185644:	d00b      	beq.n	3418565e <RCCEx_GetUSARTCLKFreq+0xb2>
34185646:	d94e      	bls.n	341856e6 <RCCEx_GetUSARTCLKFreq+0x13a>
34185648:	4b65      	ldr	r3, [pc, #404]	@ (341857e0 <RCCEx_GetUSARTCLKFreq+0x234>)
3418564a:	4298      	cmp	r0, r3
3418564c:	d007      	beq.n	3418565e <RCCEx_GetUSARTCLKFreq+0xb2>
3418564e:	f200 80ac 	bhi.w	341857aa <RCCEx_GetUSARTCLKFreq+0x1fe>
34185652:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185656:	f020 0004 	bic.w	r0, r0, #4
3418565a:	4298      	cmp	r0, r3
3418565c:	d1cf      	bne.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
3418565e:	4b5e      	ldr	r3, [pc, #376]	@ (341857d8 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185660:	6858      	ldr	r0, [r3, #4]
34185662:	f010 0008 	ands.w	r0, r0, #8
34185666:	d0cb      	beq.n	34185600 <RCCEx_GetUSARTCLKFreq+0x54>
34185668:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418566a:	485e      	ldr	r0, [pc, #376]	@ (341857e4 <RCCEx_GetUSARTCLKFreq+0x238>)
3418566c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185670:	40d8      	lsrs	r0, r3
34185672:	bd10      	pop	{r4, pc}
34185674:	4b5c      	ldr	r3, [pc, #368]	@ (341857e8 <RCCEx_GetUSARTCLKFreq+0x23c>)
34185676:	4298      	cmp	r0, r3
34185678:	d031      	beq.n	341856de <RCCEx_GetUSARTCLKFreq+0x132>
3418567a:	d925      	bls.n	341856c8 <RCCEx_GetUSARTCLKFreq+0x11c>
3418567c:	4b5b      	ldr	r3, [pc, #364]	@ (341857ec <RCCEx_GetUSARTCLKFreq+0x240>)
3418567e:	4298      	cmp	r0, r3
34185680:	d007      	beq.n	34185692 <RCCEx_GetUSARTCLKFreq+0xe6>
34185682:	f200 8085 	bhi.w	34185790 <RCCEx_GetUSARTCLKFreq+0x1e4>
34185686:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418568a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418568e:	4298      	cmp	r0, r3
34185690:	d1b5      	bne.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
34185692:	4b51      	ldr	r3, [pc, #324]	@ (341857d8 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185694:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185698:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
3418569c:	d0b0      	beq.n	34185600 <RCCEx_GetUSARTCLKFreq+0x54>
3418569e:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341856a2:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341856a6:	e050      	b.n	3418574a <RCCEx_GetUSARTCLKFreq+0x19e>
341856a8:	4b51      	ldr	r3, [pc, #324]	@ (341857f0 <RCCEx_GetUSARTCLKFreq+0x244>)
341856aa:	4298      	cmp	r0, r3
341856ac:	d006      	beq.n	341856bc <RCCEx_GetUSARTCLKFreq+0x110>
341856ae:	d874      	bhi.n	3418579a <RCCEx_GetUSARTCLKFreq+0x1ee>
341856b0:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341856b4:	f020 0004 	bic.w	r0, r0, #4
341856b8:	4298      	cmp	r0, r3
341856ba:	d1a0      	bne.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
341856bc:	4b46      	ldr	r3, [pc, #280]	@ (341857d8 <RCCEx_GetUSARTCLKFreq+0x22c>)
341856be:	6858      	ldr	r0, [r3, #4]
341856c0:	f3c0 0040 	ubfx	r0, r0, #1, #1
341856c4:	03c0      	lsls	r0, r0, #15
341856c6:	bd10      	pop	{r4, pc}
341856c8:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341856cc:	4298      	cmp	r0, r3
341856ce:	d006      	beq.n	341856de <RCCEx_GetUSARTCLKFreq+0x132>
341856d0:	d870      	bhi.n	341857b4 <RCCEx_GetUSARTCLKFreq+0x208>
341856d2:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
341856d6:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341856da:	4298      	cmp	r0, r3
341856dc:	d18f      	bne.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
341856de:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341856e2:	f7ff bd59 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
341856e6:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
341856ea:	4298      	cmp	r0, r3
341856ec:	d006      	beq.n	341856fc <RCCEx_GetUSARTCLKFreq+0x150>
341856ee:	d858      	bhi.n	341857a2 <RCCEx_GetUSARTCLKFreq+0x1f6>
341856f0:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341856f4:	f020 0004 	bic.w	r0, r0, #4
341856f8:	4298      	cmp	r0, r3
341856fa:	d180      	bne.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
341856fc:	4b36      	ldr	r3, [pc, #216]	@ (341857d8 <RCCEx_GetUSARTCLKFreq+0x22c>)
341856fe:	6858      	ldr	r0, [r3, #4]
34185700:	f010 0004 	ands.w	r0, r0, #4
34185704:	f43f af7c 	beq.w	34185600 <RCCEx_GetUSARTCLKFreq+0x54>
34185708:	483a      	ldr	r0, [pc, #232]	@ (341857f4 <RCCEx_GetUSARTCLKFreq+0x248>)
3418570a:	bd10      	pop	{r4, pc}
3418570c:	f7fd f9d6 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34185710:	4b31      	ldr	r3, [pc, #196]	@ (341857d8 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185712:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185714:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185716:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418571a:	f3c3 1302 	ubfx	r3, r3, #4, #3
3418571e:	40d0      	lsrs	r0, r2
34185720:	40d8      	lsrs	r0, r3
34185722:	bd10      	pop	{r4, pc}
34185724:	4b34      	ldr	r3, [pc, #208]	@ (341857f8 <RCCEx_GetUSARTCLKFreq+0x24c>)
34185726:	4298      	cmp	r0, r3
34185728:	d004      	beq.n	34185734 <RCCEx_GetUSARTCLKFreq+0x188>
3418572a:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
3418572e:	4298      	cmp	r0, r3
34185730:	f47f af65 	bne.w	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
34185734:	4b28      	ldr	r3, [pc, #160]	@ (341857d8 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185736:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418573a:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
3418573e:	f43f af5f 	beq.w	34185600 <RCCEx_GetUSARTCLKFreq+0x54>
34185742:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
34185746:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
3418574a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418574e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185752:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185756:	f100 0401 	add.w	r4, r0, #1
3418575a:	d02f      	beq.n	341857bc <RCCEx_GetUSARTCLKFreq+0x210>
3418575c:	d80f      	bhi.n	3418577e <RCCEx_GetUSARTCLKFreq+0x1d2>
3418575e:	b14b      	cbz	r3, 34185774 <RCCEx_GetUSARTCLKFreq+0x1c8>
34185760:	f7ff faec 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185764:	fbb0 f0f4 	udiv	r0, r0, r4
34185768:	bd10      	pop	{r4, pc}
3418576a:	4b24      	ldr	r3, [pc, #144]	@ (341857fc <RCCEx_GetUSARTCLKFreq+0x250>)
3418576c:	4298      	cmp	r0, r3
3418576e:	f43f af5b 	beq.w	34185628 <RCCEx_GetUSARTCLKFreq+0x7c>
34185772:	e744      	b.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
34185774:	f7ff fa28 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34185778:	fbb0 f0f4 	udiv	r0, r0, r4
3418577c:	bd10      	pop	{r4, pc}
3418577e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185782:	f47f af3c 	bne.w	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
34185786:	f7ff fc4d 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
3418578a:	fbb0 f0f4 	udiv	r0, r0, r4
3418578e:	bd10      	pop	{r4, pc}
34185790:	4b1b      	ldr	r3, [pc, #108]	@ (34185800 <RCCEx_GetUSARTCLKFreq+0x254>)
34185792:	4298      	cmp	r0, r3
34185794:	f43f af7d 	beq.w	34185692 <RCCEx_GetUSARTCLKFreq+0xe6>
34185798:	e731      	b.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
3418579a:	4b1a      	ldr	r3, [pc, #104]	@ (34185804 <RCCEx_GetUSARTCLKFreq+0x258>)
3418579c:	4298      	cmp	r0, r3
3418579e:	d08d      	beq.n	341856bc <RCCEx_GetUSARTCLKFreq+0x110>
341857a0:	e72d      	b.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
341857a2:	4b19      	ldr	r3, [pc, #100]	@ (34185808 <RCCEx_GetUSARTCLKFreq+0x25c>)
341857a4:	4298      	cmp	r0, r3
341857a6:	d0a9      	beq.n	341856fc <RCCEx_GetUSARTCLKFreq+0x150>
341857a8:	e729      	b.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
341857aa:	4b18      	ldr	r3, [pc, #96]	@ (3418580c <RCCEx_GetUSARTCLKFreq+0x260>)
341857ac:	4298      	cmp	r0, r3
341857ae:	f43f af56 	beq.w	3418565e <RCCEx_GetUSARTCLKFreq+0xb2>
341857b2:	e724      	b.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
341857b4:	4b16      	ldr	r3, [pc, #88]	@ (34185810 <RCCEx_GetUSARTCLKFreq+0x264>)
341857b6:	4298      	cmp	r0, r3
341857b8:	d091      	beq.n	341856de <RCCEx_GetUSARTCLKFreq+0x132>
341857ba:	e720      	b.n	341855fe <RCCEx_GetUSARTCLKFreq+0x52>
341857bc:	f7ff fb78 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341857c0:	fbb0 f0f4 	udiv	r0, r0, r4
341857c4:	bd10      	pop	{r4, pc}
341857c6:	bf00      	nop
341857c8:	56028144 	.word	0x56028144
341857cc:	07021430 	.word	0x07021430
341857d0:	07050030 	.word	0x07050030
341857d4:	07001430 	.word	0x07001430
341857d8:	56028000 	.word	0x56028000
341857dc:	07060030 	.word	0x07060030
341857e0:	07060830 	.word	0x07060830
341857e4:	03d09000 	.word	0x03d09000
341857e8:	07011430 	.word	0x07011430
341857ec:	07020434 	.word	0x07020434
341857f0:	07040830 	.word	0x07040830
341857f4:	003d0900 	.word	0x003d0900
341857f8:	07030830 	.word	0x07030830
341857fc:	07000830 	.word	0x07000830
34185800:	07020830 	.word	0x07020830
34185804:	07041430 	.word	0x07041430
34185808:	07051430 	.word	0x07051430
3418580c:	07061430 	.word	0x07061430
34185810:	07010830 	.word	0x07010830

34185814 <RCCEx_GetUARTCLKFreq>:
34185814:	2307      	movs	r3, #7
34185816:	4a88      	ldr	r2, [pc, #544]	@ (34185a38 <RCCEx_GetUARTCLKFreq+0x224>)
34185818:	b510      	push	{r4, lr}
3418581a:	b2c4      	uxtb	r4, r0
3418581c:	58a4      	ldr	r4, [r4, r2]
3418581e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185822:	4093      	lsls	r3, r2
34185824:	4023      	ands	r3, r4
34185826:	4985      	ldr	r1, [pc, #532]	@ (34185a3c <RCCEx_GetUARTCLKFreq+0x228>)
34185828:	40d3      	lsrs	r3, r2
3418582a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418582e:	4288      	cmp	r0, r1
34185830:	d073      	beq.n	3418591a <RCCEx_GetUARTCLKFreq+0x106>
34185832:	d926      	bls.n	34185882 <RCCEx_GetUARTCLKFreq+0x6e>
34185834:	4b82      	ldr	r3, [pc, #520]	@ (34185a40 <RCCEx_GetUARTCLKFreq+0x22c>)
34185836:	4298      	cmp	r0, r3
34185838:	f000 80b5 	beq.w	341859a6 <RCCEx_GetUARTCLKFreq+0x192>
3418583c:	d83f      	bhi.n	341858be <RCCEx_GetUARTCLKFreq+0xaa>
3418583e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185842:	4298      	cmp	r0, r3
34185844:	f000 80c2 	beq.w	341859cc <RCCEx_GetUARTCLKFreq+0x1b8>
34185848:	f200 80b4 	bhi.w	341859b4 <RCCEx_GetUARTCLKFreq+0x1a0>
3418584c:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185850:	3b04      	subs	r3, #4
34185852:	4298      	cmp	r0, r3
34185854:	d00a      	beq.n	3418586c <RCCEx_GetUARTCLKFreq+0x58>
34185856:	f200 80bf 	bhi.w	341859d8 <RCCEx_GetUARTCLKFreq+0x1c4>
3418585a:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418585e:	4298      	cmp	r0, r3
34185860:	d004      	beq.n	3418586c <RCCEx_GetUARTCLKFreq+0x58>
34185862:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185866:	4298      	cmp	r0, r3
34185868:	f040 80bc 	bne.w	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
3418586c:	4b75      	ldr	r3, [pc, #468]	@ (34185a44 <RCCEx_GetUARTCLKFreq+0x230>)
3418586e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185872:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185876:	d021      	beq.n	341858bc <RCCEx_GetUARTCLKFreq+0xa8>
34185878:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
3418587c:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
34185880:	e055      	b.n	3418592e <RCCEx_GetUARTCLKFreq+0x11a>
34185882:	4b71      	ldr	r3, [pc, #452]	@ (34185a48 <RCCEx_GetUARTCLKFreq+0x234>)
34185884:	4298      	cmp	r0, r3
34185886:	d00e      	beq.n	341858a6 <RCCEx_GetUARTCLKFreq+0x92>
34185888:	d836      	bhi.n	341858f8 <RCCEx_GetUARTCLKFreq+0xe4>
3418588a:	4b70      	ldr	r3, [pc, #448]	@ (34185a4c <RCCEx_GetUARTCLKFreq+0x238>)
3418588c:	4298      	cmp	r0, r3
3418588e:	d05f      	beq.n	34185950 <RCCEx_GetUARTCLKFreq+0x13c>
34185890:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
34185894:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
34185898:	429a      	cmp	r2, r3
3418589a:	d004      	beq.n	341858a6 <RCCEx_GetUARTCLKFreq+0x92>
3418589c:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341858a0:	4298      	cmp	r0, r3
341858a2:	f040 809f 	bne.w	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
341858a6:	f7fd f909 	bl	34182abc <HAL_RCC_GetSysClockFreq>
341858aa:	4b66      	ldr	r3, [pc, #408]	@ (34185a44 <RCCEx_GetUARTCLKFreq+0x230>)
341858ac:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341858ae:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341858b0:	f3c2 5202 	ubfx	r2, r2, #20, #3
341858b4:	f003 0307 	and.w	r3, r3, #7
341858b8:	40d0      	lsrs	r0, r2
341858ba:	40d8      	lsrs	r0, r3
341858bc:	bd10      	pop	{r4, pc}
341858be:	4b64      	ldr	r3, [pc, #400]	@ (34185a50 <RCCEx_GetUARTCLKFreq+0x23c>)
341858c0:	4298      	cmp	r0, r3
341858c2:	d00e      	beq.n	341858e2 <RCCEx_GetUARTCLKFreq+0xce>
341858c4:	d961      	bls.n	3418598a <RCCEx_GetUARTCLKFreq+0x176>
341858c6:	4b63      	ldr	r3, [pc, #396]	@ (34185a54 <RCCEx_GetUARTCLKFreq+0x240>)
341858c8:	4298      	cmp	r0, r3
341858ca:	d00a      	beq.n	341858e2 <RCCEx_GetUARTCLKFreq+0xce>
341858cc:	f200 8099 	bhi.w	34185a02 <RCCEx_GetUARTCLKFreq+0x1ee>
341858d0:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341858d4:	4298      	cmp	r0, r3
341858d6:	d004      	beq.n	341858e2 <RCCEx_GetUARTCLKFreq+0xce>
341858d8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341858dc:	4298      	cmp	r0, r3
341858de:	f040 8081 	bne.w	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
341858e2:	4b58      	ldr	r3, [pc, #352]	@ (34185a44 <RCCEx_GetUARTCLKFreq+0x230>)
341858e4:	6858      	ldr	r0, [r3, #4]
341858e6:	f010 0008 	ands.w	r0, r0, #8
341858ea:	d0e7      	beq.n	341858bc <RCCEx_GetUARTCLKFreq+0xa8>
341858ec:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341858ee:	485a      	ldr	r0, [pc, #360]	@ (34185a58 <RCCEx_GetUARTCLKFreq+0x244>)
341858f0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341858f4:	40d8      	lsrs	r0, r3
341858f6:	bd10      	pop	{r4, pc}
341858f8:	4b58      	ldr	r3, [pc, #352]	@ (34185a5c <RCCEx_GetUARTCLKFreq+0x248>)
341858fa:	4298      	cmp	r0, r3
341858fc:	d041      	beq.n	34185982 <RCCEx_GetUARTCLKFreq+0x16e>
341858fe:	d933      	bls.n	34185968 <RCCEx_GetUARTCLKFreq+0x154>
34185900:	4b57      	ldr	r3, [pc, #348]	@ (34185a60 <RCCEx_GetUARTCLKFreq+0x24c>)
34185902:	4298      	cmp	r0, r3
34185904:	d009      	beq.n	3418591a <RCCEx_GetUARTCLKFreq+0x106>
34185906:	f200 8085 	bhi.w	34185a14 <RCCEx_GetUARTCLKFreq+0x200>
3418590a:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418590e:	4298      	cmp	r0, r3
34185910:	d003      	beq.n	3418591a <RCCEx_GetUARTCLKFreq+0x106>
34185912:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185916:	4298      	cmp	r0, r3
34185918:	d164      	bne.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
3418591a:	4b4a      	ldr	r3, [pc, #296]	@ (34185a44 <RCCEx_GetUARTCLKFreq+0x230>)
3418591c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185920:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185924:	d0ca      	beq.n	341858bc <RCCEx_GetUARTCLKFreq+0xa8>
34185926:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
3418592a:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
3418592e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185932:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185936:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418593a:	f100 0401 	add.w	r4, r0, #1
3418593e:	d076      	beq.n	34185a2e <RCCEx_GetUARTCLKFreq+0x21a>
34185940:	d857      	bhi.n	341859f2 <RCCEx_GetUARTCLKFreq+0x1de>
34185942:	2b00      	cmp	r3, #0
34185944:	d050      	beq.n	341859e8 <RCCEx_GetUARTCLKFreq+0x1d4>
34185946:	f7ff f9f9 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
3418594a:	fbb0 f0f4 	udiv	r0, r0, r4
3418594e:	bd10      	pop	{r4, pc}
34185950:	f7fd f8b4 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34185954:	4b3b      	ldr	r3, [pc, #236]	@ (34185a44 <RCCEx_GetUARTCLKFreq+0x230>)
34185956:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185958:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418595a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418595e:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185962:	40d0      	lsrs	r0, r2
34185964:	40d8      	lsrs	r0, r3
34185966:	bd10      	pop	{r4, pc}
34185968:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418596c:	4298      	cmp	r0, r3
3418596e:	d008      	beq.n	34185982 <RCCEx_GetUARTCLKFreq+0x16e>
34185970:	d84c      	bhi.n	34185a0c <RCCEx_GetUARTCLKFreq+0x1f8>
34185972:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185976:	4298      	cmp	r0, r3
34185978:	d003      	beq.n	34185982 <RCCEx_GetUARTCLKFreq+0x16e>
3418597a:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
3418597e:	4298      	cmp	r0, r3
34185980:	d130      	bne.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
34185982:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185986:	f7ff bc07 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418598a:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
3418598e:	3b04      	subs	r3, #4
34185990:	4298      	cmp	r0, r3
34185992:	d008      	beq.n	341859a6 <RCCEx_GetUARTCLKFreq+0x192>
34185994:	d847      	bhi.n	34185a26 <RCCEx_GetUARTCLKFreq+0x212>
34185996:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418599a:	4298      	cmp	r0, r3
3418599c:	d003      	beq.n	341859a6 <RCCEx_GetUARTCLKFreq+0x192>
3418599e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341859a2:	4298      	cmp	r0, r3
341859a4:	d11e      	bne.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
341859a6:	4b27      	ldr	r3, [pc, #156]	@ (34185a44 <RCCEx_GetUARTCLKFreq+0x230>)
341859a8:	6858      	ldr	r0, [r3, #4]
341859aa:	f010 0004 	ands.w	r0, r0, #4
341859ae:	d085      	beq.n	341858bc <RCCEx_GetUARTCLKFreq+0xa8>
341859b0:	482c      	ldr	r0, [pc, #176]	@ (34185a64 <RCCEx_GetUARTCLKFreq+0x250>)
341859b2:	bd10      	pop	{r4, pc}
341859b4:	4b2c      	ldr	r3, [pc, #176]	@ (34185a68 <RCCEx_GetUARTCLKFreq+0x254>)
341859b6:	4298      	cmp	r0, r3
341859b8:	d008      	beq.n	341859cc <RCCEx_GetUARTCLKFreq+0x1b8>
341859ba:	d830      	bhi.n	34185a1e <RCCEx_GetUARTCLKFreq+0x20a>
341859bc:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341859c0:	4298      	cmp	r0, r3
341859c2:	d003      	beq.n	341859cc <RCCEx_GetUARTCLKFreq+0x1b8>
341859c4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341859c8:	4298      	cmp	r0, r3
341859ca:	d10b      	bne.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
341859cc:	4b1d      	ldr	r3, [pc, #116]	@ (34185a44 <RCCEx_GetUARTCLKFreq+0x230>)
341859ce:	6858      	ldr	r0, [r3, #4]
341859d0:	f3c0 0040 	ubfx	r0, r0, #1, #1
341859d4:	03c0      	lsls	r0, r0, #15
341859d6:	bd10      	pop	{r4, pc}
341859d8:	4b24      	ldr	r3, [pc, #144]	@ (34185a6c <RCCEx_GetUARTCLKFreq+0x258>)
341859da:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341859de:	4298      	cmp	r0, r3
341859e0:	f43f af44 	beq.w	3418586c <RCCEx_GetUARTCLKFreq+0x58>
341859e4:	2000      	movs	r0, #0
341859e6:	bd10      	pop	{r4, pc}
341859e8:	f7ff f8ee 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
341859ec:	fbb0 f0f4 	udiv	r0, r0, r4
341859f0:	bd10      	pop	{r4, pc}
341859f2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341859f6:	d1f5      	bne.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
341859f8:	f7ff fb14 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341859fc:	fbb0 f0f4 	udiv	r0, r0, r4
34185a00:	bd10      	pop	{r4, pc}
34185a02:	4b1b      	ldr	r3, [pc, #108]	@ (34185a70 <RCCEx_GetUARTCLKFreq+0x25c>)
34185a04:	4298      	cmp	r0, r3
34185a06:	f43f af6c 	beq.w	341858e2 <RCCEx_GetUARTCLKFreq+0xce>
34185a0a:	e7eb      	b.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a0c:	4b19      	ldr	r3, [pc, #100]	@ (34185a74 <RCCEx_GetUARTCLKFreq+0x260>)
34185a0e:	4298      	cmp	r0, r3
34185a10:	d0b7      	beq.n	34185982 <RCCEx_GetUARTCLKFreq+0x16e>
34185a12:	e7e7      	b.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a14:	4b18      	ldr	r3, [pc, #96]	@ (34185a78 <RCCEx_GetUARTCLKFreq+0x264>)
34185a16:	4298      	cmp	r0, r3
34185a18:	f43f af7f 	beq.w	3418591a <RCCEx_GetUARTCLKFreq+0x106>
34185a1c:	e7e2      	b.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a1e:	4b17      	ldr	r3, [pc, #92]	@ (34185a7c <RCCEx_GetUARTCLKFreq+0x268>)
34185a20:	4298      	cmp	r0, r3
34185a22:	d0d3      	beq.n	341859cc <RCCEx_GetUARTCLKFreq+0x1b8>
34185a24:	e7de      	b.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a26:	4b16      	ldr	r3, [pc, #88]	@ (34185a80 <RCCEx_GetUARTCLKFreq+0x26c>)
34185a28:	4298      	cmp	r0, r3
34185a2a:	d0bc      	beq.n	341859a6 <RCCEx_GetUARTCLKFreq+0x192>
34185a2c:	e7da      	b.n	341859e4 <RCCEx_GetUARTCLKFreq+0x1d0>
34185a2e:	f7ff fa3f 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34185a32:	fbb0 f0f4 	udiv	r0, r0, r4
34185a36:	bd10      	pop	{r4, pc}
34185a38:	56028144 	.word	0x56028144
34185a3c:	07021c30 	.word	0x07021c30
34185a40:	07050034 	.word	0x07050034
34185a44:	56028000 	.word	0x56028000
34185a48:	07001c30 	.word	0x07001c30
34185a4c:	07000034 	.word	0x07000034
34185a50:	07060034 	.word	0x07060034
34185a54:	07061830 	.word	0x07061830
34185a58:	03d09000 	.word	0x03d09000
34185a5c:	07011c30 	.word	0x07011c30
34185a60:	07021030 	.word	0x07021030
34185a64:	003d0900 	.word	0x003d0900
34185a68:	07041830 	.word	0x07041830
34185a6c:	07031830 	.word	0x07031830
34185a70:	07061c30 	.word	0x07061c30
34185a74:	07011830 	.word	0x07011830
34185a78:	07021830 	.word	0x07021830
34185a7c:	07041c30 	.word	0x07041c30
34185a80:	07051c30 	.word	0x07051c30

34185a84 <RCCEx_GetSPICLKFreq>:
34185a84:	b538      	push	{r3, r4, r5, lr}
34185a86:	2307      	movs	r3, #7
34185a88:	4ca1      	ldr	r4, [pc, #644]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185a8a:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185a8e:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
34185a92:	4093      	lsls	r3, r2
34185a94:	402b      	ands	r3, r5
34185a96:	499f      	ldr	r1, [pc, #636]	@ (34185d14 <RCCEx_GetSPICLKFreq+0x290>)
34185a98:	40d3      	lsrs	r3, r2
34185a9a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185a9e:	4288      	cmp	r0, r1
34185aa0:	d060      	beq.n	34185b64 <RCCEx_GetSPICLKFreq+0xe0>
34185aa2:	d81f      	bhi.n	34185ae4 <RCCEx_GetSPICLKFreq+0x60>
34185aa4:	4b9c      	ldr	r3, [pc, #624]	@ (34185d18 <RCCEx_GetSPICLKFreq+0x294>)
34185aa6:	4298      	cmp	r0, r3
34185aa8:	f000 80a2 	beq.w	34185bf0 <RCCEx_GetSPICLKFreq+0x16c>
34185aac:	d97d      	bls.n	34185baa <RCCEx_GetSPICLKFreq+0x126>
34185aae:	4b9b      	ldr	r3, [pc, #620]	@ (34185d1c <RCCEx_GetSPICLKFreq+0x298>)
34185ab0:	4298      	cmp	r0, r3
34185ab2:	f000 80bd 	beq.w	34185c30 <RCCEx_GetSPICLKFreq+0x1ac>
34185ab6:	d860      	bhi.n	34185b7a <RCCEx_GetSPICLKFreq+0xf6>
34185ab8:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34185abc:	4298      	cmp	r0, r3
34185abe:	d00d      	beq.n	34185adc <RCCEx_GetSPICLKFreq+0x58>
34185ac0:	f240 8101 	bls.w	34185cc6 <RCCEx_GetSPICLKFreq+0x242>
34185ac4:	4b96      	ldr	r3, [pc, #600]	@ (34185d20 <RCCEx_GetSPICLKFreq+0x29c>)
34185ac6:	4298      	cmp	r0, r3
34185ac8:	d008      	beq.n	34185adc <RCCEx_GetSPICLKFreq+0x58>
34185aca:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185ace:	4298      	cmp	r0, r3
34185ad0:	f000 80ae 	beq.w	34185c30 <RCCEx_GetSPICLKFreq+0x1ac>
34185ad4:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185ad8:	4298      	cmp	r0, r3
34185ada:	d137      	bne.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185adc:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34185ae0:	f7ff bb5a 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185ae4:	4b8f      	ldr	r3, [pc, #572]	@ (34185d24 <RCCEx_GetSPICLKFreq+0x2a0>)
34185ae6:	4298      	cmp	r0, r3
34185ae8:	f000 8097 	beq.w	34185c1a <RCCEx_GetSPICLKFreq+0x196>
34185aec:	d81e      	bhi.n	34185b2c <RCCEx_GetSPICLKFreq+0xa8>
34185aee:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
34185af2:	4298      	cmp	r0, r3
34185af4:	d036      	beq.n	34185b64 <RCCEx_GetSPICLKFreq+0xe0>
34185af6:	d92b      	bls.n	34185b50 <RCCEx_GetSPICLKFreq+0xcc>
34185af8:	4b8b      	ldr	r3, [pc, #556]	@ (34185d28 <RCCEx_GetSPICLKFreq+0x2a4>)
34185afa:	4298      	cmp	r0, r3
34185afc:	d00f      	beq.n	34185b1e <RCCEx_GetSPICLKFreq+0x9a>
34185afe:	f200 80d5 	bhi.w	34185cac <RCCEx_GetSPICLKFreq+0x228>
34185b02:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185b06:	4298      	cmp	r0, r3
34185b08:	d009      	beq.n	34185b1e <RCCEx_GetSPICLKFreq+0x9a>
34185b0a:	f200 80fc 	bhi.w	34185d06 <RCCEx_GetSPICLKFreq+0x282>
34185b0e:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185b12:	4298      	cmp	r0, r3
34185b14:	d003      	beq.n	34185b1e <RCCEx_GetSPICLKFreq+0x9a>
34185b16:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185b1a:	4298      	cmp	r0, r3
34185b1c:	d116      	bne.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185b1e:	4b7c      	ldr	r3, [pc, #496]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185b20:	6858      	ldr	r0, [r3, #4]
34185b22:	f010 0004 	ands.w	r0, r0, #4
34185b26:	d000      	beq.n	34185b2a <RCCEx_GetSPICLKFreq+0xa6>
34185b28:	4880      	ldr	r0, [pc, #512]	@ (34185d2c <RCCEx_GetSPICLKFreq+0x2a8>)
34185b2a:	bd38      	pop	{r3, r4, r5, pc}
34185b2c:	4b80      	ldr	r3, [pc, #512]	@ (34185d30 <RCCEx_GetSPICLKFreq+0x2ac>)
34185b2e:	4298      	cmp	r0, r3
34185b30:	d034      	beq.n	34185b9c <RCCEx_GetSPICLKFreq+0x118>
34185b32:	d830      	bhi.n	34185b96 <RCCEx_GetSPICLKFreq+0x112>
34185b34:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185b38:	4298      	cmp	r0, r3
34185b3a:	f000 80ac 	beq.w	34185c96 <RCCEx_GetSPICLKFreq+0x212>
34185b3e:	d962      	bls.n	34185c06 <RCCEx_GetSPICLKFreq+0x182>
34185b40:	4b7c      	ldr	r3, [pc, #496]	@ (34185d34 <RCCEx_GetSPICLKFreq+0x2b0>)
34185b42:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185b46:	4298      	cmp	r0, r3
34185b48:	f000 80a5 	beq.w	34185c96 <RCCEx_GetSPICLKFreq+0x212>
34185b4c:	2000      	movs	r0, #0
34185b4e:	bd38      	pop	{r3, r4, r5, pc}
34185b50:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185b54:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185b58:	429a      	cmp	r2, r3
34185b5a:	d03f      	beq.n	34185bdc <RCCEx_GetSPICLKFreq+0x158>
34185b5c:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185b60:	4298      	cmp	r0, r3
34185b62:	d1f3      	bne.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185b64:	4b6a      	ldr	r3, [pc, #424]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185b66:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185b6a:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185b6e:	d0dc      	beq.n	34185b2a <RCCEx_GetSPICLKFreq+0xa6>
34185b70:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34185b74:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34185b78:	e065      	b.n	34185c46 <RCCEx_GetSPICLKFreq+0x1c2>
34185b7a:	4b6f      	ldr	r3, [pc, #444]	@ (34185d38 <RCCEx_GetSPICLKFreq+0x2b4>)
34185b7c:	4298      	cmp	r0, r3
34185b7e:	d0f1      	beq.n	34185b64 <RCCEx_GetSPICLKFreq+0xe0>
34185b80:	f200 808b 	bhi.w	34185c9a <RCCEx_GetSPICLKFreq+0x216>
34185b84:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185b88:	4298      	cmp	r0, r3
34185b8a:	d051      	beq.n	34185c30 <RCCEx_GetSPICLKFreq+0x1ac>
34185b8c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185b90:	4298      	cmp	r0, r3
34185b92:	d0e7      	beq.n	34185b64 <RCCEx_GetSPICLKFreq+0xe0>
34185b94:	e7da      	b.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185b96:	4b69      	ldr	r3, [pc, #420]	@ (34185d3c <RCCEx_GetSPICLKFreq+0x2b8>)
34185b98:	4298      	cmp	r0, r3
34185b9a:	d177      	bne.n	34185c8c <RCCEx_GetSPICLKFreq+0x208>
34185b9c:	4b5c      	ldr	r3, [pc, #368]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185b9e:	6858      	ldr	r0, [r3, #4]
34185ba0:	f010 0010 	ands.w	r0, r0, #16
34185ba4:	d0c1      	beq.n	34185b2a <RCCEx_GetSPICLKFreq+0xa6>
34185ba6:	4866      	ldr	r0, [pc, #408]	@ (34185d40 <RCCEx_GetSPICLKFreq+0x2bc>)
34185ba8:	bd38      	pop	{r3, r4, r5, pc}
34185baa:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185bae:	4298      	cmp	r0, r3
34185bb0:	d008      	beq.n	34185bc4 <RCCEx_GetSPICLKFreq+0x140>
34185bb2:	d859      	bhi.n	34185c68 <RCCEx_GetSPICLKFreq+0x1e4>
34185bb4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185bb8:	4298      	cmp	r0, r3
34185bba:	d05b      	beq.n	34185c74 <RCCEx_GetSPICLKFreq+0x1f0>
34185bbc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185bc0:	4298      	cmp	r0, r3
34185bc2:	d1c3      	bne.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185bc4:	f7fc ff7a 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34185bc8:	4b51      	ldr	r3, [pc, #324]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185bca:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185bcc:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185bce:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185bd2:	f003 0307 	and.w	r3, r3, #7
34185bd6:	40d0      	lsrs	r0, r2
34185bd8:	40d8      	lsrs	r0, r3
34185bda:	bd38      	pop	{r3, r4, r5, pc}
34185bdc:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34185be0:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185be4:	d0a1      	beq.n	34185b2a <RCCEx_GetSPICLKFreq+0xa6>
34185be6:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
34185bea:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
34185bee:	e02a      	b.n	34185c46 <RCCEx_GetSPICLKFreq+0x1c2>
34185bf0:	f7fc ff64 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34185bf4:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34185bf6:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34185bf8:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185bfc:	40d0      	lsrs	r0, r2
34185bfe:	f3c3 3302 	ubfx	r3, r3, #12, #3
34185c02:	40d8      	lsrs	r0, r3
34185c04:	bd38      	pop	{r3, r4, r5, pc}
34185c06:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34185c0a:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185c0e:	429a      	cmp	r2, r3
34185c10:	d003      	beq.n	34185c1a <RCCEx_GetSPICLKFreq+0x196>
34185c12:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185c16:	4298      	cmp	r0, r3
34185c18:	d198      	bne.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185c1a:	4b3d      	ldr	r3, [pc, #244]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185c1c:	6858      	ldr	r0, [r3, #4]
34185c1e:	f010 0008 	ands.w	r0, r0, #8
34185c22:	d082      	beq.n	34185b2a <RCCEx_GetSPICLKFreq+0xa6>
34185c24:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185c26:	4847      	ldr	r0, [pc, #284]	@ (34185d44 <RCCEx_GetSPICLKFreq+0x2c0>)
34185c28:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185c2c:	40d8      	lsrs	r0, r3
34185c2e:	bd38      	pop	{r3, r4, r5, pc}
34185c30:	4b37      	ldr	r3, [pc, #220]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185c32:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c36:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185c3a:	f43f af76 	beq.w	34185b2a <RCCEx_GetSPICLKFreq+0xa6>
34185c3e:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185c42:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185c46:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185c4a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185c4e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185c52:	f100 0401 	add.w	r4, r0, #1
34185c56:	d04c      	beq.n	34185cf2 <RCCEx_GetSPICLKFreq+0x26e>
34185c58:	d842      	bhi.n	34185ce0 <RCCEx_GetSPICLKFreq+0x25c>
34185c5a:	2b00      	cmp	r3, #0
34185c5c:	d04e      	beq.n	34185cfc <RCCEx_GetSPICLKFreq+0x278>
34185c5e:	f7ff f86d 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185c62:	fbb0 f0f4 	udiv	r0, r0, r4
34185c66:	bd38      	pop	{r3, r4, r5, pc}
34185c68:	4b37      	ldr	r3, [pc, #220]	@ (34185d48 <RCCEx_GetSPICLKFreq+0x2c4>)
34185c6a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185c6e:	4298      	cmp	r0, r3
34185c70:	f47f af6c 	bne.w	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185c74:	f7fc ff22 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34185c78:	4b25      	ldr	r3, [pc, #148]	@ (34185d10 <RCCEx_GetSPICLKFreq+0x28c>)
34185c7a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185c7c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185c7e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185c82:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185c86:	40d0      	lsrs	r0, r2
34185c88:	40d8      	lsrs	r0, r3
34185c8a:	bd38      	pop	{r3, r4, r5, pc}
34185c8c:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185c90:	4298      	cmp	r0, r3
34185c92:	f47f af5b 	bne.w	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185c96:	482d      	ldr	r0, [pc, #180]	@ (34185d4c <RCCEx_GetSPICLKFreq+0x2c8>)
34185c98:	bd38      	pop	{r3, r4, r5, pc}
34185c9a:	4b2d      	ldr	r3, [pc, #180]	@ (34185d50 <RCCEx_GetSPICLKFreq+0x2cc>)
34185c9c:	4298      	cmp	r0, r3
34185c9e:	d0c7      	beq.n	34185c30 <RCCEx_GetSPICLKFreq+0x1ac>
34185ca0:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185ca4:	4298      	cmp	r0, r3
34185ca6:	f43f af5d 	beq.w	34185b64 <RCCEx_GetSPICLKFreq+0xe0>
34185caa:	e74f      	b.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185cac:	4b29      	ldr	r3, [pc, #164]	@ (34185d54 <RCCEx_GetSPICLKFreq+0x2d0>)
34185cae:	4298      	cmp	r0, r3
34185cb0:	d0b3      	beq.n	34185c1a <RCCEx_GetSPICLKFreq+0x196>
34185cb2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185cb6:	4298      	cmp	r0, r3
34185cb8:	d0af      	beq.n	34185c1a <RCCEx_GetSPICLKFreq+0x196>
34185cba:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185cbe:	4298      	cmp	r0, r3
34185cc0:	f43f af2d 	beq.w	34185b1e <RCCEx_GetSPICLKFreq+0x9a>
34185cc4:	e742      	b.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185cc6:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185cca:	4298      	cmp	r0, r3
34185ccc:	f43f af06 	beq.w	34185adc <RCCEx_GetSPICLKFreq+0x58>
34185cd0:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185cd4:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
34185cd8:	4298      	cmp	r0, r3
34185cda:	f47f af37 	bne.w	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185cde:	e6fd      	b.n	34185adc <RCCEx_GetSPICLKFreq+0x58>
34185ce0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185ce4:	f47f af32 	bne.w	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185ce8:	f7ff f99c 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34185cec:	fbb0 f0f4 	udiv	r0, r0, r4
34185cf0:	bd38      	pop	{r3, r4, r5, pc}
34185cf2:	f7ff f8dd 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34185cf6:	fbb0 f0f4 	udiv	r0, r0, r4
34185cfa:	bd38      	pop	{r3, r4, r5, pc}
34185cfc:	f7fe ff64 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34185d00:	fbb0 f0f4 	udiv	r0, r0, r4
34185d04:	bd38      	pop	{r3, r4, r5, pc}
34185d06:	4b14      	ldr	r3, [pc, #80]	@ (34185d58 <RCCEx_GetSPICLKFreq+0x2d4>)
34185d08:	4298      	cmp	r0, r3
34185d0a:	f43f af08 	beq.w	34185b1e <RCCEx_GetSPICLKFreq+0x9a>
34185d0e:	e71d      	b.n	34185b4c <RCCEx_GetSPICLKFreq+0xc8>
34185d10:	56028000 	.word	0x56028000
34185d14:	07030820 	.word	0x07030820
34185d18:	07001820 	.word	0x07001820
34185d1c:	07020820 	.word	0x07020820
34185d20:	07011820 	.word	0x07011820
34185d24:	07050c20 	.word	0x07050c20
34185d28:	07041420 	.word	0x07041420
34185d2c:	003d0900 	.word	0x003d0900
34185d30:	07061020 	.word	0x07061020
34185d34:	07060820 	.word	0x07060820
34185d38:	07021420 	.word	0x07021420
34185d3c:	07061420 	.word	0x07061420
34185d40:	02dc6c00 	.word	0x02dc6c00
34185d44:	03d09000 	.word	0x03d09000
34185d48:	07001020 	.word	0x07001020
34185d4c:	00bb8000 	.word	0x00bb8000
34185d50:	07021820 	.word	0x07021820
34185d54:	07050420 	.word	0x07050420
34185d58:	07041020 	.word	0x07041020

34185d5c <RCCEx_GetSAICLKFreq>:
34185d5c:	2307      	movs	r3, #7
34185d5e:	4a55      	ldr	r2, [pc, #340]	@ (34185eb4 <RCCEx_GetSAICLKFreq+0x158>)
34185d60:	b510      	push	{r4, lr}
34185d62:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
34185d66:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185d6a:	4093      	lsls	r3, r2
34185d6c:	4023      	ands	r3, r4
34185d6e:	4952      	ldr	r1, [pc, #328]	@ (34185eb8 <RCCEx_GetSAICLKFreq+0x15c>)
34185d70:	40d3      	lsrs	r3, r2
34185d72:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185d76:	4288      	cmp	r0, r1
34185d78:	d03a      	beq.n	34185df0 <RCCEx_GetSAICLKFreq+0x94>
34185d7a:	d81c      	bhi.n	34185db6 <RCCEx_GetSAICLKFreq+0x5a>
34185d7c:	4b4f      	ldr	r3, [pc, #316]	@ (34185ebc <RCCEx_GetSAICLKFreq+0x160>)
34185d7e:	4298      	cmp	r0, r3
34185d80:	d04f      	beq.n	34185e22 <RCCEx_GetSAICLKFreq+0xc6>
34185d82:	d843      	bhi.n	34185e0c <RCCEx_GetSAICLKFreq+0xb0>
34185d84:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185d88:	4298      	cmp	r0, r3
34185d8a:	d03b      	beq.n	34185e04 <RCCEx_GetSAICLKFreq+0xa8>
34185d8c:	d837      	bhi.n	34185dfe <RCCEx_GetSAICLKFreq+0xa2>
34185d8e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185d92:	4298      	cmp	r0, r3
34185d94:	d003      	beq.n	34185d9e <RCCEx_GetSAICLKFreq+0x42>
34185d96:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185d9a:	4298      	cmp	r0, r3
34185d9c:	d15b      	bne.n	34185e56 <RCCEx_GetSAICLKFreq+0xfa>
34185d9e:	f7fc fe8d 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34185da2:	4b44      	ldr	r3, [pc, #272]	@ (34185eb4 <RCCEx_GetSAICLKFreq+0x158>)
34185da4:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185da6:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185da8:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185dac:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185db0:	40d0      	lsrs	r0, r2
34185db2:	40d8      	lsrs	r0, r3
34185db4:	bd10      	pop	{r4, pc}
34185db6:	4b42      	ldr	r3, [pc, #264]	@ (34185ec0 <RCCEx_GetSAICLKFreq+0x164>)
34185db8:	4298      	cmp	r0, r3
34185dba:	d00b      	beq.n	34185dd4 <RCCEx_GetSAICLKFreq+0x78>
34185dbc:	d90c      	bls.n	34185dd8 <RCCEx_GetSAICLKFreq+0x7c>
34185dbe:	4b41      	ldr	r3, [pc, #260]	@ (34185ec4 <RCCEx_GetSAICLKFreq+0x168>)
34185dc0:	4298      	cmp	r0, r3
34185dc2:	d055      	beq.n	34185e70 <RCCEx_GetSAICLKFreq+0x114>
34185dc4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185dc8:	4298      	cmp	r0, r3
34185dca:	d051      	beq.n	34185e70 <RCCEx_GetSAICLKFreq+0x114>
34185dcc:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185dd0:	4298      	cmp	r0, r3
34185dd2:	d140      	bne.n	34185e56 <RCCEx_GetSAICLKFreq+0xfa>
34185dd4:	483c      	ldr	r0, [pc, #240]	@ (34185ec8 <RCCEx_GetSAICLKFreq+0x16c>)
34185dd6:	bd10      	pop	{r4, pc}
34185dd8:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185ddc:	4298      	cmp	r0, r3
34185dde:	d04b      	beq.n	34185e78 <RCCEx_GetSAICLKFreq+0x11c>
34185de0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185de4:	4298      	cmp	r0, r3
34185de6:	d047      	beq.n	34185e78 <RCCEx_GetSAICLKFreq+0x11c>
34185de8:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185dec:	4298      	cmp	r0, r3
34185dee:	d132      	bne.n	34185e56 <RCCEx_GetSAICLKFreq+0xfa>
34185df0:	4b30      	ldr	r3, [pc, #192]	@ (34185eb4 <RCCEx_GetSAICLKFreq+0x158>)
34185df2:	6858      	ldr	r0, [r3, #4]
34185df4:	f010 0004 	ands.w	r0, r0, #4
34185df8:	d0dc      	beq.n	34185db4 <RCCEx_GetSAICLKFreq+0x58>
34185dfa:	4834      	ldr	r0, [pc, #208]	@ (34185ecc <RCCEx_GetSAICLKFreq+0x170>)
34185dfc:	bd10      	pop	{r4, pc}
34185dfe:	4b34      	ldr	r3, [pc, #208]	@ (34185ed0 <RCCEx_GetSAICLKFreq+0x174>)
34185e00:	4298      	cmp	r0, r3
34185e02:	d128      	bne.n	34185e56 <RCCEx_GetSAICLKFreq+0xfa>
34185e04:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185e08:	f7ff b9c6 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185e0c:	4b31      	ldr	r3, [pc, #196]	@ (34185ed4 <RCCEx_GetSAICLKFreq+0x178>)
34185e0e:	4298      	cmp	r0, r3
34185e10:	d023      	beq.n	34185e5a <RCCEx_GetSAICLKFreq+0xfe>
34185e12:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e16:	4298      	cmp	r0, r3
34185e18:	d01f      	beq.n	34185e5a <RCCEx_GetSAICLKFreq+0xfe>
34185e1a:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e1e:	4298      	cmp	r0, r3
34185e20:	d119      	bne.n	34185e56 <RCCEx_GetSAICLKFreq+0xfa>
34185e22:	4b24      	ldr	r3, [pc, #144]	@ (34185eb4 <RCCEx_GetSAICLKFreq+0x158>)
34185e24:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185e28:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185e2c:	d0c2      	beq.n	34185db4 <RCCEx_GetSAICLKFreq+0x58>
34185e2e:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185e32:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185e36:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185e3a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185e3e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185e42:	f100 0401 	add.w	r4, r0, #1
34185e46:	d02f      	beq.n	34185ea8 <RCCEx_GetSAICLKFreq+0x14c>
34185e48:	d826      	bhi.n	34185e98 <RCCEx_GetSAICLKFreq+0x13c>
34185e4a:	b303      	cbz	r3, 34185e8e <RCCEx_GetSAICLKFreq+0x132>
34185e4c:	f7fe ff76 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185e50:	fbb0 f0f4 	udiv	r0, r0, r4
34185e54:	bd10      	pop	{r4, pc}
34185e56:	2000      	movs	r0, #0
34185e58:	bd10      	pop	{r4, pc}
34185e5a:	4b16      	ldr	r3, [pc, #88]	@ (34185eb4 <RCCEx_GetSAICLKFreq+0x158>)
34185e5c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185e60:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185e64:	d0a6      	beq.n	34185db4 <RCCEx_GetSAICLKFreq+0x58>
34185e66:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185e6a:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185e6e:	e7e2      	b.n	34185e36 <RCCEx_GetSAICLKFreq+0xda>
34185e70:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185e74:	f7ff ba20 	b.w	341852b8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34185e78:	4b0e      	ldr	r3, [pc, #56]	@ (34185eb4 <RCCEx_GetSAICLKFreq+0x158>)
34185e7a:	6858      	ldr	r0, [r3, #4]
34185e7c:	f010 0008 	ands.w	r0, r0, #8
34185e80:	d098      	beq.n	34185db4 <RCCEx_GetSAICLKFreq+0x58>
34185e82:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185e84:	4814      	ldr	r0, [pc, #80]	@ (34185ed8 <RCCEx_GetSAICLKFreq+0x17c>)
34185e86:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185e8a:	40d8      	lsrs	r0, r3
34185e8c:	bd10      	pop	{r4, pc}
34185e8e:	f7fe fe9b 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34185e92:	fbb0 f0f4 	udiv	r0, r0, r4
34185e96:	bd10      	pop	{r4, pc}
34185e98:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185e9c:	d1db      	bne.n	34185e56 <RCCEx_GetSAICLKFreq+0xfa>
34185e9e:	f7ff f8c1 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34185ea2:	fbb0 f0f4 	udiv	r0, r0, r4
34185ea6:	bd10      	pop	{r4, pc}
34185ea8:	f7ff f802 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34185eac:	fbb0 f0f4 	udiv	r0, r0, r4
34185eb0:	bd10      	pop	{r4, pc}
34185eb2:	bf00      	nop
34185eb4:	56028000 	.word	0x56028000
34185eb8:	07041418 	.word	0x07041418
34185ebc:	07021418 	.word	0x07021418
34185ec0:	07061418 	.word	0x07061418
34185ec4:	07071418 	.word	0x07071418
34185ec8:	00bb8000 	.word	0x00bb8000
34185ecc:	003d0900 	.word	0x003d0900
34185ed0:	07011818 	.word	0x07011818
34185ed4:	07031418 	.word	0x07031418
34185ed8:	03d09000 	.word	0x03d09000

34185edc <RCCEx_GetI3CCLKFreq>:
34185edc:	b538      	push	{r3, r4, r5, lr}
34185ede:	2307      	movs	r3, #7
34185ee0:	4a46      	ldr	r2, [pc, #280]	@ (34185ffc <RCCEx_GetI3CCLKFreq+0x120>)
34185ee2:	f3c0 2104 	ubfx	r1, r0, #8, #5
34185ee6:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
34185eea:	408b      	lsls	r3, r1
34185eec:	402b      	ands	r3, r5
34185eee:	4c44      	ldr	r4, [pc, #272]	@ (34186000 <RCCEx_GetI3CCLKFreq+0x124>)
34185ef0:	40cb      	lsrs	r3, r1
34185ef2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185ef6:	42a0      	cmp	r0, r4
34185ef8:	d062      	beq.n	34185fc0 <RCCEx_GetI3CCLKFreq+0xe4>
34185efa:	d81b      	bhi.n	34185f34 <RCCEx_GetI3CCLKFreq+0x58>
34185efc:	4b41      	ldr	r3, [pc, #260]	@ (34186004 <RCCEx_GetI3CCLKFreq+0x128>)
34185efe:	4298      	cmp	r0, r3
34185f00:	d05a      	beq.n	34185fb8 <RCCEx_GetI3CCLKFreq+0xdc>
34185f02:	d831      	bhi.n	34185f68 <RCCEx_GetI3CCLKFreq+0x8c>
34185f04:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f08:	4298      	cmp	r0, r3
34185f0a:	d007      	beq.n	34185f1c <RCCEx_GetI3CCLKFreq+0x40>
34185f0c:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34185f10:	4298      	cmp	r0, r3
34185f12:	d051      	beq.n	34185fb8 <RCCEx_GetI3CCLKFreq+0xdc>
34185f14:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f18:	4298      	cmp	r0, r3
34185f1a:	d114      	bne.n	34185f46 <RCCEx_GetI3CCLKFreq+0x6a>
34185f1c:	f7fc fdce 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34185f20:	4b36      	ldr	r3, [pc, #216]	@ (34185ffc <RCCEx_GetI3CCLKFreq+0x120>)
34185f22:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185f24:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185f26:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185f2a:	f003 0307 	and.w	r3, r3, #7
34185f2e:	40d0      	lsrs	r0, r2
34185f30:	40d8      	lsrs	r0, r3
34185f32:	bd38      	pop	{r3, r4, r5, pc}
34185f34:	4b34      	ldr	r3, [pc, #208]	@ (34186008 <RCCEx_GetI3CCLKFreq+0x12c>)
34185f36:	4298      	cmp	r0, r3
34185f38:	d00f      	beq.n	34185f5a <RCCEx_GetI3CCLKFreq+0x7e>
34185f3a:	d906      	bls.n	34185f4a <RCCEx_GetI3CCLKFreq+0x6e>
34185f3c:	4b33      	ldr	r3, [pc, #204]	@ (3418600c <RCCEx_GetI3CCLKFreq+0x130>)
34185f3e:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185f42:	4298      	cmp	r0, r3
34185f44:	d02e      	beq.n	34185fa4 <RCCEx_GetI3CCLKFreq+0xc8>
34185f46:	2000      	movs	r0, #0
34185f48:	bd38      	pop	{r3, r4, r5, pc}
34185f4a:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f4e:	4298      	cmp	r0, r3
34185f50:	d036      	beq.n	34185fc0 <RCCEx_GetI3CCLKFreq+0xe4>
34185f52:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34185f56:	4298      	cmp	r0, r3
34185f58:	d1f5      	bne.n	34185f46 <RCCEx_GetI3CCLKFreq+0x6a>
34185f5a:	4b28      	ldr	r3, [pc, #160]	@ (34185ffc <RCCEx_GetI3CCLKFreq+0x120>)
34185f5c:	6858      	ldr	r0, [r3, #4]
34185f5e:	f010 0004 	ands.w	r0, r0, #4
34185f62:	bf18      	it	ne
34185f64:	482a      	ldrne	r0, [pc, #168]	@ (34186010 <RCCEx_GetI3CCLKFreq+0x134>)
34185f66:	bd38      	pop	{r3, r4, r5, pc}
34185f68:	4b2a      	ldr	r3, [pc, #168]	@ (34186014 <RCCEx_GetI3CCLKFreq+0x138>)
34185f6a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185f6e:	4298      	cmp	r0, r3
34185f70:	d1e9      	bne.n	34185f46 <RCCEx_GetI3CCLKFreq+0x6a>
34185f72:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
34185f76:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185f7a:	d0da      	beq.n	34185f32 <RCCEx_GetI3CCLKFreq+0x56>
34185f7c:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
34185f80:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
34185f84:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185f88:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185f8c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185f90:	f100 0401 	add.w	r4, r0, #1
34185f94:	d02c      	beq.n	34185ff0 <RCCEx_GetI3CCLKFreq+0x114>
34185f96:	d823      	bhi.n	34185fe0 <RCCEx_GetI3CCLKFreq+0x104>
34185f98:	b1eb      	cbz	r3, 34185fd6 <RCCEx_GetI3CCLKFreq+0xfa>
34185f9a:	f7fe fecf 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34185f9e:	fbb0 f0f4 	udiv	r0, r0, r4
34185fa2:	bd38      	pop	{r3, r4, r5, pc}
34185fa4:	6850      	ldr	r0, [r2, #4]
34185fa6:	f010 0008 	ands.w	r0, r0, #8
34185faa:	d0c2      	beq.n	34185f32 <RCCEx_GetI3CCLKFreq+0x56>
34185fac:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185fae:	481a      	ldr	r0, [pc, #104]	@ (34186018 <RCCEx_GetI3CCLKFreq+0x13c>)
34185fb0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185fb4:	40d8      	lsrs	r0, r3
34185fb6:	bd38      	pop	{r3, r4, r5, pc}
34185fb8:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34185fbc:	f7ff b8ec 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185fc0:	4b0e      	ldr	r3, [pc, #56]	@ (34185ffc <RCCEx_GetI3CCLKFreq+0x120>)
34185fc2:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185fc6:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185fca:	d0b2      	beq.n	34185f32 <RCCEx_GetI3CCLKFreq+0x56>
34185fcc:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185fd0:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185fd4:	e7d6      	b.n	34185f84 <RCCEx_GetI3CCLKFreq+0xa8>
34185fd6:	f7fe fdf7 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34185fda:	fbb0 f0f4 	udiv	r0, r0, r4
34185fde:	bd38      	pop	{r3, r4, r5, pc}
34185fe0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185fe4:	d1af      	bne.n	34185f46 <RCCEx_GetI3CCLKFreq+0x6a>
34185fe6:	f7ff f81d 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34185fea:	fbb0 f0f4 	udiv	r0, r0, r4
34185fee:	bd38      	pop	{r3, r4, r5, pc}
34185ff0:	f7fe ff5e 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34185ff4:	fbb0 f0f4 	udiv	r0, r0, r4
34185ff8:	bd38      	pop	{r3, r4, r5, pc}
34185ffa:	bf00      	nop
34185ffc:	56028000 	.word	0x56028000
34186000:	0703100c 	.word	0x0703100c
34186004:	0701140c 	.word	0x0701140c
34186008:	0704140c 	.word	0x0704140c
3418600c:	0705100c 	.word	0x0705100c
34186010:	003d0900 	.word	0x003d0900
34186014:	0702100c 	.word	0x0702100c
34186018:	03d09000 	.word	0x03d09000

3418601c <RCCEx_GetSDMMCCLKFreq>:
3418601c:	b538      	push	{r3, r4, r5, lr}
3418601e:	2303      	movs	r3, #3
34186020:	4c33      	ldr	r4, [pc, #204]	@ (341860f0 <RCCEx_GetSDMMCCLKFreq+0xd4>)
34186022:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186026:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
3418602a:	4093      	lsls	r3, r2
3418602c:	402b      	ands	r3, r5
3418602e:	4931      	ldr	r1, [pc, #196]	@ (341860f4 <RCCEx_GetSDMMCCLKFreq+0xd8>)
34186030:	40d3      	lsrs	r3, r2
34186032:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186036:	4288      	cmp	r0, r1
34186038:	d015      	beq.n	34186066 <RCCEx_GetSDMMCCLKFreq+0x4a>
3418603a:	d80b      	bhi.n	34186054 <RCCEx_GetSDMMCCLKFreq+0x38>
3418603c:	4b2e      	ldr	r3, [pc, #184]	@ (341860f8 <RCCEx_GetSDMMCCLKFreq+0xdc>)
3418603e:	4298      	cmp	r0, r3
34186040:	d026      	beq.n	34186090 <RCCEx_GetSDMMCCLKFreq+0x74>
34186042:	d822      	bhi.n	3418608a <RCCEx_GetSDMMCCLKFreq+0x6e>
34186044:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186048:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418604c:	4298      	cmp	r0, r3
3418604e:	d015      	beq.n	3418607c <RCCEx_GetSDMMCCLKFreq+0x60>
34186050:	2000      	movs	r0, #0
34186052:	bd38      	pop	{r3, r4, r5, pc}
34186054:	4b29      	ldr	r3, [pc, #164]	@ (341860fc <RCCEx_GetSDMMCCLKFreq+0xe0>)
34186056:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
3418605a:	429a      	cmp	r2, r3
3418605c:	d01c      	beq.n	34186098 <RCCEx_GetSDMMCCLKFreq+0x7c>
3418605e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186062:	4298      	cmp	r0, r3
34186064:	d1f4      	bne.n	34186050 <RCCEx_GetSDMMCCLKFreq+0x34>
34186066:	4b22      	ldr	r3, [pc, #136]	@ (341860f0 <RCCEx_GetSDMMCCLKFreq+0xd4>)
34186068:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418606c:	f010 0008 	ands.w	r0, r0, #8
34186070:	d0ef      	beq.n	34186052 <RCCEx_GetSDMMCCLKFreq+0x36>
34186072:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34186076:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
3418607a:	e016      	b.n	341860aa <RCCEx_GetSDMMCCLKFreq+0x8e>
3418607c:	f7fc fd1e 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186080:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186082:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186086:	40d8      	lsrs	r0, r3
34186088:	bd38      	pop	{r3, r4, r5, pc}
3418608a:	4b1d      	ldr	r3, [pc, #116]	@ (34186100 <RCCEx_GetSDMMCCLKFreq+0xe4>)
3418608c:	4298      	cmp	r0, r3
3418608e:	d1df      	bne.n	34186050 <RCCEx_GetSDMMCCLKFreq+0x34>
34186090:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186094:	f7ff b880 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186098:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
3418609c:	f010 0010 	ands.w	r0, r0, #16
341860a0:	d0d7      	beq.n	34186052 <RCCEx_GetSDMMCCLKFreq+0x36>
341860a2:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
341860a6:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
341860aa:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341860ae:	f3c0 4007 	ubfx	r0, r0, #16, #8
341860b2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341860b6:	f100 0401 	add.w	r4, r0, #1
341860ba:	d013      	beq.n	341860e4 <RCCEx_GetSDMMCCLKFreq+0xc8>
341860bc:	d805      	bhi.n	341860ca <RCCEx_GetSDMMCCLKFreq+0xae>
341860be:	b163      	cbz	r3, 341860da <RCCEx_GetSDMMCCLKFreq+0xbe>
341860c0:	f7fe fe3c 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
341860c4:	fbb0 f0f4 	udiv	r0, r0, r4
341860c8:	bd38      	pop	{r3, r4, r5, pc}
341860ca:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341860ce:	d1bf      	bne.n	34186050 <RCCEx_GetSDMMCCLKFreq+0x34>
341860d0:	f7fe ffa8 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341860d4:	fbb0 f0f4 	udiv	r0, r0, r4
341860d8:	bd38      	pop	{r3, r4, r5, pc}
341860da:	f7fe fd75 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
341860de:	fbb0 f0f4 	udiv	r0, r0, r4
341860e2:	bd38      	pop	{r3, r4, r5, pc}
341860e4:	f7fe fee4 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341860e8:	fbb0 f0f4 	udiv	r0, r0, r4
341860ec:	bd38      	pop	{r3, r4, r5, pc}
341860ee:	bf00      	nop
341860f0:	56028000 	.word	0x56028000
341860f4:	0302001c 	.word	0x0302001c
341860f8:	0301001c 	.word	0x0301001c
341860fc:	0303001c 	.word	0x0303001c
34186100:	0301041c 	.word	0x0301041c

34186104 <RCCEx_GetI2CCLKFreq>:
34186104:	2307      	movs	r3, #7
34186106:	4a5f      	ldr	r2, [pc, #380]	@ (34186284 <RCCEx_GetI2CCLKFreq+0x180>)
34186108:	b510      	push	{r4, lr}
3418610a:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
3418610e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186112:	4093      	lsls	r3, r2
34186114:	4023      	ands	r3, r4
34186116:	495c      	ldr	r1, [pc, #368]	@ (34186288 <RCCEx_GetI2CCLKFreq+0x184>)
34186118:	40d3      	lsrs	r3, r2
3418611a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418611e:	4288      	cmp	r0, r1
34186120:	d026      	beq.n	34186170 <RCCEx_GetI2CCLKFreq+0x6c>
34186122:	d814      	bhi.n	3418614e <RCCEx_GetI2CCLKFreq+0x4a>
34186124:	4b59      	ldr	r3, [pc, #356]	@ (3418628c <RCCEx_GetI2CCLKFreq+0x188>)
34186126:	4298      	cmp	r0, r3
34186128:	d06f      	beq.n	3418620a <RCCEx_GetI2CCLKFreq+0x106>
3418612a:	d843      	bhi.n	341861b4 <RCCEx_GetI2CCLKFreq+0xb0>
3418612c:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186130:	4298      	cmp	r0, r3
34186132:	d07a      	beq.n	3418622a <RCCEx_GetI2CCLKFreq+0x126>
34186134:	d864      	bhi.n	34186200 <RCCEx_GetI2CCLKFreq+0xfc>
34186136:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
3418613a:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
3418613e:	429a      	cmp	r2, r3
34186140:	d073      	beq.n	3418622a <RCCEx_GetI2CCLKFreq+0x126>
34186142:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186146:	4298      	cmp	r0, r3
34186148:	d06f      	beq.n	3418622a <RCCEx_GetI2CCLKFreq+0x126>
3418614a:	2000      	movs	r0, #0
3418614c:	bd10      	pop	{r4, pc}
3418614e:	4b50      	ldr	r3, [pc, #320]	@ (34186290 <RCCEx_GetI2CCLKFreq+0x18c>)
34186150:	4298      	cmp	r0, r3
34186152:	d063      	beq.n	3418621c <RCCEx_GetI2CCLKFreq+0x118>
34186154:	d817      	bhi.n	34186186 <RCCEx_GetI2CCLKFreq+0x82>
34186156:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
3418615a:	4298      	cmp	r0, r3
3418615c:	d008      	beq.n	34186170 <RCCEx_GetI2CCLKFreq+0x6c>
3418615e:	d858      	bhi.n	34186212 <RCCEx_GetI2CCLKFreq+0x10e>
34186160:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186164:	4298      	cmp	r0, r3
34186166:	d003      	beq.n	34186170 <RCCEx_GetI2CCLKFreq+0x6c>
34186168:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418616c:	4298      	cmp	r0, r3
3418616e:	d1ec      	bne.n	3418614a <RCCEx_GetI2CCLKFreq+0x46>
34186170:	4b44      	ldr	r3, [pc, #272]	@ (34186284 <RCCEx_GetI2CCLKFreq+0x180>)
34186172:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186176:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
3418617a:	d0e7      	beq.n	3418614c <RCCEx_GetI2CCLKFreq+0x48>
3418617c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186180:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186184:	e02c      	b.n	341861e0 <RCCEx_GetI2CCLKFreq+0xdc>
34186186:	4b43      	ldr	r3, [pc, #268]	@ (34186294 <RCCEx_GetI2CCLKFreq+0x190>)
34186188:	4298      	cmp	r0, r3
3418618a:	d008      	beq.n	3418619e <RCCEx_GetI2CCLKFreq+0x9a>
3418618c:	d859      	bhi.n	34186242 <RCCEx_GetI2CCLKFreq+0x13e>
3418618e:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186192:	4298      	cmp	r0, r3
34186194:	d042      	beq.n	3418621c <RCCEx_GetI2CCLKFreq+0x118>
34186196:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
3418619a:	4298      	cmp	r0, r3
3418619c:	d1d5      	bne.n	3418614a <RCCEx_GetI2CCLKFreq+0x46>
3418619e:	4b39      	ldr	r3, [pc, #228]	@ (34186284 <RCCEx_GetI2CCLKFreq+0x180>)
341861a0:	6858      	ldr	r0, [r3, #4]
341861a2:	f010 0008 	ands.w	r0, r0, #8
341861a6:	d0d1      	beq.n	3418614c <RCCEx_GetI2CCLKFreq+0x48>
341861a8:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341861aa:	483b      	ldr	r0, [pc, #236]	@ (34186298 <RCCEx_GetI2CCLKFreq+0x194>)
341861ac:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341861b0:	40d8      	lsrs	r0, r3
341861b2:	bd10      	pop	{r4, pc}
341861b4:	4b39      	ldr	r3, [pc, #228]	@ (3418629c <RCCEx_GetI2CCLKFreq+0x198>)
341861b6:	4298      	cmp	r0, r3
341861b8:	d008      	beq.n	341861cc <RCCEx_GetI2CCLKFreq+0xc8>
341861ba:	d849      	bhi.n	34186250 <RCCEx_GetI2CCLKFreq+0x14c>
341861bc:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
341861c0:	4298      	cmp	r0, r3
341861c2:	d022      	beq.n	3418620a <RCCEx_GetI2CCLKFreq+0x106>
341861c4:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
341861c8:	4298      	cmp	r0, r3
341861ca:	d1be      	bne.n	3418614a <RCCEx_GetI2CCLKFreq+0x46>
341861cc:	4b2d      	ldr	r3, [pc, #180]	@ (34186284 <RCCEx_GetI2CCLKFreq+0x180>)
341861ce:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341861d2:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
341861d6:	d0b9      	beq.n	3418614c <RCCEx_GetI2CCLKFreq+0x48>
341861d8:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
341861dc:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
341861e0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341861e4:	f3c0 4007 	ubfx	r0, r0, #16, #8
341861e8:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341861ec:	f100 0401 	add.w	r4, r0, #1
341861f0:	d043      	beq.n	3418627a <RCCEx_GetI2CCLKFreq+0x176>
341861f2:	d839      	bhi.n	34186268 <RCCEx_GetI2CCLKFreq+0x164>
341861f4:	b39b      	cbz	r3, 3418625e <RCCEx_GetI2CCLKFreq+0x15a>
341861f6:	f7fe fda1 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
341861fa:	fbb0 f0f4 	udiv	r0, r0, r4
341861fe:	bd10      	pop	{r4, pc}
34186200:	4b27      	ldr	r3, [pc, #156]	@ (341862a0 <RCCEx_GetI2CCLKFreq+0x19c>)
34186202:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186206:	4298      	cmp	r0, r3
34186208:	d19f      	bne.n	3418614a <RCCEx_GetI2CCLKFreq+0x46>
3418620a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418620e:	f7fe bfc3 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186212:	4b24      	ldr	r3, [pc, #144]	@ (341862a4 <RCCEx_GetI2CCLKFreq+0x1a0>)
34186214:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186218:	4298      	cmp	r0, r3
3418621a:	d196      	bne.n	3418614a <RCCEx_GetI2CCLKFreq+0x46>
3418621c:	4b19      	ldr	r3, [pc, #100]	@ (34186284 <RCCEx_GetI2CCLKFreq+0x180>)
3418621e:	6858      	ldr	r0, [r3, #4]
34186220:	f010 0004 	ands.w	r0, r0, #4
34186224:	bf18      	it	ne
34186226:	4820      	ldrne	r0, [pc, #128]	@ (341862a8 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186228:	bd10      	pop	{r4, pc}
3418622a:	f7fc fc47 	bl	34182abc <HAL_RCC_GetSysClockFreq>
3418622e:	4b15      	ldr	r3, [pc, #84]	@ (34186284 <RCCEx_GetI2CCLKFreq+0x180>)
34186230:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186232:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186234:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186238:	f003 0307 	and.w	r3, r3, #7
3418623c:	40d0      	lsrs	r0, r2
3418623e:	40d8      	lsrs	r0, r3
34186240:	bd10      	pop	{r4, pc}
34186242:	4b1a      	ldr	r3, [pc, #104]	@ (341862ac <RCCEx_GetI2CCLKFreq+0x1a8>)
34186244:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186248:	4298      	cmp	r0, r3
3418624a:	f47f af7e 	bne.w	3418614a <RCCEx_GetI2CCLKFreq+0x46>
3418624e:	e7a6      	b.n	3418619e <RCCEx_GetI2CCLKFreq+0x9a>
34186250:	4b17      	ldr	r3, [pc, #92]	@ (341862b0 <RCCEx_GetI2CCLKFreq+0x1ac>)
34186252:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186256:	4298      	cmp	r0, r3
34186258:	f47f af77 	bne.w	3418614a <RCCEx_GetI2CCLKFreq+0x46>
3418625c:	e7b6      	b.n	341861cc <RCCEx_GetI2CCLKFreq+0xc8>
3418625e:	f7fe fcb3 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34186262:	fbb0 f0f4 	udiv	r0, r0, r4
34186266:	bd10      	pop	{r4, pc}
34186268:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418626c:	f47f af6d 	bne.w	3418614a <RCCEx_GetI2CCLKFreq+0x46>
34186270:	f7fe fed8 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34186274:	fbb0 f0f4 	udiv	r0, r0, r4
34186278:	bd10      	pop	{r4, pc}
3418627a:	f7fe fe19 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
3418627e:	fbb0 f0f4 	udiv	r0, r0, r4
34186282:	bd10      	pop	{r4, pc}
34186284:	56028000 	.word	0x56028000
34186288:	0703000c 	.word	0x0703000c
3418628c:	0701080c 	.word	0x0701080c
34186290:	0704080c 	.word	0x0704080c
34186294:	0705040c 	.word	0x0705040c
34186298:	03d09000 	.word	0x03d09000
3418629c:	0702040c 	.word	0x0702040c
341862a0:	0701000c 	.word	0x0701000c
341862a4:	0704000c 	.word	0x0704000c
341862a8:	003d0900 	.word	0x003d0900
341862ac:	0705080c 	.word	0x0705080c
341862b0:	0702080c 	.word	0x0702080c

341862b4 <RCCEx_GetLPTIMCLKFreq>:
341862b4:	b538      	push	{r3, r4, r5, lr}
341862b6:	2307      	movs	r3, #7
341862b8:	4c73      	ldr	r4, [pc, #460]	@ (34186488 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
341862ba:	f3c0 2204 	ubfx	r2, r0, #8, #5
341862be:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
341862c2:	4093      	lsls	r3, r2
341862c4:	402b      	ands	r3, r5
341862c6:	4971      	ldr	r1, [pc, #452]	@ (3418648c <RCCEx_GetLPTIMCLKFreq+0x1d8>)
341862c8:	40d3      	lsrs	r3, r2
341862ca:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341862ce:	4288      	cmp	r0, r1
341862d0:	d02e      	beq.n	34186330 <RCCEx_GetLPTIMCLKFreq+0x7c>
341862d2:	d812      	bhi.n	341862fa <RCCEx_GetLPTIMCLKFreq+0x46>
341862d4:	4b6e      	ldr	r3, [pc, #440]	@ (34186490 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
341862d6:	4298      	cmp	r0, r3
341862d8:	d076      	beq.n	341863c8 <RCCEx_GetLPTIMCLKFreq+0x114>
341862da:	d846      	bhi.n	3418636a <RCCEx_GetLPTIMCLKFreq+0xb6>
341862dc:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341862e0:	4298      	cmp	r0, r3
341862e2:	d17d      	bne.n	341863e0 <RCCEx_GetLPTIMCLKFreq+0x12c>
341862e4:	f7fc fbea 	bl	34182abc <HAL_RCC_GetSysClockFreq>
341862e8:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341862ea:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341862ec:	f3c2 5202 	ubfx	r2, r2, #20, #3
341862f0:	40d0      	lsrs	r0, r2
341862f2:	f003 0307 	and.w	r3, r3, #7
341862f6:	40d8      	lsrs	r0, r3
341862f8:	bd38      	pop	{r3, r4, r5, pc}
341862fa:	4b66      	ldr	r3, [pc, #408]	@ (34186494 <RCCEx_GetLPTIMCLKFreq+0x1e0>)
341862fc:	4298      	cmp	r0, r3
341862fe:	f000 809a 	beq.w	34186436 <RCCEx_GetLPTIMCLKFreq+0x182>
34186302:	d846      	bhi.n	34186392 <RCCEx_GetLPTIMCLKFreq+0xde>
34186304:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186308:	4298      	cmp	r0, r3
3418630a:	f000 808e 	beq.w	3418642a <RCCEx_GetLPTIMCLKFreq+0x176>
3418630e:	f200 8081 	bhi.w	34186414 <RCCEx_GetLPTIMCLKFreq+0x160>
34186312:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186316:	4298      	cmp	r0, r3
34186318:	f000 8087 	beq.w	3418642a <RCCEx_GetLPTIMCLKFreq+0x176>
3418631c:	f200 809c 	bhi.w	34186458 <RCCEx_GetLPTIMCLKFreq+0x1a4>
34186320:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186324:	4298      	cmp	r0, r3
34186326:	d003      	beq.n	34186330 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186328:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418632c:	4298      	cmp	r0, r3
3418632e:	d13f      	bne.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186330:	4b55      	ldr	r3, [pc, #340]	@ (34186488 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186332:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186336:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
3418633a:	d0dd      	beq.n	341862f8 <RCCEx_GetLPTIMCLKFreq+0x44>
3418633c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186340:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186344:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186348:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418634c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186350:	f100 0401 	add.w	r4, r0, #1
34186354:	f000 8092 	beq.w	3418647c <RCCEx_GetLPTIMCLKFreq+0x1c8>
34186358:	d876      	bhi.n	34186448 <RCCEx_GetLPTIMCLKFreq+0x194>
3418635a:	2b00      	cmp	r3, #0
3418635c:	f000 8089 	beq.w	34186472 <RCCEx_GetLPTIMCLKFreq+0x1be>
34186360:	f7fe fcec 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186364:	fbb0 f0f4 	udiv	r0, r0, r4
34186368:	bd38      	pop	{r3, r4, r5, pc}
3418636a:	4b4b      	ldr	r3, [pc, #300]	@ (34186498 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
3418636c:	4298      	cmp	r0, r3
3418636e:	d00c      	beq.n	3418638a <RCCEx_GetLPTIMCLKFreq+0xd6>
34186370:	d920      	bls.n	341863b4 <RCCEx_GetLPTIMCLKFreq+0x100>
34186372:	4b4a      	ldr	r3, [pc, #296]	@ (3418649c <RCCEx_GetLPTIMCLKFreq+0x1e8>)
34186374:	4298      	cmp	r0, r3
34186376:	d0db      	beq.n	34186330 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186378:	d872      	bhi.n	34186460 <RCCEx_GetLPTIMCLKFreq+0x1ac>
3418637a:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
3418637e:	4298      	cmp	r0, r3
34186380:	d003      	beq.n	3418638a <RCCEx_GetLPTIMCLKFreq+0xd6>
34186382:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186386:	4298      	cmp	r0, r3
34186388:	d112      	bne.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418638a:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418638e:	f7fe bf03 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186392:	4b43      	ldr	r3, [pc, #268]	@ (341864a0 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
34186394:	4298      	cmp	r0, r3
34186396:	d035      	beq.n	34186404 <RCCEx_GetLPTIMCLKFreq+0x150>
34186398:	d82b      	bhi.n	341863f2 <RCCEx_GetLPTIMCLKFreq+0x13e>
3418639a:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
3418639e:	4298      	cmp	r0, r3
341863a0:	d049      	beq.n	34186436 <RCCEx_GetLPTIMCLKFreq+0x182>
341863a2:	d862      	bhi.n	3418646a <RCCEx_GetLPTIMCLKFreq+0x1b6>
341863a4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341863a8:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341863ac:	4298      	cmp	r0, r3
341863ae:	d042      	beq.n	34186436 <RCCEx_GetLPTIMCLKFreq+0x182>
341863b0:	2000      	movs	r0, #0
341863b2:	bd38      	pop	{r3, r4, r5, pc}
341863b4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341863b8:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341863bc:	429a      	cmp	r2, r3
341863be:	d0e4      	beq.n	3418638a <RCCEx_GetLPTIMCLKFreq+0xd6>
341863c0:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
341863c4:	4298      	cmp	r0, r3
341863c6:	d1f3      	bne.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
341863c8:	f7fc fb78 	bl	34182abc <HAL_RCC_GetSysClockFreq>
341863cc:	4b2e      	ldr	r3, [pc, #184]	@ (34186488 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
341863ce:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341863d0:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341863d2:	f3c2 5202 	ubfx	r2, r2, #20, #3
341863d6:	f3c3 3302 	ubfx	r3, r3, #12, #3
341863da:	40d0      	lsrs	r0, r2
341863dc:	40d8      	lsrs	r0, r3
341863de:	bd38      	pop	{r3, r4, r5, pc}
341863e0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341863e4:	4298      	cmp	r0, r3
341863e6:	d0ef      	beq.n	341863c8 <RCCEx_GetLPTIMCLKFreq+0x114>
341863e8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341863ec:	4298      	cmp	r0, r3
341863ee:	d0eb      	beq.n	341863c8 <RCCEx_GetLPTIMCLKFreq+0x114>
341863f0:	e7de      	b.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
341863f2:	4b2c      	ldr	r3, [pc, #176]	@ (341864a4 <RCCEx_GetLPTIMCLKFreq+0x1f0>)
341863f4:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341863f8:	429a      	cmp	r2, r3
341863fa:	d003      	beq.n	34186404 <RCCEx_GetLPTIMCLKFreq+0x150>
341863fc:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186400:	4298      	cmp	r0, r3
34186402:	d1d5      	bne.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186404:	f7fc fb5a 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186408:	4b1f      	ldr	r3, [pc, #124]	@ (34186488 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
3418640a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418640c:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186410:	40d8      	lsrs	r0, r3
34186412:	bd38      	pop	{r3, r4, r5, pc}
34186414:	4b24      	ldr	r3, [pc, #144]	@ (341864a8 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
34186416:	4298      	cmp	r0, r3
34186418:	d007      	beq.n	3418642a <RCCEx_GetLPTIMCLKFreq+0x176>
3418641a:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
3418641e:	4298      	cmp	r0, r3
34186420:	d009      	beq.n	34186436 <RCCEx_GetLPTIMCLKFreq+0x182>
34186422:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186426:	4298      	cmp	r0, r3
34186428:	d1c2      	bne.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418642a:	4b17      	ldr	r3, [pc, #92]	@ (34186488 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
3418642c:	6858      	ldr	r0, [r3, #4]
3418642e:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186432:	03c0      	lsls	r0, r0, #15
34186434:	bd38      	pop	{r3, r4, r5, pc}
34186436:	4b14      	ldr	r3, [pc, #80]	@ (34186488 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186438:	685b      	ldr	r3, [r3, #4]
3418643a:	f013 0f01 	tst.w	r3, #1
3418643e:	bf14      	ite	ne
34186440:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186444:	2000      	moveq	r0, #0
34186446:	bd38      	pop	{r3, r4, r5, pc}
34186448:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418644c:	d1b0      	bne.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418644e:	f7fe fde9 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34186452:	fbb0 f0f4 	udiv	r0, r0, r4
34186456:	bd38      	pop	{r3, r4, r5, pc}
34186458:	4b14      	ldr	r3, [pc, #80]	@ (341864ac <RCCEx_GetLPTIMCLKFreq+0x1f8>)
3418645a:	4298      	cmp	r0, r3
3418645c:	d0e5      	beq.n	3418642a <RCCEx_GetLPTIMCLKFreq+0x176>
3418645e:	e7a7      	b.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186460:	4b13      	ldr	r3, [pc, #76]	@ (341864b0 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
34186462:	4298      	cmp	r0, r3
34186464:	f43f af64 	beq.w	34186330 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186468:	e7a2      	b.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418646a:	4b12      	ldr	r3, [pc, #72]	@ (341864b4 <RCCEx_GetLPTIMCLKFreq+0x200>)
3418646c:	4298      	cmp	r0, r3
3418646e:	d0c9      	beq.n	34186404 <RCCEx_GetLPTIMCLKFreq+0x150>
34186470:	e79e      	b.n	341863b0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186472:	f7fe fba9 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34186476:	fbb0 f0f4 	udiv	r0, r0, r4
3418647a:	bd38      	pop	{r3, r4, r5, pc}
3418647c:	f7fe fd18 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34186480:	fbb0 f0f4 	udiv	r0, r0, r4
34186484:	bd38      	pop	{r3, r4, r5, pc}
34186486:	bf00      	nop
34186488:	56028000 	.word	0x56028000
3418648c:	0702102c 	.word	0x0702102c
34186490:	0700142c 	.word	0x0700142c
34186494:	07040c2c 	.word	0x07040c2c
34186498:	0701102c 	.word	0x0701102c
3418649c:	0702082c 	.word	0x0702082c
341864a0:	07050c2c 	.word	0x07050c2c
341864a4:	0705102c 	.word	0x0705102c
341864a8:	0703182c 	.word	0x0703182c
341864ac:	07030c2c 	.word	0x07030c2c
341864b0:	07020c2c 	.word	0x07020c2c
341864b4:	0705082c 	.word	0x0705082c

341864b8 <HAL_RCCEx_GetPeriphCLKFreq>:
341864b8:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
341864bc:	430b      	orrs	r3, r1
341864be:	f000 840d 	beq.w	34186cdc <HAL_RCCEx_GetPeriphCLKFreq+0x824>
341864c2:	4bc2      	ldr	r3, [pc, #776]	@ (341867cc <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
341864c4:	4298      	cmp	r0, r3
341864c6:	f171 0300 	sbcs.w	r3, r1, #0
341864ca:	d333      	bcc.n	34186534 <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
341864cc:	2300      	movs	r3, #0
341864ce:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
341864d2:	4291      	cmp	r1, r2
341864d4:	bf08      	it	eq
341864d6:	4298      	cmpeq	r0, r3
341864d8:	f000 8357 	beq.w	34186b8a <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
341864dc:	4283      	cmp	r3, r0
341864de:	418a      	sbcs	r2, r1
341864e0:	d374      	bcc.n	341865cc <HAL_RCCEx_GetPeriphCLKFreq+0x114>
341864e2:	2210      	movs	r2, #16
341864e4:	4291      	cmp	r1, r2
341864e6:	bf08      	it	eq
341864e8:	4298      	cmpeq	r0, r3
341864ea:	f000 83f4 	beq.w	34186cd6 <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
341864ee:	4283      	cmp	r3, r0
341864f0:	418a      	sbcs	r2, r1
341864f2:	f080 80d2 	bcs.w	3418669a <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
341864f6:	f44f 7200 	mov.w	r2, #512	@ 0x200
341864fa:	4291      	cmp	r1, r2
341864fc:	bf08      	it	eq
341864fe:	4298      	cmpeq	r0, r3
34186500:	f000 83f7 	beq.w	34186cf2 <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
34186504:	4283      	cmp	r3, r0
34186506:	418a      	sbcs	r2, r1
34186508:	f0c0 81b6 	bcc.w	34186878 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
3418650c:	2940      	cmp	r1, #64	@ 0x40
3418650e:	bf08      	it	eq
34186510:	4298      	cmpeq	r0, r3
34186512:	f000 814d 	beq.w	341867b0 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
34186516:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
3418651a:	bf08      	it	eq
3418651c:	4298      	cmpeq	r0, r3
3418651e:	f000 8376 	beq.w	34186c0e <HAL_RCCEx_GetPeriphCLKFreq+0x756>
34186522:	2300      	movs	r3, #0
34186524:	2920      	cmp	r1, #32
34186526:	bf08      	it	eq
34186528:	4298      	cmpeq	r0, r3
3418652a:	f040 83e9 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418652e:	48a8      	ldr	r0, [pc, #672]	@ (341867d0 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186530:	f7ff baa8 	b.w	34185a84 <RCCEx_GetSPICLKFreq>
34186534:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
34186538:	430b      	orrs	r3, r1
3418653a:	f000 8399 	beq.w	34186c70 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
3418653e:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
34186542:	f171 0300 	sbcs.w	r3, r1, #0
34186546:	b510      	push	{r4, lr}
34186548:	d26b      	bcs.n	34186622 <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
3418654a:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
3418654e:	430b      	orrs	r3, r1
34186550:	f000 8391 	beq.w	34186c76 <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
34186554:	f240 2301 	movw	r3, #513	@ 0x201
34186558:	4298      	cmp	r0, r3
3418655a:	f171 0300 	sbcs.w	r3, r1, #0
3418655e:	f0c0 808a 	bcc.w	34186676 <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
34186562:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
34186566:	430b      	orrs	r3, r1
34186568:	f000 8349 	beq.w	34186bfe <HAL_RCCEx_GetPeriphCLKFreq+0x746>
3418656c:	f242 0301 	movw	r3, #8193	@ 0x2001
34186570:	4298      	cmp	r0, r3
34186572:	f171 0300 	sbcs.w	r3, r1, #0
34186576:	f080 815d 	bcs.w	34186834 <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
3418657a:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
3418657e:	430b      	orrs	r3, r1
34186580:	f000 8144 	beq.w	3418680c <HAL_RCCEx_GetPeriphCLKFreq+0x354>
34186584:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
34186588:	430b      	orrs	r3, r1
3418658a:	f000 8333 	beq.w	34186bf4 <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
3418658e:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
34186592:	4308      	orrs	r0, r1
34186594:	bf18      	it	ne
34186596:	2000      	movne	r0, #0
34186598:	d117      	bne.n	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418659a:	4c8e      	ldr	r4, [pc, #568]	@ (341867d4 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
3418659c:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
341865a0:	f003 0303 	and.w	r3, r3, #3
341865a4:	2b02      	cmp	r3, #2
341865a6:	f000 84ba 	beq.w	34186f1e <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
341865aa:	2b03      	cmp	r3, #3
341865ac:	f000 8496 	beq.w	34186edc <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
341865b0:	2b01      	cmp	r3, #1
341865b2:	f000 80d9 	beq.w	34186768 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341865b6:	f7fc fa81 	bl	34182abc <HAL_RCC_GetSysClockFreq>
341865ba:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341865bc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341865be:	f3c2 5202 	ubfx	r2, r2, #20, #3
341865c2:	40d0      	lsrs	r0, r2
341865c4:	f003 0307 	and.w	r3, r3, #7
341865c8:	40d8      	lsrs	r0, r3
341865ca:	bd10      	pop	{r4, pc}
341865cc:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
341865d0:	4291      	cmp	r1, r2
341865d2:	bf08      	it	eq
341865d4:	4298      	cmpeq	r0, r3
341865d6:	f000 836b 	beq.w	34186cb0 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
341865da:	4283      	cmp	r3, r0
341865dc:	418a      	sbcs	r2, r1
341865de:	d379      	bcc.n	341866d4 <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
341865e0:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
341865e4:	4291      	cmp	r1, r2
341865e6:	bf08      	it	eq
341865e8:	4298      	cmpeq	r0, r3
341865ea:	f000 830d 	beq.w	34186c08 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
341865ee:	4283      	cmp	r3, r0
341865f0:	418a      	sbcs	r2, r1
341865f2:	f0c0 815d 	bcc.w	341868b0 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
341865f6:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
341865fa:	bf08      	it	eq
341865fc:	4298      	cmpeq	r0, r3
341865fe:	f000 80da 	beq.w	341867b6 <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
34186602:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
34186606:	bf08      	it	eq
34186608:	4298      	cmpeq	r0, r3
3418660a:	f000 836a 	beq.w	34186ce2 <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
3418660e:	2300      	movs	r3, #0
34186610:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
34186614:	bf08      	it	eq
34186616:	4298      	cmpeq	r0, r3
34186618:	f040 8372 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418661c:	486e      	ldr	r0, [pc, #440]	@ (341867d8 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
3418661e:	f7fe bfc5 	b.w	341855ac <RCCEx_GetUSARTCLKFreq>
34186622:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
34186626:	430b      	orrs	r3, r1
34186628:	f000 8301 	beq.w	34186c2e <HAL_RCCEx_GetPeriphCLKFreq+0x776>
3418662c:	4b6b      	ldr	r3, [pc, #428]	@ (341867dc <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
3418662e:	4298      	cmp	r0, r3
34186630:	f171 0300 	sbcs.w	r3, r1, #0
34186634:	d26e      	bcs.n	34186714 <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
34186636:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
3418663a:	430b      	orrs	r3, r1
3418663c:	f000 82a0 	beq.w	34186b80 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
34186640:	4b67      	ldr	r3, [pc, #412]	@ (341867e0 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
34186642:	4298      	cmp	r0, r3
34186644:	f171 0300 	sbcs.w	r3, r1, #0
34186648:	f080 8105 	bcs.w	34186856 <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
3418664c:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
34186650:	430b      	orrs	r3, r1
34186652:	f000 80b3 	beq.w	341867bc <HAL_RCCEx_GetPeriphCLKFreq+0x304>
34186656:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
3418665a:	430b      	orrs	r3, r1
3418665c:	f000 825f 	beq.w	34186b1e <HAL_RCCEx_GetPeriphCLKFreq+0x666>
34186660:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
34186664:	4308      	orrs	r0, r1
34186666:	bf18      	it	ne
34186668:	2000      	movne	r0, #0
3418666a:	d1ae      	bne.n	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418666c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186670:	485c      	ldr	r0, [pc, #368]	@ (341867e4 <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
34186672:	f7ff bc33 	b.w	34185edc <RCCEx_GetI3CCLKFreq>
34186676:	1e43      	subs	r3, r0, #1
34186678:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
3418667c:	2b20      	cmp	r3, #32
3418667e:	f172 0200 	sbcs.w	r2, r2, #0
34186682:	f080 8630 	bcs.w	341872e6 <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
34186686:	3801      	subs	r0, #1
34186688:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
3418668c:	2b20      	cmp	r3, #32
3418668e:	f171 0100 	sbcs.w	r1, r1, #0
34186692:	f0c0 811c 	bcc.w	341868ce <HAL_RCCEx_GetPeriphCLKFreq+0x416>
34186696:	2000      	movs	r0, #0
34186698:	bd10      	pop	{r4, pc}
3418669a:	2202      	movs	r2, #2
3418669c:	4291      	cmp	r1, r2
3418669e:	bf08      	it	eq
341866a0:	4298      	cmpeq	r0, r3
341866a2:	f000 82a4 	beq.w	34186bee <HAL_RCCEx_GetPeriphCLKFreq+0x736>
341866a6:	4283      	cmp	r3, r0
341866a8:	418a      	sbcs	r2, r1
341866aa:	f0c0 80f4 	bcc.w	34186896 <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
341866ae:	4299      	cmp	r1, r3
341866b0:	bf08      	it	eq
341866b2:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
341866b6:	f000 8086 	beq.w	341867c6 <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
341866ba:	2901      	cmp	r1, #1
341866bc:	bf08      	it	eq
341866be:	4298      	cmpeq	r0, r3
341866c0:	f000 82b0 	beq.w	34186c24 <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
341866c4:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
341866c8:	4308      	orrs	r0, r1
341866ca:	f040 8319 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341866ce:	4846      	ldr	r0, [pc, #280]	@ (341867e8 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
341866d0:	f7ff bca4 	b.w	3418601c <RCCEx_GetSDMMCCLKFreq>
341866d4:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
341866d8:	4291      	cmp	r1, r2
341866da:	bf08      	it	eq
341866dc:	4298      	cmpeq	r0, r3
341866de:	f000 82f7 	beq.w	34186cd0 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
341866e2:	4283      	cmp	r3, r0
341866e4:	418a      	sbcs	r2, r1
341866e6:	d354      	bcc.n	34186792 <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
341866e8:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
341866ec:	bf08      	it	eq
341866ee:	4298      	cmpeq	r0, r3
341866f0:	d00d      	beq.n	3418670e <HAL_RCCEx_GetPeriphCLKFreq+0x256>
341866f2:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
341866f6:	bf08      	it	eq
341866f8:	4298      	cmpeq	r0, r3
341866fa:	f040 8301 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341866fe:	4a35      	ldr	r2, [pc, #212]	@ (341867d4 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186700:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34186704:	f3c3 6300 	ubfx	r3, r3, #24, #1
34186708:	2b00      	cmp	r3, #0
3418670a:	f040 82d7 	bne.w	34186cbc <HAL_RCCEx_GetPeriphCLKFreq+0x804>
3418670e:	4837      	ldr	r0, [pc, #220]	@ (341867ec <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
34186710:	f7fe bed0 	b.w	341854b4 <RCCEx_GetOTGPHYCLKFreq>
34186714:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
34186718:	430b      	orrs	r3, r1
3418671a:	f000 823c 	beq.w	34186b96 <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
3418671e:	4b34      	ldr	r3, [pc, #208]	@ (341867f0 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
34186720:	4298      	cmp	r0, r3
34186722:	f171 0300 	sbcs.w	r3, r1, #0
34186726:	d223      	bcs.n	34186770 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
34186728:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
3418672c:	430b      	orrs	r3, r1
3418672e:	f000 81fb 	beq.w	34186b28 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
34186732:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
34186736:	4308      	orrs	r0, r1
34186738:	bf18      	it	ne
3418673a:	2000      	movne	r0, #0
3418673c:	f47f af45 	bne.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186740:	4c24      	ldr	r4, [pc, #144]	@ (341867d4 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186742:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34186746:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
3418674a:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
3418674e:	f000 8579 	beq.w	34187244 <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
34186752:	f200 82fd 	bhi.w	34186d50 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
34186756:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
3418675a:	f000 8539 	beq.w	341871d0 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
3418675e:	f200 84be 	bhi.w	341870de <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
34186762:	2b00      	cmp	r3, #0
34186764:	f000 857b 	beq.w	3418725e <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
34186768:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418676c:	f7fe bd14 	b.w	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186770:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
34186774:	430b      	orrs	r3, r1
34186776:	f000 8223 	beq.w	34186bc0 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
3418677a:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
3418677e:	4308      	orrs	r0, r1
34186780:	bf18      	it	ne
34186782:	2000      	movne	r0, #0
34186784:	f47f af21 	bne.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186788:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418678c:	4819      	ldr	r0, [pc, #100]	@ (341867f4 <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
3418678e:	f7ff bae5 	b.w	34185d5c <RCCEx_GetSAICLKFreq>
34186792:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
34186796:	bf08      	it	eq
34186798:	4298      	cmpeq	r0, r3
3418679a:	f000 81f9 	beq.w	34186b90 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
3418679e:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
341867a2:	bf08      	it	eq
341867a4:	4298      	cmpeq	r0, r3
341867a6:	f040 82ab 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341867aa:	4813      	ldr	r0, [pc, #76]	@ (341867f8 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
341867ac:	f7fe bdf8 	b.w	341853a0 <RCCEx_GetXSPICLKFreq>
341867b0:	4812      	ldr	r0, [pc, #72]	@ (341867fc <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
341867b2:	f7ff b967 	b.w	34185a84 <RCCEx_GetSPICLKFreq>
341867b6:	4812      	ldr	r0, [pc, #72]	@ (34186800 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
341867b8:	f7ff b82c 	b.w	34185814 <RCCEx_GetUARTCLKFreq>
341867bc:	4811      	ldr	r0, [pc, #68]	@ (34186804 <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
341867be:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341867c2:	f7ff bd77 	b.w	341862b4 <RCCEx_GetLPTIMCLKFreq>
341867c6:	4810      	ldr	r0, [pc, #64]	@ (34186808 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
341867c8:	f7ff bc28 	b.w	3418601c <RCCEx_GetSDMMCCLKFreq>
341867cc:	20000001 	.word	0x20000001
341867d0:	07001420 	.word	0x07001420
341867d4:	56028000 	.word	0x56028000
341867d8:	07001430 	.word	0x07001430
341867dc:	00800001 	.word	0x00800001
341867e0:	00100001 	.word	0x00100001
341867e4:	0700140c 	.word	0x0700140c
341867e8:	0300001c 	.word	0x0300001c
341867ec:	03001414 	.word	0x03001414
341867f0:	04000001 	.word	0x04000001
341867f4:	07001418 	.word	0x07001418
341867f8:	03000814 	.word	0x03000814
341867fc:	07001820 	.word	0x07001820
34186800:	07001830 	.word	0x07001830
34186804:	0700082c 	.word	0x0700082c
34186808:	0300041c 	.word	0x0300041c
3418680c:	4bd3      	ldr	r3, [pc, #844]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418680e:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
34186812:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34186816:	2b20      	cmp	r3, #32
34186818:	f000 83be 	beq.w	34186f98 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
3418681c:	f200 82bf 	bhi.w	34186d9e <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
34186820:	2b00      	cmp	r3, #0
34186822:	d1a1      	bne.n	34186768 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186824:	f7fc f94a 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186828:	4bcc      	ldr	r3, [pc, #816]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418682a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418682c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186830:	40d8      	lsrs	r0, r3
34186832:	bd10      	pop	{r4, pc}
34186834:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
34186838:	430b      	orrs	r3, r1
3418683a:	f000 81eb 	beq.w	34186c14 <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
3418683e:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
34186842:	4308      	orrs	r0, r1
34186844:	bf18      	it	ne
34186846:	2000      	movne	r0, #0
34186848:	f47f aebf 	bne.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418684c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186850:	48c3      	ldr	r0, [pc, #780]	@ (34186b60 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
34186852:	f7ff bc57 	b.w	34186104 <RCCEx_GetI2CCLKFreq>
34186856:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
3418685a:	430b      	orrs	r3, r1
3418685c:	f000 8244 	beq.w	34186ce8 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
34186860:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
34186864:	4308      	orrs	r0, r1
34186866:	bf18      	it	ne
34186868:	2000      	movne	r0, #0
3418686a:	f47f aeae 	bne.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418686e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186872:	48bc      	ldr	r0, [pc, #752]	@ (34186b64 <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
34186874:	f7ff bd1e 	b.w	341862b4 <RCCEx_GetLPTIMCLKFreq>
34186878:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
3418687c:	bf08      	it	eq
3418687e:	4298      	cmpeq	r0, r3
34186880:	f000 81cd 	beq.w	34186c1e <HAL_RCCEx_GetPeriphCLKFreq+0x766>
34186884:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
34186888:	bf08      	it	eq
3418688a:	4298      	cmpeq	r0, r3
3418688c:	f040 8238 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186890:	48b5      	ldr	r0, [pc, #724]	@ (34186b68 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
34186892:	f7fe bfbf 	b.w	34185814 <RCCEx_GetUARTCLKFreq>
34186896:	2904      	cmp	r1, #4
34186898:	bf08      	it	eq
3418689a:	4298      	cmpeq	r0, r3
3418689c:	f000 81c4 	beq.w	34186c28 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
341868a0:	2908      	cmp	r1, #8
341868a2:	bf08      	it	eq
341868a4:	4298      	cmpeq	r0, r3
341868a6:	f040 822b 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341868aa:	48b0      	ldr	r0, [pc, #704]	@ (34186b6c <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
341868ac:	f7ff b8ea 	b.w	34185a84 <RCCEx_GetSPICLKFreq>
341868b0:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
341868b4:	bf08      	it	eq
341868b6:	4298      	cmpeq	r0, r3
341868b8:	f000 821e 	beq.w	34186cf8 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
341868bc:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
341868c0:	bf08      	it	eq
341868c2:	4298      	cmpeq	r0, r3
341868c4:	f040 821c 	bne.w	34186d00 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341868c8:	48a9      	ldr	r0, [pc, #676]	@ (34186b70 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
341868ca:	f7fe bdf3 	b.w	341854b4 <RCCEx_GetOTGPHYCLKFreq>
341868ce:	2b1f      	cmp	r3, #31
341868d0:	f63f aee1 	bhi.w	34186696 <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
341868d4:	a201      	add	r2, pc, #4	@ (adr r2, 341868dc <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
341868d6:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
341868da:	bf00      	nop
341868dc:	34186ae5 	.word	0x34186ae5
341868e0:	341869f7 	.word	0x341869f7
341868e4:	34186697 	.word	0x34186697
341868e8:	34186769 	.word	0x34186769
341868ec:	34186697 	.word	0x34186697
341868f0:	34186697 	.word	0x34186697
341868f4:	34186697 	.word	0x34186697
341868f8:	341869b9 	.word	0x341869b9
341868fc:	34186697 	.word	0x34186697
34186900:	34186697 	.word	0x34186697
34186904:	34186697 	.word	0x34186697
34186908:	34186697 	.word	0x34186697
3418690c:	34186697 	.word	0x34186697
34186910:	34186697 	.word	0x34186697
34186914:	34186697 	.word	0x34186697
34186918:	34186987 	.word	0x34186987
3418691c:	34186697 	.word	0x34186697
34186920:	34186697 	.word	0x34186697
34186924:	34186697 	.word	0x34186697
34186928:	34186697 	.word	0x34186697
3418692c:	34186697 	.word	0x34186697
34186930:	34186697 	.word	0x34186697
34186934:	34186697 	.word	0x34186697
34186938:	34186697 	.word	0x34186697
3418693c:	34186697 	.word	0x34186697
34186940:	34186697 	.word	0x34186697
34186944:	34186697 	.word	0x34186697
34186948:	34186697 	.word	0x34186697
3418694c:	34186697 	.word	0x34186697
34186950:	34186697 	.word	0x34186697
34186954:	34186697 	.word	0x34186697
34186958:	3418695d 	.word	0x3418695d
3418695c:	4c7f      	ldr	r4, [pc, #508]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418695e:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34186962:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
34186966:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
3418696a:	f000 8334 	beq.w	34186fd6 <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
3418696e:	f200 8247 	bhi.w	34186e00 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
34186972:	2b00      	cmp	r3, #0
34186974:	f47f aef8 	bne.w	34186768 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186978:	f7fc f8a0 	bl	34182abc <HAL_RCC_GetSysClockFreq>
3418697c:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418697e:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186982:	40d8      	lsrs	r0, r3
34186984:	bd10      	pop	{r4, pc}
34186986:	4c75      	ldr	r4, [pc, #468]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186988:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
3418698c:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34186990:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34186994:	f000 833d 	beq.w	34187012 <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
34186998:	f200 823d 	bhi.w	34186e16 <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
3418699c:	2b00      	cmp	r3, #0
3418699e:	f47f aee3 	bne.w	34186768 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341869a2:	f7fc f88b 	bl	34182abc <HAL_RCC_GetSysClockFreq>
341869a6:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341869a8:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341869aa:	f3c2 5202 	ubfx	r2, r2, #20, #3
341869ae:	40d0      	lsrs	r0, r2
341869b0:	f3c3 4302 	ubfx	r3, r3, #16, #3
341869b4:	40d8      	lsrs	r0, r3
341869b6:	bd10      	pop	{r4, pc}
341869b8:	4a68      	ldr	r2, [pc, #416]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341869ba:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
341869be:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
341869c2:	f43f ae02 	beq.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341869c6:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
341869ca:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
341869ce:	f3c3 4307 	ubfx	r3, r3, #16, #8
341869d2:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341869d6:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
341869da:	f103 0401 	add.w	r4, r3, #1
341869de:	f000 8465 	beq.w	341872ac <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
341869e2:	f200 8352 	bhi.w	3418708a <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
341869e6:	2a00      	cmp	r2, #0
341869e8:	f000 844d 	beq.w	34187286 <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
341869ec:	f7fe f9a6 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
341869f0:	fbb0 f0f4 	udiv	r0, r0, r4
341869f4:	bd10      	pop	{r4, pc}
341869f6:	4b59      	ldr	r3, [pc, #356]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341869f8:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
341869fc:	f003 0307 	and.w	r3, r3, #7
34186a00:	3b01      	subs	r3, #1
34186a02:	2b06      	cmp	r3, #6
34186a04:	f200 85c3 	bhi.w	3418758e <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
34186a08:	a201      	add	r2, pc, #4	@ (adr r2, 34186a10 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
34186a0a:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34186a0e:	bf00      	nop
34186a10:	34186769 	.word	0x34186769
34186a14:	34186a59 	.word	0x34186a59
34186a18:	34186a97 	.word	0x34186a97
34186a1c:	34186a49 	.word	0x34186a49
34186a20:	34186a31 	.word	0x34186a31
34186a24:	34186a2d 	.word	0x34186a2d
34186a28:	34186ad5 	.word	0x34186ad5
34186a2c:	4851      	ldr	r0, [pc, #324]	@ (34186b74 <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
34186a2e:	bd10      	pop	{r4, pc}
34186a30:	4a4a      	ldr	r2, [pc, #296]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a32:	6853      	ldr	r3, [r2, #4]
34186a34:	f013 0308 	ands.w	r3, r3, #8
34186a38:	f000 845d 	beq.w	341872f6 <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
34186a3c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186a3e:	484e      	ldr	r0, [pc, #312]	@ (34186b78 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
34186a40:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186a44:	40d8      	lsrs	r0, r3
34186a46:	bd10      	pop	{r4, pc}
34186a48:	4b44      	ldr	r3, [pc, #272]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a4a:	685b      	ldr	r3, [r3, #4]
34186a4c:	f013 0304 	ands.w	r3, r3, #4
34186a50:	f040 8457 	bne.w	34187302 <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
34186a54:	4618      	mov	r0, r3
34186a56:	bd10      	pop	{r4, pc}
34186a58:	4a40      	ldr	r2, [pc, #256]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a5a:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186a5e:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34186a62:	f000 843c 	beq.w	341872de <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
34186a66:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
34186a6a:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
34186a6e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186a72:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186a76:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186a7a:	f100 0401 	add.w	r4, r0, #1
34186a7e:	f000 855c 	beq.w	3418753a <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
34186a82:	f200 8513 	bhi.w	341874ac <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
34186a86:	2b00      	cmp	r3, #0
34186a88:	f000 855c 	beq.w	34187544 <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
34186a8c:	f7fe f956 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186a90:	fbb0 f0f4 	udiv	r0, r0, r4
34186a94:	bd10      	pop	{r4, pc}
34186a96:	4a31      	ldr	r2, [pc, #196]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a98:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186a9c:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34186aa0:	f000 841f 	beq.w	341872e2 <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
34186aa4:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
34186aa8:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
34186aac:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186ab0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186ab4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186ab8:	f100 0401 	add.w	r4, r0, #1
34186abc:	f000 8521 	beq.w	34187502 <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34186ac0:	f200 8504 	bhi.w	341874cc <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
34186ac4:	2b00      	cmp	r3, #0
34186ac6:	f000 8551 	beq.w	3418756c <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
34186aca:	f7fe f937 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186ace:	fbb0 f0f4 	udiv	r0, r0, r4
34186ad2:	bd10      	pop	{r4, pc}
34186ad4:	f7fb fff2 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186ad8:	4b20      	ldr	r3, [pc, #128]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186ada:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186adc:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186ae0:	40d8      	lsrs	r0, r3
34186ae2:	bd10      	pop	{r4, pc}
34186ae4:	4c1d      	ldr	r4, [pc, #116]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186ae6:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34186aea:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34186aee:	2b40      	cmp	r3, #64	@ 0x40
34186af0:	f000 8367 	beq.w	341871c2 <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
34186af4:	f200 8118 	bhi.w	34186d28 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
34186af8:	2b20      	cmp	r3, #32
34186afa:	f000 83b7 	beq.w	3418726c <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
34186afe:	f200 82cd 	bhi.w	3418709c <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
34186b02:	2b00      	cmp	r3, #0
34186b04:	f000 838b 	beq.w	3418721e <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
34186b08:	f7fe fb46 	bl	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186b0c:	4b13      	ldr	r3, [pc, #76]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b0e:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34186b12:	f3c3 2307 	ubfx	r3, r3, #8, #8
34186b16:	3301      	adds	r3, #1
34186b18:	fbb0 f0f3 	udiv	r0, r0, r3
34186b1c:	bd10      	pop	{r4, pc}
34186b1e:	4817      	ldr	r0, [pc, #92]	@ (34186b7c <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
34186b20:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186b24:	f7ff bbc6 	b.w	341862b4 <RCCEx_GetLPTIMCLKFreq>
34186b28:	4b0c      	ldr	r3, [pc, #48]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b2a:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
34186b2e:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
34186b32:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34186b36:	f000 8210 	beq.w	34186f5a <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
34186b3a:	f200 8120 	bhi.w	34186d7e <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
34186b3e:	2b00      	cmp	r3, #0
34186b40:	f47f ae12 	bne.w	34186768 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186b44:	f7fb ffba 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186b48:	4b04      	ldr	r3, [pc, #16]	@ (34186b5c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b4a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186b4c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186b4e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186b52:	f3c3 4302 	ubfx	r3, r3, #16, #3
34186b56:	40d0      	lsrs	r0, r2
34186b58:	40d8      	lsrs	r0, r3
34186b5a:	bd10      	pop	{r4, pc}
34186b5c:	56028000 	.word	0x56028000
34186b60:	07000c0c 	.word	0x07000c0c
34186b64:	0700182c 	.word	0x0700182c
34186b68:	07000c30 	.word	0x07000c30
34186b6c:	07000c20 	.word	0x07000c20
34186b70:	03000c14 	.word	0x03000c14
34186b74:	00bb8000 	.word	0x00bb8000
34186b78:	03d09000 	.word	0x03d09000
34186b7c:	07000c2c 	.word	0x07000c2c
34186b80:	48c0      	ldr	r0, [pc, #768]	@ (34186e84 <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
34186b82:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186b86:	f7ff bb95 	b.w	341862b4 <RCCEx_GetLPTIMCLKFreq>
34186b8a:	48bf      	ldr	r0, [pc, #764]	@ (34186e88 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
34186b8c:	f7fe be42 	b.w	34185814 <RCCEx_GetUARTCLKFreq>
34186b90:	48be      	ldr	r0, [pc, #760]	@ (34186e8c <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
34186b92:	f7fe bc05 	b.w	341853a0 <RCCEx_GetXSPICLKFreq>
34186b96:	4abe      	ldr	r2, [pc, #760]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186b98:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34186b9c:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34186ba0:	2b20      	cmp	r3, #32
34186ba2:	f000 8254 	beq.w	3418704e <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
34186ba6:	f200 811c 	bhi.w	34186de2 <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
34186baa:	2b00      	cmp	r3, #0
34186bac:	f47f addc 	bne.w	34186768 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186bb0:	f7fb ff84 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186bb4:	4bb6      	ldr	r3, [pc, #728]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186bb6:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186bb8:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186bbc:	40d8      	lsrs	r0, r3
34186bbe:	bd10      	pop	{r4, pc}
34186bc0:	4bb3      	ldr	r3, [pc, #716]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186bc2:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34186bc6:	f403 7340 	and.w	r3, r3, #768	@ 0x300
34186bca:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186bce:	f000 819d 	beq.w	34186f0c <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
34186bd2:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186bd6:	f000 818a 	beq.w	34186eee <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
34186bda:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186bde:	f040 8184 	bne.w	34186eea <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
34186be2:	4bab      	ldr	r3, [pc, #684]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186be4:	6858      	ldr	r0, [r3, #4]
34186be6:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186bea:	03c0      	lsls	r0, r0, #15
34186bec:	bd10      	pop	{r4, pc}
34186bee:	48a9      	ldr	r0, [pc, #676]	@ (34186e94 <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
34186bf0:	f7fe bf48 	b.w	34185a84 <RCCEx_GetSPICLKFreq>
34186bf4:	48a8      	ldr	r0, [pc, #672]	@ (34186e98 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
34186bf6:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186bfa:	f7ff ba83 	b.w	34186104 <RCCEx_GetI2CCLKFreq>
34186bfe:	48a7      	ldr	r0, [pc, #668]	@ (34186e9c <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
34186c00:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c04:	f7ff ba7e 	b.w	34186104 <RCCEx_GetI2CCLKFreq>
34186c08:	48a5      	ldr	r0, [pc, #660]	@ (34186ea0 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
34186c0a:	f7fe be03 	b.w	34185814 <RCCEx_GetUARTCLKFreq>
34186c0e:	48a5      	ldr	r0, [pc, #660]	@ (34186ea4 <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
34186c10:	f7fe bccc 	b.w	341855ac <RCCEx_GetUSARTCLKFreq>
34186c14:	48a4      	ldr	r0, [pc, #656]	@ (34186ea8 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
34186c16:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c1a:	f7ff ba73 	b.w	34186104 <RCCEx_GetI2CCLKFreq>
34186c1e:	48a3      	ldr	r0, [pc, #652]	@ (34186eac <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
34186c20:	f7fe bcc4 	b.w	341855ac <RCCEx_GetUSARTCLKFreq>
34186c24:	f7fe bb48 	b.w	341852b8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34186c28:	48a1      	ldr	r0, [pc, #644]	@ (34186eb0 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
34186c2a:	f7fe bf2b 	b.w	34185a84 <RCCEx_GetSPICLKFreq>
34186c2e:	4a98      	ldr	r2, [pc, #608]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186c30:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
34186c34:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34186c38:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186c3c:	f000 8273 	beq.w	34187126 <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
34186c40:	d860      	bhi.n	34186d04 <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
34186c42:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186c46:	f43f ad8f 	beq.w	34186768 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186c4a:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186c4e:	f000 829a 	beq.w	34187186 <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
34186c52:	2b00      	cmp	r3, #0
34186c54:	f040 8351 	bne.w	341872fa <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
34186c58:	f7fb ff30 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186c5c:	4b8c      	ldr	r3, [pc, #560]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186c5e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186c60:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186c62:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186c66:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186c6a:	40d0      	lsrs	r0, r2
34186c6c:	40d8      	lsrs	r0, r3
34186c6e:	bd10      	pop	{r4, pc}
34186c70:	4890      	ldr	r0, [pc, #576]	@ (34186eb4 <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
34186c72:	f7ff b933 	b.w	34185edc <RCCEx_GetI3CCLKFreq>
34186c76:	4c86      	ldr	r4, [pc, #536]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186c78:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34186c7c:	f003 0303 	and.w	r3, r3, #3
34186c80:	2b02      	cmp	r3, #2
34186c82:	f000 80dd 	beq.w	34186e40 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
34186c86:	2b03      	cmp	r3, #3
34186c88:	f000 80d4 	beq.w	34186e34 <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
34186c8c:	2b01      	cmp	r3, #1
34186c8e:	f000 80f5 	beq.w	34186e7c <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
34186c92:	f7fb ff13 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34186c96:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186c98:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186c9c:	40d8      	lsrs	r0, r3
34186c9e:	4b7c      	ldr	r3, [pc, #496]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186ca0:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
34186ca4:	f3c3 1303 	ubfx	r3, r3, #4, #4
34186ca8:	3301      	adds	r3, #1
34186caa:	fbb0 f0f3 	udiv	r0, r0, r3
34186cae:	bd10      	pop	{r4, pc}
34186cb0:	4a77      	ldr	r2, [pc, #476]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186cb2:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34186cb6:	03d9      	lsls	r1, r3, #15
34186cb8:	f57f ae06 	bpl.w	341868c8 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
34186cbc:	6850      	ldr	r0, [r2, #4]
34186cbe:	f010 0010 	ands.w	r0, r0, #16
34186cc2:	d01c      	beq.n	34186cfe <HAL_RCCEx_GetPeriphCLKFreq+0x846>
34186cc4:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34186cc6:	065b      	lsls	r3, r3, #25
34186cc8:	f100 822b 	bmi.w	34187122 <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
34186ccc:	487a      	ldr	r0, [pc, #488]	@ (34186eb8 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186cce:	4770      	bx	lr
34186cd0:	487a      	ldr	r0, [pc, #488]	@ (34186ebc <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
34186cd2:	f7fe bb65 	b.w	341853a0 <RCCEx_GetXSPICLKFreq>
34186cd6:	487a      	ldr	r0, [pc, #488]	@ (34186ec0 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
34186cd8:	f7fe bed4 	b.w	34185a84 <RCCEx_GetSPICLKFreq>
34186cdc:	4879      	ldr	r0, [pc, #484]	@ (34186ec4 <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
34186cde:	f7ff b83d 	b.w	34185d5c <RCCEx_GetSAICLKFreq>
34186ce2:	4879      	ldr	r0, [pc, #484]	@ (34186ec8 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
34186ce4:	f7fe bd96 	b.w	34185814 <RCCEx_GetUARTCLKFreq>
34186ce8:	4878      	ldr	r0, [pc, #480]	@ (34186ecc <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
34186cea:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186cee:	f7ff bae1 	b.w	341862b4 <RCCEx_GetLPTIMCLKFreq>
34186cf2:	4877      	ldr	r0, [pc, #476]	@ (34186ed0 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
34186cf4:	f7fe bc5a 	b.w	341855ac <RCCEx_GetUSARTCLKFreq>
34186cf8:	4876      	ldr	r0, [pc, #472]	@ (34186ed4 <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
34186cfa:	f7fe bc57 	b.w	341855ac <RCCEx_GetUSARTCLKFreq>
34186cfe:	4770      	bx	lr
34186d00:	2000      	movs	r0, #0
34186d02:	4770      	bx	lr
34186d04:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
34186d08:	f000 8236 	beq.w	34187178 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
34186d0c:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
34186d10:	f000 8227 	beq.w	34187162 <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
34186d14:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
34186d18:	f040 82eb 	bne.w	341872f2 <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
34186d1c:	4b5c      	ldr	r3, [pc, #368]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d1e:	6858      	ldr	r0, [r3, #4]
34186d20:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186d24:	03c0      	lsls	r0, r0, #15
34186d26:	bd10      	pop	{r4, pc}
34186d28:	2b60      	cmp	r3, #96	@ 0x60
34186d2a:	f000 8276 	beq.w	3418721a <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
34186d2e:	2b70      	cmp	r3, #112	@ 0x70
34186d30:	f000 826c 	beq.w	3418720c <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
34186d34:	2b50      	cmp	r3, #80	@ 0x50
34186d36:	f040 82ce 	bne.w	341872d6 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34186d3a:	6860      	ldr	r0, [r4, #4]
34186d3c:	f010 0008 	ands.w	r0, r0, #8
34186d40:	f43f aee4 	beq.w	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186d44:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186d46:	4864      	ldr	r0, [pc, #400]	@ (34186ed8 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186d48:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186d4c:	40d8      	lsrs	r0, r3
34186d4e:	e6dd      	b.n	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186d50:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
34186d54:	f000 8295 	beq.w	34187282 <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
34186d58:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
34186d5c:	f000 8278 	beq.w	34187250 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
34186d60:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
34186d64:	f040 82d7 	bne.w	34187316 <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
34186d68:	6863      	ldr	r3, [r4, #4]
34186d6a:	f013 0308 	ands.w	r3, r3, #8
34186d6e:	f000 82d0 	beq.w	34187312 <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
34186d72:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186d74:	4858      	ldr	r0, [pc, #352]	@ (34186ed8 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186d76:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186d7a:	40d8      	lsrs	r0, r3
34186d7c:	bd10      	pop	{r4, pc}
34186d7e:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
34186d82:	f040 8291 	bne.w	341872a8 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
34186d86:	4a42      	ldr	r2, [pc, #264]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d88:	6853      	ldr	r3, [r2, #4]
34186d8a:	f013 0308 	ands.w	r3, r3, #8
34186d8e:	f000 8289 	beq.w	341872a4 <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
34186d92:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186d94:	4850      	ldr	r0, [pc, #320]	@ (34186ed8 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186d96:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186d9a:	40d8      	lsrs	r0, r3
34186d9c:	bd10      	pop	{r4, pc}
34186d9e:	2b30      	cmp	r3, #48	@ 0x30
34186da0:	f040 8293 	bne.w	341872ca <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
34186da4:	4a3a      	ldr	r2, [pc, #232]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186da6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186daa:	f013 0308 	ands.w	r3, r3, #8
34186dae:	f000 828a 	beq.w	341872c6 <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
34186db2:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
34186db6:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
34186dba:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186dbe:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186dc2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186dc6:	f100 0401 	add.w	r4, r0, #1
34186dca:	f000 832d 	beq.w	34187428 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
34186dce:	f200 82d3 	bhi.w	34187378 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
34186dd2:	2b00      	cmp	r3, #0
34186dd4:	f000 8348 	beq.w	34187468 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
34186dd8:	f7fd ffb0 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186ddc:	fbb0 f0f4 	udiv	r0, r0, r4
34186de0:	bd10      	pop	{r4, pc}
34186de2:	2b30      	cmp	r3, #48	@ 0x30
34186de4:	f040 8269 	bne.w	341872ba <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
34186de8:	4a29      	ldr	r2, [pc, #164]	@ (34186e90 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186dea:	6853      	ldr	r3, [r2, #4]
34186dec:	f013 0308 	ands.w	r3, r3, #8
34186df0:	f000 8261 	beq.w	341872b6 <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
34186df4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186df6:	4838      	ldr	r0, [pc, #224]	@ (34186ed8 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186df8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186dfc:	40d8      	lsrs	r0, r3
34186dfe:	bd10      	pop	{r4, pc}
34186e00:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
34186e04:	f040 825d 	bne.w	341872c2 <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
34186e08:	6863      	ldr	r3, [r4, #4]
34186e0a:	f013 0310 	ands.w	r3, r3, #16
34186e0e:	f040 8256 	bne.w	341872be <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
34186e12:	4618      	mov	r0, r3
34186e14:	bd10      	pop	{r4, pc}
34186e16:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34186e1a:	f040 8241 	bne.w	341872a0 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
34186e1e:	6863      	ldr	r3, [r4, #4]
34186e20:	f013 0308 	ands.w	r3, r3, #8
34186e24:	f000 823a 	beq.w	3418729c <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
34186e28:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186e2a:	482b      	ldr	r0, [pc, #172]	@ (34186ed8 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186e2c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186e30:	40d8      	lsrs	r0, r3
34186e32:	bd10      	pop	{r4, pc}
34186e34:	6860      	ldr	r0, [r4, #4]
34186e36:	f010 0010 	ands.w	r0, r0, #16
34186e3a:	bf18      	it	ne
34186e3c:	481e      	ldrne	r0, [pc, #120]	@ (34186eb8 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186e3e:	e72e      	b.n	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186e40:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186e44:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
34186e48:	f43f af29 	beq.w	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186e4c:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
34186e50:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
34186e54:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186e58:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186e5c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186e60:	f100 0401 	add.w	r4, r0, #1
34186e64:	f000 82b8 	beq.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
34186e68:	f200 8259 	bhi.w	3418731e <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
34186e6c:	2b00      	cmp	r3, #0
34186e6e:	f000 82ae 	beq.w	341873ce <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
34186e72:	f7fd ff63 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186e76:	fbb0 f0f4 	udiv	r0, r0, r4
34186e7a:	e710      	b.n	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186e7c:	f7fe f98c 	bl	34185198 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186e80:	e70d      	b.n	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186e82:	bf00      	nop
34186e84:	0700102c 	.word	0x0700102c
34186e88:	07001030 	.word	0x07001030
34186e8c:	03000414 	.word	0x03000414
34186e90:	56028000 	.word	0x56028000
34186e94:	07000420 	.word	0x07000420
34186e98:	0700000c 	.word	0x0700000c
34186e9c:	0700040c 	.word	0x0700040c
34186ea0:	07000034 	.word	0x07000034
34186ea4:	07000030 	.word	0x07000030
34186ea8:	0700080c 	.word	0x0700080c
34186eac:	07000830 	.word	0x07000830
34186eb0:	07000820 	.word	0x07000820
34186eb4:	0700100c 	.word	0x0700100c
34186eb8:	02dc6c00 	.word	0x02dc6c00
34186ebc:	03000014 	.word	0x03000014
34186ec0:	07001020 	.word	0x07001020
34186ec4:	07001818 	.word	0x07001818
34186ec8:	07001c30 	.word	0x07001c30
34186ecc:	0700142c 	.word	0x0700142c
34186ed0:	07000430 	.word	0x07000430
34186ed4:	07000434 	.word	0x07000434
34186ed8:	03d09000 	.word	0x03d09000
34186edc:	6860      	ldr	r0, [r4, #4]
34186ede:	f010 0010 	ands.w	r0, r0, #16
34186ee2:	f43f ab72 	beq.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186ee6:	48d1      	ldr	r0, [pc, #836]	@ (3418722c <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34186ee8:	bd10      	pop	{r4, pc}
34186eea:	2000      	movs	r0, #0
34186eec:	bd10      	pop	{r4, pc}
34186eee:	4ad0      	ldr	r2, [pc, #832]	@ (34187230 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186ef0:	6850      	ldr	r0, [r2, #4]
34186ef2:	f010 0010 	ands.w	r0, r0, #16
34186ef6:	f43f ab68 	beq.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186efa:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34186efe:	48cb      	ldr	r0, [pc, #812]	@ (3418722c <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34186f00:	f3c3 3305 	ubfx	r3, r3, #12, #6
34186f04:	3301      	adds	r3, #1
34186f06:	fbb0 f0f3 	udiv	r0, r0, r3
34186f0a:	bd10      	pop	{r4, pc}
34186f0c:	4bc8      	ldr	r3, [pc, #800]	@ (34187230 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186f0e:	685b      	ldr	r3, [r3, #4]
34186f10:	f013 0f01 	tst.w	r3, #1
34186f14:	bf14      	ite	ne
34186f16:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186f1a:	2000      	moveq	r0, #0
34186f1c:	bd10      	pop	{r4, pc}
34186f1e:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186f22:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34186f26:	f43f ab50 	beq.w	341865ca <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186f2a:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
34186f2e:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
34186f32:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186f36:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186f3a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186f3e:	f100 0401 	add.w	r4, r0, #1
34186f42:	f000 823f 	beq.w	341873c4 <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
34186f46:	f200 81f3 	bhi.w	34187330 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
34186f4a:	2b00      	cmp	r3, #0
34186f4c:	f000 8249 	beq.w	341873e2 <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
34186f50:	f7fd fef4 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186f54:	fbb0 f0f4 	udiv	r0, r0, r4
34186f58:	bd10      	pop	{r4, pc}
34186f5a:	4ab5      	ldr	r2, [pc, #724]	@ (34187230 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186f5c:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186f60:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
34186f64:	f000 8196 	beq.w	34187294 <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
34186f68:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
34186f6c:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
34186f70:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186f74:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186f78:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186f7c:	f100 0401 	add.w	r4, r0, #1
34186f80:	f000 8239 	beq.w	341873f6 <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
34186f84:	f200 81dd 	bhi.w	34187342 <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
34186f88:	2b00      	cmp	r3, #0
34186f8a:	f000 8243 	beq.w	34187414 <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
34186f8e:	f7fd fed5 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186f92:	fbb0 f0f4 	udiv	r0, r0, r4
34186f96:	bd10      	pop	{r4, pc}
34186f98:	4aa5      	ldr	r2, [pc, #660]	@ (34187230 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34186f9a:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186f9e:	f013 0304 	ands.w	r3, r3, #4
34186fa2:	f000 8179 	beq.w	34187298 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
34186fa6:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
34186faa:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
34186fae:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186fb2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186fb6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186fba:	f100 0401 	add.w	r4, r0, #1
34186fbe:	f000 821f 	beq.w	34187400 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
34186fc2:	f200 81f4 	bhi.w	341873ae <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
34186fc6:	2b00      	cmp	r3, #0
34186fc8:	f000 8253 	beq.w	34187472 <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
34186fcc:	f7fd feb6 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34186fd0:	fbb0 f0f4 	udiv	r0, r0, r4
34186fd4:	bd10      	pop	{r4, pc}
34186fd6:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34186fda:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34186fde:	f000 8176 	beq.w	341872ce <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
34186fe2:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
34186fe6:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
34186fea:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186fee:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186ff2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186ff6:	f100 0401 	add.w	r4, r0, #1
34186ffa:	f000 81f7 	beq.w	341873ec <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
34186ffe:	f200 81a9 	bhi.w	34187354 <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
34187002:	2b00      	cmp	r3, #0
34187004:	f000 820b 	beq.w	3418741e <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
34187008:	f7fd fe98 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
3418700c:	fbb0 f0f4 	udiv	r0, r0, r4
34187010:	bd10      	pop	{r4, pc}
34187012:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187016:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
3418701a:	f000 8139 	beq.w	34187290 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
3418701e:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
34187022:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
34187026:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418702a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418702e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187032:	f100 0401 	add.w	r4, r0, #1
34187036:	f000 820d 	beq.w	34187454 <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
3418703a:	f200 8194 	bhi.w	34187366 <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
3418703e:	2b00      	cmp	r3, #0
34187040:	f000 820d 	beq.w	3418745e <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
34187044:	f7fd fe7a 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34187048:	fbb0 f0f4 	udiv	r0, r0, r4
3418704c:	bd10      	pop	{r4, pc}
3418704e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187052:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
34187056:	f000 813c 	beq.w	341872d2 <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
3418705a:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
3418705e:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
34187062:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187066:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418706a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418706e:	f100 0401 	add.w	r4, r0, #1
34187072:	f000 81de 	beq.w	34187432 <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
34187076:	f200 8191 	bhi.w	3418739c <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
3418707a:	2b00      	cmp	r3, #0
3418707c:	f000 81c5 	beq.w	3418740a <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
34187080:	f7fd fe5c 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34187084:	fbb0 f0f4 	udiv	r0, r0, r4
34187088:	bd10      	pop	{r4, pc}
3418708a:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
3418708e:	f040 8144 	bne.w	3418731a <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
34187092:	f7fd ffc7 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34187096:	fbb0 f0f4 	udiv	r0, r0, r4
3418709a:	bd10      	pop	{r4, pc}
3418709c:	2b30      	cmp	r3, #48	@ 0x30
3418709e:	f040 811a 	bne.w	341872d6 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341870a2:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341870a6:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
341870aa:	f43f ad2f 	beq.w	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341870ae:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
341870b2:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
341870b6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341870ba:	f3c0 4007 	ubfx	r0, r0, #16, #8
341870be:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341870c2:	f100 0401 	add.w	r4, r0, #1
341870c6:	f000 81bf 	beq.w	34187448 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
341870ca:	f200 815e 	bhi.w	3418738a <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
341870ce:	2b00      	cmp	r3, #0
341870d0:	f000 81b4 	beq.w	3418743c <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
341870d4:	f7fd fe32 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
341870d8:	fbb0 f0f4 	udiv	r0, r0, r4
341870dc:	e516      	b.n	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341870de:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
341870e2:	f040 816d 	bne.w	341873c0 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
341870e6:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
341870ea:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
341870ee:	f000 810c 	beq.w	3418730a <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
341870f2:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
341870f6:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
341870fa:	f3c0 4007 	ubfx	r0, r0, #16, #8
341870fe:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187102:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187106:	f100 0401 	add.w	r4, r0, #1
3418710a:	f000 820c 	beq.w	34187526 <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
3418710e:	f200 81bd 	bhi.w	3418748c <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
34187112:	2b00      	cmp	r3, #0
34187114:	f000 81e4 	beq.w	341874e0 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
34187118:	f7fd fe10 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
3418711c:	fbb0 f0f4 	udiv	r0, r0, r4
34187120:	bd10      	pop	{r4, pc}
34187122:	4844      	ldr	r0, [pc, #272]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
34187124:	4770      	bx	lr
34187126:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418712a:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
3418712e:	f000 80dc 	beq.w	341872ea <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
34187132:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
34187136:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
3418713a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418713e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187142:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187146:	f100 0401 	add.w	r4, r0, #1
3418714a:	f000 81e3 	beq.w	34187514 <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
3418714e:	f200 81a5 	bhi.w	3418749c <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
34187152:	2b00      	cmp	r3, #0
34187154:	f000 8200 	beq.w	34187558 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
34187158:	f7fd fdf0 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
3418715c:	fbb0 f0f4 	udiv	r0, r0, r4
34187160:	bd10      	pop	{r4, pc}
34187162:	6853      	ldr	r3, [r2, #4]
34187164:	0718      	lsls	r0, r3, #28
34187166:	f140 80c2 	bpl.w	341872ee <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
3418716a:	4b31      	ldr	r3, [pc, #196]	@ (34187230 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
3418716c:	4832      	ldr	r0, [pc, #200]	@ (34187238 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
3418716e:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34187170:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187174:	40d8      	lsrs	r0, r3
34187176:	bd10      	pop	{r4, pc}
34187178:	6853      	ldr	r3, [r2, #4]
3418717a:	f013 0304 	ands.w	r3, r3, #4
3418717e:	f040 80be 	bne.w	341872fe <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
34187182:	4618      	mov	r0, r3
34187184:	bd10      	pop	{r4, pc}
34187186:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418718a:	05dc      	lsls	r4, r3, #23
3418718c:	f140 80a5 	bpl.w	341872da <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
34187190:	4b27      	ldr	r3, [pc, #156]	@ (34187230 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187192:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34187196:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
3418719a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418719e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341871a2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341871a6:	f100 0401 	add.w	r4, r0, #1
341871aa:	f000 81c1 	beq.w	34187530 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
341871ae:	f200 8185 	bhi.w	341874bc <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
341871b2:	2b00      	cmp	r3, #0
341871b4:	f000 81d5 	beq.w	34187562 <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
341871b8:	f7fd fdc0 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
341871bc:	fbb0 f0f4 	udiv	r0, r0, r4
341871c0:	bd10      	pop	{r4, pc}
341871c2:	6860      	ldr	r0, [r4, #4]
341871c4:	f010 0004 	ands.w	r0, r0, #4
341871c8:	f43f aca0 	beq.w	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341871cc:	481b      	ldr	r0, [pc, #108]	@ (3418723c <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
341871ce:	e49d      	b.n	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341871d0:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
341871d4:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
341871d8:	f000 8095 	beq.w	34187306 <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
341871dc:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
341871e0:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
341871e4:	f3c0 4007 	ubfx	r0, r0, #16, #8
341871e8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341871ec:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341871f0:	f100 0401 	add.w	r4, r0, #1
341871f4:	f000 8180 	beq.w	341874f8 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
341871f8:	f200 8140 	bhi.w	3418747c <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
341871fc:	2b00      	cmp	r3, #0
341871fe:	f000 8176 	beq.w	341874ee <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
34187202:	f7fd fd9b 	bl	34184d3c <HAL_RCCEx_GetPLL2CLKFreq>
34187206:	fbb0 f0f4 	udiv	r0, r0, r4
3418720a:	bd10      	pop	{r4, pc}
3418720c:	f7fb fc56 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34187210:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187212:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187216:	40d8      	lsrs	r0, r3
34187218:	e478      	b.n	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418721a:	4809      	ldr	r0, [pc, #36]	@ (34187240 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
3418721c:	e476      	b.n	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418721e:	f7fb fc4d 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34187222:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187224:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187228:	40d8      	lsrs	r0, r3
3418722a:	e46f      	b.n	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418722c:	02dc6c00 	.word	0x02dc6c00
34187230:	56028000 	.word	0x56028000
34187234:	016e3600 	.word	0x016e3600
34187238:	03d09000 	.word	0x03d09000
3418723c:	003d0900 	.word	0x003d0900
34187240:	00bb8000 	.word	0x00bb8000
34187244:	6863      	ldr	r3, [r4, #4]
34187246:	f013 0304 	ands.w	r3, r3, #4
3418724a:	d160      	bne.n	3418730e <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
3418724c:	4618      	mov	r0, r3
3418724e:	bd10      	pop	{r4, pc}
34187250:	f7fb fc34 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34187254:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187256:	f3c3 6301 	ubfx	r3, r3, #24, #2
3418725a:	40d8      	lsrs	r0, r3
3418725c:	bd10      	pop	{r4, pc}
3418725e:	f7fb fc2d 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34187262:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187264:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187268:	40d8      	lsrs	r0, r3
3418726a:	bd10      	pop	{r4, pc}
3418726c:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187270:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34187274:	f43f ac4a 	beq.w	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187278:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
3418727c:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187280:	e719      	b.n	341870b6 <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
34187282:	48c7      	ldr	r0, [pc, #796]	@ (341875a0 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
34187284:	bd10      	pop	{r4, pc}
34187286:	f7fd fc9f 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
3418728a:	fbb0 f0f4 	udiv	r0, r0, r4
3418728e:	bd10      	pop	{r4, pc}
34187290:	4618      	mov	r0, r3
34187292:	bd10      	pop	{r4, pc}
34187294:	4618      	mov	r0, r3
34187296:	bd10      	pop	{r4, pc}
34187298:	4618      	mov	r0, r3
3418729a:	bd10      	pop	{r4, pc}
3418729c:	4618      	mov	r0, r3
3418729e:	bd10      	pop	{r4, pc}
341872a0:	2000      	movs	r0, #0
341872a2:	bd10      	pop	{r4, pc}
341872a4:	4618      	mov	r0, r3
341872a6:	bd10      	pop	{r4, pc}
341872a8:	2000      	movs	r0, #0
341872aa:	bd10      	pop	{r4, pc}
341872ac:	f7fd fe00 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341872b0:	fbb0 f0f4 	udiv	r0, r0, r4
341872b4:	bd10      	pop	{r4, pc}
341872b6:	4618      	mov	r0, r3
341872b8:	bd10      	pop	{r4, pc}
341872ba:	2000      	movs	r0, #0
341872bc:	bd10      	pop	{r4, pc}
341872be:	48b9      	ldr	r0, [pc, #740]	@ (341875a4 <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
341872c0:	bd10      	pop	{r4, pc}
341872c2:	2000      	movs	r0, #0
341872c4:	bd10      	pop	{r4, pc}
341872c6:	4618      	mov	r0, r3
341872c8:	bd10      	pop	{r4, pc}
341872ca:	2000      	movs	r0, #0
341872cc:	bd10      	pop	{r4, pc}
341872ce:	4618      	mov	r0, r3
341872d0:	bd10      	pop	{r4, pc}
341872d2:	4618      	mov	r0, r3
341872d4:	bd10      	pop	{r4, pc}
341872d6:	2000      	movs	r0, #0
341872d8:	e418      	b.n	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341872da:	2000      	movs	r0, #0
341872dc:	bd10      	pop	{r4, pc}
341872de:	4618      	mov	r0, r3
341872e0:	bd10      	pop	{r4, pc}
341872e2:	4618      	mov	r0, r3
341872e4:	bd10      	pop	{r4, pc}
341872e6:	2000      	movs	r0, #0
341872e8:	bd10      	pop	{r4, pc}
341872ea:	4618      	mov	r0, r3
341872ec:	bd10      	pop	{r4, pc}
341872ee:	2000      	movs	r0, #0
341872f0:	bd10      	pop	{r4, pc}
341872f2:	2000      	movs	r0, #0
341872f4:	bd10      	pop	{r4, pc}
341872f6:	4618      	mov	r0, r3
341872f8:	bd10      	pop	{r4, pc}
341872fa:	2000      	movs	r0, #0
341872fc:	bd10      	pop	{r4, pc}
341872fe:	48aa      	ldr	r0, [pc, #680]	@ (341875a8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187300:	bd10      	pop	{r4, pc}
34187302:	48a9      	ldr	r0, [pc, #676]	@ (341875a8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187304:	bd10      	pop	{r4, pc}
34187306:	4618      	mov	r0, r3
34187308:	bd10      	pop	{r4, pc}
3418730a:	4618      	mov	r0, r3
3418730c:	bd10      	pop	{r4, pc}
3418730e:	48a6      	ldr	r0, [pc, #664]	@ (341875a8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187310:	bd10      	pop	{r4, pc}
34187312:	4618      	mov	r0, r3
34187314:	bd10      	pop	{r4, pc}
34187316:	2000      	movs	r0, #0
34187318:	bd10      	pop	{r4, pc}
3418731a:	2000      	movs	r0, #0
3418731c:	bd10      	pop	{r4, pc}
3418731e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187322:	f040 8114 	bne.w	3418754e <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
34187326:	f7fd fe7d 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
3418732a:	fbb0 f0f4 	udiv	r0, r0, r4
3418732e:	e4b6      	b.n	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187330:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187334:	f040 810e 	bne.w	34187554 <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
34187338:	f7fd fe74 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
3418733c:	fbb0 f0f4 	udiv	r0, r0, r4
34187340:	bd10      	pop	{r4, pc}
34187342:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187346:	f040 80ea 	bne.w	3418751e <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
3418734a:	f7fd fe6b 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
3418734e:	fbb0 f0f4 	udiv	r0, r0, r4
34187352:	bd10      	pop	{r4, pc}
34187354:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187358:	f040 80c0 	bne.w	341874dc <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
3418735c:	f7fd fe62 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34187360:	fbb0 f0f4 	udiv	r0, r0, r4
34187364:	bd10      	pop	{r4, pc}
34187366:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418736a:	f040 80da 	bne.w	34187522 <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
3418736e:	f7fd fe59 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34187372:	fbb0 f0f4 	udiv	r0, r0, r4
34187376:	bd10      	pop	{r4, pc}
34187378:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418737c:	f040 80c8 	bne.w	34187510 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
34187380:	f7fd fe50 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34187384:	fbb0 f0f4 	udiv	r0, r0, r4
34187388:	bd10      	pop	{r4, pc}
3418738a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418738e:	d1a2      	bne.n	341872d6 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187390:	f7fd fe48 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34187394:	fbb0 f0f4 	udiv	r0, r0, r4
34187398:	f7ff bbb8 	b.w	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418739c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341873a0:	f040 80a3 	bne.w	341874ea <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
341873a4:	f7fd fe3e 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341873a8:	fbb0 f0f4 	udiv	r0, r0, r4
341873ac:	bd10      	pop	{r4, pc}
341873ae:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341873b2:	f040 80ab 	bne.w	3418750c <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
341873b6:	f7fd fe35 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341873ba:	fbb0 f0f4 	udiv	r0, r0, r4
341873be:	bd10      	pop	{r4, pc}
341873c0:	2000      	movs	r0, #0
341873c2:	bd10      	pop	{r4, pc}
341873c4:	f7fd fd74 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341873c8:	fbb0 f0f4 	udiv	r0, r0, r4
341873cc:	bd10      	pop	{r4, pc}
341873ce:	f7fd fbfb 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
341873d2:	fbb0 f0f4 	udiv	r0, r0, r4
341873d6:	e462      	b.n	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341873d8:	f7fd fd6a 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341873dc:	fbb0 f0f4 	udiv	r0, r0, r4
341873e0:	e45d      	b.n	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341873e2:	f7fd fbf1 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
341873e6:	fbb0 f0f4 	udiv	r0, r0, r4
341873ea:	bd10      	pop	{r4, pc}
341873ec:	f7fd fd60 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341873f0:	fbb0 f0f4 	udiv	r0, r0, r4
341873f4:	bd10      	pop	{r4, pc}
341873f6:	f7fd fd5b 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341873fa:	fbb0 f0f4 	udiv	r0, r0, r4
341873fe:	bd10      	pop	{r4, pc}
34187400:	f7fd fd56 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34187404:	fbb0 f0f4 	udiv	r0, r0, r4
34187408:	bd10      	pop	{r4, pc}
3418740a:	f7fd fbdd 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
3418740e:	fbb0 f0f4 	udiv	r0, r0, r4
34187412:	bd10      	pop	{r4, pc}
34187414:	f7fd fbd8 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187418:	fbb0 f0f4 	udiv	r0, r0, r4
3418741c:	bd10      	pop	{r4, pc}
3418741e:	f7fd fbd3 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187422:	fbb0 f0f4 	udiv	r0, r0, r4
34187426:	bd10      	pop	{r4, pc}
34187428:	f7fd fd42 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
3418742c:	fbb0 f0f4 	udiv	r0, r0, r4
34187430:	bd10      	pop	{r4, pc}
34187432:	f7fd fd3d 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34187436:	fbb0 f0f4 	udiv	r0, r0, r4
3418743a:	bd10      	pop	{r4, pc}
3418743c:	f7fd fbc4 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187440:	fbb0 f0f4 	udiv	r0, r0, r4
34187444:	f7ff bb62 	b.w	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187448:	f7fd fd32 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
3418744c:	fbb0 f0f4 	udiv	r0, r0, r4
34187450:	f7ff bb5c 	b.w	34186b0c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187454:	f7fd fd2c 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34187458:	fbb0 f0f4 	udiv	r0, r0, r4
3418745c:	bd10      	pop	{r4, pc}
3418745e:	f7fd fbb3 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187462:	fbb0 f0f4 	udiv	r0, r0, r4
34187466:	bd10      	pop	{r4, pc}
34187468:	f7fd fbae 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
3418746c:	fbb0 f0f4 	udiv	r0, r0, r4
34187470:	bd10      	pop	{r4, pc}
34187472:	f7fd fba9 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187476:	fbb0 f0f4 	udiv	r0, r0, r4
3418747a:	bd10      	pop	{r4, pc}
3418747c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187480:	d17f      	bne.n	34187582 <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
34187482:	f7fd fdcf 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34187486:	fbb0 f0f4 	udiv	r0, r0, r4
3418748a:	bd10      	pop	{r4, pc}
3418748c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187490:	d173      	bne.n	3418757a <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
34187492:	f7fd fdc7 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
34187496:	fbb0 f0f4 	udiv	r0, r0, r4
3418749a:	bd10      	pop	{r4, pc}
3418749c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874a0:	d171      	bne.n	34187586 <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
341874a2:	f7fd fdbf 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341874a6:	fbb0 f0f4 	udiv	r0, r0, r4
341874aa:	bd10      	pop	{r4, pc}
341874ac:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874b0:	d165      	bne.n	3418757e <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
341874b2:	f7fd fdb7 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341874b6:	fbb0 f0f4 	udiv	r0, r0, r4
341874ba:	bd10      	pop	{r4, pc}
341874bc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874c0:	d159      	bne.n	34187576 <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
341874c2:	f7fd fdaf 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341874c6:	fbb0 f0f4 	udiv	r0, r0, r4
341874ca:	bd10      	pop	{r4, pc}
341874cc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874d0:	d15b      	bne.n	3418758a <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
341874d2:	f7fd fda7 	bl	34185024 <HAL_RCCEx_GetPLL4CLKFreq>
341874d6:	fbb0 f0f4 	udiv	r0, r0, r4
341874da:	bd10      	pop	{r4, pc}
341874dc:	2000      	movs	r0, #0
341874de:	bd10      	pop	{r4, pc}
341874e0:	f7fd fb72 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
341874e4:	fbb0 f0f4 	udiv	r0, r0, r4
341874e8:	bd10      	pop	{r4, pc}
341874ea:	2000      	movs	r0, #0
341874ec:	bd10      	pop	{r4, pc}
341874ee:	f7fd fb6b 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
341874f2:	fbb0 f0f4 	udiv	r0, r0, r4
341874f6:	bd10      	pop	{r4, pc}
341874f8:	f7fd fcda 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
341874fc:	fbb0 f0f4 	udiv	r0, r0, r4
34187500:	bd10      	pop	{r4, pc}
34187502:	f7fd fcd5 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34187506:	fbb0 f0f4 	udiv	r0, r0, r4
3418750a:	bd10      	pop	{r4, pc}
3418750c:	2000      	movs	r0, #0
3418750e:	bd10      	pop	{r4, pc}
34187510:	2000      	movs	r0, #0
34187512:	bd10      	pop	{r4, pc}
34187514:	f7fd fccc 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34187518:	fbb0 f0f4 	udiv	r0, r0, r4
3418751c:	bd10      	pop	{r4, pc}
3418751e:	2000      	movs	r0, #0
34187520:	bd10      	pop	{r4, pc}
34187522:	2000      	movs	r0, #0
34187524:	bd10      	pop	{r4, pc}
34187526:	f7fd fcc3 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
3418752a:	fbb0 f0f4 	udiv	r0, r0, r4
3418752e:	bd10      	pop	{r4, pc}
34187530:	f7fd fcbe 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
34187534:	fbb0 f0f4 	udiv	r0, r0, r4
34187538:	bd10      	pop	{r4, pc}
3418753a:	f7fd fcb9 	bl	34184eb0 <HAL_RCCEx_GetPLL3CLKFreq>
3418753e:	fbb0 f0f4 	udiv	r0, r0, r4
34187542:	bd10      	pop	{r4, pc}
34187544:	f7fd fb40 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187548:	fbb0 f0f4 	udiv	r0, r0, r4
3418754c:	bd10      	pop	{r4, pc}
3418754e:	2000      	movs	r0, #0
34187550:	f7ff bba5 	b.w	34186c9e <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187554:	2000      	movs	r0, #0
34187556:	bd10      	pop	{r4, pc}
34187558:	f7fd fb36 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
3418755c:	fbb0 f0f4 	udiv	r0, r0, r4
34187560:	bd10      	pop	{r4, pc}
34187562:	f7fd fb31 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187566:	fbb0 f0f4 	udiv	r0, r0, r4
3418756a:	bd10      	pop	{r4, pc}
3418756c:	f7fd fb2c 	bl	34184bc8 <HAL_RCCEx_GetPLL1CLKFreq>
34187570:	fbb0 f0f4 	udiv	r0, r0, r4
34187574:	bd10      	pop	{r4, pc}
34187576:	2000      	movs	r0, #0
34187578:	bd10      	pop	{r4, pc}
3418757a:	2000      	movs	r0, #0
3418757c:	bd10      	pop	{r4, pc}
3418757e:	2000      	movs	r0, #0
34187580:	bd10      	pop	{r4, pc}
34187582:	2000      	movs	r0, #0
34187584:	bd10      	pop	{r4, pc}
34187586:	2000      	movs	r0, #0
34187588:	bd10      	pop	{r4, pc}
3418758a:	2000      	movs	r0, #0
3418758c:	bd10      	pop	{r4, pc}
3418758e:	f7fb fa95 	bl	34182abc <HAL_RCC_GetSysClockFreq>
34187592:	4b06      	ldr	r3, [pc, #24]	@ (341875ac <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
34187594:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187596:	f3c3 5302 	ubfx	r3, r3, #20, #3
3418759a:	40d8      	lsrs	r0, r3
3418759c:	bd10      	pop	{r4, pc}
3418759e:	bf00      	nop
341875a0:	00bb8000 	.word	0x00bb8000
341875a4:	02dc6c00 	.word	0x02dc6c00
341875a8:	003d0900 	.word	0x003d0900
341875ac:	56028000 	.word	0x56028000

341875b0 <HAL_UART_Transmit>:
341875b0:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341875b4:	4698      	mov	r8, r3
341875b6:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
341875ba:	2b20      	cmp	r3, #32
341875bc:	d16d      	bne.n	3418769a <HAL_UART_Transmit+0xea>
341875be:	460f      	mov	r7, r1
341875c0:	b109      	cbz	r1, 341875c6 <HAL_UART_Transmit+0x16>
341875c2:	4616      	mov	r6, r2
341875c4:	b912      	cbnz	r2, 341875cc <HAL_UART_Transmit+0x1c>
341875c6:	2001      	movs	r0, #1
341875c8:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341875cc:	2321      	movs	r3, #33	@ 0x21
341875ce:	f04f 0900 	mov.w	r9, #0
341875d2:	4604      	mov	r4, r0
341875d4:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
341875d8:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
341875dc:	f7fa f80a 	bl	341815f4 <HAL_GetTick>
341875e0:	68a3      	ldr	r3, [r4, #8]
341875e2:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
341875e6:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
341875ea:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
341875ee:	4605      	mov	r5, r0
341875f0:	464e      	mov	r6, r9
341875f2:	d055      	beq.n	341876a0 <HAL_UART_Transmit+0xf0>
341875f4:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
341875f8:	6823      	ldr	r3, [r4, #0]
341875fa:	b292      	uxth	r2, r2
341875fc:	b342      	cbz	r2, 34187650 <HAL_UART_Transmit+0xa0>
341875fe:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187602:	d03d      	beq.n	34187680 <HAL_UART_Transmit+0xd0>
34187604:	f1b8 0f00 	cmp.w	r8, #0
34187608:	d057      	beq.n	341876ba <HAL_UART_Transmit+0x10a>
3418760a:	69da      	ldr	r2, [r3, #28]
3418760c:	0612      	lsls	r2, r2, #24
3418760e:	d409      	bmi.n	34187624 <HAL_UART_Transmit+0x74>
34187610:	f7f9 fff0 	bl	341815f4 <HAL_GetTick>
34187614:	1b40      	subs	r0, r0, r5
34187616:	4580      	cmp	r8, r0
34187618:	d354      	bcc.n	341876c4 <HAL_UART_Transmit+0x114>
3418761a:	6823      	ldr	r3, [r4, #0]
3418761c:	681a      	ldr	r2, [r3, #0]
3418761e:	69da      	ldr	r2, [r3, #28]
34187620:	0612      	lsls	r2, r2, #24
34187622:	d5f5      	bpl.n	34187610 <HAL_UART_Transmit+0x60>
34187624:	2f00      	cmp	r7, #0
34187626:	d032      	beq.n	3418768e <HAL_UART_Transmit+0xde>
34187628:	f817 2b01 	ldrb.w	r2, [r7], #1
3418762c:	629a      	str	r2, [r3, #40]	@ 0x28
3418762e:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
34187632:	f002 0221 	and.w	r2, r2, #33	@ 0x21
34187636:	2a21      	cmp	r2, #33	@ 0x21
34187638:	d1c5      	bne.n	341875c6 <HAL_UART_Transmit+0x16>
3418763a:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
3418763e:	3a01      	subs	r2, #1
34187640:	b292      	uxth	r2, r2
34187642:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
34187646:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
3418764a:	b292      	uxth	r2, r2
3418764c:	2a00      	cmp	r2, #0
3418764e:	d1d6      	bne.n	341875fe <HAL_UART_Transmit+0x4e>
34187650:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34187654:	d02a      	beq.n	341876ac <HAL_UART_Transmit+0xfc>
34187656:	f1b8 0f00 	cmp.w	r8, #0
3418765a:	d039      	beq.n	341876d0 <HAL_UART_Transmit+0x120>
3418765c:	69db      	ldr	r3, [r3, #28]
3418765e:	0659      	lsls	r1, r3, #25
34187660:	d409      	bmi.n	34187676 <HAL_UART_Transmit+0xc6>
34187662:	f7f9 ffc7 	bl	341815f4 <HAL_GetTick>
34187666:	1b43      	subs	r3, r0, r5
34187668:	4598      	cmp	r8, r3
3418766a:	d32b      	bcc.n	341876c4 <HAL_UART_Transmit+0x114>
3418766c:	6823      	ldr	r3, [r4, #0]
3418766e:	681a      	ldr	r2, [r3, #0]
34187670:	69db      	ldr	r3, [r3, #28]
34187672:	0659      	lsls	r1, r3, #25
34187674:	d5f5      	bpl.n	34187662 <HAL_UART_Transmit+0xb2>
34187676:	2320      	movs	r3, #32
34187678:	2000      	movs	r0, #0
3418767a:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418767e:	e7a3      	b.n	341875c8 <HAL_UART_Transmit+0x18>
34187680:	69da      	ldr	r2, [r3, #28]
34187682:	0610      	lsls	r0, r2, #24
34187684:	d4ce      	bmi.n	34187624 <HAL_UART_Transmit+0x74>
34187686:	69da      	ldr	r2, [r3, #28]
34187688:	0610      	lsls	r0, r2, #24
3418768a:	d5f9      	bpl.n	34187680 <HAL_UART_Transmit+0xd0>
3418768c:	e7ca      	b.n	34187624 <HAL_UART_Transmit+0x74>
3418768e:	f836 2b02 	ldrh.w	r2, [r6], #2
34187692:	f3c2 0208 	ubfx	r2, r2, #0, #9
34187696:	629a      	str	r2, [r3, #40]	@ 0x28
34187698:	e7c9      	b.n	3418762e <HAL_UART_Transmit+0x7e>
3418769a:	2002      	movs	r0, #2
3418769c:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341876a0:	6923      	ldr	r3, [r4, #16]
341876a2:	2b00      	cmp	r3, #0
341876a4:	d1a6      	bne.n	341875f4 <HAL_UART_Transmit+0x44>
341876a6:	463e      	mov	r6, r7
341876a8:	461f      	mov	r7, r3
341876aa:	e7a3      	b.n	341875f4 <HAL_UART_Transmit+0x44>
341876ac:	69da      	ldr	r2, [r3, #28]
341876ae:	0652      	lsls	r2, r2, #25
341876b0:	d4e1      	bmi.n	34187676 <HAL_UART_Transmit+0xc6>
341876b2:	69da      	ldr	r2, [r3, #28]
341876b4:	0652      	lsls	r2, r2, #25
341876b6:	d4de      	bmi.n	34187676 <HAL_UART_Transmit+0xc6>
341876b8:	e7f8      	b.n	341876ac <HAL_UART_Transmit+0xfc>
341876ba:	69da      	ldr	r2, [r3, #28]
341876bc:	0611      	lsls	r1, r2, #24
341876be:	d4b1      	bmi.n	34187624 <HAL_UART_Transmit+0x74>
341876c0:	f7f9 ff98 	bl	341815f4 <HAL_GetTick>
341876c4:	2320      	movs	r3, #32
341876c6:	2003      	movs	r0, #3
341876c8:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341876cc:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341876d0:	69db      	ldr	r3, [r3, #28]
341876d2:	065b      	lsls	r3, r3, #25
341876d4:	d5f4      	bpl.n	341876c0 <HAL_UART_Transmit+0x110>
341876d6:	e7ce      	b.n	34187676 <HAL_UART_Transmit+0xc6>

341876d8 <UART_AdvFeatureConfig>:
341876d8:	6a83      	ldr	r3, [r0, #40]	@ 0x28
341876da:	b410      	push	{r4}
341876dc:	071a      	lsls	r2, r3, #28
341876de:	d506      	bpl.n	341876ee <UART_AdvFeatureConfig+0x16>
341876e0:	6801      	ldr	r1, [r0, #0]
341876e2:	6b84      	ldr	r4, [r0, #56]	@ 0x38
341876e4:	684a      	ldr	r2, [r1, #4]
341876e6:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
341876ea:	4322      	orrs	r2, r4
341876ec:	604a      	str	r2, [r1, #4]
341876ee:	07dc      	lsls	r4, r3, #31
341876f0:	d506      	bpl.n	34187700 <UART_AdvFeatureConfig+0x28>
341876f2:	6801      	ldr	r1, [r0, #0]
341876f4:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
341876f6:	684a      	ldr	r2, [r1, #4]
341876f8:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
341876fc:	4322      	orrs	r2, r4
341876fe:	604a      	str	r2, [r1, #4]
34187700:	0799      	lsls	r1, r3, #30
34187702:	d506      	bpl.n	34187712 <UART_AdvFeatureConfig+0x3a>
34187704:	6801      	ldr	r1, [r0, #0]
34187706:	6b04      	ldr	r4, [r0, #48]	@ 0x30
34187708:	684a      	ldr	r2, [r1, #4]
3418770a:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
3418770e:	4322      	orrs	r2, r4
34187710:	604a      	str	r2, [r1, #4]
34187712:	075a      	lsls	r2, r3, #29
34187714:	d506      	bpl.n	34187724 <UART_AdvFeatureConfig+0x4c>
34187716:	6801      	ldr	r1, [r0, #0]
34187718:	6b44      	ldr	r4, [r0, #52]	@ 0x34
3418771a:	684a      	ldr	r2, [r1, #4]
3418771c:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
34187720:	4322      	orrs	r2, r4
34187722:	604a      	str	r2, [r1, #4]
34187724:	06dc      	lsls	r4, r3, #27
34187726:	d506      	bpl.n	34187736 <UART_AdvFeatureConfig+0x5e>
34187728:	6801      	ldr	r1, [r0, #0]
3418772a:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
3418772c:	688a      	ldr	r2, [r1, #8]
3418772e:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
34187732:	4322      	orrs	r2, r4
34187734:	608a      	str	r2, [r1, #8]
34187736:	0699      	lsls	r1, r3, #26
34187738:	d506      	bpl.n	34187748 <UART_AdvFeatureConfig+0x70>
3418773a:	6801      	ldr	r1, [r0, #0]
3418773c:	6c04      	ldr	r4, [r0, #64]	@ 0x40
3418773e:	688a      	ldr	r2, [r1, #8]
34187740:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
34187744:	4322      	orrs	r2, r4
34187746:	608a      	str	r2, [r1, #8]
34187748:	065a      	lsls	r2, r3, #25
3418774a:	d50a      	bpl.n	34187762 <UART_AdvFeatureConfig+0x8a>
3418774c:	6801      	ldr	r1, [r0, #0]
3418774e:	6c44      	ldr	r4, [r0, #68]	@ 0x44
34187750:	684a      	ldr	r2, [r1, #4]
34187752:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
34187756:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
3418775a:	ea42 0204 	orr.w	r2, r2, r4
3418775e:	604a      	str	r2, [r1, #4]
34187760:	d00b      	beq.n	3418777a <UART_AdvFeatureConfig+0xa2>
34187762:	061b      	lsls	r3, r3, #24
34187764:	d506      	bpl.n	34187774 <UART_AdvFeatureConfig+0x9c>
34187766:	6802      	ldr	r2, [r0, #0]
34187768:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
3418776a:	6853      	ldr	r3, [r2, #4]
3418776c:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
34187770:	430b      	orrs	r3, r1
34187772:	6053      	str	r3, [r2, #4]
34187774:	f85d 4b04 	ldr.w	r4, [sp], #4
34187778:	4770      	bx	lr
3418777a:	684a      	ldr	r2, [r1, #4]
3418777c:	6c84      	ldr	r4, [r0, #72]	@ 0x48
3418777e:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
34187782:	4322      	orrs	r2, r4
34187784:	604a      	str	r2, [r1, #4]
34187786:	e7ec      	b.n	34187762 <UART_AdvFeatureConfig+0x8a>

34187788 <UART_CheckIdleState>:
34187788:	b538      	push	{r3, r4, r5, lr}
3418778a:	2300      	movs	r3, #0
3418778c:	4604      	mov	r4, r0
3418778e:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
34187792:	f7f9 ff2f 	bl	341815f4 <HAL_GetTick>
34187796:	6821      	ldr	r1, [r4, #0]
34187798:	4605      	mov	r5, r0
3418779a:	680b      	ldr	r3, [r1, #0]
3418779c:	071b      	lsls	r3, r3, #28
3418779e:	d40f      	bmi.n	341877c0 <UART_CheckIdleState+0x38>
341877a0:	680b      	ldr	r3, [r1, #0]
341877a2:	075a      	lsls	r2, r3, #29
341877a4:	d431      	bmi.n	3418780a <UART_CheckIdleState+0x82>
341877a6:	2300      	movs	r3, #0
341877a8:	2220      	movs	r2, #32
341877aa:	4618      	mov	r0, r3
341877ac:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
341877b0:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
341877b4:	66e3      	str	r3, [r4, #108]	@ 0x6c
341877b6:	6723      	str	r3, [r4, #112]	@ 0x70
341877b8:	2300      	movs	r3, #0
341877ba:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
341877be:	bd38      	pop	{r3, r4, r5, pc}
341877c0:	69cb      	ldr	r3, [r1, #28]
341877c2:	0298      	lsls	r0, r3, #10
341877c4:	d4ec      	bmi.n	341877a0 <UART_CheckIdleState+0x18>
341877c6:	e00b      	b.n	341877e0 <UART_CheckIdleState+0x58>
341877c8:	681a      	ldr	r2, [r3, #0]
341877ca:	0752      	lsls	r2, r2, #29
341877cc:	d505      	bpl.n	341877da <UART_CheckIdleState+0x52>
341877ce:	69da      	ldr	r2, [r3, #28]
341877d0:	0710      	lsls	r0, r2, #28
341877d2:	d44b      	bmi.n	3418786c <UART_CheckIdleState+0xe4>
341877d4:	69da      	ldr	r2, [r3, #28]
341877d6:	0512      	lsls	r2, r2, #20
341877d8:	d476      	bmi.n	341878c8 <UART_CheckIdleState+0x140>
341877da:	69db      	ldr	r3, [r3, #28]
341877dc:	0298      	lsls	r0, r3, #10
341877de:	d4df      	bmi.n	341877a0 <UART_CheckIdleState+0x18>
341877e0:	f7f9 ff08 	bl	341815f4 <HAL_GetTick>
341877e4:	6823      	ldr	r3, [r4, #0]
341877e6:	1b42      	subs	r2, r0, r5
341877e8:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
341877ec:	4619      	mov	r1, r3
341877ee:	d3eb      	bcc.n	341877c8 <UART_CheckIdleState+0x40>
341877f0:	e853 2f00 	ldrex	r2, [r3]
341877f4:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
341877f8:	e843 2100 	strex	r1, r2, [r3]
341877fc:	2900      	cmp	r1, #0
341877fe:	d1f7      	bne.n	341877f0 <UART_CheckIdleState+0x68>
34187800:	2320      	movs	r3, #32
34187802:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187806:	2003      	movs	r0, #3
34187808:	e7d6      	b.n	341877b8 <UART_CheckIdleState+0x30>
3418780a:	69cb      	ldr	r3, [r1, #28]
3418780c:	025b      	lsls	r3, r3, #9
3418780e:	d4ca      	bmi.n	341877a6 <UART_CheckIdleState+0x1e>
34187810:	e00d      	b.n	3418782e <UART_CheckIdleState+0xa6>
34187812:	681a      	ldr	r2, [r3, #0]
34187814:	0750      	lsls	r0, r2, #29
34187816:	d507      	bpl.n	34187828 <UART_CheckIdleState+0xa0>
34187818:	69da      	ldr	r2, [r3, #28]
3418781a:	0711      	lsls	r1, r2, #28
3418781c:	f100 8082 	bmi.w	34187924 <UART_CheckIdleState+0x19c>
34187820:	69da      	ldr	r2, [r3, #28]
34187822:	0512      	lsls	r2, r2, #20
34187824:	f100 80ac 	bmi.w	34187980 <UART_CheckIdleState+0x1f8>
34187828:	69db      	ldr	r3, [r3, #28]
3418782a:	025b      	lsls	r3, r3, #9
3418782c:	d4bb      	bmi.n	341877a6 <UART_CheckIdleState+0x1e>
3418782e:	f7f9 fee1 	bl	341815f4 <HAL_GetTick>
34187832:	1b43      	subs	r3, r0, r5
34187834:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34187838:	6823      	ldr	r3, [r4, #0]
3418783a:	d3ea      	bcc.n	34187812 <UART_CheckIdleState+0x8a>
3418783c:	e853 2f00 	ldrex	r2, [r3]
34187840:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187844:	e843 2100 	strex	r1, r2, [r3]
34187848:	2900      	cmp	r1, #0
3418784a:	d1f7      	bne.n	3418783c <UART_CheckIdleState+0xb4>
3418784c:	f103 0208 	add.w	r2, r3, #8
34187850:	e852 2f00 	ldrex	r2, [r2]
34187854:	f022 0201 	bic.w	r2, r2, #1
34187858:	f103 0008 	add.w	r0, r3, #8
3418785c:	e840 2100 	strex	r1, r2, [r0]
34187860:	2900      	cmp	r1, #0
34187862:	d1f3      	bne.n	3418784c <UART_CheckIdleState+0xc4>
34187864:	2320      	movs	r3, #32
34187866:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
3418786a:	e7cc      	b.n	34187806 <UART_CheckIdleState+0x7e>
3418786c:	2208      	movs	r2, #8
3418786e:	621a      	str	r2, [r3, #32]
34187870:	e853 2f00 	ldrex	r2, [r3]
34187874:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187878:	e843 2100 	strex	r1, r2, [r3]
3418787c:	2900      	cmp	r1, #0
3418787e:	d1f7      	bne.n	34187870 <UART_CheckIdleState+0xe8>
34187880:	4856      	ldr	r0, [pc, #344]	@ (341879dc <UART_CheckIdleState+0x254>)
34187882:	f103 0208 	add.w	r2, r3, #8
34187886:	e852 2f00 	ldrex	r2, [r2]
3418788a:	4002      	ands	r2, r0
3418788c:	f103 0508 	add.w	r5, r3, #8
34187890:	e845 2100 	strex	r1, r2, [r5]
34187894:	2900      	cmp	r1, #0
34187896:	d1f4      	bne.n	34187882 <UART_CheckIdleState+0xfa>
34187898:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
3418789a:	2a01      	cmp	r2, #1
3418789c:	d00b      	beq.n	341878b6 <UART_CheckIdleState+0x12e>
3418789e:	2200      	movs	r2, #0
341878a0:	2020      	movs	r0, #32
341878a2:	2108      	movs	r1, #8
341878a4:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
341878a8:	6762      	str	r2, [r4, #116]	@ 0x74
341878aa:	66e2      	str	r2, [r4, #108]	@ 0x6c
341878ac:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341878b0:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341878b4:	e79c      	b.n	341877f0 <UART_CheckIdleState+0x68>
341878b6:	e853 2f00 	ldrex	r2, [r3]
341878ba:	f022 0210 	bic.w	r2, r2, #16
341878be:	e843 2100 	strex	r1, r2, [r3]
341878c2:	2900      	cmp	r1, #0
341878c4:	d1f7      	bne.n	341878b6 <UART_CheckIdleState+0x12e>
341878c6:	e7ea      	b.n	3418789e <UART_CheckIdleState+0x116>
341878c8:	f44f 6200 	mov.w	r2, #2048	@ 0x800
341878cc:	621a      	str	r2, [r3, #32]
341878ce:	e853 2f00 	ldrex	r2, [r3]
341878d2:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341878d6:	e843 2100 	strex	r1, r2, [r3]
341878da:	2900      	cmp	r1, #0
341878dc:	d1f7      	bne.n	341878ce <UART_CheckIdleState+0x146>
341878de:	483f      	ldr	r0, [pc, #252]	@ (341879dc <UART_CheckIdleState+0x254>)
341878e0:	f103 0208 	add.w	r2, r3, #8
341878e4:	e852 2f00 	ldrex	r2, [r2]
341878e8:	4002      	ands	r2, r0
341878ea:	f103 0508 	add.w	r5, r3, #8
341878ee:	e845 2100 	strex	r1, r2, [r5]
341878f2:	2900      	cmp	r1, #0
341878f4:	d1f4      	bne.n	341878e0 <UART_CheckIdleState+0x158>
341878f6:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341878f8:	2a01      	cmp	r2, #1
341878fa:	d00a      	beq.n	34187912 <UART_CheckIdleState+0x18a>
341878fc:	2200      	movs	r2, #0
341878fe:	2120      	movs	r1, #32
34187900:	6762      	str	r2, [r4, #116]	@ 0x74
34187902:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34187906:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
3418790a:	66e2      	str	r2, [r4, #108]	@ 0x6c
3418790c:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187910:	e76e      	b.n	341877f0 <UART_CheckIdleState+0x68>
34187912:	e853 2f00 	ldrex	r2, [r3]
34187916:	f022 0210 	bic.w	r2, r2, #16
3418791a:	e843 2100 	strex	r1, r2, [r3]
3418791e:	2900      	cmp	r1, #0
34187920:	d1f7      	bne.n	34187912 <UART_CheckIdleState+0x18a>
34187922:	e7eb      	b.n	341878fc <UART_CheckIdleState+0x174>
34187924:	2208      	movs	r2, #8
34187926:	621a      	str	r2, [r3, #32]
34187928:	e853 2f00 	ldrex	r2, [r3]
3418792c:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187930:	e843 2100 	strex	r1, r2, [r3]
34187934:	2900      	cmp	r1, #0
34187936:	d1f7      	bne.n	34187928 <UART_CheckIdleState+0x1a0>
34187938:	4828      	ldr	r0, [pc, #160]	@ (341879dc <UART_CheckIdleState+0x254>)
3418793a:	f103 0208 	add.w	r2, r3, #8
3418793e:	e852 2f00 	ldrex	r2, [r2]
34187942:	4002      	ands	r2, r0
34187944:	f103 0508 	add.w	r5, r3, #8
34187948:	e845 2100 	strex	r1, r2, [r5]
3418794c:	2900      	cmp	r1, #0
3418794e:	d1f4      	bne.n	3418793a <UART_CheckIdleState+0x1b2>
34187950:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187952:	2a01      	cmp	r2, #1
34187954:	d00b      	beq.n	3418796e <UART_CheckIdleState+0x1e6>
34187956:	2200      	movs	r2, #0
34187958:	2020      	movs	r0, #32
3418795a:	2108      	movs	r1, #8
3418795c:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34187960:	6762      	str	r2, [r4, #116]	@ 0x74
34187962:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187964:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187968:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
3418796c:	e766      	b.n	3418783c <UART_CheckIdleState+0xb4>
3418796e:	e853 2f00 	ldrex	r2, [r3]
34187972:	f022 0210 	bic.w	r2, r2, #16
34187976:	e843 2100 	strex	r1, r2, [r3]
3418797a:	2900      	cmp	r1, #0
3418797c:	d1f7      	bne.n	3418796e <UART_CheckIdleState+0x1e6>
3418797e:	e7ea      	b.n	34187956 <UART_CheckIdleState+0x1ce>
34187980:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34187984:	621a      	str	r2, [r3, #32]
34187986:	e853 2f00 	ldrex	r2, [r3]
3418798a:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
3418798e:	e843 2100 	strex	r1, r2, [r3]
34187992:	2900      	cmp	r1, #0
34187994:	d1f7      	bne.n	34187986 <UART_CheckIdleState+0x1fe>
34187996:	4811      	ldr	r0, [pc, #68]	@ (341879dc <UART_CheckIdleState+0x254>)
34187998:	f103 0208 	add.w	r2, r3, #8
3418799c:	e852 2f00 	ldrex	r2, [r2]
341879a0:	4002      	ands	r2, r0
341879a2:	f103 0508 	add.w	r5, r3, #8
341879a6:	e845 2100 	strex	r1, r2, [r5]
341879aa:	2900      	cmp	r1, #0
341879ac:	d1f4      	bne.n	34187998 <UART_CheckIdleState+0x210>
341879ae:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341879b0:	2a01      	cmp	r2, #1
341879b2:	d00a      	beq.n	341879ca <UART_CheckIdleState+0x242>
341879b4:	2200      	movs	r2, #0
341879b6:	2120      	movs	r1, #32
341879b8:	6762      	str	r2, [r4, #116]	@ 0x74
341879ba:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
341879be:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341879c2:	66e2      	str	r2, [r4, #108]	@ 0x6c
341879c4:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341879c8:	e738      	b.n	3418783c <UART_CheckIdleState+0xb4>
341879ca:	e853 2f00 	ldrex	r2, [r3]
341879ce:	f022 0210 	bic.w	r2, r2, #16
341879d2:	e843 2100 	strex	r1, r2, [r3]
341879d6:	2900      	cmp	r1, #0
341879d8:	d1f7      	bne.n	341879ca <UART_CheckIdleState+0x242>
341879da:	e7eb      	b.n	341879b4 <UART_CheckIdleState+0x22c>
341879dc:	effffffe 	.word	0xeffffffe

341879e0 <HAL_UART_Init>:
341879e0:	2800      	cmp	r0, #0
341879e2:	f000 80e2 	beq.w	34187baa <HAL_UART_Init+0x1ca>
341879e6:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
341879ea:	b570      	push	{r4, r5, r6, lr}
341879ec:	4604      	mov	r4, r0
341879ee:	2b00      	cmp	r3, #0
341879f0:	d061      	beq.n	34187ab6 <HAL_UART_Init+0xd6>
341879f2:	2324      	movs	r3, #36	@ 0x24
341879f4:	6825      	ldr	r5, [r4, #0]
341879f6:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341879fa:	682b      	ldr	r3, [r5, #0]
341879fc:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
341879fe:	f023 0301 	bic.w	r3, r3, #1
34187a02:	602b      	str	r3, [r5, #0]
34187a04:	2a00      	cmp	r2, #0
34187a06:	d152      	bne.n	34187aae <HAL_UART_Init+0xce>
34187a08:	6926      	ldr	r6, [r4, #16]
34187a0a:	68a3      	ldr	r3, [r4, #8]
34187a0c:	6961      	ldr	r1, [r4, #20]
34187a0e:	4333      	orrs	r3, r6
34187a10:	6828      	ldr	r0, [r5, #0]
34187a12:	69e2      	ldr	r2, [r4, #28]
34187a14:	430b      	orrs	r3, r1
34187a16:	499a      	ldr	r1, [pc, #616]	@ (34187c80 <HAL_UART_Init+0x2a0>)
34187a18:	4313      	orrs	r3, r2
34187a1a:	4001      	ands	r1, r0
34187a1c:	430b      	orrs	r3, r1
34187a1e:	602b      	str	r3, [r5, #0]
34187a20:	686b      	ldr	r3, [r5, #4]
34187a22:	68e0      	ldr	r0, [r4, #12]
34187a24:	4997      	ldr	r1, [pc, #604]	@ (34187c84 <HAL_UART_Init+0x2a4>)
34187a26:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
34187a2a:	4303      	orrs	r3, r0
34187a2c:	428d      	cmp	r5, r1
34187a2e:	606b      	str	r3, [r5, #4]
34187a30:	6a66      	ldr	r6, [r4, #36]	@ 0x24
34187a32:	69a3      	ldr	r3, [r4, #24]
34187a34:	f000 8113 	beq.w	34187c5e <HAL_UART_Init+0x27e>
34187a38:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
34187a3c:	428d      	cmp	r5, r1
34187a3e:	f000 80b9 	beq.w	34187bb4 <HAL_UART_Init+0x1d4>
34187a42:	68a9      	ldr	r1, [r5, #8]
34187a44:	6a20      	ldr	r0, [r4, #32]
34187a46:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
34187a4a:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
34187a4e:	4303      	orrs	r3, r0
34187a50:	430b      	orrs	r3, r1
34187a52:	60ab      	str	r3, [r5, #8]
34187a54:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187a56:	498c      	ldr	r1, [pc, #560]	@ (34187c88 <HAL_UART_Init+0x2a8>)
34187a58:	f023 030f 	bic.w	r3, r3, #15
34187a5c:	4333      	orrs	r3, r6
34187a5e:	428d      	cmp	r5, r1
34187a60:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187a62:	d02d      	beq.n	34187ac0 <HAL_UART_Init+0xe0>
34187a64:	4b89      	ldr	r3, [pc, #548]	@ (34187c8c <HAL_UART_Init+0x2ac>)
34187a66:	429d      	cmp	r5, r3
34187a68:	d065      	beq.n	34187b36 <HAL_UART_Init+0x156>
34187a6a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187a6e:	429d      	cmp	r5, r3
34187a70:	f000 8098 	beq.w	34187ba4 <HAL_UART_Init+0x1c4>
34187a74:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187a78:	429d      	cmp	r5, r3
34187a7a:	f000 8088 	beq.w	34187b8e <HAL_UART_Init+0x1ae>
34187a7e:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
34187a82:	f000 8094 	beq.w	34187bae <HAL_UART_Init+0x1ce>
34187a86:	4b82      	ldr	r3, [pc, #520]	@ (34187c90 <HAL_UART_Init+0x2b0>)
34187a88:	429d      	cmp	r5, r3
34187a8a:	f000 80da 	beq.w	34187c42 <HAL_UART_Init+0x262>
34187a8e:	4b81      	ldr	r3, [pc, #516]	@ (34187c94 <HAL_UART_Init+0x2b4>)
34187a90:	429d      	cmp	r5, r3
34187a92:	f000 80cc 	beq.w	34187c2e <HAL_UART_Init+0x24e>
34187a96:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187a9a:	429d      	cmp	r5, r3
34187a9c:	f000 80d4 	beq.w	34187c48 <HAL_UART_Init+0x268>
34187aa0:	4b7d      	ldr	r3, [pc, #500]	@ (34187c98 <HAL_UART_Init+0x2b8>)
34187aa2:	429d      	cmp	r5, r3
34187aa4:	f040 80d3 	bne.w	34187c4e <HAL_UART_Init+0x26e>
34187aa8:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
34187aac:	e00a      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187aae:	4620      	mov	r0, r4
34187ab0:	f7ff fe12 	bl	341876d8 <UART_AdvFeatureConfig>
34187ab4:	e7a8      	b.n	34187a08 <HAL_UART_Init+0x28>
34187ab6:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
34187aba:	f000 f9dd 	bl	34187e78 <HAL_UART_MspInit>
34187abe:	e798      	b.n	341879f2 <HAL_UART_Init+0x12>
34187ac0:	f44f 7180 	mov.w	r1, #256	@ 0x100
34187ac4:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187ac8:	f04f 0000 	mov.w	r0, #0
34187acc:	d03a      	beq.n	34187b44 <HAL_UART_Init+0x164>
34187ace:	f7fe fcf3 	bl	341864b8 <HAL_RCCEx_GetPeriphCLKFreq>
34187ad2:	b1c8      	cbz	r0, 34187b08 <HAL_UART_Init+0x128>
34187ad4:	4a71      	ldr	r2, [pc, #452]	@ (34187c9c <HAL_UART_Init+0x2bc>)
34187ad6:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187ad8:	6863      	ldr	r3, [r4, #4]
34187ada:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187ade:	f64f 72ef 	movw	r2, #65519	@ 0xffef
34187ae2:	fbb0 f0f1 	udiv	r0, r0, r1
34187ae6:	eb00 0053 	add.w	r0, r0, r3, lsr #1
34187aea:	fbb0 f0f3 	udiv	r0, r0, r3
34187aee:	f1a0 0310 	sub.w	r3, r0, #16
34187af2:	4293      	cmp	r3, r2
34187af4:	d84e      	bhi.n	34187b94 <HAL_UART_Init+0x1b4>
34187af6:	2200      	movs	r2, #0
34187af8:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
34187afc:	6823      	ldr	r3, [r4, #0]
34187afe:	60d8      	str	r0, [r3, #12]
34187b00:	6762      	str	r2, [r4, #116]	@ 0x74
34187b02:	66a1      	str	r1, [r4, #104]	@ 0x68
34187b04:	67a2      	str	r2, [r4, #120]	@ 0x78
34187b06:	e005      	b.n	34187b14 <HAL_UART_Init+0x134>
34187b08:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187b0c:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187b10:	6823      	ldr	r3, [r4, #0]
34187b12:	66a2      	str	r2, [r4, #104]	@ 0x68
34187b14:	685a      	ldr	r2, [r3, #4]
34187b16:	4620      	mov	r0, r4
34187b18:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34187b1c:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
34187b20:	605a      	str	r2, [r3, #4]
34187b22:	689a      	ldr	r2, [r3, #8]
34187b24:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
34187b28:	609a      	str	r2, [r3, #8]
34187b2a:	681a      	ldr	r2, [r3, #0]
34187b2c:	f042 0201 	orr.w	r2, r2, #1
34187b30:	601a      	str	r2, [r3, #0]
34187b32:	f7ff be29 	b.w	34187788 <UART_CheckIdleState>
34187b36:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187b3a:	f44f 7100 	mov.w	r1, #512	@ 0x200
34187b3e:	f04f 0000 	mov.w	r0, #0
34187b42:	d1c4      	bne.n	34187ace <HAL_UART_Init+0xee>
34187b44:	f7fe fcb8 	bl	341864b8 <HAL_RCCEx_GetPeriphCLKFreq>
34187b48:	2800      	cmp	r0, #0
34187b4a:	d0dd      	beq.n	34187b08 <HAL_UART_Init+0x128>
34187b4c:	4a53      	ldr	r2, [pc, #332]	@ (34187c9c <HAL_UART_Init+0x2bc>)
34187b4e:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187b50:	6863      	ldr	r3, [r4, #4]
34187b52:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187b56:	085a      	lsrs	r2, r3, #1
34187b58:	fbb0 f0f1 	udiv	r0, r0, r1
34187b5c:	eb02 0240 	add.w	r2, r2, r0, lsl #1
34187b60:	fbb2 f2f3 	udiv	r2, r2, r3
34187b64:	f64f 71ef 	movw	r1, #65519	@ 0xffef
34187b68:	f1a2 0310 	sub.w	r3, r2, #16
34187b6c:	428b      	cmp	r3, r1
34187b6e:	d811      	bhi.n	34187b94 <HAL_UART_Init+0x1b4>
34187b70:	2000      	movs	r0, #0
34187b72:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
34187b76:	f022 010f 	bic.w	r1, r2, #15
34187b7a:	6823      	ldr	r3, [r4, #0]
34187b7c:	b289      	uxth	r1, r1
34187b7e:	f3c2 0242 	ubfx	r2, r2, #1, #3
34187b82:	430a      	orrs	r2, r1
34187b84:	60da      	str	r2, [r3, #12]
34187b86:	6760      	str	r0, [r4, #116]	@ 0x74
34187b88:	66a5      	str	r5, [r4, #104]	@ 0x68
34187b8a:	67a0      	str	r0, [r4, #120]	@ 0x78
34187b8c:	e7c2      	b.n	34187b14 <HAL_UART_Init+0x134>
34187b8e:	f44f 6100 	mov.w	r1, #2048	@ 0x800
34187b92:	e797      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187b94:	2300      	movs	r3, #0
34187b96:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187b9a:	2001      	movs	r0, #1
34187b9c:	6763      	str	r3, [r4, #116]	@ 0x74
34187b9e:	66a2      	str	r2, [r4, #104]	@ 0x68
34187ba0:	67a3      	str	r3, [r4, #120]	@ 0x78
34187ba2:	bd70      	pop	{r4, r5, r6, pc}
34187ba4:	f44f 6180 	mov.w	r1, #1024	@ 0x400
34187ba8:	e78c      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187baa:	2001      	movs	r0, #1
34187bac:	4770      	bx	lr
34187bae:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
34187bb2:	e787      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187bb4:	2000      	movs	r0, #0
34187bb6:	2100      	movs	r1, #0
34187bb8:	68aa      	ldr	r2, [r5, #8]
34187bba:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187bbe:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187bc2:	431a      	orrs	r2, r3
34187bc4:	60aa      	str	r2, [r5, #8]
34187bc6:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187bc8:	f023 030f 	bic.w	r3, r3, #15
34187bcc:	4333      	orrs	r3, r6
34187bce:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187bd0:	f7fe fc72 	bl	341864b8 <HAL_RCCEx_GetPeriphCLKFreq>
34187bd4:	b370      	cbz	r0, 34187c34 <HAL_UART_Init+0x254>
34187bd6:	4b31      	ldr	r3, [pc, #196]	@ (34187c9c <HAL_UART_Init+0x2bc>)
34187bd8:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34187bda:	6865      	ldr	r5, [r4, #4]
34187bdc:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
34187be0:	eb05 0345 	add.w	r3, r5, r5, lsl #1
34187be4:	fbb0 f1f2 	udiv	r1, r0, r2
34187be8:	4299      	cmp	r1, r3
34187bea:	d3d3      	bcc.n	34187b94 <HAL_UART_Init+0x1b4>
34187bec:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
34187bf0:	d8d0      	bhi.n	34187b94 <HAL_UART_Init+0x1b4>
34187bf2:	2300      	movs	r3, #0
34187bf4:	4619      	mov	r1, r3
34187bf6:	f7f8 fdcb 	bl	34180790 <__aeabi_uldivmod>
34187bfa:	0869      	lsrs	r1, r5, #1
34187bfc:	4603      	mov	r3, r0
34187bfe:	f44f 7680 	mov.w	r6, #256	@ 0x100
34187c02:	4608      	mov	r0, r1
34187c04:	2100      	movs	r1, #0
34187c06:	462a      	mov	r2, r5
34187c08:	fbe3 0106 	umlal	r0, r1, r3, r6
34187c0c:	2300      	movs	r3, #0
34187c0e:	f7f8 fdbf 	bl	34180790 <__aeabi_uldivmod>
34187c12:	4b23      	ldr	r3, [pc, #140]	@ (34187ca0 <HAL_UART_Init+0x2c0>)
34187c14:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
34187c18:	429a      	cmp	r2, r3
34187c1a:	d8bb      	bhi.n	34187b94 <HAL_UART_Init+0x1b4>
34187c1c:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187c20:	2100      	movs	r1, #0
34187c22:	6823      	ldr	r3, [r4, #0]
34187c24:	60d8      	str	r0, [r3, #12]
34187c26:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
34187c2a:	66a2      	str	r2, [r4, #104]	@ 0x68
34187c2c:	e772      	b.n	34187b14 <HAL_UART_Init+0x134>
34187c2e:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
34187c32:	e747      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187c34:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187c38:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187c3c:	6823      	ldr	r3, [r4, #0]
34187c3e:	66a2      	str	r2, [r4, #104]	@ 0x68
34187c40:	e768      	b.n	34187b14 <HAL_UART_Init+0x134>
34187c42:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
34187c46:	e73d      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187c48:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
34187c4c:	e73a      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187c4e:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
34187c52:	1a69      	subs	r1, r5, r1
34187c54:	fab1 f181 	clz	r1, r1
34187c58:	0949      	lsrs	r1, r1, #5
34187c5a:	0449      	lsls	r1, r1, #17
34187c5c:	e732      	b.n	34187ac4 <HAL_UART_Init+0xe4>
34187c5e:	68aa      	ldr	r2, [r5, #8]
34187c60:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
34187c64:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187c68:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187c6c:	431a      	orrs	r2, r3
34187c6e:	60aa      	str	r2, [r5, #8]
34187c70:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187c72:	2100      	movs	r1, #0
34187c74:	f023 030f 	bic.w	r3, r3, #15
34187c78:	4333      	orrs	r3, r6
34187c7a:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187c7c:	e7a8      	b.n	34187bd0 <HAL_UART_Init+0x1f0>
34187c7e:	bf00      	nop
34187c80:	cfff69f3 	.word	0xcfff69f3
34187c84:	56000c00 	.word	0x56000c00
34187c88:	52001000 	.word	0x52001000
34187c8c:	50004400 	.word	0x50004400
34187c90:	52001400 	.word	0x52001400
34187c94:	50007800 	.word	0x50007800
34187c98:	52001800 	.word	0x52001800
34187c9c:	3418b680 	.word	0x3418b680
34187ca0:	000ffcff 	.word	0x000ffcff

34187ca4 <HAL_UARTEx_DisableFifoMode>:
34187ca4:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187ca8:	2a01      	cmp	r2, #1
34187caa:	d017      	beq.n	34187cdc <HAL_UARTEx_DisableFifoMode+0x38>
34187cac:	4603      	mov	r3, r0
34187cae:	2024      	movs	r0, #36	@ 0x24
34187cb0:	2100      	movs	r1, #0
34187cb2:	b430      	push	{r4, r5}
34187cb4:	2520      	movs	r5, #32
34187cb6:	681a      	ldr	r2, [r3, #0]
34187cb8:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187cbc:	6814      	ldr	r4, [r2, #0]
34187cbe:	6810      	ldr	r0, [r2, #0]
34187cc0:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
34187cc4:	f020 0001 	bic.w	r0, r0, #1
34187cc8:	6010      	str	r0, [r2, #0]
34187cca:	6659      	str	r1, [r3, #100]	@ 0x64
34187ccc:	6014      	str	r4, [r2, #0]
34187cce:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
34187cd2:	4608      	mov	r0, r1
34187cd4:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187cd8:	bc30      	pop	{r4, r5}
34187cda:	4770      	bx	lr
34187cdc:	2002      	movs	r0, #2
34187cde:	4770      	bx	lr

34187ce0 <HAL_UARTEx_SetTxFifoThreshold>:
34187ce0:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187ce4:	2a01      	cmp	r2, #1
34187ce6:	d038      	beq.n	34187d5a <HAL_UARTEx_SetTxFifoThreshold+0x7a>
34187ce8:	4603      	mov	r3, r0
34187cea:	2024      	movs	r0, #36	@ 0x24
34187cec:	681a      	ldr	r2, [r3, #0]
34187cee:	b570      	push	{r4, r5, r6, lr}
34187cf0:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187cf4:	6814      	ldr	r4, [r2, #0]
34187cf6:	6810      	ldr	r0, [r2, #0]
34187cf8:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187cfa:	f020 0001 	bic.w	r0, r0, #1
34187cfe:	6010      	str	r0, [r2, #0]
34187d00:	6890      	ldr	r0, [r2, #8]
34187d02:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
34187d06:	4301      	orrs	r1, r0
34187d08:	6091      	str	r1, [r2, #8]
34187d0a:	b31d      	cbz	r5, 34187d54 <HAL_UARTEx_SetTxFifoThreshold+0x74>
34187d0c:	6891      	ldr	r1, [r2, #8]
34187d0e:	6890      	ldr	r0, [r2, #8]
34187d10:	4e13      	ldr	r6, [pc, #76]	@ (34187d60 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
34187d12:	4d14      	ldr	r5, [pc, #80]	@ (34187d64 <HAL_UARTEx_SetTxFifoThreshold+0x84>)
34187d14:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187d18:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187d1c:	f816 000e 	ldrb.w	r0, [r6, lr]
34187d20:	f816 100c 	ldrb.w	r1, [r6, ip]
34187d24:	f815 600e 	ldrb.w	r6, [r5, lr]
34187d28:	f815 500c 	ldrb.w	r5, [r5, ip]
34187d2c:	0100      	lsls	r0, r0, #4
34187d2e:	0109      	lsls	r1, r1, #4
34187d30:	fbb0 f0f6 	udiv	r0, r0, r6
34187d34:	fbb1 f1f5 	udiv	r1, r1, r5
34187d38:	f04f 0c00 	mov.w	ip, #0
34187d3c:	2520      	movs	r5, #32
34187d3e:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187d42:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187d46:	6014      	str	r4, [r2, #0]
34187d48:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187d4c:	4660      	mov	r0, ip
34187d4e:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187d52:	bd70      	pop	{r4, r5, r6, pc}
34187d54:	2101      	movs	r1, #1
34187d56:	4608      	mov	r0, r1
34187d58:	e7ee      	b.n	34187d38 <HAL_UARTEx_SetTxFifoThreshold+0x58>
34187d5a:	2002      	movs	r0, #2
34187d5c:	4770      	bx	lr
34187d5e:	bf00      	nop
34187d60:	3418b6a0 	.word	0x3418b6a0
34187d64:	3418b698 	.word	0x3418b698

34187d68 <HAL_UARTEx_SetRxFifoThreshold>:
34187d68:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187d6c:	2a01      	cmp	r2, #1
34187d6e:	d038      	beq.n	34187de2 <HAL_UARTEx_SetRxFifoThreshold+0x7a>
34187d70:	4603      	mov	r3, r0
34187d72:	2024      	movs	r0, #36	@ 0x24
34187d74:	681a      	ldr	r2, [r3, #0]
34187d76:	b570      	push	{r4, r5, r6, lr}
34187d78:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187d7c:	6814      	ldr	r4, [r2, #0]
34187d7e:	6810      	ldr	r0, [r2, #0]
34187d80:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187d82:	f020 0001 	bic.w	r0, r0, #1
34187d86:	6010      	str	r0, [r2, #0]
34187d88:	6890      	ldr	r0, [r2, #8]
34187d8a:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
34187d8e:	4301      	orrs	r1, r0
34187d90:	6091      	str	r1, [r2, #8]
34187d92:	b31d      	cbz	r5, 34187ddc <HAL_UARTEx_SetRxFifoThreshold+0x74>
34187d94:	6891      	ldr	r1, [r2, #8]
34187d96:	6890      	ldr	r0, [r2, #8]
34187d98:	4e13      	ldr	r6, [pc, #76]	@ (34187de8 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
34187d9a:	4d14      	ldr	r5, [pc, #80]	@ (34187dec <HAL_UARTEx_SetRxFifoThreshold+0x84>)
34187d9c:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187da0:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187da4:	f816 000e 	ldrb.w	r0, [r6, lr]
34187da8:	f816 100c 	ldrb.w	r1, [r6, ip]
34187dac:	f815 600e 	ldrb.w	r6, [r5, lr]
34187db0:	f815 500c 	ldrb.w	r5, [r5, ip]
34187db4:	0100      	lsls	r0, r0, #4
34187db6:	0109      	lsls	r1, r1, #4
34187db8:	fbb0 f0f6 	udiv	r0, r0, r6
34187dbc:	fbb1 f1f5 	udiv	r1, r1, r5
34187dc0:	f04f 0c00 	mov.w	ip, #0
34187dc4:	2520      	movs	r5, #32
34187dc6:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187dca:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187dce:	6014      	str	r4, [r2, #0]
34187dd0:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187dd4:	4660      	mov	r0, ip
34187dd6:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187dda:	bd70      	pop	{r4, r5, r6, pc}
34187ddc:	2101      	movs	r1, #1
34187dde:	4608      	mov	r0, r1
34187de0:	e7ee      	b.n	34187dc0 <HAL_UARTEx_SetRxFifoThreshold+0x58>
34187de2:	2002      	movs	r0, #2
34187de4:	4770      	bx	lr
34187de6:	bf00      	nop
34187de8:	3418b6a0 	.word	0x3418b6a0
34187dec:	3418b698 	.word	0x3418b698

34187df0 <BSP_LED_Init>:
34187df0:	2140      	movs	r1, #64	@ 0x40
34187df2:	b5f0      	push	{r4, r5, r6, r7, lr}
34187df4:	4a14      	ldr	r2, [pc, #80]	@ (34187e48 <BSP_LED_Init+0x58>)
34187df6:	b089      	sub	sp, #36	@ 0x24
34187df8:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
34187dfc:	4603      	mov	r3, r0
34187dfe:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
34187e02:	b9d0      	cbnz	r0, 34187e3a <BSP_LED_Init+0x4a>
34187e04:	9200      	str	r2, [sp, #0]
34187e06:	9a00      	ldr	r2, [sp, #0]
34187e08:	2701      	movs	r7, #1
34187e0a:	2400      	movs	r4, #0
34187e0c:	2203      	movs	r2, #3
34187e0e:	480f      	ldr	r0, [pc, #60]	@ (34187e4c <BSP_LED_Init+0x5c>)
34187e10:	490f      	ldr	r1, [pc, #60]	@ (34187e50 <BSP_LED_Init+0x60>)
34187e12:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
34187e16:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
34187e1a:	4628      	mov	r0, r5
34187e1c:	a903      	add	r1, sp, #12
34187e1e:	e9cd 4205 	strd	r4, r2, [sp, #20]
34187e22:	e9cd 6703 	strd	r6, r7, [sp, #12]
34187e26:	f7f9 fc51 	bl	341816cc <HAL_GPIO_Init>
34187e2a:	4628      	mov	r0, r5
34187e2c:	463a      	mov	r2, r7
34187e2e:	4631      	mov	r1, r6
34187e30:	f7f9 fe46 	bl	34181ac0 <HAL_GPIO_WritePin>
34187e34:	4620      	mov	r0, r4
34187e36:	b009      	add	sp, #36	@ 0x24
34187e38:	bdf0      	pop	{r4, r5, r6, r7, pc}
34187e3a:	2801      	cmp	r0, #1
34187e3c:	bf0b      	itete	eq
34187e3e:	9201      	streq	r2, [sp, #4]
34187e40:	9202      	strne	r2, [sp, #8]
34187e42:	9a01      	ldreq	r2, [sp, #4]
34187e44:	9a02      	ldrne	r2, [sp, #8]
34187e46:	e7df      	b.n	34187e08 <BSP_LED_Init+0x18>
34187e48:	56028000 	.word	0x56028000
34187e4c:	3418b6a8 	.word	0x3418b6a8
34187e50:	3418b6b4 	.word	0x3418b6b4

34187e54 <BSP_LED_On>:
34187e54:	b508      	push	{r3, lr}
34187e56:	4905      	ldr	r1, [pc, #20]	@ (34187e6c <BSP_LED_On+0x18>)
34187e58:	4b05      	ldr	r3, [pc, #20]	@ (34187e70 <BSP_LED_On+0x1c>)
34187e5a:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
34187e5e:	2200      	movs	r2, #0
34187e60:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
34187e64:	f7f9 fe2c 	bl	34181ac0 <HAL_GPIO_WritePin>
34187e68:	2000      	movs	r0, #0
34187e6a:	bd08      	pop	{r3, pc}
34187e6c:	3418b6b4 	.word	0x3418b6b4
34187e70:	3418b6a8 	.word	0x3418b6a8

34187e74 <HAL_MspInit>:
34187e74:	4770      	bx	lr
34187e76:	bf00      	nop

34187e78 <HAL_UART_MspInit>:
34187e78:	b570      	push	{r4, r5, r6, lr}
34187e7a:	2100      	movs	r1, #0
34187e7c:	4604      	mov	r4, r0
34187e7e:	b0ec      	sub	sp, #432	@ 0x1b0
34187e80:	f44f 72c8 	mov.w	r2, #400	@ 0x190
34187e84:	a808      	add	r0, sp, #32
34187e86:	e9cd 1102 	strd	r1, r1, [sp, #8]
34187e8a:	e9cd 1104 	strd	r1, r1, [sp, #16]
34187e8e:	9106      	str	r1, [sp, #24]
34187e90:	f001 fcee 	bl	34189870 <memset>
34187e94:	4b1c      	ldr	r3, [pc, #112]	@ (34187f08 <HAL_UART_MspInit+0x90>)
34187e96:	6822      	ldr	r2, [r4, #0]
34187e98:	429a      	cmp	r2, r3
34187e9a:	d001      	beq.n	34187ea0 <HAL_UART_MspInit+0x28>
34187e9c:	b06c      	add	sp, #432	@ 0x1b0
34187e9e:	bd70      	pop	{r4, r5, r6, pc}
34187ea0:	2200      	movs	r2, #0
34187ea2:	f44f 7380 	mov.w	r3, #256	@ 0x100
34187ea6:	4919      	ldr	r1, [pc, #100]	@ (34187f0c <HAL_UART_MspInit+0x94>)
34187ea8:	a808      	add	r0, sp, #32
34187eaa:	e9cd 2308 	strd	r2, r3, [sp, #32]
34187eae:	915c      	str	r1, [sp, #368]	@ 0x170
34187eb0:	f7fa fea4 	bl	34182bfc <HAL_RCCEx_PeriphCLKConfig>
34187eb4:	b9d8      	cbnz	r0, 34187eee <HAL_UART_MspInit+0x76>
34187eb6:	2410      	movs	r4, #16
34187eb8:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 34187ef8 <HAL_UART_MspInit+0x80>
34187ebc:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 34187f00 <HAL_UART_MspInit+0x88>
34187ec0:	2507      	movs	r5, #7
34187ec2:	4b13      	ldr	r3, [pc, #76]	@ (34187f10 <HAL_UART_MspInit+0x98>)
34187ec4:	a902      	add	r1, sp, #8
34187ec6:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
34187eca:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
34187ece:	4811      	ldr	r0, [pc, #68]	@ (34187f14 <HAL_UART_MspInit+0x9c>)
34187ed0:	9601      	str	r6, [sp, #4]
34187ed2:	9e01      	ldr	r6, [sp, #4]
34187ed4:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
34187ed8:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
34187edc:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34187ee0:	9300      	str	r3, [sp, #0]
34187ee2:	9b00      	ldr	r3, [sp, #0]
34187ee4:	9506      	str	r5, [sp, #24]
34187ee6:	f7f9 fbf1 	bl	341816cc <HAL_GPIO_Init>
34187eea:	b06c      	add	sp, #432	@ 0x1b0
34187eec:	bd70      	pop	{r4, r5, r6, pc}
34187eee:	f7f8 ffd3 	bl	34180e98 <Error_Handler>
34187ef2:	e7e0      	b.n	34187eb6 <HAL_UART_MspInit+0x3e>
34187ef4:	f3af 8000 	nop.w
34187ef8:	00000060 	.word	0x00000060
34187efc:	00000002 	.word	0x00000002
34187f00:	00000001 	.word	0x00000001
34187f04:	00000003 	.word	0x00000003
34187f08:	52001000 	.word	0x52001000
34187f0c:	07000030 	.word	0x07000030
34187f10:	56028000 	.word	0x56028000
34187f14:	56021000 	.word	0x56021000

34187f18 <NMI_Handler>:
34187f18:	e7fe      	b.n	34187f18 <NMI_Handler>
34187f1a:	bf00      	nop

34187f1c <HardFault_Handler>:
34187f1c:	e7fe      	b.n	34187f1c <HardFault_Handler>
34187f1e:	bf00      	nop

34187f20 <MemManage_Handler>:
34187f20:	e7fe      	b.n	34187f20 <MemManage_Handler>
34187f22:	bf00      	nop

34187f24 <BusFault_Handler>:
34187f24:	e7fe      	b.n	34187f24 <BusFault_Handler>
34187f26:	bf00      	nop

34187f28 <UsageFault_Handler>:
34187f28:	e7fe      	b.n	34187f28 <UsageFault_Handler>
34187f2a:	bf00      	nop

34187f2c <SecureFault_Handler>:
34187f2c:	e7fe      	b.n	34187f2c <SecureFault_Handler>
34187f2e:	bf00      	nop

34187f30 <SVC_Handler>:
34187f30:	4770      	bx	lr
34187f32:	bf00      	nop

34187f34 <DebugMon_Handler>:
34187f34:	4770      	bx	lr
34187f36:	bf00      	nop

34187f38 <PendSV_Handler>:
34187f38:	4770      	bx	lr
34187f3a:	bf00      	nop

34187f3c <SysTick_Handler>:
34187f3c:	f7f9 bb4e 	b.w	341815dc <HAL_IncTick>

34187f40 <_getpid>:
34187f40:	2001      	movs	r0, #1
34187f42:	4770      	bx	lr

34187f44 <_kill>:
34187f44:	b508      	push	{r3, lr}
34187f46:	f001 fce5 	bl	34189914 <__errno>
34187f4a:	2216      	movs	r2, #22
34187f4c:	4603      	mov	r3, r0
34187f4e:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34187f52:	601a      	str	r2, [r3, #0]
34187f54:	bd08      	pop	{r3, pc}
34187f56:	bf00      	nop

34187f58 <_exit>:
34187f58:	b508      	push	{r3, lr}
34187f5a:	f001 fcdb 	bl	34189914 <__errno>
34187f5e:	2316      	movs	r3, #22
34187f60:	6003      	str	r3, [r0, #0]
34187f62:	e7fe      	b.n	34187f62 <_exit+0xa>

34187f64 <_read>:
34187f64:	b570      	push	{r4, r5, r6, lr}
34187f66:	1e16      	subs	r6, r2, #0
34187f68:	dd07      	ble.n	34187f7a <_read+0x16>
34187f6a:	460c      	mov	r4, r1
34187f6c:	198d      	adds	r5, r1, r6
34187f6e:	f3af 8000 	nop.w
34187f72:	f804 0b01 	strb.w	r0, [r4], #1
34187f76:	42a5      	cmp	r5, r4
34187f78:	d1f9      	bne.n	34187f6e <_read+0xa>
34187f7a:	4630      	mov	r0, r6
34187f7c:	bd70      	pop	{r4, r5, r6, pc}
34187f7e:	bf00      	nop

34187f80 <_write>:
34187f80:	b570      	push	{r4, r5, r6, lr}
34187f82:	1e16      	subs	r6, r2, #0
34187f84:	dd07      	ble.n	34187f96 <_write+0x16>
34187f86:	460c      	mov	r4, r1
34187f88:	198d      	adds	r5, r1, r6
34187f8a:	f814 0b01 	ldrb.w	r0, [r4], #1
34187f8e:	f7f8 ff73 	bl	34180e78 <__io_putchar>
34187f92:	42a5      	cmp	r5, r4
34187f94:	d1f9      	bne.n	34187f8a <_write+0xa>
34187f96:	4630      	mov	r0, r6
34187f98:	bd70      	pop	{r4, r5, r6, pc}
34187f9a:	bf00      	nop

34187f9c <_close>:
34187f9c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34187fa0:	4770      	bx	lr
34187fa2:	bf00      	nop

34187fa4 <_fstat>:
34187fa4:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
34187fa8:	2000      	movs	r0, #0
34187faa:	604b      	str	r3, [r1, #4]
34187fac:	4770      	bx	lr
34187fae:	bf00      	nop

34187fb0 <_isatty>:
34187fb0:	2001      	movs	r0, #1
34187fb2:	4770      	bx	lr

34187fb4 <_lseek>:
34187fb4:	2000      	movs	r0, #0
34187fb6:	4770      	bx	lr

34187fb8 <_sbrk>:
34187fb8:	490d      	ldr	r1, [pc, #52]	@ (34187ff0 <_sbrk+0x38>)
34187fba:	4603      	mov	r3, r0
34187fbc:	b510      	push	{r4, lr}
34187fbe:	4a0d      	ldr	r2, [pc, #52]	@ (34187ff4 <_sbrk+0x3c>)
34187fc0:	4c0d      	ldr	r4, [pc, #52]	@ (34187ff8 <_sbrk+0x40>)
34187fc2:	6808      	ldr	r0, [r1, #0]
34187fc4:	1b12      	subs	r2, r2, r4
34187fc6:	b120      	cbz	r0, 34187fd2 <_sbrk+0x1a>
34187fc8:	4403      	add	r3, r0
34187fca:	4293      	cmp	r3, r2
34187fcc:	d807      	bhi.n	34187fde <_sbrk+0x26>
34187fce:	600b      	str	r3, [r1, #0]
34187fd0:	bd10      	pop	{r4, pc}
34187fd2:	4c0a      	ldr	r4, [pc, #40]	@ (34187ffc <_sbrk+0x44>)
34187fd4:	4620      	mov	r0, r4
34187fd6:	4403      	add	r3, r0
34187fd8:	4293      	cmp	r3, r2
34187fda:	600c      	str	r4, [r1, #0]
34187fdc:	d9f7      	bls.n	34187fce <_sbrk+0x16>
34187fde:	f001 fc99 	bl	34189914 <__errno>
34187fe2:	220c      	movs	r2, #12
34187fe4:	4603      	mov	r3, r0
34187fe6:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34187fea:	601a      	str	r2, [r3, #0]
34187fec:	bd10      	pop	{r4, pc}
34187fee:	bf00      	nop
34187ff0:	341cc410 	.word	0x341cc410
34187ff4:	34200000 	.word	0x34200000
34187ff8:	00002000 	.word	0x00002000
34187ffc:	341cc560 	.word	0x341cc560

34188000 <SystemInit>:
34188000:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
34188004:	4b54      	ldr	r3, [pc, #336]	@ (34188158 <SystemInit+0x158>)
34188006:	4c55      	ldr	r4, [pc, #340]	@ (3418815c <SystemInit+0x15c>)
34188008:	2200      	movs	r2, #0
3418800a:	609c      	str	r4, [r3, #8]
3418800c:	2001      	movs	r0, #1
3418800e:	f04f 0e04 	mov.w	lr, #4
34188012:	2705      	movs	r7, #5
34188014:	2606      	movs	r6, #6
34188016:	2407      	movs	r4, #7
34188018:	f04f 0902 	mov.w	r9, #2
3418801c:	f04f 0803 	mov.w	r8, #3
34188020:	f240 2587 	movw	r5, #647	@ 0x287
34188024:	494e      	ldr	r1, [pc, #312]	@ (34188160 <SystemInit+0x160>)
34188026:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
3418802a:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
3418802e:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
34188032:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
34188036:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
3418803a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418803e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188042:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
34188046:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418804a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418804e:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
34188052:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188056:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418805a:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
3418805e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188062:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188066:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
3418806a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418806e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188072:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
34188076:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418807a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418807e:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
34188082:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188086:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418808a:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
3418808e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188092:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188096:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
3418809a:	4c32      	ldr	r4, [pc, #200]	@ (34188164 <SystemInit+0x164>)
3418809c:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
341880a0:	689a      	ldr	r2, [r3, #8]
341880a2:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
341880a6:	6122      	str	r2, [r4, #16]
341880a8:	4a2f      	ldr	r2, [pc, #188]	@ (34188168 <SystemInit+0x168>)
341880aa:	2740      	movs	r7, #64	@ 0x40
341880ac:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
341880b0:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
341880b4:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
341880b8:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
341880bc:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
341880c0:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
341880c4:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
341880c8:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
341880cc:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
341880d0:	6565      	str	r5, [r4, #84]	@ 0x54
341880d2:	65e5      	str	r5, [r4, #92]	@ 0x5c
341880d4:	6465      	str	r5, [r4, #68]	@ 0x44
341880d6:	64e5      	str	r5, [r4, #76]	@ 0x4c
341880d8:	6665      	str	r5, [r4, #100]	@ 0x64
341880da:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
341880dc:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
341880e0:	63d5      	str	r5, [r2, #60]	@ 0x3c
341880e2:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
341880e4:	f045 0510 	orr.w	r5, r5, #16
341880e8:	63d5      	str	r5, [r2, #60]	@ 0x3c
341880ea:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
341880ec:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
341880f0:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341880f4:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
341880f8:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
341880fc:	f042 0210 	orr.w	r2, r2, #16
34188100:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188104:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188108:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
3418810c:	f022 0210 	bic.w	r2, r2, #16
34188110:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188114:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
34188118:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
3418811c:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
34188120:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
34188124:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188128:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
3418812c:	6922      	ldr	r2, [r4, #16]
3418812e:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
34188132:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34188136:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
3418813a:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
3418813e:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
34188142:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
34188146:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
3418814a:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
3418814e:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
34188152:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
34188156:	bf00      	nop
34188158:	e000ed00 	.word	0xe000ed00
3418815c:	34180400 	.word	0x34180400
34188160:	56028000 	.word	0x56028000
34188164:	56008000 	.word	0x56008000
34188168:	56024800 	.word	0x56024800

3418816c <SystemCoreClockUpdate>:
3418816c:	4a71      	ldr	r2, [pc, #452]	@ (34188334 <SystemCoreClockUpdate+0x1c8>)
3418816e:	6a13      	ldr	r3, [r2, #32]
34188170:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188174:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188178:	d03a      	beq.n	341881f0 <SystemCoreClockUpdate+0x84>
3418817a:	d808      	bhi.n	3418818e <SystemCoreClockUpdate+0x22>
3418817c:	2b00      	cmp	r3, #0
3418817e:	d03b      	beq.n	341881f8 <SystemCoreClockUpdate+0x8c>
34188180:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188182:	0598      	lsls	r0, r3, #22
34188184:	d444      	bmi.n	34188210 <SystemCoreClockUpdate+0xa4>
34188186:	4b6c      	ldr	r3, [pc, #432]	@ (34188338 <SystemCoreClockUpdate+0x1cc>)
34188188:	4a6c      	ldr	r2, [pc, #432]	@ (3418833c <SystemCoreClockUpdate+0x1d0>)
3418818a:	6013      	str	r3, [r2, #0]
3418818c:	4770      	bx	lr
3418818e:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188192:	d139      	bne.n	34188208 <SystemCoreClockUpdate+0x9c>
34188194:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188198:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418819c:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341881a0:	d03a      	beq.n	34188218 <SystemCoreClockUpdate+0xac>
341881a2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341881a6:	f000 8089 	beq.w	341882bc <SystemCoreClockUpdate+0x150>
341881aa:	2b00      	cmp	r3, #0
341881ac:	d17b      	bne.n	341882a6 <SystemCoreClockUpdate+0x13a>
341881ae:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
341881b2:	0119      	lsls	r1, r3, #4
341881b4:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341881b8:	f140 808c 	bpl.w	341882d4 <SystemCoreClockUpdate+0x168>
341881bc:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341881c0:	f000 809f 	beq.w	34188302 <SystemCoreClockUpdate+0x196>
341881c4:	f200 8092 	bhi.w	341882ec <SystemCoreClockUpdate+0x180>
341881c8:	2800      	cmp	r0, #0
341881ca:	f000 8088 	beq.w	341882de <SystemCoreClockUpdate+0x172>
341881ce:	4b59      	ldr	r3, [pc, #356]	@ (34188334 <SystemCoreClockUpdate+0x1c8>)
341881d0:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341881d2:	059b      	lsls	r3, r3, #22
341881d4:	f100 80a3 	bmi.w	3418831e <SystemCoreClockUpdate+0x1b2>
341881d8:	4b57      	ldr	r3, [pc, #348]	@ (34188338 <SystemCoreClockUpdate+0x1cc>)
341881da:	4a56      	ldr	r2, [pc, #344]	@ (34188334 <SystemCoreClockUpdate+0x1c8>)
341881dc:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
341881e0:	f3c2 4207 	ubfx	r2, r2, #16, #8
341881e4:	3201      	adds	r2, #1
341881e6:	fbb3 f3f2 	udiv	r3, r3, r2
341881ea:	4a54      	ldr	r2, [pc, #336]	@ (3418833c <SystemCoreClockUpdate+0x1d0>)
341881ec:	6013      	str	r3, [r2, #0]
341881ee:	4770      	bx	lr
341881f0:	4b53      	ldr	r3, [pc, #332]	@ (34188340 <SystemCoreClockUpdate+0x1d4>)
341881f2:	4a52      	ldr	r2, [pc, #328]	@ (3418833c <SystemCoreClockUpdate+0x1d0>)
341881f4:	6013      	str	r3, [r2, #0]
341881f6:	4770      	bx	lr
341881f8:	6c92      	ldr	r2, [r2, #72]	@ 0x48
341881fa:	4b52      	ldr	r3, [pc, #328]	@ (34188344 <SystemCoreClockUpdate+0x1d8>)
341881fc:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188200:	40d3      	lsrs	r3, r2
34188202:	4a4e      	ldr	r2, [pc, #312]	@ (3418833c <SystemCoreClockUpdate+0x1d0>)
34188204:	6013      	str	r3, [r2, #0]
34188206:	4770      	bx	lr
34188208:	2300      	movs	r3, #0
3418820a:	4a4c      	ldr	r2, [pc, #304]	@ (3418833c <SystemCoreClockUpdate+0x1d0>)
3418820c:	6013      	str	r3, [r2, #0]
3418820e:	4770      	bx	lr
34188210:	4b4d      	ldr	r3, [pc, #308]	@ (34188348 <SystemCoreClockUpdate+0x1dc>)
34188212:	4a4a      	ldr	r2, [pc, #296]	@ (3418833c <SystemCoreClockUpdate+0x1d0>)
34188214:	6013      	str	r3, [r2, #0]
34188216:	4770      	bx	lr
34188218:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
3418821c:	0119      	lsls	r1, r3, #4
3418821e:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188222:	d4cb      	bmi.n	341881bc <SystemCoreClockUpdate+0x50>
34188224:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188228:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
3418822c:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188230:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188234:	ee07 3a90 	vmov	s15, r3
34188238:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
3418823c:	ee06 3a90 	vmov	s13, r3
34188240:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188244:	ee06 3a10 	vmov	s12, r3
34188248:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
3418824c:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188250:	ee05 ca90 	vmov	s11, ip
34188254:	ee07 3a10 	vmov	s14, r3
34188258:	d05e      	beq.n	34188318 <SystemCoreClockUpdate+0x1ac>
3418825a:	d84c      	bhi.n	341882f6 <SystemCoreClockUpdate+0x18a>
3418825c:	2800      	cmp	r0, #0
3418825e:	d052      	beq.n	34188306 <SystemCoreClockUpdate+0x19a>
34188260:	4b34      	ldr	r3, [pc, #208]	@ (34188334 <SystemCoreClockUpdate+0x1c8>)
34188262:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188264:	059a      	lsls	r2, r3, #22
34188266:	d561      	bpl.n	3418832c <SystemCoreClockUpdate+0x1c0>
34188268:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188348 <SystemCoreClockUpdate+0x1dc>
3418826c:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188270:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188274:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188278:	eddf 4a34 	vldr	s9, [pc, #208]	@ 3418834c <SystemCoreClockUpdate+0x1e0>
3418827c:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188280:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188284:	ee67 7a85 	vmul.f32	s15, s15, s10
34188288:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418828c:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188290:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188294:	ee26 7a07 	vmul.f32	s14, s12, s14
34188298:	eec6 7a87 	vdiv.f32	s15, s13, s14
3418829c:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341882a0:	ee17 3a90 	vmov	r3, s15
341882a4:	e799      	b.n	341881da <SystemCoreClockUpdate+0x6e>
341882a6:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341882aa:	0119      	lsls	r1, r3, #4
341882ac:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341882b0:	d484      	bmi.n	341881bc <SystemCoreClockUpdate+0x50>
341882b2:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
341882b6:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
341882ba:	e7b7      	b.n	3418822c <SystemCoreClockUpdate+0xc0>
341882bc:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
341882c0:	0119      	lsls	r1, r3, #4
341882c2:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341882c6:	f53f af79 	bmi.w	341881bc <SystemCoreClockUpdate+0x50>
341882ca:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
341882ce:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
341882d2:	e7ab      	b.n	3418822c <SystemCoreClockUpdate+0xc0>
341882d4:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
341882d8:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
341882dc:	e7a6      	b.n	3418822c <SystemCoreClockUpdate+0xc0>
341882de:	4a15      	ldr	r2, [pc, #84]	@ (34188334 <SystemCoreClockUpdate+0x1c8>)
341882e0:	4b18      	ldr	r3, [pc, #96]	@ (34188344 <SystemCoreClockUpdate+0x1d8>)
341882e2:	6c92      	ldr	r2, [r2, #72]	@ 0x48
341882e4:	f3c2 12c1 	ubfx	r2, r2, #7, #2
341882e8:	40d3      	lsrs	r3, r2
341882ea:	e776      	b.n	341881da <SystemCoreClockUpdate+0x6e>
341882ec:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341882f0:	d11a      	bne.n	34188328 <SystemCoreClockUpdate+0x1bc>
341882f2:	4b17      	ldr	r3, [pc, #92]	@ (34188350 <SystemCoreClockUpdate+0x1e4>)
341882f4:	e771      	b.n	341881da <SystemCoreClockUpdate+0x6e>
341882f6:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341882fa:	d112      	bne.n	34188322 <SystemCoreClockUpdate+0x1b6>
341882fc:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188350 <SystemCoreClockUpdate+0x1e4>
34188300:	e7b4      	b.n	3418826c <SystemCoreClockUpdate+0x100>
34188302:	4b0f      	ldr	r3, [pc, #60]	@ (34188340 <SystemCoreClockUpdate+0x1d4>)
34188304:	e769      	b.n	341881da <SystemCoreClockUpdate+0x6e>
34188306:	4a0b      	ldr	r2, [pc, #44]	@ (34188334 <SystemCoreClockUpdate+0x1c8>)
34188308:	4b0e      	ldr	r3, [pc, #56]	@ (34188344 <SystemCoreClockUpdate+0x1d8>)
3418830a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
3418830c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188310:	40d3      	lsrs	r3, r2
34188312:	ee05 3a10 	vmov	s10, r3
34188316:	e7a9      	b.n	3418826c <SystemCoreClockUpdate+0x100>
34188318:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 34188340 <SystemCoreClockUpdate+0x1d4>
3418831c:	e7a6      	b.n	3418826c <SystemCoreClockUpdate+0x100>
3418831e:	4b0a      	ldr	r3, [pc, #40]	@ (34188348 <SystemCoreClockUpdate+0x1dc>)
34188320:	e75b      	b.n	341881da <SystemCoreClockUpdate+0x6e>
34188322:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188354 <SystemCoreClockUpdate+0x1e8>
34188326:	e7a3      	b.n	34188270 <SystemCoreClockUpdate+0x104>
34188328:	2300      	movs	r3, #0
3418832a:	e756      	b.n	341881da <SystemCoreClockUpdate+0x6e>
3418832c:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188338 <SystemCoreClockUpdate+0x1cc>
34188330:	e79c      	b.n	3418826c <SystemCoreClockUpdate+0x100>
34188332:	bf00      	nop
34188334:	56028000 	.word	0x56028000
34188338:	003d0900 	.word	0x003d0900
3418833c:	341c7f54 	.word	0x341c7f54
34188340:	02dc6c00 	.word	0x02dc6c00
34188344:	03d09000 	.word	0x03d09000
34188348:	00f42400 	.word	0x00f42400
3418834c:	33800000 	.word	0x33800000
34188350:	00bb8000 	.word	0x00bb8000
34188354:	00000000 	.word	0x00000000

34188358 <__acle_se_SECURE_SystemCoreClockUpdate>:
34188358:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
3418835c:	4a6f      	ldr	r2, [pc, #444]	@ (3418851c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
3418835e:	6a13      	ldr	r3, [r2, #32]
34188360:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188364:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188368:	d036      	beq.n	341883d8 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
3418836a:	d806      	bhi.n	3418837a <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
3418836c:	2b00      	cmp	r3, #0
3418836e:	d03d      	beq.n	341883ec <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
34188370:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188372:	0598      	lsls	r0, r3, #22
34188374:	d442      	bmi.n	341883fc <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
34188376:	486a      	ldr	r0, [pc, #424]	@ (34188520 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188378:	e02f      	b.n	341883da <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
3418837a:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
3418837e:	d13b      	bne.n	341883f8 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
34188380:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188384:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188388:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418838c:	d038      	beq.n	34188400 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
3418838e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188392:	f000 8087 	beq.w	341884a4 <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
34188396:	2b00      	cmp	r3, #0
34188398:	d179      	bne.n	3418848e <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
3418839a:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
3418839e:	0119      	lsls	r1, r3, #4
341883a0:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341883a4:	f140 808a 	bpl.w	341884bc <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
341883a8:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341883ac:	f000 809d 	beq.w	341884ea <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
341883b0:	f200 8090 	bhi.w	341884d4 <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
341883b4:	2800      	cmp	r0, #0
341883b6:	f000 8086 	beq.w	341884c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
341883ba:	4b58      	ldr	r3, [pc, #352]	@ (3418851c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341883bc:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341883be:	059b      	lsls	r3, r3, #22
341883c0:	f100 80a1 	bmi.w	34188506 <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
341883c4:	4856      	ldr	r0, [pc, #344]	@ (34188520 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
341883c6:	4b55      	ldr	r3, [pc, #340]	@ (3418851c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341883c8:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
341883cc:	f3c3 4307 	ubfx	r3, r3, #16, #8
341883d0:	3301      	adds	r3, #1
341883d2:	fbb0 f0f3 	udiv	r0, r0, r3
341883d6:	e000      	b.n	341883da <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
341883d8:	4852      	ldr	r0, [pc, #328]	@ (34188524 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
341883da:	4b53      	ldr	r3, [pc, #332]	@ (34188528 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
341883dc:	6018      	str	r0, [r3, #0]
341883de:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
341883e2:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
341883e6:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
341883ea:	4774      	bxns	lr
341883ec:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341883ee:	484f      	ldr	r0, [pc, #316]	@ (3418852c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
341883f0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341883f4:	40d8      	lsrs	r0, r3
341883f6:	e7f0      	b.n	341883da <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
341883f8:	2000      	movs	r0, #0
341883fa:	e7ee      	b.n	341883da <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
341883fc:	484c      	ldr	r0, [pc, #304]	@ (34188530 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
341883fe:	e7ec      	b.n	341883da <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188400:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188404:	0119      	lsls	r1, r3, #4
34188406:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
3418840a:	d4cd      	bmi.n	341883a8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
3418840c:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188410:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188414:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188418:	f3c3 230b 	ubfx	r3, r3, #8, #12
3418841c:	ee07 3a90 	vmov	s15, r3
34188420:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188424:	ee06 3a90 	vmov	s13, r3
34188428:	f3c2 63c2 	ubfx	r3, r2, #27, #3
3418842c:	ee06 3a10 	vmov	s12, r3
34188430:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188434:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188438:	ee05 ca90 	vmov	s11, ip
3418843c:	ee07 3a10 	vmov	s14, r3
34188440:	d05e      	beq.n	34188500 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
34188442:	d84c      	bhi.n	341884de <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
34188444:	2800      	cmp	r0, #0
34188446:	d052      	beq.n	341884ee <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
34188448:	4b34      	ldr	r3, [pc, #208]	@ (3418851c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
3418844a:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
3418844c:	059a      	lsls	r2, r3, #22
3418844e:	d561      	bpl.n	34188514 <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
34188450:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188530 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
34188454:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188458:	eef8 6ae6 	vcvt.f32.s32	s13, s13
3418845c:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188460:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188534 <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
34188464:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188468:	eef8 5ae5 	vcvt.f32.s32	s11, s11
3418846c:	ee67 7a85 	vmul.f32	s15, s15, s10
34188470:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188474:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188478:	eec7 6aa5 	vdiv.f32	s13, s15, s11
3418847c:	ee26 7a07 	vmul.f32	s14, s12, s14
34188480:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188484:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188488:	ee17 0a90 	vmov	r0, s15
3418848c:	e79b      	b.n	341883c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418848e:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188492:	0119      	lsls	r1, r3, #4
34188494:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188498:	d486      	bmi.n	341883a8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
3418849a:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
3418849e:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
341884a2:	e7b7      	b.n	34188414 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341884a4:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
341884a8:	0119      	lsls	r1, r3, #4
341884aa:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341884ae:	f53f af7b 	bmi.w	341883a8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
341884b2:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
341884b6:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
341884ba:	e7ab      	b.n	34188414 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341884bc:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
341884c0:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
341884c4:	e7a6      	b.n	34188414 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341884c6:	4b15      	ldr	r3, [pc, #84]	@ (3418851c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341884c8:	4818      	ldr	r0, [pc, #96]	@ (3418852c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
341884ca:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341884cc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341884d0:	40d8      	lsrs	r0, r3
341884d2:	e778      	b.n	341883c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
341884d4:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341884d8:	d11a      	bne.n	34188510 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
341884da:	4817      	ldr	r0, [pc, #92]	@ (34188538 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
341884dc:	e773      	b.n	341883c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
341884de:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341884e2:	d112      	bne.n	3418850a <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
341884e4:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188538 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
341884e8:	e7b4      	b.n	34188454 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
341884ea:	480e      	ldr	r0, [pc, #56]	@ (34188524 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
341884ec:	e76b      	b.n	341883c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
341884ee:	4a0b      	ldr	r2, [pc, #44]	@ (3418851c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341884f0:	4b0e      	ldr	r3, [pc, #56]	@ (3418852c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
341884f2:	6c92      	ldr	r2, [r2, #72]	@ 0x48
341884f4:	f3c2 12c1 	ubfx	r2, r2, #7, #2
341884f8:	40d3      	lsrs	r3, r2
341884fa:	ee05 3a10 	vmov	s10, r3
341884fe:	e7a9      	b.n	34188454 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188500:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 34188524 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
34188504:	e7a6      	b.n	34188454 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188506:	480a      	ldr	r0, [pc, #40]	@ (34188530 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188508:	e75d      	b.n	341883c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418850a:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 3418853c <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
3418850e:	e7a3      	b.n	34188458 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188510:	2000      	movs	r0, #0
34188512:	e758      	b.n	341883c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188514:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188520 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188518:	e79c      	b.n	34188454 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
3418851a:	bf00      	nop
3418851c:	56028000 	.word	0x56028000
34188520:	003d0900 	.word	0x003d0900
34188524:	02dc6c00 	.word	0x02dc6c00
34188528:	341c7f54 	.word	0x341c7f54
3418852c:	03d09000 	.word	0x03d09000
34188530:	00f42400 	.word	0x00f42400
34188534:	33800000 	.word	0x33800000
34188538:	00bb8000 	.word	0x00bb8000
3418853c:	00000000 	.word	0x00000000

34188540 <Reset_Handler>:
34188540:	480f      	ldr	r0, [pc, #60]	@ (34188580 <LoopForever+0x4>)
34188542:	f380 880a 	msr	MSPLIM, r0
34188546:	480f      	ldr	r0, [pc, #60]	@ (34188584 <LoopForever+0x8>)
34188548:	4685      	mov	sp, r0
3418854a:	f7ff fd59 	bl	34188000 <SystemInit>
3418854e:	480e      	ldr	r0, [pc, #56]	@ (34188588 <LoopForever+0xc>)
34188550:	490e      	ldr	r1, [pc, #56]	@ (3418858c <LoopForever+0x10>)
34188552:	4a0f      	ldr	r2, [pc, #60]	@ (34188590 <LoopForever+0x14>)
34188554:	2300      	movs	r3, #0
34188556:	e002      	b.n	3418855e <LoopCopyDataInit>

34188558 <CopyDataInit>:
34188558:	58d4      	ldr	r4, [r2, r3]
3418855a:	50c4      	str	r4, [r0, r3]
3418855c:	3304      	adds	r3, #4

3418855e <LoopCopyDataInit>:
3418855e:	18c4      	adds	r4, r0, r3
34188560:	428c      	cmp	r4, r1
34188562:	d3f9      	bcc.n	34188558 <CopyDataInit>
34188564:	4a0b      	ldr	r2, [pc, #44]	@ (34188594 <LoopForever+0x18>)
34188566:	4c0c      	ldr	r4, [pc, #48]	@ (34188598 <LoopForever+0x1c>)
34188568:	2300      	movs	r3, #0
3418856a:	e001      	b.n	34188570 <LoopFillZerobss>

3418856c <FillZerobss>:
3418856c:	6013      	str	r3, [r2, #0]
3418856e:	3204      	adds	r2, #4

34188570 <LoopFillZerobss>:
34188570:	42a2      	cmp	r2, r4
34188572:	d3fb      	bcc.n	3418856c <FillZerobss>
34188574:	f001 f9d4 	bl	34189920 <__libc_init_array>
34188578:	f7f8 fd2e 	bl	34180fd8 <main>

3418857c <LoopForever>:
3418857c:	e7fe      	b.n	3418857c <LoopForever>
3418857e:	0000      	.short	0x0000
34188580:	341fe000 	.word	0x341fe000
34188584:	34200000 	.word	0x34200000
34188588:	341c0000 	.word	0x341c0000
3418858c:	341c8120 	.word	0x341c8120
34188590:	3418ba3c 	.word	0x3418ba3c
34188594:	341c8120 	.word	0x341c8120
34188598:	341cc560 	.word	0x341cc560

3418859c <ADC1_2_IRQHandler>:
3418859c:	e7fe      	b.n	3418859c <ADC1_2_IRQHandler>
	...

341885a0 <arm_svm_linear_init_f16>:
341885a0:	60c3      	str	r3, [r0, #12]
341885a2:	9b00      	ldr	r3, [sp, #0]
341885a4:	ed80 0904 	vstr.16	s0, [r0, #8]
341885a8:	6103      	str	r3, [r0, #16]
341885aa:	9b01      	ldr	r3, [sp, #4]
341885ac:	e9c0 1200 	strd	r1, r2, [r0]
341885b0:	6143      	str	r3, [r0, #20]
341885b2:	4770      	bx	lr

341885b4 <arm_svm_linear_init_f32>:
341885b4:	60c3      	str	r3, [r0, #12]
341885b6:	9b00      	ldr	r3, [sp, #0]
341885b8:	ed80 0a02 	vstr	s0, [r0, #8]
341885bc:	6103      	str	r3, [r0, #16]
341885be:	9b01      	ldr	r3, [sp, #4]
341885c0:	e9c0 1200 	strd	r1, r2, [r0]
341885c4:	6143      	str	r3, [r0, #20]
341885c6:	4770      	bx	lr

341885c8 <arm_svm_linear_predict_f16>:
341885c8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341885cc:	ed2d 8b10 	vpush	{d8-d15}
341885d0:	b08f      	sub	sp, #60	@ 0x3c
341885d2:	9208      	str	r2, [sp, #32]
341885d4:	e9d0 c200 	ldrd	ip, r2, [r0]
341885d8:	f1bc 0f03 	cmp.w	ip, #3
341885dc:	9103      	str	r1, [sp, #12]
341885de:	ed90 a904 	vldr.16	s20, [r0, #8]
341885e2:	6901      	ldr	r1, [r0, #16]
341885e4:	68c3      	ldr	r3, [r0, #12]
341885e6:	f240 80ba 	bls.w	3418875e <arm_svm_linear_predict_f16+0x196>
341885ea:	f002 0407 	and.w	r4, r2, #7
341885ee:	f014 e801 	vctp.16	r4
341885f2:	9404      	str	r4, [sp, #16]
341885f4:	0094      	lsls	r4, r2, #2
341885f6:	9405      	str	r4, [sp, #20]
341885f8:	9c03      	ldr	r4, [sp, #12]
341885fa:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
341885fe:	3308      	adds	r3, #8
34188600:	eb04 140e 	add.w	r4, r4, lr, lsl #4
34188604:	9407      	str	r4, [sp, #28]
34188606:	46e1      	mov	r9, ip
34188608:	460d      	mov	r5, r1
3418860a:	461c      	mov	r4, r3
3418860c:	e9cd c209 	strd	ip, r2, [sp, #36]	@ 0x24
34188610:	e9cd 030c 	strd	r0, r3, [sp, #48]	@ 0x30
34188614:	eb02 0a42 	add.w	sl, r2, r2, lsl #1
34188618:	eb02 0bce 	add.w	fp, r2, lr, lsl #3
3418861c:	ea4f 0a4a 	mov.w	sl, sl, lsl #1
34188620:	ea4f 0b4b 	mov.w	fp, fp, lsl #1
34188624:	ea4f 08c2 	mov.w	r8, r2, lsl #3
34188628:	eb01 170e 	add.w	r7, r1, lr, lsl #4
3418862c:	eb01 0642 	add.w	r6, r1, r2, lsl #1
34188630:	f8cd e018 	str.w	lr, [sp, #24]
34188634:	910b      	str	r1, [sp, #44]	@ 0x2c
34188636:	f240 0300 	movw	r3, #0
3418863a:	eea4 3b30 	vdup.16	q2, r3
3418863e:	9806      	ldr	r0, [sp, #24]
34188640:	9b05      	ldr	r3, [sp, #20]
34188642:	4631      	mov	r1, r6
34188644:	18ea      	adds	r2, r5, r3
34188646:	ef24 2154 	vmov	q1, q2
3418864a:	ef24 0154 	vmov	q0, q2
3418864e:	ef24 8154 	vmov	q4, q2
34188652:	f8dd c00c 	ldr.w	ip, [sp, #12]
34188656:	eb05 030a 	add.w	r3, r5, sl
3418865a:	2800      	cmp	r0, #0
3418865c:	f000 8130 	beq.w	341888c0 <arm_svm_linear_predict_f16+0x2f8>
34188660:	f040 e001 	dls	lr, r0
34188664:	ed8d a905 	vstr.16	s20, [sp, #10]
34188668:	4628      	mov	r0, r5
3418866a:	9501      	str	r5, [sp, #4]
3418866c:	ecbc 7e88 	vldrh.u16	q3, [ip], #16
34188670:	ecb1 be88 	vldrh.u16	q5, [r1], #16
34188674:	ecb0 de88 	vldrh.u16	q6, [r0], #16
34188678:	ecb2 fe88 	vldrh.u16	q7, [r2], #16
3418867c:	ef16 8c5a 	vfma.f16	q4, q3, q5
34188680:	ecb3 be88 	vldrh.u16	q5, [r3], #16
34188684:	ef16 0c5e 	vfma.f16	q0, q3, q7
34188688:	ef16 4c5c 	vfma.f16	q2, q3, q6
3418868c:	ef16 2c5a 	vfma.f16	q1, q3, q5
34188690:	f00f c015 	le	lr, 3418866c <arm_svm_linear_predict_f16+0xa4>
34188694:	ed9d a905 	vldr.16	s20, [sp, #10]
34188698:	46be      	mov	lr, r7
3418869a:	f8dd c01c 	ldr.w	ip, [sp, #28]
3418869e:	eb0a 0307 	add.w	r3, sl, r7
341886a2:	eb0b 0206 	add.w	r2, fp, r6
341886a6:	eb05 010b 	add.w	r1, r5, fp
341886aa:	9804      	ldr	r0, [sp, #16]
341886ac:	b1d8      	cbz	r0, 341886e6 <arm_svm_linear_predict_f16+0x11e>
341886ae:	fe71 0f4d 	vpst
341886b2:	ed9c 7e80 	vldrht.u16	q3, [ip, #0]
341886b6:	fe71 0f4d 	vpst
341886ba:	ed9e fe80 	vldrht.u16	q7, [lr, #0]
341886be:	fe71 0f4d 	vpst
341886c2:	ed91 de80 	vldrht.u16	q6, [r1, #0]
341886c6:	ef16 4c5e 	vfma.f16	q2, q3, q7
341886ca:	ef16 8c5c 	vfma.f16	q4, q3, q6
341886ce:	fe71 0f4d 	vpst
341886d2:	ed92 fe80 	vldrht.u16	q7, [r2, #0]
341886d6:	fe71 0f4d 	vpst
341886da:	ed93 de80 	vldrht.u16	q6, [r3, #0]
341886de:	ef16 0c5e 	vfma.f16	q0, q3, q7
341886e2:	ef16 2c5c 	vfma.f16	q1, q3, q6
341886e6:	f834 3c08 	ldrh.w	r3, [r4, #-8]
341886ea:	f1a9 0904 	sub.w	r9, r9, #4
341886ee:	fe35 4e63 	vmul.f16	q2, q2, r3
341886f2:	f834 3c06 	ldrh.w	r3, [r4, #-6]
341886f6:	f1b9 0f03 	cmp.w	r9, #3
341886fa:	fe39 4e43 	vfma.f16	q2, q4, r3
341886fe:	f834 3c04 	ldrh.w	r3, [r4, #-4]
34188702:	4445      	add	r5, r8
34188704:	fe31 4e43 	vfma.f16	q2, q0, r3
34188708:	f834 3c02 	ldrh.w	r3, [r4, #-2]
3418870c:	4447      	add	r7, r8
3418870e:	fe33 4e43 	vfma.f16	q2, q1, r3
34188712:	ffb4 60c4 	vrev32.16	q3, q2
34188716:	ef16 4d44 	vadd.f16	q2, q3, q2
3418871a:	ffb8 6044 	vrev64.32	q3, q2
3418871e:	ef16 6d44 	vadd.f16	q3, q3, q2
34188722:	ee97 3b30 	vmov.u16	r3, d7[0]
34188726:	eef0 5a46 	vmov.f32	s11, s12
3418872a:	ee07 3990 	vmov.f16	s15, r3
3418872e:	ee75 79a7 	vadd.f16	s15, s11, s15
34188732:	4446      	add	r6, r8
34188734:	ee3a a927 	vadd.f16	s20, s20, s15
34188738:	f104 0408 	add.w	r4, r4, #8
3418873c:	f63f af7b 	bhi.w	34188636 <arm_svm_linear_predict_f16+0x6e>
34188740:	e9dd c209 	ldrd	ip, r2, [sp, #36]	@ 0x24
34188744:	e9dd 100b 	ldrd	r1, r0, [sp, #44]	@ 0x2c
34188748:	f1ac 0404 	sub.w	r4, ip, #4
3418874c:	08a4      	lsrs	r4, r4, #2
3418874e:	4441      	add	r1, r8
34188750:	fb04 1108 	mla	r1, r4, r8, r1
34188754:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34188756:	f00c 0c03 	and.w	ip, ip, #3
3418875a:	eb03 03c4 	add.w	r3, r3, r4, lsl #3
3418875e:	f1bc 0f01 	cmp.w	ip, #1
34188762:	d959      	bls.n	34188818 <arm_svm_linear_predict_f16+0x250>
34188764:	f240 0400 	movw	r4, #0
34188768:	eea6 4b30 	vdup.16	q3, r4
3418876c:	08d7      	lsrs	r7, r2, #3
3418876e:	ef26 2156 	vmov	q1, q3
34188772:	ea4f 0942 	mov.w	r9, r2, lsl #1
34188776:	eb01 0842 	add.w	r8, r1, r2, lsl #1
3418877a:	f000 80a3 	beq.w	341888c4 <arm_svm_linear_predict_f16+0x2fc>
3418877e:	4645      	mov	r5, r8
34188780:	460c      	mov	r4, r1
34188782:	f047 e001 	dls	lr, r7
34188786:	9e03      	ldr	r6, [sp, #12]
34188788:	ecb6 5e88 	vldrh.u16	q2, [r6], #16
3418878c:	ecb4 9e88 	vldrh.u16	q4, [r4], #16
34188790:	ecb5 1e88 	vldrh.u16	q0, [r5], #16
34188794:	ef14 6c58 	vfma.f16	q3, q2, q4
34188798:	ef14 2c50 	vfma.f16	q1, q2, q0
3418879c:	f00f c00d 	le	lr, 34188788 <arm_svm_linear_predict_f16+0x1c0>
341887a0:	1e7c      	subs	r4, r7, #1
341887a2:	0124      	lsls	r4, r4, #4
341887a4:	f104 0510 	add.w	r5, r4, #16
341887a8:	4429      	add	r1, r5
341887aa:	eb08 0605 	add.w	r6, r8, r5
341887ae:	9d03      	ldr	r5, [sp, #12]
341887b0:	3510      	adds	r5, #16
341887b2:	4425      	add	r5, r4
341887b4:	f012 0407 	ands.w	r4, r2, #7
341887b8:	d011      	beq.n	341887de <arm_svm_linear_predict_f16+0x216>
341887ba:	f014 e801 	vctp.16	r4
341887be:	fe71 0f4d 	vpst
341887c2:	ed95 5e80 	vldrht.u16	q2, [r5, #0]
341887c6:	fe71 0f4d 	vpst
341887ca:	ed91 1e80 	vldrht.u16	q0, [r1, #0]
341887ce:	ef14 6c50 	vfma.f16	q3, q2, q0
341887d2:	fe71 0f4d 	vpst
341887d6:	ed96 1e80 	vldrht.u16	q0, [r6, #0]
341887da:	ef14 2c50 	vfma.f16	q1, q2, q0
341887de:	885c      	ldrh	r4, [r3, #2]
341887e0:	f833 5b04 	ldrh.w	r5, [r3], #4
341887e4:	eb08 0109 	add.w	r1, r8, r9
341887e8:	fe37 6e65 	vmul.f16	q3, q3, r5
341887ec:	fe33 6e44 	vfma.f16	q3, q1, r4
341887f0:	ffb4 40c6 	vrev32.16	q2, q3
341887f4:	ef14 4d46 	vadd.f16	q2, q2, q3
341887f8:	ffb8 6044 	vrev64.32	q3, q2
341887fc:	ef16 6d44 	vadd.f16	q3, q3, q2
34188800:	ee97 4b30 	vmov.u16	r4, d7[0]
34188804:	eef0 5a46 	vmov.f32	s11, s12
34188808:	ee07 4990 	vmov.f16	s15, r4
3418880c:	ee75 79a7 	vadd.f16	s15, s11, s15
34188810:	ee3a a927 	vadd.f16	s20, s20, s15
34188814:	f1ac 0c02 	sub.w	ip, ip, #2
34188818:	f1bc 0f00 	cmp.w	ip, #0
3418881c:	d03d      	beq.n	3418889a <arm_svm_linear_predict_f16+0x2d2>
3418881e:	f240 0400 	movw	r4, #0
34188822:	08d6      	lsrs	r6, r2, #3
34188824:	eea6 4b30 	vdup.16	q3, r4
34188828:	d013      	beq.n	34188852 <arm_svm_linear_predict_f16+0x28a>
3418882a:	460c      	mov	r4, r1
3418882c:	f046 e001 	dls	lr, r6
34188830:	9d03      	ldr	r5, [sp, #12]
34188832:	ecb5 5e88 	vldrh.u16	q2, [r5], #16
34188836:	ecb4 3e88 	vldrh.u16	q1, [r4], #16
3418883a:	ef14 6c52 	vfma.f16	q3, q2, q1
3418883e:	f00f c009 	le	lr, 34188832 <arm_svm_linear_predict_f16+0x26a>
34188842:	9d03      	ldr	r5, [sp, #12]
34188844:	1e74      	subs	r4, r6, #1
34188846:	0124      	lsls	r4, r4, #4
34188848:	3510      	adds	r5, #16
3418884a:	4425      	add	r5, r4
3418884c:	3410      	adds	r4, #16
3418884e:	9503      	str	r5, [sp, #12]
34188850:	4421      	add	r1, r4
34188852:	f012 0207 	ands.w	r2, r2, #7
34188856:	d00c      	beq.n	34188872 <arm_svm_linear_predict_f16+0x2aa>
34188858:	f012 e801 	vctp.16	r2
3418885c:	9a03      	ldr	r2, [sp, #12]
3418885e:	fe71 0f4d 	vpst
34188862:	ed91 3e80 	vldrht.u16	q1, [r1, #0]
34188866:	fe71 0f4d 	vpst
3418886a:	ed92 5e80 	vldrht.u16	q2, [r2, #0]
3418886e:	ef14 6c52 	vfma.f16	q3, q2, q1
34188872:	ffb4 40c6 	vrev32.16	q2, q3
34188876:	ef14 4d46 	vadd.f16	q2, q2, q3
3418887a:	ffb8 6044 	vrev64.32	q3, q2
3418887e:	ef16 6d44 	vadd.f16	q3, q3, q2
34188882:	edd3 3900 	vldr.16	s7, [r3]
34188886:	ee97 3b30 	vmov.u16	r3, d7[0]
3418888a:	eef0 5a46 	vmov.f32	s11, s12
3418888e:	ee07 3990 	vmov.f16	s15, r3
34188892:	ee75 79a7 	vadd.f16	s15, s11, s15
34188896:	eea3 a9a7 	vfma.f16	s20, s7, s15
3418889a:	eeb2 aa4a 	vcvtb.f32.f16	s20, s20
3418889e:	eeb5 aac0 	vcmpe.f32	s20, #0.0
341888a2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341888a6:	bfcc      	ite	gt
341888a8:	2201      	movgt	r2, #1
341888aa:	2200      	movle	r2, #0
341888ac:	6943      	ldr	r3, [r0, #20]
341888ae:	f853 3022 	ldr.w	r3, [r3, r2, lsl #2]
341888b2:	9a08      	ldr	r2, [sp, #32]
341888b4:	6013      	str	r3, [r2, #0]
341888b6:	b00f      	add	sp, #60	@ 0x3c
341888b8:	ecbd 8b10 	vpop	{d8-d15}
341888bc:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341888c0:	46ae      	mov	lr, r5
341888c2:	e6f2      	b.n	341886aa <arm_svm_linear_predict_f16+0xe2>
341888c4:	4646      	mov	r6, r8
341888c6:	9d03      	ldr	r5, [sp, #12]
341888c8:	e774      	b.n	341887b4 <arm_svm_linear_predict_f16+0x1ec>
341888ca:	bf00      	nop

341888cc <arm_svm_linear_predict_f32>:
341888cc:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341888d0:	ed2d 8b10 	vpush	{d8-d15}
341888d4:	f8d0 c000 	ldr.w	ip, [r0]
341888d8:	b08f      	sub	sp, #60	@ 0x3c
341888da:	f1bc 0f03 	cmp.w	ip, #3
341888de:	9103      	str	r1, [sp, #12]
341888e0:	9208      	str	r2, [sp, #32]
341888e2:	ed90 aa02 	vldr	s20, [r0, #8]
341888e6:	e9d0 3103 	ldrd	r3, r1, [r0, #12]
341888ea:	6842      	ldr	r2, [r0, #4]
341888ec:	f240 80bb 	bls.w	34188a66 <arm_svm_linear_predict_f32+0x19a>
341888f0:	f002 0403 	and.w	r4, r2, #3
341888f4:	f024 e801 	vctp.32	r4
341888f8:	9404      	str	r4, [sp, #16]
341888fa:	00d4      	lsls	r4, r2, #3
341888fc:	9405      	str	r4, [sp, #20]
341888fe:	9c03      	ldr	r4, [sp, #12]
34188900:	ea4f 0e92 	mov.w	lr, r2, lsr #2
34188904:	3310      	adds	r3, #16
34188906:	eb04 140e 	add.w	r4, r4, lr, lsl #4
3418890a:	9407      	str	r4, [sp, #28]
3418890c:	46e1      	mov	r9, ip
3418890e:	460d      	mov	r5, r1
34188910:	461c      	mov	r4, r3
34188912:	e9cd c209 	strd	ip, r2, [sp, #36]	@ 0x24
34188916:	e9cd 030c 	strd	r0, r3, [sp, #48]	@ 0x30
3418891a:	eb02 0a42 	add.w	sl, r2, r2, lsl #1
3418891e:	eb02 0b8e 	add.w	fp, r2, lr, lsl #2
34188922:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
34188926:	ea4f 0b8b 	mov.w	fp, fp, lsl #2
3418892a:	ea4f 1802 	mov.w	r8, r2, lsl #4
3418892e:	eb01 170e 	add.w	r7, r1, lr, lsl #4
34188932:	eb01 0682 	add.w	r6, r1, r2, lsl #2
34188936:	f8cd e018 	str.w	lr, [sp, #24]
3418893a:	910b      	str	r1, [sp, #44]	@ 0x2c
3418893c:	2300      	movs	r3, #0
3418893e:	eea4 3b10 	vdup.32	q2, r3
34188942:	9806      	ldr	r0, [sp, #24]
34188944:	9b05      	ldr	r3, [sp, #20]
34188946:	4631      	mov	r1, r6
34188948:	18ea      	adds	r2, r5, r3
3418894a:	ef24 2154 	vmov	q1, q2
3418894e:	ef24 0154 	vmov	q0, q2
34188952:	ef24 8154 	vmov	q4, q2
34188956:	f8dd c00c 	ldr.w	ip, [sp, #12]
3418895a:	eb05 030a 	add.w	r3, r5, sl
3418895e:	2800      	cmp	r0, #0
34188960:	f000 8134 	beq.w	34188bcc <arm_svm_linear_predict_f32+0x300>
34188964:	f040 e001 	dls	lr, r0
34188968:	ed8d aa02 	vstr	s20, [sp, #8]
3418896c:	4628      	mov	r0, r5
3418896e:	9501      	str	r5, [sp, #4]
34188970:	ecbc 7f04 	vldrw.u32	q3, [ip], #16
34188974:	ecb1 bf04 	vldrw.u32	q5, [r1], #16
34188978:	ecb0 df04 	vldrw.u32	q6, [r0], #16
3418897c:	ecb2 ff04 	vldrw.u32	q7, [r2], #16
34188980:	ef06 8c5a 	vfma.f32	q4, q3, q5
34188984:	ecb3 bf04 	vldrw.u32	q5, [r3], #16
34188988:	ef06 0c5e 	vfma.f32	q0, q3, q7
3418898c:	ef06 4c5c 	vfma.f32	q2, q3, q6
34188990:	ef06 2c5a 	vfma.f32	q1, q3, q5
34188994:	f00f c015 	le	lr, 34188970 <arm_svm_linear_predict_f32+0xa4>
34188998:	ed9d aa02 	vldr	s20, [sp, #8]
3418899c:	46be      	mov	lr, r7
3418899e:	f8dd c01c 	ldr.w	ip, [sp, #28]
341889a2:	eb0a 0307 	add.w	r3, sl, r7
341889a6:	eb0b 0206 	add.w	r2, fp, r6
341889aa:	eb05 010b 	add.w	r1, r5, fp
341889ae:	9804      	ldr	r0, [sp, #16]
341889b0:	b1d8      	cbz	r0, 341889ea <arm_svm_linear_predict_f32+0x11e>
341889b2:	fe71 0f4d 	vpst
341889b6:	ed9c 7f00 	vldrwt.u32	q3, [ip, #0]
341889ba:	fe71 0f4d 	vpst
341889be:	ed9e ff00 	vldrwt.u32	q7, [lr, #0]
341889c2:	fe71 0f4d 	vpst
341889c6:	ed91 df00 	vldrwt.u32	q6, [r1, #0]
341889ca:	ef06 4c5e 	vfma.f32	q2, q3, q7
341889ce:	ef06 8c5c 	vfma.f32	q4, q3, q6
341889d2:	fe71 0f4d 	vpst
341889d6:	ed92 ff00 	vldrwt.u32	q7, [r2, #0]
341889da:	fe71 0f4d 	vpst
341889de:	ed93 df00 	vldrwt.u32	q6, [r3, #0]
341889e2:	ef06 0c5e 	vfma.f32	q0, q3, q7
341889e6:	ef06 2c5c 	vfma.f32	q1, q3, q6
341889ea:	f854 3c10 	ldr.w	r3, [r4, #-16]
341889ee:	f1a9 0904 	sub.w	r9, r9, #4
341889f2:	ee35 4e63 	vmul.f32	q2, q2, r3
341889f6:	f854 3c0c 	ldr.w	r3, [r4, #-12]
341889fa:	f1b9 0f03 	cmp.w	r9, #3
341889fe:	ee39 4e43 	vfma.f32	q2, q4, r3
34188a02:	f854 3c08 	ldr.w	r3, [r4, #-8]
34188a06:	4445      	add	r5, r8
34188a08:	ee31 4e43 	vfma.f32	q2, q0, r3
34188a0c:	f854 3c04 	ldr.w	r3, [r4, #-4]
34188a10:	4447      	add	r7, r8
34188a12:	ee33 4e43 	vfma.f32	q2, q1, r3
34188a16:	ee34 1b10 	vmov.32	r1, d4[1]
34188a1a:	ee07 1a10 	vmov	s14, r1
34188a1e:	ee15 2b10 	vmov.32	r2, d5[0]
34188a22:	ee74 7a07 	vadd.f32	s15, s8, s14
34188a26:	ee35 3b10 	vmov.32	r3, d5[1]
34188a2a:	ee77 7a8a 	vadd.f32	s15, s15, s20
34188a2e:	ee07 2a10 	vmov	s14, r2
34188a32:	ee77 7a87 	vadd.f32	s15, s15, s14
34188a36:	ee07 3a10 	vmov	s14, r3
34188a3a:	4446      	add	r6, r8
34188a3c:	ee37 aa27 	vadd.f32	s20, s14, s15
34188a40:	f104 0410 	add.w	r4, r4, #16
34188a44:	f63f af7a 	bhi.w	3418893c <arm_svm_linear_predict_f32+0x70>
34188a48:	e9dd c209 	ldrd	ip, r2, [sp, #36]	@ 0x24
34188a4c:	e9dd 100b 	ldrd	r1, r0, [sp, #44]	@ 0x2c
34188a50:	f1ac 0404 	sub.w	r4, ip, #4
34188a54:	08a4      	lsrs	r4, r4, #2
34188a56:	4441      	add	r1, r8
34188a58:	fb04 1108 	mla	r1, r4, r8, r1
34188a5c:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34188a5e:	f00c 0c03 	and.w	ip, ip, #3
34188a62:	eb03 1304 	add.w	r3, r3, r4, lsl #4
34188a66:	f1bc 0f01 	cmp.w	ip, #1
34188a6a:	d95c      	bls.n	34188b26 <arm_svm_linear_predict_f32+0x25a>
34188a6c:	2400      	movs	r4, #0
34188a6e:	eea6 4b10 	vdup.32	q3, r4
34188a72:	0897      	lsrs	r7, r2, #2
34188a74:	ef26 2156 	vmov	q1, q3
34188a78:	ea4f 0982 	mov.w	r9, r2, lsl #2
34188a7c:	eb01 0882 	add.w	r8, r1, r2, lsl #2
34188a80:	f000 80a6 	beq.w	34188bd0 <arm_svm_linear_predict_f32+0x304>
34188a84:	4645      	mov	r5, r8
34188a86:	460c      	mov	r4, r1
34188a88:	f047 e001 	dls	lr, r7
34188a8c:	9e03      	ldr	r6, [sp, #12]
34188a8e:	ecb6 5f04 	vldrw.u32	q2, [r6], #16
34188a92:	ecb4 9f04 	vldrw.u32	q4, [r4], #16
34188a96:	ecb5 1f04 	vldrw.u32	q0, [r5], #16
34188a9a:	ef04 6c58 	vfma.f32	q3, q2, q4
34188a9e:	ef04 2c50 	vfma.f32	q1, q2, q0
34188aa2:	f00f c00d 	le	lr, 34188a8e <arm_svm_linear_predict_f32+0x1c2>
34188aa6:	1e7c      	subs	r4, r7, #1
34188aa8:	0124      	lsls	r4, r4, #4
34188aaa:	f104 0510 	add.w	r5, r4, #16
34188aae:	4429      	add	r1, r5
34188ab0:	eb08 0605 	add.w	r6, r8, r5
34188ab4:	9d03      	ldr	r5, [sp, #12]
34188ab6:	3510      	adds	r5, #16
34188ab8:	4425      	add	r5, r4
34188aba:	f012 0403 	ands.w	r4, r2, #3
34188abe:	d011      	beq.n	34188ae4 <arm_svm_linear_predict_f32+0x218>
34188ac0:	f024 e801 	vctp.32	r4
34188ac4:	fe71 0f4d 	vpst
34188ac8:	ed95 5f00 	vldrwt.u32	q2, [r5, #0]
34188acc:	fe71 0f4d 	vpst
34188ad0:	ed91 1f00 	vldrwt.u32	q0, [r1, #0]
34188ad4:	ef04 6c50 	vfma.f32	q3, q2, q0
34188ad8:	fe71 0f4d 	vpst
34188adc:	ed96 1f00 	vldrwt.u32	q0, [r6, #0]
34188ae0:	ef04 2c50 	vfma.f32	q1, q2, q0
34188ae4:	685c      	ldr	r4, [r3, #4]
34188ae6:	f853 5b08 	ldr.w	r5, [r3], #8
34188aea:	eb08 0109 	add.w	r1, r8, r9
34188aee:	ee37 6e65 	vmul.f32	q3, q3, r5
34188af2:	ee33 6e44 	vfma.f32	q3, q1, r4
34188af6:	ee36 6b10 	vmov.32	r6, d6[1]
34188afa:	ee37 4b10 	vmov.32	r4, d7[1]
34188afe:	ee17 5b10 	vmov.32	r5, d7[0]
34188b02:	eef0 5a46 	vmov.f32	s11, s12
34188b06:	ee07 6a90 	vmov	s15, r6
34188b0a:	ee75 7aa7 	vadd.f32	s15, s11, s15
34188b0e:	ee07 5a10 	vmov	s14, r5
34188b12:	ee77 7a8a 	vadd.f32	s15, s15, s20
34188b16:	ee77 7a87 	vadd.f32	s15, s15, s14
34188b1a:	ee07 4a10 	vmov	s14, r4
34188b1e:	ee37 aa27 	vadd.f32	s20, s14, s15
34188b22:	f1ac 0c02 	sub.w	ip, ip, #2
34188b26:	f1bc 0f00 	cmp.w	ip, #0
34188b2a:	d03e      	beq.n	34188baa <arm_svm_linear_predict_f32+0x2de>
34188b2c:	2400      	movs	r4, #0
34188b2e:	0896      	lsrs	r6, r2, #2
34188b30:	eea6 4b10 	vdup.32	q3, r4
34188b34:	d013      	beq.n	34188b5e <arm_svm_linear_predict_f32+0x292>
34188b36:	460c      	mov	r4, r1
34188b38:	f046 e001 	dls	lr, r6
34188b3c:	9d03      	ldr	r5, [sp, #12]
34188b3e:	ecb5 5f04 	vldrw.u32	q2, [r5], #16
34188b42:	ecb4 3f04 	vldrw.u32	q1, [r4], #16
34188b46:	ef04 6c52 	vfma.f32	q3, q2, q1
34188b4a:	f00f c009 	le	lr, 34188b3e <arm_svm_linear_predict_f32+0x272>
34188b4e:	9d03      	ldr	r5, [sp, #12]
34188b50:	1e74      	subs	r4, r6, #1
34188b52:	0124      	lsls	r4, r4, #4
34188b54:	3510      	adds	r5, #16
34188b56:	4425      	add	r5, r4
34188b58:	3410      	adds	r4, #16
34188b5a:	9503      	str	r5, [sp, #12]
34188b5c:	4421      	add	r1, r4
34188b5e:	f012 0203 	ands.w	r2, r2, #3
34188b62:	d00c      	beq.n	34188b7e <arm_svm_linear_predict_f32+0x2b2>
34188b64:	f022 e801 	vctp.32	r2
34188b68:	9a03      	ldr	r2, [sp, #12]
34188b6a:	fe71 0f4d 	vpst
34188b6e:	ed91 3f00 	vldrwt.u32	q1, [r1, #0]
34188b72:	fe71 0f4d 	vpst
34188b76:	ed92 5f00 	vldrwt.u32	q2, [r2, #0]
34188b7a:	ef04 6c52 	vfma.f32	q3, q2, q1
34188b7e:	ee36 4b10 	vmov.32	r4, d6[1]
34188b82:	ee37 2b10 	vmov.32	r2, d7[1]
34188b86:	ee17 1b10 	vmov.32	r1, d7[0]
34188b8a:	ee07 4a90 	vmov	s15, r4
34188b8e:	ee06 1a90 	vmov	s13, r1
34188b92:	ee76 7a27 	vadd.f32	s15, s12, s15
34188b96:	ee77 7aa6 	vadd.f32	s15, s15, s13
34188b9a:	ee06 2a90 	vmov	s13, r2
34188b9e:	ed93 7a00 	vldr	s14, [r3]
34188ba2:	ee77 7aa6 	vadd.f32	s15, s15, s13
34188ba6:	eea7 aa27 	vfma.f32	s20, s14, s15
34188baa:	eeb5 aac0 	vcmpe.f32	s20, #0.0
34188bae:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188bb2:	bfcc      	ite	gt
34188bb4:	2201      	movgt	r2, #1
34188bb6:	2200      	movle	r2, #0
34188bb8:	6943      	ldr	r3, [r0, #20]
34188bba:	f853 3022 	ldr.w	r3, [r3, r2, lsl #2]
34188bbe:	9a08      	ldr	r2, [sp, #32]
34188bc0:	6013      	str	r3, [r2, #0]
34188bc2:	b00f      	add	sp, #60	@ 0x3c
34188bc4:	ecbd 8b10 	vpop	{d8-d15}
34188bc8:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34188bcc:	46ae      	mov	lr, r5
34188bce:	e6ee      	b.n	341889ae <arm_svm_linear_predict_f32+0xe2>
34188bd0:	4646      	mov	r6, r8
34188bd2:	9d03      	ldr	r5, [sp, #12]
34188bd4:	e771      	b.n	34188aba <arm_svm_linear_predict_f32+0x1ee>
34188bd6:	bf00      	nop

34188bd8 <__cvt>:
34188bd8:	b5f0      	push	{r4, r5, r6, r7, lr}
34188bda:	ed2d 8b02 	vpush	{d8}
34188bde:	eeb0 8b40 	vmov.f64	d8, d0
34188be2:	b085      	sub	sp, #20
34188be4:	4617      	mov	r7, r2
34188be6:	460c      	mov	r4, r1
34188be8:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
34188bea:	ee18 2a90 	vmov	r2, s17
34188bee:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34188bf0:	f025 0520 	bic.w	r5, r5, #32
34188bf4:	2a00      	cmp	r2, #0
34188bf6:	bfb6      	itet	lt
34188bf8:	222d      	movlt	r2, #45	@ 0x2d
34188bfa:	2200      	movge	r2, #0
34188bfc:	eeb1 8b40 	vneglt.f64	d8, d0
34188c00:	2d46      	cmp	r5, #70	@ 0x46
34188c02:	701a      	strb	r2, [r3, #0]
34188c04:	d004      	beq.n	34188c10 <__cvt+0x38>
34188c06:	2d45      	cmp	r5, #69	@ 0x45
34188c08:	d100      	bne.n	34188c0c <__cvt+0x34>
34188c0a:	3401      	adds	r4, #1
34188c0c:	2102      	movs	r1, #2
34188c0e:	e000      	b.n	34188c12 <__cvt+0x3a>
34188c10:	2103      	movs	r1, #3
34188c12:	ab03      	add	r3, sp, #12
34188c14:	eeb0 0b48 	vmov.f64	d0, d8
34188c18:	4622      	mov	r2, r4
34188c1a:	9301      	str	r3, [sp, #4]
34188c1c:	ab02      	add	r3, sp, #8
34188c1e:	9300      	str	r3, [sp, #0]
34188c20:	4633      	mov	r3, r6
34188c22:	f000 ff4d 	bl	34189ac0 <_dtoa_r>
34188c26:	2d47      	cmp	r5, #71	@ 0x47
34188c28:	d114      	bne.n	34188c54 <__cvt+0x7c>
34188c2a:	07fb      	lsls	r3, r7, #31
34188c2c:	d50a      	bpl.n	34188c44 <__cvt+0x6c>
34188c2e:	1902      	adds	r2, r0, r4
34188c30:	eeb5 8b40 	vcmp.f64	d8, #0.0
34188c34:	2130      	movs	r1, #48	@ 0x30
34188c36:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188c3a:	bf08      	it	eq
34188c3c:	9203      	streq	r2, [sp, #12]
34188c3e:	9b03      	ldr	r3, [sp, #12]
34188c40:	4293      	cmp	r3, r2
34188c42:	d319      	bcc.n	34188c78 <__cvt+0xa0>
34188c44:	9b03      	ldr	r3, [sp, #12]
34188c46:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34188c48:	1a1b      	subs	r3, r3, r0
34188c4a:	6013      	str	r3, [r2, #0]
34188c4c:	b005      	add	sp, #20
34188c4e:	ecbd 8b02 	vpop	{d8}
34188c52:	bdf0      	pop	{r4, r5, r6, r7, pc}
34188c54:	2d46      	cmp	r5, #70	@ 0x46
34188c56:	eb00 0204 	add.w	r2, r0, r4
34188c5a:	d1e9      	bne.n	34188c30 <__cvt+0x58>
34188c5c:	7803      	ldrb	r3, [r0, #0]
34188c5e:	2b30      	cmp	r3, #48	@ 0x30
34188c60:	d107      	bne.n	34188c72 <__cvt+0x9a>
34188c62:	eeb5 8b40 	vcmp.f64	d8, #0.0
34188c66:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188c6a:	bf1c      	itt	ne
34188c6c:	f1c4 0401 	rsbne	r4, r4, #1
34188c70:	6034      	strne	r4, [r6, #0]
34188c72:	6833      	ldr	r3, [r6, #0]
34188c74:	441a      	add	r2, r3
34188c76:	e7db      	b.n	34188c30 <__cvt+0x58>
34188c78:	1c5c      	adds	r4, r3, #1
34188c7a:	9403      	str	r4, [sp, #12]
34188c7c:	7019      	strb	r1, [r3, #0]
34188c7e:	e7de      	b.n	34188c3e <__cvt+0x66>

34188c80 <__exponent>:
34188c80:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
34188c82:	2900      	cmp	r1, #0
34188c84:	7002      	strb	r2, [r0, #0]
34188c86:	bfba      	itte	lt
34188c88:	4249      	neglt	r1, r1
34188c8a:	232d      	movlt	r3, #45	@ 0x2d
34188c8c:	232b      	movge	r3, #43	@ 0x2b
34188c8e:	2909      	cmp	r1, #9
34188c90:	7043      	strb	r3, [r0, #1]
34188c92:	dd28      	ble.n	34188ce6 <__exponent+0x66>
34188c94:	f10d 0407 	add.w	r4, sp, #7
34188c98:	270a      	movs	r7, #10
34188c9a:	4625      	mov	r5, r4
34188c9c:	4622      	mov	r2, r4
34188c9e:	3c01      	subs	r4, #1
34188ca0:	fbb1 f6f7 	udiv	r6, r1, r7
34188ca4:	fb07 1316 	mls	r3, r7, r6, r1
34188ca8:	3330      	adds	r3, #48	@ 0x30
34188caa:	f802 3c01 	strb.w	r3, [r2, #-1]
34188cae:	460b      	mov	r3, r1
34188cb0:	4631      	mov	r1, r6
34188cb2:	2b63      	cmp	r3, #99	@ 0x63
34188cb4:	dcf2      	bgt.n	34188c9c <__exponent+0x1c>
34188cb6:	3130      	adds	r1, #48	@ 0x30
34188cb8:	1e93      	subs	r3, r2, #2
34188cba:	f804 1c01 	strb.w	r1, [r4, #-1]
34188cbe:	1c41      	adds	r1, r0, #1
34188cc0:	461c      	mov	r4, r3
34188cc2:	42ab      	cmp	r3, r5
34188cc4:	d30a      	bcc.n	34188cdc <__exponent+0x5c>
34188cc6:	f10d 0309 	add.w	r3, sp, #9
34188cca:	1a9b      	subs	r3, r3, r2
34188ccc:	1c82      	adds	r2, r0, #2
34188cce:	42a5      	cmp	r5, r4
34188cd0:	bf38      	it	cc
34188cd2:	2300      	movcc	r3, #0
34188cd4:	4413      	add	r3, r2
34188cd6:	1a18      	subs	r0, r3, r0
34188cd8:	b003      	add	sp, #12
34188cda:	bdf0      	pop	{r4, r5, r6, r7, pc}
34188cdc:	f813 6b01 	ldrb.w	r6, [r3], #1
34188ce0:	f801 6f01 	strb.w	r6, [r1, #1]!
34188ce4:	e7ed      	b.n	34188cc2 <__exponent+0x42>
34188ce6:	2330      	movs	r3, #48	@ 0x30
34188ce8:	3130      	adds	r1, #48	@ 0x30
34188cea:	7083      	strb	r3, [r0, #2]
34188cec:	1d03      	adds	r3, r0, #4
34188cee:	70c1      	strb	r1, [r0, #3]
34188cf0:	e7f1      	b.n	34188cd6 <__exponent+0x56>
34188cf2:	0000      	movs	r0, r0
34188cf4:	0000      	movs	r0, r0
	...

34188cf8 <_printf_float>:
34188cf8:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34188cfc:	b08d      	sub	sp, #52	@ 0x34
34188cfe:	460c      	mov	r4, r1
34188d00:	4616      	mov	r6, r2
34188d02:	461f      	mov	r7, r3
34188d04:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
34188d08:	4605      	mov	r5, r0
34188d0a:	f000 fdb9 	bl	34189880 <_localeconv_r>
34188d0e:	f8d0 b000 	ldr.w	fp, [r0]
34188d12:	4658      	mov	r0, fp
34188d14:	f7f7 fefc 	bl	34180b10 <strlen>
34188d18:	2300      	movs	r3, #0
34188d1a:	f894 9018 	ldrb.w	r9, [r4, #24]
34188d1e:	930a      	str	r3, [sp, #40]	@ 0x28
34188d20:	f8d8 3000 	ldr.w	r3, [r8]
34188d24:	6822      	ldr	r2, [r4, #0]
34188d26:	3307      	adds	r3, #7
34188d28:	9005      	str	r0, [sp, #20]
34188d2a:	f023 0307 	bic.w	r3, r3, #7
34188d2e:	ecb3 0b02 	vldmia	r3!, {d0}
34188d32:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 34188f98 <_printf_float+0x2a0>
34188d36:	eeb0 6bc0 	vabs.f64	d6, d0
34188d3a:	f8c8 3000 	str.w	r3, [r8]
34188d3e:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
34188d42:	eeb4 6b47 	vcmp.f64	d6, d7
34188d46:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188d4a:	dd24      	ble.n	34188d96 <_printf_float+0x9e>
34188d4c:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
34188d50:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188d54:	d502      	bpl.n	34188d5c <_printf_float+0x64>
34188d56:	232d      	movs	r3, #45	@ 0x2d
34188d58:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34188d5c:	4990      	ldr	r1, [pc, #576]	@ (34188fa0 <_printf_float+0x2a8>)
34188d5e:	4b91      	ldr	r3, [pc, #580]	@ (34188fa4 <_printf_float+0x2ac>)
34188d60:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
34188d64:	bf8c      	ite	hi
34188d66:	4688      	movhi	r8, r1
34188d68:	4698      	movls	r8, r3
34188d6a:	f022 0204 	bic.w	r2, r2, #4
34188d6e:	2303      	movs	r3, #3
34188d70:	f04f 0a00 	mov.w	sl, #0
34188d74:	6022      	str	r2, [r4, #0]
34188d76:	6123      	str	r3, [r4, #16]
34188d78:	4633      	mov	r3, r6
34188d7a:	aa0b      	add	r2, sp, #44	@ 0x2c
34188d7c:	4621      	mov	r1, r4
34188d7e:	4628      	mov	r0, r5
34188d80:	9700      	str	r7, [sp, #0]
34188d82:	f000 f9d3 	bl	3418912c <_printf_common>
34188d86:	3001      	adds	r0, #1
34188d88:	f040 8089 	bne.w	34188e9e <_printf_float+0x1a6>
34188d8c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188d90:	b00d      	add	sp, #52	@ 0x34
34188d92:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34188d96:	eeb4 0b40 	vcmp.f64	d0, d0
34188d9a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188d9e:	d709      	bvc.n	34188db4 <_printf_float+0xbc>
34188da0:	ee10 3a90 	vmov	r3, s1
34188da4:	4980      	ldr	r1, [pc, #512]	@ (34188fa8 <_printf_float+0x2b0>)
34188da6:	2b00      	cmp	r3, #0
34188da8:	bfbc      	itt	lt
34188daa:	232d      	movlt	r3, #45	@ 0x2d
34188dac:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
34188db0:	4b7e      	ldr	r3, [pc, #504]	@ (34188fac <_printf_float+0x2b4>)
34188db2:	e7d5      	b.n	34188d60 <_printf_float+0x68>
34188db4:	6863      	ldr	r3, [r4, #4]
34188db6:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
34188dba:	1c59      	adds	r1, r3, #1
34188dbc:	d139      	bne.n	34188e32 <_printf_float+0x13a>
34188dbe:	2306      	movs	r3, #6
34188dc0:	6063      	str	r3, [r4, #4]
34188dc2:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
34188dc6:	2300      	movs	r3, #0
34188dc8:	4628      	mov	r0, r5
34188dca:	6022      	str	r2, [r4, #0]
34188dcc:	9303      	str	r3, [sp, #12]
34188dce:	ab0a      	add	r3, sp, #40	@ 0x28
34188dd0:	e9cd 9301 	strd	r9, r3, [sp, #4]
34188dd4:	ab09      	add	r3, sp, #36	@ 0x24
34188dd6:	9300      	str	r3, [sp, #0]
34188dd8:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
34188ddc:	6861      	ldr	r1, [r4, #4]
34188dde:	f7ff fefb 	bl	34188bd8 <__cvt>
34188de2:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34188de6:	4680      	mov	r8, r0
34188de8:	9909      	ldr	r1, [sp, #36]	@ 0x24
34188dea:	d129      	bne.n	34188e40 <_printf_float+0x148>
34188dec:	1cc8      	adds	r0, r1, #3
34188dee:	db02      	blt.n	34188df6 <_printf_float+0xfe>
34188df0:	6863      	ldr	r3, [r4, #4]
34188df2:	428b      	cmp	r3, r1
34188df4:	da41      	bge.n	34188e7a <_printf_float+0x182>
34188df6:	f1a9 0902 	sub.w	r9, r9, #2
34188dfa:	fa5f f989 	uxtb.w	r9, r9
34188dfe:	3901      	subs	r1, #1
34188e00:	464a      	mov	r2, r9
34188e02:	f104 0050 	add.w	r0, r4, #80	@ 0x50
34188e06:	9109      	str	r1, [sp, #36]	@ 0x24
34188e08:	f7ff ff3a 	bl	34188c80 <__exponent>
34188e0c:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
34188e0e:	4682      	mov	sl, r0
34188e10:	1813      	adds	r3, r2, r0
34188e12:	2a01      	cmp	r2, #1
34188e14:	6123      	str	r3, [r4, #16]
34188e16:	dc02      	bgt.n	34188e1e <_printf_float+0x126>
34188e18:	6822      	ldr	r2, [r4, #0]
34188e1a:	07d2      	lsls	r2, r2, #31
34188e1c:	d501      	bpl.n	34188e22 <_printf_float+0x12a>
34188e1e:	3301      	adds	r3, #1
34188e20:	6123      	str	r3, [r4, #16]
34188e22:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
34188e26:	2b00      	cmp	r3, #0
34188e28:	d0a6      	beq.n	34188d78 <_printf_float+0x80>
34188e2a:	232d      	movs	r3, #45	@ 0x2d
34188e2c:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34188e30:	e7a2      	b.n	34188d78 <_printf_float+0x80>
34188e32:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34188e36:	d1c4      	bne.n	34188dc2 <_printf_float+0xca>
34188e38:	2b00      	cmp	r3, #0
34188e3a:	d1c2      	bne.n	34188dc2 <_printf_float+0xca>
34188e3c:	2301      	movs	r3, #1
34188e3e:	e7bf      	b.n	34188dc0 <_printf_float+0xc8>
34188e40:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34188e44:	d9db      	bls.n	34188dfe <_printf_float+0x106>
34188e46:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
34188e4a:	d118      	bne.n	34188e7e <_printf_float+0x186>
34188e4c:	2900      	cmp	r1, #0
34188e4e:	6863      	ldr	r3, [r4, #4]
34188e50:	dd0b      	ble.n	34188e6a <_printf_float+0x172>
34188e52:	6121      	str	r1, [r4, #16]
34188e54:	b913      	cbnz	r3, 34188e5c <_printf_float+0x164>
34188e56:	6822      	ldr	r2, [r4, #0]
34188e58:	07d0      	lsls	r0, r2, #31
34188e5a:	d502      	bpl.n	34188e62 <_printf_float+0x16a>
34188e5c:	3301      	adds	r3, #1
34188e5e:	440b      	add	r3, r1
34188e60:	6123      	str	r3, [r4, #16]
34188e62:	f04f 0a00 	mov.w	sl, #0
34188e66:	65a1      	str	r1, [r4, #88]	@ 0x58
34188e68:	e7db      	b.n	34188e22 <_printf_float+0x12a>
34188e6a:	b913      	cbnz	r3, 34188e72 <_printf_float+0x17a>
34188e6c:	6822      	ldr	r2, [r4, #0]
34188e6e:	07d2      	lsls	r2, r2, #31
34188e70:	d501      	bpl.n	34188e76 <_printf_float+0x17e>
34188e72:	3302      	adds	r3, #2
34188e74:	e7f4      	b.n	34188e60 <_printf_float+0x168>
34188e76:	2301      	movs	r3, #1
34188e78:	e7f2      	b.n	34188e60 <_printf_float+0x168>
34188e7a:	f04f 0967 	mov.w	r9, #103	@ 0x67
34188e7e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34188e80:	428b      	cmp	r3, r1
34188e82:	dc05      	bgt.n	34188e90 <_printf_float+0x198>
34188e84:	6823      	ldr	r3, [r4, #0]
34188e86:	6121      	str	r1, [r4, #16]
34188e88:	07d8      	lsls	r0, r3, #31
34188e8a:	d5ea      	bpl.n	34188e62 <_printf_float+0x16a>
34188e8c:	1c4b      	adds	r3, r1, #1
34188e8e:	e7e7      	b.n	34188e60 <_printf_float+0x168>
34188e90:	2900      	cmp	r1, #0
34188e92:	bfd4      	ite	le
34188e94:	f1c1 0202 	rsble	r2, r1, #2
34188e98:	2201      	movgt	r2, #1
34188e9a:	4413      	add	r3, r2
34188e9c:	e7e0      	b.n	34188e60 <_printf_float+0x168>
34188e9e:	6823      	ldr	r3, [r4, #0]
34188ea0:	055a      	lsls	r2, r3, #21
34188ea2:	d407      	bmi.n	34188eb4 <_printf_float+0x1bc>
34188ea4:	6923      	ldr	r3, [r4, #16]
34188ea6:	4642      	mov	r2, r8
34188ea8:	4631      	mov	r1, r6
34188eaa:	4628      	mov	r0, r5
34188eac:	47b8      	blx	r7
34188eae:	3001      	adds	r0, #1
34188eb0:	d12a      	bne.n	34188f08 <_printf_float+0x210>
34188eb2:	e76b      	b.n	34188d8c <_printf_float+0x94>
34188eb4:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34188eb8:	f240 80e2 	bls.w	34189080 <_printf_float+0x388>
34188ebc:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
34188ec0:	eeb5 7b40 	vcmp.f64	d7, #0.0
34188ec4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188ec8:	d133      	bne.n	34188f32 <_printf_float+0x23a>
34188eca:	2301      	movs	r3, #1
34188ecc:	4a38      	ldr	r2, [pc, #224]	@ (34188fb0 <_printf_float+0x2b8>)
34188ece:	4631      	mov	r1, r6
34188ed0:	4628      	mov	r0, r5
34188ed2:	47b8      	blx	r7
34188ed4:	3001      	adds	r0, #1
34188ed6:	f43f af59 	beq.w	34188d8c <_printf_float+0x94>
34188eda:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
34188ede:	4543      	cmp	r3, r8
34188ee0:	db02      	blt.n	34188ee8 <_printf_float+0x1f0>
34188ee2:	6823      	ldr	r3, [r4, #0]
34188ee4:	07d8      	lsls	r0, r3, #31
34188ee6:	d50f      	bpl.n	34188f08 <_printf_float+0x210>
34188ee8:	9b05      	ldr	r3, [sp, #20]
34188eea:	465a      	mov	r2, fp
34188eec:	4631      	mov	r1, r6
34188eee:	4628      	mov	r0, r5
34188ef0:	47b8      	blx	r7
34188ef2:	3001      	adds	r0, #1
34188ef4:	f43f af4a 	beq.w	34188d8c <_printf_float+0x94>
34188ef8:	f04f 0900 	mov.w	r9, #0
34188efc:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34188f00:	f104 0a1a 	add.w	sl, r4, #26
34188f04:	45c8      	cmp	r8, r9
34188f06:	dc09      	bgt.n	34188f1c <_printf_float+0x224>
34188f08:	6823      	ldr	r3, [r4, #0]
34188f0a:	079b      	lsls	r3, r3, #30
34188f0c:	f100 8109 	bmi.w	34189122 <_printf_float+0x42a>
34188f10:	68e0      	ldr	r0, [r4, #12]
34188f12:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34188f14:	4298      	cmp	r0, r3
34188f16:	bfb8      	it	lt
34188f18:	4618      	movlt	r0, r3
34188f1a:	e739      	b.n	34188d90 <_printf_float+0x98>
34188f1c:	2301      	movs	r3, #1
34188f1e:	4652      	mov	r2, sl
34188f20:	4631      	mov	r1, r6
34188f22:	4628      	mov	r0, r5
34188f24:	47b8      	blx	r7
34188f26:	3001      	adds	r0, #1
34188f28:	f43f af30 	beq.w	34188d8c <_printf_float+0x94>
34188f2c:	f109 0901 	add.w	r9, r9, #1
34188f30:	e7e8      	b.n	34188f04 <_printf_float+0x20c>
34188f32:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34188f34:	2b00      	cmp	r3, #0
34188f36:	dc3d      	bgt.n	34188fb4 <_printf_float+0x2bc>
34188f38:	2301      	movs	r3, #1
34188f3a:	4a1d      	ldr	r2, [pc, #116]	@ (34188fb0 <_printf_float+0x2b8>)
34188f3c:	4631      	mov	r1, r6
34188f3e:	4628      	mov	r0, r5
34188f40:	47b8      	blx	r7
34188f42:	3001      	adds	r0, #1
34188f44:	f43f af22 	beq.w	34188d8c <_printf_float+0x94>
34188f48:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
34188f4c:	ea59 0303 	orrs.w	r3, r9, r3
34188f50:	d102      	bne.n	34188f58 <_printf_float+0x260>
34188f52:	6823      	ldr	r3, [r4, #0]
34188f54:	07d9      	lsls	r1, r3, #31
34188f56:	d5d7      	bpl.n	34188f08 <_printf_float+0x210>
34188f58:	9b05      	ldr	r3, [sp, #20]
34188f5a:	465a      	mov	r2, fp
34188f5c:	4631      	mov	r1, r6
34188f5e:	4628      	mov	r0, r5
34188f60:	47b8      	blx	r7
34188f62:	3001      	adds	r0, #1
34188f64:	f43f af12 	beq.w	34188d8c <_printf_float+0x94>
34188f68:	f04f 0a00 	mov.w	sl, #0
34188f6c:	f104 0b1a 	add.w	fp, r4, #26
34188f70:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34188f72:	425b      	negs	r3, r3
34188f74:	4553      	cmp	r3, sl
34188f76:	dc01      	bgt.n	34188f7c <_printf_float+0x284>
34188f78:	464b      	mov	r3, r9
34188f7a:	e794      	b.n	34188ea6 <_printf_float+0x1ae>
34188f7c:	2301      	movs	r3, #1
34188f7e:	465a      	mov	r2, fp
34188f80:	4631      	mov	r1, r6
34188f82:	4628      	mov	r0, r5
34188f84:	47b8      	blx	r7
34188f86:	3001      	adds	r0, #1
34188f88:	f43f af00 	beq.w	34188d8c <_printf_float+0x94>
34188f8c:	f10a 0a01 	add.w	sl, sl, #1
34188f90:	e7ee      	b.n	34188f70 <_printf_float+0x278>
34188f92:	bf00      	nop
34188f94:	f3af 8000 	nop.w
34188f98:	ffffffff 	.word	0xffffffff
34188f9c:	7fefffff 	.word	0x7fefffff
34188fa0:	3418b6be 	.word	0x3418b6be
34188fa4:	3418b6ba 	.word	0x3418b6ba
34188fa8:	3418b6c6 	.word	0x3418b6c6
34188fac:	3418b6c2 	.word	0x3418b6c2
34188fb0:	3418b6ca 	.word	0x3418b6ca
34188fb4:	6da3      	ldr	r3, [r4, #88]	@ 0x58
34188fb6:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
34188fba:	4553      	cmp	r3, sl
34188fbc:	bfa8      	it	ge
34188fbe:	4653      	movge	r3, sl
34188fc0:	2b00      	cmp	r3, #0
34188fc2:	4699      	mov	r9, r3
34188fc4:	dc37      	bgt.n	34189036 <_printf_float+0x33e>
34188fc6:	2300      	movs	r3, #0
34188fc8:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
34188fcc:	f104 021a 	add.w	r2, r4, #26
34188fd0:	9307      	str	r3, [sp, #28]
34188fd2:	6da3      	ldr	r3, [r4, #88]	@ 0x58
34188fd4:	9907      	ldr	r1, [sp, #28]
34188fd6:	9306      	str	r3, [sp, #24]
34188fd8:	eba3 0309 	sub.w	r3, r3, r9
34188fdc:	428b      	cmp	r3, r1
34188fde:	dc31      	bgt.n	34189044 <_printf_float+0x34c>
34188fe0:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34188fe2:	459a      	cmp	sl, r3
34188fe4:	dc3b      	bgt.n	3418905e <_printf_float+0x366>
34188fe6:	6823      	ldr	r3, [r4, #0]
34188fe8:	07da      	lsls	r2, r3, #31
34188fea:	d438      	bmi.n	3418905e <_printf_float+0x366>
34188fec:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34188fee:	ebaa 0903 	sub.w	r9, sl, r3
34188ff2:	9b06      	ldr	r3, [sp, #24]
34188ff4:	ebaa 0303 	sub.w	r3, sl, r3
34188ff8:	4599      	cmp	r9, r3
34188ffa:	bfa8      	it	ge
34188ffc:	4699      	movge	r9, r3
34188ffe:	f1b9 0f00 	cmp.w	r9, #0
34189002:	dc34      	bgt.n	3418906e <_printf_float+0x376>
34189004:	f04f 0800 	mov.w	r8, #0
34189008:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
3418900c:	f104 0b1a 	add.w	fp, r4, #26
34189010:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189012:	ebaa 0303 	sub.w	r3, sl, r3
34189016:	eba3 0309 	sub.w	r3, r3, r9
3418901a:	4543      	cmp	r3, r8
3418901c:	f77f af74 	ble.w	34188f08 <_printf_float+0x210>
34189020:	2301      	movs	r3, #1
34189022:	465a      	mov	r2, fp
34189024:	4631      	mov	r1, r6
34189026:	4628      	mov	r0, r5
34189028:	47b8      	blx	r7
3418902a:	3001      	adds	r0, #1
3418902c:	f43f aeae 	beq.w	34188d8c <_printf_float+0x94>
34189030:	f108 0801 	add.w	r8, r8, #1
34189034:	e7ec      	b.n	34189010 <_printf_float+0x318>
34189036:	4642      	mov	r2, r8
34189038:	4631      	mov	r1, r6
3418903a:	4628      	mov	r0, r5
3418903c:	47b8      	blx	r7
3418903e:	3001      	adds	r0, #1
34189040:	d1c1      	bne.n	34188fc6 <_printf_float+0x2ce>
34189042:	e6a3      	b.n	34188d8c <_printf_float+0x94>
34189044:	2301      	movs	r3, #1
34189046:	4631      	mov	r1, r6
34189048:	4628      	mov	r0, r5
3418904a:	9206      	str	r2, [sp, #24]
3418904c:	47b8      	blx	r7
3418904e:	3001      	adds	r0, #1
34189050:	f43f ae9c 	beq.w	34188d8c <_printf_float+0x94>
34189054:	9b07      	ldr	r3, [sp, #28]
34189056:	9a06      	ldr	r2, [sp, #24]
34189058:	3301      	adds	r3, #1
3418905a:	9307      	str	r3, [sp, #28]
3418905c:	e7b9      	b.n	34188fd2 <_printf_float+0x2da>
3418905e:	9b05      	ldr	r3, [sp, #20]
34189060:	465a      	mov	r2, fp
34189062:	4631      	mov	r1, r6
34189064:	4628      	mov	r0, r5
34189066:	47b8      	blx	r7
34189068:	3001      	adds	r0, #1
3418906a:	d1bf      	bne.n	34188fec <_printf_float+0x2f4>
3418906c:	e68e      	b.n	34188d8c <_printf_float+0x94>
3418906e:	9a06      	ldr	r2, [sp, #24]
34189070:	464b      	mov	r3, r9
34189072:	4631      	mov	r1, r6
34189074:	4628      	mov	r0, r5
34189076:	4442      	add	r2, r8
34189078:	47b8      	blx	r7
3418907a:	3001      	adds	r0, #1
3418907c:	d1c2      	bne.n	34189004 <_printf_float+0x30c>
3418907e:	e685      	b.n	34188d8c <_printf_float+0x94>
34189080:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
34189084:	f1b9 0f01 	cmp.w	r9, #1
34189088:	dc01      	bgt.n	3418908e <_printf_float+0x396>
3418908a:	07db      	lsls	r3, r3, #31
3418908c:	d536      	bpl.n	341890fc <_printf_float+0x404>
3418908e:	2301      	movs	r3, #1
34189090:	4642      	mov	r2, r8
34189092:	4631      	mov	r1, r6
34189094:	4628      	mov	r0, r5
34189096:	47b8      	blx	r7
34189098:	3001      	adds	r0, #1
3418909a:	f43f ae77 	beq.w	34188d8c <_printf_float+0x94>
3418909e:	9b05      	ldr	r3, [sp, #20]
341890a0:	465a      	mov	r2, fp
341890a2:	4631      	mov	r1, r6
341890a4:	4628      	mov	r0, r5
341890a6:	47b8      	blx	r7
341890a8:	3001      	adds	r0, #1
341890aa:	f43f ae6f 	beq.w	34188d8c <_printf_float+0x94>
341890ae:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
341890b2:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
341890b6:	eeb5 7b40 	vcmp.f64	d7, #0.0
341890ba:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341890be:	d018      	beq.n	341890f2 <_printf_float+0x3fa>
341890c0:	464b      	mov	r3, r9
341890c2:	f108 0201 	add.w	r2, r8, #1
341890c6:	4631      	mov	r1, r6
341890c8:	4628      	mov	r0, r5
341890ca:	47b8      	blx	r7
341890cc:	3001      	adds	r0, #1
341890ce:	d10c      	bne.n	341890ea <_printf_float+0x3f2>
341890d0:	e65c      	b.n	34188d8c <_printf_float+0x94>
341890d2:	2301      	movs	r3, #1
341890d4:	465a      	mov	r2, fp
341890d6:	4631      	mov	r1, r6
341890d8:	4628      	mov	r0, r5
341890da:	47b8      	blx	r7
341890dc:	3001      	adds	r0, #1
341890de:	f43f ae55 	beq.w	34188d8c <_printf_float+0x94>
341890e2:	f108 0801 	add.w	r8, r8, #1
341890e6:	45c8      	cmp	r8, r9
341890e8:	dbf3      	blt.n	341890d2 <_printf_float+0x3da>
341890ea:	4653      	mov	r3, sl
341890ec:	f104 0250 	add.w	r2, r4, #80	@ 0x50
341890f0:	e6da      	b.n	34188ea8 <_printf_float+0x1b0>
341890f2:	f04f 0800 	mov.w	r8, #0
341890f6:	f104 0b1a 	add.w	fp, r4, #26
341890fa:	e7f4      	b.n	341890e6 <_printf_float+0x3ee>
341890fc:	2301      	movs	r3, #1
341890fe:	4642      	mov	r2, r8
34189100:	e7e1      	b.n	341890c6 <_printf_float+0x3ce>
34189102:	2301      	movs	r3, #1
34189104:	464a      	mov	r2, r9
34189106:	4631      	mov	r1, r6
34189108:	4628      	mov	r0, r5
3418910a:	47b8      	blx	r7
3418910c:	3001      	adds	r0, #1
3418910e:	f43f ae3d 	beq.w	34188d8c <_printf_float+0x94>
34189112:	f108 0801 	add.w	r8, r8, #1
34189116:	68e3      	ldr	r3, [r4, #12]
34189118:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418911a:	1a5b      	subs	r3, r3, r1
3418911c:	4543      	cmp	r3, r8
3418911e:	dcf0      	bgt.n	34189102 <_printf_float+0x40a>
34189120:	e6f6      	b.n	34188f10 <_printf_float+0x218>
34189122:	f04f 0800 	mov.w	r8, #0
34189126:	f104 0919 	add.w	r9, r4, #25
3418912a:	e7f4      	b.n	34189116 <_printf_float+0x41e>

3418912c <_printf_common>:
3418912c:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34189130:	4616      	mov	r6, r2
34189132:	4698      	mov	r8, r3
34189134:	688a      	ldr	r2, [r1, #8]
34189136:	4607      	mov	r7, r0
34189138:	690b      	ldr	r3, [r1, #16]
3418913a:	460c      	mov	r4, r1
3418913c:	f8dd 9020 	ldr.w	r9, [sp, #32]
34189140:	4293      	cmp	r3, r2
34189142:	bfb8      	it	lt
34189144:	4613      	movlt	r3, r2
34189146:	6033      	str	r3, [r6, #0]
34189148:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
3418914c:	b10a      	cbz	r2, 34189152 <_printf_common+0x26>
3418914e:	3301      	adds	r3, #1
34189150:	6033      	str	r3, [r6, #0]
34189152:	6823      	ldr	r3, [r4, #0]
34189154:	0699      	lsls	r1, r3, #26
34189156:	bf42      	ittt	mi
34189158:	6833      	ldrmi	r3, [r6, #0]
3418915a:	3302      	addmi	r3, #2
3418915c:	6033      	strmi	r3, [r6, #0]
3418915e:	6825      	ldr	r5, [r4, #0]
34189160:	f015 0506 	ands.w	r5, r5, #6
34189164:	d106      	bne.n	34189174 <_printf_common+0x48>
34189166:	f104 0a19 	add.w	sl, r4, #25
3418916a:	68e3      	ldr	r3, [r4, #12]
3418916c:	6832      	ldr	r2, [r6, #0]
3418916e:	1a9b      	subs	r3, r3, r2
34189170:	42ab      	cmp	r3, r5
34189172:	dc2b      	bgt.n	341891cc <_printf_common+0xa0>
34189174:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
34189178:	6822      	ldr	r2, [r4, #0]
3418917a:	3b00      	subs	r3, #0
3418917c:	bf18      	it	ne
3418917e:	2301      	movne	r3, #1
34189180:	0692      	lsls	r2, r2, #26
34189182:	d430      	bmi.n	341891e6 <_printf_common+0xba>
34189184:	f104 0243 	add.w	r2, r4, #67	@ 0x43
34189188:	4641      	mov	r1, r8
3418918a:	4638      	mov	r0, r7
3418918c:	47c8      	blx	r9
3418918e:	3001      	adds	r0, #1
34189190:	d023      	beq.n	341891da <_printf_common+0xae>
34189192:	6823      	ldr	r3, [r4, #0]
34189194:	341a      	adds	r4, #26
34189196:	f854 2c0a 	ldr.w	r2, [r4, #-10]
3418919a:	f003 0306 	and.w	r3, r3, #6
3418919e:	2b04      	cmp	r3, #4
341891a0:	bf0a      	itet	eq
341891a2:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
341891a6:	2500      	movne	r5, #0
341891a8:	6833      	ldreq	r3, [r6, #0]
341891aa:	f04f 0600 	mov.w	r6, #0
341891ae:	bf08      	it	eq
341891b0:	1aed      	subeq	r5, r5, r3
341891b2:	f854 3c12 	ldr.w	r3, [r4, #-18]
341891b6:	bf08      	it	eq
341891b8:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
341891bc:	4293      	cmp	r3, r2
341891be:	bfc4      	itt	gt
341891c0:	1a9b      	subgt	r3, r3, r2
341891c2:	18ed      	addgt	r5, r5, r3
341891c4:	42b5      	cmp	r5, r6
341891c6:	d11a      	bne.n	341891fe <_printf_common+0xd2>
341891c8:	2000      	movs	r0, #0
341891ca:	e008      	b.n	341891de <_printf_common+0xb2>
341891cc:	2301      	movs	r3, #1
341891ce:	4652      	mov	r2, sl
341891d0:	4641      	mov	r1, r8
341891d2:	4638      	mov	r0, r7
341891d4:	47c8      	blx	r9
341891d6:	3001      	adds	r0, #1
341891d8:	d103      	bne.n	341891e2 <_printf_common+0xb6>
341891da:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341891de:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
341891e2:	3501      	adds	r5, #1
341891e4:	e7c1      	b.n	3418916a <_printf_common+0x3e>
341891e6:	18e1      	adds	r1, r4, r3
341891e8:	1c5a      	adds	r2, r3, #1
341891ea:	2030      	movs	r0, #48	@ 0x30
341891ec:	3302      	adds	r3, #2
341891ee:	4422      	add	r2, r4
341891f0:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
341891f4:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
341891f8:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
341891fc:	e7c2      	b.n	34189184 <_printf_common+0x58>
341891fe:	2301      	movs	r3, #1
34189200:	4622      	mov	r2, r4
34189202:	4641      	mov	r1, r8
34189204:	4638      	mov	r0, r7
34189206:	47c8      	blx	r9
34189208:	3001      	adds	r0, #1
3418920a:	d0e6      	beq.n	341891da <_printf_common+0xae>
3418920c:	3601      	adds	r6, #1
3418920e:	e7d9      	b.n	341891c4 <_printf_common+0x98>

34189210 <_printf_i>:
34189210:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
34189214:	7e0d      	ldrb	r5, [r1, #24]
34189216:	b085      	sub	sp, #20
34189218:	4690      	mov	r8, r2
3418921a:	4607      	mov	r7, r0
3418921c:	2d78      	cmp	r5, #120	@ 0x78
3418921e:	460c      	mov	r4, r1
34189220:	4699      	mov	r9, r3
34189222:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189224:	f101 0243 	add.w	r2, r1, #67	@ 0x43
34189228:	d807      	bhi.n	3418923a <_printf_i+0x2a>
3418922a:	2d62      	cmp	r5, #98	@ 0x62
3418922c:	d80a      	bhi.n	34189244 <_printf_i+0x34>
3418922e:	2d00      	cmp	r5, #0
34189230:	f000 80d7 	beq.w	341893e2 <_printf_i+0x1d2>
34189234:	2d58      	cmp	r5, #88	@ 0x58
34189236:	f000 80bc 	beq.w	341893b2 <_printf_i+0x1a2>
3418923a:	f104 0642 	add.w	r6, r4, #66	@ 0x42
3418923e:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
34189242:	e03b      	b.n	341892bc <_printf_i+0xac>
34189244:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
34189248:	2b15      	cmp	r3, #21
3418924a:	d8f6      	bhi.n	3418923a <_printf_i+0x2a>
3418924c:	a101      	add	r1, pc, #4	@ (adr r1, 34189254 <_printf_i+0x44>)
3418924e:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
34189252:	bf00      	nop
34189254:	341892ad 	.word	0x341892ad
34189258:	341892c1 	.word	0x341892c1
3418925c:	3418923b 	.word	0x3418923b
34189260:	3418923b 	.word	0x3418923b
34189264:	3418923b 	.word	0x3418923b
34189268:	3418923b 	.word	0x3418923b
3418926c:	341892c1 	.word	0x341892c1
34189270:	3418923b 	.word	0x3418923b
34189274:	3418923b 	.word	0x3418923b
34189278:	3418923b 	.word	0x3418923b
3418927c:	3418923b 	.word	0x3418923b
34189280:	341893c9 	.word	0x341893c9
34189284:	341892eb 	.word	0x341892eb
34189288:	3418937b 	.word	0x3418937b
3418928c:	3418923b 	.word	0x3418923b
34189290:	3418923b 	.word	0x3418923b
34189294:	341893eb 	.word	0x341893eb
34189298:	3418923b 	.word	0x3418923b
3418929c:	341892eb 	.word	0x341892eb
341892a0:	3418923b 	.word	0x3418923b
341892a4:	3418923b 	.word	0x3418923b
341892a8:	34189383 	.word	0x34189383
341892ac:	6833      	ldr	r3, [r6, #0]
341892ae:	1d1a      	adds	r2, r3, #4
341892b0:	681b      	ldr	r3, [r3, #0]
341892b2:	6032      	str	r2, [r6, #0]
341892b4:	f104 0642 	add.w	r6, r4, #66	@ 0x42
341892b8:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
341892bc:	2301      	movs	r3, #1
341892be:	e0a1      	b.n	34189404 <_printf_i+0x1f4>
341892c0:	6833      	ldr	r3, [r6, #0]
341892c2:	6820      	ldr	r0, [r4, #0]
341892c4:	1d19      	adds	r1, r3, #4
341892c6:	6031      	str	r1, [r6, #0]
341892c8:	0606      	lsls	r6, r0, #24
341892ca:	d501      	bpl.n	341892d0 <_printf_i+0xc0>
341892cc:	681d      	ldr	r5, [r3, #0]
341892ce:	e003      	b.n	341892d8 <_printf_i+0xc8>
341892d0:	0645      	lsls	r5, r0, #25
341892d2:	d5fb      	bpl.n	341892cc <_printf_i+0xbc>
341892d4:	f9b3 5000 	ldrsh.w	r5, [r3]
341892d8:	2d00      	cmp	r5, #0
341892da:	da03      	bge.n	341892e4 <_printf_i+0xd4>
341892dc:	232d      	movs	r3, #45	@ 0x2d
341892de:	426d      	negs	r5, r5
341892e0:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
341892e4:	485b      	ldr	r0, [pc, #364]	@ (34189454 <_printf_i+0x244>)
341892e6:	230a      	movs	r3, #10
341892e8:	e011      	b.n	3418930e <_printf_i+0xfe>
341892ea:	6821      	ldr	r1, [r4, #0]
341892ec:	6833      	ldr	r3, [r6, #0]
341892ee:	0608      	lsls	r0, r1, #24
341892f0:	f853 5b04 	ldr.w	r5, [r3], #4
341892f4:	d402      	bmi.n	341892fc <_printf_i+0xec>
341892f6:	0649      	lsls	r1, r1, #25
341892f8:	bf48      	it	mi
341892fa:	b2ad      	uxthmi	r5, r5
341892fc:	6033      	str	r3, [r6, #0]
341892fe:	7e23      	ldrb	r3, [r4, #24]
34189300:	4854      	ldr	r0, [pc, #336]	@ (34189454 <_printf_i+0x244>)
34189302:	2b6f      	cmp	r3, #111	@ 0x6f
34189304:	d15c      	bne.n	341893c0 <_printf_i+0x1b0>
34189306:	2308      	movs	r3, #8
34189308:	2100      	movs	r1, #0
3418930a:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
3418930e:	6866      	ldr	r6, [r4, #4]
34189310:	2e00      	cmp	r6, #0
34189312:	60a6      	str	r6, [r4, #8]
34189314:	db05      	blt.n	34189322 <_printf_i+0x112>
34189316:	6821      	ldr	r1, [r4, #0]
34189318:	432e      	orrs	r6, r5
3418931a:	f021 0104 	bic.w	r1, r1, #4
3418931e:	6021      	str	r1, [r4, #0]
34189320:	d050      	beq.n	341893c4 <_printf_i+0x1b4>
34189322:	4616      	mov	r6, r2
34189324:	fbb5 f1f3 	udiv	r1, r5, r3
34189328:	fb03 5c11 	mls	ip, r3, r1, r5
3418932c:	f810 c00c 	ldrb.w	ip, [r0, ip]
34189330:	f806 cd01 	strb.w	ip, [r6, #-1]!
34189334:	46ac      	mov	ip, r5
34189336:	460d      	mov	r5, r1
34189338:	4563      	cmp	r3, ip
3418933a:	d9f3      	bls.n	34189324 <_printf_i+0x114>
3418933c:	2b08      	cmp	r3, #8
3418933e:	d10b      	bne.n	34189358 <_printf_i+0x148>
34189340:	6823      	ldr	r3, [r4, #0]
34189342:	07db      	lsls	r3, r3, #31
34189344:	d508      	bpl.n	34189358 <_printf_i+0x148>
34189346:	6923      	ldr	r3, [r4, #16]
34189348:	6861      	ldr	r1, [r4, #4]
3418934a:	4299      	cmp	r1, r3
3418934c:	bfde      	ittt	le
3418934e:	2330      	movle	r3, #48	@ 0x30
34189350:	f806 3c01 	strble.w	r3, [r6, #-1]
34189354:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
34189358:	1b92      	subs	r2, r2, r6
3418935a:	6122      	str	r2, [r4, #16]
3418935c:	4643      	mov	r3, r8
3418935e:	aa03      	add	r2, sp, #12
34189360:	4621      	mov	r1, r4
34189362:	4638      	mov	r0, r7
34189364:	f8cd 9000 	str.w	r9, [sp]
34189368:	f7ff fee0 	bl	3418912c <_printf_common>
3418936c:	3001      	adds	r0, #1
3418936e:	d14e      	bne.n	3418940e <_printf_i+0x1fe>
34189370:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189374:	b005      	add	sp, #20
34189376:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418937a:	6823      	ldr	r3, [r4, #0]
3418937c:	f043 0320 	orr.w	r3, r3, #32
34189380:	6023      	str	r3, [r4, #0]
34189382:	2578      	movs	r5, #120	@ 0x78
34189384:	4834      	ldr	r0, [pc, #208]	@ (34189458 <_printf_i+0x248>)
34189386:	6823      	ldr	r3, [r4, #0]
34189388:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
3418938c:	f013 0f80 	tst.w	r3, #128	@ 0x80
34189390:	6831      	ldr	r1, [r6, #0]
34189392:	f851 5b04 	ldr.w	r5, [r1], #4
34189396:	d103      	bne.n	341893a0 <_printf_i+0x190>
34189398:	f013 0f40 	tst.w	r3, #64	@ 0x40
3418939c:	bf18      	it	ne
3418939e:	b2ad      	uxthne	r5, r5
341893a0:	6031      	str	r1, [r6, #0]
341893a2:	07d9      	lsls	r1, r3, #31
341893a4:	bf44      	itt	mi
341893a6:	f043 0320 	orrmi.w	r3, r3, #32
341893aa:	6023      	strmi	r3, [r4, #0]
341893ac:	b11d      	cbz	r5, 341893b6 <_printf_i+0x1a6>
341893ae:	2310      	movs	r3, #16
341893b0:	e7aa      	b.n	34189308 <_printf_i+0xf8>
341893b2:	4828      	ldr	r0, [pc, #160]	@ (34189454 <_printf_i+0x244>)
341893b4:	e7e7      	b.n	34189386 <_printf_i+0x176>
341893b6:	6823      	ldr	r3, [r4, #0]
341893b8:	f023 0320 	bic.w	r3, r3, #32
341893bc:	6023      	str	r3, [r4, #0]
341893be:	e7f6      	b.n	341893ae <_printf_i+0x19e>
341893c0:	230a      	movs	r3, #10
341893c2:	e7a1      	b.n	34189308 <_printf_i+0xf8>
341893c4:	4616      	mov	r6, r2
341893c6:	e7b9      	b.n	3418933c <_printf_i+0x12c>
341893c8:	6833      	ldr	r3, [r6, #0]
341893ca:	6825      	ldr	r5, [r4, #0]
341893cc:	1d18      	adds	r0, r3, #4
341893ce:	6961      	ldr	r1, [r4, #20]
341893d0:	6030      	str	r0, [r6, #0]
341893d2:	062e      	lsls	r6, r5, #24
341893d4:	681b      	ldr	r3, [r3, #0]
341893d6:	d501      	bpl.n	341893dc <_printf_i+0x1cc>
341893d8:	6019      	str	r1, [r3, #0]
341893da:	e002      	b.n	341893e2 <_printf_i+0x1d2>
341893dc:	0668      	lsls	r0, r5, #25
341893de:	d5fb      	bpl.n	341893d8 <_printf_i+0x1c8>
341893e0:	8019      	strh	r1, [r3, #0]
341893e2:	2300      	movs	r3, #0
341893e4:	4616      	mov	r6, r2
341893e6:	6123      	str	r3, [r4, #16]
341893e8:	e7b8      	b.n	3418935c <_printf_i+0x14c>
341893ea:	6833      	ldr	r3, [r6, #0]
341893ec:	2100      	movs	r1, #0
341893ee:	1d1a      	adds	r2, r3, #4
341893f0:	6032      	str	r2, [r6, #0]
341893f2:	681e      	ldr	r6, [r3, #0]
341893f4:	6862      	ldr	r2, [r4, #4]
341893f6:	4630      	mov	r0, r6
341893f8:	f000 fab9 	bl	3418996e <memchr>
341893fc:	b108      	cbz	r0, 34189402 <_printf_i+0x1f2>
341893fe:	1b80      	subs	r0, r0, r6
34189400:	6060      	str	r0, [r4, #4]
34189402:	6863      	ldr	r3, [r4, #4]
34189404:	6123      	str	r3, [r4, #16]
34189406:	2300      	movs	r3, #0
34189408:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418940c:	e7a6      	b.n	3418935c <_printf_i+0x14c>
3418940e:	6923      	ldr	r3, [r4, #16]
34189410:	4632      	mov	r2, r6
34189412:	4641      	mov	r1, r8
34189414:	4638      	mov	r0, r7
34189416:	47c8      	blx	r9
34189418:	3001      	adds	r0, #1
3418941a:	d0a9      	beq.n	34189370 <_printf_i+0x160>
3418941c:	6823      	ldr	r3, [r4, #0]
3418941e:	079b      	lsls	r3, r3, #30
34189420:	d413      	bmi.n	3418944a <_printf_i+0x23a>
34189422:	68e0      	ldr	r0, [r4, #12]
34189424:	9b03      	ldr	r3, [sp, #12]
34189426:	4298      	cmp	r0, r3
34189428:	bfb8      	it	lt
3418942a:	4618      	movlt	r0, r3
3418942c:	e7a2      	b.n	34189374 <_printf_i+0x164>
3418942e:	2301      	movs	r3, #1
34189430:	4632      	mov	r2, r6
34189432:	4641      	mov	r1, r8
34189434:	4638      	mov	r0, r7
34189436:	47c8      	blx	r9
34189438:	3001      	adds	r0, #1
3418943a:	d099      	beq.n	34189370 <_printf_i+0x160>
3418943c:	3501      	adds	r5, #1
3418943e:	68e3      	ldr	r3, [r4, #12]
34189440:	9903      	ldr	r1, [sp, #12]
34189442:	1a5b      	subs	r3, r3, r1
34189444:	42ab      	cmp	r3, r5
34189446:	dcf2      	bgt.n	3418942e <_printf_i+0x21e>
34189448:	e7eb      	b.n	34189422 <_printf_i+0x212>
3418944a:	2500      	movs	r5, #0
3418944c:	f104 0619 	add.w	r6, r4, #25
34189450:	e7f5      	b.n	3418943e <_printf_i+0x22e>
34189452:	bf00      	nop
34189454:	3418b6cc 	.word	0x3418b6cc
34189458:	3418b6dd 	.word	0x3418b6dd

3418945c <std>:
3418945c:	2300      	movs	r3, #0
3418945e:	b510      	push	{r4, lr}
34189460:	4604      	mov	r4, r0
34189462:	6083      	str	r3, [r0, #8]
34189464:	8181      	strh	r1, [r0, #12]
34189466:	4619      	mov	r1, r3
34189468:	6643      	str	r3, [r0, #100]	@ 0x64
3418946a:	81c2      	strh	r2, [r0, #14]
3418946c:	2208      	movs	r2, #8
3418946e:	6183      	str	r3, [r0, #24]
34189470:	e9c0 3300 	strd	r3, r3, [r0]
34189474:	e9c0 3304 	strd	r3, r3, [r0, #16]
34189478:	305c      	adds	r0, #92	@ 0x5c
3418947a:	f000 f9f9 	bl	34189870 <memset>
3418947e:	4b0d      	ldr	r3, [pc, #52]	@ (341894b4 <std+0x58>)
34189480:	6224      	str	r4, [r4, #32]
34189482:	6263      	str	r3, [r4, #36]	@ 0x24
34189484:	4b0c      	ldr	r3, [pc, #48]	@ (341894b8 <std+0x5c>)
34189486:	62a3      	str	r3, [r4, #40]	@ 0x28
34189488:	4b0c      	ldr	r3, [pc, #48]	@ (341894bc <std+0x60>)
3418948a:	62e3      	str	r3, [r4, #44]	@ 0x2c
3418948c:	4b0c      	ldr	r3, [pc, #48]	@ (341894c0 <std+0x64>)
3418948e:	6323      	str	r3, [r4, #48]	@ 0x30
34189490:	4b0c      	ldr	r3, [pc, #48]	@ (341894c4 <std+0x68>)
34189492:	429c      	cmp	r4, r3
34189494:	d006      	beq.n	341894a4 <std+0x48>
34189496:	f103 0268 	add.w	r2, r3, #104	@ 0x68
3418949a:	4294      	cmp	r4, r2
3418949c:	d002      	beq.n	341894a4 <std+0x48>
3418949e:	33d0      	adds	r3, #208	@ 0xd0
341894a0:	429c      	cmp	r4, r3
341894a2:	d105      	bne.n	341894b0 <std+0x54>
341894a4:	f104 0058 	add.w	r0, r4, #88	@ 0x58
341894a8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341894ac:	f000 ba5c 	b.w	34189968 <__retarget_lock_init_recursive>
341894b0:	bd10      	pop	{r4, pc}
341894b2:	bf00      	nop
341894b4:	341896c5 	.word	0x341896c5
341894b8:	341896e7 	.word	0x341896e7
341894bc:	3418971f 	.word	0x3418971f
341894c0:	34189745 	.word	0x34189745
341894c4:	341cc414 	.word	0x341cc414

341894c8 <stdio_exit_handler>:
341894c8:	4a02      	ldr	r2, [pc, #8]	@ (341894d4 <stdio_exit_handler+0xc>)
341894ca:	4903      	ldr	r1, [pc, #12]	@ (341894d8 <stdio_exit_handler+0x10>)
341894cc:	4803      	ldr	r0, [pc, #12]	@ (341894dc <stdio_exit_handler+0x14>)
341894ce:	f000 b86b 	b.w	341895a8 <_fwalk_sglue>
341894d2:	bf00      	nop
341894d4:	341c7f58 	.word	0x341c7f58
341894d8:	3418b1e9 	.word	0x3418b1e9
341894dc:	341c7f68 	.word	0x341c7f68

341894e0 <cleanup_stdio>:
341894e0:	6841      	ldr	r1, [r0, #4]
341894e2:	4b0c      	ldr	r3, [pc, #48]	@ (34189514 <cleanup_stdio+0x34>)
341894e4:	4299      	cmp	r1, r3
341894e6:	b510      	push	{r4, lr}
341894e8:	4604      	mov	r4, r0
341894ea:	d001      	beq.n	341894f0 <cleanup_stdio+0x10>
341894ec:	f001 fe7c 	bl	3418b1e8 <_fflush_r>
341894f0:	68a1      	ldr	r1, [r4, #8]
341894f2:	4b09      	ldr	r3, [pc, #36]	@ (34189518 <cleanup_stdio+0x38>)
341894f4:	4299      	cmp	r1, r3
341894f6:	d002      	beq.n	341894fe <cleanup_stdio+0x1e>
341894f8:	4620      	mov	r0, r4
341894fa:	f001 fe75 	bl	3418b1e8 <_fflush_r>
341894fe:	68e1      	ldr	r1, [r4, #12]
34189500:	4b06      	ldr	r3, [pc, #24]	@ (3418951c <cleanup_stdio+0x3c>)
34189502:	4299      	cmp	r1, r3
34189504:	d004      	beq.n	34189510 <cleanup_stdio+0x30>
34189506:	4620      	mov	r0, r4
34189508:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418950c:	f001 be6c 	b.w	3418b1e8 <_fflush_r>
34189510:	bd10      	pop	{r4, pc}
34189512:	bf00      	nop
34189514:	341cc414 	.word	0x341cc414
34189518:	341cc47c 	.word	0x341cc47c
3418951c:	341cc4e4 	.word	0x341cc4e4

34189520 <global_stdio_init.part.0>:
34189520:	4b0c      	ldr	r3, [pc, #48]	@ (34189554 <global_stdio_init.part.0+0x34>)
34189522:	2104      	movs	r1, #4
34189524:	4a0c      	ldr	r2, [pc, #48]	@ (34189558 <global_stdio_init.part.0+0x38>)
34189526:	480d      	ldr	r0, [pc, #52]	@ (3418955c <global_stdio_init.part.0+0x3c>)
34189528:	b510      	push	{r4, lr}
3418952a:	601a      	str	r2, [r3, #0]
3418952c:	2200      	movs	r2, #0
3418952e:	f7ff ff95 	bl	3418945c <std>
34189532:	4b0a      	ldr	r3, [pc, #40]	@ (3418955c <global_stdio_init.part.0+0x3c>)
34189534:	2201      	movs	r2, #1
34189536:	2109      	movs	r1, #9
34189538:	461c      	mov	r4, r3
3418953a:	f103 0068 	add.w	r0, r3, #104	@ 0x68
3418953e:	f7ff ff8d 	bl	3418945c <std>
34189542:	2202      	movs	r2, #2
34189544:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
34189548:	2112      	movs	r1, #18
3418954a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418954e:	f7ff bf85 	b.w	3418945c <std>
34189552:	bf00      	nop
34189554:	341cc54c 	.word	0x341cc54c
34189558:	341894c9 	.word	0x341894c9
3418955c:	341cc414 	.word	0x341cc414

34189560 <__sfp_lock_acquire>:
34189560:	4801      	ldr	r0, [pc, #4]	@ (34189568 <__sfp_lock_acquire+0x8>)
34189562:	f000 ba02 	b.w	3418996a <__retarget_lock_acquire_recursive>
34189566:	bf00      	nop
34189568:	341cc555 	.word	0x341cc555

3418956c <__sfp_lock_release>:
3418956c:	4801      	ldr	r0, [pc, #4]	@ (34189574 <__sfp_lock_release+0x8>)
3418956e:	f000 b9fd 	b.w	3418996c <__retarget_lock_release_recursive>
34189572:	bf00      	nop
34189574:	341cc555 	.word	0x341cc555

34189578 <__sinit>:
34189578:	b510      	push	{r4, lr}
3418957a:	4604      	mov	r4, r0
3418957c:	f7ff fff0 	bl	34189560 <__sfp_lock_acquire>
34189580:	6a23      	ldr	r3, [r4, #32]
34189582:	b11b      	cbz	r3, 3418958c <__sinit+0x14>
34189584:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189588:	f7ff bff0 	b.w	3418956c <__sfp_lock_release>
3418958c:	4b04      	ldr	r3, [pc, #16]	@ (341895a0 <__sinit+0x28>)
3418958e:	6223      	str	r3, [r4, #32]
34189590:	4b04      	ldr	r3, [pc, #16]	@ (341895a4 <__sinit+0x2c>)
34189592:	681b      	ldr	r3, [r3, #0]
34189594:	2b00      	cmp	r3, #0
34189596:	d1f5      	bne.n	34189584 <__sinit+0xc>
34189598:	f7ff ffc2 	bl	34189520 <global_stdio_init.part.0>
3418959c:	e7f2      	b.n	34189584 <__sinit+0xc>
3418959e:	bf00      	nop
341895a0:	341894e1 	.word	0x341894e1
341895a4:	341cc54c 	.word	0x341cc54c

341895a8 <_fwalk_sglue>:
341895a8:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341895ac:	4607      	mov	r7, r0
341895ae:	4688      	mov	r8, r1
341895b0:	4614      	mov	r4, r2
341895b2:	2600      	movs	r6, #0
341895b4:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
341895b8:	f1b9 0901 	subs.w	r9, r9, #1
341895bc:	d505      	bpl.n	341895ca <_fwalk_sglue+0x22>
341895be:	6824      	ldr	r4, [r4, #0]
341895c0:	2c00      	cmp	r4, #0
341895c2:	d1f7      	bne.n	341895b4 <_fwalk_sglue+0xc>
341895c4:	4630      	mov	r0, r6
341895c6:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341895ca:	89ab      	ldrh	r3, [r5, #12]
341895cc:	2b01      	cmp	r3, #1
341895ce:	d907      	bls.n	341895e0 <_fwalk_sglue+0x38>
341895d0:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
341895d4:	3301      	adds	r3, #1
341895d6:	d003      	beq.n	341895e0 <_fwalk_sglue+0x38>
341895d8:	4629      	mov	r1, r5
341895da:	4638      	mov	r0, r7
341895dc:	47c0      	blx	r8
341895de:	4306      	orrs	r6, r0
341895e0:	3568      	adds	r5, #104	@ 0x68
341895e2:	e7e9      	b.n	341895b8 <_fwalk_sglue+0x10>

341895e4 <iprintf>:
341895e4:	b40f      	push	{r0, r1, r2, r3}
341895e6:	b507      	push	{r0, r1, r2, lr}
341895e8:	4906      	ldr	r1, [pc, #24]	@ (34189604 <iprintf+0x20>)
341895ea:	ab04      	add	r3, sp, #16
341895ec:	6808      	ldr	r0, [r1, #0]
341895ee:	f853 2b04 	ldr.w	r2, [r3], #4
341895f2:	6881      	ldr	r1, [r0, #8]
341895f4:	9301      	str	r3, [sp, #4]
341895f6:	f001 fc63 	bl	3418aec0 <_vfiprintf_r>
341895fa:	b003      	add	sp, #12
341895fc:	f85d eb04 	ldr.w	lr, [sp], #4
34189600:	b004      	add	sp, #16
34189602:	4770      	bx	lr
34189604:	341c7f64 	.word	0x341c7f64

34189608 <_puts_r>:
34189608:	6a03      	ldr	r3, [r0, #32]
3418960a:	b570      	push	{r4, r5, r6, lr}
3418960c:	4605      	mov	r5, r0
3418960e:	460e      	mov	r6, r1
34189610:	6884      	ldr	r4, [r0, #8]
34189612:	b90b      	cbnz	r3, 34189618 <_puts_r+0x10>
34189614:	f7ff ffb0 	bl	34189578 <__sinit>
34189618:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418961a:	07db      	lsls	r3, r3, #31
3418961c:	d405      	bmi.n	3418962a <_puts_r+0x22>
3418961e:	89a3      	ldrh	r3, [r4, #12]
34189620:	0598      	lsls	r0, r3, #22
34189622:	d402      	bmi.n	3418962a <_puts_r+0x22>
34189624:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189626:	f000 f9a0 	bl	3418996a <__retarget_lock_acquire_recursive>
3418962a:	89a3      	ldrh	r3, [r4, #12]
3418962c:	0719      	lsls	r1, r3, #28
3418962e:	d502      	bpl.n	34189636 <_puts_r+0x2e>
34189630:	6923      	ldr	r3, [r4, #16]
34189632:	2b00      	cmp	r3, #0
34189634:	d135      	bne.n	341896a2 <_puts_r+0x9a>
34189636:	4621      	mov	r1, r4
34189638:	4628      	mov	r0, r5
3418963a:	f000 f8c5 	bl	341897c8 <__swsetup_r>
3418963e:	b380      	cbz	r0, 341896a2 <_puts_r+0x9a>
34189640:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
34189644:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189646:	07da      	lsls	r2, r3, #31
34189648:	d405      	bmi.n	34189656 <_puts_r+0x4e>
3418964a:	89a3      	ldrh	r3, [r4, #12]
3418964c:	059b      	lsls	r3, r3, #22
3418964e:	d402      	bmi.n	34189656 <_puts_r+0x4e>
34189650:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189652:	f000 f98b 	bl	3418996c <__retarget_lock_release_recursive>
34189656:	4628      	mov	r0, r5
34189658:	bd70      	pop	{r4, r5, r6, pc}
3418965a:	2b00      	cmp	r3, #0
3418965c:	da04      	bge.n	34189668 <_puts_r+0x60>
3418965e:	69a2      	ldr	r2, [r4, #24]
34189660:	4293      	cmp	r3, r2
34189662:	db17      	blt.n	34189694 <_puts_r+0x8c>
34189664:	290a      	cmp	r1, #10
34189666:	d015      	beq.n	34189694 <_puts_r+0x8c>
34189668:	6823      	ldr	r3, [r4, #0]
3418966a:	1c5a      	adds	r2, r3, #1
3418966c:	6022      	str	r2, [r4, #0]
3418966e:	7019      	strb	r1, [r3, #0]
34189670:	68a3      	ldr	r3, [r4, #8]
34189672:	f816 1f01 	ldrb.w	r1, [r6, #1]!
34189676:	3b01      	subs	r3, #1
34189678:	60a3      	str	r3, [r4, #8]
3418967a:	2900      	cmp	r1, #0
3418967c:	d1ed      	bne.n	3418965a <_puts_r+0x52>
3418967e:	2b00      	cmp	r3, #0
34189680:	da11      	bge.n	341896a6 <_puts_r+0x9e>
34189682:	4622      	mov	r2, r4
34189684:	210a      	movs	r1, #10
34189686:	4628      	mov	r0, r5
34189688:	f000 f860 	bl	3418974c <__swbuf_r>
3418968c:	3001      	adds	r0, #1
3418968e:	d0d7      	beq.n	34189640 <_puts_r+0x38>
34189690:	250a      	movs	r5, #10
34189692:	e7d7      	b.n	34189644 <_puts_r+0x3c>
34189694:	4622      	mov	r2, r4
34189696:	4628      	mov	r0, r5
34189698:	f000 f858 	bl	3418974c <__swbuf_r>
3418969c:	3001      	adds	r0, #1
3418969e:	d1e7      	bne.n	34189670 <_puts_r+0x68>
341896a0:	e7ce      	b.n	34189640 <_puts_r+0x38>
341896a2:	3e01      	subs	r6, #1
341896a4:	e7e4      	b.n	34189670 <_puts_r+0x68>
341896a6:	6823      	ldr	r3, [r4, #0]
341896a8:	1c5a      	adds	r2, r3, #1
341896aa:	6022      	str	r2, [r4, #0]
341896ac:	220a      	movs	r2, #10
341896ae:	701a      	strb	r2, [r3, #0]
341896b0:	e7ee      	b.n	34189690 <_puts_r+0x88>
	...

341896b4 <puts>:
341896b4:	4b02      	ldr	r3, [pc, #8]	@ (341896c0 <puts+0xc>)
341896b6:	4601      	mov	r1, r0
341896b8:	6818      	ldr	r0, [r3, #0]
341896ba:	f7ff bfa5 	b.w	34189608 <_puts_r>
341896be:	bf00      	nop
341896c0:	341c7f64 	.word	0x341c7f64

341896c4 <__sread>:
341896c4:	b510      	push	{r4, lr}
341896c6:	460c      	mov	r4, r1
341896c8:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
341896cc:	f000 f8fe 	bl	341898cc <_read_r>
341896d0:	2800      	cmp	r0, #0
341896d2:	bfab      	itete	ge
341896d4:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
341896d6:	89a3      	ldrhlt	r3, [r4, #12]
341896d8:	181b      	addge	r3, r3, r0
341896da:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
341896de:	bfac      	ite	ge
341896e0:	6563      	strge	r3, [r4, #84]	@ 0x54
341896e2:	81a3      	strhlt	r3, [r4, #12]
341896e4:	bd10      	pop	{r4, pc}

341896e6 <__swrite>:
341896e6:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
341896ea:	461f      	mov	r7, r3
341896ec:	898b      	ldrh	r3, [r1, #12]
341896ee:	4605      	mov	r5, r0
341896f0:	460c      	mov	r4, r1
341896f2:	05db      	lsls	r3, r3, #23
341896f4:	4616      	mov	r6, r2
341896f6:	d505      	bpl.n	34189704 <__swrite+0x1e>
341896f8:	2302      	movs	r3, #2
341896fa:	2200      	movs	r2, #0
341896fc:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189700:	f000 f8d2 	bl	341898a8 <_lseek_r>
34189704:	89a3      	ldrh	r3, [r4, #12]
34189706:	4632      	mov	r2, r6
34189708:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418970c:	4628      	mov	r0, r5
3418970e:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
34189712:	81a3      	strh	r3, [r4, #12]
34189714:	463b      	mov	r3, r7
34189716:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
3418971a:	f000 b8e9 	b.w	341898f0 <_write_r>

3418971e <__sseek>:
3418971e:	b510      	push	{r4, lr}
34189720:	460c      	mov	r4, r1
34189722:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189726:	f000 f8bf 	bl	341898a8 <_lseek_r>
3418972a:	1c42      	adds	r2, r0, #1
3418972c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189730:	bf15      	itete	ne
34189732:	6560      	strne	r0, [r4, #84]	@ 0x54
34189734:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
34189738:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
3418973c:	81a3      	strheq	r3, [r4, #12]
3418973e:	bf18      	it	ne
34189740:	81a3      	strhne	r3, [r4, #12]
34189742:	bd10      	pop	{r4, pc}

34189744 <__sclose>:
34189744:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189748:	f000 b89e 	b.w	34189888 <_close_r>

3418974c <__swbuf_r>:
3418974c:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418974e:	460e      	mov	r6, r1
34189750:	4614      	mov	r4, r2
34189752:	4605      	mov	r5, r0
34189754:	b118      	cbz	r0, 3418975e <__swbuf_r+0x12>
34189756:	6a03      	ldr	r3, [r0, #32]
34189758:	b90b      	cbnz	r3, 3418975e <__swbuf_r+0x12>
3418975a:	f7ff ff0d 	bl	34189578 <__sinit>
3418975e:	69a3      	ldr	r3, [r4, #24]
34189760:	60a3      	str	r3, [r4, #8]
34189762:	89a3      	ldrh	r3, [r4, #12]
34189764:	071a      	lsls	r2, r3, #28
34189766:	d501      	bpl.n	3418976c <__swbuf_r+0x20>
34189768:	6923      	ldr	r3, [r4, #16]
3418976a:	b943      	cbnz	r3, 3418977e <__swbuf_r+0x32>
3418976c:	4621      	mov	r1, r4
3418976e:	4628      	mov	r0, r5
34189770:	f000 f82a 	bl	341897c8 <__swsetup_r>
34189774:	b118      	cbz	r0, 3418977e <__swbuf_r+0x32>
34189776:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
3418977a:	4638      	mov	r0, r7
3418977c:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
3418977e:	6823      	ldr	r3, [r4, #0]
34189780:	b2f6      	uxtb	r6, r6
34189782:	6922      	ldr	r2, [r4, #16]
34189784:	4637      	mov	r7, r6
34189786:	1a98      	subs	r0, r3, r2
34189788:	6963      	ldr	r3, [r4, #20]
3418978a:	4283      	cmp	r3, r0
3418978c:	dc05      	bgt.n	3418979a <__swbuf_r+0x4e>
3418978e:	4621      	mov	r1, r4
34189790:	4628      	mov	r0, r5
34189792:	f001 fd29 	bl	3418b1e8 <_fflush_r>
34189796:	2800      	cmp	r0, #0
34189798:	d1ed      	bne.n	34189776 <__swbuf_r+0x2a>
3418979a:	68a3      	ldr	r3, [r4, #8]
3418979c:	3b01      	subs	r3, #1
3418979e:	60a3      	str	r3, [r4, #8]
341897a0:	6823      	ldr	r3, [r4, #0]
341897a2:	1c5a      	adds	r2, r3, #1
341897a4:	6022      	str	r2, [r4, #0]
341897a6:	701e      	strb	r6, [r3, #0]
341897a8:	1c43      	adds	r3, r0, #1
341897aa:	6962      	ldr	r2, [r4, #20]
341897ac:	429a      	cmp	r2, r3
341897ae:	d004      	beq.n	341897ba <__swbuf_r+0x6e>
341897b0:	89a3      	ldrh	r3, [r4, #12]
341897b2:	07db      	lsls	r3, r3, #31
341897b4:	d5e1      	bpl.n	3418977a <__swbuf_r+0x2e>
341897b6:	2e0a      	cmp	r6, #10
341897b8:	d1df      	bne.n	3418977a <__swbuf_r+0x2e>
341897ba:	4621      	mov	r1, r4
341897bc:	4628      	mov	r0, r5
341897be:	f001 fd13 	bl	3418b1e8 <_fflush_r>
341897c2:	2800      	cmp	r0, #0
341897c4:	d0d9      	beq.n	3418977a <__swbuf_r+0x2e>
341897c6:	e7d6      	b.n	34189776 <__swbuf_r+0x2a>

341897c8 <__swsetup_r>:
341897c8:	b538      	push	{r3, r4, r5, lr}
341897ca:	4b28      	ldr	r3, [pc, #160]	@ (3418986c <__swsetup_r+0xa4>)
341897cc:	4605      	mov	r5, r0
341897ce:	460c      	mov	r4, r1
341897d0:	6818      	ldr	r0, [r3, #0]
341897d2:	b118      	cbz	r0, 341897dc <__swsetup_r+0x14>
341897d4:	6a03      	ldr	r3, [r0, #32]
341897d6:	b90b      	cbnz	r3, 341897dc <__swsetup_r+0x14>
341897d8:	f7ff fece 	bl	34189578 <__sinit>
341897dc:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
341897e0:	071a      	lsls	r2, r3, #28
341897e2:	d421      	bmi.n	34189828 <__swsetup_r+0x60>
341897e4:	06d8      	lsls	r0, r3, #27
341897e6:	d407      	bmi.n	341897f8 <__swsetup_r+0x30>
341897e8:	2209      	movs	r2, #9
341897ea:	602a      	str	r2, [r5, #0]
341897ec:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
341897f0:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341897f4:	81a3      	strh	r3, [r4, #12]
341897f6:	e030      	b.n	3418985a <__swsetup_r+0x92>
341897f8:	0759      	lsls	r1, r3, #29
341897fa:	d512      	bpl.n	34189822 <__swsetup_r+0x5a>
341897fc:	6b61      	ldr	r1, [r4, #52]	@ 0x34
341897fe:	b141      	cbz	r1, 34189812 <__swsetup_r+0x4a>
34189800:	f104 0344 	add.w	r3, r4, #68	@ 0x44
34189804:	4299      	cmp	r1, r3
34189806:	d002      	beq.n	3418980e <__swsetup_r+0x46>
34189808:	4628      	mov	r0, r5
3418980a:	f000 fea3 	bl	3418a554 <_free_r>
3418980e:	2300      	movs	r3, #0
34189810:	6363      	str	r3, [r4, #52]	@ 0x34
34189812:	2200      	movs	r2, #0
34189814:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189818:	6062      	str	r2, [r4, #4]
3418981a:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
3418981e:	6922      	ldr	r2, [r4, #16]
34189820:	6022      	str	r2, [r4, #0]
34189822:	f043 0308 	orr.w	r3, r3, #8
34189826:	81a3      	strh	r3, [r4, #12]
34189828:	6922      	ldr	r2, [r4, #16]
3418982a:	b93a      	cbnz	r2, 3418983c <__swsetup_r+0x74>
3418982c:	059a      	lsls	r2, r3, #22
3418982e:	d501      	bpl.n	34189834 <__swsetup_r+0x6c>
34189830:	0618      	lsls	r0, r3, #24
34189832:	d503      	bpl.n	3418983c <__swsetup_r+0x74>
34189834:	4621      	mov	r1, r4
34189836:	4628      	mov	r0, r5
34189838:	f001 fd22 	bl	3418b280 <__smakebuf_r>
3418983c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
34189840:	f013 0201 	ands.w	r2, r3, #1
34189844:	d00a      	beq.n	3418985c <__swsetup_r+0x94>
34189846:	2200      	movs	r2, #0
34189848:	60a2      	str	r2, [r4, #8]
3418984a:	6962      	ldr	r2, [r4, #20]
3418984c:	4252      	negs	r2, r2
3418984e:	61a2      	str	r2, [r4, #24]
34189850:	6922      	ldr	r2, [r4, #16]
34189852:	b942      	cbnz	r2, 34189866 <__swsetup_r+0x9e>
34189854:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
34189858:	d1c8      	bne.n	341897ec <__swsetup_r+0x24>
3418985a:	bd38      	pop	{r3, r4, r5, pc}
3418985c:	0799      	lsls	r1, r3, #30
3418985e:	bf58      	it	pl
34189860:	6962      	ldrpl	r2, [r4, #20]
34189862:	60a2      	str	r2, [r4, #8]
34189864:	e7f4      	b.n	34189850 <__swsetup_r+0x88>
34189866:	2000      	movs	r0, #0
34189868:	e7f7      	b.n	3418985a <__swsetup_r+0x92>
3418986a:	bf00      	nop
3418986c:	341c7f64 	.word	0x341c7f64

34189870 <memset>:
34189870:	4402      	add	r2, r0
34189872:	4603      	mov	r3, r0
34189874:	4293      	cmp	r3, r2
34189876:	d100      	bne.n	3418987a <memset+0xa>
34189878:	4770      	bx	lr
3418987a:	f803 1b01 	strb.w	r1, [r3], #1
3418987e:	e7f9      	b.n	34189874 <memset+0x4>

34189880 <_localeconv_r>:
34189880:	4800      	ldr	r0, [pc, #0]	@ (34189884 <_localeconv_r+0x4>)
34189882:	4770      	bx	lr
34189884:	341c80a4 	.word	0x341c80a4

34189888 <_close_r>:
34189888:	b538      	push	{r3, r4, r5, lr}
3418988a:	2300      	movs	r3, #0
3418988c:	4d05      	ldr	r5, [pc, #20]	@ (341898a4 <_close_r+0x1c>)
3418988e:	4604      	mov	r4, r0
34189890:	4608      	mov	r0, r1
34189892:	602b      	str	r3, [r5, #0]
34189894:	f7fe fb82 	bl	34187f9c <_close>
34189898:	1c43      	adds	r3, r0, #1
3418989a:	d102      	bne.n	341898a2 <_close_r+0x1a>
3418989c:	682b      	ldr	r3, [r5, #0]
3418989e:	b103      	cbz	r3, 341898a2 <_close_r+0x1a>
341898a0:	6023      	str	r3, [r4, #0]
341898a2:	bd38      	pop	{r3, r4, r5, pc}
341898a4:	341cc550 	.word	0x341cc550

341898a8 <_lseek_r>:
341898a8:	b538      	push	{r3, r4, r5, lr}
341898aa:	4604      	mov	r4, r0
341898ac:	4d06      	ldr	r5, [pc, #24]	@ (341898c8 <_lseek_r+0x20>)
341898ae:	4608      	mov	r0, r1
341898b0:	4611      	mov	r1, r2
341898b2:	2200      	movs	r2, #0
341898b4:	602a      	str	r2, [r5, #0]
341898b6:	461a      	mov	r2, r3
341898b8:	f7fe fb7c 	bl	34187fb4 <_lseek>
341898bc:	1c43      	adds	r3, r0, #1
341898be:	d102      	bne.n	341898c6 <_lseek_r+0x1e>
341898c0:	682b      	ldr	r3, [r5, #0]
341898c2:	b103      	cbz	r3, 341898c6 <_lseek_r+0x1e>
341898c4:	6023      	str	r3, [r4, #0]
341898c6:	bd38      	pop	{r3, r4, r5, pc}
341898c8:	341cc550 	.word	0x341cc550

341898cc <_read_r>:
341898cc:	b538      	push	{r3, r4, r5, lr}
341898ce:	4604      	mov	r4, r0
341898d0:	4d06      	ldr	r5, [pc, #24]	@ (341898ec <_read_r+0x20>)
341898d2:	4608      	mov	r0, r1
341898d4:	4611      	mov	r1, r2
341898d6:	2200      	movs	r2, #0
341898d8:	602a      	str	r2, [r5, #0]
341898da:	461a      	mov	r2, r3
341898dc:	f7fe fb42 	bl	34187f64 <_read>
341898e0:	1c43      	adds	r3, r0, #1
341898e2:	d102      	bne.n	341898ea <_read_r+0x1e>
341898e4:	682b      	ldr	r3, [r5, #0]
341898e6:	b103      	cbz	r3, 341898ea <_read_r+0x1e>
341898e8:	6023      	str	r3, [r4, #0]
341898ea:	bd38      	pop	{r3, r4, r5, pc}
341898ec:	341cc550 	.word	0x341cc550

341898f0 <_write_r>:
341898f0:	b538      	push	{r3, r4, r5, lr}
341898f2:	4604      	mov	r4, r0
341898f4:	4d06      	ldr	r5, [pc, #24]	@ (34189910 <_write_r+0x20>)
341898f6:	4608      	mov	r0, r1
341898f8:	4611      	mov	r1, r2
341898fa:	2200      	movs	r2, #0
341898fc:	602a      	str	r2, [r5, #0]
341898fe:	461a      	mov	r2, r3
34189900:	f7fe fb3e 	bl	34187f80 <_write>
34189904:	1c43      	adds	r3, r0, #1
34189906:	d102      	bne.n	3418990e <_write_r+0x1e>
34189908:	682b      	ldr	r3, [r5, #0]
3418990a:	b103      	cbz	r3, 3418990e <_write_r+0x1e>
3418990c:	6023      	str	r3, [r4, #0]
3418990e:	bd38      	pop	{r3, r4, r5, pc}
34189910:	341cc550 	.word	0x341cc550

34189914 <__errno>:
34189914:	4b01      	ldr	r3, [pc, #4]	@ (3418991c <__errno+0x8>)
34189916:	6818      	ldr	r0, [r3, #0]
34189918:	4770      	bx	lr
3418991a:	bf00      	nop
3418991c:	341c7f64 	.word	0x341c7f64

34189920 <__libc_init_array>:
34189920:	b570      	push	{r4, r5, r6, lr}
34189922:	4b0d      	ldr	r3, [pc, #52]	@ (34189958 <__libc_init_array+0x38>)
34189924:	2600      	movs	r6, #0
34189926:	4d0d      	ldr	r5, [pc, #52]	@ (3418995c <__libc_init_array+0x3c>)
34189928:	1b5b      	subs	r3, r3, r5
3418992a:	109c      	asrs	r4, r3, #2
3418992c:	42a6      	cmp	r6, r4
3418992e:	d109      	bne.n	34189944 <__libc_init_array+0x24>
34189930:	4d0b      	ldr	r5, [pc, #44]	@ (34189960 <__libc_init_array+0x40>)
34189932:	f001 fdc1 	bl	3418b4b8 <_init>
34189936:	4b0b      	ldr	r3, [pc, #44]	@ (34189964 <__libc_init_array+0x44>)
34189938:	2600      	movs	r6, #0
3418993a:	1b5b      	subs	r3, r3, r5
3418993c:	109c      	asrs	r4, r3, #2
3418993e:	42a6      	cmp	r6, r4
34189940:	d105      	bne.n	3418994e <__libc_init_array+0x2e>
34189942:	bd70      	pop	{r4, r5, r6, pc}
34189944:	f855 3b04 	ldr.w	r3, [r5], #4
34189948:	3601      	adds	r6, #1
3418994a:	4798      	blx	r3
3418994c:	e7ee      	b.n	3418992c <__libc_init_array+0xc>
3418994e:	f855 3b04 	ldr.w	r3, [r5], #4
34189952:	3601      	adds	r6, #1
34189954:	4798      	blx	r3
34189956:	e7f2      	b.n	3418993e <__libc_init_array+0x1e>
34189958:	3418ba34 	.word	0x3418ba34
3418995c:	3418ba34 	.word	0x3418ba34
34189960:	3418ba34 	.word	0x3418ba34
34189964:	3418ba38 	.word	0x3418ba38

34189968 <__retarget_lock_init_recursive>:
34189968:	4770      	bx	lr

3418996a <__retarget_lock_acquire_recursive>:
3418996a:	4770      	bx	lr

3418996c <__retarget_lock_release_recursive>:
3418996c:	4770      	bx	lr

3418996e <memchr>:
3418996e:	b2c9      	uxtb	r1, r1
34189970:	4603      	mov	r3, r0
34189972:	4402      	add	r2, r0
34189974:	b510      	push	{r4, lr}
34189976:	4293      	cmp	r3, r2
34189978:	4618      	mov	r0, r3
3418997a:	d101      	bne.n	34189980 <memchr+0x12>
3418997c:	2000      	movs	r0, #0
3418997e:	e003      	b.n	34189988 <memchr+0x1a>
34189980:	7804      	ldrb	r4, [r0, #0]
34189982:	3301      	adds	r3, #1
34189984:	428c      	cmp	r4, r1
34189986:	d1f6      	bne.n	34189976 <memchr+0x8>
34189988:	bd10      	pop	{r4, pc}

3418998a <memcpy>:
3418998a:	440a      	add	r2, r1
3418998c:	1e43      	subs	r3, r0, #1
3418998e:	4291      	cmp	r1, r2
34189990:	d100      	bne.n	34189994 <memcpy+0xa>
34189992:	4770      	bx	lr
34189994:	b510      	push	{r4, lr}
34189996:	f811 4b01 	ldrb.w	r4, [r1], #1
3418999a:	4291      	cmp	r1, r2
3418999c:	f803 4f01 	strb.w	r4, [r3, #1]!
341899a0:	d1f9      	bne.n	34189996 <memcpy+0xc>
341899a2:	bd10      	pop	{r4, pc}

341899a4 <quorem>:
341899a4:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
341899a8:	6903      	ldr	r3, [r0, #16]
341899aa:	4607      	mov	r7, r0
341899ac:	690c      	ldr	r4, [r1, #16]
341899ae:	42a3      	cmp	r3, r4
341899b0:	f2c0 8083 	blt.w	34189aba <quorem+0x116>
341899b4:	3c01      	subs	r4, #1
341899b6:	f100 0514 	add.w	r5, r0, #20
341899ba:	f101 0814 	add.w	r8, r1, #20
341899be:	00a3      	lsls	r3, r4, #2
341899c0:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
341899c4:	eb08 0984 	add.w	r9, r8, r4, lsl #2
341899c8:	9300      	str	r3, [sp, #0]
341899ca:	eb05 0384 	add.w	r3, r5, r4, lsl #2
341899ce:	9301      	str	r3, [sp, #4]
341899d0:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
341899d4:	3301      	adds	r3, #1
341899d6:	429a      	cmp	r2, r3
341899d8:	fbb2 f6f3 	udiv	r6, r2, r3
341899dc:	d331      	bcc.n	34189a42 <quorem+0x9e>
341899de:	f04f 0a00 	mov.w	sl, #0
341899e2:	46c4      	mov	ip, r8
341899e4:	46ae      	mov	lr, r5
341899e6:	46d3      	mov	fp, sl
341899e8:	f85c 3b04 	ldr.w	r3, [ip], #4
341899ec:	b298      	uxth	r0, r3
341899ee:	45e1      	cmp	r9, ip
341899f0:	ea4f 4313 	mov.w	r3, r3, lsr #16
341899f4:	fb06 a000 	mla	r0, r6, r0, sl
341899f8:	ea4f 4210 	mov.w	r2, r0, lsr #16
341899fc:	b280      	uxth	r0, r0
341899fe:	fb06 2303 	mla	r3, r6, r3, r2
34189a02:	f8de 2000 	ldr.w	r2, [lr]
34189a06:	b292      	uxth	r2, r2
34189a08:	ea4f 4a13 	mov.w	sl, r3, lsr #16
34189a0c:	eba2 0200 	sub.w	r2, r2, r0
34189a10:	b29b      	uxth	r3, r3
34189a12:	f8de 0000 	ldr.w	r0, [lr]
34189a16:	445a      	add	r2, fp
34189a18:	ebc3 4322 	rsb	r3, r3, r2, asr #16
34189a1c:	b292      	uxth	r2, r2
34189a1e:	eb03 4310 	add.w	r3, r3, r0, lsr #16
34189a22:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
34189a26:	ea4f 4b23 	mov.w	fp, r3, asr #16
34189a2a:	f84e 2b04 	str.w	r2, [lr], #4
34189a2e:	d2db      	bcs.n	341899e8 <quorem+0x44>
34189a30:	9b00      	ldr	r3, [sp, #0]
34189a32:	58eb      	ldr	r3, [r5, r3]
34189a34:	b92b      	cbnz	r3, 34189a42 <quorem+0x9e>
34189a36:	9b01      	ldr	r3, [sp, #4]
34189a38:	3b04      	subs	r3, #4
34189a3a:	429d      	cmp	r5, r3
34189a3c:	461a      	mov	r2, r3
34189a3e:	d330      	bcc.n	34189aa2 <quorem+0xfe>
34189a40:	613c      	str	r4, [r7, #16]
34189a42:	4638      	mov	r0, r7
34189a44:	f001 f902 	bl	3418ac4c <__mcmp>
34189a48:	2800      	cmp	r0, #0
34189a4a:	db26      	blt.n	34189a9a <quorem+0xf6>
34189a4c:	4629      	mov	r1, r5
34189a4e:	2000      	movs	r0, #0
34189a50:	f858 2b04 	ldr.w	r2, [r8], #4
34189a54:	f8d1 c000 	ldr.w	ip, [r1]
34189a58:	fa1f fe82 	uxth.w	lr, r2
34189a5c:	45c1      	cmp	r9, r8
34189a5e:	fa1f f38c 	uxth.w	r3, ip
34189a62:	ea4f 4212 	mov.w	r2, r2, lsr #16
34189a66:	eba3 030e 	sub.w	r3, r3, lr
34189a6a:	4403      	add	r3, r0
34189a6c:	ebc2 4223 	rsb	r2, r2, r3, asr #16
34189a70:	b29b      	uxth	r3, r3
34189a72:	eb02 421c 	add.w	r2, r2, ip, lsr #16
34189a76:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34189a7a:	ea4f 4022 	mov.w	r0, r2, asr #16
34189a7e:	f841 3b04 	str.w	r3, [r1], #4
34189a82:	d2e5      	bcs.n	34189a50 <quorem+0xac>
34189a84:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
34189a88:	eb05 0384 	add.w	r3, r5, r4, lsl #2
34189a8c:	b922      	cbnz	r2, 34189a98 <quorem+0xf4>
34189a8e:	3b04      	subs	r3, #4
34189a90:	429d      	cmp	r5, r3
34189a92:	461a      	mov	r2, r3
34189a94:	d30b      	bcc.n	34189aae <quorem+0x10a>
34189a96:	613c      	str	r4, [r7, #16]
34189a98:	3601      	adds	r6, #1
34189a9a:	4630      	mov	r0, r6
34189a9c:	b003      	add	sp, #12
34189a9e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189aa2:	6812      	ldr	r2, [r2, #0]
34189aa4:	3b04      	subs	r3, #4
34189aa6:	2a00      	cmp	r2, #0
34189aa8:	d1ca      	bne.n	34189a40 <quorem+0x9c>
34189aaa:	3c01      	subs	r4, #1
34189aac:	e7c5      	b.n	34189a3a <quorem+0x96>
34189aae:	6812      	ldr	r2, [r2, #0]
34189ab0:	3b04      	subs	r3, #4
34189ab2:	2a00      	cmp	r2, #0
34189ab4:	d1ef      	bne.n	34189a96 <quorem+0xf2>
34189ab6:	3c01      	subs	r4, #1
34189ab8:	e7ea      	b.n	34189a90 <quorem+0xec>
34189aba:	2000      	movs	r0, #0
34189abc:	e7ee      	b.n	34189a9c <quorem+0xf8>
	...

34189ac0 <_dtoa_r>:
34189ac0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189ac4:	ed2d 8b02 	vpush	{d8}
34189ac8:	b091      	sub	sp, #68	@ 0x44
34189aca:	4681      	mov	r9, r0
34189acc:	9207      	str	r2, [sp, #28]
34189ace:	69c2      	ldr	r2, [r0, #28]
34189ad0:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
34189ad2:	9105      	str	r1, [sp, #20]
34189ad4:	930d      	str	r3, [sp, #52]	@ 0x34
34189ad6:	ec55 4b10 	vmov	r4, r5, d0
34189ada:	ed8d 0b08 	vstr	d0, [sp, #32]
34189ade:	b982      	cbnz	r2, 34189b02 <_dtoa_r+0x42>
34189ae0:	2010      	movs	r0, #16
34189ae2:	f000 fd81 	bl	3418a5e8 <malloc>
34189ae6:	4602      	mov	r2, r0
34189ae8:	f8c9 001c 	str.w	r0, [r9, #28]
34189aec:	b920      	cbnz	r0, 34189af8 <_dtoa_r+0x38>
34189aee:	4b9e      	ldr	r3, [pc, #632]	@ (34189d68 <_dtoa_r+0x2a8>)
34189af0:	21ef      	movs	r1, #239	@ 0xef
34189af2:	489e      	ldr	r0, [pc, #632]	@ (34189d6c <_dtoa_r+0x2ac>)
34189af4:	f001 fc30 	bl	3418b358 <__assert_func>
34189af8:	2300      	movs	r3, #0
34189afa:	e9c0 3301 	strd	r3, r3, [r0, #4]
34189afe:	6003      	str	r3, [r0, #0]
34189b00:	60c3      	str	r3, [r0, #12]
34189b02:	6811      	ldr	r1, [r2, #0]
34189b04:	b159      	cbz	r1, 34189b1e <_dtoa_r+0x5e>
34189b06:	6852      	ldr	r2, [r2, #4]
34189b08:	2301      	movs	r3, #1
34189b0a:	4648      	mov	r0, r9
34189b0c:	4093      	lsls	r3, r2
34189b0e:	604a      	str	r2, [r1, #4]
34189b10:	608b      	str	r3, [r1, #8]
34189b12:	f000 fe5d 	bl	3418a7d0 <_Bfree>
34189b16:	f8d9 301c 	ldr.w	r3, [r9, #28]
34189b1a:	2200      	movs	r2, #0
34189b1c:	601a      	str	r2, [r3, #0]
34189b1e:	1e2f      	subs	r7, r5, #0
34189b20:	bfb7      	itett	lt
34189b22:	2301      	movlt	r3, #1
34189b24:	2300      	movge	r3, #0
34189b26:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
34189b2a:	6033      	strlt	r3, [r6, #0]
34189b2c:	bfa8      	it	ge
34189b2e:	6033      	strge	r3, [r6, #0]
34189b30:	4b8f      	ldr	r3, [pc, #572]	@ (34189d70 <_dtoa_r+0x2b0>)
34189b32:	bfb8      	it	lt
34189b34:	9709      	strlt	r7, [sp, #36]	@ 0x24
34189b36:	43bb      	bics	r3, r7
34189b38:	d110      	bne.n	34189b5c <_dtoa_r+0x9c>
34189b3a:	f3c7 0713 	ubfx	r7, r7, #0, #20
34189b3e:	f242 730f 	movw	r3, #9999	@ 0x270f
34189b42:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
34189b44:	4327      	orrs	r7, r4
34189b46:	6013      	str	r3, [r2, #0]
34189b48:	f000 84d3 	beq.w	3418a4f2 <_dtoa_r+0xa32>
34189b4c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
34189b4e:	4f89      	ldr	r7, [pc, #548]	@ (34189d74 <_dtoa_r+0x2b4>)
34189b50:	2b00      	cmp	r3, #0
34189b52:	f000 84d5 	beq.w	3418a500 <_dtoa_r+0xa40>
34189b56:	1cfb      	adds	r3, r7, #3
34189b58:	f000 bcd0 	b.w	3418a4fc <_dtoa_r+0xa3c>
34189b5c:	ed9d 8b08 	vldr	d8, [sp, #32]
34189b60:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189b64:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189b68:	d10a      	bne.n	34189b80 <_dtoa_r+0xc0>
34189b6a:	2301      	movs	r3, #1
34189b6c:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
34189b6e:	6013      	str	r3, [r2, #0]
34189b70:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
34189b72:	b113      	cbz	r3, 34189b7a <_dtoa_r+0xba>
34189b74:	4b80      	ldr	r3, [pc, #512]	@ (34189d78 <_dtoa_r+0x2b8>)
34189b76:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
34189b78:	6013      	str	r3, [r2, #0]
34189b7a:	4f80      	ldr	r7, [pc, #512]	@ (34189d7c <_dtoa_r+0x2bc>)
34189b7c:	f000 bcc0 	b.w	3418a500 <_dtoa_r+0xa40>
34189b80:	aa0e      	add	r2, sp, #56	@ 0x38
34189b82:	eeb0 0b48 	vmov.f64	d0, d8
34189b86:	a90f      	add	r1, sp, #60	@ 0x3c
34189b88:	4648      	mov	r0, r9
34189b8a:	f001 f917 	bl	3418adbc <__d2b>
34189b8e:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
34189b90:	0d3b      	lsrs	r3, r7, #20
34189b92:	9001      	str	r0, [sp, #4]
34189b94:	d046      	beq.n	34189c24 <_dtoa_r+0x164>
34189b96:	ee18 1a90 	vmov	r1, s17
34189b9a:	eeb0 7b48 	vmov.f64	d7, d8
34189b9e:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
34189ba2:	2000      	movs	r0, #0
34189ba4:	f3c1 0113 	ubfx	r1, r1, #0, #20
34189ba8:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
34189bac:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
34189bb0:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
34189bb4:	ee07 1a90 	vmov	s15, r1
34189bb8:	900b      	str	r0, [sp, #44]	@ 0x2c
34189bba:	ee37 7b46 	vsub.f64	d7, d7, d6
34189bbe:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 34189d50 <_dtoa_r+0x290>
34189bc2:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 34189d58 <_dtoa_r+0x298>
34189bc6:	eea7 6b05 	vfma.f64	d6, d7, d5
34189bca:	ee07 3a90 	vmov	s15, r3
34189bce:	eeb8 4be7 	vcvt.f64.s32	d4, s15
34189bd2:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 34189d60 <_dtoa_r+0x2a0>
34189bd6:	eeb0 7b46 	vmov.f64	d7, d6
34189bda:	eea4 7b05 	vfma.f64	d7, d4, d5
34189bde:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
34189be2:	eefd 6bc7 	vcvt.s32.f64	s13, d7
34189be6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189bea:	ee16 8a90 	vmov	r8, s13
34189bee:	d508      	bpl.n	34189c02 <_dtoa_r+0x142>
34189bf0:	eeb8 6be6 	vcvt.f64.s32	d6, s13
34189bf4:	eeb4 6b47 	vcmp.f64	d6, d7
34189bf8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189bfc:	bf18      	it	ne
34189bfe:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
34189c02:	f1b8 0f16 	cmp.w	r8, #22
34189c06:	d82d      	bhi.n	34189c64 <_dtoa_r+0x1a4>
34189c08:	495d      	ldr	r1, [pc, #372]	@ (34189d80 <_dtoa_r+0x2c0>)
34189c0a:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
34189c0e:	ed91 7b00 	vldr	d7, [r1]
34189c12:	eeb4 8bc7 	vcmpe.f64	d8, d7
34189c16:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189c1a:	d501      	bpl.n	34189c20 <_dtoa_r+0x160>
34189c1c:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189c20:	2100      	movs	r1, #0
34189c22:	e020      	b.n	34189c66 <_dtoa_r+0x1a6>
34189c24:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
34189c26:	2001      	movs	r0, #1
34189c28:	4413      	add	r3, r2
34189c2a:	f203 4132 	addw	r1, r3, #1074	@ 0x432
34189c2e:	2920      	cmp	r1, #32
34189c30:	bfc9      	itett	gt
34189c32:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
34189c36:	f1c1 0120 	rsble	r1, r1, #32
34189c3a:	408f      	lslgt	r7, r1
34189c3c:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
34189c40:	bfd8      	it	le
34189c42:	fa04 f101 	lslle.w	r1, r4, r1
34189c46:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
34189c4a:	bfc4      	itt	gt
34189c4c:	fa24 f101 	lsrgt.w	r1, r4, r1
34189c50:	4339      	orrgt	r1, r7
34189c52:	ee07 1a90 	vmov	s15, r1
34189c56:	eeb8 7b67 	vcvt.f64.u32	d7, s15
34189c5a:	ee17 1a90 	vmov	r1, s15
34189c5e:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
34189c62:	e7a5      	b.n	34189bb0 <_dtoa_r+0xf0>
34189c64:	2101      	movs	r1, #1
34189c66:	1ad2      	subs	r2, r2, r3
34189c68:	910c      	str	r1, [sp, #48]	@ 0x30
34189c6a:	1e53      	subs	r3, r2, #1
34189c6c:	9304      	str	r3, [sp, #16]
34189c6e:	bf49      	itett	mi
34189c70:	f1c2 0301 	rsbmi	r3, r2, #1
34189c74:	2300      	movpl	r3, #0
34189c76:	9302      	strmi	r3, [sp, #8]
34189c78:	2300      	movmi	r3, #0
34189c7a:	bf54      	ite	pl
34189c7c:	9302      	strpl	r3, [sp, #8]
34189c7e:	9304      	strmi	r3, [sp, #16]
34189c80:	f1b8 0f00 	cmp.w	r8, #0
34189c84:	db16      	blt.n	34189cb4 <_dtoa_r+0x1f4>
34189c86:	9b04      	ldr	r3, [sp, #16]
34189c88:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
34189c8c:	4443      	add	r3, r8
34189c8e:	9304      	str	r3, [sp, #16]
34189c90:	2300      	movs	r3, #0
34189c92:	9a05      	ldr	r2, [sp, #20]
34189c94:	2a09      	cmp	r2, #9
34189c96:	d843      	bhi.n	34189d20 <_dtoa_r+0x260>
34189c98:	2a05      	cmp	r2, #5
34189c9a:	bfc5      	ittet	gt
34189c9c:	3a04      	subgt	r2, #4
34189c9e:	2400      	movgt	r4, #0
34189ca0:	2401      	movle	r4, #1
34189ca2:	9205      	strgt	r2, [sp, #20]
34189ca4:	9a05      	ldr	r2, [sp, #20]
34189ca6:	3a02      	subs	r2, #2
34189ca8:	2a03      	cmp	r2, #3
34189caa:	d844      	bhi.n	34189d36 <_dtoa_r+0x276>
34189cac:	e8df f002 	tbb	[pc, r2]
34189cb0:	0b173634 	.word	0x0b173634
34189cb4:	9b02      	ldr	r3, [sp, #8]
34189cb6:	2200      	movs	r2, #0
34189cb8:	eba3 0308 	sub.w	r3, r3, r8
34189cbc:	920a      	str	r2, [sp, #40]	@ 0x28
34189cbe:	9302      	str	r3, [sp, #8]
34189cc0:	f1c8 0300 	rsb	r3, r8, #0
34189cc4:	e7e5      	b.n	34189c92 <_dtoa_r+0x1d2>
34189cc6:	2201      	movs	r2, #1
34189cc8:	9206      	str	r2, [sp, #24]
34189cca:	9a07      	ldr	r2, [sp, #28]
34189ccc:	eb08 0b02 	add.w	fp, r8, r2
34189cd0:	f10b 0a01 	add.w	sl, fp, #1
34189cd4:	4652      	mov	r2, sl
34189cd6:	2a01      	cmp	r2, #1
34189cd8:	bfb8      	it	lt
34189cda:	2201      	movlt	r2, #1
34189cdc:	e006      	b.n	34189cec <_dtoa_r+0x22c>
34189cde:	2201      	movs	r2, #1
34189ce0:	9206      	str	r2, [sp, #24]
34189ce2:	9a07      	ldr	r2, [sp, #28]
34189ce4:	2a00      	cmp	r2, #0
34189ce6:	dd29      	ble.n	34189d3c <_dtoa_r+0x27c>
34189ce8:	4693      	mov	fp, r2
34189cea:	4692      	mov	sl, r2
34189cec:	f8d9 501c 	ldr.w	r5, [r9, #28]
34189cf0:	2100      	movs	r1, #0
34189cf2:	2004      	movs	r0, #4
34189cf4:	f100 0614 	add.w	r6, r0, #20
34189cf8:	4296      	cmp	r6, r2
34189cfa:	d926      	bls.n	34189d4a <_dtoa_r+0x28a>
34189cfc:	4648      	mov	r0, r9
34189cfe:	6069      	str	r1, [r5, #4]
34189d00:	9303      	str	r3, [sp, #12]
34189d02:	f000 fd27 	bl	3418a754 <_Balloc>
34189d06:	9b03      	ldr	r3, [sp, #12]
34189d08:	4607      	mov	r7, r0
34189d0a:	2800      	cmp	r0, #0
34189d0c:	d13c      	bne.n	34189d88 <_dtoa_r+0x2c8>
34189d0e:	4b1d      	ldr	r3, [pc, #116]	@ (34189d84 <_dtoa_r+0x2c4>)
34189d10:	4602      	mov	r2, r0
34189d12:	f240 11af 	movw	r1, #431	@ 0x1af
34189d16:	e6ec      	b.n	34189af2 <_dtoa_r+0x32>
34189d18:	2200      	movs	r2, #0
34189d1a:	e7e1      	b.n	34189ce0 <_dtoa_r+0x220>
34189d1c:	2200      	movs	r2, #0
34189d1e:	e7d3      	b.n	34189cc8 <_dtoa_r+0x208>
34189d20:	2401      	movs	r4, #1
34189d22:	2200      	movs	r2, #0
34189d24:	e9cd 2405 	strd	r2, r4, [sp, #20]
34189d28:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
34189d2c:	2100      	movs	r1, #0
34189d2e:	2212      	movs	r2, #18
34189d30:	46da      	mov	sl, fp
34189d32:	9107      	str	r1, [sp, #28]
34189d34:	e7da      	b.n	34189cec <_dtoa_r+0x22c>
34189d36:	2201      	movs	r2, #1
34189d38:	9206      	str	r2, [sp, #24]
34189d3a:	e7f5      	b.n	34189d28 <_dtoa_r+0x268>
34189d3c:	f04f 0b01 	mov.w	fp, #1
34189d40:	46da      	mov	sl, fp
34189d42:	465a      	mov	r2, fp
34189d44:	f8cd b01c 	str.w	fp, [sp, #28]
34189d48:	e7d0      	b.n	34189cec <_dtoa_r+0x22c>
34189d4a:	3101      	adds	r1, #1
34189d4c:	0040      	lsls	r0, r0, #1
34189d4e:	e7d1      	b.n	34189cf4 <_dtoa_r+0x234>
34189d50:	636f4361 	.word	0x636f4361
34189d54:	3fd287a7 	.word	0x3fd287a7
34189d58:	8b60c8b3 	.word	0x8b60c8b3
34189d5c:	3fc68a28 	.word	0x3fc68a28
34189d60:	509f79fb 	.word	0x509f79fb
34189d64:	3fd34413 	.word	0x3fd34413
34189d68:	3418b6fb 	.word	0x3418b6fb
34189d6c:	3418b712 	.word	0x3418b712
34189d70:	7ff00000 	.word	0x7ff00000
34189d74:	3418b6f7 	.word	0x3418b6f7
34189d78:	3418b6cb 	.word	0x3418b6cb
34189d7c:	3418b6ca 	.word	0x3418b6ca
34189d80:	3418b860 	.word	0x3418b860
34189d84:	3418b76a 	.word	0x3418b76a
34189d88:	f8d9 201c 	ldr.w	r2, [r9, #28]
34189d8c:	f1ba 0f0e 	cmp.w	sl, #14
34189d90:	6010      	str	r0, [r2, #0]
34189d92:	d860      	bhi.n	34189e56 <_dtoa_r+0x396>
34189d94:	2c00      	cmp	r4, #0
34189d96:	d05e      	beq.n	34189e56 <_dtoa_r+0x396>
34189d98:	f1b8 0f00 	cmp.w	r8, #0
34189d9c:	f340 80a5 	ble.w	34189eea <_dtoa_r+0x42a>
34189da0:	f008 010f 	and.w	r1, r8, #15
34189da4:	4abd      	ldr	r2, [pc, #756]	@ (3418a09c <_dtoa_r+0x5dc>)
34189da6:	f418 7f80 	tst.w	r8, #256	@ 0x100
34189daa:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
34189dae:	ea4f 1128 	mov.w	r1, r8, asr #4
34189db2:	ed92 6b00 	vldr	d6, [r2]
34189db6:	f000 808a 	beq.w	34189ece <_dtoa_r+0x40e>
34189dba:	4ab9      	ldr	r2, [pc, #740]	@ (3418a0a0 <_dtoa_r+0x5e0>)
34189dbc:	f001 010f 	and.w	r1, r1, #15
34189dc0:	ed92 7b08 	vldr	d7, [r2, #32]
34189dc4:	2203      	movs	r2, #3
34189dc6:	ee88 5b07 	vdiv.f64	d5, d8, d7
34189dca:	48b5      	ldr	r0, [pc, #724]	@ (3418a0a0 <_dtoa_r+0x5e0>)
34189dcc:	2900      	cmp	r1, #0
34189dce:	f040 8082 	bne.w	34189ed6 <_dtoa_r+0x416>
34189dd2:	ee85 7b06 	vdiv.f64	d7, d5, d6
34189dd6:	990c      	ldr	r1, [sp, #48]	@ 0x30
34189dd8:	2900      	cmp	r1, #0
34189dda:	f000 80ac 	beq.w	34189f36 <_dtoa_r+0x476>
34189dde:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
34189de2:	eeb4 7bc6 	vcmpe.f64	d7, d6
34189de6:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189dea:	f140 80a4 	bpl.w	34189f36 <_dtoa_r+0x476>
34189dee:	f1ba 0f00 	cmp.w	sl, #0
34189df2:	f000 80a0 	beq.w	34189f36 <_dtoa_r+0x476>
34189df6:	f1bb 0f00 	cmp.w	fp, #0
34189dfa:	dd2c      	ble.n	34189e56 <_dtoa_r+0x396>
34189dfc:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
34189e00:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
34189e04:	3201      	adds	r2, #1
34189e06:	465e      	mov	r6, fp
34189e08:	9103      	str	r1, [sp, #12]
34189e0a:	ee27 7b06 	vmul.f64	d7, d7, d6
34189e0e:	ee06 2a90 	vmov	s13, r2
34189e12:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
34189e16:	eeb8 6be6 	vcvt.f64.s32	d6, s13
34189e1a:	eea6 5b07 	vfma.f64	d5, d6, d7
34189e1e:	ee15 2a90 	vmov	r2, s11
34189e22:	ec51 0b15 	vmov	r0, r1, d5
34189e26:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
34189e2a:	ec41 0b16 	vmov	d6, r0, r1
34189e2e:	2e00      	cmp	r6, #0
34189e30:	f040 8085 	bne.w	34189f3e <_dtoa_r+0x47e>
34189e34:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
34189e38:	ee37 7b45 	vsub.f64	d7, d7, d5
34189e3c:	eeb4 7bc6 	vcmpe.f64	d7, d6
34189e40:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189e44:	f300 8263 	bgt.w	3418a30e <_dtoa_r+0x84e>
34189e48:	eeb1 6b46 	vneg.f64	d6, d6
34189e4c:	eeb4 7bc6 	vcmpe.f64	d7, d6
34189e50:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189e54:	d41f      	bmi.n	34189e96 <_dtoa_r+0x3d6>
34189e56:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
34189e58:	2a00      	cmp	r2, #0
34189e5a:	f2c0 8123 	blt.w	3418a0a4 <_dtoa_r+0x5e4>
34189e5e:	f1b8 0f0e 	cmp.w	r8, #14
34189e62:	f300 811f 	bgt.w	3418a0a4 <_dtoa_r+0x5e4>
34189e66:	4b8d      	ldr	r3, [pc, #564]	@ (3418a09c <_dtoa_r+0x5dc>)
34189e68:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
34189e6c:	ed93 7b00 	vldr	d7, [r3]
34189e70:	9b07      	ldr	r3, [sp, #28]
34189e72:	2b00      	cmp	r3, #0
34189e74:	f280 80c5 	bge.w	3418a002 <_dtoa_r+0x542>
34189e78:	f1ba 0f00 	cmp.w	sl, #0
34189e7c:	f300 80c1 	bgt.w	3418a002 <_dtoa_r+0x542>
34189e80:	d109      	bne.n	34189e96 <_dtoa_r+0x3d6>
34189e82:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
34189e86:	ee27 7b06 	vmul.f64	d7, d7, d6
34189e8a:	eeb4 8bc7 	vcmpe.f64	d8, d7
34189e8e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189e92:	f200 8239 	bhi.w	3418a308 <_dtoa_r+0x848>
34189e96:	2600      	movs	r6, #0
34189e98:	4634      	mov	r4, r6
34189e9a:	9b07      	ldr	r3, [sp, #28]
34189e9c:	463d      	mov	r5, r7
34189e9e:	43db      	mvns	r3, r3
34189ea0:	9303      	str	r3, [sp, #12]
34189ea2:	46a0      	mov	r8, r4
34189ea4:	2400      	movs	r4, #0
34189ea6:	4631      	mov	r1, r6
34189ea8:	4648      	mov	r0, r9
34189eaa:	f000 fc91 	bl	3418a7d0 <_Bfree>
34189eae:	f1b8 0f00 	cmp.w	r8, #0
34189eb2:	f000 80a0 	beq.w	34189ff6 <_dtoa_r+0x536>
34189eb6:	b12c      	cbz	r4, 34189ec4 <_dtoa_r+0x404>
34189eb8:	4544      	cmp	r4, r8
34189eba:	d003      	beq.n	34189ec4 <_dtoa_r+0x404>
34189ebc:	4621      	mov	r1, r4
34189ebe:	4648      	mov	r0, r9
34189ec0:	f000 fc86 	bl	3418a7d0 <_Bfree>
34189ec4:	4641      	mov	r1, r8
34189ec6:	4648      	mov	r0, r9
34189ec8:	f000 fc82 	bl	3418a7d0 <_Bfree>
34189ecc:	e093      	b.n	34189ff6 <_dtoa_r+0x536>
34189ece:	eeb0 5b48 	vmov.f64	d5, d8
34189ed2:	2202      	movs	r2, #2
34189ed4:	e779      	b.n	34189dca <_dtoa_r+0x30a>
34189ed6:	07ce      	lsls	r6, r1, #31
34189ed8:	d504      	bpl.n	34189ee4 <_dtoa_r+0x424>
34189eda:	3201      	adds	r2, #1
34189edc:	ed90 7b00 	vldr	d7, [r0]
34189ee0:	ee26 6b07 	vmul.f64	d6, d6, d7
34189ee4:	1049      	asrs	r1, r1, #1
34189ee6:	3008      	adds	r0, #8
34189ee8:	e770      	b.n	34189dcc <_dtoa_r+0x30c>
34189eea:	d020      	beq.n	34189f2e <_dtoa_r+0x46e>
34189eec:	f1c8 0100 	rsb	r1, r8, #0
34189ef0:	4a6a      	ldr	r2, [pc, #424]	@ (3418a09c <_dtoa_r+0x5dc>)
34189ef2:	2400      	movs	r4, #0
34189ef4:	f001 000f 	and.w	r0, r1, #15
34189ef8:	1109      	asrs	r1, r1, #4
34189efa:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
34189efe:	4868      	ldr	r0, [pc, #416]	@ (3418a0a0 <_dtoa_r+0x5e0>)
34189f00:	ed92 7b00 	vldr	d7, [r2]
34189f04:	2202      	movs	r2, #2
34189f06:	ee28 7b07 	vmul.f64	d7, d8, d7
34189f0a:	eeb0 6b47 	vmov.f64	d6, d7
34189f0e:	b919      	cbnz	r1, 34189f18 <_dtoa_r+0x458>
34189f10:	2c00      	cmp	r4, #0
34189f12:	fe07 7b06 	vseleq.f64	d7, d7, d6
34189f16:	e75e      	b.n	34189dd6 <_dtoa_r+0x316>
34189f18:	07cd      	lsls	r5, r1, #31
34189f1a:	d505      	bpl.n	34189f28 <_dtoa_r+0x468>
34189f1c:	3201      	adds	r2, #1
34189f1e:	2401      	movs	r4, #1
34189f20:	ed90 5b00 	vldr	d5, [r0]
34189f24:	ee26 6b05 	vmul.f64	d6, d6, d5
34189f28:	1049      	asrs	r1, r1, #1
34189f2a:	3008      	adds	r0, #8
34189f2c:	e7ef      	b.n	34189f0e <_dtoa_r+0x44e>
34189f2e:	eeb0 7b48 	vmov.f64	d7, d8
34189f32:	2202      	movs	r2, #2
34189f34:	e74f      	b.n	34189dd6 <_dtoa_r+0x316>
34189f36:	4656      	mov	r6, sl
34189f38:	f8cd 800c 	str.w	r8, [sp, #12]
34189f3c:	e767      	b.n	34189e0e <_dtoa_r+0x34e>
34189f3e:	4a57      	ldr	r2, [pc, #348]	@ (3418a09c <_dtoa_r+0x5dc>)
34189f40:	19b9      	adds	r1, r7, r6
34189f42:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
34189f46:	ed12 4b02 	vldr	d4, [r2, #-8]
34189f4a:	9a06      	ldr	r2, [sp, #24]
34189f4c:	b34a      	cbz	r2, 34189fa2 <_dtoa_r+0x4e2>
34189f4e:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
34189f52:	463d      	mov	r5, r7
34189f54:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
34189f58:	ee83 5b04 	vdiv.f64	d5, d3, d4
34189f5c:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
34189f60:	ee35 6b46 	vsub.f64	d6, d5, d6
34189f64:	eefd 4bc7 	vcvt.s32.f64	s9, d7
34189f68:	eeb8 5be4 	vcvt.f64.s32	d5, s9
34189f6c:	ee14 2a90 	vmov	r2, s9
34189f70:	3230      	adds	r2, #48	@ 0x30
34189f72:	ee37 7b45 	vsub.f64	d7, d7, d5
34189f76:	f805 2b01 	strb.w	r2, [r5], #1
34189f7a:	eeb4 7bc6 	vcmpe.f64	d7, d6
34189f7e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189f82:	d438      	bmi.n	34189ff6 <_dtoa_r+0x536>
34189f84:	ee32 5b47 	vsub.f64	d5, d2, d7
34189f88:	eeb4 5bc6 	vcmpe.f64	d5, d6
34189f8c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189f90:	d46c      	bmi.n	3418a06c <_dtoa_r+0x5ac>
34189f92:	428d      	cmp	r5, r1
34189f94:	f43f af5f 	beq.w	34189e56 <_dtoa_r+0x396>
34189f98:	ee26 6b03 	vmul.f64	d6, d6, d3
34189f9c:	ee27 7b03 	vmul.f64	d7, d7, d3
34189fa0:	e7e0      	b.n	34189f64 <_dtoa_r+0x4a4>
34189fa2:	ee24 5b06 	vmul.f64	d5, d4, d6
34189fa6:	4638      	mov	r0, r7
34189fa8:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
34189fac:	eefd 4bc7 	vcvt.s32.f64	s9, d7
34189fb0:	ee14 2a90 	vmov	r2, s9
34189fb4:	eeb8 6be4 	vcvt.f64.s32	d6, s9
34189fb8:	3230      	adds	r2, #48	@ 0x30
34189fba:	ee37 7b46 	vsub.f64	d7, d7, d6
34189fbe:	f800 2b01 	strb.w	r2, [r0], #1
34189fc2:	4288      	cmp	r0, r1
34189fc4:	d11a      	bne.n	34189ffc <_dtoa_r+0x53c>
34189fc6:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
34189fca:	19bd      	adds	r5, r7, r6
34189fcc:	ee35 4b06 	vadd.f64	d4, d5, d6
34189fd0:	eeb4 7bc4 	vcmpe.f64	d7, d4
34189fd4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189fd8:	dc48      	bgt.n	3418a06c <_dtoa_r+0x5ac>
34189fda:	ee36 6b45 	vsub.f64	d6, d6, d5
34189fde:	eeb4 7bc6 	vcmpe.f64	d7, d6
34189fe2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189fe6:	f57f af36 	bpl.w	34189e56 <_dtoa_r+0x396>
34189fea:	462b      	mov	r3, r5
34189fec:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
34189ff0:	2a30      	cmp	r2, #48	@ 0x30
34189ff2:	d0fa      	beq.n	34189fea <_dtoa_r+0x52a>
34189ff4:	461d      	mov	r5, r3
34189ff6:	f8dd 800c 	ldr.w	r8, [sp, #12]
34189ffa:	e025      	b.n	3418a048 <_dtoa_r+0x588>
34189ffc:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a000:	e7d4      	b.n	34189fac <_dtoa_r+0x4ec>
3418a002:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418a006:	463d      	mov	r5, r7
3418a008:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418a00c:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418a010:	ee16 3a10 	vmov	r3, s12
3418a014:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418a018:	3330      	adds	r3, #48	@ 0x30
3418a01a:	eea4 8b47 	vfms.f64	d8, d4, d7
3418a01e:	f805 3b01 	strb.w	r3, [r5], #1
3418a022:	1beb      	subs	r3, r5, r7
3418a024:	459a      	cmp	sl, r3
3418a026:	d130      	bne.n	3418a08a <_dtoa_r+0x5ca>
3418a028:	ee38 8b08 	vadd.f64	d8, d8, d8
3418a02c:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a030:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a034:	dc18      	bgt.n	3418a068 <_dtoa_r+0x5a8>
3418a036:	eeb4 8b47 	vcmp.f64	d8, d7
3418a03a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a03e:	d103      	bne.n	3418a048 <_dtoa_r+0x588>
3418a040:	ee16 3a10 	vmov	r3, s12
3418a044:	07db      	lsls	r3, r3, #31
3418a046:	d40f      	bmi.n	3418a068 <_dtoa_r+0x5a8>
3418a048:	9901      	ldr	r1, [sp, #4]
3418a04a:	4648      	mov	r0, r9
3418a04c:	f000 fbc0 	bl	3418a7d0 <_Bfree>
3418a050:	2300      	movs	r3, #0
3418a052:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a054:	702b      	strb	r3, [r5, #0]
3418a056:	f108 0301 	add.w	r3, r8, #1
3418a05a:	6013      	str	r3, [r2, #0]
3418a05c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a05e:	2b00      	cmp	r3, #0
3418a060:	f000 824e 	beq.w	3418a500 <_dtoa_r+0xa40>
3418a064:	601d      	str	r5, [r3, #0]
3418a066:	e24b      	b.n	3418a500 <_dtoa_r+0xa40>
3418a068:	f8cd 800c 	str.w	r8, [sp, #12]
3418a06c:	462b      	mov	r3, r5
3418a06e:	461d      	mov	r5, r3
3418a070:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418a074:	2a39      	cmp	r2, #57	@ 0x39
3418a076:	d105      	bne.n	3418a084 <_dtoa_r+0x5c4>
3418a078:	429f      	cmp	r7, r3
3418a07a:	d1f8      	bne.n	3418a06e <_dtoa_r+0x5ae>
3418a07c:	9a03      	ldr	r2, [sp, #12]
3418a07e:	3201      	adds	r2, #1
3418a080:	9203      	str	r2, [sp, #12]
3418a082:	2230      	movs	r2, #48	@ 0x30
3418a084:	3201      	adds	r2, #1
3418a086:	701a      	strb	r2, [r3, #0]
3418a088:	e7b5      	b.n	34189ff6 <_dtoa_r+0x536>
3418a08a:	ee28 8b05 	vmul.f64	d8, d8, d5
3418a08e:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a092:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a096:	d1b7      	bne.n	3418a008 <_dtoa_r+0x548>
3418a098:	e7d6      	b.n	3418a048 <_dtoa_r+0x588>
3418a09a:	bf00      	nop
3418a09c:	3418b860 	.word	0x3418b860
3418a0a0:	3418b838 	.word	0x3418b838
3418a0a4:	9906      	ldr	r1, [sp, #24]
3418a0a6:	2900      	cmp	r1, #0
3418a0a8:	f000 80ea 	beq.w	3418a280 <_dtoa_r+0x7c0>
3418a0ac:	9905      	ldr	r1, [sp, #20]
3418a0ae:	2901      	cmp	r1, #1
3418a0b0:	f300 80cc 	bgt.w	3418a24c <_dtoa_r+0x78c>
3418a0b4:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418a0b6:	2900      	cmp	r1, #0
3418a0b8:	f000 80c4 	beq.w	3418a244 <_dtoa_r+0x784>
3418a0bc:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418a0c0:	461e      	mov	r6, r3
3418a0c2:	9d02      	ldr	r5, [sp, #8]
3418a0c4:	9303      	str	r3, [sp, #12]
3418a0c6:	2101      	movs	r1, #1
3418a0c8:	9b02      	ldr	r3, [sp, #8]
3418a0ca:	4648      	mov	r0, r9
3418a0cc:	4413      	add	r3, r2
3418a0ce:	9302      	str	r3, [sp, #8]
3418a0d0:	9b04      	ldr	r3, [sp, #16]
3418a0d2:	4413      	add	r3, r2
3418a0d4:	9304      	str	r3, [sp, #16]
3418a0d6:	f000 fc31 	bl	3418a93c <__i2b>
3418a0da:	9b03      	ldr	r3, [sp, #12]
3418a0dc:	4604      	mov	r4, r0
3418a0de:	b165      	cbz	r5, 3418a0fa <_dtoa_r+0x63a>
3418a0e0:	9a04      	ldr	r2, [sp, #16]
3418a0e2:	2a00      	cmp	r2, #0
3418a0e4:	dd09      	ble.n	3418a0fa <_dtoa_r+0x63a>
3418a0e6:	42aa      	cmp	r2, r5
3418a0e8:	9902      	ldr	r1, [sp, #8]
3418a0ea:	bfa8      	it	ge
3418a0ec:	462a      	movge	r2, r5
3418a0ee:	1a89      	subs	r1, r1, r2
3418a0f0:	1aad      	subs	r5, r5, r2
3418a0f2:	9102      	str	r1, [sp, #8]
3418a0f4:	9904      	ldr	r1, [sp, #16]
3418a0f6:	1a8a      	subs	r2, r1, r2
3418a0f8:	9204      	str	r2, [sp, #16]
3418a0fa:	b30b      	cbz	r3, 3418a140 <_dtoa_r+0x680>
3418a0fc:	9a06      	ldr	r2, [sp, #24]
3418a0fe:	2a00      	cmp	r2, #0
3418a100:	f000 80c5 	beq.w	3418a28e <_dtoa_r+0x7ce>
3418a104:	2e00      	cmp	r6, #0
3418a106:	f000 80bf 	beq.w	3418a288 <_dtoa_r+0x7c8>
3418a10a:	4621      	mov	r1, r4
3418a10c:	4632      	mov	r2, r6
3418a10e:	4648      	mov	r0, r9
3418a110:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a112:	f000 fcd3 	bl	3418aabc <__pow5mult>
3418a116:	9a01      	ldr	r2, [sp, #4]
3418a118:	4601      	mov	r1, r0
3418a11a:	4604      	mov	r4, r0
3418a11c:	4648      	mov	r0, r9
3418a11e:	f000 fc23 	bl	3418a968 <__multiply>
3418a122:	9901      	ldr	r1, [sp, #4]
3418a124:	9003      	str	r0, [sp, #12]
3418a126:	4648      	mov	r0, r9
3418a128:	f000 fb52 	bl	3418a7d0 <_Bfree>
3418a12c:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a12e:	1b9b      	subs	r3, r3, r6
3418a130:	f000 80b0 	beq.w	3418a294 <_dtoa_r+0x7d4>
3418a134:	461a      	mov	r2, r3
3418a136:	9903      	ldr	r1, [sp, #12]
3418a138:	4648      	mov	r0, r9
3418a13a:	f000 fcbf 	bl	3418aabc <__pow5mult>
3418a13e:	9001      	str	r0, [sp, #4]
3418a140:	2101      	movs	r1, #1
3418a142:	4648      	mov	r0, r9
3418a144:	f000 fbfa 	bl	3418a93c <__i2b>
3418a148:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a14a:	4606      	mov	r6, r0
3418a14c:	2b00      	cmp	r3, #0
3418a14e:	f000 81dd 	beq.w	3418a50c <_dtoa_r+0xa4c>
3418a152:	461a      	mov	r2, r3
3418a154:	4601      	mov	r1, r0
3418a156:	4648      	mov	r0, r9
3418a158:	f000 fcb0 	bl	3418aabc <__pow5mult>
3418a15c:	9b05      	ldr	r3, [sp, #20]
3418a15e:	4606      	mov	r6, r0
3418a160:	2b01      	cmp	r3, #1
3418a162:	f300 80a0 	bgt.w	3418a2a6 <_dtoa_r+0x7e6>
3418a166:	9b08      	ldr	r3, [sp, #32]
3418a168:	2b00      	cmp	r3, #0
3418a16a:	f040 8096 	bne.w	3418a29a <_dtoa_r+0x7da>
3418a16e:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418a170:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418a174:	2a00      	cmp	r2, #0
3418a176:	f040 8092 	bne.w	3418a29e <_dtoa_r+0x7de>
3418a17a:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418a17e:	0d12      	lsrs	r2, r2, #20
3418a180:	0512      	lsls	r2, r2, #20
3418a182:	2a00      	cmp	r2, #0
3418a184:	f000 808d 	beq.w	3418a2a2 <_dtoa_r+0x7e2>
3418a188:	9b02      	ldr	r3, [sp, #8]
3418a18a:	3301      	adds	r3, #1
3418a18c:	9302      	str	r3, [sp, #8]
3418a18e:	9b04      	ldr	r3, [sp, #16]
3418a190:	3301      	adds	r3, #1
3418a192:	9304      	str	r3, [sp, #16]
3418a194:	2301      	movs	r3, #1
3418a196:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a198:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a19a:	2b00      	cmp	r3, #0
3418a19c:	f000 81bc 	beq.w	3418a518 <_dtoa_r+0xa58>
3418a1a0:	6932      	ldr	r2, [r6, #16]
3418a1a2:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418a1a6:	6910      	ldr	r0, [r2, #16]
3418a1a8:	f000 fb7c 	bl	3418a8a4 <__hi0bits>
3418a1ac:	f1c0 0020 	rsb	r0, r0, #32
3418a1b0:	9b04      	ldr	r3, [sp, #16]
3418a1b2:	4418      	add	r0, r3
3418a1b4:	f010 001f 	ands.w	r0, r0, #31
3418a1b8:	f000 8081 	beq.w	3418a2be <_dtoa_r+0x7fe>
3418a1bc:	f1c0 0220 	rsb	r2, r0, #32
3418a1c0:	2a04      	cmp	r2, #4
3418a1c2:	dd73      	ble.n	3418a2ac <_dtoa_r+0x7ec>
3418a1c4:	f1c0 001c 	rsb	r0, r0, #28
3418a1c8:	9b02      	ldr	r3, [sp, #8]
3418a1ca:	4403      	add	r3, r0
3418a1cc:	4405      	add	r5, r0
3418a1ce:	9302      	str	r3, [sp, #8]
3418a1d0:	9b04      	ldr	r3, [sp, #16]
3418a1d2:	4403      	add	r3, r0
3418a1d4:	9304      	str	r3, [sp, #16]
3418a1d6:	9b02      	ldr	r3, [sp, #8]
3418a1d8:	2b00      	cmp	r3, #0
3418a1da:	dd05      	ble.n	3418a1e8 <_dtoa_r+0x728>
3418a1dc:	461a      	mov	r2, r3
3418a1de:	9901      	ldr	r1, [sp, #4]
3418a1e0:	4648      	mov	r0, r9
3418a1e2:	f000 fcc7 	bl	3418ab74 <__lshift>
3418a1e6:	9001      	str	r0, [sp, #4]
3418a1e8:	9b04      	ldr	r3, [sp, #16]
3418a1ea:	2b00      	cmp	r3, #0
3418a1ec:	dd05      	ble.n	3418a1fa <_dtoa_r+0x73a>
3418a1ee:	4631      	mov	r1, r6
3418a1f0:	461a      	mov	r2, r3
3418a1f2:	4648      	mov	r0, r9
3418a1f4:	f000 fcbe 	bl	3418ab74 <__lshift>
3418a1f8:	4606      	mov	r6, r0
3418a1fa:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418a1fc:	2b00      	cmp	r3, #0
3418a1fe:	d060      	beq.n	3418a2c2 <_dtoa_r+0x802>
3418a200:	4631      	mov	r1, r6
3418a202:	9801      	ldr	r0, [sp, #4]
3418a204:	f000 fd22 	bl	3418ac4c <__mcmp>
3418a208:	2800      	cmp	r0, #0
3418a20a:	da5a      	bge.n	3418a2c2 <_dtoa_r+0x802>
3418a20c:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418a210:	220a      	movs	r2, #10
3418a212:	9901      	ldr	r1, [sp, #4]
3418a214:	4648      	mov	r0, r9
3418a216:	9303      	str	r3, [sp, #12]
3418a218:	2300      	movs	r3, #0
3418a21a:	f000 fafb 	bl	3418a814 <__multadd>
3418a21e:	9b06      	ldr	r3, [sp, #24]
3418a220:	9001      	str	r0, [sp, #4]
3418a222:	2b00      	cmp	r3, #0
3418a224:	f000 817a 	beq.w	3418a51c <_dtoa_r+0xa5c>
3418a228:	4621      	mov	r1, r4
3418a22a:	2300      	movs	r3, #0
3418a22c:	220a      	movs	r2, #10
3418a22e:	4648      	mov	r0, r9
3418a230:	f000 faf0 	bl	3418a814 <__multadd>
3418a234:	f1bb 0f00 	cmp.w	fp, #0
3418a238:	4604      	mov	r4, r0
3418a23a:	dc6e      	bgt.n	3418a31a <_dtoa_r+0x85a>
3418a23c:	9b05      	ldr	r3, [sp, #20]
3418a23e:	2b02      	cmp	r3, #2
3418a240:	dc48      	bgt.n	3418a2d4 <_dtoa_r+0x814>
3418a242:	e06a      	b.n	3418a31a <_dtoa_r+0x85a>
3418a244:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a246:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418a24a:	e739      	b.n	3418a0c0 <_dtoa_r+0x600>
3418a24c:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418a250:	42b3      	cmp	r3, r6
3418a252:	db07      	blt.n	3418a264 <_dtoa_r+0x7a4>
3418a254:	f1ba 0f00 	cmp.w	sl, #0
3418a258:	eba3 0606 	sub.w	r6, r3, r6
3418a25c:	db0b      	blt.n	3418a276 <_dtoa_r+0x7b6>
3418a25e:	9d02      	ldr	r5, [sp, #8]
3418a260:	4652      	mov	r2, sl
3418a262:	e72f      	b.n	3418a0c4 <_dtoa_r+0x604>
3418a264:	1af2      	subs	r2, r6, r3
3418a266:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a268:	9d02      	ldr	r5, [sp, #8]
3418a26a:	4413      	add	r3, r2
3418a26c:	4652      	mov	r2, sl
3418a26e:	930a      	str	r3, [sp, #40]	@ 0x28
3418a270:	4633      	mov	r3, r6
3418a272:	2600      	movs	r6, #0
3418a274:	e726      	b.n	3418a0c4 <_dtoa_r+0x604>
3418a276:	9a02      	ldr	r2, [sp, #8]
3418a278:	eba2 050a 	sub.w	r5, r2, sl
3418a27c:	2200      	movs	r2, #0
3418a27e:	e721      	b.n	3418a0c4 <_dtoa_r+0x604>
3418a280:	461e      	mov	r6, r3
3418a282:	9d02      	ldr	r5, [sp, #8]
3418a284:	9c06      	ldr	r4, [sp, #24]
3418a286:	e72a      	b.n	3418a0de <_dtoa_r+0x61e>
3418a288:	9a01      	ldr	r2, [sp, #4]
3418a28a:	9203      	str	r2, [sp, #12]
3418a28c:	e752      	b.n	3418a134 <_dtoa_r+0x674>
3418a28e:	461a      	mov	r2, r3
3418a290:	9901      	ldr	r1, [sp, #4]
3418a292:	e751      	b.n	3418a138 <_dtoa_r+0x678>
3418a294:	9b03      	ldr	r3, [sp, #12]
3418a296:	9301      	str	r3, [sp, #4]
3418a298:	e752      	b.n	3418a140 <_dtoa_r+0x680>
3418a29a:	2300      	movs	r3, #0
3418a29c:	e77b      	b.n	3418a196 <_dtoa_r+0x6d6>
3418a29e:	9b08      	ldr	r3, [sp, #32]
3418a2a0:	e779      	b.n	3418a196 <_dtoa_r+0x6d6>
3418a2a2:	920b      	str	r2, [sp, #44]	@ 0x2c
3418a2a4:	e778      	b.n	3418a198 <_dtoa_r+0x6d8>
3418a2a6:	2300      	movs	r3, #0
3418a2a8:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a2aa:	e779      	b.n	3418a1a0 <_dtoa_r+0x6e0>
3418a2ac:	d093      	beq.n	3418a1d6 <_dtoa_r+0x716>
3418a2ae:	321c      	adds	r2, #28
3418a2b0:	9b02      	ldr	r3, [sp, #8]
3418a2b2:	4413      	add	r3, r2
3418a2b4:	4415      	add	r5, r2
3418a2b6:	9302      	str	r3, [sp, #8]
3418a2b8:	9b04      	ldr	r3, [sp, #16]
3418a2ba:	4413      	add	r3, r2
3418a2bc:	e78a      	b.n	3418a1d4 <_dtoa_r+0x714>
3418a2be:	4602      	mov	r2, r0
3418a2c0:	e7f5      	b.n	3418a2ae <_dtoa_r+0x7ee>
3418a2c2:	f1ba 0f00 	cmp.w	sl, #0
3418a2c6:	46d3      	mov	fp, sl
3418a2c8:	f8cd 800c 	str.w	r8, [sp, #12]
3418a2cc:	dc21      	bgt.n	3418a312 <_dtoa_r+0x852>
3418a2ce:	9b05      	ldr	r3, [sp, #20]
3418a2d0:	2b02      	cmp	r3, #2
3418a2d2:	dd1e      	ble.n	3418a312 <_dtoa_r+0x852>
3418a2d4:	f1bb 0f00 	cmp.w	fp, #0
3418a2d8:	f47f addf 	bne.w	34189e9a <_dtoa_r+0x3da>
3418a2dc:	4631      	mov	r1, r6
3418a2de:	465b      	mov	r3, fp
3418a2e0:	2205      	movs	r2, #5
3418a2e2:	4648      	mov	r0, r9
3418a2e4:	f000 fa96 	bl	3418a814 <__multadd>
3418a2e8:	4601      	mov	r1, r0
3418a2ea:	4606      	mov	r6, r0
3418a2ec:	9801      	ldr	r0, [sp, #4]
3418a2ee:	f000 fcad 	bl	3418ac4c <__mcmp>
3418a2f2:	2800      	cmp	r0, #0
3418a2f4:	f77f add1 	ble.w	34189e9a <_dtoa_r+0x3da>
3418a2f8:	2331      	movs	r3, #49	@ 0x31
3418a2fa:	463d      	mov	r5, r7
3418a2fc:	f805 3b01 	strb.w	r3, [r5], #1
3418a300:	9b03      	ldr	r3, [sp, #12]
3418a302:	3301      	adds	r3, #1
3418a304:	9303      	str	r3, [sp, #12]
3418a306:	e5cc      	b.n	34189ea2 <_dtoa_r+0x3e2>
3418a308:	4656      	mov	r6, sl
3418a30a:	f8cd 800c 	str.w	r8, [sp, #12]
3418a30e:	4634      	mov	r4, r6
3418a310:	e7f2      	b.n	3418a2f8 <_dtoa_r+0x838>
3418a312:	9b06      	ldr	r3, [sp, #24]
3418a314:	2b00      	cmp	r3, #0
3418a316:	f000 8105 	beq.w	3418a524 <_dtoa_r+0xa64>
3418a31a:	2d00      	cmp	r5, #0
3418a31c:	dd05      	ble.n	3418a32a <_dtoa_r+0x86a>
3418a31e:	4621      	mov	r1, r4
3418a320:	462a      	mov	r2, r5
3418a322:	4648      	mov	r0, r9
3418a324:	f000 fc26 	bl	3418ab74 <__lshift>
3418a328:	4604      	mov	r4, r0
3418a32a:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418a32c:	2b00      	cmp	r3, #0
3418a32e:	d057      	beq.n	3418a3e0 <_dtoa_r+0x920>
3418a330:	6861      	ldr	r1, [r4, #4]
3418a332:	4648      	mov	r0, r9
3418a334:	f000 fa0e 	bl	3418a754 <_Balloc>
3418a338:	4605      	mov	r5, r0
3418a33a:	b928      	cbnz	r0, 3418a348 <_dtoa_r+0x888>
3418a33c:	4b83      	ldr	r3, [pc, #524]	@ (3418a54c <_dtoa_r+0xa8c>)
3418a33e:	4602      	mov	r2, r0
3418a340:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418a344:	f7ff bbd5 	b.w	34189af2 <_dtoa_r+0x32>
3418a348:	6922      	ldr	r2, [r4, #16]
3418a34a:	f104 010c 	add.w	r1, r4, #12
3418a34e:	300c      	adds	r0, #12
3418a350:	3202      	adds	r2, #2
3418a352:	0092      	lsls	r2, r2, #2
3418a354:	f7ff fb19 	bl	3418998a <memcpy>
3418a358:	2201      	movs	r2, #1
3418a35a:	4629      	mov	r1, r5
3418a35c:	4648      	mov	r0, r9
3418a35e:	f000 fc09 	bl	3418ab74 <__lshift>
3418a362:	4680      	mov	r8, r0
3418a364:	1c7b      	adds	r3, r7, #1
3418a366:	9302      	str	r3, [sp, #8]
3418a368:	eb07 030b 	add.w	r3, r7, fp
3418a36c:	930a      	str	r3, [sp, #40]	@ 0x28
3418a36e:	9b08      	ldr	r3, [sp, #32]
3418a370:	f003 0301 	and.w	r3, r3, #1
3418a374:	9307      	str	r3, [sp, #28]
3418a376:	9b02      	ldr	r3, [sp, #8]
3418a378:	4631      	mov	r1, r6
3418a37a:	9801      	ldr	r0, [sp, #4]
3418a37c:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418a380:	f7ff fb10 	bl	341899a4 <quorem>
3418a384:	4621      	mov	r1, r4
3418a386:	9004      	str	r0, [sp, #16]
3418a388:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418a38c:	9801      	ldr	r0, [sp, #4]
3418a38e:	f000 fc5d 	bl	3418ac4c <__mcmp>
3418a392:	4642      	mov	r2, r8
3418a394:	9006      	str	r0, [sp, #24]
3418a396:	4631      	mov	r1, r6
3418a398:	4648      	mov	r0, r9
3418a39a:	f000 fc73 	bl	3418ac84 <__mdiff>
3418a39e:	68c2      	ldr	r2, [r0, #12]
3418a3a0:	4605      	mov	r5, r0
3418a3a2:	b9fa      	cbnz	r2, 3418a3e4 <_dtoa_r+0x924>
3418a3a4:	4601      	mov	r1, r0
3418a3a6:	9801      	ldr	r0, [sp, #4]
3418a3a8:	f000 fc50 	bl	3418ac4c <__mcmp>
3418a3ac:	4602      	mov	r2, r0
3418a3ae:	4629      	mov	r1, r5
3418a3b0:	4648      	mov	r0, r9
3418a3b2:	9208      	str	r2, [sp, #32]
3418a3b4:	f000 fa0c 	bl	3418a7d0 <_Bfree>
3418a3b8:	9b05      	ldr	r3, [sp, #20]
3418a3ba:	9a08      	ldr	r2, [sp, #32]
3418a3bc:	9d02      	ldr	r5, [sp, #8]
3418a3be:	ea42 0103 	orr.w	r1, r2, r3
3418a3c2:	9b07      	ldr	r3, [sp, #28]
3418a3c4:	4319      	orrs	r1, r3
3418a3c6:	d10f      	bne.n	3418a3e8 <_dtoa_r+0x928>
3418a3c8:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a3cc:	d028      	beq.n	3418a420 <_dtoa_r+0x960>
3418a3ce:	9b06      	ldr	r3, [sp, #24]
3418a3d0:	2b00      	cmp	r3, #0
3418a3d2:	dd02      	ble.n	3418a3da <_dtoa_r+0x91a>
3418a3d4:	9b04      	ldr	r3, [sp, #16]
3418a3d6:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418a3da:	f88b a000 	strb.w	sl, [fp]
3418a3de:	e562      	b.n	34189ea6 <_dtoa_r+0x3e6>
3418a3e0:	46a0      	mov	r8, r4
3418a3e2:	e7bf      	b.n	3418a364 <_dtoa_r+0x8a4>
3418a3e4:	2201      	movs	r2, #1
3418a3e6:	e7e2      	b.n	3418a3ae <_dtoa_r+0x8ee>
3418a3e8:	9b06      	ldr	r3, [sp, #24]
3418a3ea:	2b00      	cmp	r3, #0
3418a3ec:	db04      	blt.n	3418a3f8 <_dtoa_r+0x938>
3418a3ee:	9905      	ldr	r1, [sp, #20]
3418a3f0:	430b      	orrs	r3, r1
3418a3f2:	9907      	ldr	r1, [sp, #28]
3418a3f4:	430b      	orrs	r3, r1
3418a3f6:	d120      	bne.n	3418a43a <_dtoa_r+0x97a>
3418a3f8:	2a00      	cmp	r2, #0
3418a3fa:	ddee      	ble.n	3418a3da <_dtoa_r+0x91a>
3418a3fc:	2201      	movs	r2, #1
3418a3fe:	9901      	ldr	r1, [sp, #4]
3418a400:	4648      	mov	r0, r9
3418a402:	f000 fbb7 	bl	3418ab74 <__lshift>
3418a406:	4631      	mov	r1, r6
3418a408:	9001      	str	r0, [sp, #4]
3418a40a:	f000 fc1f 	bl	3418ac4c <__mcmp>
3418a40e:	2800      	cmp	r0, #0
3418a410:	dc03      	bgt.n	3418a41a <_dtoa_r+0x95a>
3418a412:	d1e2      	bne.n	3418a3da <_dtoa_r+0x91a>
3418a414:	f01a 0f01 	tst.w	sl, #1
3418a418:	d0df      	beq.n	3418a3da <_dtoa_r+0x91a>
3418a41a:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a41e:	d1d9      	bne.n	3418a3d4 <_dtoa_r+0x914>
3418a420:	2339      	movs	r3, #57	@ 0x39
3418a422:	f88b 3000 	strb.w	r3, [fp]
3418a426:	462b      	mov	r3, r5
3418a428:	461d      	mov	r5, r3
3418a42a:	3b01      	subs	r3, #1
3418a42c:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418a430:	2a39      	cmp	r2, #57	@ 0x39
3418a432:	d056      	beq.n	3418a4e2 <_dtoa_r+0xa22>
3418a434:	3201      	adds	r2, #1
3418a436:	701a      	strb	r2, [r3, #0]
3418a438:	e535      	b.n	34189ea6 <_dtoa_r+0x3e6>
3418a43a:	2a00      	cmp	r2, #0
3418a43c:	dd07      	ble.n	3418a44e <_dtoa_r+0x98e>
3418a43e:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418a442:	d0ed      	beq.n	3418a420 <_dtoa_r+0x960>
3418a444:	f10a 0301 	add.w	r3, sl, #1
3418a448:	f88b 3000 	strb.w	r3, [fp]
3418a44c:	e52b      	b.n	34189ea6 <_dtoa_r+0x3e6>
3418a44e:	9b02      	ldr	r3, [sp, #8]
3418a450:	9a02      	ldr	r2, [sp, #8]
3418a452:	f803 ac01 	strb.w	sl, [r3, #-1]
3418a456:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a458:	4293      	cmp	r3, r2
3418a45a:	d02c      	beq.n	3418a4b6 <_dtoa_r+0x9f6>
3418a45c:	2300      	movs	r3, #0
3418a45e:	220a      	movs	r2, #10
3418a460:	9901      	ldr	r1, [sp, #4]
3418a462:	4648      	mov	r0, r9
3418a464:	f000 f9d6 	bl	3418a814 <__multadd>
3418a468:	4544      	cmp	r4, r8
3418a46a:	9001      	str	r0, [sp, #4]
3418a46c:	f04f 0300 	mov.w	r3, #0
3418a470:	f04f 020a 	mov.w	r2, #10
3418a474:	4621      	mov	r1, r4
3418a476:	4648      	mov	r0, r9
3418a478:	d107      	bne.n	3418a48a <_dtoa_r+0x9ca>
3418a47a:	f000 f9cb 	bl	3418a814 <__multadd>
3418a47e:	4604      	mov	r4, r0
3418a480:	4680      	mov	r8, r0
3418a482:	9b02      	ldr	r3, [sp, #8]
3418a484:	3301      	adds	r3, #1
3418a486:	9302      	str	r3, [sp, #8]
3418a488:	e775      	b.n	3418a376 <_dtoa_r+0x8b6>
3418a48a:	f000 f9c3 	bl	3418a814 <__multadd>
3418a48e:	4641      	mov	r1, r8
3418a490:	4604      	mov	r4, r0
3418a492:	2300      	movs	r3, #0
3418a494:	220a      	movs	r2, #10
3418a496:	4648      	mov	r0, r9
3418a498:	f000 f9bc 	bl	3418a814 <__multadd>
3418a49c:	4680      	mov	r8, r0
3418a49e:	e7f0      	b.n	3418a482 <_dtoa_r+0x9c2>
3418a4a0:	f1bb 0f00 	cmp.w	fp, #0
3418a4a4:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418a4a8:	f107 0201 	add.w	r2, r7, #1
3418a4ac:	46a0      	mov	r8, r4
3418a4ae:	bfd8      	it	le
3418a4b0:	2500      	movle	r5, #0
3418a4b2:	2400      	movs	r4, #0
3418a4b4:	4415      	add	r5, r2
3418a4b6:	2201      	movs	r2, #1
3418a4b8:	9901      	ldr	r1, [sp, #4]
3418a4ba:	4648      	mov	r0, r9
3418a4bc:	f000 fb5a 	bl	3418ab74 <__lshift>
3418a4c0:	4631      	mov	r1, r6
3418a4c2:	9001      	str	r0, [sp, #4]
3418a4c4:	f000 fbc2 	bl	3418ac4c <__mcmp>
3418a4c8:	2800      	cmp	r0, #0
3418a4ca:	dcac      	bgt.n	3418a426 <_dtoa_r+0x966>
3418a4cc:	d102      	bne.n	3418a4d4 <_dtoa_r+0xa14>
3418a4ce:	f01a 0f01 	tst.w	sl, #1
3418a4d2:	d1a8      	bne.n	3418a426 <_dtoa_r+0x966>
3418a4d4:	462b      	mov	r3, r5
3418a4d6:	461d      	mov	r5, r3
3418a4d8:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418a4dc:	2a30      	cmp	r2, #48	@ 0x30
3418a4de:	d0fa      	beq.n	3418a4d6 <_dtoa_r+0xa16>
3418a4e0:	e4e1      	b.n	34189ea6 <_dtoa_r+0x3e6>
3418a4e2:	429f      	cmp	r7, r3
3418a4e4:	d1a0      	bne.n	3418a428 <_dtoa_r+0x968>
3418a4e6:	9b03      	ldr	r3, [sp, #12]
3418a4e8:	3301      	adds	r3, #1
3418a4ea:	9303      	str	r3, [sp, #12]
3418a4ec:	2331      	movs	r3, #49	@ 0x31
3418a4ee:	703b      	strb	r3, [r7, #0]
3418a4f0:	e4d9      	b.n	34189ea6 <_dtoa_r+0x3e6>
3418a4f2:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a4f4:	4f16      	ldr	r7, [pc, #88]	@ (3418a550 <_dtoa_r+0xa90>)
3418a4f6:	b11b      	cbz	r3, 3418a500 <_dtoa_r+0xa40>
3418a4f8:	f107 0308 	add.w	r3, r7, #8
3418a4fc:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418a4fe:	6013      	str	r3, [r2, #0]
3418a500:	4638      	mov	r0, r7
3418a502:	b011      	add	sp, #68	@ 0x44
3418a504:	ecbd 8b02 	vpop	{d8}
3418a508:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418a50c:	9b05      	ldr	r3, [sp, #20]
3418a50e:	2b01      	cmp	r3, #1
3418a510:	f77f ae29 	ble.w	3418a166 <_dtoa_r+0x6a6>
3418a514:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418a516:	930b      	str	r3, [sp, #44]	@ 0x2c
3418a518:	2001      	movs	r0, #1
3418a51a:	e649      	b.n	3418a1b0 <_dtoa_r+0x6f0>
3418a51c:	f1bb 0f00 	cmp.w	fp, #0
3418a520:	f77f aed5 	ble.w	3418a2ce <_dtoa_r+0x80e>
3418a524:	463d      	mov	r5, r7
3418a526:	4631      	mov	r1, r6
3418a528:	9801      	ldr	r0, [sp, #4]
3418a52a:	f7ff fa3b 	bl	341899a4 <quorem>
3418a52e:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418a532:	f805 ab01 	strb.w	sl, [r5], #1
3418a536:	1bea      	subs	r2, r5, r7
3418a538:	4593      	cmp	fp, r2
3418a53a:	ddb1      	ble.n	3418a4a0 <_dtoa_r+0x9e0>
3418a53c:	2300      	movs	r3, #0
3418a53e:	220a      	movs	r2, #10
3418a540:	9901      	ldr	r1, [sp, #4]
3418a542:	4648      	mov	r0, r9
3418a544:	f000 f966 	bl	3418a814 <__multadd>
3418a548:	9001      	str	r0, [sp, #4]
3418a54a:	e7ec      	b.n	3418a526 <_dtoa_r+0xa66>
3418a54c:	3418b76a 	.word	0x3418b76a
3418a550:	3418b6ee 	.word	0x3418b6ee

3418a554 <_free_r>:
3418a554:	b538      	push	{r3, r4, r5, lr}
3418a556:	4605      	mov	r5, r0
3418a558:	2900      	cmp	r1, #0
3418a55a:	d041      	beq.n	3418a5e0 <_free_r+0x8c>
3418a55c:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418a560:	1f0c      	subs	r4, r1, #4
3418a562:	2b00      	cmp	r3, #0
3418a564:	bfb8      	it	lt
3418a566:	18e4      	addlt	r4, r4, r3
3418a568:	f000 f8e8 	bl	3418a73c <__malloc_lock>
3418a56c:	4a1d      	ldr	r2, [pc, #116]	@ (3418a5e4 <_free_r+0x90>)
3418a56e:	6813      	ldr	r3, [r2, #0]
3418a570:	b933      	cbnz	r3, 3418a580 <_free_r+0x2c>
3418a572:	6063      	str	r3, [r4, #4]
3418a574:	6014      	str	r4, [r2, #0]
3418a576:	4628      	mov	r0, r5
3418a578:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418a57c:	f000 b8e4 	b.w	3418a748 <__malloc_unlock>
3418a580:	42a3      	cmp	r3, r4
3418a582:	d908      	bls.n	3418a596 <_free_r+0x42>
3418a584:	6820      	ldr	r0, [r4, #0]
3418a586:	1821      	adds	r1, r4, r0
3418a588:	428b      	cmp	r3, r1
3418a58a:	bf01      	itttt	eq
3418a58c:	6819      	ldreq	r1, [r3, #0]
3418a58e:	685b      	ldreq	r3, [r3, #4]
3418a590:	1809      	addeq	r1, r1, r0
3418a592:	6021      	streq	r1, [r4, #0]
3418a594:	e7ed      	b.n	3418a572 <_free_r+0x1e>
3418a596:	461a      	mov	r2, r3
3418a598:	685b      	ldr	r3, [r3, #4]
3418a59a:	b10b      	cbz	r3, 3418a5a0 <_free_r+0x4c>
3418a59c:	42a3      	cmp	r3, r4
3418a59e:	d9fa      	bls.n	3418a596 <_free_r+0x42>
3418a5a0:	6811      	ldr	r1, [r2, #0]
3418a5a2:	1850      	adds	r0, r2, r1
3418a5a4:	42a0      	cmp	r0, r4
3418a5a6:	d10b      	bne.n	3418a5c0 <_free_r+0x6c>
3418a5a8:	6820      	ldr	r0, [r4, #0]
3418a5aa:	4401      	add	r1, r0
3418a5ac:	1850      	adds	r0, r2, r1
3418a5ae:	6011      	str	r1, [r2, #0]
3418a5b0:	4283      	cmp	r3, r0
3418a5b2:	d1e0      	bne.n	3418a576 <_free_r+0x22>
3418a5b4:	6818      	ldr	r0, [r3, #0]
3418a5b6:	685b      	ldr	r3, [r3, #4]
3418a5b8:	4408      	add	r0, r1
3418a5ba:	6053      	str	r3, [r2, #4]
3418a5bc:	6010      	str	r0, [r2, #0]
3418a5be:	e7da      	b.n	3418a576 <_free_r+0x22>
3418a5c0:	d902      	bls.n	3418a5c8 <_free_r+0x74>
3418a5c2:	230c      	movs	r3, #12
3418a5c4:	602b      	str	r3, [r5, #0]
3418a5c6:	e7d6      	b.n	3418a576 <_free_r+0x22>
3418a5c8:	6820      	ldr	r0, [r4, #0]
3418a5ca:	1821      	adds	r1, r4, r0
3418a5cc:	428b      	cmp	r3, r1
3418a5ce:	bf02      	ittt	eq
3418a5d0:	6819      	ldreq	r1, [r3, #0]
3418a5d2:	685b      	ldreq	r3, [r3, #4]
3418a5d4:	1809      	addeq	r1, r1, r0
3418a5d6:	6063      	str	r3, [r4, #4]
3418a5d8:	bf08      	it	eq
3418a5da:	6021      	streq	r1, [r4, #0]
3418a5dc:	6054      	str	r4, [r2, #4]
3418a5de:	e7ca      	b.n	3418a576 <_free_r+0x22>
3418a5e0:	bd38      	pop	{r3, r4, r5, pc}
3418a5e2:	bf00      	nop
3418a5e4:	341cc55c 	.word	0x341cc55c

3418a5e8 <malloc>:
3418a5e8:	4b02      	ldr	r3, [pc, #8]	@ (3418a5f4 <malloc+0xc>)
3418a5ea:	4601      	mov	r1, r0
3418a5ec:	6818      	ldr	r0, [r3, #0]
3418a5ee:	f000 b825 	b.w	3418a63c <_malloc_r>
3418a5f2:	bf00      	nop
3418a5f4:	341c7f64 	.word	0x341c7f64

3418a5f8 <sbrk_aligned>:
3418a5f8:	b570      	push	{r4, r5, r6, lr}
3418a5fa:	4e0f      	ldr	r6, [pc, #60]	@ (3418a638 <sbrk_aligned+0x40>)
3418a5fc:	460c      	mov	r4, r1
3418a5fe:	4605      	mov	r5, r0
3418a600:	6831      	ldr	r1, [r6, #0]
3418a602:	b911      	cbnz	r1, 3418a60a <sbrk_aligned+0x12>
3418a604:	f000 fe98 	bl	3418b338 <_sbrk_r>
3418a608:	6030      	str	r0, [r6, #0]
3418a60a:	4621      	mov	r1, r4
3418a60c:	4628      	mov	r0, r5
3418a60e:	f000 fe93 	bl	3418b338 <_sbrk_r>
3418a612:	1c43      	adds	r3, r0, #1
3418a614:	d103      	bne.n	3418a61e <sbrk_aligned+0x26>
3418a616:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418a61a:	4620      	mov	r0, r4
3418a61c:	bd70      	pop	{r4, r5, r6, pc}
3418a61e:	1cc4      	adds	r4, r0, #3
3418a620:	f024 0403 	bic.w	r4, r4, #3
3418a624:	42a0      	cmp	r0, r4
3418a626:	d0f8      	beq.n	3418a61a <sbrk_aligned+0x22>
3418a628:	1a21      	subs	r1, r4, r0
3418a62a:	4628      	mov	r0, r5
3418a62c:	f000 fe84 	bl	3418b338 <_sbrk_r>
3418a630:	3001      	adds	r0, #1
3418a632:	d1f2      	bne.n	3418a61a <sbrk_aligned+0x22>
3418a634:	e7ef      	b.n	3418a616 <sbrk_aligned+0x1e>
3418a636:	bf00      	nop
3418a638:	341cc558 	.word	0x341cc558

3418a63c <_malloc_r>:
3418a63c:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418a640:	1ccd      	adds	r5, r1, #3
3418a642:	4606      	mov	r6, r0
3418a644:	f025 0503 	bic.w	r5, r5, #3
3418a648:	3508      	adds	r5, #8
3418a64a:	2d0c      	cmp	r5, #12
3418a64c:	bf38      	it	cc
3418a64e:	250c      	movcc	r5, #12
3418a650:	2d00      	cmp	r5, #0
3418a652:	db01      	blt.n	3418a658 <_malloc_r+0x1c>
3418a654:	42a9      	cmp	r1, r5
3418a656:	d904      	bls.n	3418a662 <_malloc_r+0x26>
3418a658:	230c      	movs	r3, #12
3418a65a:	6033      	str	r3, [r6, #0]
3418a65c:	2000      	movs	r0, #0
3418a65e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418a662:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418a738 <_malloc_r+0xfc>
3418a666:	f000 f869 	bl	3418a73c <__malloc_lock>
3418a66a:	f8d8 3000 	ldr.w	r3, [r8]
3418a66e:	461c      	mov	r4, r3
3418a670:	bb44      	cbnz	r4, 3418a6c4 <_malloc_r+0x88>
3418a672:	4629      	mov	r1, r5
3418a674:	4630      	mov	r0, r6
3418a676:	f7ff ffbf 	bl	3418a5f8 <sbrk_aligned>
3418a67a:	1c43      	adds	r3, r0, #1
3418a67c:	4604      	mov	r4, r0
3418a67e:	d158      	bne.n	3418a732 <_malloc_r+0xf6>
3418a680:	f8d8 4000 	ldr.w	r4, [r8]
3418a684:	4627      	mov	r7, r4
3418a686:	2f00      	cmp	r7, #0
3418a688:	d143      	bne.n	3418a712 <_malloc_r+0xd6>
3418a68a:	2c00      	cmp	r4, #0
3418a68c:	d04b      	beq.n	3418a726 <_malloc_r+0xea>
3418a68e:	6823      	ldr	r3, [r4, #0]
3418a690:	4639      	mov	r1, r7
3418a692:	4630      	mov	r0, r6
3418a694:	eb04 0903 	add.w	r9, r4, r3
3418a698:	f000 fe4e 	bl	3418b338 <_sbrk_r>
3418a69c:	4581      	cmp	r9, r0
3418a69e:	d142      	bne.n	3418a726 <_malloc_r+0xea>
3418a6a0:	6821      	ldr	r1, [r4, #0]
3418a6a2:	4630      	mov	r0, r6
3418a6a4:	1a6d      	subs	r5, r5, r1
3418a6a6:	4629      	mov	r1, r5
3418a6a8:	f7ff ffa6 	bl	3418a5f8 <sbrk_aligned>
3418a6ac:	3001      	adds	r0, #1
3418a6ae:	d03a      	beq.n	3418a726 <_malloc_r+0xea>
3418a6b0:	6823      	ldr	r3, [r4, #0]
3418a6b2:	442b      	add	r3, r5
3418a6b4:	6023      	str	r3, [r4, #0]
3418a6b6:	f8d8 3000 	ldr.w	r3, [r8]
3418a6ba:	685a      	ldr	r2, [r3, #4]
3418a6bc:	bb62      	cbnz	r2, 3418a718 <_malloc_r+0xdc>
3418a6be:	f8c8 7000 	str.w	r7, [r8]
3418a6c2:	e00f      	b.n	3418a6e4 <_malloc_r+0xa8>
3418a6c4:	6822      	ldr	r2, [r4, #0]
3418a6c6:	1b52      	subs	r2, r2, r5
3418a6c8:	d420      	bmi.n	3418a70c <_malloc_r+0xd0>
3418a6ca:	2a0b      	cmp	r2, #11
3418a6cc:	d917      	bls.n	3418a6fe <_malloc_r+0xc2>
3418a6ce:	1961      	adds	r1, r4, r5
3418a6d0:	42a3      	cmp	r3, r4
3418a6d2:	6025      	str	r5, [r4, #0]
3418a6d4:	bf18      	it	ne
3418a6d6:	6059      	strne	r1, [r3, #4]
3418a6d8:	6863      	ldr	r3, [r4, #4]
3418a6da:	bf08      	it	eq
3418a6dc:	f8c8 1000 	streq.w	r1, [r8]
3418a6e0:	5162      	str	r2, [r4, r5]
3418a6e2:	604b      	str	r3, [r1, #4]
3418a6e4:	4630      	mov	r0, r6
3418a6e6:	f000 f82f 	bl	3418a748 <__malloc_unlock>
3418a6ea:	f104 000b 	add.w	r0, r4, #11
3418a6ee:	1d23      	adds	r3, r4, #4
3418a6f0:	f020 0007 	bic.w	r0, r0, #7
3418a6f4:	1ac2      	subs	r2, r0, r3
3418a6f6:	bf1c      	itt	ne
3418a6f8:	1a1b      	subne	r3, r3, r0
3418a6fa:	50a3      	strne	r3, [r4, r2]
3418a6fc:	e7af      	b.n	3418a65e <_malloc_r+0x22>
3418a6fe:	6862      	ldr	r2, [r4, #4]
3418a700:	42a3      	cmp	r3, r4
3418a702:	bf0c      	ite	eq
3418a704:	f8c8 2000 	streq.w	r2, [r8]
3418a708:	605a      	strne	r2, [r3, #4]
3418a70a:	e7eb      	b.n	3418a6e4 <_malloc_r+0xa8>
3418a70c:	4623      	mov	r3, r4
3418a70e:	6864      	ldr	r4, [r4, #4]
3418a710:	e7ae      	b.n	3418a670 <_malloc_r+0x34>
3418a712:	463c      	mov	r4, r7
3418a714:	687f      	ldr	r7, [r7, #4]
3418a716:	e7b6      	b.n	3418a686 <_malloc_r+0x4a>
3418a718:	461a      	mov	r2, r3
3418a71a:	685b      	ldr	r3, [r3, #4]
3418a71c:	42a3      	cmp	r3, r4
3418a71e:	d1fb      	bne.n	3418a718 <_malloc_r+0xdc>
3418a720:	2300      	movs	r3, #0
3418a722:	6053      	str	r3, [r2, #4]
3418a724:	e7de      	b.n	3418a6e4 <_malloc_r+0xa8>
3418a726:	230c      	movs	r3, #12
3418a728:	4630      	mov	r0, r6
3418a72a:	6033      	str	r3, [r6, #0]
3418a72c:	f000 f80c 	bl	3418a748 <__malloc_unlock>
3418a730:	e794      	b.n	3418a65c <_malloc_r+0x20>
3418a732:	6005      	str	r5, [r0, #0]
3418a734:	e7d6      	b.n	3418a6e4 <_malloc_r+0xa8>
3418a736:	bf00      	nop
3418a738:	341cc55c 	.word	0x341cc55c

3418a73c <__malloc_lock>:
3418a73c:	4801      	ldr	r0, [pc, #4]	@ (3418a744 <__malloc_lock+0x8>)
3418a73e:	f7ff b914 	b.w	3418996a <__retarget_lock_acquire_recursive>
3418a742:	bf00      	nop
3418a744:	341cc554 	.word	0x341cc554

3418a748 <__malloc_unlock>:
3418a748:	4801      	ldr	r0, [pc, #4]	@ (3418a750 <__malloc_unlock+0x8>)
3418a74a:	f7ff b90f 	b.w	3418996c <__retarget_lock_release_recursive>
3418a74e:	bf00      	nop
3418a750:	341cc554 	.word	0x341cc554

3418a754 <_Balloc>:
3418a754:	b570      	push	{r4, r5, r6, lr}
3418a756:	69c4      	ldr	r4, [r0, #28]
3418a758:	4605      	mov	r5, r0
3418a75a:	460e      	mov	r6, r1
3418a75c:	b984      	cbnz	r4, 3418a780 <_Balloc+0x2c>
3418a75e:	2010      	movs	r0, #16
3418a760:	f7ff ff42 	bl	3418a5e8 <malloc>
3418a764:	4604      	mov	r4, r0
3418a766:	61e8      	str	r0, [r5, #28]
3418a768:	b928      	cbnz	r0, 3418a776 <_Balloc+0x22>
3418a76a:	4602      	mov	r2, r0
3418a76c:	4b16      	ldr	r3, [pc, #88]	@ (3418a7c8 <_Balloc+0x74>)
3418a76e:	216b      	movs	r1, #107	@ 0x6b
3418a770:	4816      	ldr	r0, [pc, #88]	@ (3418a7cc <_Balloc+0x78>)
3418a772:	f000 fdf1 	bl	3418b358 <__assert_func>
3418a776:	2300      	movs	r3, #0
3418a778:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418a77c:	6003      	str	r3, [r0, #0]
3418a77e:	60c3      	str	r3, [r0, #12]
3418a780:	68e3      	ldr	r3, [r4, #12]
3418a782:	b953      	cbnz	r3, 3418a79a <_Balloc+0x46>
3418a784:	2221      	movs	r2, #33	@ 0x21
3418a786:	2104      	movs	r1, #4
3418a788:	4628      	mov	r0, r5
3418a78a:	f000 fe03 	bl	3418b394 <_calloc_r>
3418a78e:	69eb      	ldr	r3, [r5, #28]
3418a790:	60e0      	str	r0, [r4, #12]
3418a792:	68db      	ldr	r3, [r3, #12]
3418a794:	b90b      	cbnz	r3, 3418a79a <_Balloc+0x46>
3418a796:	2000      	movs	r0, #0
3418a798:	bd70      	pop	{r4, r5, r6, pc}
3418a79a:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418a79e:	b130      	cbz	r0, 3418a7ae <_Balloc+0x5a>
3418a7a0:	6802      	ldr	r2, [r0, #0]
3418a7a2:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418a7a6:	2300      	movs	r3, #0
3418a7a8:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418a7ac:	e7f4      	b.n	3418a798 <_Balloc+0x44>
3418a7ae:	2101      	movs	r1, #1
3418a7b0:	4628      	mov	r0, r5
3418a7b2:	fa01 f406 	lsl.w	r4, r1, r6
3418a7b6:	1d62      	adds	r2, r4, #5
3418a7b8:	0092      	lsls	r2, r2, #2
3418a7ba:	f000 fdeb 	bl	3418b394 <_calloc_r>
3418a7be:	2800      	cmp	r0, #0
3418a7c0:	d0e9      	beq.n	3418a796 <_Balloc+0x42>
3418a7c2:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418a7c6:	e7ee      	b.n	3418a7a6 <_Balloc+0x52>
3418a7c8:	3418b6fb 	.word	0x3418b6fb
3418a7cc:	3418b77b 	.word	0x3418b77b

3418a7d0 <_Bfree>:
3418a7d0:	b570      	push	{r4, r5, r6, lr}
3418a7d2:	69c6      	ldr	r6, [r0, #28]
3418a7d4:	4605      	mov	r5, r0
3418a7d6:	460c      	mov	r4, r1
3418a7d8:	b976      	cbnz	r6, 3418a7f8 <_Bfree+0x28>
3418a7da:	2010      	movs	r0, #16
3418a7dc:	f7ff ff04 	bl	3418a5e8 <malloc>
3418a7e0:	4602      	mov	r2, r0
3418a7e2:	61e8      	str	r0, [r5, #28]
3418a7e4:	b920      	cbnz	r0, 3418a7f0 <_Bfree+0x20>
3418a7e6:	4b09      	ldr	r3, [pc, #36]	@ (3418a80c <_Bfree+0x3c>)
3418a7e8:	218f      	movs	r1, #143	@ 0x8f
3418a7ea:	4809      	ldr	r0, [pc, #36]	@ (3418a810 <_Bfree+0x40>)
3418a7ec:	f000 fdb4 	bl	3418b358 <__assert_func>
3418a7f0:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418a7f4:	6006      	str	r6, [r0, #0]
3418a7f6:	60c6      	str	r6, [r0, #12]
3418a7f8:	b13c      	cbz	r4, 3418a80a <_Bfree+0x3a>
3418a7fa:	69eb      	ldr	r3, [r5, #28]
3418a7fc:	6862      	ldr	r2, [r4, #4]
3418a7fe:	68db      	ldr	r3, [r3, #12]
3418a800:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418a804:	6021      	str	r1, [r4, #0]
3418a806:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418a80a:	bd70      	pop	{r4, r5, r6, pc}
3418a80c:	3418b6fb 	.word	0x3418b6fb
3418a810:	3418b77b 	.word	0x3418b77b

3418a814 <__multadd>:
3418a814:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418a818:	f101 0c14 	add.w	ip, r1, #20
3418a81c:	4607      	mov	r7, r0
3418a81e:	460c      	mov	r4, r1
3418a820:	461e      	mov	r6, r3
3418a822:	690d      	ldr	r5, [r1, #16]
3418a824:	2000      	movs	r0, #0
3418a826:	f8dc 3000 	ldr.w	r3, [ip]
3418a82a:	3001      	adds	r0, #1
3418a82c:	b299      	uxth	r1, r3
3418a82e:	4285      	cmp	r5, r0
3418a830:	fb02 6101 	mla	r1, r2, r1, r6
3418a834:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418a838:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418a83c:	b289      	uxth	r1, r1
3418a83e:	fb02 3306 	mla	r3, r2, r6, r3
3418a842:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418a846:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418a84a:	f84c 1b04 	str.w	r1, [ip], #4
3418a84e:	dcea      	bgt.n	3418a826 <__multadd+0x12>
3418a850:	b30e      	cbz	r6, 3418a896 <__multadd+0x82>
3418a852:	68a3      	ldr	r3, [r4, #8]
3418a854:	42ab      	cmp	r3, r5
3418a856:	dc19      	bgt.n	3418a88c <__multadd+0x78>
3418a858:	6861      	ldr	r1, [r4, #4]
3418a85a:	4638      	mov	r0, r7
3418a85c:	3101      	adds	r1, #1
3418a85e:	f7ff ff79 	bl	3418a754 <_Balloc>
3418a862:	4680      	mov	r8, r0
3418a864:	b928      	cbnz	r0, 3418a872 <__multadd+0x5e>
3418a866:	4602      	mov	r2, r0
3418a868:	4b0c      	ldr	r3, [pc, #48]	@ (3418a89c <__multadd+0x88>)
3418a86a:	21ba      	movs	r1, #186	@ 0xba
3418a86c:	480c      	ldr	r0, [pc, #48]	@ (3418a8a0 <__multadd+0x8c>)
3418a86e:	f000 fd73 	bl	3418b358 <__assert_func>
3418a872:	6922      	ldr	r2, [r4, #16]
3418a874:	f104 010c 	add.w	r1, r4, #12
3418a878:	300c      	adds	r0, #12
3418a87a:	3202      	adds	r2, #2
3418a87c:	0092      	lsls	r2, r2, #2
3418a87e:	f7ff f884 	bl	3418998a <memcpy>
3418a882:	4621      	mov	r1, r4
3418a884:	4644      	mov	r4, r8
3418a886:	4638      	mov	r0, r7
3418a888:	f7ff ffa2 	bl	3418a7d0 <_Bfree>
3418a88c:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418a890:	3501      	adds	r5, #1
3418a892:	615e      	str	r6, [r3, #20]
3418a894:	6125      	str	r5, [r4, #16]
3418a896:	4620      	mov	r0, r4
3418a898:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418a89c:	3418b76a 	.word	0x3418b76a
3418a8a0:	3418b77b 	.word	0x3418b77b

3418a8a4 <__hi0bits>:
3418a8a4:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418a8a8:	4603      	mov	r3, r0
3418a8aa:	bf36      	itet	cc
3418a8ac:	0403      	lslcc	r3, r0, #16
3418a8ae:	2000      	movcs	r0, #0
3418a8b0:	2010      	movcc	r0, #16
3418a8b2:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418a8b6:	bf3c      	itt	cc
3418a8b8:	021b      	lslcc	r3, r3, #8
3418a8ba:	3008      	addcc	r0, #8
3418a8bc:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418a8c0:	bf3c      	itt	cc
3418a8c2:	011b      	lslcc	r3, r3, #4
3418a8c4:	3004      	addcc	r0, #4
3418a8c6:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418a8ca:	bf3c      	itt	cc
3418a8cc:	009b      	lslcc	r3, r3, #2
3418a8ce:	3002      	addcc	r0, #2
3418a8d0:	2b00      	cmp	r3, #0
3418a8d2:	db05      	blt.n	3418a8e0 <__hi0bits+0x3c>
3418a8d4:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418a8d8:	f100 0001 	add.w	r0, r0, #1
3418a8dc:	bf08      	it	eq
3418a8de:	2020      	moveq	r0, #32
3418a8e0:	4770      	bx	lr

3418a8e2 <__lo0bits>:
3418a8e2:	6803      	ldr	r3, [r0, #0]
3418a8e4:	4602      	mov	r2, r0
3418a8e6:	f013 0007 	ands.w	r0, r3, #7
3418a8ea:	d00b      	beq.n	3418a904 <__lo0bits+0x22>
3418a8ec:	07d9      	lsls	r1, r3, #31
3418a8ee:	d421      	bmi.n	3418a934 <__lo0bits+0x52>
3418a8f0:	0798      	lsls	r0, r3, #30
3418a8f2:	bf47      	ittee	mi
3418a8f4:	085b      	lsrmi	r3, r3, #1
3418a8f6:	2001      	movmi	r0, #1
3418a8f8:	089b      	lsrpl	r3, r3, #2
3418a8fa:	2002      	movpl	r0, #2
3418a8fc:	bf4c      	ite	mi
3418a8fe:	6013      	strmi	r3, [r2, #0]
3418a900:	6013      	strpl	r3, [r2, #0]
3418a902:	4770      	bx	lr
3418a904:	b299      	uxth	r1, r3
3418a906:	b909      	cbnz	r1, 3418a90c <__lo0bits+0x2a>
3418a908:	0c1b      	lsrs	r3, r3, #16
3418a90a:	2010      	movs	r0, #16
3418a90c:	b2d9      	uxtb	r1, r3
3418a90e:	b909      	cbnz	r1, 3418a914 <__lo0bits+0x32>
3418a910:	3008      	adds	r0, #8
3418a912:	0a1b      	lsrs	r3, r3, #8
3418a914:	0719      	lsls	r1, r3, #28
3418a916:	bf04      	itt	eq
3418a918:	091b      	lsreq	r3, r3, #4
3418a91a:	3004      	addeq	r0, #4
3418a91c:	0799      	lsls	r1, r3, #30
3418a91e:	bf04      	itt	eq
3418a920:	089b      	lsreq	r3, r3, #2
3418a922:	3002      	addeq	r0, #2
3418a924:	07d9      	lsls	r1, r3, #31
3418a926:	d403      	bmi.n	3418a930 <__lo0bits+0x4e>
3418a928:	085b      	lsrs	r3, r3, #1
3418a92a:	f100 0001 	add.w	r0, r0, #1
3418a92e:	d003      	beq.n	3418a938 <__lo0bits+0x56>
3418a930:	6013      	str	r3, [r2, #0]
3418a932:	4770      	bx	lr
3418a934:	2000      	movs	r0, #0
3418a936:	4770      	bx	lr
3418a938:	2020      	movs	r0, #32
3418a93a:	4770      	bx	lr

3418a93c <__i2b>:
3418a93c:	b510      	push	{r4, lr}
3418a93e:	460c      	mov	r4, r1
3418a940:	2101      	movs	r1, #1
3418a942:	f7ff ff07 	bl	3418a754 <_Balloc>
3418a946:	4602      	mov	r2, r0
3418a948:	b928      	cbnz	r0, 3418a956 <__i2b+0x1a>
3418a94a:	4b05      	ldr	r3, [pc, #20]	@ (3418a960 <__i2b+0x24>)
3418a94c:	f240 1145 	movw	r1, #325	@ 0x145
3418a950:	4804      	ldr	r0, [pc, #16]	@ (3418a964 <__i2b+0x28>)
3418a952:	f000 fd01 	bl	3418b358 <__assert_func>
3418a956:	2301      	movs	r3, #1
3418a958:	6144      	str	r4, [r0, #20]
3418a95a:	6103      	str	r3, [r0, #16]
3418a95c:	bd10      	pop	{r4, pc}
3418a95e:	bf00      	nop
3418a960:	3418b76a 	.word	0x3418b76a
3418a964:	3418b77b 	.word	0x3418b77b

3418a968 <__multiply>:
3418a968:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418a96c:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418a970:	b085      	sub	sp, #20
3418a972:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418a976:	4688      	mov	r8, r1
3418a978:	4614      	mov	r4, r2
3418a97a:	45d1      	cmp	r9, sl
3418a97c:	db04      	blt.n	3418a988 <__multiply+0x20>
3418a97e:	4653      	mov	r3, sl
3418a980:	460c      	mov	r4, r1
3418a982:	46ca      	mov	sl, r9
3418a984:	4690      	mov	r8, r2
3418a986:	4699      	mov	r9, r3
3418a988:	eb0a 0609 	add.w	r6, sl, r9
3418a98c:	68a3      	ldr	r3, [r4, #8]
3418a98e:	6861      	ldr	r1, [r4, #4]
3418a990:	42b3      	cmp	r3, r6
3418a992:	bfb8      	it	lt
3418a994:	3101      	addlt	r1, #1
3418a996:	f7ff fedd 	bl	3418a754 <_Balloc>
3418a99a:	b930      	cbnz	r0, 3418a9aa <__multiply+0x42>
3418a99c:	4602      	mov	r2, r0
3418a99e:	4b45      	ldr	r3, [pc, #276]	@ (3418aab4 <__multiply+0x14c>)
3418a9a0:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418a9a4:	4844      	ldr	r0, [pc, #272]	@ (3418aab8 <__multiply+0x150>)
3418a9a6:	f000 fcd7 	bl	3418b358 <__assert_func>
3418a9aa:	f100 0514 	add.w	r5, r0, #20
3418a9ae:	2200      	movs	r2, #0
3418a9b0:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418a9b4:	462b      	mov	r3, r5
3418a9b6:	42bb      	cmp	r3, r7
3418a9b8:	d31f      	bcc.n	3418a9fa <__multiply+0x92>
3418a9ba:	f104 0c14 	add.w	ip, r4, #20
3418a9be:	f108 0114 	add.w	r1, r8, #20
3418a9c2:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418a9c6:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418a9ca:	9202      	str	r2, [sp, #8]
3418a9cc:	1b1a      	subs	r2, r3, r4
3418a9ce:	3415      	adds	r4, #21
3418a9d0:	3a15      	subs	r2, #21
3418a9d2:	f022 0203 	bic.w	r2, r2, #3
3418a9d6:	429c      	cmp	r4, r3
3418a9d8:	bf88      	it	hi
3418a9da:	2200      	movhi	r2, #0
3418a9dc:	9201      	str	r2, [sp, #4]
3418a9de:	9a02      	ldr	r2, [sp, #8]
3418a9e0:	9103      	str	r1, [sp, #12]
3418a9e2:	428a      	cmp	r2, r1
3418a9e4:	d80c      	bhi.n	3418aa00 <__multiply+0x98>
3418a9e6:	2e00      	cmp	r6, #0
3418a9e8:	dd03      	ble.n	3418a9f2 <__multiply+0x8a>
3418a9ea:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418a9ee:	2b00      	cmp	r3, #0
3418a9f0:	d05d      	beq.n	3418aaae <__multiply+0x146>
3418a9f2:	6106      	str	r6, [r0, #16]
3418a9f4:	b005      	add	sp, #20
3418a9f6:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418a9fa:	f843 2b04 	str.w	r2, [r3], #4
3418a9fe:	e7da      	b.n	3418a9b6 <__multiply+0x4e>
3418aa00:	f8b1 a000 	ldrh.w	sl, [r1]
3418aa04:	f1ba 0f00 	cmp.w	sl, #0
3418aa08:	d024      	beq.n	3418aa54 <__multiply+0xec>
3418aa0a:	46e0      	mov	r8, ip
3418aa0c:	46a9      	mov	r9, r5
3418aa0e:	f04f 0e00 	mov.w	lr, #0
3418aa12:	f858 2b04 	ldr.w	r2, [r8], #4
3418aa16:	f8d9 4000 	ldr.w	r4, [r9]
3418aa1a:	fa1f fb82 	uxth.w	fp, r2
3418aa1e:	4543      	cmp	r3, r8
3418aa20:	b2a4      	uxth	r4, r4
3418aa22:	fb0a 440b 	mla	r4, sl, fp, r4
3418aa26:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418aa2a:	f8d9 2000 	ldr.w	r2, [r9]
3418aa2e:	4474      	add	r4, lr
3418aa30:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418aa34:	fb0a e20b 	mla	r2, sl, fp, lr
3418aa38:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418aa3c:	b2a4      	uxth	r4, r4
3418aa3e:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418aa42:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418aa46:	f849 4b04 	str.w	r4, [r9], #4
3418aa4a:	d8e2      	bhi.n	3418aa12 <__multiply+0xaa>
3418aa4c:	9a01      	ldr	r2, [sp, #4]
3418aa4e:	18aa      	adds	r2, r5, r2
3418aa50:	f8c2 e004 	str.w	lr, [r2, #4]
3418aa54:	9a03      	ldr	r2, [sp, #12]
3418aa56:	3104      	adds	r1, #4
3418aa58:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418aa5c:	f1b8 0f00 	cmp.w	r8, #0
3418aa60:	d023      	beq.n	3418aaaa <__multiply+0x142>
3418aa62:	682a      	ldr	r2, [r5, #0]
3418aa64:	46e6      	mov	lr, ip
3418aa66:	46aa      	mov	sl, r5
3418aa68:	f04f 0b00 	mov.w	fp, #0
3418aa6c:	4691      	mov	r9, r2
3418aa6e:	f8be 4000 	ldrh.w	r4, [lr]
3418aa72:	b292      	uxth	r2, r2
3418aa74:	fb08 b404 	mla	r4, r8, r4, fp
3418aa78:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418aa7c:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418aa80:	f84a 2b04 	str.w	r2, [sl], #4
3418aa84:	f85e 2b04 	ldr.w	r2, [lr], #4
3418aa88:	f8da 9000 	ldr.w	r9, [sl]
3418aa8c:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418aa90:	4573      	cmp	r3, lr
3418aa92:	fa1f f289 	uxth.w	r2, r9
3418aa96:	fb08 220b 	mla	r2, r8, fp, r2
3418aa9a:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418aa9e:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418aaa2:	d8e4      	bhi.n	3418aa6e <__multiply+0x106>
3418aaa4:	9c01      	ldr	r4, [sp, #4]
3418aaa6:	192c      	adds	r4, r5, r4
3418aaa8:	6062      	str	r2, [r4, #4]
3418aaaa:	3504      	adds	r5, #4
3418aaac:	e797      	b.n	3418a9de <__multiply+0x76>
3418aaae:	3e01      	subs	r6, #1
3418aab0:	e799      	b.n	3418a9e6 <__multiply+0x7e>
3418aab2:	bf00      	nop
3418aab4:	3418b76a 	.word	0x3418b76a
3418aab8:	3418b77b 	.word	0x3418b77b

3418aabc <__pow5mult>:
3418aabc:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418aac0:	4617      	mov	r7, r2
3418aac2:	f012 0203 	ands.w	r2, r2, #3
3418aac6:	4680      	mov	r8, r0
3418aac8:	460d      	mov	r5, r1
3418aaca:	d007      	beq.n	3418aadc <__pow5mult+0x20>
3418aacc:	3a01      	subs	r2, #1
3418aace:	4c26      	ldr	r4, [pc, #152]	@ (3418ab68 <__pow5mult+0xac>)
3418aad0:	2300      	movs	r3, #0
3418aad2:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418aad6:	f7ff fe9d 	bl	3418a814 <__multadd>
3418aada:	4605      	mov	r5, r0
3418aadc:	10bf      	asrs	r7, r7, #2
3418aade:	d03f      	beq.n	3418ab60 <__pow5mult+0xa4>
3418aae0:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418aae4:	b994      	cbnz	r4, 3418ab0c <__pow5mult+0x50>
3418aae6:	2010      	movs	r0, #16
3418aae8:	f7ff fd7e 	bl	3418a5e8 <malloc>
3418aaec:	4604      	mov	r4, r0
3418aaee:	f8c8 001c 	str.w	r0, [r8, #28]
3418aaf2:	b930      	cbnz	r0, 3418ab02 <__pow5mult+0x46>
3418aaf4:	4602      	mov	r2, r0
3418aaf6:	4b1d      	ldr	r3, [pc, #116]	@ (3418ab6c <__pow5mult+0xb0>)
3418aaf8:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418aafc:	481c      	ldr	r0, [pc, #112]	@ (3418ab70 <__pow5mult+0xb4>)
3418aafe:	f000 fc2b 	bl	3418b358 <__assert_func>
3418ab02:	2300      	movs	r3, #0
3418ab04:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418ab08:	6003      	str	r3, [r0, #0]
3418ab0a:	60c3      	str	r3, [r0, #12]
3418ab0c:	68a6      	ldr	r6, [r4, #8]
3418ab0e:	b946      	cbnz	r6, 3418ab22 <__pow5mult+0x66>
3418ab10:	f240 2171 	movw	r1, #625	@ 0x271
3418ab14:	4640      	mov	r0, r8
3418ab16:	f7ff ff11 	bl	3418a93c <__i2b>
3418ab1a:	2300      	movs	r3, #0
3418ab1c:	4606      	mov	r6, r0
3418ab1e:	60a0      	str	r0, [r4, #8]
3418ab20:	6003      	str	r3, [r0, #0]
3418ab22:	462c      	mov	r4, r5
3418ab24:	f04f 0900 	mov.w	r9, #0
3418ab28:	f007 0301 	and.w	r3, r7, #1
3418ab2c:	107f      	asrs	r7, r7, #1
3418ab2e:	b153      	cbz	r3, 3418ab46 <__pow5mult+0x8a>
3418ab30:	4629      	mov	r1, r5
3418ab32:	4632      	mov	r2, r6
3418ab34:	4640      	mov	r0, r8
3418ab36:	f7ff ff17 	bl	3418a968 <__multiply>
3418ab3a:	4621      	mov	r1, r4
3418ab3c:	4605      	mov	r5, r0
3418ab3e:	4640      	mov	r0, r8
3418ab40:	f7ff fe46 	bl	3418a7d0 <_Bfree>
3418ab44:	b167      	cbz	r7, 3418ab60 <__pow5mult+0xa4>
3418ab46:	6830      	ldr	r0, [r6, #0]
3418ab48:	b938      	cbnz	r0, 3418ab5a <__pow5mult+0x9e>
3418ab4a:	4632      	mov	r2, r6
3418ab4c:	4631      	mov	r1, r6
3418ab4e:	4640      	mov	r0, r8
3418ab50:	f7ff ff0a 	bl	3418a968 <__multiply>
3418ab54:	6030      	str	r0, [r6, #0]
3418ab56:	f8c0 9000 	str.w	r9, [r0]
3418ab5a:	4606      	mov	r6, r0
3418ab5c:	462c      	mov	r4, r5
3418ab5e:	e7e3      	b.n	3418ab28 <__pow5mult+0x6c>
3418ab60:	4628      	mov	r0, r5
3418ab62:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418ab66:	bf00      	nop
3418ab68:	3418b82c 	.word	0x3418b82c
3418ab6c:	3418b6fb 	.word	0x3418b6fb
3418ab70:	3418b77b 	.word	0x3418b77b

3418ab74 <__lshift>:
3418ab74:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418ab78:	460c      	mov	r4, r1
3418ab7a:	4607      	mov	r7, r0
3418ab7c:	4615      	mov	r5, r2
3418ab7e:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418ab82:	6923      	ldr	r3, [r4, #16]
3418ab84:	6849      	ldr	r1, [r1, #4]
3418ab86:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418ab8a:	68a3      	ldr	r3, [r4, #8]
3418ab8c:	f108 0901 	add.w	r9, r8, #1
3418ab90:	454b      	cmp	r3, r9
3418ab92:	db0b      	blt.n	3418abac <__lshift+0x38>
3418ab94:	4638      	mov	r0, r7
3418ab96:	f7ff fddd 	bl	3418a754 <_Balloc>
3418ab9a:	4606      	mov	r6, r0
3418ab9c:	b948      	cbnz	r0, 3418abb2 <__lshift+0x3e>
3418ab9e:	4602      	mov	r2, r0
3418aba0:	4b28      	ldr	r3, [pc, #160]	@ (3418ac44 <__lshift+0xd0>)
3418aba2:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418aba6:	4828      	ldr	r0, [pc, #160]	@ (3418ac48 <__lshift+0xd4>)
3418aba8:	f000 fbd6 	bl	3418b358 <__assert_func>
3418abac:	3101      	adds	r1, #1
3418abae:	005b      	lsls	r3, r3, #1
3418abb0:	e7ee      	b.n	3418ab90 <__lshift+0x1c>
3418abb2:	2300      	movs	r3, #0
3418abb4:	f100 0c14 	add.w	ip, r0, #20
3418abb8:	f100 0210 	add.w	r2, r0, #16
3418abbc:	4619      	mov	r1, r3
3418abbe:	4553      	cmp	r3, sl
3418abc0:	db34      	blt.n	3418ac2c <__lshift+0xb8>
3418abc2:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418abc6:	f104 0314 	add.w	r3, r4, #20
3418abca:	6922      	ldr	r2, [r4, #16]
3418abcc:	f015 0e1f 	ands.w	lr, r5, #31
3418abd0:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418abd4:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418abd8:	4661      	mov	r1, ip
3418abda:	d02b      	beq.n	3418ac34 <__lshift+0xc0>
3418abdc:	f1ce 0a20 	rsb	sl, lr, #32
3418abe0:	2500      	movs	r5, #0
3418abe2:	6818      	ldr	r0, [r3, #0]
3418abe4:	468b      	mov	fp, r1
3418abe6:	3104      	adds	r1, #4
3418abe8:	fa00 f00e 	lsl.w	r0, r0, lr
3418abec:	4328      	orrs	r0, r5
3418abee:	f8cb 0000 	str.w	r0, [fp]
3418abf2:	f853 5b04 	ldr.w	r5, [r3], #4
3418abf6:	429a      	cmp	r2, r3
3418abf8:	fa25 f50a 	lsr.w	r5, r5, sl
3418abfc:	d8f1      	bhi.n	3418abe2 <__lshift+0x6e>
3418abfe:	1b13      	subs	r3, r2, r4
3418ac00:	f104 0115 	add.w	r1, r4, #21
3418ac04:	3b15      	subs	r3, #21
3418ac06:	f023 0303 	bic.w	r3, r3, #3
3418ac0a:	428a      	cmp	r2, r1
3418ac0c:	bf38      	it	cc
3418ac0e:	2300      	movcc	r3, #0
3418ac10:	449c      	add	ip, r3
3418ac12:	f8cc 5004 	str.w	r5, [ip, #4]
3418ac16:	b905      	cbnz	r5, 3418ac1a <__lshift+0xa6>
3418ac18:	46c1      	mov	r9, r8
3418ac1a:	4638      	mov	r0, r7
3418ac1c:	4621      	mov	r1, r4
3418ac1e:	f8c6 9010 	str.w	r9, [r6, #16]
3418ac22:	f7ff fdd5 	bl	3418a7d0 <_Bfree>
3418ac26:	4630      	mov	r0, r6
3418ac28:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418ac2c:	3301      	adds	r3, #1
3418ac2e:	f842 1f04 	str.w	r1, [r2, #4]!
3418ac32:	e7c4      	b.n	3418abbe <__lshift+0x4a>
3418ac34:	f853 5b04 	ldr.w	r5, [r3], #4
3418ac38:	3104      	adds	r1, #4
3418ac3a:	429a      	cmp	r2, r3
3418ac3c:	f841 5c04 	str.w	r5, [r1, #-4]
3418ac40:	d8f8      	bhi.n	3418ac34 <__lshift+0xc0>
3418ac42:	e7e9      	b.n	3418ac18 <__lshift+0xa4>
3418ac44:	3418b76a 	.word	0x3418b76a
3418ac48:	3418b77b 	.word	0x3418b77b

3418ac4c <__mcmp>:
3418ac4c:	4603      	mov	r3, r0
3418ac4e:	690a      	ldr	r2, [r1, #16]
3418ac50:	6900      	ldr	r0, [r0, #16]
3418ac52:	1a80      	subs	r0, r0, r2
3418ac54:	b530      	push	{r4, r5, lr}
3418ac56:	d10e      	bne.n	3418ac76 <__mcmp+0x2a>
3418ac58:	3314      	adds	r3, #20
3418ac5a:	3114      	adds	r1, #20
3418ac5c:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418ac60:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418ac64:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418ac68:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418ac6c:	4295      	cmp	r5, r2
3418ac6e:	d003      	beq.n	3418ac78 <__mcmp+0x2c>
3418ac70:	d205      	bcs.n	3418ac7e <__mcmp+0x32>
3418ac72:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418ac76:	bd30      	pop	{r4, r5, pc}
3418ac78:	42a3      	cmp	r3, r4
3418ac7a:	d3f3      	bcc.n	3418ac64 <__mcmp+0x18>
3418ac7c:	e7fb      	b.n	3418ac76 <__mcmp+0x2a>
3418ac7e:	2001      	movs	r0, #1
3418ac80:	e7f9      	b.n	3418ac76 <__mcmp+0x2a>
	...

3418ac84 <__mdiff>:
3418ac84:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418ac88:	468a      	mov	sl, r1
3418ac8a:	4606      	mov	r6, r0
3418ac8c:	4611      	mov	r1, r2
3418ac8e:	4614      	mov	r4, r2
3418ac90:	4650      	mov	r0, sl
3418ac92:	f7ff ffdb 	bl	3418ac4c <__mcmp>
3418ac96:	1e05      	subs	r5, r0, #0
3418ac98:	d112      	bne.n	3418acc0 <__mdiff+0x3c>
3418ac9a:	4629      	mov	r1, r5
3418ac9c:	4630      	mov	r0, r6
3418ac9e:	f7ff fd59 	bl	3418a754 <_Balloc>
3418aca2:	4602      	mov	r2, r0
3418aca4:	b928      	cbnz	r0, 3418acb2 <__mdiff+0x2e>
3418aca6:	4b43      	ldr	r3, [pc, #268]	@ (3418adb4 <__mdiff+0x130>)
3418aca8:	f240 2137 	movw	r1, #567	@ 0x237
3418acac:	4842      	ldr	r0, [pc, #264]	@ (3418adb8 <__mdiff+0x134>)
3418acae:	f000 fb53 	bl	3418b358 <__assert_func>
3418acb2:	2301      	movs	r3, #1
3418acb4:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418acb8:	4610      	mov	r0, r2
3418acba:	b003      	add	sp, #12
3418acbc:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418acc0:	bfbc      	itt	lt
3418acc2:	4653      	movlt	r3, sl
3418acc4:	46a2      	movlt	sl, r4
3418acc6:	4630      	mov	r0, r6
3418acc8:	bfb8      	it	lt
3418acca:	2501      	movlt	r5, #1
3418accc:	f8da 1004 	ldr.w	r1, [sl, #4]
3418acd0:	bfb4      	ite	lt
3418acd2:	461c      	movlt	r4, r3
3418acd4:	2500      	movge	r5, #0
3418acd6:	f7ff fd3d 	bl	3418a754 <_Balloc>
3418acda:	4602      	mov	r2, r0
3418acdc:	b918      	cbnz	r0, 3418ace6 <__mdiff+0x62>
3418acde:	4b35      	ldr	r3, [pc, #212]	@ (3418adb4 <__mdiff+0x130>)
3418ace0:	f240 2145 	movw	r1, #581	@ 0x245
3418ace4:	e7e2      	b.n	3418acac <__mdiff+0x28>
3418ace6:	f8da 7010 	ldr.w	r7, [sl, #16]
3418acea:	f10a 0914 	add.w	r9, sl, #20
3418acee:	f104 0e14 	add.w	lr, r4, #20
3418acf2:	6926      	ldr	r6, [r4, #16]
3418acf4:	60c5      	str	r5, [r0, #12]
3418acf6:	f100 0514 	add.w	r5, r0, #20
3418acfa:	f10a 0310 	add.w	r3, sl, #16
3418acfe:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418ad02:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418ad06:	46ab      	mov	fp, r5
3418ad08:	f04f 0c00 	mov.w	ip, #0
3418ad0c:	9301      	str	r3, [sp, #4]
3418ad0e:	9b01      	ldr	r3, [sp, #4]
3418ad10:	f85e 0b04 	ldr.w	r0, [lr], #4
3418ad14:	f853 af04 	ldr.w	sl, [r3, #4]!
3418ad18:	4576      	cmp	r6, lr
3418ad1a:	9301      	str	r3, [sp, #4]
3418ad1c:	fa1f f38a 	uxth.w	r3, sl
3418ad20:	4619      	mov	r1, r3
3418ad22:	b283      	uxth	r3, r0
3418ad24:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418ad28:	eba1 0303 	sub.w	r3, r1, r3
3418ad2c:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418ad30:	4463      	add	r3, ip
3418ad32:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418ad36:	b29b      	uxth	r3, r3
3418ad38:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418ad3c:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418ad40:	f84b 3b04 	str.w	r3, [fp], #4
3418ad44:	d8e3      	bhi.n	3418ad0e <__mdiff+0x8a>
3418ad46:	1b33      	subs	r3, r6, r4
3418ad48:	3415      	adds	r4, #21
3418ad4a:	3b15      	subs	r3, #21
3418ad4c:	f023 0303 	bic.w	r3, r3, #3
3418ad50:	42a6      	cmp	r6, r4
3418ad52:	bf38      	it	cc
3418ad54:	2300      	movcc	r3, #0
3418ad56:	18e8      	adds	r0, r5, r3
3418ad58:	444b      	add	r3, r9
3418ad5a:	eba5 0509 	sub.w	r5, r5, r9
3418ad5e:	1d1c      	adds	r4, r3, #4
3418ad60:	3004      	adds	r0, #4
3418ad62:	4626      	mov	r6, r4
3418ad64:	4546      	cmp	r6, r8
3418ad66:	eb06 0e05 	add.w	lr, r6, r5
3418ad6a:	d30e      	bcc.n	3418ad8a <__mdiff+0x106>
3418ad6c:	f108 0103 	add.w	r1, r8, #3
3418ad70:	3301      	adds	r3, #1
3418ad72:	1b09      	subs	r1, r1, r4
3418ad74:	f021 0103 	bic.w	r1, r1, #3
3418ad78:	4598      	cmp	r8, r3
3418ad7a:	bf38      	it	cc
3418ad7c:	2100      	movcc	r1, #0
3418ad7e:	4401      	add	r1, r0
3418ad80:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418ad84:	b1a3      	cbz	r3, 3418adb0 <__mdiff+0x12c>
3418ad86:	6117      	str	r7, [r2, #16]
3418ad88:	e796      	b.n	3418acb8 <__mdiff+0x34>
3418ad8a:	f856 1b04 	ldr.w	r1, [r6], #4
3418ad8e:	46e2      	mov	sl, ip
3418ad90:	fa1f fc81 	uxth.w	ip, r1
3418ad94:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418ad98:	4451      	add	r1, sl
3418ad9a:	44d4      	add	ip, sl
3418ad9c:	b289      	uxth	r1, r1
3418ad9e:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418ada2:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418ada6:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418adaa:	f8ce 1000 	str.w	r1, [lr]
3418adae:	e7d9      	b.n	3418ad64 <__mdiff+0xe0>
3418adb0:	3f01      	subs	r7, #1
3418adb2:	e7e5      	b.n	3418ad80 <__mdiff+0xfc>
3418adb4:	3418b76a 	.word	0x3418b76a
3418adb8:	3418b77b 	.word	0x3418b77b

3418adbc <__d2b>:
3418adbc:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418adc0:	460f      	mov	r7, r1
3418adc2:	2101      	movs	r1, #1
3418adc4:	4616      	mov	r6, r2
3418adc6:	ec59 8b10 	vmov	r8, r9, d0
3418adca:	f7ff fcc3 	bl	3418a754 <_Balloc>
3418adce:	4604      	mov	r4, r0
3418add0:	b930      	cbnz	r0, 3418ade0 <__d2b+0x24>
3418add2:	4602      	mov	r2, r0
3418add4:	4b23      	ldr	r3, [pc, #140]	@ (3418ae64 <__d2b+0xa8>)
3418add6:	f240 310f 	movw	r1, #783	@ 0x30f
3418adda:	4823      	ldr	r0, [pc, #140]	@ (3418ae68 <__d2b+0xac>)
3418addc:	f000 fabc 	bl	3418b358 <__assert_func>
3418ade0:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418ade4:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418ade8:	b10d      	cbz	r5, 3418adee <__d2b+0x32>
3418adea:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418adee:	9301      	str	r3, [sp, #4]
3418adf0:	f1b8 0300 	subs.w	r3, r8, #0
3418adf4:	d023      	beq.n	3418ae3e <__d2b+0x82>
3418adf6:	4668      	mov	r0, sp
3418adf8:	9300      	str	r3, [sp, #0]
3418adfa:	f7ff fd72 	bl	3418a8e2 <__lo0bits>
3418adfe:	9900      	ldr	r1, [sp, #0]
3418ae00:	b1d8      	cbz	r0, 3418ae3a <__d2b+0x7e>
3418ae02:	9a01      	ldr	r2, [sp, #4]
3418ae04:	f1c0 0320 	rsb	r3, r0, #32
3418ae08:	fa02 f303 	lsl.w	r3, r2, r3
3418ae0c:	40c2      	lsrs	r2, r0
3418ae0e:	430b      	orrs	r3, r1
3418ae10:	9201      	str	r2, [sp, #4]
3418ae12:	6163      	str	r3, [r4, #20]
3418ae14:	9b01      	ldr	r3, [sp, #4]
3418ae16:	2b00      	cmp	r3, #0
3418ae18:	61a3      	str	r3, [r4, #24]
3418ae1a:	bf0c      	ite	eq
3418ae1c:	2201      	moveq	r2, #1
3418ae1e:	2202      	movne	r2, #2
3418ae20:	6122      	str	r2, [r4, #16]
3418ae22:	b1a5      	cbz	r5, 3418ae4e <__d2b+0x92>
3418ae24:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418ae28:	4405      	add	r5, r0
3418ae2a:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418ae2e:	603d      	str	r5, [r7, #0]
3418ae30:	6030      	str	r0, [r6, #0]
3418ae32:	4620      	mov	r0, r4
3418ae34:	b003      	add	sp, #12
3418ae36:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418ae3a:	6161      	str	r1, [r4, #20]
3418ae3c:	e7ea      	b.n	3418ae14 <__d2b+0x58>
3418ae3e:	a801      	add	r0, sp, #4
3418ae40:	f7ff fd4f 	bl	3418a8e2 <__lo0bits>
3418ae44:	9b01      	ldr	r3, [sp, #4]
3418ae46:	3020      	adds	r0, #32
3418ae48:	2201      	movs	r2, #1
3418ae4a:	6163      	str	r3, [r4, #20]
3418ae4c:	e7e8      	b.n	3418ae20 <__d2b+0x64>
3418ae4e:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418ae52:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418ae56:	6038      	str	r0, [r7, #0]
3418ae58:	6918      	ldr	r0, [r3, #16]
3418ae5a:	f7ff fd23 	bl	3418a8a4 <__hi0bits>
3418ae5e:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418ae62:	e7e5      	b.n	3418ae30 <__d2b+0x74>
3418ae64:	3418b76a 	.word	0x3418b76a
3418ae68:	3418b77b 	.word	0x3418b77b

3418ae6c <__sfputc_r>:
3418ae6c:	6893      	ldr	r3, [r2, #8]
3418ae6e:	3b01      	subs	r3, #1
3418ae70:	2b00      	cmp	r3, #0
3418ae72:	b410      	push	{r4}
3418ae74:	6093      	str	r3, [r2, #8]
3418ae76:	da08      	bge.n	3418ae8a <__sfputc_r+0x1e>
3418ae78:	6994      	ldr	r4, [r2, #24]
3418ae7a:	42a3      	cmp	r3, r4
3418ae7c:	db01      	blt.n	3418ae82 <__sfputc_r+0x16>
3418ae7e:	290a      	cmp	r1, #10
3418ae80:	d103      	bne.n	3418ae8a <__sfputc_r+0x1e>
3418ae82:	f85d 4b04 	ldr.w	r4, [sp], #4
3418ae86:	f7fe bc61 	b.w	3418974c <__swbuf_r>
3418ae8a:	6813      	ldr	r3, [r2, #0]
3418ae8c:	1c58      	adds	r0, r3, #1
3418ae8e:	6010      	str	r0, [r2, #0]
3418ae90:	4608      	mov	r0, r1
3418ae92:	7019      	strb	r1, [r3, #0]
3418ae94:	f85d 4b04 	ldr.w	r4, [sp], #4
3418ae98:	4770      	bx	lr

3418ae9a <__sfputs_r>:
3418ae9a:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418ae9c:	4606      	mov	r6, r0
3418ae9e:	460f      	mov	r7, r1
3418aea0:	4614      	mov	r4, r2
3418aea2:	18d5      	adds	r5, r2, r3
3418aea4:	42ac      	cmp	r4, r5
3418aea6:	d101      	bne.n	3418aeac <__sfputs_r+0x12>
3418aea8:	2000      	movs	r0, #0
3418aeaa:	e007      	b.n	3418aebc <__sfputs_r+0x22>
3418aeac:	463a      	mov	r2, r7
3418aeae:	f814 1b01 	ldrb.w	r1, [r4], #1
3418aeb2:	4630      	mov	r0, r6
3418aeb4:	f7ff ffda 	bl	3418ae6c <__sfputc_r>
3418aeb8:	1c43      	adds	r3, r0, #1
3418aeba:	d1f3      	bne.n	3418aea4 <__sfputs_r+0xa>
3418aebc:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418aec0 <_vfiprintf_r>:
3418aec0:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418aec4:	460d      	mov	r5, r1
3418aec6:	b09c      	sub	sp, #112	@ 0x70
3418aec8:	4614      	mov	r4, r2
3418aeca:	461f      	mov	r7, r3
3418aecc:	4606      	mov	r6, r0
3418aece:	b118      	cbz	r0, 3418aed8 <_vfiprintf_r+0x18>
3418aed0:	6a03      	ldr	r3, [r0, #32]
3418aed2:	b90b      	cbnz	r3, 3418aed8 <_vfiprintf_r+0x18>
3418aed4:	f7fe fb50 	bl	34189578 <__sinit>
3418aed8:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418aeda:	07d9      	lsls	r1, r3, #31
3418aedc:	d405      	bmi.n	3418aeea <_vfiprintf_r+0x2a>
3418aede:	89ab      	ldrh	r3, [r5, #12]
3418aee0:	059a      	lsls	r2, r3, #22
3418aee2:	d402      	bmi.n	3418aeea <_vfiprintf_r+0x2a>
3418aee4:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418aee6:	f7fe fd40 	bl	3418996a <__retarget_lock_acquire_recursive>
3418aeea:	89ab      	ldrh	r3, [r5, #12]
3418aeec:	071b      	lsls	r3, r3, #28
3418aeee:	d501      	bpl.n	3418aef4 <_vfiprintf_r+0x34>
3418aef0:	692b      	ldr	r3, [r5, #16]
3418aef2:	b99b      	cbnz	r3, 3418af1c <_vfiprintf_r+0x5c>
3418aef4:	4629      	mov	r1, r5
3418aef6:	4630      	mov	r0, r6
3418aef8:	f7fe fc66 	bl	341897c8 <__swsetup_r>
3418aefc:	b170      	cbz	r0, 3418af1c <_vfiprintf_r+0x5c>
3418aefe:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418af00:	07dc      	lsls	r4, r3, #31
3418af02:	d504      	bpl.n	3418af0e <_vfiprintf_r+0x4e>
3418af04:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418af08:	b01c      	add	sp, #112	@ 0x70
3418af0a:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418af0e:	89ab      	ldrh	r3, [r5, #12]
3418af10:	0598      	lsls	r0, r3, #22
3418af12:	d4f7      	bmi.n	3418af04 <_vfiprintf_r+0x44>
3418af14:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418af16:	f7fe fd29 	bl	3418996c <__retarget_lock_release_recursive>
3418af1a:	e7f3      	b.n	3418af04 <_vfiprintf_r+0x44>
3418af1c:	2300      	movs	r3, #0
3418af1e:	9703      	str	r7, [sp, #12]
3418af20:	f04f 0801 	mov.w	r8, #1
3418af24:	4f6b      	ldr	r7, [pc, #428]	@ (3418b0d4 <_vfiprintf_r+0x214>)
3418af26:	9309      	str	r3, [sp, #36]	@ 0x24
3418af28:	2320      	movs	r3, #32
3418af2a:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418af2e:	2330      	movs	r3, #48	@ 0x30
3418af30:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418af34:	4623      	mov	r3, r4
3418af36:	4699      	mov	r9, r3
3418af38:	f813 2b01 	ldrb.w	r2, [r3], #1
3418af3c:	b10a      	cbz	r2, 3418af42 <_vfiprintf_r+0x82>
3418af3e:	2a25      	cmp	r2, #37	@ 0x25
3418af40:	d1f9      	bne.n	3418af36 <_vfiprintf_r+0x76>
3418af42:	ebb9 0a04 	subs.w	sl, r9, r4
3418af46:	d00b      	beq.n	3418af60 <_vfiprintf_r+0xa0>
3418af48:	4653      	mov	r3, sl
3418af4a:	4622      	mov	r2, r4
3418af4c:	4629      	mov	r1, r5
3418af4e:	4630      	mov	r0, r6
3418af50:	f7ff ffa3 	bl	3418ae9a <__sfputs_r>
3418af54:	3001      	adds	r0, #1
3418af56:	f000 80a4 	beq.w	3418b0a2 <_vfiprintf_r+0x1e2>
3418af5a:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418af5c:	4452      	add	r2, sl
3418af5e:	9209      	str	r2, [sp, #36]	@ 0x24
3418af60:	f899 3000 	ldrb.w	r3, [r9]
3418af64:	2b00      	cmp	r3, #0
3418af66:	f000 809c 	beq.w	3418b0a2 <_vfiprintf_r+0x1e2>
3418af6a:	2300      	movs	r3, #0
3418af6c:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418af70:	f109 0901 	add.w	r9, r9, #1
3418af74:	9304      	str	r3, [sp, #16]
3418af76:	9307      	str	r3, [sp, #28]
3418af78:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418af7c:	931a      	str	r3, [sp, #104]	@ 0x68
3418af7e:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418af82:	464c      	mov	r4, r9
3418af84:	2205      	movs	r2, #5
3418af86:	4853      	ldr	r0, [pc, #332]	@ (3418b0d4 <_vfiprintf_r+0x214>)
3418af88:	f814 1b01 	ldrb.w	r1, [r4], #1
3418af8c:	f7fe fcef 	bl	3418996e <memchr>
3418af90:	9b04      	ldr	r3, [sp, #16]
3418af92:	b9d0      	cbnz	r0, 3418afca <_vfiprintf_r+0x10a>
3418af94:	06d9      	lsls	r1, r3, #27
3418af96:	bf44      	itt	mi
3418af98:	2220      	movmi	r2, #32
3418af9a:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418af9e:	071a      	lsls	r2, r3, #28
3418afa0:	bf44      	itt	mi
3418afa2:	222b      	movmi	r2, #43	@ 0x2b
3418afa4:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418afa8:	f899 2000 	ldrb.w	r2, [r9]
3418afac:	2a2a      	cmp	r2, #42	@ 0x2a
3418afae:	d013      	beq.n	3418afd8 <_vfiprintf_r+0x118>
3418afb0:	9a07      	ldr	r2, [sp, #28]
3418afb2:	464c      	mov	r4, r9
3418afb4:	2000      	movs	r0, #0
3418afb6:	f04f 0c0a 	mov.w	ip, #10
3418afba:	4621      	mov	r1, r4
3418afbc:	f811 3b01 	ldrb.w	r3, [r1], #1
3418afc0:	3b30      	subs	r3, #48	@ 0x30
3418afc2:	2b09      	cmp	r3, #9
3418afc4:	d949      	bls.n	3418b05a <_vfiprintf_r+0x19a>
3418afc6:	b968      	cbnz	r0, 3418afe4 <_vfiprintf_r+0x124>
3418afc8:	e013      	b.n	3418aff2 <_vfiprintf_r+0x132>
3418afca:	1bc0      	subs	r0, r0, r7
3418afcc:	46a1      	mov	r9, r4
3418afce:	fa08 f000 	lsl.w	r0, r8, r0
3418afd2:	4318      	orrs	r0, r3
3418afd4:	9004      	str	r0, [sp, #16]
3418afd6:	e7d4      	b.n	3418af82 <_vfiprintf_r+0xc2>
3418afd8:	9a03      	ldr	r2, [sp, #12]
3418afda:	1d11      	adds	r1, r2, #4
3418afdc:	6812      	ldr	r2, [r2, #0]
3418afde:	2a00      	cmp	r2, #0
3418afe0:	9103      	str	r1, [sp, #12]
3418afe2:	db01      	blt.n	3418afe8 <_vfiprintf_r+0x128>
3418afe4:	9207      	str	r2, [sp, #28]
3418afe6:	e004      	b.n	3418aff2 <_vfiprintf_r+0x132>
3418afe8:	4252      	negs	r2, r2
3418afea:	f043 0302 	orr.w	r3, r3, #2
3418afee:	9207      	str	r2, [sp, #28]
3418aff0:	9304      	str	r3, [sp, #16]
3418aff2:	7823      	ldrb	r3, [r4, #0]
3418aff4:	2b2e      	cmp	r3, #46	@ 0x2e
3418aff6:	d10a      	bne.n	3418b00e <_vfiprintf_r+0x14e>
3418aff8:	7863      	ldrb	r3, [r4, #1]
3418affa:	2b2a      	cmp	r3, #42	@ 0x2a
3418affc:	d132      	bne.n	3418b064 <_vfiprintf_r+0x1a4>
3418affe:	9b03      	ldr	r3, [sp, #12]
3418b000:	3402      	adds	r4, #2
3418b002:	1d1a      	adds	r2, r3, #4
3418b004:	681b      	ldr	r3, [r3, #0]
3418b006:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418b00a:	9203      	str	r2, [sp, #12]
3418b00c:	9305      	str	r3, [sp, #20]
3418b00e:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418b0e4 <_vfiprintf_r+0x224>
3418b012:	2203      	movs	r2, #3
3418b014:	7821      	ldrb	r1, [r4, #0]
3418b016:	4648      	mov	r0, r9
3418b018:	f7fe fca9 	bl	3418996e <memchr>
3418b01c:	b138      	cbz	r0, 3418b02e <_vfiprintf_r+0x16e>
3418b01e:	eba0 0009 	sub.w	r0, r0, r9
3418b022:	2240      	movs	r2, #64	@ 0x40
3418b024:	9b04      	ldr	r3, [sp, #16]
3418b026:	3401      	adds	r4, #1
3418b028:	4082      	lsls	r2, r0
3418b02a:	4313      	orrs	r3, r2
3418b02c:	9304      	str	r3, [sp, #16]
3418b02e:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b032:	2206      	movs	r2, #6
3418b034:	4828      	ldr	r0, [pc, #160]	@ (3418b0d8 <_vfiprintf_r+0x218>)
3418b036:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418b03a:	f7fe fc98 	bl	3418996e <memchr>
3418b03e:	2800      	cmp	r0, #0
3418b040:	d03e      	beq.n	3418b0c0 <_vfiprintf_r+0x200>
3418b042:	4826      	ldr	r0, [pc, #152]	@ (3418b0dc <_vfiprintf_r+0x21c>)
3418b044:	bb18      	cbnz	r0, 3418b08e <_vfiprintf_r+0x1ce>
3418b046:	9b03      	ldr	r3, [sp, #12]
3418b048:	3307      	adds	r3, #7
3418b04a:	f023 0307 	bic.w	r3, r3, #7
3418b04e:	3308      	adds	r3, #8
3418b050:	9303      	str	r3, [sp, #12]
3418b052:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b054:	4403      	add	r3, r0
3418b056:	9309      	str	r3, [sp, #36]	@ 0x24
3418b058:	e76c      	b.n	3418af34 <_vfiprintf_r+0x74>
3418b05a:	fb0c 3202 	mla	r2, ip, r2, r3
3418b05e:	460c      	mov	r4, r1
3418b060:	2001      	movs	r0, #1
3418b062:	e7aa      	b.n	3418afba <_vfiprintf_r+0xfa>
3418b064:	2300      	movs	r3, #0
3418b066:	3401      	adds	r4, #1
3418b068:	f04f 0c0a 	mov.w	ip, #10
3418b06c:	4619      	mov	r1, r3
3418b06e:	9305      	str	r3, [sp, #20]
3418b070:	4620      	mov	r0, r4
3418b072:	f810 2b01 	ldrb.w	r2, [r0], #1
3418b076:	3a30      	subs	r2, #48	@ 0x30
3418b078:	2a09      	cmp	r2, #9
3418b07a:	d903      	bls.n	3418b084 <_vfiprintf_r+0x1c4>
3418b07c:	2b00      	cmp	r3, #0
3418b07e:	d0c6      	beq.n	3418b00e <_vfiprintf_r+0x14e>
3418b080:	9105      	str	r1, [sp, #20]
3418b082:	e7c4      	b.n	3418b00e <_vfiprintf_r+0x14e>
3418b084:	fb0c 2101 	mla	r1, ip, r1, r2
3418b088:	4604      	mov	r4, r0
3418b08a:	2301      	movs	r3, #1
3418b08c:	e7f0      	b.n	3418b070 <_vfiprintf_r+0x1b0>
3418b08e:	ab03      	add	r3, sp, #12
3418b090:	462a      	mov	r2, r5
3418b092:	a904      	add	r1, sp, #16
3418b094:	4630      	mov	r0, r6
3418b096:	9300      	str	r3, [sp, #0]
3418b098:	4b11      	ldr	r3, [pc, #68]	@ (3418b0e0 <_vfiprintf_r+0x220>)
3418b09a:	f7fd fe2d 	bl	34188cf8 <_printf_float>
3418b09e:	1c43      	adds	r3, r0, #1
3418b0a0:	d1d7      	bne.n	3418b052 <_vfiprintf_r+0x192>
3418b0a2:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b0a4:	07d9      	lsls	r1, r3, #31
3418b0a6:	d405      	bmi.n	3418b0b4 <_vfiprintf_r+0x1f4>
3418b0a8:	89ab      	ldrh	r3, [r5, #12]
3418b0aa:	059a      	lsls	r2, r3, #22
3418b0ac:	d402      	bmi.n	3418b0b4 <_vfiprintf_r+0x1f4>
3418b0ae:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b0b0:	f7fe fc5c 	bl	3418996c <__retarget_lock_release_recursive>
3418b0b4:	89ab      	ldrh	r3, [r5, #12]
3418b0b6:	065b      	lsls	r3, r3, #25
3418b0b8:	f53f af24 	bmi.w	3418af04 <_vfiprintf_r+0x44>
3418b0bc:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418b0be:	e723      	b.n	3418af08 <_vfiprintf_r+0x48>
3418b0c0:	ab03      	add	r3, sp, #12
3418b0c2:	462a      	mov	r2, r5
3418b0c4:	a904      	add	r1, sp, #16
3418b0c6:	4630      	mov	r0, r6
3418b0c8:	9300      	str	r3, [sp, #0]
3418b0ca:	4b05      	ldr	r3, [pc, #20]	@ (3418b0e0 <_vfiprintf_r+0x220>)
3418b0cc:	f7fe f8a0 	bl	34189210 <_printf_i>
3418b0d0:	e7e5      	b.n	3418b09e <_vfiprintf_r+0x1de>
3418b0d2:	bf00      	nop
3418b0d4:	3418b7d4 	.word	0x3418b7d4
3418b0d8:	3418b7de 	.word	0x3418b7de
3418b0dc:	34188cf9 	.word	0x34188cf9
3418b0e0:	3418ae9b 	.word	0x3418ae9b
3418b0e4:	3418b7da 	.word	0x3418b7da

3418b0e8 <__sflush_r>:
3418b0e8:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418b0ec:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b0f0:	0716      	lsls	r6, r2, #28
3418b0f2:	4605      	mov	r5, r0
3418b0f4:	460c      	mov	r4, r1
3418b0f6:	d451      	bmi.n	3418b19c <__sflush_r+0xb4>
3418b0f8:	684b      	ldr	r3, [r1, #4]
3418b0fa:	2b00      	cmp	r3, #0
3418b0fc:	dc02      	bgt.n	3418b104 <__sflush_r+0x1c>
3418b0fe:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418b100:	2b00      	cmp	r3, #0
3418b102:	dd49      	ble.n	3418b198 <__sflush_r+0xb0>
3418b104:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b106:	2e00      	cmp	r6, #0
3418b108:	d046      	beq.n	3418b198 <__sflush_r+0xb0>
3418b10a:	2300      	movs	r3, #0
3418b10c:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418b110:	682f      	ldr	r7, [r5, #0]
3418b112:	602b      	str	r3, [r5, #0]
3418b114:	d031      	beq.n	3418b17a <__sflush_r+0x92>
3418b116:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418b118:	89a3      	ldrh	r3, [r4, #12]
3418b11a:	0759      	lsls	r1, r3, #29
3418b11c:	d505      	bpl.n	3418b12a <__sflush_r+0x42>
3418b11e:	6863      	ldr	r3, [r4, #4]
3418b120:	1ad2      	subs	r2, r2, r3
3418b122:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418b124:	b10b      	cbz	r3, 3418b12a <__sflush_r+0x42>
3418b126:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418b128:	1ad2      	subs	r2, r2, r3
3418b12a:	2300      	movs	r3, #0
3418b12c:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418b12e:	6a21      	ldr	r1, [r4, #32]
3418b130:	4628      	mov	r0, r5
3418b132:	47b0      	blx	r6
3418b134:	1c42      	adds	r2, r0, #1
3418b136:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b13a:	d106      	bne.n	3418b14a <__sflush_r+0x62>
3418b13c:	6829      	ldr	r1, [r5, #0]
3418b13e:	291d      	cmp	r1, #29
3418b140:	d845      	bhi.n	3418b1ce <__sflush_r+0xe6>
3418b142:	4a28      	ldr	r2, [pc, #160]	@ (3418b1e4 <__sflush_r+0xfc>)
3418b144:	40ca      	lsrs	r2, r1
3418b146:	07d6      	lsls	r6, r2, #31
3418b148:	d541      	bpl.n	3418b1ce <__sflush_r+0xe6>
3418b14a:	2200      	movs	r2, #0
3418b14c:	04d9      	lsls	r1, r3, #19
3418b14e:	6062      	str	r2, [r4, #4]
3418b150:	6922      	ldr	r2, [r4, #16]
3418b152:	6022      	str	r2, [r4, #0]
3418b154:	d504      	bpl.n	3418b160 <__sflush_r+0x78>
3418b156:	1c42      	adds	r2, r0, #1
3418b158:	d101      	bne.n	3418b15e <__sflush_r+0x76>
3418b15a:	682b      	ldr	r3, [r5, #0]
3418b15c:	b903      	cbnz	r3, 3418b160 <__sflush_r+0x78>
3418b15e:	6560      	str	r0, [r4, #84]	@ 0x54
3418b160:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418b162:	602f      	str	r7, [r5, #0]
3418b164:	b1c1      	cbz	r1, 3418b198 <__sflush_r+0xb0>
3418b166:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418b16a:	4299      	cmp	r1, r3
3418b16c:	d002      	beq.n	3418b174 <__sflush_r+0x8c>
3418b16e:	4628      	mov	r0, r5
3418b170:	f7ff f9f0 	bl	3418a554 <_free_r>
3418b174:	2300      	movs	r3, #0
3418b176:	6363      	str	r3, [r4, #52]	@ 0x34
3418b178:	e00e      	b.n	3418b198 <__sflush_r+0xb0>
3418b17a:	2301      	movs	r3, #1
3418b17c:	6a21      	ldr	r1, [r4, #32]
3418b17e:	4628      	mov	r0, r5
3418b180:	47b0      	blx	r6
3418b182:	4602      	mov	r2, r0
3418b184:	1c50      	adds	r0, r2, #1
3418b186:	d1c7      	bne.n	3418b118 <__sflush_r+0x30>
3418b188:	682b      	ldr	r3, [r5, #0]
3418b18a:	2b00      	cmp	r3, #0
3418b18c:	d0c4      	beq.n	3418b118 <__sflush_r+0x30>
3418b18e:	2b1d      	cmp	r3, #29
3418b190:	d001      	beq.n	3418b196 <__sflush_r+0xae>
3418b192:	2b16      	cmp	r3, #22
3418b194:	d119      	bne.n	3418b1ca <__sflush_r+0xe2>
3418b196:	602f      	str	r7, [r5, #0]
3418b198:	2000      	movs	r0, #0
3418b19a:	e01d      	b.n	3418b1d8 <__sflush_r+0xf0>
3418b19c:	690f      	ldr	r7, [r1, #16]
3418b19e:	2f00      	cmp	r7, #0
3418b1a0:	d0fa      	beq.n	3418b198 <__sflush_r+0xb0>
3418b1a2:	0793      	lsls	r3, r2, #30
3418b1a4:	680e      	ldr	r6, [r1, #0]
3418b1a6:	600f      	str	r7, [r1, #0]
3418b1a8:	bf0c      	ite	eq
3418b1aa:	694b      	ldreq	r3, [r1, #20]
3418b1ac:	2300      	movne	r3, #0
3418b1ae:	eba6 0807 	sub.w	r8, r6, r7
3418b1b2:	608b      	str	r3, [r1, #8]
3418b1b4:	f1b8 0f00 	cmp.w	r8, #0
3418b1b8:	ddee      	ble.n	3418b198 <__sflush_r+0xb0>
3418b1ba:	4643      	mov	r3, r8
3418b1bc:	463a      	mov	r2, r7
3418b1be:	6a21      	ldr	r1, [r4, #32]
3418b1c0:	4628      	mov	r0, r5
3418b1c2:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418b1c4:	47b0      	blx	r6
3418b1c6:	2800      	cmp	r0, #0
3418b1c8:	dc08      	bgt.n	3418b1dc <__sflush_r+0xf4>
3418b1ca:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b1ce:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418b1d2:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b1d6:	81a3      	strh	r3, [r4, #12]
3418b1d8:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b1dc:	4407      	add	r7, r0
3418b1de:	eba8 0800 	sub.w	r8, r8, r0
3418b1e2:	e7e7      	b.n	3418b1b4 <__sflush_r+0xcc>
3418b1e4:	20400001 	.word	0x20400001

3418b1e8 <_fflush_r>:
3418b1e8:	b538      	push	{r3, r4, r5, lr}
3418b1ea:	690b      	ldr	r3, [r1, #16]
3418b1ec:	4605      	mov	r5, r0
3418b1ee:	460c      	mov	r4, r1
3418b1f0:	b913      	cbnz	r3, 3418b1f8 <_fflush_r+0x10>
3418b1f2:	2500      	movs	r5, #0
3418b1f4:	4628      	mov	r0, r5
3418b1f6:	bd38      	pop	{r3, r4, r5, pc}
3418b1f8:	b118      	cbz	r0, 3418b202 <_fflush_r+0x1a>
3418b1fa:	6a03      	ldr	r3, [r0, #32]
3418b1fc:	b90b      	cbnz	r3, 3418b202 <_fflush_r+0x1a>
3418b1fe:	f7fe f9bb 	bl	34189578 <__sinit>
3418b202:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b206:	2b00      	cmp	r3, #0
3418b208:	d0f3      	beq.n	3418b1f2 <_fflush_r+0xa>
3418b20a:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418b20c:	07d0      	lsls	r0, r2, #31
3418b20e:	d404      	bmi.n	3418b21a <_fflush_r+0x32>
3418b210:	0599      	lsls	r1, r3, #22
3418b212:	d402      	bmi.n	3418b21a <_fflush_r+0x32>
3418b214:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b216:	f7fe fba8 	bl	3418996a <__retarget_lock_acquire_recursive>
3418b21a:	4628      	mov	r0, r5
3418b21c:	4621      	mov	r1, r4
3418b21e:	f7ff ff63 	bl	3418b0e8 <__sflush_r>
3418b222:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418b224:	4605      	mov	r5, r0
3418b226:	07da      	lsls	r2, r3, #31
3418b228:	d4e4      	bmi.n	3418b1f4 <_fflush_r+0xc>
3418b22a:	89a3      	ldrh	r3, [r4, #12]
3418b22c:	059b      	lsls	r3, r3, #22
3418b22e:	d4e1      	bmi.n	3418b1f4 <_fflush_r+0xc>
3418b230:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418b232:	f7fe fb9b 	bl	3418996c <__retarget_lock_release_recursive>
3418b236:	e7dd      	b.n	3418b1f4 <_fflush_r+0xc>

3418b238 <__swhatbuf_r>:
3418b238:	b570      	push	{r4, r5, r6, lr}
3418b23a:	460c      	mov	r4, r1
3418b23c:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418b240:	b096      	sub	sp, #88	@ 0x58
3418b242:	4615      	mov	r5, r2
3418b244:	2900      	cmp	r1, #0
3418b246:	461e      	mov	r6, r3
3418b248:	da0a      	bge.n	3418b260 <__swhatbuf_r+0x28>
3418b24a:	89a1      	ldrh	r1, [r4, #12]
3418b24c:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418b250:	d113      	bne.n	3418b27a <__swhatbuf_r+0x42>
3418b252:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418b256:	2000      	movs	r0, #0
3418b258:	6031      	str	r1, [r6, #0]
3418b25a:	602a      	str	r2, [r5, #0]
3418b25c:	b016      	add	sp, #88	@ 0x58
3418b25e:	bd70      	pop	{r4, r5, r6, pc}
3418b260:	466a      	mov	r2, sp
3418b262:	f000 f847 	bl	3418b2f4 <_fstat_r>
3418b266:	2800      	cmp	r0, #0
3418b268:	dbef      	blt.n	3418b24a <__swhatbuf_r+0x12>
3418b26a:	9901      	ldr	r1, [sp, #4]
3418b26c:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418b270:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418b274:	4259      	negs	r1, r3
3418b276:	4159      	adcs	r1, r3
3418b278:	e7eb      	b.n	3418b252 <__swhatbuf_r+0x1a>
3418b27a:	2100      	movs	r1, #0
3418b27c:	2240      	movs	r2, #64	@ 0x40
3418b27e:	e7ea      	b.n	3418b256 <__swhatbuf_r+0x1e>

3418b280 <__smakebuf_r>:
3418b280:	898b      	ldrh	r3, [r1, #12]
3418b282:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418b284:	079e      	lsls	r6, r3, #30
3418b286:	4605      	mov	r5, r0
3418b288:	460c      	mov	r4, r1
3418b28a:	d507      	bpl.n	3418b29c <__smakebuf_r+0x1c>
3418b28c:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418b290:	6023      	str	r3, [r4, #0]
3418b292:	6123      	str	r3, [r4, #16]
3418b294:	2301      	movs	r3, #1
3418b296:	6163      	str	r3, [r4, #20]
3418b298:	b002      	add	sp, #8
3418b29a:	bd70      	pop	{r4, r5, r6, pc}
3418b29c:	ab01      	add	r3, sp, #4
3418b29e:	466a      	mov	r2, sp
3418b2a0:	f7ff ffca 	bl	3418b238 <__swhatbuf_r>
3418b2a4:	9e00      	ldr	r6, [sp, #0]
3418b2a6:	4628      	mov	r0, r5
3418b2a8:	4631      	mov	r1, r6
3418b2aa:	f7ff f9c7 	bl	3418a63c <_malloc_r>
3418b2ae:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418b2b2:	b938      	cbnz	r0, 3418b2c4 <__smakebuf_r+0x44>
3418b2b4:	059a      	lsls	r2, r3, #22
3418b2b6:	d4ef      	bmi.n	3418b298 <__smakebuf_r+0x18>
3418b2b8:	f023 0303 	bic.w	r3, r3, #3
3418b2bc:	f043 0302 	orr.w	r3, r3, #2
3418b2c0:	81a3      	strh	r3, [r4, #12]
3418b2c2:	e7e3      	b.n	3418b28c <__smakebuf_r+0xc>
3418b2c4:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418b2c8:	6020      	str	r0, [r4, #0]
3418b2ca:	81a3      	strh	r3, [r4, #12]
3418b2cc:	9b01      	ldr	r3, [sp, #4]
3418b2ce:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418b2d2:	2b00      	cmp	r3, #0
3418b2d4:	d0e0      	beq.n	3418b298 <__smakebuf_r+0x18>
3418b2d6:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418b2da:	4628      	mov	r0, r5
3418b2dc:	f000 f81c 	bl	3418b318 <_isatty_r>
3418b2e0:	2800      	cmp	r0, #0
3418b2e2:	d0d9      	beq.n	3418b298 <__smakebuf_r+0x18>
3418b2e4:	89a3      	ldrh	r3, [r4, #12]
3418b2e6:	f023 0303 	bic.w	r3, r3, #3
3418b2ea:	f043 0301 	orr.w	r3, r3, #1
3418b2ee:	81a3      	strh	r3, [r4, #12]
3418b2f0:	e7d2      	b.n	3418b298 <__smakebuf_r+0x18>
	...

3418b2f4 <_fstat_r>:
3418b2f4:	b538      	push	{r3, r4, r5, lr}
3418b2f6:	2300      	movs	r3, #0
3418b2f8:	4d06      	ldr	r5, [pc, #24]	@ (3418b314 <_fstat_r+0x20>)
3418b2fa:	4604      	mov	r4, r0
3418b2fc:	4608      	mov	r0, r1
3418b2fe:	4611      	mov	r1, r2
3418b300:	602b      	str	r3, [r5, #0]
3418b302:	f7fc fe4f 	bl	34187fa4 <_fstat>
3418b306:	1c43      	adds	r3, r0, #1
3418b308:	d102      	bne.n	3418b310 <_fstat_r+0x1c>
3418b30a:	682b      	ldr	r3, [r5, #0]
3418b30c:	b103      	cbz	r3, 3418b310 <_fstat_r+0x1c>
3418b30e:	6023      	str	r3, [r4, #0]
3418b310:	bd38      	pop	{r3, r4, r5, pc}
3418b312:	bf00      	nop
3418b314:	341cc550 	.word	0x341cc550

3418b318 <_isatty_r>:
3418b318:	b538      	push	{r3, r4, r5, lr}
3418b31a:	2300      	movs	r3, #0
3418b31c:	4d05      	ldr	r5, [pc, #20]	@ (3418b334 <_isatty_r+0x1c>)
3418b31e:	4604      	mov	r4, r0
3418b320:	4608      	mov	r0, r1
3418b322:	602b      	str	r3, [r5, #0]
3418b324:	f7fc fe44 	bl	34187fb0 <_isatty>
3418b328:	1c43      	adds	r3, r0, #1
3418b32a:	d102      	bne.n	3418b332 <_isatty_r+0x1a>
3418b32c:	682b      	ldr	r3, [r5, #0]
3418b32e:	b103      	cbz	r3, 3418b332 <_isatty_r+0x1a>
3418b330:	6023      	str	r3, [r4, #0]
3418b332:	bd38      	pop	{r3, r4, r5, pc}
3418b334:	341cc550 	.word	0x341cc550

3418b338 <_sbrk_r>:
3418b338:	b538      	push	{r3, r4, r5, lr}
3418b33a:	2300      	movs	r3, #0
3418b33c:	4d05      	ldr	r5, [pc, #20]	@ (3418b354 <_sbrk_r+0x1c>)
3418b33e:	4604      	mov	r4, r0
3418b340:	4608      	mov	r0, r1
3418b342:	602b      	str	r3, [r5, #0]
3418b344:	f7fc fe38 	bl	34187fb8 <_sbrk>
3418b348:	1c43      	adds	r3, r0, #1
3418b34a:	d102      	bne.n	3418b352 <_sbrk_r+0x1a>
3418b34c:	682b      	ldr	r3, [r5, #0]
3418b34e:	b103      	cbz	r3, 3418b352 <_sbrk_r+0x1a>
3418b350:	6023      	str	r3, [r4, #0]
3418b352:	bd38      	pop	{r3, r4, r5, pc}
3418b354:	341cc550 	.word	0x341cc550

3418b358 <__assert_func>:
3418b358:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418b35a:	4614      	mov	r4, r2
3418b35c:	461a      	mov	r2, r3
3418b35e:	4b09      	ldr	r3, [pc, #36]	@ (3418b384 <__assert_func+0x2c>)
3418b360:	4605      	mov	r5, r0
3418b362:	681b      	ldr	r3, [r3, #0]
3418b364:	68d8      	ldr	r0, [r3, #12]
3418b366:	b14c      	cbz	r4, 3418b37c <__assert_func+0x24>
3418b368:	4b07      	ldr	r3, [pc, #28]	@ (3418b388 <__assert_func+0x30>)
3418b36a:	9100      	str	r1, [sp, #0]
3418b36c:	4907      	ldr	r1, [pc, #28]	@ (3418b38c <__assert_func+0x34>)
3418b36e:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418b372:	462b      	mov	r3, r5
3418b374:	f000 f842 	bl	3418b3fc <fiprintf>
3418b378:	f000 f852 	bl	3418b420 <abort>
3418b37c:	4b04      	ldr	r3, [pc, #16]	@ (3418b390 <__assert_func+0x38>)
3418b37e:	461c      	mov	r4, r3
3418b380:	e7f3      	b.n	3418b36a <__assert_func+0x12>
3418b382:	bf00      	nop
3418b384:	341c7f64 	.word	0x341c7f64
3418b388:	3418b7ef 	.word	0x3418b7ef
3418b38c:	3418b7fc 	.word	0x3418b7fc
3418b390:	3418b82a 	.word	0x3418b82a

3418b394 <_calloc_r>:
3418b394:	b570      	push	{r4, r5, r6, lr}
3418b396:	fba1 5402 	umull	r5, r4, r1, r2
3418b39a:	b934      	cbnz	r4, 3418b3aa <_calloc_r+0x16>
3418b39c:	4629      	mov	r1, r5
3418b39e:	f7ff f94d 	bl	3418a63c <_malloc_r>
3418b3a2:	4606      	mov	r6, r0
3418b3a4:	b928      	cbnz	r0, 3418b3b2 <_calloc_r+0x1e>
3418b3a6:	4630      	mov	r0, r6
3418b3a8:	bd70      	pop	{r4, r5, r6, pc}
3418b3aa:	220c      	movs	r2, #12
3418b3ac:	2600      	movs	r6, #0
3418b3ae:	6002      	str	r2, [r0, #0]
3418b3b0:	e7f9      	b.n	3418b3a6 <_calloc_r+0x12>
3418b3b2:	462a      	mov	r2, r5
3418b3b4:	4621      	mov	r1, r4
3418b3b6:	f7fe fa5b 	bl	34189870 <memset>
3418b3ba:	e7f4      	b.n	3418b3a6 <_calloc_r+0x12>

3418b3bc <__ascii_mbtowc>:
3418b3bc:	b082      	sub	sp, #8
3418b3be:	b901      	cbnz	r1, 3418b3c2 <__ascii_mbtowc+0x6>
3418b3c0:	a901      	add	r1, sp, #4
3418b3c2:	b142      	cbz	r2, 3418b3d6 <__ascii_mbtowc+0x1a>
3418b3c4:	b14b      	cbz	r3, 3418b3da <__ascii_mbtowc+0x1e>
3418b3c6:	7813      	ldrb	r3, [r2, #0]
3418b3c8:	600b      	str	r3, [r1, #0]
3418b3ca:	7812      	ldrb	r2, [r2, #0]
3418b3cc:	1e10      	subs	r0, r2, #0
3418b3ce:	bf18      	it	ne
3418b3d0:	2001      	movne	r0, #1
3418b3d2:	b002      	add	sp, #8
3418b3d4:	4770      	bx	lr
3418b3d6:	4610      	mov	r0, r2
3418b3d8:	e7fb      	b.n	3418b3d2 <__ascii_mbtowc+0x16>
3418b3da:	f06f 0001 	mvn.w	r0, #1
3418b3de:	e7f8      	b.n	3418b3d2 <__ascii_mbtowc+0x16>

3418b3e0 <__ascii_wctomb>:
3418b3e0:	4603      	mov	r3, r0
3418b3e2:	4608      	mov	r0, r1
3418b3e4:	b141      	cbz	r1, 3418b3f8 <__ascii_wctomb+0x18>
3418b3e6:	2aff      	cmp	r2, #255	@ 0xff
3418b3e8:	d904      	bls.n	3418b3f4 <__ascii_wctomb+0x14>
3418b3ea:	228a      	movs	r2, #138	@ 0x8a
3418b3ec:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b3f0:	601a      	str	r2, [r3, #0]
3418b3f2:	4770      	bx	lr
3418b3f4:	2001      	movs	r0, #1
3418b3f6:	700a      	strb	r2, [r1, #0]
3418b3f8:	4770      	bx	lr
	...

3418b3fc <fiprintf>:
3418b3fc:	b40e      	push	{r1, r2, r3}
3418b3fe:	b503      	push	{r0, r1, lr}
3418b400:	ab03      	add	r3, sp, #12
3418b402:	4601      	mov	r1, r0
3418b404:	4805      	ldr	r0, [pc, #20]	@ (3418b41c <fiprintf+0x20>)
3418b406:	f853 2b04 	ldr.w	r2, [r3], #4
3418b40a:	6800      	ldr	r0, [r0, #0]
3418b40c:	9301      	str	r3, [sp, #4]
3418b40e:	f7ff fd57 	bl	3418aec0 <_vfiprintf_r>
3418b412:	b002      	add	sp, #8
3418b414:	f85d eb04 	ldr.w	lr, [sp], #4
3418b418:	b003      	add	sp, #12
3418b41a:	4770      	bx	lr
3418b41c:	341c7f64 	.word	0x341c7f64

3418b420 <abort>:
3418b420:	2006      	movs	r0, #6
3418b422:	b508      	push	{r3, lr}
3418b424:	f000 f82c 	bl	3418b480 <raise>
3418b428:	2001      	movs	r0, #1
3418b42a:	f7fc fd95 	bl	34187f58 <_exit>

3418b42e <_raise_r>:
3418b42e:	291f      	cmp	r1, #31
3418b430:	b538      	push	{r3, r4, r5, lr}
3418b432:	4605      	mov	r5, r0
3418b434:	460c      	mov	r4, r1
3418b436:	d904      	bls.n	3418b442 <_raise_r+0x14>
3418b438:	2316      	movs	r3, #22
3418b43a:	6003      	str	r3, [r0, #0]
3418b43c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b440:	bd38      	pop	{r3, r4, r5, pc}
3418b442:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418b444:	b112      	cbz	r2, 3418b44c <_raise_r+0x1e>
3418b446:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418b44a:	b94b      	cbnz	r3, 3418b460 <_raise_r+0x32>
3418b44c:	4628      	mov	r0, r5
3418b44e:	f000 f831 	bl	3418b4b4 <_getpid_r>
3418b452:	4622      	mov	r2, r4
3418b454:	4601      	mov	r1, r0
3418b456:	4628      	mov	r0, r5
3418b458:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418b45c:	f000 b818 	b.w	3418b490 <_kill_r>
3418b460:	2b01      	cmp	r3, #1
3418b462:	d00a      	beq.n	3418b47a <_raise_r+0x4c>
3418b464:	1c59      	adds	r1, r3, #1
3418b466:	d103      	bne.n	3418b470 <_raise_r+0x42>
3418b468:	2316      	movs	r3, #22
3418b46a:	6003      	str	r3, [r0, #0]
3418b46c:	2001      	movs	r0, #1
3418b46e:	e7e7      	b.n	3418b440 <_raise_r+0x12>
3418b470:	2100      	movs	r1, #0
3418b472:	4620      	mov	r0, r4
3418b474:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418b478:	4798      	blx	r3
3418b47a:	2000      	movs	r0, #0
3418b47c:	e7e0      	b.n	3418b440 <_raise_r+0x12>
	...

3418b480 <raise>:
3418b480:	4b02      	ldr	r3, [pc, #8]	@ (3418b48c <raise+0xc>)
3418b482:	4601      	mov	r1, r0
3418b484:	6818      	ldr	r0, [r3, #0]
3418b486:	f7ff bfd2 	b.w	3418b42e <_raise_r>
3418b48a:	bf00      	nop
3418b48c:	341c7f64 	.word	0x341c7f64

3418b490 <_kill_r>:
3418b490:	b538      	push	{r3, r4, r5, lr}
3418b492:	2300      	movs	r3, #0
3418b494:	4d06      	ldr	r5, [pc, #24]	@ (3418b4b0 <_kill_r+0x20>)
3418b496:	4604      	mov	r4, r0
3418b498:	4608      	mov	r0, r1
3418b49a:	4611      	mov	r1, r2
3418b49c:	602b      	str	r3, [r5, #0]
3418b49e:	f7fc fd51 	bl	34187f44 <_kill>
3418b4a2:	1c43      	adds	r3, r0, #1
3418b4a4:	d102      	bne.n	3418b4ac <_kill_r+0x1c>
3418b4a6:	682b      	ldr	r3, [r5, #0]
3418b4a8:	b103      	cbz	r3, 3418b4ac <_kill_r+0x1c>
3418b4aa:	6023      	str	r3, [r4, #0]
3418b4ac:	bd38      	pop	{r3, r4, r5, pc}
3418b4ae:	bf00      	nop
3418b4b0:	341cc550 	.word	0x341cc550

3418b4b4 <_getpid_r>:
3418b4b4:	f7fc bd44 	b.w	34187f40 <_getpid>

3418b4b8 <_init>:
3418b4b8:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b4ba:	bf00      	nop
3418b4bc:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418b4be:	bc08      	pop	{r3}
3418b4c0:	469e      	mov	lr, r3
3418b4c2:	4770      	bx	lr

3418b4c4 <_fini>:
3418b4c4:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b4c6:	bf00      	nop
3418b4c8:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418b4ca:	bc08      	pop	{r3}
3418b4cc:	469e      	mov	lr, r3
3418b4ce:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

34193b60 <SECURE_SystemCoreClockUpdate>:
34193b60:	e97f e97f 	sg
34193b64:	f7f4 bbf8 	b.w	34188358 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
