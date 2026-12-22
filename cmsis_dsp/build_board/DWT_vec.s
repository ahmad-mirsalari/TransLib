
build_board/DWT.elf:     file format elf32-littlearm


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
34180768:	341c0540 	.word	0x341c0540
3418076c:	00000000 	.word	0x00000000
34180770:	3418bdd8 	.word	0x3418bdd8

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341c0544 	.word	0x341c0544
3418078c:	3418bdd8 	.word	0x3418bdd8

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
34180b58:	f009 f9d4 	bl	34189f04 <iprintf>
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
34180c78:	f009 f944 	bl	34189f04 <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f009 f936 	bl	34189f04 <iprintf>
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
34180dd4:	f009 f896 	bl	34189f04 <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f009 f88f 	bl	34189f04 <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f009 f882 	bl	34189f04 <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f009 f878 	bl	34189f04 <iprintf>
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
34180e48:	3418bdf0 	.word	0x3418bdf0
34180e4c:	3418bdf8 	.word	0x3418bdf8
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418be54 	.word	0x3418be54
34180e5c:	3418be70 	.word	0x3418be70
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341c0560 	.word	0x341c0560
34180e68:	3418be68 	.word	0x3418be68
34180e6c:	3418bf24 	.word	0x3418bf24
34180e70:	3418bf60 	.word	0x3418bf60
34180e74:	3418bf18 	.word	0x3418bf18

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f007 f8b2 	bl	34187ff0 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341c4160 	.word	0x341c4160

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f007 fcfa 	bl	34188894 <BSP_LED_On>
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
34180eb2:	f009 f96d 	bl	3418a190 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f009 f968 	bl	3418a190 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f001 fb23 	bl	3418250c <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f001 fb39 	bl	34182540 <HAL_PWREx_ControlVoltageScaling>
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
34180eea:	f001 fc87 	bl	341827fc <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f002 fb54 	bl	341835a0 <HAL_RCC_GetClockConfig>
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
34180f2a:	f001 fc67 	bl	341827fc <HAL_RCC_OscConfig>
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
34180f5e:	f002 f955 	bl	3418320c <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f002 f949 	bl	3418320c <HAL_RCC_ClockConfig>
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
3418106c:	f000 ffc4 	bl	34181ff8 <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f007 fbdb 	bl	34188830 <BSP_LED_Init>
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
3418109c:	f001 fa30 	bl	34182500 <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f001 f82b 	bl	3418210c <HAL_GPIO_Init>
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
341810de:	f007 f99f 	bl	34188420 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f007 fb1a 	bl	34188720 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f007 fb59 	bl	341887a8 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f007 faf3 	bl	341886e4 <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f008 ff67 	bl	34189fd4 <puts>
34181106:	f002 f831 	bl	3418316c <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f008 fef9 	bl	34189f04 <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f008 ff5c 	bl	34189fd4 <puts>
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
34181164:	341c4160 	.word	0x341c4160
34181168:	52001000 	.word	0x52001000
3418116c:	3418be80 	.word	0x3418be80
34181170:	3418be8c 	.word	0x3418be8c
34181174:	3418bea4 	.word	0x3418bea4

34181178 <prepare>:
34181178:	f44f 7280 	mov.w	r2, #256	@ 0x100
3418117c:	b508      	push	{r3, lr}
3418117e:	4924      	ldr	r1, [pc, #144]	@ (34181210 <prepare+0x98>)
34181180:	4824      	ldr	r0, [pc, #144]	@ (34181214 <prepare+0x9c>)
34181182:	f009 f892 	bl	3418a2aa <memcpy>
34181186:	4824      	ldr	r0, [pc, #144]	@ (34181218 <prepare+0xa0>)
34181188:	4924      	ldr	r1, [pc, #144]	@ (3418121c <prepare+0xa4>)
3418118a:	ed90 0907 	vldr.16	s0, [r0, #14]
3418118e:	edd1 0907 	vldr.16	s1, [r1, #14]
34181192:	ed90 1906 	vldr.16	s2, [r0, #12]
34181196:	edd1 1906 	vldr.16	s3, [r1, #12]
3418119a:	ed90 2905 	vldr.16	s4, [r0, #10]
3418119e:	edd1 2905 	vldr.16	s5, [r1, #10]
341811a2:	ed90 3904 	vldr.16	s6, [r0, #8]
341811a6:	edd1 3904 	vldr.16	s7, [r1, #8]
341811aa:	ed90 4903 	vldr.16	s8, [r0, #6]
341811ae:	edd1 4903 	vldr.16	s9, [r1, #6]
341811b2:	ed90 5902 	vldr.16	s10, [r0, #4]
341811b6:	edd1 5902 	vldr.16	s11, [r1, #4]
341811ba:	ed90 6901 	vldr.16	s12, [r0, #2]
341811be:	edd1 6901 	vldr.16	s13, [r1, #2]
341811c2:	ed90 7900 	vldr.16	s14, [r0]
341811c6:	edd1 7900 	vldr.16	s15, [r1]
341811ca:	4a15      	ldr	r2, [pc, #84]	@ (34181220 <prepare+0xa8>)
341811cc:	4b15      	ldr	r3, [pc, #84]	@ (34181224 <prepare+0xac>)
341811ce:	ed82 0900 	vstr.16	s0, [r2]
341811d2:	edc3 0900 	vstr.16	s1, [r3]
341811d6:	ed82 1901 	vstr.16	s2, [r2, #2]
341811da:	edc3 1901 	vstr.16	s3, [r3, #2]
341811de:	ed82 2902 	vstr.16	s4, [r2, #4]
341811e2:	edc3 2902 	vstr.16	s5, [r3, #4]
341811e6:	ed82 3903 	vstr.16	s6, [r2, #6]
341811ea:	edc3 3903 	vstr.16	s7, [r3, #6]
341811ee:	ed82 4904 	vstr.16	s8, [r2, #8]
341811f2:	edc3 4904 	vstr.16	s9, [r3, #8]
341811f6:	ed82 5905 	vstr.16	s10, [r2, #10]
341811fa:	edc3 5905 	vstr.16	s11, [r3, #10]
341811fe:	ed82 6906 	vstr.16	s12, [r2, #12]
34181202:	edc3 6906 	vstr.16	s13, [r3, #12]
34181206:	ed82 7907 	vstr.16	s14, [r2, #14]
3418120a:	edc3 7907 	vstr.16	s15, [r3, #14]
3418120e:	bd08      	pop	{r3, pc}
34181210:	341c0000 	.word	0x341c0000
34181214:	341c4490 	.word	0x341c4490
34181218:	341c0110 	.word	0x341c0110
3418121c:	341c0100 	.word	0x341c0100
34181220:	341c4340 	.word	0x341c4340
34181224:	341c4330 	.word	0x341c4330

34181228 <out>:
34181228:	4b03      	ldr	r3, [pc, #12]	@ (34181238 <out+0x10>)
3418122a:	eb03 0340 	add.w	r3, r3, r0, lsl #1
3418122e:	ed93 0900 	vldr.16	s0, [r3]
34181232:	eeb2 0a40 	vcvtb.f32.f16	s0, s0
34181236:	4770      	bx	lr
34181238:	341c4350 	.word	0x341c4350

3418123c <run_cmsis>:
3418123c:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181240:	f240 0300 	movw	r3, #0
34181244:	ed2d 8b02 	vpush	{d8}
34181248:	ee00 3910 	vmov.f16	s0, r3
3418124c:	2107      	movs	r1, #7
3418124e:	4829      	ldr	r0, [pc, #164]	@ (341812f4 <run_cmsis+0xb8>)
34181250:	f008 f91c 	bl	3418948c <arm_fill_f16>
34181254:	2280      	movs	r2, #128	@ 0x80
34181256:	4928      	ldr	r1, [pc, #160]	@ (341812f8 <run_cmsis+0xbc>)
34181258:	4828      	ldr	r0, [pc, #160]	@ (341812fc <run_cmsis+0xc0>)
3418125a:	f008 f8ed 	bl	34189438 <arm_copy_f16>
3418125e:	f240 0300 	movw	r3, #0
34181262:	f04f 0904 	mov.w	r9, #4
34181266:	f04f 089a 	mov.w	r8, #154	@ 0x9a
3418126a:	2680      	movs	r6, #128	@ 0x80
3418126c:	ee08 3910 	vmov.f16	s16, r3
34181270:	4b21      	ldr	r3, [pc, #132]	@ (341812f8 <run_cmsis+0xbc>)
34181272:	f1a3 070c 	sub.w	r7, r3, #12
34181276:	4630      	mov	r0, r6
34181278:	1df3      	adds	r3, r6, #7
3418127a:	4d21      	ldr	r5, [pc, #132]	@ (34181300 <run_cmsis+0xc4>)
3418127c:	085e      	lsrs	r6, r3, #1
3418127e:	eb07 0b86 	add.w	fp, r7, r6, lsl #2
34181282:	462c      	mov	r4, r5
34181284:	462f      	mov	r7, r5
34181286:	f023 0101 	bic.w	r1, r3, #1
3418128a:	eba8 0853 	sub.w	r8, r8, r3, lsr #1
3418128e:	f1c0 0301 	rsb	r3, r0, #1
34181292:	4419      	add	r1, r3
34181294:	4b18      	ldr	r3, [pc, #96]	@ (341812f8 <run_cmsis+0xbc>)
34181296:	eeb0 0a48 	vmov.f32	s0, s16
3418129a:	eb03 0040 	add.w	r0, r3, r0, lsl #1
3418129e:	f008 f8f5 	bl	3418948c <arm_fill_f16>
341812a2:	4b18      	ldr	r3, [pc, #96]	@ (34181304 <run_cmsis+0xc8>)
341812a4:	eb03 0a48 	add.w	sl, r3, r8, lsl #1
341812a8:	4653      	mov	r3, sl
341812aa:	4620      	mov	r0, r4
341812ac:	2208      	movs	r2, #8
341812ae:	4916      	ldr	r1, [pc, #88]	@ (34181308 <run_cmsis+0xcc>)
341812b0:	3404      	adds	r4, #4
341812b2:	f007 fe95 	bl	34188fe0 <arm_dot_prod_f16>
341812b6:	455c      	cmp	r4, fp
341812b8:	f10a 0a02 	add.w	sl, sl, #2
341812bc:	d1f4      	bne.n	341812a8 <run_cmsis+0x6c>
341812be:	4c11      	ldr	r4, [pc, #68]	@ (34181304 <run_cmsis+0xc8>)
341812c0:	eb04 0a46 	add.w	sl, r4, r6, lsl #1
341812c4:	4623      	mov	r3, r4
341812c6:	4628      	mov	r0, r5
341812c8:	2208      	movs	r2, #8
341812ca:	4910      	ldr	r1, [pc, #64]	@ (3418130c <run_cmsis+0xd0>)
341812cc:	3402      	adds	r4, #2
341812ce:	f007 fe87 	bl	34188fe0 <arm_dot_prod_f16>
341812d2:	45a2      	cmp	sl, r4
341812d4:	f105 0504 	add.w	r5, r5, #4
341812d8:	d1f4      	bne.n	341812c4 <run_cmsis+0x88>
341812da:	4632      	mov	r2, r6
341812dc:	4906      	ldr	r1, [pc, #24]	@ (341812f8 <run_cmsis+0xbc>)
341812de:	4809      	ldr	r0, [pc, #36]	@ (34181304 <run_cmsis+0xc8>)
341812e0:	f008 f8aa 	bl	34189438 <arm_copy_f16>
341812e4:	f1b9 0901 	subs.w	r9, r9, #1
341812e8:	d1c5      	bne.n	34181276 <run_cmsis+0x3a>
341812ea:	ecbd 8b02 	vpop	{d8}
341812ee:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
341812f2:	bf00      	nop
341812f4:	341c4200 	.word	0x341c4200
341812f8:	341c420e 	.word	0x341c420e
341812fc:	341c4490 	.word	0x341c4490
34181300:	341c4202 	.word	0x341c4202
34181304:	341c4350 	.word	0x341c4350
34181308:	341c4330 	.word	0x341c4330
3418130c:	341c4340 	.word	0x341c4340

34181310 <tl_dwt_f16>:
34181310:	2304      	movs	r3, #4
34181312:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181316:	249a      	movs	r4, #154	@ 0x9a
34181318:	b08b      	sub	sp, #44	@ 0x2c
3418131a:	9300      	str	r3, [sp, #0]
3418131c:	f240 0300 	movw	r3, #0
34181320:	4680      	mov	r8, r0
34181322:	468b      	mov	fp, r1
34181324:	46a4      	mov	ip, r4
34181326:	ee06 3990 	vmov.f16	s13, r3
3418132a:	4617      	mov	r7, r2
3418132c:	4bf3      	ldr	r3, [pc, #972]	@ (341816fc <tl_dwt_f16+0x3ec>)
3418132e:	f101 0208 	add.w	r2, r1, #8
34181332:	4ef3      	ldr	r6, [pc, #972]	@ (34181700 <tl_dwt_f16+0x3f0>)
34181334:	f100 0902 	add.w	r9, r0, #2
34181338:	f101 0a02 	add.w	sl, r1, #2
3418133c:	9208      	str	r2, [sp, #32]
3418133e:	1dfa      	adds	r2, r7, #7
34181340:	4638      	mov	r0, r7
34181342:	ebac 0c52 	sub.w	ip, ip, r2, lsr #1
34181346:	0857      	lsrs	r7, r2, #1
34181348:	ed98 6901 	vldr.16	s12, [r8, #2]
3418134c:	edd3 7900 	vldr.16	s15, [r3]
34181350:	edd6 5900 	vldr.16	s11, [r6]
34181354:	eeb0 7a66 	vmov.f32	s14, s13
34181358:	eea6 7927 	vfma.f16	s14, s12, s15
3418135c:	eef0 7a66 	vmov.f32	s15, s13
34181360:	ed93 5901 	vldr.16	s10, [r3, #2]
34181364:	eee6 7925 	vfma.f16	s15, s12, s11
34181368:	ed98 6900 	vldr.16	s12, [r8]
3418136c:	edd6 5901 	vldr.16	s11, [r6, #2]
34181370:	eee6 7925 	vfma.f16	s15, s12, s11
34181374:	eea6 7905 	vfma.f16	s14, s12, s10
34181378:	eb0b 014c 	add.w	r1, fp, ip, lsl #1
3418137c:	ed8b 7900 	vstr.16	s14, [fp]
34181380:	edc1 7900 	vstr.16	s15, [r1]
34181384:	ea4f 024c 	mov.w	r2, ip, lsl #1
34181388:	ed98 6903 	vldr.16	s12, [r8, #6]
3418138c:	edd3 7900 	vldr.16	s15, [r3]
34181390:	edd6 5900 	vldr.16	s11, [r6]
34181394:	eeb0 7a66 	vmov.f32	s14, s13
34181398:	eea6 7927 	vfma.f16	s14, s12, s15
3418139c:	eef0 7a66 	vmov.f32	s15, s13
341813a0:	ed93 5901 	vldr.16	s10, [r3, #2]
341813a4:	eee6 7925 	vfma.f16	s15, s12, s11
341813a8:	ed98 6902 	vldr.16	s12, [r8, #4]
341813ac:	edd6 5901 	vldr.16	s11, [r6, #2]
341813b0:	eea6 7905 	vfma.f16	s14, s12, s10
341813b4:	eee6 7925 	vfma.f16	s15, s12, s11
341813b8:	ed93 5902 	vldr.16	s10, [r3, #4]
341813bc:	ed98 6901 	vldr.16	s12, [r8, #2]
341813c0:	edd6 5902 	vldr.16	s11, [r6, #4]
341813c4:	eea6 7905 	vfma.f16	s14, s12, s10
341813c8:	eee6 7925 	vfma.f16	s15, s12, s11
341813cc:	ed93 5903 	vldr.16	s10, [r3, #6]
341813d0:	ed98 6900 	vldr.16	s12, [r8]
341813d4:	edd6 5903 	vldr.16	s11, [r6, #6]
341813d8:	eee6 7925 	vfma.f16	s15, s12, s11
341813dc:	eea6 7905 	vfma.f16	s14, s12, s10
341813e0:	ed8b 7901 	vstr.16	s14, [fp, #2]
341813e4:	edc1 7901 	vstr.16	s15, [r1, #2]
341813e8:	ed98 6905 	vldr.16	s12, [r8, #10]
341813ec:	edd3 7900 	vldr.16	s15, [r3]
341813f0:	edd6 5900 	vldr.16	s11, [r6]
341813f4:	eeb0 7a66 	vmov.f32	s14, s13
341813f8:	eea7 7986 	vfma.f16	s14, s15, s12
341813fc:	eef0 7a66 	vmov.f32	s15, s13
34181400:	ed93 5901 	vldr.16	s10, [r3, #2]
34181404:	eee6 7925 	vfma.f16	s15, s12, s11
34181408:	ed98 6904 	vldr.16	s12, [r8, #8]
3418140c:	edd6 5901 	vldr.16	s11, [r6, #2]
34181410:	eea6 7905 	vfma.f16	s14, s12, s10
34181414:	eee6 7925 	vfma.f16	s15, s12, s11
34181418:	ed93 5902 	vldr.16	s10, [r3, #4]
3418141c:	ed98 6903 	vldr.16	s12, [r8, #6]
34181420:	edd6 5902 	vldr.16	s11, [r6, #4]
34181424:	eea6 7905 	vfma.f16	s14, s12, s10
34181428:	eee6 7925 	vfma.f16	s15, s12, s11
3418142c:	ed93 5903 	vldr.16	s10, [r3, #6]
34181430:	ed98 6902 	vldr.16	s12, [r8, #4]
34181434:	edd6 5903 	vldr.16	s11, [r6, #6]
34181438:	eea6 7905 	vfma.f16	s14, s12, s10
3418143c:	eee6 7925 	vfma.f16	s15, s12, s11
34181440:	ed93 5904 	vldr.16	s10, [r3, #8]
34181444:	ed98 6901 	vldr.16	s12, [r8, #2]
34181448:	edd6 5904 	vldr.16	s11, [r6, #8]
3418144c:	eea6 7905 	vfma.f16	s14, s12, s10
34181450:	eee6 7925 	vfma.f16	s15, s12, s11
34181454:	ed93 5905 	vldr.16	s10, [r3, #10]
34181458:	ed98 6900 	vldr.16	s12, [r8]
3418145c:	edd6 5905 	vldr.16	s11, [r6, #10]
34181460:	eea6 7905 	vfma.f16	s14, s12, s10
34181464:	eee6 7925 	vfma.f16	s15, s12, s11
34181468:	2807      	cmp	r0, #7
3418146a:	ed8b 7902 	vstr.16	s14, [fp, #4]
3418146e:	edc1 7902 	vstr.16	s15, [r1, #4]
34181472:	f240 8217 	bls.w	341818a4 <tl_dwt_f16+0x594>
34181476:	3206      	adds	r2, #6
34181478:	f1a0 0408 	sub.w	r4, r0, #8
3418147c:	eb0b 0102 	add.w	r1, fp, r2
34181480:	9a08      	ldr	r2, [sp, #32]
34181482:	f024 0e01 	bic.w	lr, r4, #1
34181486:	4496      	add	lr, r2
34181488:	f10b 0506 	add.w	r5, fp, #6
3418148c:	ebae 0e05 	sub.w	lr, lr, r5
34181490:	f1ae 0e02 	sub.w	lr, lr, #2
34181494:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
34181498:	f10e 0e01 	add.w	lr, lr, #1
3418149c:	f04e e001 	dls	lr, lr
341814a0:	4642      	mov	r2, r8
341814a2:	0864      	lsrs	r4, r4, #1
341814a4:	9001      	str	r0, [sp, #4]
341814a6:	ed92 6907 	vldr.16	s12, [r2, #14]
341814aa:	edd3 7900 	vldr.16	s15, [r3]
341814ae:	edd6 5900 	vldr.16	s11, [r6]
341814b2:	eeb0 7a66 	vmov.f32	s14, s13
341814b6:	eea6 7927 	vfma.f16	s14, s12, s15
341814ba:	eef0 7a66 	vmov.f32	s15, s13
341814be:	ed93 5901 	vldr.16	s10, [r3, #2]
341814c2:	eee6 7925 	vfma.f16	s15, s12, s11
341814c6:	ed92 6906 	vldr.16	s12, [r2, #12]
341814ca:	edd6 5901 	vldr.16	s11, [r6, #2]
341814ce:	eea6 7905 	vfma.f16	s14, s12, s10
341814d2:	eee6 7925 	vfma.f16	s15, s12, s11
341814d6:	ed93 5902 	vldr.16	s10, [r3, #4]
341814da:	ed92 6905 	vldr.16	s12, [r2, #10]
341814de:	edd6 5902 	vldr.16	s11, [r6, #4]
341814e2:	eea6 7905 	vfma.f16	s14, s12, s10
341814e6:	eee6 7925 	vfma.f16	s15, s12, s11
341814ea:	ed93 5903 	vldr.16	s10, [r3, #6]
341814ee:	ed92 6904 	vldr.16	s12, [r2, #8]
341814f2:	edd6 5903 	vldr.16	s11, [r6, #6]
341814f6:	eea6 7905 	vfma.f16	s14, s12, s10
341814fa:	eee6 7925 	vfma.f16	s15, s12, s11
341814fe:	ed93 5904 	vldr.16	s10, [r3, #8]
34181502:	ed92 6903 	vldr.16	s12, [r2, #6]
34181506:	edd6 5904 	vldr.16	s11, [r6, #8]
3418150a:	eea6 7905 	vfma.f16	s14, s12, s10
3418150e:	eee6 7925 	vfma.f16	s15, s12, s11
34181512:	ed93 5905 	vldr.16	s10, [r3, #10]
34181516:	ed92 6902 	vldr.16	s12, [r2, #4]
3418151a:	edd6 5905 	vldr.16	s11, [r6, #10]
3418151e:	eea6 7905 	vfma.f16	s14, s12, s10
34181522:	eee6 7925 	vfma.f16	s15, s12, s11
34181526:	ed93 5906 	vldr.16	s10, [r3, #12]
3418152a:	ed92 6901 	vldr.16	s12, [r2, #2]
3418152e:	edd6 5906 	vldr.16	s11, [r6, #12]
34181532:	4610      	mov	r0, r2
34181534:	eea6 7905 	vfma.f16	s14, s12, s10
34181538:	eee6 7925 	vfma.f16	s15, s12, s11
3418153c:	ed93 5907 	vldr.16	s10, [r3, #14]
34181540:	ed90 6900 	vldr.16	s12, [r0]
34181544:	edd6 5907 	vldr.16	s11, [r6, #14]
34181548:	3204      	adds	r2, #4
3418154a:	4628      	mov	r0, r5
3418154c:	eea6 7905 	vfma.f16	s14, s12, s10
34181550:	eee6 7925 	vfma.f16	s15, s12, s11
34181554:	ed80 7900 	vstr.16	s14, [r0]
34181558:	4608      	mov	r0, r1
3418155a:	3502      	adds	r5, #2
3418155c:	edc0 7900 	vstr.16	s15, [r0]
34181560:	3102      	adds	r1, #2
34181562:	f00f c061 	le	lr, 341814a6 <tl_dwt_f16+0x196>
34181566:	9801      	ldr	r0, [sp, #4]
34181568:	3404      	adds	r4, #4
3418156a:	f100 4500 	add.w	r5, r0, #2147483648	@ 0x80000000
3418156e:	07c1      	lsls	r1, r0, #31
34181570:	f105 35ff 	add.w	r5, r5, #4294967295	@ 0xffffffff
34181574:	f100 80f4 	bmi.w	34181760 <tl_dwt_f16+0x450>
34181578:	eb08 0245 	add.w	r2, r8, r5, lsl #1
3418157c:	ed92 6900 	vldr.16	s12, [r2]
34181580:	edd3 7902 	vldr.16	s15, [r3, #4]
34181584:	edd6 5902 	vldr.16	s11, [r6, #4]
34181588:	0069      	lsls	r1, r5, #1
3418158a:	eeb0 7a66 	vmov.f32	s14, s13
3418158e:	eea6 7927 	vfma.f16	s14, s12, s15
34181592:	eef0 7a66 	vmov.f32	s15, s13
34181596:	1e88      	subs	r0, r1, #2
34181598:	9001      	str	r0, [sp, #4]
3418159a:	4440      	add	r0, r8
3418159c:	eee6 7925 	vfma.f16	s15, s12, s11
341815a0:	ed93 5903 	vldr.16	s10, [r3, #6]
341815a4:	edd6 5903 	vldr.16	s11, [r6, #6]
341815a8:	ed90 6900 	vldr.16	s12, [r0]
341815ac:	eb08 0001 	add.w	r0, r8, r1
341815b0:	eea6 7905 	vfma.f16	s14, s12, s10
341815b4:	eee6 7925 	vfma.f16	s15, s12, s11
341815b8:	ed93 5904 	vldr.16	s10, [r3, #8]
341815bc:	edd6 5904 	vldr.16	s11, [r6, #8]
341815c0:	ed10 6902 	vldr.16	s12, [r0, #-4]
341815c4:	eb08 0001 	add.w	r0, r8, r1
341815c8:	eea6 7905 	vfma.f16	s14, s12, s10
341815cc:	eee6 7925 	vfma.f16	s15, s12, s11
341815d0:	ed93 5905 	vldr.16	s10, [r3, #10]
341815d4:	ed10 6903 	vldr.16	s12, [r0, #-6]
341815d8:	edd6 5905 	vldr.16	s11, [r6, #10]
341815dc:	eea6 7905 	vfma.f16	s14, s12, s10
341815e0:	eee6 7925 	vfma.f16	s15, s12, s11
341815e4:	edd3 4906 	vldr.16	s9, [r3, #12]
341815e8:	ed52 5904 	vldr.16	s11, [r2, #-8]
341815ec:	ed96 5906 	vldr.16	s10, [r6, #12]
341815f0:	eee5 7985 	vfma.f16	s15, s11, s10
341815f4:	eea5 79a4 	vfma.f16	s14, s11, s9
341815f8:	ed12 6905 	vldr.16	s12, [r2, #-10]
341815fc:	ed93 5907 	vldr.16	s10, [r3, #14]
34181600:	edd6 5907 	vldr.16	s11, [r6, #14]
34181604:	eea6 7905 	vfma.f16	s14, s12, s10
34181608:	eee6 7925 	vfma.f16	s15, s12, s11
3418160c:	eb0c 0204 	add.w	r2, ip, r4
34181610:	0060      	lsls	r0, r4, #1
34181612:	eb0b 0444 	add.w	r4, fp, r4, lsl #1
34181616:	ed84 7900 	vstr.16	s14, [r4]
3418161a:	eb0b 0442 	add.w	r4, fp, r2, lsl #1
3418161e:	edc4 7900 	vstr.16	s15, [r4]
34181622:	eb08 0445 	add.w	r4, r8, r5, lsl #1
34181626:	ed94 6900 	vldr.16	s12, [r4]
3418162a:	edd3 7904 	vldr.16	s15, [r3, #8]
3418162e:	edd6 5904 	vldr.16	s11, [r6, #8]
34181632:	eeb0 7a66 	vmov.f32	s14, s13
34181636:	eea6 7927 	vfma.f16	s14, s12, s15
3418163a:	eef0 7a66 	vmov.f32	s15, s13
3418163e:	9c01      	ldr	r4, [sp, #4]
34181640:	eee6 7925 	vfma.f16	s15, s12, s11
34181644:	4444      	add	r4, r8
34181646:	ed94 6900 	vldr.16	s12, [r4]
3418164a:	edd3 4905 	vldr.16	s9, [r3, #10]
3418164e:	ed96 5905 	vldr.16	s10, [r6, #10]
34181652:	eb08 0401 	add.w	r4, r8, r1
34181656:	eea6 7924 	vfma.f16	s14, s12, s9
3418165a:	eee6 7905 	vfma.f16	s15, s12, s10
3418165e:	ed54 5902 	vldr.16	s11, [r4, #-4]
34181662:	edd3 4906 	vldr.16	s9, [r3, #12]
34181666:	ed96 5906 	vldr.16	s10, [r6, #12]
3418166a:	4441      	add	r1, r8
3418166c:	eee5 7985 	vfma.f16	s15, s11, s10
34181670:	eea5 79a4 	vfma.f16	s14, s11, s9
34181674:	ed11 6903 	vldr.16	s12, [r1, #-6]
34181678:	ed93 5907 	vldr.16	s10, [r3, #14]
3418167c:	edd6 5907 	vldr.16	s11, [r6, #14]
34181680:	eee6 7925 	vfma.f16	s15, s12, s11
34181684:	eea6 7905 	vfma.f16	s14, s12, s10
34181688:	eb0b 0100 	add.w	r1, fp, r0
3418168c:	eb0b 0042 	add.w	r0, fp, r2, lsl #1
34181690:	ed81 7901 	vstr.16	s14, [r1, #2]
34181694:	edc0 7901 	vstr.16	s15, [r0, #2]
34181698:	eb08 0045 	add.w	r0, r8, r5, lsl #1
3418169c:	edd0 5900 	vldr.16	s11, [r0]
341816a0:	edd3 7906 	vldr.16	s15, [r3, #12]
341816a4:	ed96 5906 	vldr.16	s10, [r6, #12]
341816a8:	eeb0 7a66 	vmov.f32	s14, s13
341816ac:	eea7 79a5 	vfma.f16	s14, s15, s11
341816b0:	eef0 7a66 	vmov.f32	s15, s13
341816b4:	9801      	ldr	r0, [sp, #4]
341816b6:	eee5 7925 	vfma.f16	s15, s10, s11
341816ba:	4440      	add	r0, r8
341816bc:	ed90 6900 	vldr.16	s12, [r0]
341816c0:	ed93 5907 	vldr.16	s10, [r3, #14]
341816c4:	edd6 5907 	vldr.16	s11, [r6, #14]
341816c8:	eea5 7906 	vfma.f16	s14, s10, s12
341816cc:	eee5 7986 	vfma.f16	s15, s11, s12
341816d0:	eb0b 0242 	add.w	r2, fp, r2, lsl #1
341816d4:	ed81 7902 	vstr.16	s14, [r1, #4]
341816d8:	edc2 7902 	vstr.16	s15, [r2, #4]
341816dc:	f027 0101 	bic.w	r1, r7, #1
341816e0:	f101 3eff 	add.w	lr, r1, #4294967295	@ 0xffffffff
341816e4:	1c48      	adds	r0, r1, #1
341816e6:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
341816ea:	2802      	cmp	r0, #2
341816ec:	f04f 0200 	mov.w	r2, #0
341816f0:	f10e 0e01 	add.w	lr, lr, #1
341816f4:	d331      	bcc.n	3418175a <tl_dwt_f16+0x44a>
341816f6:	b381      	cbz	r1, 3418175a <tl_dwt_f16+0x44a>
341816f8:	e004      	b.n	34181704 <tl_dwt_f16+0x3f4>
341816fa:	bf00      	nop
341816fc:	341c0110 	.word	0x341c0110
34181700:	341c0100 	.word	0x341c0100
34181704:	f04e e001 	dls	lr, lr
34181708:	eb0b 0142 	add.w	r1, fp, r2, lsl #1
3418170c:	ed91 7900 	vldr.16	s14, [r1]
34181710:	eb0a 0142 	add.w	r1, sl, r2, lsl #1
34181714:	edd1 7900 	vldr.16	s15, [r1]
34181718:	eb08 0142 	add.w	r1, r8, r2, lsl #1
3418171c:	ed81 7900 	vstr.16	s14, [r1]
34181720:	eb09 0142 	add.w	r1, r9, r2, lsl #1
34181724:	edc1 7900 	vstr.16	s15, [r1]
34181728:	3202      	adds	r2, #2
3418172a:	f00f c813 	le	lr, 34181708 <tl_dwt_f16+0x3f8>
3418172e:	07fa      	lsls	r2, r7, #31
34181730:	d50a      	bpl.n	34181748 <tl_dwt_f16+0x438>
34181732:	f107 4200 	add.w	r2, r7, #2147483648	@ 0x80000000
34181736:	3a01      	subs	r2, #1
34181738:	eb0b 0142 	add.w	r1, fp, r2, lsl #1
3418173c:	edd1 7900 	vldr.16	s15, [r1]
34181740:	eb08 0242 	add.w	r2, r8, r2, lsl #1
34181744:	edc2 7900 	vstr.16	s15, [r2]
34181748:	9a00      	ldr	r2, [sp, #0]
3418174a:	3a01      	subs	r2, #1
3418174c:	9200      	str	r2, [sp, #0]
3418174e:	f47f adf6 	bne.w	3418133e <tl_dwt_f16+0x2e>
34181752:	4610      	mov	r0, r2
34181754:	b00b      	add	sp, #44	@ 0x2c
34181756:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418175a:	f04f 0e01 	mov.w	lr, #1
3418175e:	e7d1      	b.n	34181704 <tl_dwt_f16+0x3f4>
34181760:	2007      	movs	r0, #7
34181762:	006a      	lsls	r2, r5, #1
34181764:	1e91      	subs	r1, r2, #2
34181766:	4441      	add	r1, r8
34181768:	9101      	str	r1, [sp, #4]
3418176a:	1f11      	subs	r1, r2, #4
3418176c:	4441      	add	r1, r8
3418176e:	9102      	str	r1, [sp, #8]
34181770:	1f91      	subs	r1, r2, #6
34181772:	4441      	add	r1, r8
34181774:	9103      	str	r1, [sp, #12]
34181776:	f1a2 0108 	sub.w	r1, r2, #8
3418177a:	4441      	add	r1, r8
3418177c:	9104      	str	r1, [sp, #16]
3418177e:	f1a2 010a 	sub.w	r1, r2, #10
34181782:	4441      	add	r1, r8
34181784:	9105      	str	r1, [sp, #20]
34181786:	f1a2 010c 	sub.w	r1, r2, #12
3418178a:	3a0e      	subs	r2, #14
3418178c:	4441      	add	r1, r8
3418178e:	4442      	add	r2, r8
34181790:	eb0c 0e04 	add.w	lr, ip, r4
34181794:	9106      	str	r1, [sp, #24]
34181796:	9207      	str	r2, [sp, #28]
34181798:	4947      	ldr	r1, [pc, #284]	@ (341818b8 <tl_dwt_f16+0x5a8>)
3418179a:	4a48      	ldr	r2, [pc, #288]	@ (341818bc <tl_dwt_f16+0x5ac>)
3418179c:	eb08 0545 	add.w	r5, r8, r5, lsl #1
341817a0:	eb0b 0444 	add.w	r4, fp, r4, lsl #1
341817a4:	eb0b 0e4e 	add.w	lr, fp, lr, lsl #1
341817a8:	9709      	str	r7, [sp, #36]	@ 0x24
341817aa:	ed95 6900 	vldr.16	s12, [r5]
341817ae:	edd1 7901 	vldr.16	s15, [r1, #2]
341817b2:	edd2 5901 	vldr.16	s11, [r2, #2]
341817b6:	eeb0 7a66 	vmov.f32	s14, s13
341817ba:	eea7 7986 	vfma.f16	s14, s15, s12
341817be:	eef0 7a66 	vmov.f32	s15, s13
341817c2:	2801      	cmp	r0, #1
341817c4:	eee5 7986 	vfma.f16	s15, s11, s12
341817c8:	d965      	bls.n	34181896 <tl_dwt_f16+0x586>
341817ca:	9f01      	ldr	r7, [sp, #4]
341817cc:	ed91 5902 	vldr.16	s10, [r1, #4]
341817d0:	ed97 6900 	vldr.16	s12, [r7]
341817d4:	edd2 5902 	vldr.16	s11, [r2, #4]
341817d8:	2802      	cmp	r0, #2
341817da:	eea5 7906 	vfma.f16	s14, s10, s12
341817de:	eee5 7986 	vfma.f16	s15, s11, s12
341817e2:	d04b      	beq.n	3418187c <tl_dwt_f16+0x56c>
341817e4:	9f02      	ldr	r7, [sp, #8]
341817e6:	ed91 5903 	vldr.16	s10, [r1, #6]
341817ea:	ed97 6900 	vldr.16	s12, [r7]
341817ee:	edd2 5903 	vldr.16	s11, [r2, #6]
341817f2:	2803      	cmp	r0, #3
341817f4:	eea5 7906 	vfma.f16	s14, s10, s12
341817f8:	eee5 7986 	vfma.f16	s15, s11, s12
341817fc:	d03e      	beq.n	3418187c <tl_dwt_f16+0x56c>
341817fe:	9f03      	ldr	r7, [sp, #12]
34181800:	ed91 5904 	vldr.16	s10, [r1, #8]
34181804:	ed97 6900 	vldr.16	s12, [r7]
34181808:	edd2 5904 	vldr.16	s11, [r2, #8]
3418180c:	2804      	cmp	r0, #4
3418180e:	eea5 7906 	vfma.f16	s14, s10, s12
34181812:	eee5 7986 	vfma.f16	s15, s11, s12
34181816:	d031      	beq.n	3418187c <tl_dwt_f16+0x56c>
34181818:	9f04      	ldr	r7, [sp, #16]
3418181a:	ed91 5905 	vldr.16	s10, [r1, #10]
3418181e:	ed97 6900 	vldr.16	s12, [r7]
34181822:	edd2 5905 	vldr.16	s11, [r2, #10]
34181826:	2805      	cmp	r0, #5
34181828:	eea5 7906 	vfma.f16	s14, s10, s12
3418182c:	eee5 7986 	vfma.f16	s15, s11, s12
34181830:	d024      	beq.n	3418187c <tl_dwt_f16+0x56c>
34181832:	9f05      	ldr	r7, [sp, #20]
34181834:	ed91 5906 	vldr.16	s10, [r1, #12]
34181838:	ed97 6900 	vldr.16	s12, [r7]
3418183c:	edd2 5906 	vldr.16	s11, [r2, #12]
34181840:	2806      	cmp	r0, #6
34181842:	eea5 7906 	vfma.f16	s14, s10, s12
34181846:	eee5 7986 	vfma.f16	s15, s11, s12
3418184a:	d017      	beq.n	3418187c <tl_dwt_f16+0x56c>
3418184c:	9f06      	ldr	r7, [sp, #24]
3418184e:	ed91 5907 	vldr.16	s10, [r1, #14]
34181852:	ed97 6900 	vldr.16	s12, [r7]
34181856:	edd2 5907 	vldr.16	s11, [r2, #14]
3418185a:	2807      	cmp	r0, #7
3418185c:	eea5 7906 	vfma.f16	s14, s10, s12
34181860:	eee5 7986 	vfma.f16	s15, s11, s12
34181864:	d00a      	beq.n	3418187c <tl_dwt_f16+0x56c>
34181866:	9f07      	ldr	r7, [sp, #28]
34181868:	ed91 5908 	vldr.16	s10, [r1, #16]
3418186c:	ed97 6900 	vldr.16	s12, [r7]
34181870:	edd2 5908 	vldr.16	s11, [r2, #16]
34181874:	eea6 7905 	vfma.f16	s14, s12, s10
34181878:	eee6 7925 	vfma.f16	s15, s12, s11
3418187c:	4627      	mov	r7, r4
3418187e:	ed87 7900 	vstr.16	s14, [r7]
34181882:	4677      	mov	r7, lr
34181884:	3402      	adds	r4, #2
34181886:	edc7 7900 	vstr.16	s15, [r7]
3418188a:	3104      	adds	r1, #4
3418188c:	f10e 0e02 	add.w	lr, lr, #2
34181890:	3204      	adds	r2, #4
34181892:	3802      	subs	r0, #2
34181894:	e789      	b.n	341817aa <tl_dwt_f16+0x49a>
34181896:	ed84 7900 	vstr.16	s14, [r4]
3418189a:	edce 7900 	vstr.16	s15, [lr]
3418189e:	d103      	bne.n	341818a8 <tl_dwt_f16+0x598>
341818a0:	9f09      	ldr	r7, [sp, #36]	@ 0x24
341818a2:	e71b      	b.n	341816dc <tl_dwt_f16+0x3cc>
341818a4:	2403      	movs	r4, #3
341818a6:	e660      	b.n	3418156a <tl_dwt_f16+0x25a>
341818a8:	f06f 0001 	mvn.w	r0, #1
341818ac:	3402      	adds	r4, #2
341818ae:	f10e 0e02 	add.w	lr, lr, #2
341818b2:	3104      	adds	r1, #4
341818b4:	3204      	adds	r2, #4
341818b6:	e778      	b.n	341817aa <tl_dwt_f16+0x49a>
341818b8:	341c0110 	.word	0x341c0110
341818bc:	341c0100 	.word	0x341c0100

341818c0 <run_translib>:
341818c0:	2280      	movs	r2, #128	@ 0x80
341818c2:	4902      	ldr	r1, [pc, #8]	@ (341818cc <run_translib+0xc>)
341818c4:	4802      	ldr	r0, [pc, #8]	@ (341818d0 <run_translib+0x10>)
341818c6:	f7ff bd23 	b.w	34181310 <tl_dwt_f16>
341818ca:	bf00      	nop
341818cc:	341c4350 	.word	0x341c4350
341818d0:	341c4490 	.word	0x341c4490

341818d4 <prepare>:
341818d4:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
341818d6:	f44f 7200 	mov.w	r2, #512	@ 0x200
341818da:	4916      	ldr	r1, [pc, #88]	@ (34181934 <prepare+0x60>)
341818dc:	4816      	ldr	r0, [pc, #88]	@ (34181938 <prepare+0x64>)
341818de:	f008 fce4 	bl	3418a2aa <memcpy>
341818e2:	4916      	ldr	r1, [pc, #88]	@ (3418193c <prepare+0x68>)
341818e4:	4a16      	ldr	r2, [pc, #88]	@ (34181940 <prepare+0x6c>)
341818e6:	6988      	ldr	r0, [r1, #24]
341818e8:	690f      	ldr	r7, [r1, #16]
341818ea:	6050      	str	r0, [r2, #4]
341818ec:	6948      	ldr	r0, [r1, #20]
341818ee:	4b15      	ldr	r3, [pc, #84]	@ (34181944 <prepare+0x70>)
341818f0:	6090      	str	r0, [r2, #8]
341818f2:	68c8      	ldr	r0, [r1, #12]
341818f4:	69cc      	ldr	r4, [r1, #28]
341818f6:	60d7      	str	r7, [r2, #12]
341818f8:	6110      	str	r0, [r2, #16]
341818fa:	684f      	ldr	r7, [r1, #4]
341818fc:	6888      	ldr	r0, [r1, #8]
341818fe:	6809      	ldr	r1, [r1, #0]
34181900:	69de      	ldr	r6, [r3, #28]
34181902:	699d      	ldr	r5, [r3, #24]
34181904:	f8d3 e010 	ldr.w	lr, [r3, #16]
34181908:	f8d3 c00c 	ldr.w	ip, [r3, #12]
3418190c:	6014      	str	r4, [r2, #0]
3418190e:	6150      	str	r0, [r2, #20]
34181910:	695c      	ldr	r4, [r3, #20]
34181912:	6898      	ldr	r0, [r3, #8]
34181914:	61d1      	str	r1, [r2, #28]
34181916:	6197      	str	r7, [r2, #24]
34181918:	6859      	ldr	r1, [r3, #4]
3418191a:	681a      	ldr	r2, [r3, #0]
3418191c:	4b0a      	ldr	r3, [pc, #40]	@ (34181948 <prepare+0x74>)
3418191e:	601e      	str	r6, [r3, #0]
34181920:	605d      	str	r5, [r3, #4]
34181922:	609c      	str	r4, [r3, #8]
34181924:	f8c3 e00c 	str.w	lr, [r3, #12]
34181928:	f8c3 c010 	str.w	ip, [r3, #16]
3418192c:	6158      	str	r0, [r3, #20]
3418192e:	6199      	str	r1, [r3, #24]
34181930:	61da      	str	r2, [r3, #28]
34181932:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
34181934:	341c0120 	.word	0x341c0120
34181938:	341c4f30 	.word	0x341c4f30
3418193c:	341c0340 	.word	0x341c0340
34181940:	341c4ca0 	.word	0x341c4ca0
34181944:	341c0320 	.word	0x341c0320
34181948:	341c4c80 	.word	0x341c4c80

3418194c <out>:
3418194c:	4b02      	ldr	r3, [pc, #8]	@ (34181958 <out+0xc>)
3418194e:	eb03 0380 	add.w	r3, r3, r0, lsl #2
34181952:	ed93 0a00 	vldr	s0, [r3]
34181956:	4770      	bx	lr
34181958:	341c4cc0 	.word	0x341c4cc0

3418195c <run_cmsis>:
3418195c:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181960:	ed2d 8b02 	vpush	{d8}
34181964:	2107      	movs	r1, #7
34181966:	ed9f 0a2f 	vldr	s0, [pc, #188]	@ 34181a24 <run_cmsis+0xc8>
3418196a:	482f      	ldr	r0, [pc, #188]	@ (34181a28 <run_cmsis+0xcc>)
3418196c:	b087      	sub	sp, #28
3418196e:	f007 fd99 	bl	341894a4 <arm_fill_f32>
34181972:	2280      	movs	r2, #128	@ 0x80
34181974:	492d      	ldr	r1, [pc, #180]	@ (34181a2c <run_cmsis+0xd0>)
34181976:	482e      	ldr	r0, [pc, #184]	@ (34181a30 <run_cmsis+0xd4>)
34181978:	f007 fd68 	bl	3418944c <arm_copy_f32>
3418197c:	f04f 0804 	mov.w	r8, #4
34181980:	279a      	movs	r7, #154	@ 0x9a
34181982:	2580      	movs	r5, #128	@ 0x80
34181984:	ed9f 8a27 	vldr	s16, [pc, #156]	@ 34181a24 <run_cmsis+0xc8>
34181988:	f8df a0a0 	ldr.w	sl, [pc, #160]	@ 34181a2c <run_cmsis+0xd0>
3418198c:	4e29      	ldr	r6, [pc, #164]	@ (34181a34 <run_cmsis+0xd8>)
3418198e:	f8df b0b8 	ldr.w	fp, [pc, #184]	@ 34181a48 <run_cmsis+0xec>
34181992:	f1aa 091c 	sub.w	r9, sl, #28
34181996:	4628      	mov	r0, r5
34181998:	1deb      	adds	r3, r5, #7
3418199a:	f023 0401 	bic.w	r4, r3, #1
3418199e:	f1c0 0101 	rsb	r1, r0, #1
341819a2:	eeb0 0a48 	vmov.f32	s0, s16
341819a6:	4421      	add	r1, r4
341819a8:	eb0a 0080 	add.w	r0, sl, r0, lsl #2
341819ac:	085d      	lsrs	r5, r3, #1
341819ae:	eba7 0753 	sub.w	r7, r7, r3, lsr #1
341819b2:	f007 fd77 	bl	341894a4 <arm_fill_f32>
341819b6:	2202      	movs	r2, #2
341819b8:	2108      	movs	r1, #8
341819ba:	4b1f      	ldr	r3, [pc, #124]	@ (34181a38 <run_cmsis+0xdc>)
341819bc:	e9cd 6400 	strd	r6, r4, [sp]
341819c0:	a803      	add	r0, sp, #12
341819c2:	f007 fd1d 	bl	34189400 <arm_fir_decimate_init_f32>
341819c6:	f8d9 c01c 	ldr.w	ip, [r9, #28]
341819ca:	4623      	mov	r3, r4
341819cc:	491b      	ldr	r1, [pc, #108]	@ (34181a3c <run_cmsis+0xe0>)
341819ce:	a803      	add	r0, sp, #12
341819d0:	eb0b 0287 	add.w	r2, fp, r7, lsl #2
341819d4:	f8c6 c018 	str.w	ip, [r6, #24]
341819d8:	f007 fb3a 	bl	34189050 <arm_fir_decimate_f32>
341819dc:	2202      	movs	r2, #2
341819de:	2108      	movs	r1, #8
341819e0:	4b17      	ldr	r3, [pc, #92]	@ (34181a40 <run_cmsis+0xe4>)
341819e2:	e9cd 6400 	strd	r6, r4, [sp]
341819e6:	a803      	add	r0, sp, #12
341819e8:	f007 fd0a 	bl	34189400 <arm_fir_decimate_init_f32>
341819ec:	f8d9 c01c 	ldr.w	ip, [r9, #28]
341819f0:	4623      	mov	r3, r4
341819f2:	4a14      	ldr	r2, [pc, #80]	@ (34181a44 <run_cmsis+0xe8>)
341819f4:	4911      	ldr	r1, [pc, #68]	@ (34181a3c <run_cmsis+0xe0>)
341819f6:	a803      	add	r0, sp, #12
341819f8:	f8c6 c018 	str.w	ip, [r6, #24]
341819fc:	f007 fb28 	bl	34189050 <arm_fir_decimate_f32>
34181a00:	462a      	mov	r2, r5
34181a02:	490a      	ldr	r1, [pc, #40]	@ (34181a2c <run_cmsis+0xd0>)
34181a04:	480f      	ldr	r0, [pc, #60]	@ (34181a44 <run_cmsis+0xe8>)
34181a06:	f007 fd21 	bl	3418944c <arm_copy_f32>
34181a0a:	f1b8 0801 	subs.w	r8, r8, #1
34181a0e:	d1c2      	bne.n	34181996 <run_cmsis+0x3a>
34181a10:	462a      	mov	r2, r5
34181a12:	490d      	ldr	r1, [pc, #52]	@ (34181a48 <run_cmsis+0xec>)
34181a14:	480b      	ldr	r0, [pc, #44]	@ (34181a44 <run_cmsis+0xe8>)
34181a16:	b007      	add	sp, #28
34181a18:	ecbd 8b02 	vpop	{d8}
34181a1c:	e8bd 4ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181a20:	f007 bd14 	b.w	3418944c <arm_copy_f32>
34181a24:	00000000 	.word	0x00000000
34181a28:	341c4a20 	.word	0x341c4a20
34181a2c:	341c4a3c 	.word	0x341c4a3c
34181a30:	341c4f30 	.word	0x341c4f30
34181a34:	341c47c0 	.word	0x341c47c0
34181a38:	341c4c80 	.word	0x341c4c80
34181a3c:	341c4a40 	.word	0x341c4a40
34181a40:	341c4ca0 	.word	0x341c4ca0
34181a44:	341c45a0 	.word	0x341c45a0
34181a48:	341c4cc0 	.word	0x341c4cc0

34181a4c <tl_dwt_f32>:
34181a4c:	2304      	movs	r3, #4
34181a4e:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181a52:	eddf 6ae7 	vldr	s13, [pc, #924]	@ 34181df0 <tl_dwt_f32+0x3a4>
34181a56:	279a      	movs	r7, #154	@ 0x9a
34181a58:	4681      	mov	r9, r0
34181a5a:	468a      	mov	sl, r1
34181a5c:	4693      	mov	fp, r2
34181a5e:	b089      	sub	sp, #36	@ 0x24
34181a60:	9301      	str	r3, [sp, #4]
34181a62:	f8df 8394 	ldr.w	r8, [pc, #916]	@ 34181df8 <tl_dwt_f32+0x3ac>
34181a66:	4be3      	ldr	r3, [pc, #908]	@ (34181df4 <tl_dwt_f32+0x3a8>)
34181a68:	f10b 0207 	add.w	r2, fp, #7
34181a6c:	465d      	mov	r5, fp
34181a6e:	eba7 0752 	sub.w	r7, r7, r2, lsr #1
34181a72:	ea4f 0b52 	mov.w	fp, r2, lsr #1
34181a76:	ed99 6a01 	vldr	s12, [r9, #4]
34181a7a:	edd3 7a00 	vldr	s15, [r3]
34181a7e:	edd8 5a00 	vldr	s11, [r8]
34181a82:	eeb0 7a66 	vmov.f32	s14, s13
34181a86:	eea6 7a27 	vfma.f32	s14, s12, s15
34181a8a:	eef0 7a66 	vmov.f32	s15, s13
34181a8e:	ed93 5a01 	vldr	s10, [r3, #4]
34181a92:	eee6 7a25 	vfma.f32	s15, s12, s11
34181a96:	ed99 6a00 	vldr	s12, [r9]
34181a9a:	edd8 5a01 	vldr	s11, [r8, #4]
34181a9e:	eee6 7a25 	vfma.f32	s15, s12, s11
34181aa2:	eea6 7a05 	vfma.f32	s14, s12, s10
34181aa6:	eb0a 0287 	add.w	r2, sl, r7, lsl #2
34181aaa:	ed8a 7a00 	vstr	s14, [sl]
34181aae:	edc2 7a00 	vstr	s15, [r2]
34181ab2:	00b9      	lsls	r1, r7, #2
34181ab4:	ed99 6a03 	vldr	s12, [r9, #12]
34181ab8:	edd3 7a00 	vldr	s15, [r3]
34181abc:	edd8 5a00 	vldr	s11, [r8]
34181ac0:	eeb0 7a66 	vmov.f32	s14, s13
34181ac4:	eea6 7a27 	vfma.f32	s14, s12, s15
34181ac8:	eef0 7a66 	vmov.f32	s15, s13
34181acc:	ed93 5a01 	vldr	s10, [r3, #4]
34181ad0:	eee6 7a25 	vfma.f32	s15, s12, s11
34181ad4:	ed99 6a02 	vldr	s12, [r9, #8]
34181ad8:	edd8 5a01 	vldr	s11, [r8, #4]
34181adc:	eea6 7a05 	vfma.f32	s14, s12, s10
34181ae0:	eee6 7a25 	vfma.f32	s15, s12, s11
34181ae4:	ed93 5a02 	vldr	s10, [r3, #8]
34181ae8:	ed99 6a01 	vldr	s12, [r9, #4]
34181aec:	edd8 5a02 	vldr	s11, [r8, #8]
34181af0:	eea6 7a05 	vfma.f32	s14, s12, s10
34181af4:	eee6 7a25 	vfma.f32	s15, s12, s11
34181af8:	ed93 5a03 	vldr	s10, [r3, #12]
34181afc:	ed99 6a00 	vldr	s12, [r9]
34181b00:	edd8 5a03 	vldr	s11, [r8, #12]
34181b04:	eee6 7a25 	vfma.f32	s15, s12, s11
34181b08:	eea6 7a05 	vfma.f32	s14, s12, s10
34181b0c:	ed8a 7a01 	vstr	s14, [sl, #4]
34181b10:	edc2 7a01 	vstr	s15, [r2, #4]
34181b14:	ed99 6a05 	vldr	s12, [r9, #20]
34181b18:	edd3 7a00 	vldr	s15, [r3]
34181b1c:	edd8 5a00 	vldr	s11, [r8]
34181b20:	eeb0 7a66 	vmov.f32	s14, s13
34181b24:	eea6 7a27 	vfma.f32	s14, s12, s15
34181b28:	eef0 7a66 	vmov.f32	s15, s13
34181b2c:	ed93 5a01 	vldr	s10, [r3, #4]
34181b30:	eee5 7a86 	vfma.f32	s15, s11, s12
34181b34:	ed99 6a04 	vldr	s12, [r9, #16]
34181b38:	edd8 5a01 	vldr	s11, [r8, #4]
34181b3c:	eea6 7a05 	vfma.f32	s14, s12, s10
34181b40:	eee6 7a25 	vfma.f32	s15, s12, s11
34181b44:	ed93 5a02 	vldr	s10, [r3, #8]
34181b48:	ed99 6a03 	vldr	s12, [r9, #12]
34181b4c:	edd8 5a02 	vldr	s11, [r8, #8]
34181b50:	eea6 7a05 	vfma.f32	s14, s12, s10
34181b54:	eee6 7a25 	vfma.f32	s15, s12, s11
34181b58:	ed93 5a03 	vldr	s10, [r3, #12]
34181b5c:	ed99 6a02 	vldr	s12, [r9, #8]
34181b60:	edd8 5a03 	vldr	s11, [r8, #12]
34181b64:	eea6 7a05 	vfma.f32	s14, s12, s10
34181b68:	eee6 7a25 	vfma.f32	s15, s12, s11
34181b6c:	ed93 5a04 	vldr	s10, [r3, #16]
34181b70:	ed99 6a01 	vldr	s12, [r9, #4]
34181b74:	edd8 5a04 	vldr	s11, [r8, #16]
34181b78:	eea6 7a05 	vfma.f32	s14, s12, s10
34181b7c:	eee6 7a25 	vfma.f32	s15, s12, s11
34181b80:	ed93 5a05 	vldr	s10, [r3, #20]
34181b84:	ed99 6a00 	vldr	s12, [r9]
34181b88:	edd8 5a05 	vldr	s11, [r8, #20]
34181b8c:	eea6 7a05 	vfma.f32	s14, s12, s10
34181b90:	eee6 7a25 	vfma.f32	s15, s12, s11
34181b94:	2d07      	cmp	r5, #7
34181b96:	ed8a 7a02 	vstr	s14, [sl, #8]
34181b9a:	edc2 7a02 	vstr	s15, [r2, #8]
34181b9e:	f240 81ee 	bls.w	34181f7e <tl_dwt_f32+0x532>
34181ba2:	f1a5 0e08 	sub.w	lr, r5, #8
34181ba6:	1c6c      	adds	r4, r5, #1
34181ba8:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
34181bac:	2c08      	cmp	r4, #8
34181bae:	f10e 0e01 	add.w	lr, lr, #1
34181bb2:	bf98      	it	ls
34181bb4:	f04f 0e01 	movls.w	lr, #1
34181bb8:	464a      	mov	r2, r9
34181bba:	f04e e001 	dls	lr, lr
34181bbe:	310c      	adds	r1, #12
34181bc0:	f10a 000c 	add.w	r0, sl, #12
34181bc4:	4451      	add	r1, sl
34181bc6:	ed92 6a07 	vldr	s12, [r2, #28]
34181bca:	edd3 7a00 	vldr	s15, [r3]
34181bce:	edd8 5a00 	vldr	s11, [r8]
34181bd2:	eeb0 7a66 	vmov.f32	s14, s13
34181bd6:	eea6 7a27 	vfma.f32	s14, s12, s15
34181bda:	eef0 7a66 	vmov.f32	s15, s13
34181bde:	ed93 5a01 	vldr	s10, [r3, #4]
34181be2:	eee6 7a25 	vfma.f32	s15, s12, s11
34181be6:	ed92 6a06 	vldr	s12, [r2, #24]
34181bea:	edd8 5a01 	vldr	s11, [r8, #4]
34181bee:	eea6 7a05 	vfma.f32	s14, s12, s10
34181bf2:	eee6 7a25 	vfma.f32	s15, s12, s11
34181bf6:	ed93 5a02 	vldr	s10, [r3, #8]
34181bfa:	ed92 6a05 	vldr	s12, [r2, #20]
34181bfe:	edd8 5a02 	vldr	s11, [r8, #8]
34181c02:	eea6 7a05 	vfma.f32	s14, s12, s10
34181c06:	eee6 7a25 	vfma.f32	s15, s12, s11
34181c0a:	ed93 5a03 	vldr	s10, [r3, #12]
34181c0e:	ed92 6a04 	vldr	s12, [r2, #16]
34181c12:	edd8 5a03 	vldr	s11, [r8, #12]
34181c16:	eea6 7a05 	vfma.f32	s14, s12, s10
34181c1a:	eee6 7a25 	vfma.f32	s15, s12, s11
34181c1e:	ed93 5a04 	vldr	s10, [r3, #16]
34181c22:	ed92 6a03 	vldr	s12, [r2, #12]
34181c26:	edd8 5a04 	vldr	s11, [r8, #16]
34181c2a:	eea6 7a05 	vfma.f32	s14, s12, s10
34181c2e:	eee6 7a25 	vfma.f32	s15, s12, s11
34181c32:	ed93 5a05 	vldr	s10, [r3, #20]
34181c36:	ed92 6a02 	vldr	s12, [r2, #8]
34181c3a:	edd8 5a05 	vldr	s11, [r8, #20]
34181c3e:	eea6 7a05 	vfma.f32	s14, s12, s10
34181c42:	eee6 7a25 	vfma.f32	s15, s12, s11
34181c46:	ed93 5a06 	vldr	s10, [r3, #24]
34181c4a:	ed92 6a01 	vldr	s12, [r2, #4]
34181c4e:	edd8 5a06 	vldr	s11, [r8, #24]
34181c52:	4614      	mov	r4, r2
34181c54:	eea6 7a05 	vfma.f32	s14, s12, s10
34181c58:	eee6 7a25 	vfma.f32	s15, s12, s11
34181c5c:	ed93 5a07 	vldr	s10, [r3, #28]
34181c60:	edd8 5a07 	vldr	s11, [r8, #28]
34181c64:	ed94 6a00 	vldr	s12, [r4]
34181c68:	3208      	adds	r2, #8
34181c6a:	eea6 7a05 	vfma.f32	s14, s12, s10
34181c6e:	eee6 7a25 	vfma.f32	s15, s12, s11
34181c72:	eca0 7a01 	vstmia	r0!, {s14}
34181c76:	ece1 7a01 	vstmia	r1!, {s15}
34181c7a:	f00f c05d 	le	lr, 34181bc6 <tl_dwt_f32+0x17a>
34181c7e:	f1a5 0008 	sub.w	r0, r5, #8
34181c82:	0840      	lsrs	r0, r0, #1
34181c84:	3004      	adds	r0, #4
34181c86:	f105 4480 	add.w	r4, r5, #1073741824	@ 0x40000000
34181c8a:	07ea      	lsls	r2, r5, #31
34181c8c:	f104 34ff 	add.w	r4, r4, #4294967295	@ 0xffffffff
34181c90:	f100 80d5 	bmi.w	34181e3e <tl_dwt_f32+0x3f2>
34181c94:	00a2      	lsls	r2, r4, #2
34181c96:	eb09 0484 	add.w	r4, r9, r4, lsl #2
34181c9a:	ed94 6a00 	vldr	s12, [r4]
34181c9e:	edd3 7a02 	vldr	s15, [r3, #8]
34181ca2:	edd8 5a02 	vldr	s11, [r8, #8]
34181ca6:	eeb0 7a66 	vmov.f32	s14, s13
34181caa:	4615      	mov	r5, r2
34181cac:	eea6 7a27 	vfma.f32	s14, s12, s15
34181cb0:	eef0 7a66 	vmov.f32	s15, s13
34181cb4:	444d      	add	r5, r9
34181cb6:	eee6 7a25 	vfma.f32	s15, s12, s11
34181cba:	ed93 5a03 	vldr	s10, [r3, #12]
34181cbe:	edd8 5a03 	vldr	s11, [r8, #12]
34181cc2:	ed15 6a01 	vldr	s12, [r5, #-4]
34181cc6:	4616      	mov	r6, r2
34181cc8:	444e      	add	r6, r9
34181cca:	eea6 7a05 	vfma.f32	s14, s12, s10
34181cce:	eee6 7a25 	vfma.f32	s15, s12, s11
34181cd2:	ed93 5a04 	vldr	s10, [r3, #16]
34181cd6:	edd8 5a04 	vldr	s11, [r8, #16]
34181cda:	ed16 6a02 	vldr	s12, [r6, #-8]
34181cde:	eb09 0102 	add.w	r1, r9, r2
34181ce2:	eea6 7a05 	vfma.f32	s14, s12, s10
34181ce6:	eee6 7a25 	vfma.f32	s15, s12, s11
34181cea:	ed93 5a05 	vldr	s10, [r3, #20]
34181cee:	ed11 6a03 	vldr	s12, [r1, #-12]
34181cf2:	edd8 5a05 	vldr	s11, [r8, #20]
34181cf6:	eea6 7a05 	vfma.f32	s14, s12, s10
34181cfa:	eee6 7a25 	vfma.f32	s15, s12, s11
34181cfe:	ed93 5a06 	vldr	s10, [r3, #24]
34181d02:	ed14 6a04 	vldr	s12, [r4, #-16]
34181d06:	edd8 5a06 	vldr	s11, [r8, #24]
34181d0a:	eea6 7a05 	vfma.f32	s14, s12, s10
34181d0e:	eee6 7a25 	vfma.f32	s15, s12, s11
34181d12:	ed93 5a07 	vldr	s10, [r3, #28]
34181d16:	ed14 6a05 	vldr	s12, [r4, #-20]	@ 0xffffffec
34181d1a:	edd8 5a07 	vldr	s11, [r8, #28]
34181d1e:	eee6 7a25 	vfma.f32	s15, s12, s11
34181d22:	eea6 7a05 	vfma.f32	s14, s12, s10
34181d26:	183a      	adds	r2, r7, r0
34181d28:	eb0a 0c82 	add.w	ip, sl, r2, lsl #2
34181d2c:	eb0a 0080 	add.w	r0, sl, r0, lsl #2
34181d30:	ed80 7a00 	vstr	s14, [r0]
34181d34:	edcc 7a00 	vstr	s15, [ip]
34181d38:	ed94 6a00 	vldr	s12, [r4]
34181d3c:	edd3 7a04 	vldr	s15, [r3, #16]
34181d40:	edd8 5a04 	vldr	s11, [r8, #16]
34181d44:	eeb0 7a66 	vmov.f32	s14, s13
34181d48:	eea6 7a27 	vfma.f32	s14, s12, s15
34181d4c:	eef0 7a66 	vmov.f32	s15, s13
34181d50:	edd3 4a05 	vldr	s9, [r3, #20]
34181d54:	eee6 7a25 	vfma.f32	s15, s12, s11
34181d58:	ed98 5a05 	vldr	s10, [r8, #20]
34181d5c:	ed15 6a01 	vldr	s12, [r5, #-4]
34181d60:	eea6 7a24 	vfma.f32	s14, s12, s9
34181d64:	eee6 7a05 	vfma.f32	s15, s12, s10
34181d68:	ed56 5a02 	vldr	s11, [r6, #-8]
34181d6c:	edd3 4a06 	vldr	s9, [r3, #24]
34181d70:	ed98 5a06 	vldr	s10, [r8, #24]
34181d74:	eee5 7a85 	vfma.f32	s15, s11, s10
34181d78:	eea5 7aa4 	vfma.f32	s14, s11, s9
34181d7c:	ed11 6a03 	vldr	s12, [r1, #-12]
34181d80:	ed93 5a07 	vldr	s10, [r3, #28]
34181d84:	edd8 5a07 	vldr	s11, [r8, #28]
34181d88:	eee6 7a25 	vfma.f32	s15, s12, s11
34181d8c:	eea6 7a05 	vfma.f32	s14, s12, s10
34181d90:	ed80 7a01 	vstr	s14, [r0, #4]
34181d94:	edcc 7a01 	vstr	s15, [ip, #4]
34181d98:	ed94 6a00 	vldr	s12, [r4]
34181d9c:	edd3 7a06 	vldr	s15, [r3, #24]
34181da0:	edd8 5a06 	vldr	s11, [r8, #24]
34181da4:	eeb0 7a66 	vmov.f32	s14, s13
34181da8:	eea7 7a86 	vfma.f32	s14, s15, s12
34181dac:	eef0 7a66 	vmov.f32	s15, s13
34181db0:	ed93 5a07 	vldr	s10, [r3, #28]
34181db4:	eee5 7a86 	vfma.f32	s15, s11, s12
34181db8:	ed15 6a01 	vldr	s12, [r5, #-4]
34181dbc:	edd8 5a07 	vldr	s11, [r8, #28]
34181dc0:	eea5 7a06 	vfma.f32	s14, s10, s12
34181dc4:	eee5 7a86 	vfma.f32	s15, s11, s12
34181dc8:	ed80 7a02 	vstr	s14, [r0, #8]
34181dcc:	edcc 7a02 	vstr	s15, [ip, #8]
34181dd0:	f02b 0001 	bic.w	r0, fp, #1
34181dd4:	f100 3eff 	add.w	lr, r0, #4294967295	@ 0xffffffff
34181dd8:	1c44      	adds	r4, r0, #1
34181dda:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
34181dde:	2c02      	cmp	r4, #2
34181de0:	4651      	mov	r1, sl
34181de2:	464a      	mov	r2, r9
34181de4:	f10e 0e01 	add.w	lr, lr, #1
34181de8:	d326      	bcc.n	34181e38 <tl_dwt_f32+0x3ec>
34181dea:	b328      	cbz	r0, 34181e38 <tl_dwt_f32+0x3ec>
34181dec:	e006      	b.n	34181dfc <tl_dwt_f32+0x3b0>
34181dee:	bf00      	nop
34181df0:	00000000 	.word	0x00000000
34181df4:	341c0340 	.word	0x341c0340
34181df8:	341c0320 	.word	0x341c0320
34181dfc:	f04e e001 	dls	lr, lr
34181e00:	680c      	ldr	r4, [r1, #0]
34181e02:	6848      	ldr	r0, [r1, #4]
34181e04:	6014      	str	r4, [r2, #0]
34181e06:	6050      	str	r0, [r2, #4]
34181e08:	3108      	adds	r1, #8
34181e0a:	3208      	adds	r2, #8
34181e0c:	f00f c009 	le	lr, 34181e00 <tl_dwt_f32+0x3b4>
34181e10:	f01b 0f01 	tst.w	fp, #1
34181e14:	d007      	beq.n	34181e26 <tl_dwt_f32+0x3da>
34181e16:	eb0a 018b 	add.w	r1, sl, fp, lsl #2
34181e1a:	f851 1c04 	ldr.w	r1, [r1, #-4]
34181e1e:	eb09 028b 	add.w	r2, r9, fp, lsl #2
34181e22:	f842 1c04 	str.w	r1, [r2, #-4]
34181e26:	9a01      	ldr	r2, [sp, #4]
34181e28:	3a01      	subs	r2, #1
34181e2a:	9201      	str	r2, [sp, #4]
34181e2c:	f47f ae1c 	bne.w	34181a68 <tl_dwt_f32+0x1c>
34181e30:	4610      	mov	r0, r2
34181e32:	b009      	add	sp, #36	@ 0x24
34181e34:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34181e38:	f04f 0e01 	mov.w	lr, #1
34181e3c:	e7de      	b.n	34181dfc <tl_dwt_f32+0x3b0>
34181e3e:	2107      	movs	r1, #7
34181e40:	00a6      	lsls	r6, r4, #2
34181e42:	f1a6 0e08 	sub.w	lr, r6, #8
34181e46:	eb09 020e 	add.w	r2, r9, lr
34181e4a:	f1a6 0e0c 	sub.w	lr, r6, #12
34181e4e:	9202      	str	r2, [sp, #8]
34181e50:	eb09 020e 	add.w	r2, r9, lr
34181e54:	f1a6 0e10 	sub.w	lr, r6, #16
34181e58:	9203      	str	r2, [sp, #12]
34181e5a:	eb09 020e 	add.w	r2, r9, lr
34181e5e:	f1a6 0e14 	sub.w	lr, r6, #20
34181e62:	f1a6 0c04 	sub.w	ip, r6, #4
34181e66:	9204      	str	r2, [sp, #16]
34181e68:	eb09 020e 	add.w	r2, r9, lr
34181e6c:	f1a6 0e18 	sub.w	lr, r6, #24
34181e70:	3e1c      	subs	r6, #28
34181e72:	9205      	str	r2, [sp, #20]
34181e74:	eb09 0206 	add.w	r2, r9, r6
34181e78:	183d      	adds	r5, r7, r0
34181e7a:	9206      	str	r2, [sp, #24]
34181e7c:	4e44      	ldr	r6, [pc, #272]	@ (34181f90 <tl_dwt_f32+0x544>)
34181e7e:	4a45      	ldr	r2, [pc, #276]	@ (34181f94 <tl_dwt_f32+0x548>)
34181e80:	eb09 0484 	add.w	r4, r9, r4, lsl #2
34181e84:	eb0a 0080 	add.w	r0, sl, r0, lsl #2
34181e88:	eb0a 0585 	add.w	r5, sl, r5, lsl #2
34181e8c:	44cc      	add	ip, r9
34181e8e:	44ce      	add	lr, r9
34181e90:	9707      	str	r7, [sp, #28]
34181e92:	ed94 6a00 	vldr	s12, [r4]
34181e96:	edd2 7a01 	vldr	s15, [r2, #4]
34181e9a:	edd6 5a01 	vldr	s11, [r6, #4]
34181e9e:	eeb0 7a66 	vmov.f32	s14, s13
34181ea2:	eea7 7a86 	vfma.f32	s14, s15, s12
34181ea6:	eef0 7a66 	vmov.f32	s15, s13
34181eaa:	2901      	cmp	r1, #1
34181eac:	eee5 7a86 	vfma.f32	s15, s11, s12
34181eb0:	d95e      	bls.n	34181f70 <tl_dwt_f32+0x524>
34181eb2:	ed9c 6a00 	vldr	s12, [ip]
34181eb6:	ed92 5a02 	vldr	s10, [r2, #8]
34181eba:	edd6 5a02 	vldr	s11, [r6, #8]
34181ebe:	2902      	cmp	r1, #2
34181ec0:	eea5 7a06 	vfma.f32	s14, s10, s12
34181ec4:	eee5 7a86 	vfma.f32	s15, s11, s12
34181ec8:	d04a      	beq.n	34181f60 <tl_dwt_f32+0x514>
34181eca:	9f02      	ldr	r7, [sp, #8]
34181ecc:	ed92 5a03 	vldr	s10, [r2, #12]
34181ed0:	ed97 6a00 	vldr	s12, [r7]
34181ed4:	edd6 5a03 	vldr	s11, [r6, #12]
34181ed8:	2903      	cmp	r1, #3
34181eda:	eea5 7a06 	vfma.f32	s14, s10, s12
34181ede:	eee5 7a86 	vfma.f32	s15, s11, s12
34181ee2:	d03d      	beq.n	34181f60 <tl_dwt_f32+0x514>
34181ee4:	9f03      	ldr	r7, [sp, #12]
34181ee6:	ed92 5a04 	vldr	s10, [r2, #16]
34181eea:	ed97 6a00 	vldr	s12, [r7]
34181eee:	edd6 5a04 	vldr	s11, [r6, #16]
34181ef2:	2904      	cmp	r1, #4
34181ef4:	eea5 7a06 	vfma.f32	s14, s10, s12
34181ef8:	eee5 7a86 	vfma.f32	s15, s11, s12
34181efc:	d030      	beq.n	34181f60 <tl_dwt_f32+0x514>
34181efe:	9f04      	ldr	r7, [sp, #16]
34181f00:	ed92 5a05 	vldr	s10, [r2, #20]
34181f04:	ed97 6a00 	vldr	s12, [r7]
34181f08:	edd6 5a05 	vldr	s11, [r6, #20]
34181f0c:	2905      	cmp	r1, #5
34181f0e:	eea5 7a06 	vfma.f32	s14, s10, s12
34181f12:	eee5 7a86 	vfma.f32	s15, s11, s12
34181f16:	d023      	beq.n	34181f60 <tl_dwt_f32+0x514>
34181f18:	9f05      	ldr	r7, [sp, #20]
34181f1a:	ed92 5a06 	vldr	s10, [r2, #24]
34181f1e:	ed97 6a00 	vldr	s12, [r7]
34181f22:	edd6 5a06 	vldr	s11, [r6, #24]
34181f26:	2906      	cmp	r1, #6
34181f28:	eea5 7a06 	vfma.f32	s14, s10, s12
34181f2c:	eee5 7a86 	vfma.f32	s15, s11, s12
34181f30:	d016      	beq.n	34181f60 <tl_dwt_f32+0x514>
34181f32:	ed9e 6a00 	vldr	s12, [lr]
34181f36:	ed92 5a07 	vldr	s10, [r2, #28]
34181f3a:	edd6 5a07 	vldr	s11, [r6, #28]
34181f3e:	2907      	cmp	r1, #7
34181f40:	eea5 7a06 	vfma.f32	s14, s10, s12
34181f44:	eee5 7a86 	vfma.f32	s15, s11, s12
34181f48:	d00a      	beq.n	34181f60 <tl_dwt_f32+0x514>
34181f4a:	9f06      	ldr	r7, [sp, #24]
34181f4c:	ed92 5a08 	vldr	s10, [r2, #32]
34181f50:	ed97 6a00 	vldr	s12, [r7]
34181f54:	edd6 5a08 	vldr	s11, [r6, #32]
34181f58:	eea6 7a05 	vfma.f32	s14, s12, s10
34181f5c:	eee6 7a25 	vfma.f32	s15, s12, s11
34181f60:	eca0 7a01 	vstmia	r0!, {s14}
34181f64:	3208      	adds	r2, #8
34181f66:	ece5 7a01 	vstmia	r5!, {s15}
34181f6a:	3608      	adds	r6, #8
34181f6c:	3902      	subs	r1, #2
34181f6e:	e790      	b.n	34181e92 <tl_dwt_f32+0x446>
34181f70:	ed80 7a00 	vstr	s14, [r0]
34181f74:	edc5 7a00 	vstr	s15, [r5]
34181f78:	d103      	bne.n	34181f82 <tl_dwt_f32+0x536>
34181f7a:	9f07      	ldr	r7, [sp, #28]
34181f7c:	e728      	b.n	34181dd0 <tl_dwt_f32+0x384>
34181f7e:	2003      	movs	r0, #3
34181f80:	e681      	b.n	34181c86 <tl_dwt_f32+0x23a>
34181f82:	f06f 0101 	mvn.w	r1, #1
34181f86:	3004      	adds	r0, #4
34181f88:	3504      	adds	r5, #4
34181f8a:	3208      	adds	r2, #8
34181f8c:	3608      	adds	r6, #8
34181f8e:	e780      	b.n	34181e92 <tl_dwt_f32+0x446>
34181f90:	341c0320 	.word	0x341c0320
34181f94:	341c0340 	.word	0x341c0340

34181f98 <run_translib>:
34181f98:	2280      	movs	r2, #128	@ 0x80
34181f9a:	4902      	ldr	r1, [pc, #8]	@ (34181fa4 <run_translib+0xc>)
34181f9c:	4802      	ldr	r0, [pc, #8]	@ (34181fa8 <run_translib+0x10>)
34181f9e:	f7ff bd55 	b.w	34181a4c <tl_dwt_f32>
34181fa2:	bf00      	nop
34181fa4:	341c4cc0 	.word	0x341c4cc0
34181fa8:	341c4f30 	.word	0x341c4f30

34181fac <HAL_InitTick>:
34181fac:	b538      	push	{r3, r4, r5, lr}
34181fae:	4b0f      	ldr	r3, [pc, #60]	@ (34181fec <HAL_InitTick+0x40>)
34181fb0:	781b      	ldrb	r3, [r3, #0]
34181fb2:	b90b      	cbnz	r3, 34181fb8 <HAL_InitTick+0xc>
34181fb4:	2001      	movs	r0, #1
34181fb6:	bd38      	pop	{r3, r4, r5, pc}
34181fb8:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
34181fbc:	fbb2 f3f3 	udiv	r3, r2, r3
34181fc0:	490b      	ldr	r1, [pc, #44]	@ (34181ff0 <HAL_InitTick+0x44>)
34181fc2:	4605      	mov	r5, r0
34181fc4:	6808      	ldr	r0, [r1, #0]
34181fc6:	fbb0 f0f3 	udiv	r0, r0, r3
34181fca:	f000 f885 	bl	341820d8 <HAL_SYSTICK_Config>
34181fce:	4604      	mov	r4, r0
34181fd0:	2800      	cmp	r0, #0
34181fd2:	d1ef      	bne.n	34181fb4 <HAL_InitTick+0x8>
34181fd4:	2d0f      	cmp	r5, #15
34181fd6:	d8ed      	bhi.n	34181fb4 <HAL_InitTick+0x8>
34181fd8:	4602      	mov	r2, r0
34181fda:	4629      	mov	r1, r5
34181fdc:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34181fe0:	f000 f840 	bl	34182064 <HAL_NVIC_SetPriority>
34181fe4:	4b03      	ldr	r3, [pc, #12]	@ (34181ff4 <HAL_InitTick+0x48>)
34181fe6:	4620      	mov	r0, r4
34181fe8:	601d      	str	r5, [r3, #0]
34181fea:	bd38      	pop	{r3, r4, r5, pc}
34181fec:	341c0360 	.word	0x341c0360
34181ff0:	341c0368 	.word	0x341c0368
34181ff4:	341c0364 	.word	0x341c0364

34181ff8 <HAL_Init>:
34181ff8:	2003      	movs	r0, #3
34181ffa:	b510      	push	{r4, lr}
34181ffc:	f000 f820 	bl	34182040 <HAL_NVIC_SetPriorityGrouping>
34182000:	f006 fdd4 	bl	34188bac <SystemCoreClockUpdate>
34182004:	200f      	movs	r0, #15
34182006:	f7ff ffd1 	bl	34181fac <HAL_InitTick>
3418200a:	b110      	cbz	r0, 34182012 <HAL_Init+0x1a>
3418200c:	2401      	movs	r4, #1
3418200e:	4620      	mov	r0, r4
34182010:	bd10      	pop	{r4, pc}
34182012:	4604      	mov	r4, r0
34182014:	f006 fc4e 	bl	341888b4 <HAL_MspInit>
34182018:	4620      	mov	r0, r4
3418201a:	bd10      	pop	{r4, pc}

3418201c <HAL_IncTick>:
3418201c:	4a03      	ldr	r2, [pc, #12]	@ (3418202c <HAL_IncTick+0x10>)
3418201e:	4b04      	ldr	r3, [pc, #16]	@ (34182030 <HAL_IncTick+0x14>)
34182020:	6811      	ldr	r1, [r2, #0]
34182022:	781b      	ldrb	r3, [r3, #0]
34182024:	440b      	add	r3, r1
34182026:	6013      	str	r3, [r2, #0]
34182028:	4770      	bx	lr
3418202a:	bf00      	nop
3418202c:	341c5150 	.word	0x341c5150
34182030:	341c0360 	.word	0x341c0360

34182034 <HAL_GetTick>:
34182034:	4b01      	ldr	r3, [pc, #4]	@ (3418203c <HAL_GetTick+0x8>)
34182036:	6818      	ldr	r0, [r3, #0]
34182038:	4770      	bx	lr
3418203a:	bf00      	nop
3418203c:	341c5150 	.word	0x341c5150

34182040 <HAL_NVIC_SetPriorityGrouping>:
34182040:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
34182044:	4906      	ldr	r1, [pc, #24]	@ (34182060 <HAL_NVIC_SetPriorityGrouping+0x20>)
34182046:	0203      	lsls	r3, r0, #8
34182048:	68ca      	ldr	r2, [r1, #12]
3418204a:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
3418204e:	ea02 020c 	and.w	r2, r2, ip
34182052:	4313      	orrs	r3, r2
34182054:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
34182058:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
3418205c:	60cb      	str	r3, [r1, #12]
3418205e:	4770      	bx	lr
34182060:	e000ed00 	.word	0xe000ed00

34182064 <HAL_NVIC_SetPriority>:
34182064:	4b1a      	ldr	r3, [pc, #104]	@ (341820d0 <HAL_NVIC_SetPriority+0x6c>)
34182066:	b510      	push	{r4, lr}
34182068:	68db      	ldr	r3, [r3, #12]
3418206a:	f3c3 2302 	ubfx	r3, r3, #8, #3
3418206e:	f1c3 0e07 	rsb	lr, r3, #7
34182072:	f1be 0f04 	cmp.w	lr, #4
34182076:	f103 0404 	add.w	r4, r3, #4
3418207a:	bf28      	it	cs
3418207c:	f04f 0e04 	movcs.w	lr, #4
34182080:	2c06      	cmp	r4, #6
34182082:	d91b      	bls.n	341820bc <HAL_NVIC_SetPriority+0x58>
34182084:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
34182088:	f1a3 0c03 	sub.w	ip, r3, #3
3418208c:	fa04 f30c 	lsl.w	r3, r4, ip
34182090:	ea22 0203 	bic.w	r2, r2, r3
34182094:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
34182098:	fa03 f30e 	lsl.w	r3, r3, lr
3418209c:	ea21 0303 	bic.w	r3, r1, r3
341820a0:	fa03 f30c 	lsl.w	r3, r3, ip
341820a4:	4313      	orrs	r3, r2
341820a6:	011b      	lsls	r3, r3, #4
341820a8:	2800      	cmp	r0, #0
341820aa:	b2db      	uxtb	r3, r3
341820ac:	db09      	blt.n	341820c2 <HAL_NVIC_SetPriority+0x5e>
341820ae:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
341820b2:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
341820b6:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
341820ba:	bd10      	pop	{r4, pc}
341820bc:	2200      	movs	r2, #0
341820be:	4694      	mov	ip, r2
341820c0:	e7e8      	b.n	34182094 <HAL_NVIC_SetPriority+0x30>
341820c2:	4a04      	ldr	r2, [pc, #16]	@ (341820d4 <HAL_NVIC_SetPriority+0x70>)
341820c4:	f000 000f 	and.w	r0, r0, #15
341820c8:	4402      	add	r2, r0
341820ca:	7613      	strb	r3, [r2, #24]
341820cc:	bd10      	pop	{r4, pc}
341820ce:	bf00      	nop
341820d0:	e000ed00 	.word	0xe000ed00
341820d4:	e000ecfc 	.word	0xe000ecfc

341820d8 <HAL_SYSTICK_Config>:
341820d8:	3801      	subs	r0, #1
341820da:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
341820de:	d301      	bcc.n	341820e4 <HAL_SYSTICK_Config+0xc>
341820e0:	2001      	movs	r0, #1
341820e2:	4770      	bx	lr
341820e4:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
341820e8:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
341820ec:	2200      	movs	r2, #0
341820ee:	2107      	movs	r1, #7
341820f0:	b410      	push	{r4}
341820f2:	4c05      	ldr	r4, [pc, #20]	@ (34182108 <HAL_SYSTICK_Config+0x30>)
341820f4:	6158      	str	r0, [r3, #20]
341820f6:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
341820fa:	4610      	mov	r0, r2
341820fc:	619a      	str	r2, [r3, #24]
341820fe:	f85d 4b04 	ldr.w	r4, [sp], #4
34182102:	6119      	str	r1, [r3, #16]
34182104:	4770      	bx	lr
34182106:	bf00      	nop
34182108:	e000ed00 	.word	0xe000ed00

3418210c <HAL_GPIO_Init>:
3418210c:	680b      	ldr	r3, [r1, #0]
3418210e:	2b00      	cmp	r3, #0
34182110:	f000 81d1 	beq.w	341824b6 <HAL_GPIO_Init+0x3aa>
34182114:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34182118:	4a81      	ldr	r2, [pc, #516]	@ (34182320 <HAL_GPIO_Init+0x214>)
3418211a:	b083      	sub	sp, #12
3418211c:	4290      	cmp	r0, r2
3418211e:	f04f 0200 	mov.w	r2, #0
34182122:	f000 80f9 	beq.w	34182318 <HAL_GPIO_Init+0x20c>
34182126:	f04f 0b01 	mov.w	fp, #1
3418212a:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 3418232c <HAL_GPIO_Init+0x220>
3418212e:	9100      	str	r1, [sp, #0]
34182130:	fa0b fc02 	lsl.w	ip, fp, r2
34182134:	ea1c 0903 	ands.w	r9, ip, r3
34182138:	f000 80a3 	beq.w	34182282 <HAL_GPIO_Init+0x176>
3418213c:	9900      	ldr	r1, [sp, #0]
3418213e:	0054      	lsls	r4, r2, #1
34182140:	684d      	ldr	r5, [r1, #4]
34182142:	2103      	movs	r1, #3
34182144:	f005 0703 	and.w	r7, r5, #3
34182148:	fa01 f604 	lsl.w	r6, r1, r4
3418214c:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
34182150:	9900      	ldr	r1, [sp, #0]
34182152:	f1be 0f01 	cmp.w	lr, #1
34182156:	ea6f 0606 	mvn.w	r6, r6
3418215a:	f8d1 a008 	ldr.w	sl, [r1, #8]
3418215e:	f240 8098 	bls.w	34182292 <HAL_GPIO_Init+0x186>
34182162:	2f03      	cmp	r7, #3
34182164:	d102      	bne.n	3418216c <HAL_GPIO_Init+0x60>
34182166:	f1ba 0f01 	cmp.w	sl, #1
3418216a:	d009      	beq.n	34182180 <HAL_GPIO_Init+0x74>
3418216c:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34182170:	fa0a fa04 	lsl.w	sl, sl, r4
34182174:	ea0c 0c06 	and.w	ip, ip, r6
34182178:	ea4a 0a0c 	orr.w	sl, sl, ip
3418217c:	f8c0 a00c 	str.w	sl, [r0, #12]
34182180:	fa07 f404 	lsl.w	r4, r7, r4
34182184:	6807      	ldr	r7, [r0, #0]
34182186:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
3418218a:	ea06 0607 	and.w	r6, r6, r7
3418218e:	ea44 0406 	orr.w	r4, r4, r6
34182192:	6004      	str	r4, [r0, #0]
34182194:	d075      	beq.n	34182282 <HAL_GPIO_Init+0x176>
34182196:	210f      	movs	r1, #15
34182198:	f022 0403 	bic.w	r4, r2, #3
3418219c:	f002 0703 	and.w	r7, r2, #3
341821a0:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
341821a4:	00ff      	lsls	r7, r7, #3
341821a6:	fa01 fc07 	lsl.w	ip, r1, r7
341821aa:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
341821ae:	495d      	ldr	r1, [pc, #372]	@ (34182324 <HAL_GPIO_Init+0x218>)
341821b0:	6e26      	ldr	r6, [r4, #96]	@ 0x60
341821b2:	4288      	cmp	r0, r1
341821b4:	ea26 060c 	bic.w	r6, r6, ip
341821b8:	f000 80a8 	beq.w	3418230c <HAL_GPIO_Init+0x200>
341821bc:	495a      	ldr	r1, [pc, #360]	@ (34182328 <HAL_GPIO_Init+0x21c>)
341821be:	4288      	cmp	r0, r1
341821c0:	d033      	beq.n	3418222a <HAL_GPIO_Init+0x11e>
341821c2:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 34182330 <HAL_GPIO_Init+0x224>
341821c6:	4560      	cmp	r0, ip
341821c8:	f000 816f 	beq.w	341824aa <HAL_GPIO_Init+0x39e>
341821cc:	f8df c164 	ldr.w	ip, [pc, #356]	@ 34182334 <HAL_GPIO_Init+0x228>
341821d0:	4560      	cmp	r0, ip
341821d2:	f000 8171 	beq.w	341824b8 <HAL_GPIO_Init+0x3ac>
341821d6:	f8df c160 	ldr.w	ip, [pc, #352]	@ 34182338 <HAL_GPIO_Init+0x22c>
341821da:	4560      	cmp	r0, ip
341821dc:	f000 815f 	beq.w	3418249e <HAL_GPIO_Init+0x392>
341821e0:	f8df c158 	ldr.w	ip, [pc, #344]	@ 3418233c <HAL_GPIO_Init+0x230>
341821e4:	4560      	cmp	r0, ip
341821e6:	f000 8173 	beq.w	341824d0 <HAL_GPIO_Init+0x3c4>
341821ea:	f8df c154 	ldr.w	ip, [pc, #340]	@ 34182340 <HAL_GPIO_Init+0x234>
341821ee:	4560      	cmp	r0, ip
341821f0:	f000 8174 	beq.w	341824dc <HAL_GPIO_Init+0x3d0>
341821f4:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 34182344 <HAL_GPIO_Init+0x238>
341821f8:	4560      	cmp	r0, ip
341821fa:	f000 8175 	beq.w	341824e8 <HAL_GPIO_Init+0x3dc>
341821fe:	f8df c148 	ldr.w	ip, [pc, #328]	@ 34182348 <HAL_GPIO_Init+0x23c>
34182202:	4560      	cmp	r0, ip
34182204:	f000 815e 	beq.w	341824c4 <HAL_GPIO_Init+0x3b8>
34182208:	f8df c140 	ldr.w	ip, [pc, #320]	@ 3418234c <HAL_GPIO_Init+0x240>
3418220c:	4560      	cmp	r0, ip
3418220e:	f000 8171 	beq.w	341824f4 <HAL_GPIO_Init+0x3e8>
34182212:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 34182350 <HAL_GPIO_Init+0x244>
34182216:	4560      	cmp	r0, ip
34182218:	bf0c      	ite	eq
3418221a:	f04f 0c0b 	moveq.w	ip, #11
3418221e:	f04f 0c10 	movne.w	ip, #16
34182222:	fa0c f707 	lsl.w	r7, ip, r7
34182226:	433e      	orrs	r6, r7
34182228:	e004      	b.n	34182234 <HAL_GPIO_Init+0x128>
3418222a:	f04f 0c02 	mov.w	ip, #2
3418222e:	fa0c f707 	lsl.w	r7, ip, r7
34182232:	433e      	orrs	r6, r7
34182234:	6626      	str	r6, [r4, #96]	@ 0x60
34182236:	ea6f 0609 	mvn.w	r6, r9
3418223a:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
3418223e:	03ef      	lsls	r7, r5, #15
34182240:	bf54      	ite	pl
34182242:	4034      	andpl	r4, r6
34182244:	ea49 0404 	orrmi.w	r4, r9, r4
34182248:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
3418224c:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34182250:	03a9      	lsls	r1, r5, #14
34182252:	bf54      	ite	pl
34182254:	4034      	andpl	r4, r6
34182256:	ea49 0404 	orrmi.w	r4, r9, r4
3418225a:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
3418225e:	f8d8 4000 	ldr.w	r4, [r8]
34182262:	02ef      	lsls	r7, r5, #11
34182264:	bf54      	ite	pl
34182266:	4034      	andpl	r4, r6
34182268:	ea49 0404 	orrmi.w	r4, r9, r4
3418226c:	f8c8 4000 	str.w	r4, [r8]
34182270:	f8d8 4004 	ldr.w	r4, [r8, #4]
34182274:	02a9      	lsls	r1, r5, #10
34182276:	bf54      	ite	pl
34182278:	4034      	andpl	r4, r6
3418227a:	ea49 0404 	orrmi.w	r4, r9, r4
3418227e:	f8c8 4004 	str.w	r4, [r8, #4]
34182282:	3201      	adds	r2, #1
34182284:	fa33 f402 	lsrs.w	r4, r3, r2
34182288:	f47f af52 	bne.w	34182130 <HAL_GPIO_Init+0x24>
3418228c:	b003      	add	sp, #12
3418228e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182292:	f8d0 e008 	ldr.w	lr, [r0, #8]
34182296:	68c9      	ldr	r1, [r1, #12]
34182298:	ea0e 0e06 	and.w	lr, lr, r6
3418229c:	40a1      	lsls	r1, r4
3418229e:	ea41 0e0e 	orr.w	lr, r1, lr
341822a2:	f8c0 e008 	str.w	lr, [r0, #8]
341822a6:	f8d0 e004 	ldr.w	lr, [r0, #4]
341822aa:	fa0a fa04 	lsl.w	sl, sl, r4
341822ae:	ea2e 0e0c 	bic.w	lr, lr, ip
341822b2:	f3c5 1c00 	ubfx	ip, r5, #4, #1
341822b6:	fa0c fc02 	lsl.w	ip, ip, r2
341822ba:	ea4c 0c0e 	orr.w	ip, ip, lr
341822be:	f8c0 c004 	str.w	ip, [r0, #4]
341822c2:	f8d0 c00c 	ldr.w	ip, [r0, #12]
341822c6:	2f02      	cmp	r7, #2
341822c8:	ea0c 0c06 	and.w	ip, ip, r6
341822cc:	ea4a 0a0c 	orr.w	sl, sl, ip
341822d0:	f8c0 a00c 	str.w	sl, [r0, #12]
341822d4:	f47f af54 	bne.w	34182180 <HAL_GPIO_Init+0x74>
341822d8:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
341822dc:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
341822e0:	f8de 1020 	ldr.w	r1, [lr, #32]
341822e4:	f002 0c07 	and.w	ip, r2, #7
341822e8:	9101      	str	r1, [sp, #4]
341822ea:	9900      	ldr	r1, [sp, #0]
341822ec:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
341822f0:	6909      	ldr	r1, [r1, #16]
341822f2:	fa01 fa0c 	lsl.w	sl, r1, ip
341822f6:	210f      	movs	r1, #15
341822f8:	fa01 fc0c 	lsl.w	ip, r1, ip
341822fc:	9901      	ldr	r1, [sp, #4]
341822fe:	ea21 0c0c 	bic.w	ip, r1, ip
34182302:	ea4a 0a0c 	orr.w	sl, sl, ip
34182306:	f8ce a020 	str.w	sl, [lr, #32]
3418230a:	e739      	b.n	34182180 <HAL_GPIO_Init+0x74>
3418230c:	f04f 0c01 	mov.w	ip, #1
34182310:	fa0c f707 	lsl.w	r7, ip, r7
34182314:	433e      	orrs	r6, r7
34182316:	e78d      	b.n	34182234 <HAL_GPIO_Init+0x128>
34182318:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 3418232c <HAL_GPIO_Init+0x220>
3418231c:	e062      	b.n	341823e4 <HAL_GPIO_Init+0x2d8>
3418231e:	bf00      	nop
34182320:	56020000 	.word	0x56020000
34182324:	56020400 	.word	0x56020400
34182328:	56020800 	.word	0x56020800
3418232c:	56025000 	.word	0x56025000
34182330:	56020c00 	.word	0x56020c00
34182334:	56021000 	.word	0x56021000
34182338:	56021400 	.word	0x56021400
3418233c:	56021800 	.word	0x56021800
34182340:	56021c00 	.word	0x56021c00
34182344:	56023400 	.word	0x56023400
34182348:	56023800 	.word	0x56023800
3418234c:	56023c00 	.word	0x56023c00
34182350:	56024000 	.word	0x56024000
34182354:	2c03      	cmp	r4, #3
34182356:	d101      	bne.n	3418235c <HAL_GPIO_Init+0x250>
34182358:	2e01      	cmp	r6, #1
3418235a:	d006      	beq.n	3418236a <HAL_GPIO_Init+0x25e>
3418235c:	68c5      	ldr	r5, [r0, #12]
3418235e:	fa06 f60e 	lsl.w	r6, r6, lr
34182362:	ea0c 0505 	and.w	r5, ip, r5
34182366:	432e      	orrs	r6, r5
34182368:	60c6      	str	r6, [r0, #12]
3418236a:	6805      	ldr	r5, [r0, #0]
3418236c:	fa04 f40e 	lsl.w	r4, r4, lr
34182370:	ea05 050c 	and.w	r5, r5, ip
34182374:	432c      	orrs	r4, r5
34182376:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
3418237a:	6004      	str	r4, [r0, #0]
3418237c:	d02d      	beq.n	341823da <HAL_GPIO_Init+0x2ce>
3418237e:	260f      	movs	r6, #15
34182380:	f022 0403 	bic.w	r4, r2, #3
34182384:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34182388:	f002 0503 	and.w	r5, r2, #3
3418238c:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
34182390:	00ed      	lsls	r5, r5, #3
34182392:	fa06 f505 	lsl.w	r5, r6, r5
34182396:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34182398:	ea26 0505 	bic.w	r5, r6, r5
3418239c:	6625      	str	r5, [r4, #96]	@ 0x60
3418239e:	03fe      	lsls	r6, r7, #15
341823a0:	ea6f 0509 	mvn.w	r5, r9
341823a4:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
341823a8:	d476      	bmi.n	34182498 <HAL_GPIO_Init+0x38c>
341823aa:	402c      	ands	r4, r5
341823ac:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
341823b0:	03be      	lsls	r6, r7, #14
341823b2:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
341823b6:	d46c      	bmi.n	34182492 <HAL_GPIO_Init+0x386>
341823b8:	402c      	ands	r4, r5
341823ba:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
341823be:	02fe      	lsls	r6, r7, #11
341823c0:	f8d8 4000 	ldr.w	r4, [r8]
341823c4:	d462      	bmi.n	3418248c <HAL_GPIO_Init+0x380>
341823c6:	402c      	ands	r4, r5
341823c8:	f8c8 4000 	str.w	r4, [r8]
341823cc:	02be      	lsls	r6, r7, #10
341823ce:	f8d8 4004 	ldr.w	r4, [r8, #4]
341823d2:	d458      	bmi.n	34182486 <HAL_GPIO_Init+0x37a>
341823d4:	402c      	ands	r4, r5
341823d6:	f8c8 4004 	str.w	r4, [r8, #4]
341823da:	3201      	adds	r2, #1
341823dc:	fa33 f402 	lsrs.w	r4, r3, r2
341823e0:	f43f af54 	beq.w	3418228c <HAL_GPIO_Init+0x180>
341823e4:	2401      	movs	r4, #1
341823e6:	fa04 f502 	lsl.w	r5, r4, r2
341823ea:	ea13 0905 	ands.w	r9, r3, r5
341823ee:	d0f4      	beq.n	341823da <HAL_GPIO_Init+0x2ce>
341823f0:	2603      	movs	r6, #3
341823f2:	684f      	ldr	r7, [r1, #4]
341823f4:	fa02 fe04 	lsl.w	lr, r2, r4
341823f8:	f007 0403 	and.w	r4, r7, #3
341823fc:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
34182400:	fa06 fc0e 	lsl.w	ip, r6, lr
34182404:	f1ba 0f01 	cmp.w	sl, #1
34182408:	ea6f 0c0c 	mvn.w	ip, ip
3418240c:	688e      	ldr	r6, [r1, #8]
3418240e:	d8a1      	bhi.n	34182354 <HAL_GPIO_Init+0x248>
34182410:	fa06 f60e 	lsl.w	r6, r6, lr
34182414:	f8d0 b008 	ldr.w	fp, [r0, #8]
34182418:	9600      	str	r6, [sp, #0]
3418241a:	68ce      	ldr	r6, [r1, #12]
3418241c:	ea0c 0b0b 	and.w	fp, ip, fp
34182420:	fa06 fa0e 	lsl.w	sl, r6, lr
34182424:	ea4a 0a0b 	orr.w	sl, sl, fp
34182428:	f8c0 a008 	str.w	sl, [r0, #8]
3418242c:	f8d0 a004 	ldr.w	sl, [r0, #4]
34182430:	9e00      	ldr	r6, [sp, #0]
34182432:	ea2a 0a05 	bic.w	sl, sl, r5
34182436:	f3c7 1500 	ubfx	r5, r7, #4, #1
3418243a:	4095      	lsls	r5, r2
3418243c:	ea45 050a 	orr.w	r5, r5, sl
34182440:	6045      	str	r5, [r0, #4]
34182442:	68c5      	ldr	r5, [r0, #12]
34182444:	2c02      	cmp	r4, #2
34182446:	ea0c 0505 	and.w	r5, ip, r5
3418244a:	ea46 0605 	orr.w	r6, r6, r5
3418244e:	60c6      	str	r6, [r0, #12]
34182450:	d18b      	bne.n	3418236a <HAL_GPIO_Init+0x25e>
34182452:	690d      	ldr	r5, [r1, #16]
34182454:	f002 0a07 	and.w	sl, r2, #7
34182458:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
3418245c:	fa05 f50a 	lsl.w	r5, r5, sl
34182460:	9500      	str	r5, [sp, #0]
34182462:	250f      	movs	r5, #15
34182464:	08d6      	lsrs	r6, r2, #3
34182466:	00b6      	lsls	r6, r6, #2
34182468:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
3418246c:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
34182470:	f8d6 b020 	ldr.w	fp, [r6, #32]
34182474:	fa05 fa0a 	lsl.w	sl, r5, sl
34182478:	9d00      	ldr	r5, [sp, #0]
3418247a:	ea2b 0b0a 	bic.w	fp, fp, sl
3418247e:	ea45 050b 	orr.w	r5, r5, fp
34182482:	6235      	str	r5, [r6, #32]
34182484:	e771      	b.n	3418236a <HAL_GPIO_Init+0x25e>
34182486:	ea49 0404 	orr.w	r4, r9, r4
3418248a:	e7a4      	b.n	341823d6 <HAL_GPIO_Init+0x2ca>
3418248c:	ea44 0409 	orr.w	r4, r4, r9
34182490:	e79a      	b.n	341823c8 <HAL_GPIO_Init+0x2bc>
34182492:	ea44 0409 	orr.w	r4, r4, r9
34182496:	e790      	b.n	341823ba <HAL_GPIO_Init+0x2ae>
34182498:	ea44 0409 	orr.w	r4, r4, r9
3418249c:	e786      	b.n	341823ac <HAL_GPIO_Init+0x2a0>
3418249e:	f04f 0c05 	mov.w	ip, #5
341824a2:	fa0c f707 	lsl.w	r7, ip, r7
341824a6:	433e      	orrs	r6, r7
341824a8:	e6c4      	b.n	34182234 <HAL_GPIO_Init+0x128>
341824aa:	f04f 0c03 	mov.w	ip, #3
341824ae:	fa0c f707 	lsl.w	r7, ip, r7
341824b2:	433e      	orrs	r6, r7
341824b4:	e6be      	b.n	34182234 <HAL_GPIO_Init+0x128>
341824b6:	4770      	bx	lr
341824b8:	f04f 0c04 	mov.w	ip, #4
341824bc:	fa0c f707 	lsl.w	r7, ip, r7
341824c0:	433e      	orrs	r6, r7
341824c2:	e6b7      	b.n	34182234 <HAL_GPIO_Init+0x128>
341824c4:	f04f 0c09 	mov.w	ip, #9
341824c8:	fa0c f707 	lsl.w	r7, ip, r7
341824cc:	433e      	orrs	r6, r7
341824ce:	e6b1      	b.n	34182234 <HAL_GPIO_Init+0x128>
341824d0:	f04f 0c06 	mov.w	ip, #6
341824d4:	fa0c f707 	lsl.w	r7, ip, r7
341824d8:	433e      	orrs	r6, r7
341824da:	e6ab      	b.n	34182234 <HAL_GPIO_Init+0x128>
341824dc:	f04f 0c07 	mov.w	ip, #7
341824e0:	fa0c f707 	lsl.w	r7, ip, r7
341824e4:	433e      	orrs	r6, r7
341824e6:	e6a5      	b.n	34182234 <HAL_GPIO_Init+0x128>
341824e8:	f04f 0c08 	mov.w	ip, #8
341824ec:	fa0c f707 	lsl.w	r7, ip, r7
341824f0:	433e      	orrs	r6, r7
341824f2:	e69f      	b.n	34182234 <HAL_GPIO_Init+0x128>
341824f4:	f04f 0c0a 	mov.w	ip, #10
341824f8:	fa0c f707 	lsl.w	r7, ip, r7
341824fc:	433e      	orrs	r6, r7
341824fe:	e699      	b.n	34182234 <HAL_GPIO_Init+0x128>

34182500 <HAL_GPIO_WritePin>:
34182500:	b10a      	cbz	r2, 34182506 <HAL_GPIO_WritePin+0x6>
34182502:	6181      	str	r1, [r0, #24]
34182504:	4770      	bx	lr
34182506:	6281      	str	r1, [r0, #40]	@ 0x28
34182508:	4770      	bx	lr
3418250a:	bf00      	nop

3418250c <HAL_PWREx_ConfigSupply>:
3418250c:	b538      	push	{r3, r4, r5, lr}
3418250e:	4c0b      	ldr	r4, [pc, #44]	@ (3418253c <HAL_PWREx_ConfigSupply+0x30>)
34182510:	6823      	ldr	r3, [r4, #0]
34182512:	f023 0304 	bic.w	r3, r3, #4
34182516:	4303      	orrs	r3, r0
34182518:	6023      	str	r3, [r4, #0]
3418251a:	f7ff fd8b 	bl	34182034 <HAL_GetTick>
3418251e:	4605      	mov	r5, r0
34182520:	e005      	b.n	3418252e <HAL_PWREx_ConfigSupply+0x22>
34182522:	f7ff fd87 	bl	34182034 <HAL_GetTick>
34182526:	1b40      	subs	r0, r0, r5
34182528:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
3418252c:	d804      	bhi.n	34182538 <HAL_PWREx_ConfigSupply+0x2c>
3418252e:	6a23      	ldr	r3, [r4, #32]
34182530:	039b      	lsls	r3, r3, #14
34182532:	d5f6      	bpl.n	34182522 <HAL_PWREx_ConfigSupply+0x16>
34182534:	2000      	movs	r0, #0
34182536:	bd38      	pop	{r3, r4, r5, pc}
34182538:	2001      	movs	r0, #1
3418253a:	bd38      	pop	{r3, r4, r5, pc}
3418253c:	56024800 	.word	0x56024800

34182540 <HAL_PWREx_ControlVoltageScaling>:
34182540:	b538      	push	{r3, r4, r5, lr}
34182542:	4c0b      	ldr	r4, [pc, #44]	@ (34182570 <HAL_PWREx_ControlVoltageScaling+0x30>)
34182544:	6a23      	ldr	r3, [r4, #32]
34182546:	f023 0301 	bic.w	r3, r3, #1
3418254a:	4303      	orrs	r3, r0
3418254c:	6223      	str	r3, [r4, #32]
3418254e:	f7ff fd71 	bl	34182034 <HAL_GetTick>
34182552:	4605      	mov	r5, r0
34182554:	e005      	b.n	34182562 <HAL_PWREx_ControlVoltageScaling+0x22>
34182556:	f7ff fd6d 	bl	34182034 <HAL_GetTick>
3418255a:	1b40      	subs	r0, r0, r5
3418255c:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34182560:	d804      	bhi.n	3418256c <HAL_PWREx_ControlVoltageScaling+0x2c>
34182562:	6a23      	ldr	r3, [r4, #32]
34182564:	079b      	lsls	r3, r3, #30
34182566:	d5f6      	bpl.n	34182556 <HAL_PWREx_ControlVoltageScaling+0x16>
34182568:	2000      	movs	r0, #0
3418256a:	bd38      	pop	{r3, r4, r5, pc}
3418256c:	2001      	movs	r0, #1
3418256e:	bd38      	pop	{r3, r4, r5, pc}
34182570:	56024800 	.word	0x56024800

34182574 <RCC_IC_CheckPLLSources>:
34182574:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34182578:	d042      	beq.n	34182600 <RCC_IC_CheckPLLSources+0x8c>
3418257a:	d813      	bhi.n	341825a4 <RCC_IC_CheckPLLSources+0x30>
3418257c:	2800      	cmp	r0, #0
3418257e:	d048      	beq.n	34182612 <RCC_IC_CheckPLLSources+0x9e>
34182580:	4b2e      	ldr	r3, [pc, #184]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
34182582:	685a      	ldr	r2, [r3, #4]
34182584:	0590      	lsls	r0, r2, #22
34182586:	d554      	bpl.n	34182632 <RCC_IC_CheckPLLSources+0xbe>
34182588:	2001      	movs	r0, #1
3418258a:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418258e:	d017      	beq.n	341825c0 <RCC_IC_CheckPLLSources+0x4c>
34182590:	d81f      	bhi.n	341825d2 <RCC_IC_CheckPLLSources+0x5e>
34182592:	b361      	cbz	r1, 341825ee <RCC_IC_CheckPLLSources+0x7a>
34182594:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34182598:	d127      	bne.n	341825ea <RCC_IC_CheckPLLSources+0x76>
3418259a:	4b28      	ldr	r3, [pc, #160]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
3418259c:	685a      	ldr	r2, [r3, #4]
3418259e:	0592      	lsls	r2, r2, #22
341825a0:	d540      	bpl.n	34182624 <RCC_IC_CheckPLLSources+0xb0>
341825a2:	4770      	bx	lr
341825a4:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
341825a8:	d141      	bne.n	3418262e <RCC_IC_CheckPLLSources+0xba>
341825aa:	4b24      	ldr	r3, [pc, #144]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
341825ac:	685a      	ldr	r2, [r3, #4]
341825ae:	0510      	lsls	r0, r2, #20
341825b0:	d4ea      	bmi.n	34182588 <RCC_IC_CheckPLLSources+0x14>
341825b2:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
341825b6:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341825ba:	f3c0 60c0 	ubfx	r0, r0, #27, #1
341825be:	d1e7      	bne.n	34182590 <RCC_IC_CheckPLLSources+0x1c>
341825c0:	4b1e      	ldr	r3, [pc, #120]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
341825c2:	685a      	ldr	r2, [r3, #4]
341825c4:	0551      	lsls	r1, r2, #21
341825c6:	d4ec      	bmi.n	341825a2 <RCC_IC_CheckPLLSources+0x2e>
341825c8:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
341825cc:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
341825d0:	4770      	bx	lr
341825d2:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341825d6:	d108      	bne.n	341825ea <RCC_IC_CheckPLLSources+0x76>
341825d8:	4b18      	ldr	r3, [pc, #96]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
341825da:	685a      	ldr	r2, [r3, #4]
341825dc:	0512      	lsls	r2, r2, #20
341825de:	bf5c      	itt	pl
341825e0:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
341825e4:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
341825e8:	4770      	bx	lr
341825ea:	2000      	movs	r0, #0
341825ec:	4770      	bx	lr
341825ee:	4b13      	ldr	r3, [pc, #76]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
341825f0:	685a      	ldr	r2, [r3, #4]
341825f2:	05d1      	lsls	r1, r2, #23
341825f4:	d4d5      	bmi.n	341825a2 <RCC_IC_CheckPLLSources+0x2e>
341825f6:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
341825fa:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
341825fe:	4770      	bx	lr
34182600:	4b0e      	ldr	r3, [pc, #56]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
34182602:	685a      	ldr	r2, [r3, #4]
34182604:	0552      	lsls	r2, r2, #21
34182606:	d4bf      	bmi.n	34182588 <RCC_IC_CheckPLLSources+0x14>
34182608:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
3418260c:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34182610:	e7bb      	b.n	3418258a <RCC_IC_CheckPLLSources+0x16>
34182612:	4b0a      	ldr	r3, [pc, #40]	@ (3418263c <RCC_IC_CheckPLLSources+0xc8>)
34182614:	685a      	ldr	r2, [r3, #4]
34182616:	05d2      	lsls	r2, r2, #23
34182618:	d4b6      	bmi.n	34182588 <RCC_IC_CheckPLLSources+0x14>
3418261a:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
3418261e:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34182622:	e7b2      	b.n	3418258a <RCC_IC_CheckPLLSources+0x16>
34182624:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
34182628:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
3418262c:	4770      	bx	lr
3418262e:	2000      	movs	r0, #0
34182630:	e7ab      	b.n	3418258a <RCC_IC_CheckPLLSources+0x16>
34182632:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
34182636:	f3c0 60c0 	ubfx	r0, r0, #27, #1
3418263a:	e7a6      	b.n	3418258a <RCC_IC_CheckPLLSources+0x16>
3418263c:	56028000 	.word	0x56028000

34182640 <RCC_PLL_Config>:
34182640:	680b      	ldr	r3, [r1, #0]
34182642:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34182646:	2b02      	cmp	r3, #2
34182648:	460c      	mov	r4, r1
3418264a:	4e66      	ldr	r6, [pc, #408]	@ (341827e4 <RCC_PLL_Config+0x1a4>)
3418264c:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 341827f8 <RCC_PLL_Config+0x1b8>
34182650:	ea4f 1700 	mov.w	r7, r0, lsl #4
34182654:	d007      	beq.n	34182666 <RCC_PLL_Config+0x26>
34182656:	2b03      	cmp	r3, #3
34182658:	d06b      	beq.n	34182732 <RCC_PLL_Config+0xf2>
3418265a:	2b01      	cmp	r3, #1
3418265c:	f000 8091 	beq.w	34182782 <RCC_PLL_Config+0x142>
34182660:	2000      	movs	r0, #0
34182662:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34182666:	f44f 7580 	mov.w	r5, #256	@ 0x100
3418266a:	4b5f      	ldr	r3, [pc, #380]	@ (341827e8 <RCC_PLL_Config+0x1a8>)
3418266c:	4085      	lsls	r5, r0
3418266e:	601d      	str	r5, [r3, #0]
34182670:	f7ff fce0 	bl	34182034 <HAL_GetTick>
34182674:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 341827f4 <RCC_PLL_Config+0x1b4>
34182678:	4680      	mov	r8, r0
3418267a:	e005      	b.n	34182688 <RCC_PLL_Config+0x48>
3418267c:	f7ff fcda 	bl	34182034 <HAL_GetTick>
34182680:	eba0 0308 	sub.w	r3, r0, r8
34182684:	2b01      	cmp	r3, #1
34182686:	d851      	bhi.n	3418272c <RCC_PLL_Config+0xec>
34182688:	f8da 3004 	ldr.w	r3, [sl, #4]
3418268c:	ea35 0303 	bics.w	r3, r5, r3
34182690:	d0f4      	beq.n	3418267c <RCC_PLL_Config+0x3c>
34182692:	f857 3009 	ldr.w	r3, [r7, r9]
34182696:	4a55      	ldr	r2, [pc, #340]	@ (341827ec <RCC_PLL_Config+0x1ac>)
34182698:	f043 0304 	orr.w	r3, r3, #4
3418269c:	f847 3009 	str.w	r3, [r7, r9]
341826a0:	59bb      	ldr	r3, [r7, r6]
341826a2:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
341826a6:	51bb      	str	r3, [r7, r6]
341826a8:	6923      	ldr	r3, [r4, #16]
341826aa:	68a1      	ldr	r1, [r4, #8]
341826ac:	021b      	lsls	r3, r3, #8
341826ae:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
341826b2:	6861      	ldr	r1, [r4, #4]
341826b4:	59b8      	ldr	r0, [r7, r6]
341826b6:	430b      	orrs	r3, r1
341826b8:	494d      	ldr	r1, [pc, #308]	@ (341827f0 <RCC_PLL_Config+0x1b0>)
341826ba:	4001      	ands	r1, r0
341826bc:	430b      	orrs	r3, r1
341826be:	51bb      	str	r3, [r7, r6]
341826c0:	69a3      	ldr	r3, [r4, #24]
341826c2:	f857 1009 	ldr.w	r1, [r7, r9]
341826c6:	6960      	ldr	r0, [r4, #20]
341826c8:	061b      	lsls	r3, r3, #24
341826ca:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
341826ce:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341826d2:	430b      	orrs	r3, r1
341826d4:	f847 3009 	str.w	r3, [r7, r9]
341826d8:	58bb      	ldr	r3, [r7, r2]
341826da:	68e1      	ldr	r1, [r4, #12]
341826dc:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
341826e0:	430b      	orrs	r3, r1
341826e2:	50bb      	str	r3, [r7, r2]
341826e4:	f857 3009 	ldr.w	r3, [r7, r9]
341826e8:	f023 0308 	bic.w	r3, r3, #8
341826ec:	f847 3009 	str.w	r3, [r7, r9]
341826f0:	68e3      	ldr	r3, [r4, #12]
341826f2:	b12b      	cbz	r3, 34182700 <RCC_PLL_Config+0xc0>
341826f4:	f857 3009 	ldr.w	r3, [r7, r9]
341826f8:	f043 030a 	orr.w	r3, r3, #10
341826fc:	f847 3009 	str.w	r3, [r7, r9]
34182700:	f857 3009 	ldr.w	r3, [r7, r9]
34182704:	4e3b      	ldr	r6, [pc, #236]	@ (341827f4 <RCC_PLL_Config+0x1b4>)
34182706:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
3418270a:	f043 0301 	orr.w	r3, r3, #1
3418270e:	f847 3009 	str.w	r3, [r7, r9]
34182712:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
34182716:	f7ff fc8d 	bl	34182034 <HAL_GetTick>
3418271a:	4604      	mov	r4, r0
3418271c:	6873      	ldr	r3, [r6, #4]
3418271e:	421d      	tst	r5, r3
34182720:	d19e      	bne.n	34182660 <RCC_PLL_Config+0x20>
34182722:	f7ff fc87 	bl	34182034 <HAL_GetTick>
34182726:	1b00      	subs	r0, r0, r4
34182728:	2801      	cmp	r0, #1
3418272a:	d9f7      	bls.n	3418271c <RCC_PLL_Config+0xdc>
3418272c:	2003      	movs	r0, #3
3418272e:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34182732:	684b      	ldr	r3, [r1, #4]
34182734:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34182738:	d04e      	beq.n	341827d8 <RCC_PLL_Config+0x198>
3418273a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418273e:	d046      	beq.n	341827ce <RCC_PLL_Config+0x18e>
34182740:	2b00      	cmp	r3, #0
34182742:	d03e      	beq.n	341827c2 <RCC_PLL_Config+0x182>
34182744:	f44f 7580 	mov.w	r5, #256	@ 0x100
34182748:	4b27      	ldr	r3, [pc, #156]	@ (341827e8 <RCC_PLL_Config+0x1a8>)
3418274a:	4085      	lsls	r5, r0
3418274c:	601d      	str	r5, [r3, #0]
3418274e:	f7ff fc71 	bl	34182034 <HAL_GetTick>
34182752:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 341827f4 <RCC_PLL_Config+0x1b4>
34182756:	4680      	mov	r8, r0
34182758:	e005      	b.n	34182766 <RCC_PLL_Config+0x126>
3418275a:	f7ff fc6b 	bl	34182034 <HAL_GetTick>
3418275e:	eba0 0308 	sub.w	r3, r0, r8
34182762:	2b01      	cmp	r3, #1
34182764:	d8e2      	bhi.n	3418272c <RCC_PLL_Config+0xec>
34182766:	f8d9 3004 	ldr.w	r3, [r9, #4]
3418276a:	ea35 0303 	bics.w	r3, r5, r3
3418276e:	d0f4      	beq.n	3418275a <RCC_PLL_Config+0x11a>
34182770:	59bb      	ldr	r3, [r7, r6]
34182772:	6862      	ldr	r2, [r4, #4]
34182774:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
34182778:	4313      	orrs	r3, r2
3418277a:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
3418277e:	51bb      	str	r3, [r7, r6]
34182780:	e76e      	b.n	34182660 <RCC_PLL_Config+0x20>
34182782:	f44f 7480 	mov.w	r4, #256	@ 0x100
34182786:	f857 3009 	ldr.w	r3, [r7, r9]
3418278a:	4084      	lsls	r4, r0
3418278c:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
34182790:	f847 3009 	str.w	r3, [r7, r9]
34182794:	4b14      	ldr	r3, [pc, #80]	@ (341827e8 <RCC_PLL_Config+0x1a8>)
34182796:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 341827f4 <RCC_PLL_Config+0x1b4>
3418279a:	601c      	str	r4, [r3, #0]
3418279c:	f7ff fc4a 	bl	34182034 <HAL_GetTick>
341827a0:	4605      	mov	r5, r0
341827a2:	e004      	b.n	341827ae <RCC_PLL_Config+0x16e>
341827a4:	f7ff fc46 	bl	34182034 <HAL_GetTick>
341827a8:	1b43      	subs	r3, r0, r5
341827aa:	2b01      	cmp	r3, #1
341827ac:	d8be      	bhi.n	3418272c <RCC_PLL_Config+0xec>
341827ae:	f8d8 3004 	ldr.w	r3, [r8, #4]
341827b2:	ea34 0303 	bics.w	r3, r4, r3
341827b6:	d0f5      	beq.n	341827a4 <RCC_PLL_Config+0x164>
341827b8:	59bb      	ldr	r3, [r7, r6]
341827ba:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
341827be:	51bb      	str	r3, [r7, r6]
341827c0:	e74e      	b.n	34182660 <RCC_PLL_Config+0x20>
341827c2:	4b0c      	ldr	r3, [pc, #48]	@ (341827f4 <RCC_PLL_Config+0x1b4>)
341827c4:	685b      	ldr	r3, [r3, #4]
341827c6:	0719      	lsls	r1, r3, #28
341827c8:	d4bc      	bmi.n	34182744 <RCC_PLL_Config+0x104>
341827ca:	2001      	movs	r0, #1
341827cc:	e749      	b.n	34182662 <RCC_PLL_Config+0x22>
341827ce:	4b09      	ldr	r3, [pc, #36]	@ (341827f4 <RCC_PLL_Config+0x1b4>)
341827d0:	685b      	ldr	r3, [r3, #4]
341827d2:	06db      	lsls	r3, r3, #27
341827d4:	d4b6      	bmi.n	34182744 <RCC_PLL_Config+0x104>
341827d6:	e7f8      	b.n	341827ca <RCC_PLL_Config+0x18a>
341827d8:	4b06      	ldr	r3, [pc, #24]	@ (341827f4 <RCC_PLL_Config+0x1b4>)
341827da:	685b      	ldr	r3, [r3, #4]
341827dc:	075a      	lsls	r2, r3, #29
341827de:	d4b1      	bmi.n	34182744 <RCC_PLL_Config+0x104>
341827e0:	e7f3      	b.n	341827ca <RCC_PLL_Config+0x18a>
341827e2:	bf00      	nop
341827e4:	56028080 	.word	0x56028080
341827e8:	56029000 	.word	0x56029000
341827ec:	56028084 	.word	0x56028084
341827f0:	8c0000ff 	.word	0x8c0000ff
341827f4:	56028000 	.word	0x56028000
341827f8:	56028088 	.word	0x56028088

341827fc <HAL_RCC_OscConfig>:
341827fc:	2800      	cmp	r0, #0
341827fe:	f000 8291 	beq.w	34182d24 <HAL_RCC_OscConfig+0x528>
34182802:	4b9a      	ldr	r3, [pc, #616]	@ (34182a6c <HAL_RCC_OscConfig+0x270>)
34182804:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34182808:	6a1d      	ldr	r5, [r3, #32]
3418280a:	6a1e      	ldr	r6, [r3, #32]
3418280c:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
34182810:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34182814:	b083      	sub	sp, #12
34182816:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
3418281a:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
3418281e:	4604      	mov	r4, r0
34182820:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
34182824:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34182828:	685b      	ldr	r3, [r3, #4]
3418282a:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
3418282e:	9300      	str	r3, [sp, #0]
34182830:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
34182834:	9301      	str	r3, [sp, #4]
34182836:	6803      	ldr	r3, [r0, #0]
34182838:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
3418283c:	07d9      	lsls	r1, r3, #31
3418283e:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
34182842:	d53c      	bpl.n	341828be <HAL_RCC_OscConfig+0xc2>
34182844:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34182848:	f000 80dd 	beq.w	34182a06 <HAL_RCC_OscConfig+0x20a>
3418284c:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
34182850:	f000 80d9 	beq.w	34182a06 <HAL_RCC_OscConfig+0x20a>
34182854:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
34182858:	f000 80d1 	beq.w	341829fe <HAL_RCC_OscConfig+0x202>
3418285c:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
34182860:	f000 8276 	beq.w	34182d50 <HAL_RCC_OscConfig+0x554>
34182864:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
34182868:	f000 82f1 	beq.w	34182e4e <HAL_RCC_OscConfig+0x652>
3418286c:	9b01      	ldr	r3, [sp, #4]
3418286e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182872:	f000 82f1 	beq.w	34182e58 <HAL_RCC_OscConfig+0x65c>
34182876:	6863      	ldr	r3, [r4, #4]
34182878:	2b10      	cmp	r3, #16
3418287a:	f000 833e 	beq.w	34182efa <HAL_RCC_OscConfig+0x6fe>
3418287e:	2b00      	cmp	r3, #0
34182880:	f040 827c 	bne.w	34182d7c <HAL_RCC_OscConfig+0x580>
34182884:	2210      	movs	r2, #16
34182886:	4b7a      	ldr	r3, [pc, #488]	@ (34182a70 <HAL_RCC_OscConfig+0x274>)
34182888:	601a      	str	r2, [r3, #0]
3418288a:	4a78      	ldr	r2, [pc, #480]	@ (34182a6c <HAL_RCC_OscConfig+0x270>)
3418288c:	6d53      	ldr	r3, [r2, #84]	@ 0x54
3418288e:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
34182892:	6553      	str	r3, [r2, #84]	@ 0x54
34182894:	f7ff fbce 	bl	34182034 <HAL_GetTick>
34182898:	6863      	ldr	r3, [r4, #4]
3418289a:	4681      	mov	r9, r0
3418289c:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 34182a6c <HAL_RCC_OscConfig+0x270>
341828a0:	2b00      	cmp	r3, #0
341828a2:	f000 8266 	beq.w	34182d72 <HAL_RCC_OscConfig+0x576>
341828a6:	e005      	b.n	341828b4 <HAL_RCC_OscConfig+0xb8>
341828a8:	f7ff fbc4 	bl	34182034 <HAL_GetTick>
341828ac:	eba0 0009 	sub.w	r0, r0, r9
341828b0:	2864      	cmp	r0, #100	@ 0x64
341828b2:	d83c      	bhi.n	3418292e <HAL_RCC_OscConfig+0x132>
341828b4:	f8da 3004 	ldr.w	r3, [sl, #4]
341828b8:	06db      	lsls	r3, r3, #27
341828ba:	d5f5      	bpl.n	341828a8 <HAL_RCC_OscConfig+0xac>
341828bc:	6823      	ldr	r3, [r4, #0]
341828be:	0799      	lsls	r1, r3, #30
341828c0:	d439      	bmi.n	34182936 <HAL_RCC_OscConfig+0x13a>
341828c2:	06d9      	lsls	r1, r3, #27
341828c4:	d553      	bpl.n	3418296e <HAL_RCC_OscConfig+0x172>
341828c6:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
341828ca:	f000 8189 	beq.w	34182be0 <HAL_RCC_OscConfig+0x3e4>
341828ce:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
341828d2:	f000 8185 	beq.w	34182be0 <HAL_RCC_OscConfig+0x3e4>
341828d6:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
341828da:	f000 817d 	beq.w	34182bd8 <HAL_RCC_OscConfig+0x3dc>
341828de:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
341828e2:	f000 830e 	beq.w	34182f02 <HAL_RCC_OscConfig+0x706>
341828e6:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
341828ea:	f000 8288 	beq.w	34182dfe <HAL_RCC_OscConfig+0x602>
341828ee:	9a01      	ldr	r2, [sp, #4]
341828f0:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
341828f4:	f000 8288 	beq.w	34182e08 <HAL_RCC_OscConfig+0x60c>
341828f8:	69e3      	ldr	r3, [r4, #28]
341828fa:	2b00      	cmp	r3, #0
341828fc:	f000 832c 	beq.w	34182f58 <HAL_RCC_OscConfig+0x75c>
34182900:	2204      	movs	r2, #4
34182902:	4f5a      	ldr	r7, [pc, #360]	@ (34182a6c <HAL_RCC_OscConfig+0x270>)
34182904:	6a21      	ldr	r1, [r4, #32]
34182906:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182908:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
3418290c:	430b      	orrs	r3, r1
3418290e:	647b      	str	r3, [r7, #68]	@ 0x44
34182910:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
34182914:	f7ff fb8e 	bl	34182034 <HAL_GetTick>
34182918:	4680      	mov	r8, r0
3418291a:	687b      	ldr	r3, [r7, #4]
3418291c:	075a      	lsls	r2, r3, #29
3418291e:	f100 8329 	bmi.w	34182f74 <HAL_RCC_OscConfig+0x778>
34182922:	f7ff fb87 	bl	34182034 <HAL_GetTick>
34182926:	eba0 0308 	sub.w	r3, r0, r8
3418292a:	2b01      	cmp	r3, #1
3418292c:	d9f5      	bls.n	3418291a <HAL_RCC_OscConfig+0x11e>
3418292e:	2003      	movs	r0, #3
34182930:	b003      	add	sp, #12
34182932:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182936:	b13d      	cbz	r5, 34182948 <HAL_RCC_OscConfig+0x14c>
34182938:	b136      	cbz	r6, 34182948 <HAL_RCC_OscConfig+0x14c>
3418293a:	2f00      	cmp	r7, #0
3418293c:	f040 81bd 	bne.w	34182cba <HAL_RCC_OscConfig+0x4be>
34182940:	9a00      	ldr	r2, [sp, #0]
34182942:	05d2      	lsls	r2, r2, #23
34182944:	f140 81b9 	bpl.w	34182cba <HAL_RCC_OscConfig+0x4be>
34182948:	68e2      	ldr	r2, [r4, #12]
3418294a:	2a00      	cmp	r2, #0
3418294c:	d05d      	beq.n	34182a0a <HAL_RCC_OscConfig+0x20e>
3418294e:	4947      	ldr	r1, [pc, #284]	@ (34182a6c <HAL_RCC_OscConfig+0x270>)
34182950:	6920      	ldr	r0, [r4, #16]
34182952:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34182954:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
34182958:	4302      	orrs	r2, r0
3418295a:	648a      	str	r2, [r1, #72]	@ 0x48
3418295c:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
3418295e:	6960      	ldr	r0, [r4, #20]
34182960:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
34182964:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182968:	648a      	str	r2, [r1, #72]	@ 0x48
3418296a:	06d9      	lsls	r1, r3, #27
3418296c:	d4ab      	bmi.n	341828c6 <HAL_RCC_OscConfig+0xca>
3418296e:	071f      	lsls	r7, r3, #28
34182970:	d516      	bpl.n	341829a0 <HAL_RCC_OscConfig+0x1a4>
34182972:	69a3      	ldr	r3, [r4, #24]
34182974:	2b00      	cmp	r3, #0
34182976:	f000 81d7 	beq.w	34182d28 <HAL_RCC_OscConfig+0x52c>
3418297a:	2301      	movs	r3, #1
3418297c:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 34182a6c <HAL_RCC_OscConfig+0x270>
34182980:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
34182984:	f7ff fb56 	bl	34182034 <HAL_GetTick>
34182988:	4607      	mov	r7, r0
3418298a:	e004      	b.n	34182996 <HAL_RCC_OscConfig+0x19a>
3418298c:	f7ff fb52 	bl	34182034 <HAL_GetTick>
34182990:	1bc0      	subs	r0, r0, r7
34182992:	2801      	cmp	r0, #1
34182994:	d8cb      	bhi.n	3418292e <HAL_RCC_OscConfig+0x132>
34182996:	f8d8 3004 	ldr.w	r3, [r8, #4]
3418299a:	07d8      	lsls	r0, r3, #31
3418299c:	d5f6      	bpl.n	3418298c <HAL_RCC_OscConfig+0x190>
3418299e:	6823      	ldr	r3, [r4, #0]
341829a0:	075a      	lsls	r2, r3, #29
341829a2:	d536      	bpl.n	34182a12 <HAL_RCC_OscConfig+0x216>
341829a4:	68a3      	ldr	r3, [r4, #8]
341829a6:	2b02      	cmp	r3, #2
341829a8:	f000 824d 	beq.w	34182e46 <HAL_RCC_OscConfig+0x64a>
341829ac:	2b00      	cmp	r3, #0
341829ae:	f000 8168 	beq.w	34182c82 <HAL_RCC_OscConfig+0x486>
341829b2:	f248 0202 	movw	r2, #32770	@ 0x8002
341829b6:	4293      	cmp	r3, r2
341829b8:	f000 82eb 	beq.w	34182f92 <HAL_RCC_OscConfig+0x796>
341829bc:	4a2d      	ldr	r2, [pc, #180]	@ (34182a74 <HAL_RCC_OscConfig+0x278>)
341829be:	2102      	movs	r1, #2
341829c0:	4293      	cmp	r3, r2
341829c2:	f000 82f3 	beq.w	34182fac <HAL_RCC_OscConfig+0x7b0>
341829c6:	4a2a      	ldr	r2, [pc, #168]	@ (34182a70 <HAL_RCC_OscConfig+0x274>)
341829c8:	4b28      	ldr	r3, [pc, #160]	@ (34182a6c <HAL_RCC_OscConfig+0x270>)
341829ca:	6011      	str	r1, [r2, #0]
341829cc:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341829ce:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
341829d2:	641a      	str	r2, [r3, #64]	@ 0x40
341829d4:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341829d6:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
341829da:	641a      	str	r2, [r3, #64]	@ 0x40
341829dc:	f7ff fb2a 	bl	34182034 <HAL_GetTick>
341829e0:	4607      	mov	r7, r0
341829e2:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 34182a6c <HAL_RCC_OscConfig+0x270>
341829e6:	f8d8 3004 	ldr.w	r3, [r8, #4]
341829ea:	079b      	lsls	r3, r3, #30
341829ec:	d411      	bmi.n	34182a12 <HAL_RCC_OscConfig+0x216>
341829ee:	f7ff fb21 	bl	34182034 <HAL_GetTick>
341829f2:	f241 3388 	movw	r3, #5000	@ 0x1388
341829f6:	1bc0      	subs	r0, r0, r7
341829f8:	4298      	cmp	r0, r3
341829fa:	d9f4      	bls.n	341829e6 <HAL_RCC_OscConfig+0x1ea>
341829fc:	e797      	b.n	3418292e <HAL_RCC_OscConfig+0x132>
341829fe:	9b00      	ldr	r3, [sp, #0]
34182a00:	05da      	lsls	r2, r3, #23
34182a02:	f57f af2b 	bpl.w	3418285c <HAL_RCC_OscConfig+0x60>
34182a06:	6863      	ldr	r3, [r4, #4]
34182a08:	b9a3      	cbnz	r3, 34182a34 <HAL_RCC_OscConfig+0x238>
34182a0a:	2001      	movs	r0, #1
34182a0c:	b003      	add	sp, #12
34182a0e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182a12:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34182a14:	bb82      	cbnz	r2, 34182a78 <HAL_RCC_OscConfig+0x27c>
34182a16:	6c62      	ldr	r2, [r4, #68]	@ 0x44
34182a18:	2a00      	cmp	r2, #0
34182a1a:	d161      	bne.n	34182ae0 <HAL_RCC_OscConfig+0x2e4>
34182a1c:	6e22      	ldr	r2, [r4, #96]	@ 0x60
34182a1e:	2a00      	cmp	r2, #0
34182a20:	f040 809c 	bne.w	34182b5c <HAL_RCC_OscConfig+0x360>
34182a24:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
34182a26:	2a00      	cmp	r2, #0
34182a28:	f040 80ea 	bne.w	34182c00 <HAL_RCC_OscConfig+0x404>
34182a2c:	2000      	movs	r0, #0
34182a2e:	b003      	add	sp, #12
34182a30:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34182a34:	f7ff fafe 	bl	34182034 <HAL_GetTick>
34182a38:	f8df a030 	ldr.w	sl, [pc, #48]	@ 34182a6c <HAL_RCC_OscConfig+0x270>
34182a3c:	4681      	mov	r9, r0
34182a3e:	e006      	b.n	34182a4e <HAL_RCC_OscConfig+0x252>
34182a40:	f7ff faf8 	bl	34182034 <HAL_GetTick>
34182a44:	eba0 0009 	sub.w	r0, r0, r9
34182a48:	2864      	cmp	r0, #100	@ 0x64
34182a4a:	f63f af70 	bhi.w	3418292e <HAL_RCC_OscConfig+0x132>
34182a4e:	f8da 3004 	ldr.w	r3, [sl, #4]
34182a52:	06da      	lsls	r2, r3, #27
34182a54:	d5f4      	bpl.n	34182a40 <HAL_RCC_OscConfig+0x244>
34182a56:	f7ff faed 	bl	34182034 <HAL_GetTick>
34182a5a:	4681      	mov	r9, r0
34182a5c:	f7ff faea 	bl	34182034 <HAL_GetTick>
34182a60:	eba0 0009 	sub.w	r0, r0, r9
34182a64:	2801      	cmp	r0, #1
34182a66:	d9f9      	bls.n	34182a5c <HAL_RCC_OscConfig+0x260>
34182a68:	e728      	b.n	341828bc <HAL_RCC_OscConfig+0xc0>
34182a6a:	bf00      	nop
34182a6c:	56028000 	.word	0x56028000
34182a70:	56029000 	.word	0x56029000
34182a74:	00018002 	.word	0x00018002
34182a78:	4fb8      	ldr	r7, [pc, #736]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182a7a:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
34182a7c:	6b20      	ldr	r0, [r4, #48]	@ 0x30
34182a7e:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
34182a82:	021b      	lsls	r3, r3, #8
34182a84:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182a88:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
34182a8a:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182a8e:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182a92:	4303      	orrs	r3, r0
34182a94:	4299      	cmp	r1, r3
34182a96:	f000 81e4 	beq.w	34182e62 <HAL_RCC_OscConfig+0x666>
34182a9a:	4bb0      	ldr	r3, [pc, #704]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182a9c:	685b      	ldr	r3, [r3, #4]
34182a9e:	4baf      	ldr	r3, [pc, #700]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182aa0:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182aa4:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
34182aa8:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182aac:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
34182ab0:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182ab4:	f000 81ad 	beq.w	34182e12 <HAL_RCC_OscConfig+0x616>
34182ab8:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182abc:	d108      	bne.n	34182ad0 <HAL_RCC_OscConfig+0x2d4>
34182abe:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
34182ac2:	d0a2      	beq.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182ac4:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
34182ac8:	d09f      	beq.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182aca:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
34182ace:	d09c      	beq.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182ad0:	2000      	movs	r0, #0
34182ad2:	f104 0128 	add.w	r1, r4, #40	@ 0x28
34182ad6:	f7ff fdb3 	bl	34182640 <RCC_PLL_Config>
34182ada:	2800      	cmp	r0, #0
34182adc:	d09b      	beq.n	34182a16 <HAL_RCC_OscConfig+0x21a>
34182ade:	e794      	b.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182ae0:	4f9e      	ldr	r7, [pc, #632]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182ae2:	6d63      	ldr	r3, [r4, #84]	@ 0x54
34182ae4:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
34182ae6:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
34182aea:	021b      	lsls	r3, r3, #8
34182aec:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182af0:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34182af2:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182af6:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182afa:	4303      	orrs	r3, r0
34182afc:	4299      	cmp	r1, r3
34182afe:	f000 81d6 	beq.w	34182eae <HAL_RCC_OscConfig+0x6b2>
34182b02:	4b96      	ldr	r3, [pc, #600]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182b04:	685b      	ldr	r3, [r3, #4]
34182b06:	4b95      	ldr	r3, [pc, #596]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182b08:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182b0c:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182b10:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182b14:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182b18:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182b1c:	f000 817e 	beq.w	34182e1c <HAL_RCC_OscConfig+0x620>
34182b20:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182b24:	d111      	bne.n	34182b4a <HAL_RCC_OscConfig+0x34e>
34182b26:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182b2a:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182b2e:	f43f af6c 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182b32:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182b36:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34182b3a:	f43f af66 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182b3e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182b42:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34182b46:	f43f af60 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182b4a:	2001      	movs	r0, #1
34182b4c:	f104 0144 	add.w	r1, r4, #68	@ 0x44
34182b50:	f7ff fd76 	bl	34182640 <RCC_PLL_Config>
34182b54:	2800      	cmp	r0, #0
34182b56:	f43f af61 	beq.w	34182a1c <HAL_RCC_OscConfig+0x220>
34182b5a:	e756      	b.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182b5c:	4f7f      	ldr	r7, [pc, #508]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182b5e:	6f23      	ldr	r3, [r4, #112]	@ 0x70
34182b60:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34182b62:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
34182b66:	021b      	lsls	r3, r3, #8
34182b68:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182b6c:	6e60      	ldr	r0, [r4, #100]	@ 0x64
34182b6e:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182b72:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182b76:	4303      	orrs	r3, r0
34182b78:	4299      	cmp	r1, r3
34182b7a:	f000 81c7 	beq.w	34182f0c <HAL_RCC_OscConfig+0x710>
34182b7e:	4b77      	ldr	r3, [pc, #476]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182b80:	685b      	ldr	r3, [r3, #4]
34182b82:	4b76      	ldr	r3, [pc, #472]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182b84:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182b88:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182b8c:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182b90:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182b94:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182b98:	f000 8147 	beq.w	34182e2a <HAL_RCC_OscConfig+0x62e>
34182b9c:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182ba0:	d111      	bne.n	34182bc6 <HAL_RCC_OscConfig+0x3ca>
34182ba2:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182ba6:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34182baa:	f43f af2e 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182bae:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182bb2:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182bb6:	f43f af28 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182bba:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182bbe:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182bc2:	f43f af22 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182bc6:	2002      	movs	r0, #2
34182bc8:	f104 0160 	add.w	r1, r4, #96	@ 0x60
34182bcc:	f7ff fd38 	bl	34182640 <RCC_PLL_Config>
34182bd0:	2800      	cmp	r0, #0
34182bd2:	f43f af27 	beq.w	34182a24 <HAL_RCC_OscConfig+0x228>
34182bd6:	e718      	b.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182bd8:	9a00      	ldr	r2, [sp, #0]
34182bda:	05d2      	lsls	r2, r2, #23
34182bdc:	f57f ae7f 	bpl.w	341828de <HAL_RCC_OscConfig+0xe2>
34182be0:	69e2      	ldr	r2, [r4, #28]
34182be2:	2a00      	cmp	r2, #0
34182be4:	f43f af11 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182be8:	495c      	ldr	r1, [pc, #368]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182bea:	6a60      	ldr	r0, [r4, #36]	@ 0x24
34182bec:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
34182bee:	071f      	lsls	r7, r3, #28
34182bf0:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
34182bf4:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182bf8:	644a      	str	r2, [r1, #68]	@ 0x44
34182bfa:	f57f aed1 	bpl.w	341829a0 <HAL_RCC_OscConfig+0x1a4>
34182bfe:	e6b8      	b.n	34182972 <HAL_RCC_OscConfig+0x176>
34182c00:	4f56      	ldr	r7, [pc, #344]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182c02:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
34182c06:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
34182c0a:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
34182c0e:	021b      	lsls	r3, r3, #8
34182c10:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182c14:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34182c18:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182c1c:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182c20:	4303      	orrs	r3, r0
34182c22:	4299      	cmp	r1, r3
34182c24:	f000 80bc 	beq.w	34182da0 <HAL_RCC_OscConfig+0x5a4>
34182c28:	4b4c      	ldr	r3, [pc, #304]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182c2a:	685b      	ldr	r3, [r3, #4]
34182c2c:	4b4b      	ldr	r3, [pc, #300]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182c2e:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182c32:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182c36:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182c3a:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182c3e:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182c42:	f000 80f9 	beq.w	34182e38 <HAL_RCC_OscConfig+0x63c>
34182c46:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182c4a:	d111      	bne.n	34182c70 <HAL_RCC_OscConfig+0x474>
34182c4c:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182c50:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34182c54:	f43f aed9 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182c58:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182c5c:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182c60:	f43f aed3 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182c64:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182c68:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182c6c:	f43f aecd 	beq.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34182c70:	2003      	movs	r0, #3
34182c72:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
34182c76:	f7ff fce3 	bl	34182640 <RCC_PLL_Config>
34182c7a:	3800      	subs	r0, #0
34182c7c:	bf18      	it	ne
34182c7e:	2001      	movne	r0, #1
34182c80:	e6c4      	b.n	34182a0c <HAL_RCC_OscConfig+0x210>
34182c82:	2202      	movs	r2, #2
34182c84:	4b36      	ldr	r3, [pc, #216]	@ (34182d60 <HAL_RCC_OscConfig+0x564>)
34182c86:	4f35      	ldr	r7, [pc, #212]	@ (34182d5c <HAL_RCC_OscConfig+0x560>)
34182c88:	601a      	str	r2, [r3, #0]
34182c8a:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182c8c:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
34182c90:	643b      	str	r3, [r7, #64]	@ 0x40
34182c92:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182c94:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
34182c98:	643b      	str	r3, [r7, #64]	@ 0x40
34182c9a:	f7ff f9cb 	bl	34182034 <HAL_GetTick>
34182c9e:	4680      	mov	r8, r0
34182ca0:	687b      	ldr	r3, [r7, #4]
34182ca2:	0798      	lsls	r0, r3, #30
34182ca4:	f57f aeb5 	bpl.w	34182a12 <HAL_RCC_OscConfig+0x216>
34182ca8:	f7ff f9c4 	bl	34182034 <HAL_GetTick>
34182cac:	f241 3388 	movw	r3, #5000	@ 0x1388
34182cb0:	eba0 0008 	sub.w	r0, r0, r8
34182cb4:	4298      	cmp	r0, r3
34182cb6:	d9f3      	bls.n	34182ca0 <HAL_RCC_OscConfig+0x4a4>
34182cb8:	e639      	b.n	3418292e <HAL_RCC_OscConfig+0x132>
34182cba:	f1b8 0f00 	cmp.w	r8, #0
34182cbe:	f000 8099 	beq.w	34182df4 <HAL_RCC_OscConfig+0x5f8>
34182cc2:	f1bb 0f00 	cmp.w	fp, #0
34182cc6:	d103      	bne.n	34182cd0 <HAL_RCC_OscConfig+0x4d4>
34182cc8:	9a00      	ldr	r2, [sp, #0]
34182cca:	0551      	lsls	r1, r2, #21
34182ccc:	f53f ae3c 	bmi.w	34182948 <HAL_RCC_OscConfig+0x14c>
34182cd0:	9a01      	ldr	r2, [sp, #4]
34182cd2:	b91a      	cbnz	r2, 34182cdc <HAL_RCC_OscConfig+0x4e0>
34182cd4:	9a00      	ldr	r2, [sp, #0]
34182cd6:	0512      	lsls	r2, r2, #20
34182cd8:	f53f ae36 	bmi.w	34182948 <HAL_RCC_OscConfig+0x14c>
34182cdc:	68e3      	ldr	r3, [r4, #12]
34182cde:	2b00      	cmp	r3, #0
34182ce0:	f000 8170 	beq.w	34182fc4 <HAL_RCC_OscConfig+0x7c8>
34182ce4:	2308      	movs	r3, #8
34182ce6:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 34182d5c <HAL_RCC_OscConfig+0x560>
34182cea:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
34182cee:	f7ff f9a1 	bl	34182034 <HAL_GetTick>
34182cf2:	4682      	mov	sl, r0
34182cf4:	f8d9 3004 	ldr.w	r3, [r9, #4]
34182cf8:	071b      	lsls	r3, r3, #28
34182cfa:	f140 8171 	bpl.w	34182fe0 <HAL_RCC_OscConfig+0x7e4>
34182cfe:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182d02:	6922      	ldr	r2, [r4, #16]
34182d04:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
34182d08:	4313      	orrs	r3, r2
34182d0a:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182d0e:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
34182d12:	6962      	ldr	r2, [r4, #20]
34182d14:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
34182d18:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182d1c:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182d20:	6823      	ldr	r3, [r4, #0]
34182d22:	e5ce      	b.n	341828c2 <HAL_RCC_OscConfig+0xc6>
34182d24:	2001      	movs	r0, #1
34182d26:	4770      	bx	lr
34182d28:	2201      	movs	r2, #1
34182d2a:	4b0d      	ldr	r3, [pc, #52]	@ (34182d60 <HAL_RCC_OscConfig+0x564>)
34182d2c:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 34182d5c <HAL_RCC_OscConfig+0x560>
34182d30:	601a      	str	r2, [r3, #0]
34182d32:	f7ff f97f 	bl	34182034 <HAL_GetTick>
34182d36:	4607      	mov	r7, r0
34182d38:	e005      	b.n	34182d46 <HAL_RCC_OscConfig+0x54a>
34182d3a:	f7ff f97b 	bl	34182034 <HAL_GetTick>
34182d3e:	1bc0      	subs	r0, r0, r7
34182d40:	2801      	cmp	r0, #1
34182d42:	f63f adf4 	bhi.w	3418292e <HAL_RCC_OscConfig+0x132>
34182d46:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182d4a:	07d9      	lsls	r1, r3, #31
34182d4c:	d4f5      	bmi.n	34182d3a <HAL_RCC_OscConfig+0x53e>
34182d4e:	e626      	b.n	3418299e <HAL_RCC_OscConfig+0x1a2>
34182d50:	9b00      	ldr	r3, [sp, #0]
34182d52:	059b      	lsls	r3, r3, #22
34182d54:	f53f ae57 	bmi.w	34182a06 <HAL_RCC_OscConfig+0x20a>
34182d58:	e584      	b.n	34182864 <HAL_RCC_OscConfig+0x68>
34182d5a:	bf00      	nop
34182d5c:	56028000 	.word	0x56028000
34182d60:	56029000 	.word	0x56029000
34182d64:	f7ff f966 	bl	34182034 <HAL_GetTick>
34182d68:	eba0 0009 	sub.w	r0, r0, r9
34182d6c:	2864      	cmp	r0, #100	@ 0x64
34182d6e:	f63f adde 	bhi.w	3418292e <HAL_RCC_OscConfig+0x132>
34182d72:	f8da 3004 	ldr.w	r3, [sl, #4]
34182d76:	06d8      	lsls	r0, r3, #27
34182d78:	d4f4      	bmi.n	34182d64 <HAL_RCC_OscConfig+0x568>
34182d7a:	e59f      	b.n	341828bc <HAL_RCC_OscConfig+0xc0>
34182d7c:	f248 0210 	movw	r2, #32784	@ 0x8010
34182d80:	4293      	cmp	r3, r2
34182d82:	f000 813c 	beq.w	34182ffe <HAL_RCC_OscConfig+0x802>
34182d86:	4aaf      	ldr	r2, [pc, #700]	@ (34183044 <HAL_RCC_OscConfig+0x848>)
34182d88:	4293      	cmp	r3, r2
34182d8a:	f47f ad7b 	bne.w	34182884 <HAL_RCC_OscConfig+0x88>
34182d8e:	2110      	movs	r1, #16
34182d90:	4bad      	ldr	r3, [pc, #692]	@ (34183048 <HAL_RCC_OscConfig+0x84c>)
34182d92:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182d94:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
34182d98:	655a      	str	r2, [r3, #84]	@ 0x54
34182d9a:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182d9e:	e579      	b.n	34182894 <HAL_RCC_OscConfig+0x98>
34182da0:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
34182da4:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
34182da8:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182dac:	428b      	cmp	r3, r1
34182dae:	f47f af3b 	bne.w	34182c28 <HAL_RCC_OscConfig+0x42c>
34182db2:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
34182db6:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
34182dba:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
34182dbe:	061b      	lsls	r3, r3, #24
34182dc0:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182dc4:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182dc8:	4299      	cmp	r1, r3
34182dca:	f47f af2d 	bne.w	34182c28 <HAL_RCC_OscConfig+0x42c>
34182dce:	687b      	ldr	r3, [r7, #4]
34182dd0:	0518      	lsls	r0, r3, #20
34182dd2:	f100 818d 	bmi.w	341830f0 <HAL_RCC_OscConfig+0x8f4>
34182dd6:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
34182dda:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182dde:	687b      	ldr	r3, [r7, #4]
34182de0:	f040 8166 	bne.w	341830b0 <HAL_RCC_OscConfig+0x8b4>
34182de4:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34182de8:	f040 81be 	bne.w	34183168 <HAL_RCC_OscConfig+0x96c>
34182dec:	2a01      	cmp	r2, #1
34182dee:	f43f ae1d 	beq.w	34182a2c <HAL_RCC_OscConfig+0x230>
34182df2:	e71b      	b.n	34182c2c <HAL_RCC_OscConfig+0x430>
34182df4:	9a00      	ldr	r2, [sp, #0]
34182df6:	0590      	lsls	r0, r2, #22
34182df8:	f53f ada6 	bmi.w	34182948 <HAL_RCC_OscConfig+0x14c>
34182dfc:	e761      	b.n	34182cc2 <HAL_RCC_OscConfig+0x4c6>
34182dfe:	9a00      	ldr	r2, [sp, #0]
34182e00:	0550      	lsls	r0, r2, #21
34182e02:	f53f aeed 	bmi.w	34182be0 <HAL_RCC_OscConfig+0x3e4>
34182e06:	e572      	b.n	341828ee <HAL_RCC_OscConfig+0xf2>
34182e08:	9a00      	ldr	r2, [sp, #0]
34182e0a:	0511      	lsls	r1, r2, #20
34182e0c:	f57f ad74 	bpl.w	341828f8 <HAL_RCC_OscConfig+0xfc>
34182e10:	e6e6      	b.n	34182be0 <HAL_RCC_OscConfig+0x3e4>
34182e12:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
34182e16:	f47f ae4f 	bne.w	34182ab8 <HAL_RCC_OscConfig+0x2bc>
34182e1a:	e5f6      	b.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182e1c:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182e20:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
34182e24:	f47f ae7c 	bne.w	34182b20 <HAL_RCC_OscConfig+0x324>
34182e28:	e5ef      	b.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182e2a:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182e2e:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34182e32:	f47f aeb3 	bne.w	34182b9c <HAL_RCC_OscConfig+0x3a0>
34182e36:	e5e8      	b.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182e38:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182e3c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182e40:	f47f af01 	bne.w	34182c46 <HAL_RCC_OscConfig+0x44a>
34182e44:	e5e1      	b.n	34182a0a <HAL_RCC_OscConfig+0x20e>
34182e46:	4a80      	ldr	r2, [pc, #512]	@ (34183048 <HAL_RCC_OscConfig+0x84c>)
34182e48:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182e4c:	e5c6      	b.n	341829dc <HAL_RCC_OscConfig+0x1e0>
34182e4e:	9b00      	ldr	r3, [sp, #0]
34182e50:	0558      	lsls	r0, r3, #21
34182e52:	f53f add8 	bmi.w	34182a06 <HAL_RCC_OscConfig+0x20a>
34182e56:	e509      	b.n	3418286c <HAL_RCC_OscConfig+0x70>
34182e58:	9b00      	ldr	r3, [sp, #0]
34182e5a:	0519      	lsls	r1, r3, #20
34182e5c:	f57f ad0b 	bpl.w	34182876 <HAL_RCC_OscConfig+0x7a>
34182e60:	e5d1      	b.n	34182a06 <HAL_RCC_OscConfig+0x20a>
34182e62:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
34182e66:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34182e68:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182e6c:	428b      	cmp	r3, r1
34182e6e:	f47f ae14 	bne.w	34182a9a <HAL_RCC_OscConfig+0x29e>
34182e72:	6c23      	ldr	r3, [r4, #64]	@ 0x40
34182e74:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
34182e78:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
34182e7a:	061b      	lsls	r3, r3, #24
34182e7c:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182e80:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182e84:	4299      	cmp	r1, r3
34182e86:	f47f ae08 	bne.w	34182a9a <HAL_RCC_OscConfig+0x29e>
34182e8a:	687b      	ldr	r3, [r7, #4]
34182e8c:	05d9      	lsls	r1, r3, #23
34182e8e:	f100 80f0 	bmi.w	34183072 <HAL_RCC_OscConfig+0x876>
34182e92:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
34182e96:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182e9a:	687b      	ldr	r3, [r7, #4]
34182e9c:	f040 80e3 	bne.w	34183066 <HAL_RCC_OscConfig+0x86a>
34182ea0:	05d8      	lsls	r0, r3, #23
34182ea2:	f100 8149 	bmi.w	34183138 <HAL_RCC_OscConfig+0x93c>
34182ea6:	2a01      	cmp	r2, #1
34182ea8:	f43f adb5 	beq.w	34182a16 <HAL_RCC_OscConfig+0x21a>
34182eac:	e5f7      	b.n	34182a9e <HAL_RCC_OscConfig+0x2a2>
34182eae:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
34182eb2:	6d21      	ldr	r1, [r4, #80]	@ 0x50
34182eb4:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182eb8:	428b      	cmp	r3, r1
34182eba:	f47f ae22 	bne.w	34182b02 <HAL_RCC_OscConfig+0x306>
34182ebe:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
34182ec0:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
34182ec4:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34182ec6:	061b      	lsls	r3, r3, #24
34182ec8:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182ecc:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182ed0:	4299      	cmp	r1, r3
34182ed2:	f47f ae16 	bne.w	34182b02 <HAL_RCC_OscConfig+0x306>
34182ed6:	687b      	ldr	r3, [r7, #4]
34182ed8:	059b      	lsls	r3, r3, #22
34182eda:	f100 80a4 	bmi.w	34183026 <HAL_RCC_OscConfig+0x82a>
34182ede:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
34182ee2:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182ee6:	687b      	ldr	r3, [r7, #4]
34182ee8:	f040 8096 	bne.w	34183018 <HAL_RCC_OscConfig+0x81c>
34182eec:	059f      	lsls	r7, r3, #22
34182eee:	f100 811c 	bmi.w	3418312a <HAL_RCC_OscConfig+0x92e>
34182ef2:	2a01      	cmp	r2, #1
34182ef4:	f43f ad92 	beq.w	34182a1c <HAL_RCC_OscConfig+0x220>
34182ef8:	e605      	b.n	34182b06 <HAL_RCC_OscConfig+0x30a>
34182efa:	4a53      	ldr	r2, [pc, #332]	@ (34183048 <HAL_RCC_OscConfig+0x84c>)
34182efc:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182f00:	e4c8      	b.n	34182894 <HAL_RCC_OscConfig+0x98>
34182f02:	9a00      	ldr	r2, [sp, #0]
34182f04:	0597      	lsls	r7, r2, #22
34182f06:	f53f ae6b 	bmi.w	34182be0 <HAL_RCC_OscConfig+0x3e4>
34182f0a:	e4ec      	b.n	341828e6 <HAL_RCC_OscConfig+0xea>
34182f0c:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
34182f10:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
34182f12:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182f16:	428b      	cmp	r3, r1
34182f18:	f47f ae31 	bne.w	34182b7e <HAL_RCC_OscConfig+0x382>
34182f1c:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
34182f1e:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
34182f22:	6f60      	ldr	r0, [r4, #116]	@ 0x74
34182f24:	061b      	lsls	r3, r3, #24
34182f26:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182f2a:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182f2e:	4299      	cmp	r1, r3
34182f30:	f47f ae25 	bne.w	34182b7e <HAL_RCC_OscConfig+0x382>
34182f34:	687b      	ldr	r3, [r7, #4]
34182f36:	055b      	lsls	r3, r3, #21
34182f38:	f100 80c1 	bmi.w	341830be <HAL_RCC_OscConfig+0x8c2>
34182f3c:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182f40:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182f44:	687b      	ldr	r3, [r7, #4]
34182f46:	f040 80ad 	bne.w	341830a4 <HAL_RCC_OscConfig+0x8a8>
34182f4a:	055f      	lsls	r7, r3, #21
34182f4c:	f100 80ef 	bmi.w	3418312e <HAL_RCC_OscConfig+0x932>
34182f50:	2a01      	cmp	r2, #1
34182f52:	f43f ad67 	beq.w	34182a24 <HAL_RCC_OscConfig+0x228>
34182f56:	e614      	b.n	34182b82 <HAL_RCC_OscConfig+0x386>
34182f58:	2204      	movs	r2, #4
34182f5a:	4b3c      	ldr	r3, [pc, #240]	@ (3418304c <HAL_RCC_OscConfig+0x850>)
34182f5c:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 34183048 <HAL_RCC_OscConfig+0x84c>
34182f60:	601a      	str	r2, [r3, #0]
34182f62:	f7ff f867 	bl	34182034 <HAL_GetTick>
34182f66:	4607      	mov	r7, r0
34182f68:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182f6c:	075b      	lsls	r3, r3, #29
34182f6e:	d40a      	bmi.n	34182f86 <HAL_RCC_OscConfig+0x78a>
34182f70:	6823      	ldr	r3, [r4, #0]
34182f72:	e4fc      	b.n	3418296e <HAL_RCC_OscConfig+0x172>
34182f74:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182f76:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34182f78:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
34182f7c:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182f80:	647b      	str	r3, [r7, #68]	@ 0x44
34182f82:	6823      	ldr	r3, [r4, #0]
34182f84:	e4f3      	b.n	3418296e <HAL_RCC_OscConfig+0x172>
34182f86:	f7ff f855 	bl	34182034 <HAL_GetTick>
34182f8a:	1bc3      	subs	r3, r0, r7
34182f8c:	2b01      	cmp	r3, #1
34182f8e:	d9eb      	bls.n	34182f68 <HAL_RCC_OscConfig+0x76c>
34182f90:	e4cd      	b.n	3418292e <HAL_RCC_OscConfig+0x132>
34182f92:	2102      	movs	r1, #2
34182f94:	4b2c      	ldr	r3, [pc, #176]	@ (34183048 <HAL_RCC_OscConfig+0x84c>)
34182f96:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182f98:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182f9c:	641a      	str	r2, [r3, #64]	@ 0x40
34182f9e:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182fa0:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182fa4:	641a      	str	r2, [r3, #64]	@ 0x40
34182fa6:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182faa:	e517      	b.n	341829dc <HAL_RCC_OscConfig+0x1e0>
34182fac:	4b26      	ldr	r3, [pc, #152]	@ (34183048 <HAL_RCC_OscConfig+0x84c>)
34182fae:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182fb0:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182fb4:	641a      	str	r2, [r3, #64]	@ 0x40
34182fb6:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182fb8:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
34182fbc:	641a      	str	r2, [r3, #64]	@ 0x40
34182fbe:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182fc2:	e50b      	b.n	341829dc <HAL_RCC_OscConfig+0x1e0>
34182fc4:	2208      	movs	r2, #8
34182fc6:	4b21      	ldr	r3, [pc, #132]	@ (3418304c <HAL_RCC_OscConfig+0x850>)
34182fc8:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 34183048 <HAL_RCC_OscConfig+0x84c>
34182fcc:	601a      	str	r2, [r3, #0]
34182fce:	f7ff f831 	bl	34182034 <HAL_GetTick>
34182fd2:	4681      	mov	r9, r0
34182fd4:	f8da 3004 	ldr.w	r3, [sl, #4]
34182fd8:	0718      	lsls	r0, r3, #28
34182fda:	d409      	bmi.n	34182ff0 <HAL_RCC_OscConfig+0x7f4>
34182fdc:	6823      	ldr	r3, [r4, #0]
34182fde:	e470      	b.n	341828c2 <HAL_RCC_OscConfig+0xc6>
34182fe0:	f7ff f828 	bl	34182034 <HAL_GetTick>
34182fe4:	eba0 030a 	sub.w	r3, r0, sl
34182fe8:	2b01      	cmp	r3, #1
34182fea:	f67f ae83 	bls.w	34182cf4 <HAL_RCC_OscConfig+0x4f8>
34182fee:	e49e      	b.n	3418292e <HAL_RCC_OscConfig+0x132>
34182ff0:	f7ff f820 	bl	34182034 <HAL_GetTick>
34182ff4:	eba0 0309 	sub.w	r3, r0, r9
34182ff8:	2b01      	cmp	r3, #1
34182ffa:	d9eb      	bls.n	34182fd4 <HAL_RCC_OscConfig+0x7d8>
34182ffc:	e497      	b.n	3418292e <HAL_RCC_OscConfig+0x132>
34182ffe:	2110      	movs	r1, #16
34183000:	4b11      	ldr	r3, [pc, #68]	@ (34183048 <HAL_RCC_OscConfig+0x84c>)
34183002:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34183004:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34183008:	655a      	str	r2, [r3, #84]	@ 0x54
3418300a:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
3418300c:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34183010:	655a      	str	r2, [r3, #84]	@ 0x54
34183012:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34183016:	e43d      	b.n	34182894 <HAL_RCC_OscConfig+0x98>
34183018:	0598      	lsls	r0, r3, #22
3418301a:	f100 8081 	bmi.w	34183120 <HAL_RCC_OscConfig+0x924>
3418301e:	2a03      	cmp	r2, #3
34183020:	f43f acfc 	beq.w	34182a1c <HAL_RCC_OscConfig+0x220>
34183024:	e56f      	b.n	34182b06 <HAL_RCC_OscConfig+0x30a>
34183026:	687b      	ldr	r3, [r7, #4]
34183028:	0599      	lsls	r1, r3, #22
3418302a:	f100 808a 	bmi.w	34183142 <HAL_RCC_OscConfig+0x946>
3418302e:	2a02      	cmp	r2, #2
34183030:	f47f ad69 	bne.w	34182b06 <HAL_RCC_OscConfig+0x30a>
34183034:	f44f 7300 	mov.w	r3, #512	@ 0x200
34183038:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
3418303c:	f7fe fffa 	bl	34182034 <HAL_GetTick>
34183040:	4680      	mov	r8, r0
34183042:	e00c      	b.n	3418305e <HAL_RCC_OscConfig+0x862>
34183044:	00018010 	.word	0x00018010
34183048:	56028000 	.word	0x56028000
3418304c:	56029000 	.word	0x56029000
34183050:	f7fe fff0 	bl	34182034 <HAL_GetTick>
34183054:	eba0 0008 	sub.w	r0, r0, r8
34183058:	2801      	cmp	r0, #1
3418305a:	f63f acd6 	bhi.w	34182a0a <HAL_RCC_OscConfig+0x20e>
3418305e:	687b      	ldr	r3, [r7, #4]
34183060:	059a      	lsls	r2, r3, #22
34183062:	d5f5      	bpl.n	34183050 <HAL_RCC_OscConfig+0x854>
34183064:	e4da      	b.n	34182a1c <HAL_RCC_OscConfig+0x220>
34183066:	05d9      	lsls	r1, r3, #23
34183068:	d46d      	bmi.n	34183146 <HAL_RCC_OscConfig+0x94a>
3418306a:	2a03      	cmp	r2, #3
3418306c:	f43f acd3 	beq.w	34182a16 <HAL_RCC_OscConfig+0x21a>
34183070:	e515      	b.n	34182a9e <HAL_RCC_OscConfig+0x2a2>
34183072:	687b      	ldr	r3, [r7, #4]
34183074:	05db      	lsls	r3, r3, #23
34183076:	d468      	bmi.n	3418314a <HAL_RCC_OscConfig+0x94e>
34183078:	2a02      	cmp	r2, #2
3418307a:	f47f ad10 	bne.w	34182a9e <HAL_RCC_OscConfig+0x2a2>
3418307e:	f44f 7380 	mov.w	r3, #256	@ 0x100
34183082:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34183086:	f7fe ffd5 	bl	34182034 <HAL_GetTick>
3418308a:	4680      	mov	r8, r0
3418308c:	e006      	b.n	3418309c <HAL_RCC_OscConfig+0x8a0>
3418308e:	f7fe ffd1 	bl	34182034 <HAL_GetTick>
34183092:	eba0 0008 	sub.w	r0, r0, r8
34183096:	2801      	cmp	r0, #1
34183098:	f63f acb7 	bhi.w	34182a0a <HAL_RCC_OscConfig+0x20e>
3418309c:	687b      	ldr	r3, [r7, #4]
3418309e:	05da      	lsls	r2, r3, #23
341830a0:	d5f5      	bpl.n	3418308e <HAL_RCC_OscConfig+0x892>
341830a2:	e4b8      	b.n	34182a16 <HAL_RCC_OscConfig+0x21a>
341830a4:	0558      	lsls	r0, r3, #21
341830a6:	d452      	bmi.n	3418314e <HAL_RCC_OscConfig+0x952>
341830a8:	2a03      	cmp	r2, #3
341830aa:	f43f acbb 	beq.w	34182a24 <HAL_RCC_OscConfig+0x228>
341830ae:	e568      	b.n	34182b82 <HAL_RCC_OscConfig+0x386>
341830b0:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341830b4:	d14f      	bne.n	34183156 <HAL_RCC_OscConfig+0x95a>
341830b6:	2a03      	cmp	r2, #3
341830b8:	f43f acb8 	beq.w	34182a2c <HAL_RCC_OscConfig+0x230>
341830bc:	e5b6      	b.n	34182c2c <HAL_RCC_OscConfig+0x430>
341830be:	687b      	ldr	r3, [r7, #4]
341830c0:	0559      	lsls	r1, r3, #21
341830c2:	d446      	bmi.n	34183152 <HAL_RCC_OscConfig+0x956>
341830c4:	2a02      	cmp	r2, #2
341830c6:	f47f ad5c 	bne.w	34182b82 <HAL_RCC_OscConfig+0x386>
341830ca:	f44f 6380 	mov.w	r3, #1024	@ 0x400
341830ce:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341830d2:	f7fe ffaf 	bl	34182034 <HAL_GetTick>
341830d6:	4680      	mov	r8, r0
341830d8:	e006      	b.n	341830e8 <HAL_RCC_OscConfig+0x8ec>
341830da:	f7fe ffab 	bl	34182034 <HAL_GetTick>
341830de:	eba0 0008 	sub.w	r0, r0, r8
341830e2:	2801      	cmp	r0, #1
341830e4:	f63f ac91 	bhi.w	34182a0a <HAL_RCC_OscConfig+0x20e>
341830e8:	687b      	ldr	r3, [r7, #4]
341830ea:	055b      	lsls	r3, r3, #21
341830ec:	d5f5      	bpl.n	341830da <HAL_RCC_OscConfig+0x8de>
341830ee:	e499      	b.n	34182a24 <HAL_RCC_OscConfig+0x228>
341830f0:	687b      	ldr	r3, [r7, #4]
341830f2:	0519      	lsls	r1, r3, #20
341830f4:	d436      	bmi.n	34183164 <HAL_RCC_OscConfig+0x968>
341830f6:	2a02      	cmp	r2, #2
341830f8:	f47f ad98 	bne.w	34182c2c <HAL_RCC_OscConfig+0x430>
341830fc:	f44f 6300 	mov.w	r3, #2048	@ 0x800
34183100:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34183104:	f7fe ff96 	bl	34182034 <HAL_GetTick>
34183108:	4604      	mov	r4, r0
3418310a:	e005      	b.n	34183118 <HAL_RCC_OscConfig+0x91c>
3418310c:	f7fe ff92 	bl	34182034 <HAL_GetTick>
34183110:	1b00      	subs	r0, r0, r4
34183112:	2801      	cmp	r0, #1
34183114:	f63f ac79 	bhi.w	34182a0a <HAL_RCC_OscConfig+0x20e>
34183118:	687b      	ldr	r3, [r7, #4]
3418311a:	051b      	lsls	r3, r3, #20
3418311c:	d5f6      	bpl.n	3418310c <HAL_RCC_OscConfig+0x910>
3418311e:	e485      	b.n	34182a2c <HAL_RCC_OscConfig+0x230>
34183120:	2303      	movs	r3, #3
34183122:	429a      	cmp	r2, r3
34183124:	f43f ac7a 	beq.w	34182a1c <HAL_RCC_OscConfig+0x220>
34183128:	e4ed      	b.n	34182b06 <HAL_RCC_OscConfig+0x30a>
3418312a:	2301      	movs	r3, #1
3418312c:	e7f9      	b.n	34183122 <HAL_RCC_OscConfig+0x926>
3418312e:	2301      	movs	r3, #1
34183130:	429a      	cmp	r2, r3
34183132:	f43f ac77 	beq.w	34182a24 <HAL_RCC_OscConfig+0x228>
34183136:	e524      	b.n	34182b82 <HAL_RCC_OscConfig+0x386>
34183138:	2301      	movs	r3, #1
3418313a:	429a      	cmp	r2, r3
3418313c:	f43f ac6b 	beq.w	34182a16 <HAL_RCC_OscConfig+0x21a>
34183140:	e4ad      	b.n	34182a9e <HAL_RCC_OscConfig+0x2a2>
34183142:	2302      	movs	r3, #2
34183144:	e7ed      	b.n	34183122 <HAL_RCC_OscConfig+0x926>
34183146:	2303      	movs	r3, #3
34183148:	e7f7      	b.n	3418313a <HAL_RCC_OscConfig+0x93e>
3418314a:	2302      	movs	r3, #2
3418314c:	e7f5      	b.n	3418313a <HAL_RCC_OscConfig+0x93e>
3418314e:	2303      	movs	r3, #3
34183150:	e7ee      	b.n	34183130 <HAL_RCC_OscConfig+0x934>
34183152:	2302      	movs	r3, #2
34183154:	e7ec      	b.n	34183130 <HAL_RCC_OscConfig+0x934>
34183156:	2303      	movs	r3, #3
34183158:	429a      	cmp	r2, r3
3418315a:	f04f 0000 	mov.w	r0, #0
3418315e:	f43f ac55 	beq.w	34182a0c <HAL_RCC_OscConfig+0x210>
34183162:	e563      	b.n	34182c2c <HAL_RCC_OscConfig+0x430>
34183164:	2302      	movs	r3, #2
34183166:	e7f7      	b.n	34183158 <HAL_RCC_OscConfig+0x95c>
34183168:	2301      	movs	r3, #1
3418316a:	e7f5      	b.n	34183158 <HAL_RCC_OscConfig+0x95c>

3418316c <HAL_RCC_GetCpuClockFreq>:
3418316c:	4a22      	ldr	r2, [pc, #136]	@ (341831f8 <HAL_RCC_GetCpuClockFreq+0x8c>)
3418316e:	6a13      	ldr	r3, [r2, #32]
34183170:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34183174:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34183178:	d01e      	beq.n	341831b8 <HAL_RCC_GetCpuClockFreq+0x4c>
3418317a:	d805      	bhi.n	34183188 <HAL_RCC_GetCpuClockFreq+0x1c>
3418317c:	b1f3      	cbz	r3, 341831bc <HAL_RCC_GetCpuClockFreq+0x50>
3418317e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34183180:	059b      	lsls	r3, r3, #22
34183182:	d523      	bpl.n	341831cc <HAL_RCC_GetCpuClockFreq+0x60>
34183184:	481d      	ldr	r0, [pc, #116]	@ (341831fc <HAL_RCC_GetCpuClockFreq+0x90>)
34183186:	4770      	bx	lr
34183188:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
3418318c:	d11c      	bne.n	341831c8 <HAL_RCC_GetCpuClockFreq+0x5c>
3418318e:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
34183192:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34183196:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418319a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418319e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341831a2:	b510      	push	{r4, lr}
341831a4:	f100 0401 	add.w	r4, r0, #1
341831a8:	d01a      	beq.n	341831e0 <HAL_RCC_GetCpuClockFreq+0x74>
341831aa:	d811      	bhi.n	341831d0 <HAL_RCC_GetCpuClockFreq+0x64>
341831ac:	b1fb      	cbz	r3, 341831ee <HAL_RCC_GetCpuClockFreq+0x82>
341831ae:	f002 fae5 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
341831b2:	fbb0 f0f4 	udiv	r0, r0, r4
341831b6:	bd10      	pop	{r4, pc}
341831b8:	4811      	ldr	r0, [pc, #68]	@ (34183200 <HAL_RCC_GetCpuClockFreq+0x94>)
341831ba:	4770      	bx	lr
341831bc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341831be:	4811      	ldr	r0, [pc, #68]	@ (34183204 <HAL_RCC_GetCpuClockFreq+0x98>)
341831c0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341831c4:	40d8      	lsrs	r0, r3
341831c6:	4770      	bx	lr
341831c8:	2000      	movs	r0, #0
341831ca:	4770      	bx	lr
341831cc:	480e      	ldr	r0, [pc, #56]	@ (34183208 <HAL_RCC_GetCpuClockFreq+0x9c>)
341831ce:	4770      	bx	lr
341831d0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341831d4:	d109      	bne.n	341831ea <HAL_RCC_GetCpuClockFreq+0x7e>
341831d6:	f002 fc45 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
341831da:	fbb0 f0f4 	udiv	r0, r0, r4
341831de:	bd10      	pop	{r4, pc}
341831e0:	f002 fb86 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
341831e4:	fbb0 f0f4 	udiv	r0, r0, r4
341831e8:	bd10      	pop	{r4, pc}
341831ea:	2000      	movs	r0, #0
341831ec:	bd10      	pop	{r4, pc}
341831ee:	f002 fa0b 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
341831f2:	fbb0 f0f4 	udiv	r0, r0, r4
341831f6:	bd10      	pop	{r4, pc}
341831f8:	56028000 	.word	0x56028000
341831fc:	00f42400 	.word	0x00f42400
34183200:	02dc6c00 	.word	0x02dc6c00
34183204:	03d09000 	.word	0x03d09000
34183208:	003d0900 	.word	0x003d0900

3418320c <HAL_RCC_ClockConfig>:
3418320c:	2800      	cmp	r0, #0
3418320e:	f000 811b 	beq.w	34183448 <HAL_RCC_ClockConfig+0x23c>
34183212:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34183216:	6803      	ldr	r3, [r0, #0]
34183218:	4604      	mov	r4, r0
3418321a:	f013 0108 	ands.w	r1, r3, #8
3418321e:	d00b      	beq.n	34183238 <HAL_RCC_ClockConfig+0x2c>
34183220:	4896      	ldr	r0, [pc, #600]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183222:	6925      	ldr	r5, [r4, #16]
34183224:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34183226:	f002 0207 	and.w	r2, r2, #7
3418322a:	4295      	cmp	r5, r2
3418322c:	d904      	bls.n	34183238 <HAL_RCC_ClockConfig+0x2c>
3418322e:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34183230:	f022 0207 	bic.w	r2, r2, #7
34183234:	432a      	orrs	r2, r5
34183236:	6242      	str	r2, [r0, #36]	@ 0x24
34183238:	f013 0010 	ands.w	r0, r3, #16
3418323c:	d00b      	beq.n	34183256 <HAL_RCC_ClockConfig+0x4a>
3418323e:	4d8f      	ldr	r5, [pc, #572]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183240:	6966      	ldr	r6, [r4, #20]
34183242:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34183244:	f002 0270 	and.w	r2, r2, #112	@ 0x70
34183248:	4296      	cmp	r6, r2
3418324a:	d904      	bls.n	34183256 <HAL_RCC_ClockConfig+0x4a>
3418324c:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
3418324e:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
34183252:	4332      	orrs	r2, r6
34183254:	626a      	str	r2, [r5, #36]	@ 0x24
34183256:	f013 0520 	ands.w	r5, r3, #32
3418325a:	d00b      	beq.n	34183274 <HAL_RCC_ClockConfig+0x68>
3418325c:	4e87      	ldr	r6, [pc, #540]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
3418325e:	69a7      	ldr	r7, [r4, #24]
34183260:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34183262:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
34183266:	4297      	cmp	r7, r2
34183268:	d904      	bls.n	34183274 <HAL_RCC_ClockConfig+0x68>
3418326a:	6a72      	ldr	r2, [r6, #36]	@ 0x24
3418326c:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
34183270:	433a      	orrs	r2, r7
34183272:	6272      	str	r2, [r6, #36]	@ 0x24
34183274:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
34183278:	d00d      	beq.n	34183296 <HAL_RCC_ClockConfig+0x8a>
3418327a:	4f80      	ldr	r7, [pc, #512]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
3418327c:	f8d4 c01c 	ldr.w	ip, [r4, #28]
34183280:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34183282:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34183286:	4594      	cmp	ip, r2
34183288:	d905      	bls.n	34183296 <HAL_RCC_ClockConfig+0x8a>
3418328a:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
3418328c:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
34183290:	ea42 020c 	orr.w	r2, r2, ip
34183294:	627a      	str	r2, [r7, #36]	@ 0x24
34183296:	075f      	lsls	r7, r3, #29
34183298:	d53e      	bpl.n	34183318 <HAL_RCC_ClockConfig+0x10c>
3418329a:	4f78      	ldr	r7, [pc, #480]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
3418329c:	f8d4 c00c 	ldr.w	ip, [r4, #12]
341832a0:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341832a2:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
341832a6:	4594      	cmp	ip, r2
341832a8:	d905      	bls.n	341832b6 <HAL_RCC_ClockConfig+0xaa>
341832aa:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341832ac:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
341832b0:	ea42 020c 	orr.w	r2, r2, ip
341832b4:	627a      	str	r2, [r7, #36]	@ 0x24
341832b6:	07df      	lsls	r7, r3, #31
341832b8:	d46c      	bmi.n	34183394 <HAL_RCC_ClockConfig+0x188>
341832ba:	079b      	lsls	r3, r3, #30
341832bc:	f140 80a2 	bpl.w	34183404 <HAL_RCC_ClockConfig+0x1f8>
341832c0:	68a6      	ldr	r6, [r4, #8]
341832c2:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
341832c6:	f000 80ac 	beq.w	34183422 <HAL_RCC_ClockConfig+0x216>
341832ca:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
341832ce:	f000 80db 	beq.w	34183488 <HAL_RCC_ClockConfig+0x27c>
341832d2:	4b6a      	ldr	r3, [pc, #424]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
341832d4:	685b      	ldr	r3, [r3, #4]
341832d6:	2e00      	cmp	r6, #0
341832d8:	f040 80b8 	bne.w	3418344c <HAL_RCC_ClockConfig+0x240>
341832dc:	0718      	lsls	r0, r3, #28
341832de:	f140 80a5 	bpl.w	3418342c <HAL_RCC_ClockConfig+0x220>
341832e2:	4d66      	ldr	r5, [pc, #408]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
341832e4:	f241 3788 	movw	r7, #5000	@ 0x1388
341832e8:	6a2b      	ldr	r3, [r5, #32]
341832ea:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
341832ee:	4333      	orrs	r3, r6
341832f0:	622b      	str	r3, [r5, #32]
341832f2:	f7fe fe9f 	bl	34182034 <HAL_GetTick>
341832f6:	4606      	mov	r6, r0
341832f8:	e005      	b.n	34183306 <HAL_RCC_ClockConfig+0xfa>
341832fa:	f7fe fe9b 	bl	34182034 <HAL_GetTick>
341832fe:	1b80      	subs	r0, r0, r6
34183300:	42b8      	cmp	r0, r7
34183302:	f200 8099 	bhi.w	34183438 <HAL_RCC_ClockConfig+0x22c>
34183306:	6a2b      	ldr	r3, [r5, #32]
34183308:	68a2      	ldr	r2, [r4, #8]
3418330a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418330e:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34183312:	d1f2      	bne.n	341832fa <HAL_RCC_ClockConfig+0xee>
34183314:	6823      	ldr	r3, [r4, #0]
34183316:	e06b      	b.n	341833f0 <HAL_RCC_ClockConfig+0x1e4>
34183318:	07da      	lsls	r2, r3, #31
3418331a:	d43b      	bmi.n	34183394 <HAL_RCC_ClockConfig+0x188>
3418331c:	079b      	lsls	r3, r3, #30
3418331e:	d4cf      	bmi.n	341832c0 <HAL_RCC_ClockConfig+0xb4>
34183320:	b159      	cbz	r1, 3418333a <HAL_RCC_ClockConfig+0x12e>
34183322:	4a56      	ldr	r2, [pc, #344]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183324:	6921      	ldr	r1, [r4, #16]
34183326:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183328:	f003 0307 	and.w	r3, r3, #7
3418332c:	4299      	cmp	r1, r3
3418332e:	d204      	bcs.n	3418333a <HAL_RCC_ClockConfig+0x12e>
34183330:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183332:	f023 0307 	bic.w	r3, r3, #7
34183336:	430b      	orrs	r3, r1
34183338:	6253      	str	r3, [r2, #36]	@ 0x24
3418333a:	b158      	cbz	r0, 34183354 <HAL_RCC_ClockConfig+0x148>
3418333c:	4a4f      	ldr	r2, [pc, #316]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
3418333e:	6961      	ldr	r1, [r4, #20]
34183340:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183342:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34183346:	4299      	cmp	r1, r3
34183348:	d204      	bcs.n	34183354 <HAL_RCC_ClockConfig+0x148>
3418334a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418334c:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
34183350:	430b      	orrs	r3, r1
34183352:	6253      	str	r3, [r2, #36]	@ 0x24
34183354:	b15d      	cbz	r5, 3418336e <HAL_RCC_ClockConfig+0x162>
34183356:	4a49      	ldr	r2, [pc, #292]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183358:	69a1      	ldr	r1, [r4, #24]
3418335a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418335c:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
34183360:	4299      	cmp	r1, r3
34183362:	d204      	bcs.n	3418336e <HAL_RCC_ClockConfig+0x162>
34183364:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183366:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
3418336a:	430b      	orrs	r3, r1
3418336c:	6253      	str	r3, [r2, #36]	@ 0x24
3418336e:	b15e      	cbz	r6, 34183388 <HAL_RCC_ClockConfig+0x17c>
34183370:	4a42      	ldr	r2, [pc, #264]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183372:	69e1      	ldr	r1, [r4, #28]
34183374:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183376:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
3418337a:	4299      	cmp	r1, r3
3418337c:	d204      	bcs.n	34183388 <HAL_RCC_ClockConfig+0x17c>
3418337e:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183380:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
34183384:	430b      	orrs	r3, r1
34183386:	6253      	str	r3, [r2, #36]	@ 0x24
34183388:	4b3d      	ldr	r3, [pc, #244]	@ (34183480 <HAL_RCC_ClockConfig+0x274>)
3418338a:	6818      	ldr	r0, [r3, #0]
3418338c:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34183390:	f7fe be0c 	b.w	34181fac <HAL_InitTick>
34183394:	6866      	ldr	r6, [r4, #4]
34183396:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
3418339a:	d050      	beq.n	3418343e <HAL_RCC_ClockConfig+0x232>
3418339c:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
341833a0:	d057      	beq.n	34183452 <HAL_RCC_ClockConfig+0x246>
341833a2:	4b36      	ldr	r3, [pc, #216]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
341833a4:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
341833a8:	685b      	ldr	r3, [r3, #4]
341833aa:	d042      	beq.n	34183432 <HAL_RCC_ClockConfig+0x226>
341833ac:	071f      	lsls	r7, r3, #28
341833ae:	d53d      	bpl.n	3418342c <HAL_RCC_ClockConfig+0x220>
341833b0:	4d32      	ldr	r5, [pc, #200]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
341833b2:	f241 3788 	movw	r7, #5000	@ 0x1388
341833b6:	6a2b      	ldr	r3, [r5, #32]
341833b8:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
341833bc:	4333      	orrs	r3, r6
341833be:	622b      	str	r3, [r5, #32]
341833c0:	f7fe fe38 	bl	34182034 <HAL_GetTick>
341833c4:	4606      	mov	r6, r0
341833c6:	e004      	b.n	341833d2 <HAL_RCC_ClockConfig+0x1c6>
341833c8:	f7fe fe34 	bl	34182034 <HAL_GetTick>
341833cc:	1b80      	subs	r0, r0, r6
341833ce:	42b8      	cmp	r0, r7
341833d0:	d832      	bhi.n	34183438 <HAL_RCC_ClockConfig+0x22c>
341833d2:	6a2b      	ldr	r3, [r5, #32]
341833d4:	6862      	ldr	r2, [r4, #4]
341833d6:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341833da:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
341833de:	d1f3      	bne.n	341833c8 <HAL_RCC_ClockConfig+0x1bc>
341833e0:	f7ff fec4 	bl	3418316c <HAL_RCC_GetCpuClockFreq>
341833e4:	6823      	ldr	r3, [r4, #0]
341833e6:	4a27      	ldr	r2, [pc, #156]	@ (34183484 <HAL_RCC_ClockConfig+0x278>)
341833e8:	079e      	lsls	r6, r3, #30
341833ea:	6010      	str	r0, [r2, #0]
341833ec:	f53f af68 	bmi.w	341832c0 <HAL_RCC_ClockConfig+0xb4>
341833f0:	075a      	lsls	r2, r3, #29
341833f2:	f003 0108 	and.w	r1, r3, #8
341833f6:	f003 0010 	and.w	r0, r3, #16
341833fa:	f003 0520 	and.w	r5, r3, #32
341833fe:	f003 0640 	and.w	r6, r3, #64	@ 0x40
34183402:	d58d      	bpl.n	34183320 <HAL_RCC_ClockConfig+0x114>
34183404:	4a1d      	ldr	r2, [pc, #116]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183406:	68e7      	ldr	r7, [r4, #12]
34183408:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418340a:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
3418340e:	429f      	cmp	r7, r3
34183410:	d286      	bcs.n	34183320 <HAL_RCC_ClockConfig+0x114>
34183412:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183414:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
34183418:	433b      	orrs	r3, r7
3418341a:	6253      	str	r3, [r2, #36]	@ 0x24
3418341c:	2900      	cmp	r1, #0
3418341e:	d08c      	beq.n	3418333a <HAL_RCC_ClockConfig+0x12e>
34183420:	e77f      	b.n	34183322 <HAL_RCC_ClockConfig+0x116>
34183422:	4b16      	ldr	r3, [pc, #88]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183424:	685b      	ldr	r3, [r3, #4]
34183426:	06dd      	lsls	r5, r3, #27
34183428:	f53f af5b 	bmi.w	341832e2 <HAL_RCC_ClockConfig+0xd6>
3418342c:	2001      	movs	r0, #1
3418342e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34183432:	075b      	lsls	r3, r3, #29
34183434:	d4bc      	bmi.n	341833b0 <HAL_RCC_ClockConfig+0x1a4>
34183436:	e7f9      	b.n	3418342c <HAL_RCC_ClockConfig+0x220>
34183438:	2003      	movs	r0, #3
3418343a:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418343e:	4b0f      	ldr	r3, [pc, #60]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183440:	685b      	ldr	r3, [r3, #4]
34183442:	06da      	lsls	r2, r3, #27
34183444:	d4b4      	bmi.n	341833b0 <HAL_RCC_ClockConfig+0x1a4>
34183446:	e7f1      	b.n	3418342c <HAL_RCC_ClockConfig+0x220>
34183448:	2001      	movs	r0, #1
3418344a:	4770      	bx	lr
3418344c:	0759      	lsls	r1, r3, #29
3418344e:	d5ed      	bpl.n	3418342c <HAL_RCC_ClockConfig+0x220>
34183450:	e747      	b.n	341832e2 <HAL_RCC_ClockConfig+0xd6>
34183452:	4f0a      	ldr	r7, [pc, #40]	@ (3418347c <HAL_RCC_ClockConfig+0x270>)
34183454:	6a25      	ldr	r5, [r4, #32]
34183456:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
3418345a:	4629      	mov	r1, r5
3418345c:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34183460:	f7ff f888 	bl	34182574 <RCC_IC_CheckPLLSources>
34183464:	2801      	cmp	r0, #1
34183466:	d1e1      	bne.n	3418342c <HAL_RCC_ClockConfig+0x220>
34183468:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418346a:	3b01      	subs	r3, #1
3418346c:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
34183470:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
34183474:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
34183478:	e79a      	b.n	341833b0 <HAL_RCC_ClockConfig+0x1a4>
3418347a:	bf00      	nop
3418347c:	56028000 	.word	0x56028000
34183480:	341c0364 	.word	0x341c0364
34183484:	341c0368 	.word	0x341c0368
34183488:	4d1b      	ldr	r5, [pc, #108]	@ (341834f8 <HAL_RCC_ClockConfig+0x2ec>)
3418348a:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
3418348c:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
34183490:	4639      	mov	r1, r7
34183492:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34183496:	f7ff f86d 	bl	34182574 <RCC_IC_CheckPLLSources>
3418349a:	2801      	cmp	r0, #1
3418349c:	d1c6      	bne.n	3418342c <HAL_RCC_ClockConfig+0x220>
3418349e:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
341834a2:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
341834a6:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341834aa:	4641      	mov	r1, r8
341834ac:	f7ff f862 	bl	34182574 <RCC_IC_CheckPLLSources>
341834b0:	2801      	cmp	r0, #1
341834b2:	d1bb      	bne.n	3418342c <HAL_RCC_ClockConfig+0x220>
341834b4:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
341834b8:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
341834bc:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
341834c0:	4649      	mov	r1, r9
341834c2:	f7ff f857 	bl	34182574 <RCC_IC_CheckPLLSources>
341834c6:	2801      	cmp	r0, #1
341834c8:	d1b0      	bne.n	3418342c <HAL_RCC_ClockConfig+0x220>
341834ca:	f240 4222 	movw	r2, #1058	@ 0x422
341834ce:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
341834d0:	3b01      	subs	r3, #1
341834d2:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
341834d6:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
341834da:	6b63      	ldr	r3, [r4, #52]	@ 0x34
341834dc:	3b01      	subs	r3, #1
341834de:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
341834e2:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
341834e6:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
341834e8:	3b01      	subs	r3, #1
341834ea:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
341834ee:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
341834f2:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
341834f6:	e6f4      	b.n	341832e2 <HAL_RCC_ClockConfig+0xd6>
341834f8:	56028000 	.word	0x56028000

341834fc <HAL_RCC_GetSysClockFreq>:
341834fc:	4a22      	ldr	r2, [pc, #136]	@ (34183588 <HAL_RCC_GetSysClockFreq+0x8c>)
341834fe:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
34183502:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
34183506:	6a13      	ldr	r3, [r2, #32]
34183508:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418350c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34183510:	d01a      	beq.n	34183548 <HAL_RCC_GetSysClockFreq+0x4c>
34183512:	d805      	bhi.n	34183520 <HAL_RCC_GetSysClockFreq+0x24>
34183514:	b1d3      	cbz	r3, 3418354c <HAL_RCC_GetSysClockFreq+0x50>
34183516:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34183518:	059b      	lsls	r3, r3, #22
3418351a:	d51f      	bpl.n	3418355c <HAL_RCC_GetSysClockFreq+0x60>
3418351c:	481b      	ldr	r0, [pc, #108]	@ (3418358c <HAL_RCC_GetSysClockFreq+0x90>)
3418351e:	4770      	bx	lr
34183520:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34183524:	d118      	bne.n	34183558 <HAL_RCC_GetSysClockFreq+0x5c>
34183526:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
3418352a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418352e:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34183532:	b510      	push	{r4, lr}
34183534:	f100 0401 	add.w	r4, r0, #1
34183538:	d01a      	beq.n	34183570 <HAL_RCC_GetSysClockFreq+0x74>
3418353a:	d811      	bhi.n	34183560 <HAL_RCC_GetSysClockFreq+0x64>
3418353c:	b1f9      	cbz	r1, 3418357e <HAL_RCC_GetSysClockFreq+0x82>
3418353e:	f002 f91d 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34183542:	fbb0 f0f4 	udiv	r0, r0, r4
34183546:	bd10      	pop	{r4, pc}
34183548:	4811      	ldr	r0, [pc, #68]	@ (34183590 <HAL_RCC_GetSysClockFreq+0x94>)
3418354a:	4770      	bx	lr
3418354c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418354e:	4811      	ldr	r0, [pc, #68]	@ (34183594 <HAL_RCC_GetSysClockFreq+0x98>)
34183550:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34183554:	40d8      	lsrs	r0, r3
34183556:	4770      	bx	lr
34183558:	2000      	movs	r0, #0
3418355a:	4770      	bx	lr
3418355c:	480e      	ldr	r0, [pc, #56]	@ (34183598 <HAL_RCC_GetSysClockFreq+0x9c>)
3418355e:	4770      	bx	lr
34183560:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34183564:	d109      	bne.n	3418357a <HAL_RCC_GetSysClockFreq+0x7e>
34183566:	f002 fa7d 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
3418356a:	fbb0 f0f4 	udiv	r0, r0, r4
3418356e:	bd10      	pop	{r4, pc}
34183570:	f002 f9be 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34183574:	fbb0 f0f4 	udiv	r0, r0, r4
34183578:	bd10      	pop	{r4, pc}
3418357a:	2000      	movs	r0, #0
3418357c:	bd10      	pop	{r4, pc}
3418357e:	f002 f843 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34183582:	fbb0 f0f4 	udiv	r0, r0, r4
34183586:	bd10      	pop	{r4, pc}
34183588:	56028000 	.word	0x56028000
3418358c:	00f42400 	.word	0x00f42400
34183590:	02dc6c00 	.word	0x02dc6c00
34183594:	03d09000 	.word	0x03d09000
34183598:	003d0900 	.word	0x003d0900
3418359c:	00000000 	.word	0x00000000

341835a0 <HAL_RCC_GetClockConfig>:
341835a0:	227f      	movs	r2, #127	@ 0x7f
341835a2:	4b25      	ldr	r3, [pc, #148]	@ (34183638 <HAL_RCC_GetClockConfig+0x98>)
341835a4:	b410      	push	{r4}
341835a6:	6002      	str	r2, [r0, #0]
341835a8:	6a1a      	ldr	r2, [r3, #32]
341835aa:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34183628 <HAL_RCC_GetClockConfig+0x88>
341835ae:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34183630 <HAL_RCC_GetClockConfig+0x90>
341835b2:	0912      	lsrs	r2, r2, #4
341835b4:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
341835b8:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
341835bc:	e9c0 4201 	strd	r4, r2, [r0, #4]
341835c0:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341835c2:	f85d 4b04 	ldr.w	r4, [sp], #4
341835c6:	eea6 2b10 	vdup.32	q3, r2
341835ca:	ef06 6154 	vand	q3, q3, q2
341835ce:	ed80 7f03 	vstrw.32	q3, [r0, #12]
341835d2:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
341835d6:	61c2      	str	r2, [r0, #28]
341835d8:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
341835dc:	f3c2 4107 	ubfx	r1, r2, #16, #8
341835e0:	3101      	adds	r1, #1
341835e2:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341835e6:	e9c0 2108 	strd	r2, r1, [r0, #32]
341835ea:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341835ee:	f3c2 4107 	ubfx	r1, r2, #16, #8
341835f2:	3101      	adds	r1, #1
341835f4:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
341835f8:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
341835fc:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34183600:	f3c2 4107 	ubfx	r1, r2, #16, #8
34183604:	3101      	adds	r1, #1
34183606:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
3418360a:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
3418360e:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34183612:	f3c3 4207 	ubfx	r2, r3, #16, #8
34183616:	3201      	adds	r2, #1
34183618:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418361c:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
34183620:	4770      	bx	lr
34183622:	bf00      	nop
34183624:	f3af 8000 	nop.w
34183628:	00700000 	.word	0x00700000
3418362c:	00000007 	.word	0x00000007
34183630:	00000070 	.word	0x00000070
34183634:	00007000 	.word	0x00007000
34183638:	56028000 	.word	0x56028000

3418363c <HAL_RCCEx_PeriphCLKConfig>:
3418363c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34183640:	e9d0 3200 	ldrd	r3, r2, [r0]
34183644:	011e      	lsls	r6, r3, #4
34183646:	4604      	mov	r4, r0
34183648:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
3418364c:	d51c      	bpl.n	34183688 <HAL_RCCEx_PeriphCLKConfig+0x4c>
3418364e:	4915      	ldr	r1, [pc, #84]	@ (341836a4 <HAL_RCCEx_PeriphCLKConfig+0x68>)
34183650:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
34183654:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
34183658:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
3418365c:	f040 879d 	bne.w	3418459a <HAL_RCCEx_PeriphCLKConfig+0xf5e>
34183660:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
34183664:	f001 87b3 	beq.w	341855ce <HAL_RCCEx_PeriphCLKConfig+0x1f92>
34183668:	f400 7640 	and.w	r6, r0, #768	@ 0x300
3418366c:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
34183670:	f001 80cc 	beq.w	3418480c <HAL_RCCEx_PeriphCLKConfig+0x11d0>
34183674:	f04f 0800 	mov.w	r8, #0
34183678:	4d0a      	ldr	r5, [pc, #40]	@ (341836a4 <HAL_RCCEx_PeriphCLKConfig+0x68>)
3418367a:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
3418367e:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
34183682:	4331      	orrs	r1, r6
34183684:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34183688:	0759      	lsls	r1, r3, #29
3418368a:	d528      	bpl.n	341836de <HAL_RCCEx_PeriphCLKConfig+0xa2>
3418368c:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
34183690:	1ef1      	subs	r1, r6, #3
34183692:	2904      	cmp	r1, #4
34183694:	d81b      	bhi.n	341836ce <HAL_RCCEx_PeriphCLKConfig+0x92>
34183696:	e8df f011 	tbh	[pc, r1, lsl #1]
3418369a:	07d3      	.short	0x07d3
3418369c:	07920007 	.word	0x07920007
341836a0:	07bc07a7 	.word	0x07bc07a7
341836a4:	56028000 	.word	0x56028000
341836a8:	f04f 0c10 	mov.w	ip, #16
341836ac:	4dbe      	ldr	r5, [pc, #760]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341836ae:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
341836b0:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
341836b4:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
341836b6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341836ba:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341836be:	3f01      	subs	r7, #1
341836c0:	4301      	orrs	r1, r0
341836c2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341836c6:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
341836ca:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341836ce:	4db6      	ldr	r5, [pc, #728]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341836d0:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
341836d4:	f021 0107 	bic.w	r1, r1, #7
341836d8:	4331      	orrs	r1, r6
341836da:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
341836de:	0257      	lsls	r7, r2, #9
341836e0:	d51e      	bpl.n	34183720 <HAL_RCCEx_PeriphCLKConfig+0xe4>
341836e2:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
341836e6:	4db1      	ldr	r5, [pc, #708]	@ (341839ac <HAL_RCCEx_PeriphCLKConfig+0x370>)
341836e8:	42a9      	cmp	r1, r5
341836ea:	f001 813f 	beq.w	3418496c <HAL_RCCEx_PeriphCLKConfig+0x1330>
341836ee:	4db0      	ldr	r5, [pc, #704]	@ (341839b0 <HAL_RCCEx_PeriphCLKConfig+0x374>)
341836f0:	42a9      	cmp	r1, r5
341836f2:	f001 8684 	beq.w	341853fe <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
341836f6:	4daf      	ldr	r5, [pc, #700]	@ (341839b4 <HAL_RCCEx_PeriphCLKConfig+0x378>)
341836f8:	42a9      	cmp	r1, r5
341836fa:	f000 87e8 	beq.w	341846ce <HAL_RCCEx_PeriphCLKConfig+0x1092>
341836fe:	4eae      	ldr	r6, [pc, #696]	@ (341839b8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183700:	b2cf      	uxtb	r7, r1
34183702:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183706:	59bd      	ldr	r5, [r7, r6]
34183708:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418370c:	fa0c fc0e 	lsl.w	ip, ip, lr
34183710:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183714:	ea25 050c 	bic.w	r5, r5, ip
34183718:	fa01 f10e 	lsl.w	r1, r1, lr
3418371c:	4329      	orrs	r1, r5
3418371e:	51b9      	str	r1, [r7, r6]
34183720:	0216      	lsls	r6, r2, #8
34183722:	d51e      	bpl.n	34183762 <HAL_RCCEx_PeriphCLKConfig+0x126>
34183724:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
34183728:	4da4      	ldr	r5, [pc, #656]	@ (341839bc <HAL_RCCEx_PeriphCLKConfig+0x380>)
3418372a:	42a9      	cmp	r1, r5
3418372c:	f001 8133 	beq.w	34184996 <HAL_RCCEx_PeriphCLKConfig+0x135a>
34183730:	4da3      	ldr	r5, [pc, #652]	@ (341839c0 <HAL_RCCEx_PeriphCLKConfig+0x384>)
34183732:	42a9      	cmp	r1, r5
34183734:	f001 8678 	beq.w	34185428 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
34183738:	4da2      	ldr	r5, [pc, #648]	@ (341839c4 <HAL_RCCEx_PeriphCLKConfig+0x388>)
3418373a:	42a9      	cmp	r1, r5
3418373c:	f000 87cd 	beq.w	341846da <HAL_RCCEx_PeriphCLKConfig+0x109e>
34183740:	4e9d      	ldr	r6, [pc, #628]	@ (341839b8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183742:	b2cf      	uxtb	r7, r1
34183744:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183748:	59bd      	ldr	r5, [r7, r6]
3418374a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418374e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183752:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183756:	ea25 050c 	bic.w	r5, r5, ip
3418375a:	fa01 f10e 	lsl.w	r1, r1, lr
3418375e:	4329      	orrs	r1, r5
34183760:	51b9      	str	r1, [r7, r6]
34183762:	01d5      	lsls	r5, r2, #7
34183764:	d51e      	bpl.n	341837a4 <HAL_RCCEx_PeriphCLKConfig+0x168>
34183766:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
3418376a:	4d97      	ldr	r5, [pc, #604]	@ (341839c8 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
3418376c:	42a9      	cmp	r1, r5
3418376e:	f001 8165 	beq.w	34184a3c <HAL_RCCEx_PeriphCLKConfig+0x1400>
34183772:	4d96      	ldr	r5, [pc, #600]	@ (341839cc <HAL_RCCEx_PeriphCLKConfig+0x390>)
34183774:	42a9      	cmp	r1, r5
34183776:	f001 862d 	beq.w	341853d4 <HAL_RCCEx_PeriphCLKConfig+0x1d98>
3418377a:	4d95      	ldr	r5, [pc, #596]	@ (341839d0 <HAL_RCCEx_PeriphCLKConfig+0x394>)
3418377c:	42a9      	cmp	r1, r5
3418377e:	f000 8794 	beq.w	341846aa <HAL_RCCEx_PeriphCLKConfig+0x106e>
34183782:	4e8d      	ldr	r6, [pc, #564]	@ (341839b8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183784:	b2cf      	uxtb	r7, r1
34183786:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418378a:	59bd      	ldr	r5, [r7, r6]
3418378c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183790:	fa0c fc0e 	lsl.w	ip, ip, lr
34183794:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183798:	ea25 050c 	bic.w	r5, r5, ip
3418379c:	fa01 f10e 	lsl.w	r1, r1, lr
341837a0:	4329      	orrs	r1, r5
341837a2:	51b9      	str	r1, [r7, r6]
341837a4:	0518      	lsls	r0, r3, #20
341837a6:	d512      	bpl.n	341837ce <HAL_RCCEx_PeriphCLKConfig+0x192>
341837a8:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
341837ac:	2d20      	cmp	r5, #32
341837ae:	f001 825b 	beq.w	34184c68 <HAL_RCCEx_PeriphCLKConfig+0x162c>
341837b2:	2d30      	cmp	r5, #48	@ 0x30
341837b4:	f001 84a6 	beq.w	34185104 <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
341837b8:	2d10      	cmp	r5, #16
341837ba:	f000 87a0 	beq.w	341846fe <HAL_RCCEx_PeriphCLKConfig+0x10c2>
341837be:	4e7a      	ldr	r6, [pc, #488]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341837c0:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
341837c4:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
341837c8:	4329      	orrs	r1, r5
341837ca:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
341837ce:	0059      	lsls	r1, r3, #1
341837d0:	d51e      	bpl.n	34183810 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
341837d2:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
341837d6:	4d7f      	ldr	r5, [pc, #508]	@ (341839d4 <HAL_RCCEx_PeriphCLKConfig+0x398>)
341837d8:	42a9      	cmp	r1, r5
341837da:	f001 811a 	beq.w	34184a12 <HAL_RCCEx_PeriphCLKConfig+0x13d6>
341837de:	4d7e      	ldr	r5, [pc, #504]	@ (341839d8 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
341837e0:	42a9      	cmp	r1, r5
341837e2:	f001 85e2 	beq.w	341853aa <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
341837e6:	4d7d      	ldr	r5, [pc, #500]	@ (341839dc <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
341837e8:	42a9      	cmp	r1, r5
341837ea:	f000 8758 	beq.w	3418469e <HAL_RCCEx_PeriphCLKConfig+0x1062>
341837ee:	4e72      	ldr	r6, [pc, #456]	@ (341839b8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
341837f0:	b2cf      	uxtb	r7, r1
341837f2:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341837f6:	59bd      	ldr	r5, [r7, r6]
341837f8:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341837fc:	fa0c fc0e 	lsl.w	ip, ip, lr
34183800:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183804:	ea25 050c 	bic.w	r5, r5, ip
34183808:	fa01 f10e 	lsl.w	r1, r1, lr
3418380c:	4329      	orrs	r1, r5
3418380e:	51b9      	str	r1, [r7, r6]
34183810:	2b00      	cmp	r3, #0
34183812:	da1e      	bge.n	34183852 <HAL_RCCEx_PeriphCLKConfig+0x216>
34183814:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
34183818:	4d71      	ldr	r5, [pc, #452]	@ (341839e0 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
3418381a:	42a9      	cmp	r1, r5
3418381c:	f001 807c 	beq.w	34184918 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
34183820:	4d70      	ldr	r5, [pc, #448]	@ (341839e4 <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
34183822:	42a9      	cmp	r1, r5
34183824:	f001 867d 	beq.w	34185522 <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
34183828:	4d6f      	ldr	r5, [pc, #444]	@ (341839e8 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
3418382a:	42a9      	cmp	r1, r5
3418382c:	f000 875b 	beq.w	341846e6 <HAL_RCCEx_PeriphCLKConfig+0x10aa>
34183830:	4e61      	ldr	r6, [pc, #388]	@ (341839b8 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34183832:	b2cf      	uxtb	r7, r1
34183834:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183838:	59bd      	ldr	r5, [r7, r6]
3418383a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418383e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183842:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183846:	ea25 050c 	bic.w	r5, r5, ip
3418384a:	fa01 f10e 	lsl.w	r1, r1, lr
3418384e:	4329      	orrs	r1, r5
34183850:	51b9      	str	r1, [r7, r6]
34183852:	07df      	lsls	r7, r3, #31
34183854:	d51a      	bpl.n	3418388c <HAL_RCCEx_PeriphCLKConfig+0x250>
34183856:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
3418385a:	2d20      	cmp	r5, #32
3418385c:	f001 8230 	beq.w	34184cc0 <HAL_RCCEx_PeriphCLKConfig+0x1684>
34183860:	2d30      	cmp	r5, #48	@ 0x30
34183862:	f001 84a3 	beq.w	341851ac <HAL_RCCEx_PeriphCLKConfig+0x1b70>
34183866:	2d10      	cmp	r5, #16
34183868:	f000 8725 	beq.w	341846b6 <HAL_RCCEx_PeriphCLKConfig+0x107a>
3418386c:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
34183870:	4e4d      	ldr	r6, [pc, #308]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183872:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
34183876:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
3418387a:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
3418387e:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
34183882:	4329      	orrs	r1, r5
34183884:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
34183888:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
3418388c:	079e      	lsls	r6, r3, #30
3418388e:	d512      	bpl.n	341838b6 <HAL_RCCEx_PeriphCLKConfig+0x27a>
34183890:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
34183894:	2d02      	cmp	r5, #2
34183896:	f001 81bd 	beq.w	34184c14 <HAL_RCCEx_PeriphCLKConfig+0x15d8>
3418389a:	2d03      	cmp	r5, #3
3418389c:	f001 8447 	beq.w	3418512e <HAL_RCCEx_PeriphCLKConfig+0x1af2>
341838a0:	2d01      	cmp	r5, #1
341838a2:	f000 8732 	beq.w	3418470a <HAL_RCCEx_PeriphCLKConfig+0x10ce>
341838a6:	4e40      	ldr	r6, [pc, #256]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341838a8:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
341838ac:	f021 0107 	bic.w	r1, r1, #7
341838b0:	4329      	orrs	r1, r5
341838b2:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
341838b6:	071d      	lsls	r5, r3, #28
341838b8:	d515      	bpl.n	341838e6 <HAL_RCCEx_PeriphCLKConfig+0x2aa>
341838ba:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
341838be:	4d3a      	ldr	r5, [pc, #232]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341838c0:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
341838c4:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
341838c8:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
341838cc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341838d0:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
341838d4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341838d8:	4331      	orrs	r1, r6
341838da:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
341838de:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
341838e2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341838e6:	06d8      	lsls	r0, r3, #27
341838e8:	d514      	bpl.n	34183914 <HAL_RCCEx_PeriphCLKConfig+0x2d8>
341838ea:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
341838ee:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
341838f2:	f001 80cd 	beq.w	34184a90 <HAL_RCCEx_PeriphCLKConfig+0x1454>
341838f6:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
341838fa:	d103      	bne.n	34183904 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
341838fc:	2640      	movs	r6, #64	@ 0x40
341838fe:	492a      	ldr	r1, [pc, #168]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183900:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183904:	4e28      	ldr	r6, [pc, #160]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183906:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
3418390a:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
3418390e:	4329      	orrs	r1, r5
34183910:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34183914:	0699      	lsls	r1, r3, #26
34183916:	d514      	bpl.n	34183942 <HAL_RCCEx_PeriphCLKConfig+0x306>
34183918:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
3418391c:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
34183920:	f001 80a1 	beq.w	34184a66 <HAL_RCCEx_PeriphCLKConfig+0x142a>
34183924:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34183928:	d103      	bne.n	34183932 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
3418392a:	2640      	movs	r6, #64	@ 0x40
3418392c:	491e      	ldr	r1, [pc, #120]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418392e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183932:	4e1d      	ldr	r6, [pc, #116]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183934:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
34183938:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
3418393c:	4329      	orrs	r1, r5
3418393e:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
34183942:	065f      	lsls	r7, r3, #25
34183944:	d509      	bpl.n	3418395a <HAL_RCCEx_PeriphCLKConfig+0x31e>
34183946:	4d18      	ldr	r5, [pc, #96]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183948:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
3418394c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183950:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34183954:	4331      	orrs	r1, r6
34183956:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
3418395a:	061e      	lsls	r6, r3, #24
3418395c:	d509      	bpl.n	34183972 <HAL_RCCEx_PeriphCLKConfig+0x336>
3418395e:	4d12      	ldr	r5, [pc, #72]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183960:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
34183964:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183968:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
3418396c:	4331      	orrs	r1, r6
3418396e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34183972:	05dd      	lsls	r5, r3, #23
34183974:	d509      	bpl.n	3418398a <HAL_RCCEx_PeriphCLKConfig+0x34e>
34183976:	4d0c      	ldr	r5, [pc, #48]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183978:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
3418397c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183980:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
34183984:	4331      	orrs	r1, r6
34183986:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
3418398a:	0598      	lsls	r0, r3, #22
3418398c:	d53b      	bpl.n	34183a06 <HAL_RCCEx_PeriphCLKConfig+0x3ca>
3418398e:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
34183992:	2e02      	cmp	r6, #2
34183994:	f001 8093 	beq.w	34184abe <HAL_RCCEx_PeriphCLKConfig+0x1482>
34183998:	2e01      	cmp	r6, #1
3418399a:	d127      	bne.n	341839ec <HAL_RCCEx_PeriphCLKConfig+0x3b0>
3418399c:	2540      	movs	r5, #64	@ 0x40
3418399e:	4902      	ldr	r1, [pc, #8]	@ (341839a8 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
341839a0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341839a4:	e022      	b.n	341839ec <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341839a6:	bf00      	nop
341839a8:	56028000 	.word	0x56028000
341839ac:	03020014 	.word	0x03020014
341839b0:	03030014 	.word	0x03030014
341839b4:	03010014 	.word	0x03010014
341839b8:	56028144 	.word	0x56028144
341839bc:	03020414 	.word	0x03020414
341839c0:	03030414 	.word	0x03030414
341839c4:	03010414 	.word	0x03010414
341839c8:	03020814 	.word	0x03020814
341839cc:	03030814 	.word	0x03030814
341839d0:	03010814 	.word	0x03010814
341839d4:	0302001c 	.word	0x0302001c
341839d8:	0303001c 	.word	0x0303001c
341839dc:	0301001c 	.word	0x0301001c
341839e0:	0302041c 	.word	0x0302041c
341839e4:	0303041c 	.word	0x0303041c
341839e8:	0301041c 	.word	0x0301041c
341839ec:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
341839f0:	4fb6      	ldr	r7, [pc, #728]	@ (34183ccc <HAL_RCCEx_PeriphCLKConfig+0x690>)
341839f2:	1e4d      	subs	r5, r1, #1
341839f4:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
341839f8:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
341839fc:	4331      	orrs	r1, r6
341839fe:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
34183a02:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
34183a06:	0559      	lsls	r1, r3, #21
34183a08:	d512      	bpl.n	34183a30 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
34183a0a:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
34183a0e:	2d02      	cmp	r5, #2
34183a10:	f001 813f 	beq.w	34184c92 <HAL_RCCEx_PeriphCLKConfig+0x1656>
34183a14:	2d01      	cmp	r5, #1
34183a16:	d103      	bne.n	34183a20 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34183a18:	2640      	movs	r6, #64	@ 0x40
34183a1a:	49ac      	ldr	r1, [pc, #688]	@ (34183ccc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183a1c:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183a20:	4eaa      	ldr	r6, [pc, #680]	@ (34183ccc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183a22:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34183a26:	f021 0103 	bic.w	r1, r1, #3
34183a2a:	4329      	orrs	r1, r5
34183a2c:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34183a30:	04df      	lsls	r7, r3, #19
34183a32:	d51e      	bpl.n	34183a72 <HAL_RCCEx_PeriphCLKConfig+0x436>
34183a34:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
34183a38:	4da5      	ldr	r5, [pc, #660]	@ (34183cd0 <HAL_RCCEx_PeriphCLKConfig+0x694>)
34183a3a:	42a9      	cmp	r1, r5
34183a3c:	f001 806b 	beq.w	34184b16 <HAL_RCCEx_PeriphCLKConfig+0x14da>
34183a40:	4da4      	ldr	r5, [pc, #656]	@ (34183cd4 <HAL_RCCEx_PeriphCLKConfig+0x698>)
34183a42:	42a9      	cmp	r1, r5
34183a44:	f001 8487 	beq.w	34185356 <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
34183a48:	4da3      	ldr	r5, [pc, #652]	@ (34183cd8 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
34183a4a:	42a9      	cmp	r1, r5
34183a4c:	f000 860f 	beq.w	3418466e <HAL_RCCEx_PeriphCLKConfig+0x1032>
34183a50:	4ea2      	ldr	r6, [pc, #648]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183a52:	b2cf      	uxtb	r7, r1
34183a54:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183a58:	59bd      	ldr	r5, [r7, r6]
34183a5a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183a5e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183a62:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183a66:	ea25 050c 	bic.w	r5, r5, ip
34183a6a:	fa01 f10e 	lsl.w	r1, r1, lr
34183a6e:	4329      	orrs	r1, r5
34183a70:	51b9      	str	r1, [r7, r6]
34183a72:	049e      	lsls	r6, r3, #18
34183a74:	d51e      	bpl.n	34183ab4 <HAL_RCCEx_PeriphCLKConfig+0x478>
34183a76:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
34183a7a:	4d99      	ldr	r5, [pc, #612]	@ (34183ce0 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
34183a7c:	42a9      	cmp	r1, r5
34183a7e:	f001 8134 	beq.w	34184cea <HAL_RCCEx_PeriphCLKConfig+0x16ae>
34183a82:	4d98      	ldr	r5, [pc, #608]	@ (34183ce4 <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
34183a84:	42a9      	cmp	r1, r5
34183a86:	f001 83a9 	beq.w	341851dc <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
34183a8a:	4d97      	ldr	r5, [pc, #604]	@ (34183ce8 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
34183a8c:	42a9      	cmp	r1, r5
34183a8e:	f000 8600 	beq.w	34184692 <HAL_RCCEx_PeriphCLKConfig+0x1056>
34183a92:	4e92      	ldr	r6, [pc, #584]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183a94:	b2cf      	uxtb	r7, r1
34183a96:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183a9a:	59bd      	ldr	r5, [r7, r6]
34183a9c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183aa0:	fa0c fc0e 	lsl.w	ip, ip, lr
34183aa4:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183aa8:	ea25 050c 	bic.w	r5, r5, ip
34183aac:	fa01 f10e 	lsl.w	r1, r1, lr
34183ab0:	4329      	orrs	r1, r5
34183ab2:	51b9      	str	r1, [r7, r6]
34183ab4:	045d      	lsls	r5, r3, #17
34183ab6:	d51e      	bpl.n	34183af6 <HAL_RCCEx_PeriphCLKConfig+0x4ba>
34183ab8:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
34183abc:	4d8b      	ldr	r5, [pc, #556]	@ (34183cec <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
34183abe:	42a9      	cmp	r1, r5
34183ac0:	f001 803e 	beq.w	34184b40 <HAL_RCCEx_PeriphCLKConfig+0x1504>
34183ac4:	4d8a      	ldr	r5, [pc, #552]	@ (34183cf0 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
34183ac6:	42a9      	cmp	r1, r5
34183ac8:	f001 845a 	beq.w	34185380 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
34183acc:	4d89      	ldr	r5, [pc, #548]	@ (34183cf4 <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
34183ace:	42a9      	cmp	r1, r5
34183ad0:	f000 85d9 	beq.w	34184686 <HAL_RCCEx_PeriphCLKConfig+0x104a>
34183ad4:	4e81      	ldr	r6, [pc, #516]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183ad6:	b2cf      	uxtb	r7, r1
34183ad8:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183adc:	59bd      	ldr	r5, [r7, r6]
34183ade:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183ae2:	fa0c fc0e 	lsl.w	ip, ip, lr
34183ae6:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183aea:	ea25 050c 	bic.w	r5, r5, ip
34183aee:	fa01 f10e 	lsl.w	r1, r1, lr
34183af2:	4329      	orrs	r1, r5
34183af4:	51b9      	str	r1, [r7, r6]
34183af6:	0418      	lsls	r0, r3, #16
34183af8:	d51e      	bpl.n	34183b38 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
34183afa:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
34183afe:	4d7e      	ldr	r5, [pc, #504]	@ (34183cf8 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
34183b00:	42a9      	cmp	r1, r5
34183b02:	f001 8072 	beq.w	34184bea <HAL_RCCEx_PeriphCLKConfig+0x15ae>
34183b06:	4d7d      	ldr	r5, [pc, #500]	@ (34183cfc <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
34183b08:	42a9      	cmp	r1, r5
34183b0a:	f001 82e6 	beq.w	341850da <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
34183b0e:	4d7c      	ldr	r5, [pc, #496]	@ (34183d00 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
34183b10:	42a9      	cmp	r1, r5
34183b12:	f000 85ee 	beq.w	341846f2 <HAL_RCCEx_PeriphCLKConfig+0x10b6>
34183b16:	4e71      	ldr	r6, [pc, #452]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b18:	b2cf      	uxtb	r7, r1
34183b1a:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b1e:	59bd      	ldr	r5, [r7, r6]
34183b20:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b24:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b28:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b2c:	ea25 050c 	bic.w	r5, r5, ip
34183b30:	fa01 f10e 	lsl.w	r1, r1, lr
34183b34:	4329      	orrs	r1, r5
34183b36:	51b9      	str	r1, [r7, r6]
34183b38:	03d9      	lsls	r1, r3, #15
34183b3a:	d51e      	bpl.n	34183b7a <HAL_RCCEx_PeriphCLKConfig+0x53e>
34183b3c:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
34183b40:	4d70      	ldr	r5, [pc, #448]	@ (34183d04 <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
34183b42:	42a9      	cmp	r1, r5
34183b44:	f000 8750 	beq.w	341849e8 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
34183b48:	4d6f      	ldr	r5, [pc, #444]	@ (34183d08 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
34183b4a:	42a9      	cmp	r1, r5
34183b4c:	f001 8481 	beq.w	34185452 <HAL_RCCEx_PeriphCLKConfig+0x1e16>
34183b50:	4d6e      	ldr	r5, [pc, #440]	@ (34183d0c <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
34183b52:	42a9      	cmp	r1, r5
34183b54:	f000 8591 	beq.w	3418467a <HAL_RCCEx_PeriphCLKConfig+0x103e>
34183b58:	4e60      	ldr	r6, [pc, #384]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b5a:	b2cf      	uxtb	r7, r1
34183b5c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183b60:	59bd      	ldr	r5, [r7, r6]
34183b62:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183b66:	fa0c fc0e 	lsl.w	ip, ip, lr
34183b6a:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183b6e:	ea25 050c 	bic.w	r5, r5, ip
34183b72:	fa01 f10e 	lsl.w	r1, r1, lr
34183b76:	4329      	orrs	r1, r5
34183b78:	51b9      	str	r1, [r7, r6]
34183b7a:	039f      	lsls	r7, r3, #14
34183b7c:	d51e      	bpl.n	34183bbc <HAL_RCCEx_PeriphCLKConfig+0x580>
34183b7e:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
34183b82:	4d63      	ldr	r5, [pc, #396]	@ (34183d10 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
34183b84:	42a9      	cmp	r1, r5
34183b86:	f000 86dc 	beq.w	34184942 <HAL_RCCEx_PeriphCLKConfig+0x1306>
34183b8a:	4d62      	ldr	r5, [pc, #392]	@ (34183d14 <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
34183b8c:	42a9      	cmp	r1, r5
34183b8e:	f001 84df 	beq.w	34185550 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
34183b92:	4d61      	ldr	r5, [pc, #388]	@ (34183d18 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
34183b94:	42a9      	cmp	r1, r5
34183b96:	f000 8594 	beq.w	341846c2 <HAL_RCCEx_PeriphCLKConfig+0x1086>
34183b9a:	4e50      	ldr	r6, [pc, #320]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183b9c:	b2cf      	uxtb	r7, r1
34183b9e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183ba2:	59bd      	ldr	r5, [r7, r6]
34183ba4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183ba8:	fa0c fc0e 	lsl.w	ip, ip, lr
34183bac:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183bb0:	ea25 050c 	bic.w	r5, r5, ip
34183bb4:	fa01 f10e 	lsl.w	r1, r1, lr
34183bb8:	4329      	orrs	r1, r5
34183bba:	51b9      	str	r1, [r7, r6]
34183bbc:	035e      	lsls	r6, r3, #13
34183bbe:	d51d      	bpl.n	34183bfc <HAL_RCCEx_PeriphCLKConfig+0x5c0>
34183bc0:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
34183bc4:	4d55      	ldr	r5, [pc, #340]	@ (34183d1c <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
34183bc6:	42a9      	cmp	r1, r5
34183bc8:	f000 8790 	beq.w	34184aec <HAL_RCCEx_PeriphCLKConfig+0x14b0>
34183bcc:	4d54      	ldr	r5, [pc, #336]	@ (34183d20 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
34183bce:	42a9      	cmp	r1, r5
34183bd0:	d103      	bne.n	34183bda <HAL_RCCEx_PeriphCLKConfig+0x59e>
34183bd2:	2640      	movs	r6, #64	@ 0x40
34183bd4:	4d3d      	ldr	r5, [pc, #244]	@ (34183ccc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183bd6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183bda:	4e40      	ldr	r6, [pc, #256]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183bdc:	b2cf      	uxtb	r7, r1
34183bde:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183be2:	59bd      	ldr	r5, [r7, r6]
34183be4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183be8:	fa0c fc0e 	lsl.w	ip, ip, lr
34183bec:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183bf0:	ea25 050c 	bic.w	r5, r5, ip
34183bf4:	fa01 f10e 	lsl.w	r1, r1, lr
34183bf8:	4329      	orrs	r1, r5
34183bfa:	51b9      	str	r1, [r7, r6]
34183bfc:	031d      	lsls	r5, r3, #12
34183bfe:	d51d      	bpl.n	34183c3c <HAL_RCCEx_PeriphCLKConfig+0x600>
34183c00:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
34183c04:	4d47      	ldr	r5, [pc, #284]	@ (34183d24 <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
34183c06:	42a9      	cmp	r1, r5
34183c08:	f001 8019 	beq.w	34184c3e <HAL_RCCEx_PeriphCLKConfig+0x1602>
34183c0c:	4d46      	ldr	r5, [pc, #280]	@ (34183d28 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
34183c0e:	42a9      	cmp	r1, r5
34183c10:	d103      	bne.n	34183c1a <HAL_RCCEx_PeriphCLKConfig+0x5de>
34183c12:	2640      	movs	r6, #64	@ 0x40
34183c14:	4d2d      	ldr	r5, [pc, #180]	@ (34183ccc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183c16:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c1a:	4e30      	ldr	r6, [pc, #192]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183c1c:	b2cf      	uxtb	r7, r1
34183c1e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183c22:	59bd      	ldr	r5, [r7, r6]
34183c24:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183c28:	fa0c fc0e 	lsl.w	ip, ip, lr
34183c2c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183c30:	ea25 050c 	bic.w	r5, r5, ip
34183c34:	fa01 f10e 	lsl.w	r1, r1, lr
34183c38:	4329      	orrs	r1, r5
34183c3a:	51b9      	str	r1, [r7, r6]
34183c3c:	02d8      	lsls	r0, r3, #11
34183c3e:	d51d      	bpl.n	34183c7c <HAL_RCCEx_PeriphCLKConfig+0x640>
34183c40:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
34183c44:	4d39      	ldr	r5, [pc, #228]	@ (34183d2c <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
34183c46:	42a9      	cmp	r1, r5
34183c48:	f000 878f 	beq.w	34184b6a <HAL_RCCEx_PeriphCLKConfig+0x152e>
34183c4c:	4d38      	ldr	r5, [pc, #224]	@ (34183d30 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
34183c4e:	42a9      	cmp	r1, r5
34183c50:	d103      	bne.n	34183c5a <HAL_RCCEx_PeriphCLKConfig+0x61e>
34183c52:	2640      	movs	r6, #64	@ 0x40
34183c54:	4d1d      	ldr	r5, [pc, #116]	@ (34183ccc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183c56:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c5a:	4e20      	ldr	r6, [pc, #128]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183c5c:	b2cf      	uxtb	r7, r1
34183c5e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183c62:	59bd      	ldr	r5, [r7, r6]
34183c64:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183c68:	fa0c fc0e 	lsl.w	ip, ip, lr
34183c6c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183c70:	ea25 050c 	bic.w	r5, r5, ip
34183c74:	fa01 f10e 	lsl.w	r1, r1, lr
34183c78:	4329      	orrs	r1, r5
34183c7a:	51b9      	str	r1, [r7, r6]
34183c7c:	0299      	lsls	r1, r3, #10
34183c7e:	d51d      	bpl.n	34183cbc <HAL_RCCEx_PeriphCLKConfig+0x680>
34183c80:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
34183c84:	4d2b      	ldr	r5, [pc, #172]	@ (34183d34 <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
34183c86:	42a9      	cmp	r1, r5
34183c88:	f000 85f4 	beq.w	34184874 <HAL_RCCEx_PeriphCLKConfig+0x1238>
34183c8c:	4d2a      	ldr	r5, [pc, #168]	@ (34183d38 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
34183c8e:	42a9      	cmp	r1, r5
34183c90:	d103      	bne.n	34183c9a <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183c92:	2640      	movs	r6, #64	@ 0x40
34183c94:	4d0d      	ldr	r5, [pc, #52]	@ (34183ccc <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183c96:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183c9a:	4e10      	ldr	r6, [pc, #64]	@ (34183cdc <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183c9c:	b2cf      	uxtb	r7, r1
34183c9e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183ca2:	59bd      	ldr	r5, [r7, r6]
34183ca4:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183ca8:	fa0c fc0e 	lsl.w	ip, ip, lr
34183cac:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183cb0:	ea25 050c 	bic.w	r5, r5, ip
34183cb4:	fa01 f10e 	lsl.w	r1, r1, lr
34183cb8:	4329      	orrs	r1, r5
34183cba:	51b9      	str	r1, [r7, r6]
34183cbc:	025f      	lsls	r7, r3, #9
34183cbe:	d559      	bpl.n	34183d74 <HAL_RCCEx_PeriphCLKConfig+0x738>
34183cc0:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
34183cc4:	4d1d      	ldr	r5, [pc, #116]	@ (34183d3c <HAL_RCCEx_PeriphCLKConfig+0x700>)
34183cc6:	42a9      	cmp	r1, r5
34183cc8:	e03a      	b.n	34183d40 <HAL_RCCEx_PeriphCLKConfig+0x704>
34183cca:	bf00      	nop
34183ccc:	56028000 	.word	0x56028000
34183cd0:	0702000c 	.word	0x0702000c
34183cd4:	0703000c 	.word	0x0703000c
34183cd8:	0701000c 	.word	0x0701000c
34183cdc:	56028144 	.word	0x56028144
34183ce0:	0702040c 	.word	0x0702040c
34183ce4:	0703040c 	.word	0x0703040c
34183ce8:	0701040c 	.word	0x0701040c
34183cec:	0702080c 	.word	0x0702080c
34183cf0:	0703080c 	.word	0x0703080c
34183cf4:	0701080c 	.word	0x0701080c
34183cf8:	07020c0c 	.word	0x07020c0c
34183cfc:	07030c0c 	.word	0x07030c0c
34183d00:	07010c0c 	.word	0x07010c0c
34183d04:	0702100c 	.word	0x0702100c
34183d08:	0703100c 	.word	0x0703100c
34183d0c:	0701100c 	.word	0x0701100c
34183d10:	0702140c 	.word	0x0702140c
34183d14:	0703140c 	.word	0x0703140c
34183d18:	0701140c 	.word	0x0701140c
34183d1c:	0702082c 	.word	0x0702082c
34183d20:	0701082c 	.word	0x0701082c
34183d24:	07020c2c 	.word	0x07020c2c
34183d28:	07010c2c 	.word	0x07010c2c
34183d2c:	0702102c 	.word	0x0702102c
34183d30:	0701102c 	.word	0x0701102c
34183d34:	0702142c 	.word	0x0702142c
34183d38:	0701142c 	.word	0x0701142c
34183d3c:	0702182c 	.word	0x0702182c
34183d40:	f001 807b 	beq.w	34184e3a <HAL_RCCEx_PeriphCLKConfig+0x17fe>
34183d44:	4dbf      	ldr	r5, [pc, #764]	@ (34184044 <HAL_RCCEx_PeriphCLKConfig+0xa08>)
34183d46:	42a9      	cmp	r1, r5
34183d48:	d103      	bne.n	34183d52 <HAL_RCCEx_PeriphCLKConfig+0x716>
34183d4a:	2640      	movs	r6, #64	@ 0x40
34183d4c:	4dbe      	ldr	r5, [pc, #760]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d4e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d52:	4ebe      	ldr	r6, [pc, #760]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183d54:	b2cf      	uxtb	r7, r1
34183d56:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183d5a:	59bd      	ldr	r5, [r7, r6]
34183d5c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183d60:	fa0c fc0e 	lsl.w	ip, ip, lr
34183d64:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183d68:	ea25 050c 	bic.w	r5, r5, ip
34183d6c:	fa01 f10e 	lsl.w	r1, r1, lr
34183d70:	4329      	orrs	r1, r5
34183d72:	51b9      	str	r1, [r7, r6]
34183d74:	021e      	lsls	r6, r3, #8
34183d76:	d515      	bpl.n	34183da4 <HAL_RCCEx_PeriphCLKConfig+0x768>
34183d78:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
34183d7c:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34183d80:	f001 80c7 	beq.w	34184f12 <HAL_RCCEx_PeriphCLKConfig+0x18d6>
34183d84:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
34183d88:	f001 8291 	beq.w	341852ae <HAL_RCCEx_PeriphCLKConfig+0x1c72>
34183d8c:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34183d90:	f000 84e8 	beq.w	34184764 <HAL_RCCEx_PeriphCLKConfig+0x1128>
34183d94:	4eac      	ldr	r6, [pc, #688]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183d96:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
34183d9a:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
34183d9e:	4329      	orrs	r1, r5
34183da0:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
34183da4:	01dd      	lsls	r5, r3, #7
34183da6:	d514      	bpl.n	34183dd2 <HAL_RCCEx_PeriphCLKConfig+0x796>
34183da8:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
34183dac:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
34183db0:	f000 86f0 	beq.w	34184b94 <HAL_RCCEx_PeriphCLKConfig+0x1558>
34183db4:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
34183db8:	d103      	bne.n	34183dc2 <HAL_RCCEx_PeriphCLKConfig+0x786>
34183dba:	2640      	movs	r6, #64	@ 0x40
34183dbc:	49a2      	ldr	r1, [pc, #648]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183dbe:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183dc2:	4ea1      	ldr	r6, [pc, #644]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183dc4:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
34183dc8:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
34183dcc:	4329      	orrs	r1, r5
34183dce:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
34183dd2:	0198      	lsls	r0, r3, #6
34183dd4:	d515      	bpl.n	34183e02 <HAL_RCCEx_PeriphCLKConfig+0x7c6>
34183dd6:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
34183dda:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
34183dde:	f001 8017 	beq.w	34184e10 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
34183de2:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
34183de6:	f001 8349 	beq.w	3418547c <HAL_RCCEx_PeriphCLKConfig+0x1e40>
34183dea:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
34183dee:	f000 84ae 	beq.w	3418474e <HAL_RCCEx_PeriphCLKConfig+0x1112>
34183df2:	4e95      	ldr	r6, [pc, #596]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183df4:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
34183df8:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
34183dfc:	4329      	orrs	r1, r5
34183dfe:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
34183e02:	0159      	lsls	r1, r3, #5
34183e04:	d512      	bpl.n	34183e2c <HAL_RCCEx_PeriphCLKConfig+0x7f0>
34183e06:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
34183e0a:	2d20      	cmp	r5, #32
34183e0c:	f001 802c 	beq.w	34184e68 <HAL_RCCEx_PeriphCLKConfig+0x182c>
34183e10:	2d10      	cmp	r5, #16
34183e12:	d103      	bne.n	34183e1c <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34183e14:	2640      	movs	r6, #64	@ 0x40
34183e16:	498c      	ldr	r1, [pc, #560]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183e18:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e1c:	4e8a      	ldr	r6, [pc, #552]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183e1e:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
34183e22:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34183e26:	4329      	orrs	r1, r5
34183e28:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
34183e2c:	00df      	lsls	r7, r3, #3
34183e2e:	d521      	bpl.n	34183e74 <HAL_RCCEx_PeriphCLKConfig+0x838>
34183e30:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
34183e34:	4d86      	ldr	r5, [pc, #536]	@ (34184050 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
34183e36:	42a9      	cmp	r1, r5
34183e38:	f001 80d2 	beq.w	34184fe0 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
34183e3c:	4d85      	ldr	r5, [pc, #532]	@ (34184054 <HAL_RCCEx_PeriphCLKConfig+0xa18>)
34183e3e:	42a9      	cmp	r1, r5
34183e40:	f001 81e1 	beq.w	34185206 <HAL_RCCEx_PeriphCLKConfig+0x1bca>
34183e44:	4d84      	ldr	r5, [pc, #528]	@ (34184058 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
34183e46:	42a9      	cmp	r1, r5
34183e48:	f000 8498 	beq.w	3418477c <HAL_RCCEx_PeriphCLKConfig+0x1140>
34183e4c:	4e7f      	ldr	r6, [pc, #508]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183e4e:	fa5f fe81 	uxtb.w	lr, r1
34183e52:	f3c1 2704 	ubfx	r7, r1, #8, #5
34183e56:	f85e 5006 	ldr.w	r5, [lr, r6]
34183e5a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183e5e:	fa0c fc07 	lsl.w	ip, ip, r7
34183e62:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183e66:	ea25 0c0c 	bic.w	ip, r5, ip
34183e6a:	40b9      	lsls	r1, r7
34183e6c:	ea4c 0101 	orr.w	r1, ip, r1
34183e70:	f84e 1006 	str.w	r1, [lr, r6]
34183e74:	009e      	lsls	r6, r3, #2
34183e76:	d520      	bpl.n	34183eba <HAL_RCCEx_PeriphCLKConfig+0x87e>
34183e78:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
34183e7c:	4977      	ldr	r1, [pc, #476]	@ (3418405c <HAL_RCCEx_PeriphCLKConfig+0xa20>)
34183e7e:	428b      	cmp	r3, r1
34183e80:	f000 869f 	beq.w	34184bc2 <HAL_RCCEx_PeriphCLKConfig+0x1586>
34183e84:	4976      	ldr	r1, [pc, #472]	@ (34184060 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
34183e86:	428b      	cmp	r3, r1
34183e88:	f001 8113 	beq.w	341850b2 <HAL_RCCEx_PeriphCLKConfig+0x1a76>
34183e8c:	4975      	ldr	r1, [pc, #468]	@ (34184064 <HAL_RCCEx_PeriphCLKConfig+0xa28>)
34183e8e:	428b      	cmp	r3, r1
34183e90:	f000 8441 	beq.w	34184716 <HAL_RCCEx_PeriphCLKConfig+0x10da>
34183e94:	4e6d      	ldr	r6, [pc, #436]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183e96:	fa5f fc83 	uxtb.w	ip, r3
34183e9a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183e9e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183ea2:	0e1d      	lsrs	r5, r3, #24
34183ea4:	fa05 f50e 	lsl.w	r5, r5, lr
34183ea8:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183eac:	ea21 0105 	bic.w	r1, r1, r5
34183eb0:	fa03 f30e 	lsl.w	r3, r3, lr
34183eb4:	430b      	orrs	r3, r1
34183eb6:	f84c 3006 	str.w	r3, [ip, r6]
34183eba:	07d5      	lsls	r5, r2, #31
34183ebc:	d512      	bpl.n	34183ee4 <HAL_RCCEx_PeriphCLKConfig+0x8a8>
34183ebe:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
34183ec2:	2902      	cmp	r1, #2
34183ec4:	f000 84eb 	beq.w	3418489e <HAL_RCCEx_PeriphCLKConfig+0x1262>
34183ec8:	2903      	cmp	r1, #3
34183eca:	f001 82ec 	beq.w	341854a6 <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
34183ece:	2901      	cmp	r1, #1
34183ed0:	f000 8437 	beq.w	34184742 <HAL_RCCEx_PeriphCLKConfig+0x1106>
34183ed4:	4d5c      	ldr	r5, [pc, #368]	@ (34184048 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183ed6:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
34183eda:	f023 0307 	bic.w	r3, r3, #7
34183ede:	430b      	orrs	r3, r1
34183ee0:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
34183ee4:	0790      	lsls	r0, r2, #30
34183ee6:	d520      	bpl.n	34183f2a <HAL_RCCEx_PeriphCLKConfig+0x8ee>
34183ee8:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
34183eec:	495e      	ldr	r1, [pc, #376]	@ (34184068 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
34183eee:	428b      	cmp	r3, r1
34183ef0:	f000 87d1 	beq.w	34184e96 <HAL_RCCEx_PeriphCLKConfig+0x185a>
34183ef4:	495d      	ldr	r1, [pc, #372]	@ (3418406c <HAL_RCCEx_PeriphCLKConfig+0xa30>)
34183ef6:	428b      	cmp	r3, r1
34183ef8:	f001 81ee 	beq.w	341852d8 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
34183efc:	495c      	ldr	r1, [pc, #368]	@ (34184070 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
34183efe:	428b      	cmp	r3, r1
34183f00:	f000 8414 	beq.w	3418472c <HAL_RCCEx_PeriphCLKConfig+0x10f0>
34183f04:	4e51      	ldr	r6, [pc, #324]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183f06:	fa5f fc83 	uxtb.w	ip, r3
34183f0a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f0e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f12:	0e1d      	lsrs	r5, r3, #24
34183f14:	fa05 f50e 	lsl.w	r5, r5, lr
34183f18:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f1c:	ea21 0105 	bic.w	r1, r1, r5
34183f20:	fa03 f30e 	lsl.w	r3, r3, lr
34183f24:	430b      	orrs	r3, r1
34183f26:	f84c 3006 	str.w	r3, [ip, r6]
34183f2a:	0751      	lsls	r1, r2, #29
34183f2c:	d520      	bpl.n	34183f70 <HAL_RCCEx_PeriphCLKConfig+0x934>
34183f2e:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
34183f32:	4950      	ldr	r1, [pc, #320]	@ (34184074 <HAL_RCCEx_PeriphCLKConfig+0xa38>)
34183f34:	428b      	cmp	r3, r1
34183f36:	f001 8001 	beq.w	34184f3c <HAL_RCCEx_PeriphCLKConfig+0x1900>
34183f3a:	494f      	ldr	r1, [pc, #316]	@ (34184078 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
34183f3c:	428b      	cmp	r3, r1
34183f3e:	f001 8177 	beq.w	34185230 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
34183f42:	494e      	ldr	r1, [pc, #312]	@ (3418407c <HAL_RCCEx_PeriphCLKConfig+0xa40>)
34183f44:	428b      	cmp	r3, r1
34183f46:	f000 8413 	beq.w	34184770 <HAL_RCCEx_PeriphCLKConfig+0x1134>
34183f4a:	4e40      	ldr	r6, [pc, #256]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183f4c:	fa5f fc83 	uxtb.w	ip, r3
34183f50:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f54:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f58:	0e1d      	lsrs	r5, r3, #24
34183f5a:	fa05 f50e 	lsl.w	r5, r5, lr
34183f5e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183f62:	ea21 0105 	bic.w	r1, r1, r5
34183f66:	fa03 f30e 	lsl.w	r3, r3, lr
34183f6a:	430b      	orrs	r3, r1
34183f6c:	f84c 3006 	str.w	r3, [ip, r6]
34183f70:	0713      	lsls	r3, r2, #28
34183f72:	d520      	bpl.n	34183fb6 <HAL_RCCEx_PeriphCLKConfig+0x97a>
34183f74:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
34183f78:	4941      	ldr	r1, [pc, #260]	@ (34184080 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
34183f7a:	428b      	cmp	r3, r1
34183f7c:	f000 84a3 	beq.w	341848c6 <HAL_RCCEx_PeriphCLKConfig+0x128a>
34183f80:	4940      	ldr	r1, [pc, #256]	@ (34184084 <HAL_RCCEx_PeriphCLKConfig+0xa48>)
34183f82:	428b      	cmp	r3, r1
34183f84:	f001 82f9 	beq.w	3418557a <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
34183f88:	493f      	ldr	r1, [pc, #252]	@ (34184088 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
34183f8a:	428b      	cmp	r3, r1
34183f8c:	f000 83c9 	beq.w	34184722 <HAL_RCCEx_PeriphCLKConfig+0x10e6>
34183f90:	4e2e      	ldr	r6, [pc, #184]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183f92:	fa5f fc83 	uxtb.w	ip, r3
34183f96:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183f9a:	f85c 1006 	ldr.w	r1, [ip, r6]
34183f9e:	0e1d      	lsrs	r5, r3, #24
34183fa0:	fa05 f50e 	lsl.w	r5, r5, lr
34183fa4:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183fa8:	ea21 0105 	bic.w	r1, r1, r5
34183fac:	fa03 f30e 	lsl.w	r3, r3, lr
34183fb0:	430b      	orrs	r3, r1
34183fb2:	f84c 3006 	str.w	r3, [ip, r6]
34183fb6:	06d7      	lsls	r7, r2, #27
34183fb8:	d520      	bpl.n	34183ffc <HAL_RCCEx_PeriphCLKConfig+0x9c0>
34183fba:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
34183fbe:	4933      	ldr	r1, [pc, #204]	@ (3418408c <HAL_RCCEx_PeriphCLKConfig+0xa50>)
34183fc0:	428b      	cmp	r3, r1
34183fc2:	f000 8710 	beq.w	34184de6 <HAL_RCCEx_PeriphCLKConfig+0x17aa>
34183fc6:	4932      	ldr	r1, [pc, #200]	@ (34184090 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
34183fc8:	428b      	cmp	r3, r1
34183fca:	f001 81af 	beq.w	3418532c <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
34183fce:	4931      	ldr	r1, [pc, #196]	@ (34184094 <HAL_RCCEx_PeriphCLKConfig+0xa58>)
34183fd0:	428b      	cmp	r3, r1
34183fd2:	f000 83c2 	beq.w	3418475a <HAL_RCCEx_PeriphCLKConfig+0x111e>
34183fd6:	4e1d      	ldr	r6, [pc, #116]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183fd8:	fa5f fc83 	uxtb.w	ip, r3
34183fdc:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183fe0:	f85c 1006 	ldr.w	r1, [ip, r6]
34183fe4:	0e1d      	lsrs	r5, r3, #24
34183fe6:	fa05 f50e 	lsl.w	r5, r5, lr
34183fea:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183fee:	ea21 0105 	bic.w	r1, r1, r5
34183ff2:	fa03 f30e 	lsl.w	r3, r3, lr
34183ff6:	430b      	orrs	r3, r1
34183ff8:	f84c 3006 	str.w	r3, [ip, r6]
34183ffc:	0696      	lsls	r6, r2, #26
34183ffe:	d551      	bpl.n	341840a4 <HAL_RCCEx_PeriphCLKConfig+0xa68>
34184000:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34184004:	4924      	ldr	r1, [pc, #144]	@ (34184098 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
34184006:	428b      	cmp	r3, r1
34184008:	f000 8471 	beq.w	341848ee <HAL_RCCEx_PeriphCLKConfig+0x12b2>
3418400c:	4923      	ldr	r1, [pc, #140]	@ (3418409c <HAL_RCCEx_PeriphCLKConfig+0xa60>)
3418400e:	428b      	cmp	r3, r1
34184010:	f001 82c8 	beq.w	341855a4 <HAL_RCCEx_PeriphCLKConfig+0x1f68>
34184014:	4922      	ldr	r1, [pc, #136]	@ (341840a0 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
34184016:	428b      	cmp	r3, r1
34184018:	f000 838e 	beq.w	34184738 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
3418401c:	4e0b      	ldr	r6, [pc, #44]	@ (3418404c <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418401e:	fa5f fc83 	uxtb.w	ip, r3
34184022:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184026:	f85c 1006 	ldr.w	r1, [ip, r6]
3418402a:	0e1d      	lsrs	r5, r3, #24
3418402c:	fa05 f50e 	lsl.w	r5, r5, lr
34184030:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184034:	ea21 0105 	bic.w	r1, r1, r5
34184038:	fa03 f30e 	lsl.w	r3, r3, lr
3418403c:	430b      	orrs	r3, r1
3418403e:	f84c 3006 	str.w	r3, [ip, r6]
34184042:	e02f      	b.n	341840a4 <HAL_RCCEx_PeriphCLKConfig+0xa68>
34184044:	0701182c 	.word	0x0701182c
34184048:	56028000 	.word	0x56028000
3418404c:	56028144 	.word	0x56028144
34184050:	07021418 	.word	0x07021418
34184054:	07031418 	.word	0x07031418
34184058:	07011418 	.word	0x07011418
3418405c:	07021818 	.word	0x07021818
34184060:	07031818 	.word	0x07031818
34184064:	07011818 	.word	0x07011818
34184068:	07020420 	.word	0x07020420
3418406c:	07030420 	.word	0x07030420
34184070:	07010420 	.word	0x07010420
34184074:	07020820 	.word	0x07020820
34184078:	07030820 	.word	0x07030820
3418407c:	07010820 	.word	0x07010820
34184080:	07020c20 	.word	0x07020c20
34184084:	07030c20 	.word	0x07030c20
34184088:	07010c20 	.word	0x07010c20
3418408c:	07021020 	.word	0x07021020
34184090:	07031020 	.word	0x07031020
34184094:	07011020 	.word	0x07011020
34184098:	07021420 	.word	0x07021420
3418409c:	07031420 	.word	0x07031420
341840a0:	07011420 	.word	0x07011420
341840a4:	0655      	lsls	r5, r2, #25
341840a6:	d520      	bpl.n	341840ea <HAL_RCCEx_PeriphCLKConfig+0xaae>
341840a8:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341840ac:	49c4      	ldr	r1, [pc, #784]	@ (341843c0 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
341840ae:	428b      	cmp	r3, r1
341840b0:	f000 8782 	beq.w	34184fb8 <HAL_RCCEx_PeriphCLKConfig+0x197c>
341840b4:	49c3      	ldr	r1, [pc, #780]	@ (341843c4 <HAL_RCCEx_PeriphCLKConfig+0xd88>)
341840b6:	428b      	cmp	r3, r1
341840b8:	f000 87a7 	beq.w	3418500a <HAL_RCCEx_PeriphCLKConfig+0x19ce>
341840bc:	49c2      	ldr	r1, [pc, #776]	@ (341843c8 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
341840be:	428b      	cmp	r3, r1
341840c0:	f000 8362 	beq.w	34184788 <HAL_RCCEx_PeriphCLKConfig+0x114c>
341840c4:	4ec1      	ldr	r6, [pc, #772]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341840c6:	fa5f fc83 	uxtb.w	ip, r3
341840ca:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341840ce:	f85c 1006 	ldr.w	r1, [ip, r6]
341840d2:	0e1d      	lsrs	r5, r3, #24
341840d4:	fa05 f50e 	lsl.w	r5, r5, lr
341840d8:	f3c3 4307 	ubfx	r3, r3, #16, #8
341840dc:	ea21 0105 	bic.w	r1, r1, r5
341840e0:	fa03 f30e 	lsl.w	r3, r3, lr
341840e4:	430b      	orrs	r3, r1
341840e6:	f84c 3006 	str.w	r3, [ip, r6]
341840ea:	05d0      	lsls	r0, r2, #23
341840ec:	d520      	bpl.n	34184130 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
341840ee:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
341840f2:	49b7      	ldr	r1, [pc, #732]	@ (341843d0 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
341840f4:	428b      	cmp	r3, r1
341840f6:	f000 8735 	beq.w	34184f64 <HAL_RCCEx_PeriphCLKConfig+0x1928>
341840fa:	49b6      	ldr	r1, [pc, #728]	@ (341843d4 <HAL_RCCEx_PeriphCLKConfig+0xd98>)
341840fc:	428b      	cmp	r3, r1
341840fe:	f000 8799 	beq.w	34185034 <HAL_RCCEx_PeriphCLKConfig+0x19f8>
34184102:	49b5      	ldr	r1, [pc, #724]	@ (341843d8 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
34184104:	428b      	cmp	r3, r1
34184106:	f000 834f 	beq.w	341847a8 <HAL_RCCEx_PeriphCLKConfig+0x116c>
3418410a:	4eb0      	ldr	r6, [pc, #704]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418410c:	fa5f fc83 	uxtb.w	ip, r3
34184110:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184114:	f85c 1006 	ldr.w	r1, [ip, r6]
34184118:	0e1d      	lsrs	r5, r3, #24
3418411a:	fa05 f50e 	lsl.w	r5, r5, lr
3418411e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184122:	ea21 0105 	bic.w	r1, r1, r5
34184126:	fa03 f30e 	lsl.w	r3, r3, lr
3418412a:	430b      	orrs	r3, r1
3418412c:	f84c 3006 	str.w	r3, [ip, r6]
34184130:	0591      	lsls	r1, r2, #22
34184132:	d520      	bpl.n	34184176 <HAL_RCCEx_PeriphCLKConfig+0xb3a>
34184134:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34184138:	49a8      	ldr	r1, [pc, #672]	@ (341843dc <HAL_RCCEx_PeriphCLKConfig+0xda0>)
3418413a:	428b      	cmp	r3, r1
3418413c:	f000 8372 	beq.w	34184824 <HAL_RCCEx_PeriphCLKConfig+0x11e8>
34184140:	49a7      	ldr	r1, [pc, #668]	@ (341843e0 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
34184142:	428b      	cmp	r3, r1
34184144:	f001 809e 	beq.w	34185284 <HAL_RCCEx_PeriphCLKConfig+0x1c48>
34184148:	49a6      	ldr	r1, [pc, #664]	@ (341843e4 <HAL_RCCEx_PeriphCLKConfig+0xda8>)
3418414a:	428b      	cmp	r3, r1
3418414c:	f000 8340 	beq.w	341847d0 <HAL_RCCEx_PeriphCLKConfig+0x1194>
34184150:	4e9e      	ldr	r6, [pc, #632]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184152:	fa5f fc83 	uxtb.w	ip, r3
34184156:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418415a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418415e:	0e1d      	lsrs	r5, r3, #24
34184160:	fa05 f50e 	lsl.w	r5, r5, lr
34184164:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184168:	ea21 0105 	bic.w	r1, r1, r5
3418416c:	fa03 f30e 	lsl.w	r3, r3, lr
34184170:	430b      	orrs	r3, r1
34184172:	f84c 3006 	str.w	r3, [ip, r6]
34184176:	0553      	lsls	r3, r2, #21
34184178:	d520      	bpl.n	341841bc <HAL_RCCEx_PeriphCLKConfig+0xb80>
3418417a:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
3418417e:	499a      	ldr	r1, [pc, #616]	@ (341843e8 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
34184180:	428b      	cmp	r3, r1
34184182:	f000 86b1 	beq.w	34184ee8 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
34184186:	4999      	ldr	r1, [pc, #612]	@ (341843ec <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
34184188:	428b      	cmp	r3, r1
3418418a:	f000 8768 	beq.w	3418505e <HAL_RCCEx_PeriphCLKConfig+0x1a22>
3418418e:	4998      	ldr	r1, [pc, #608]	@ (341843f0 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
34184190:	428b      	cmp	r3, r1
34184192:	f000 8313 	beq.w	341847bc <HAL_RCCEx_PeriphCLKConfig+0x1180>
34184196:	4e8d      	ldr	r6, [pc, #564]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184198:	fa5f fc83 	uxtb.w	ip, r3
3418419c:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341841a0:	f85c 1006 	ldr.w	r1, [ip, r6]
341841a4:	0e1d      	lsrs	r5, r3, #24
341841a6:	fa05 f50e 	lsl.w	r5, r5, lr
341841aa:	f3c3 4307 	ubfx	r3, r3, #16, #8
341841ae:	ea21 0105 	bic.w	r1, r1, r5
341841b2:	fa03 f30e 	lsl.w	r3, r3, lr
341841b6:	430b      	orrs	r3, r1
341841b8:	f84c 3006 	str.w	r3, [ip, r6]
341841bc:	0517      	lsls	r7, r2, #20
341841be:	d520      	bpl.n	34184202 <HAL_RCCEx_PeriphCLKConfig+0xbc6>
341841c0:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
341841c4:	498b      	ldr	r1, [pc, #556]	@ (341843f4 <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
341841c6:	428b      	cmp	r3, r1
341841c8:	f000 85b9 	beq.w	34184d3e <HAL_RCCEx_PeriphCLKConfig+0x1702>
341841cc:	498a      	ldr	r1, [pc, #552]	@ (341843f8 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
341841ce:	428b      	cmp	r3, r1
341841d0:	f001 817d 	beq.w	341854ce <HAL_RCCEx_PeriphCLKConfig+0x1e92>
341841d4:	4989      	ldr	r1, [pc, #548]	@ (341843fc <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
341841d6:	428b      	cmp	r3, r1
341841d8:	f000 8304 	beq.w	341847e4 <HAL_RCCEx_PeriphCLKConfig+0x11a8>
341841dc:	4e7b      	ldr	r6, [pc, #492]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341841de:	fa5f fc83 	uxtb.w	ip, r3
341841e2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341841e6:	f85c 1006 	ldr.w	r1, [ip, r6]
341841ea:	0e1d      	lsrs	r5, r3, #24
341841ec:	fa05 f50e 	lsl.w	r5, r5, lr
341841f0:	f3c3 4307 	ubfx	r3, r3, #16, #8
341841f4:	ea21 0105 	bic.w	r1, r1, r5
341841f8:	fa03 f30e 	lsl.w	r3, r3, lr
341841fc:	430b      	orrs	r3, r1
341841fe:	f84c 3006 	str.w	r3, [ip, r6]
34184202:	04d6      	lsls	r6, r2, #19
34184204:	d520      	bpl.n	34184248 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
34184206:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
3418420a:	497d      	ldr	r1, [pc, #500]	@ (34184400 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
3418420c:	428b      	cmp	r3, r1
3418420e:	f000 86be 	beq.w	34184f8e <HAL_RCCEx_PeriphCLKConfig+0x1952>
34184212:	497c      	ldr	r1, [pc, #496]	@ (34184404 <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
34184214:	428b      	cmp	r3, r1
34184216:	f000 8737 	beq.w	34185088 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
3418421a:	497b      	ldr	r1, [pc, #492]	@ (34184408 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
3418421c:	428b      	cmp	r3, r1
3418421e:	f000 82c8 	beq.w	341847b2 <HAL_RCCEx_PeriphCLKConfig+0x1176>
34184222:	4e6a      	ldr	r6, [pc, #424]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184224:	fa5f fc83 	uxtb.w	ip, r3
34184228:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418422c:	f85c 1006 	ldr.w	r1, [ip, r6]
34184230:	0e1d      	lsrs	r5, r3, #24
34184232:	fa05 f50e 	lsl.w	r5, r5, lr
34184236:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418423a:	ea21 0105 	bic.w	r1, r1, r5
3418423e:	fa03 f30e 	lsl.w	r3, r3, lr
34184242:	430b      	orrs	r3, r1
34184244:	f84c 3006 	str.w	r3, [ip, r6]
34184248:	0495      	lsls	r5, r2, #18
3418424a:	d520      	bpl.n	3418428e <HAL_RCCEx_PeriphCLKConfig+0xc52>
3418424c:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
34184250:	496e      	ldr	r1, [pc, #440]	@ (3418440c <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
34184252:	428b      	cmp	r3, r1
34184254:	f000 82fa 	beq.w	3418484c <HAL_RCCEx_PeriphCLKConfig+0x1210>
34184258:	496d      	ldr	r1, [pc, #436]	@ (34184410 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
3418425a:	428b      	cmp	r3, r1
3418425c:	f001 814c 	beq.w	341854f8 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
34184260:	496c      	ldr	r1, [pc, #432]	@ (34184414 <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
34184262:	428b      	cmp	r3, r1
34184264:	f000 82b9 	beq.w	341847da <HAL_RCCEx_PeriphCLKConfig+0x119e>
34184268:	4e58      	ldr	r6, [pc, #352]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418426a:	fa5f fc83 	uxtb.w	ip, r3
3418426e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184272:	f85c 1006 	ldr.w	r1, [ip, r6]
34184276:	0e1d      	lsrs	r5, r3, #24
34184278:	fa05 f50e 	lsl.w	r5, r5, lr
3418427c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184280:	ea21 0105 	bic.w	r1, r1, r5
34184284:	fa03 f30e 	lsl.w	r3, r3, lr
34184288:	430b      	orrs	r3, r1
3418428a:	f84c 3006 	str.w	r3, [ip, r6]
3418428e:	0450      	lsls	r0, r2, #17
34184290:	d520      	bpl.n	341842d4 <HAL_RCCEx_PeriphCLKConfig+0xc98>
34184292:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
34184296:	4960      	ldr	r1, [pc, #384]	@ (34184418 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
34184298:	428b      	cmp	r3, r1
3418429a:	f000 8610 	beq.w	34184ebe <HAL_RCCEx_PeriphCLKConfig+0x1882>
3418429e:	495f      	ldr	r1, [pc, #380]	@ (3418441c <HAL_RCCEx_PeriphCLKConfig+0xde0>)
341842a0:	428b      	cmp	r3, r1
341842a2:	f000 87da 	beq.w	3418525a <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
341842a6:	495e      	ldr	r1, [pc, #376]	@ (34184420 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
341842a8:	428b      	cmp	r3, r1
341842aa:	f000 828c 	beq.w	341847c6 <HAL_RCCEx_PeriphCLKConfig+0x118a>
341842ae:	4e47      	ldr	r6, [pc, #284]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341842b0:	fa5f fc83 	uxtb.w	ip, r3
341842b4:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341842b8:	f85c 1006 	ldr.w	r1, [ip, r6]
341842bc:	0e1d      	lsrs	r5, r3, #24
341842be:	fa05 f50e 	lsl.w	r5, r5, lr
341842c2:	f3c3 4307 	ubfx	r3, r3, #16, #8
341842c6:	ea21 0105 	bic.w	r1, r1, r5
341842ca:	fa03 f30e 	lsl.w	r3, r3, lr
341842ce:	430b      	orrs	r3, r1
341842d0:	f84c 3006 	str.w	r3, [ip, r6]
341842d4:	0411      	lsls	r1, r2, #16
341842d6:	d520      	bpl.n	3418431a <HAL_RCCEx_PeriphCLKConfig+0xcde>
341842d8:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
341842dc:	4951      	ldr	r1, [pc, #324]	@ (34184424 <HAL_RCCEx_PeriphCLKConfig+0xde8>)
341842de:	428b      	cmp	r3, r1
341842e0:	f000 8518 	beq.w	34184d14 <HAL_RCCEx_PeriphCLKConfig+0x16d8>
341842e4:	4950      	ldr	r1, [pc, #320]	@ (34184428 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
341842e6:	428b      	cmp	r3, r1
341842e8:	f000 8736 	beq.w	34185158 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
341842ec:	494f      	ldr	r1, [pc, #316]	@ (3418442c <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
341842ee:	428b      	cmp	r3, r1
341842f0:	f000 827d 	beq.w	341847ee <HAL_RCCEx_PeriphCLKConfig+0x11b2>
341842f4:	4e35      	ldr	r6, [pc, #212]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341842f6:	fa5f fc83 	uxtb.w	ip, r3
341842fa:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341842fe:	f85c 1006 	ldr.w	r1, [ip, r6]
34184302:	0e1d      	lsrs	r5, r3, #24
34184304:	fa05 f50e 	lsl.w	r5, r5, lr
34184308:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418430c:	ea21 0105 	bic.w	r1, r1, r5
34184310:	fa03 f30e 	lsl.w	r3, r3, lr
34184314:	430b      	orrs	r3, r1
34184316:	f84c 3006 	str.w	r3, [ip, r6]
3418431a:	03d3      	lsls	r3, r2, #15
3418431c:	d520      	bpl.n	34184360 <HAL_RCCEx_PeriphCLKConfig+0xd24>
3418431e:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
34184322:	4943      	ldr	r1, [pc, #268]	@ (34184430 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
34184324:	428b      	cmp	r3, r1
34184326:	f000 834b 	beq.w	341849c0 <HAL_RCCEx_PeriphCLKConfig+0x1384>
3418432a:	4942      	ldr	r1, [pc, #264]	@ (34184434 <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
3418432c:	428b      	cmp	r3, r1
3418432e:	f000 8728 	beq.w	34185182 <HAL_RCCEx_PeriphCLKConfig+0x1b46>
34184332:	4941      	ldr	r1, [pc, #260]	@ (34184438 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
34184334:	428b      	cmp	r3, r1
34184336:	f000 825f 	beq.w	341847f8 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
3418433a:	4e24      	ldr	r6, [pc, #144]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418433c:	fa5f fc83 	uxtb.w	ip, r3
34184340:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184344:	f85c 1006 	ldr.w	r1, [ip, r6]
34184348:	0e1d      	lsrs	r5, r3, #24
3418434a:	fa05 f50e 	lsl.w	r5, r5, lr
3418434e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184352:	ea21 0105 	bic.w	r1, r1, r5
34184356:	fa03 f30e 	lsl.w	r3, r3, lr
3418435a:	430b      	orrs	r3, r1
3418435c:	f84c 3006 	str.w	r3, [ip, r6]
34184360:	0397      	lsls	r7, r2, #14
34184362:	d520      	bpl.n	341843a6 <HAL_RCCEx_PeriphCLKConfig+0xd6a>
34184364:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
34184368:	4934      	ldr	r1, [pc, #208]	@ (3418443c <HAL_RCCEx_PeriphCLKConfig+0xe00>)
3418436a:	428b      	cmp	r3, r1
3418436c:	f000 84fc 	beq.w	34184d68 <HAL_RCCEx_PeriphCLKConfig+0x172c>
34184370:	4933      	ldr	r1, [pc, #204]	@ (34184440 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
34184372:	428b      	cmp	r3, r1
34184374:	f000 87c5 	beq.w	34185302 <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
34184378:	4932      	ldr	r1, [pc, #200]	@ (34184444 <HAL_RCCEx_PeriphCLKConfig+0xe08>)
3418437a:	428b      	cmp	r3, r1
3418437c:	f000 8241 	beq.w	34184802 <HAL_RCCEx_PeriphCLKConfig+0x11c6>
34184380:	4e12      	ldr	r6, [pc, #72]	@ (341843cc <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34184382:	fa5f fc83 	uxtb.w	ip, r3
34184386:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418438a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418438e:	0e1d      	lsrs	r5, r3, #24
34184390:	fa05 f50e 	lsl.w	r5, r5, lr
34184394:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184398:	ea21 0105 	bic.w	r1, r1, r5
3418439c:	fa03 f30e 	lsl.w	r3, r3, lr
341843a0:	430b      	orrs	r3, r1
341843a2:	f84c 3006 	str.w	r3, [ip, r6]
341843a6:	0356      	lsls	r6, r2, #13
341843a8:	d575      	bpl.n	34184496 <HAL_RCCEx_PeriphCLKConfig+0xe5a>
341843aa:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
341843ae:	4926      	ldr	r1, [pc, #152]	@ (34184448 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
341843b0:	428b      	cmp	r3, r1
341843b2:	f000 84ee 	beq.w	34184d92 <HAL_RCCEx_PeriphCLKConfig+0x1756>
341843b6:	4925      	ldr	r1, [pc, #148]	@ (3418444c <HAL_RCCEx_PeriphCLKConfig+0xe10>)
341843b8:	428b      	cmp	r3, r1
341843ba:	d14d      	bne.n	34184458 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
341843bc:	e048      	b.n	34184450 <HAL_RCCEx_PeriphCLKConfig+0xe14>
341843be:	bf00      	nop
341843c0:	07021820 	.word	0x07021820
341843c4:	07031820 	.word	0x07031820
341843c8:	07011820 	.word	0x07011820
341843cc:	56028144 	.word	0x56028144
341843d0:	07020030 	.word	0x07020030
341843d4:	07030030 	.word	0x07030030
341843d8:	07010030 	.word	0x07010030
341843dc:	07020430 	.word	0x07020430
341843e0:	07030430 	.word	0x07030430
341843e4:	07010430 	.word	0x07010430
341843e8:	07020830 	.word	0x07020830
341843ec:	07030830 	.word	0x07030830
341843f0:	07010830 	.word	0x07010830
341843f4:	07020c30 	.word	0x07020c30
341843f8:	07030c30 	.word	0x07030c30
341843fc:	07010c30 	.word	0x07010c30
34184400:	07021030 	.word	0x07021030
34184404:	07031030 	.word	0x07031030
34184408:	07011030 	.word	0x07011030
3418440c:	07021430 	.word	0x07021430
34184410:	07031430 	.word	0x07031430
34184414:	07011430 	.word	0x07011430
34184418:	07021830 	.word	0x07021830
3418441c:	07031830 	.word	0x07031830
34184420:	07011830 	.word	0x07011830
34184424:	07021c30 	.word	0x07021c30
34184428:	07031c30 	.word	0x07031c30
3418442c:	07011c30 	.word	0x07011c30
34184430:	07020034 	.word	0x07020034
34184434:	07030034 	.word	0x07030034
34184438:	07010034 	.word	0x07010034
3418443c:	07020434 	.word	0x07020434
34184440:	07030434 	.word	0x07030434
34184444:	07010434 	.word	0x07010434
34184448:	03020c14 	.word	0x03020c14
3418444c:	03010c14 	.word	0x03010c14
34184450:	2540      	movs	r5, #64	@ 0x40
34184452:	49d0      	ldr	r1, [pc, #832]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184454:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184458:	4ecf      	ldr	r6, [pc, #828]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
3418445a:	fa5f fc83 	uxtb.w	ip, r3
3418445e:	f85c 1006 	ldr.w	r1, [ip, r6]
34184462:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184466:	f3c3 6506 	ubfx	r5, r3, #24, #7
3418446a:	fa05 f50e 	lsl.w	r5, r5, lr
3418446e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184472:	ea21 0105 	bic.w	r1, r1, r5
34184476:	fa03 f30e 	lsl.w	r3, r3, lr
3418447a:	430b      	orrs	r3, r1
3418447c:	f84c 3006 	str.w	r3, [ip, r6]
34184480:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34184484:	49c3      	ldr	r1, [pc, #780]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184486:	2b00      	cmp	r3, #0
34184488:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
3418448a:	bfb4      	ite	lt
3418448c:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184490:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34184494:	654b      	str	r3, [r1, #84]	@ 0x54
34184496:	02d5      	lsls	r5, r2, #11
34184498:	d52b      	bpl.n	341844f2 <HAL_RCCEx_PeriphCLKConfig+0xeb6>
3418449a:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
3418449e:	49bf      	ldr	r1, [pc, #764]	@ (3418479c <HAL_RCCEx_PeriphCLKConfig+0x1160>)
341844a0:	428b      	cmp	r3, r1
341844a2:	f000 848b 	beq.w	34184dbc <HAL_RCCEx_PeriphCLKConfig+0x1780>
341844a6:	49be      	ldr	r1, [pc, #760]	@ (341847a0 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
341844a8:	428b      	cmp	r3, r1
341844aa:	d103      	bne.n	341844b4 <HAL_RCCEx_PeriphCLKConfig+0xe78>
341844ac:	2540      	movs	r5, #64	@ 0x40
341844ae:	49b9      	ldr	r1, [pc, #740]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341844b0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341844b4:	4eb8      	ldr	r6, [pc, #736]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
341844b6:	fa5f fc83 	uxtb.w	ip, r3
341844ba:	f85c 1006 	ldr.w	r1, [ip, r6]
341844be:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341844c2:	f3c3 6506 	ubfx	r5, r3, #24, #7
341844c6:	fa05 f50e 	lsl.w	r5, r5, lr
341844ca:	f3c3 4307 	ubfx	r3, r3, #16, #8
341844ce:	ea21 0105 	bic.w	r1, r1, r5
341844d2:	fa03 f30e 	lsl.w	r3, r3, lr
341844d6:	430b      	orrs	r3, r1
341844d8:	f84c 3006 	str.w	r3, [ip, r6]
341844dc:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
341844e0:	49ac      	ldr	r1, [pc, #688]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341844e2:	2b00      	cmp	r3, #0
341844e4:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
341844e6:	bfb4      	ite	lt
341844e8:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
341844ec:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
341844f0:	654b      	str	r3, [r1, #84]	@ 0x54
341844f2:	0310      	lsls	r0, r2, #12
341844f4:	d520      	bpl.n	34184538 <HAL_RCCEx_PeriphCLKConfig+0xefc>
341844f6:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
341844fa:	4ea7      	ldr	r6, [pc, #668]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
341844fc:	fa5f fc83 	uxtb.w	ip, r3
34184500:	f85c 1006 	ldr.w	r1, [ip, r6]
34184504:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34184508:	f3c3 6506 	ubfx	r5, r3, #24, #7
3418450c:	fa05 f50e 	lsl.w	r5, r5, lr
34184510:	f3c3 4307 	ubfx	r3, r3, #16, #8
34184514:	ea21 0105 	bic.w	r1, r1, r5
34184518:	fa03 f30e 	lsl.w	r3, r3, lr
3418451c:	430b      	orrs	r3, r1
3418451e:	f84c 3006 	str.w	r3, [ip, r6]
34184522:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34184526:	499b      	ldr	r1, [pc, #620]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184528:	2b00      	cmp	r3, #0
3418452a:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
3418452c:	bfb4      	ite	lt
3418452e:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184532:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34184536:	654b      	str	r3, [r1, #84]	@ 0x54
34184538:	0291      	lsls	r1, r2, #10
3418453a:	d520      	bpl.n	3418457e <HAL_RCCEx_PeriphCLKConfig+0xf42>
3418453c:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34184540:	4e95      	ldr	r6, [pc, #596]	@ (34184798 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34184542:	fa5f fc83 	uxtb.w	ip, r3
34184546:	f85c 1006 	ldr.w	r1, [ip, r6]
3418454a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418454e:	f3c3 6506 	ubfx	r5, r3, #24, #7
34184552:	fa05 f50e 	lsl.w	r5, r5, lr
34184556:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418455a:	ea21 0105 	bic.w	r1, r1, r5
3418455e:	fa03 f30e 	lsl.w	r3, r3, lr
34184562:	430b      	orrs	r3, r1
34184564:	f84c 3006 	str.w	r3, [ip, r6]
34184568:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
3418456c:	4989      	ldr	r1, [pc, #548]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418456e:	2b00      	cmp	r3, #0
34184570:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34184572:	bfb4      	ite	lt
34184574:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34184578:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
3418457c:	654b      	str	r3, [r1, #84]	@ 0x54
3418457e:	0613      	lsls	r3, r2, #24
34184580:	d508      	bpl.n	34184594 <HAL_RCCEx_PeriphCLKConfig+0xf58>
34184582:	4a84      	ldr	r2, [pc, #528]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184584:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
34184588:	6a53      	ldr	r3, [r2, #36]	@ 0x24
3418458a:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
3418458e:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
34184592:	6253      	str	r3, [r2, #36]	@ 0x24
34184594:	4640      	mov	r0, r8
34184596:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418459a:	f400 7540 	and.w	r5, r0, #768	@ 0x300
3418459e:	428d      	cmp	r5, r1
341845a0:	f43f a85e 	beq.w	34183660 <HAL_RCCEx_PeriphCLKConfig+0x24>
341845a4:	497f      	ldr	r1, [pc, #508]	@ (341847a4 <HAL_RCCEx_PeriphCLKConfig+0x1168>)
341845a6:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
341845a8:	f045 0501 	orr.w	r5, r5, #1
341845ac:	62cd      	str	r5, [r1, #44]	@ 0x2c
341845ae:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
341845b0:	07cd      	lsls	r5, r1, #31
341845b2:	f53f a855 	bmi.w	34183660 <HAL_RCCEx_PeriphCLKConfig+0x24>
341845b6:	f04f 0801 	mov.w	r8, #1
341845ba:	f7ff b865 	b.w	34183688 <HAL_RCCEx_PeriphCLKConfig+0x4c>
341845be:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341845c2:	4d74      	ldr	r5, [pc, #464]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845c4:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341845c6:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
341845ca:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341845cc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845d0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845d4:	3f01      	subs	r7, #1
341845d6:	4301      	orrs	r1, r0
341845d8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341845dc:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
341845e0:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341845e4:	f7ff b873 	b.w	341836ce <HAL_RCCEx_PeriphCLKConfig+0x92>
341845e8:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341845ec:	4d69      	ldr	r5, [pc, #420]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341845ee:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341845f0:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
341845f4:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341845f6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845fa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845fe:	3f01      	subs	r7, #1
34184600:	4301      	orrs	r1, r0
34184602:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184606:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
3418460a:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418460e:	f7ff b85e 	b.w	341836ce <HAL_RCCEx_PeriphCLKConfig+0x92>
34184612:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184616:	4d5f      	ldr	r5, [pc, #380]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184618:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
3418461c:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
34184620:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34184624:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184628:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418462c:	3f01      	subs	r7, #1
3418462e:	4301      	orrs	r1, r0
34184630:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184634:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
34184638:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418463c:	f7ff b847 	b.w	341836ce <HAL_RCCEx_PeriphCLKConfig+0x92>
34184640:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34184644:	4d53      	ldr	r5, [pc, #332]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184646:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
3418464a:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
3418464e:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34184652:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184656:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418465a:	3f01      	subs	r7, #1
3418465c:	4301      	orrs	r1, r0
3418465e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184662:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
34184666:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
3418466a:	f7ff b830 	b.w	341836ce <HAL_RCCEx_PeriphCLKConfig+0x92>
3418466e:	2640      	movs	r6, #64	@ 0x40
34184670:	4d48      	ldr	r5, [pc, #288]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184672:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184676:	f7ff b9eb 	b.w	34183a50 <HAL_RCCEx_PeriphCLKConfig+0x414>
3418467a:	2640      	movs	r6, #64	@ 0x40
3418467c:	4d45      	ldr	r5, [pc, #276]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418467e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184682:	f7ff ba69 	b.w	34183b58 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184686:	2640      	movs	r6, #64	@ 0x40
34184688:	4d42      	ldr	r5, [pc, #264]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418468a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418468e:	f7ff ba21 	b.w	34183ad4 <HAL_RCCEx_PeriphCLKConfig+0x498>
34184692:	2640      	movs	r6, #64	@ 0x40
34184694:	4d3f      	ldr	r5, [pc, #252]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184696:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418469a:	f7ff b9fa 	b.w	34183a92 <HAL_RCCEx_PeriphCLKConfig+0x456>
3418469e:	2640      	movs	r6, #64	@ 0x40
341846a0:	4d3c      	ldr	r5, [pc, #240]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846a2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846a6:	f7ff b8a2 	b.w	341837ee <HAL_RCCEx_PeriphCLKConfig+0x1b2>
341846aa:	2640      	movs	r6, #64	@ 0x40
341846ac:	4d39      	ldr	r5, [pc, #228]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846ae:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846b2:	f7ff b866 	b.w	34183782 <HAL_RCCEx_PeriphCLKConfig+0x146>
341846b6:	2640      	movs	r6, #64	@ 0x40
341846b8:	4936      	ldr	r1, [pc, #216]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846ba:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341846be:	f7ff b8d5 	b.w	3418386c <HAL_RCCEx_PeriphCLKConfig+0x230>
341846c2:	2640      	movs	r6, #64	@ 0x40
341846c4:	4d33      	ldr	r5, [pc, #204]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846c6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846ca:	f7ff ba66 	b.w	34183b9a <HAL_RCCEx_PeriphCLKConfig+0x55e>
341846ce:	2640      	movs	r6, #64	@ 0x40
341846d0:	4d30      	ldr	r5, [pc, #192]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846d2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846d6:	f7ff b812 	b.w	341836fe <HAL_RCCEx_PeriphCLKConfig+0xc2>
341846da:	2640      	movs	r6, #64	@ 0x40
341846dc:	4d2d      	ldr	r5, [pc, #180]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846de:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846e2:	f7ff b82d 	b.w	34183740 <HAL_RCCEx_PeriphCLKConfig+0x104>
341846e6:	2640      	movs	r6, #64	@ 0x40
341846e8:	4d2a      	ldr	r5, [pc, #168]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846ea:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846ee:	f7ff b89f 	b.w	34183830 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
341846f2:	2640      	movs	r6, #64	@ 0x40
341846f4:	4d27      	ldr	r5, [pc, #156]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
341846f6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341846fa:	f7ff ba0c 	b.w	34183b16 <HAL_RCCEx_PeriphCLKConfig+0x4da>
341846fe:	2640      	movs	r6, #64	@ 0x40
34184700:	4924      	ldr	r1, [pc, #144]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184702:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184706:	f7ff b85a 	b.w	341837be <HAL_RCCEx_PeriphCLKConfig+0x182>
3418470a:	2640      	movs	r6, #64	@ 0x40
3418470c:	4921      	ldr	r1, [pc, #132]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418470e:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184712:	f7ff b8c8 	b.w	341838a6 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184716:	2540      	movs	r5, #64	@ 0x40
34184718:	491e      	ldr	r1, [pc, #120]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418471a:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418471e:	f7ff bbb9 	b.w	34183e94 <HAL_RCCEx_PeriphCLKConfig+0x858>
34184722:	2540      	movs	r5, #64	@ 0x40
34184724:	491b      	ldr	r1, [pc, #108]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184726:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418472a:	e431      	b.n	34183f90 <HAL_RCCEx_PeriphCLKConfig+0x954>
3418472c:	2540      	movs	r5, #64	@ 0x40
3418472e:	4919      	ldr	r1, [pc, #100]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184730:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184734:	f7ff bbe6 	b.w	34183f04 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184738:	2540      	movs	r5, #64	@ 0x40
3418473a:	4916      	ldr	r1, [pc, #88]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418473c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184740:	e46c      	b.n	3418401c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184742:	2540      	movs	r5, #64	@ 0x40
34184744:	4b13      	ldr	r3, [pc, #76]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184746:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
3418474a:	f7ff bbc3 	b.w	34183ed4 <HAL_RCCEx_PeriphCLKConfig+0x898>
3418474e:	2640      	movs	r6, #64	@ 0x40
34184750:	4910      	ldr	r1, [pc, #64]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184752:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34184756:	f7ff bb4c 	b.w	34183df2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
3418475a:	2540      	movs	r5, #64	@ 0x40
3418475c:	490d      	ldr	r1, [pc, #52]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418475e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184762:	e438      	b.n	34183fd6 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184764:	2640      	movs	r6, #64	@ 0x40
34184766:	490b      	ldr	r1, [pc, #44]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184768:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418476c:	f7ff bb12 	b.w	34183d94 <HAL_RCCEx_PeriphCLKConfig+0x758>
34184770:	2540      	movs	r5, #64	@ 0x40
34184772:	4908      	ldr	r1, [pc, #32]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184774:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184778:	f7ff bbe7 	b.w	34183f4a <HAL_RCCEx_PeriphCLKConfig+0x90e>
3418477c:	2640      	movs	r6, #64	@ 0x40
3418477e:	4d05      	ldr	r5, [pc, #20]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34184780:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34184784:	f7ff bb62 	b.w	34183e4c <HAL_RCCEx_PeriphCLKConfig+0x810>
34184788:	2540      	movs	r5, #64	@ 0x40
3418478a:	4902      	ldr	r1, [pc, #8]	@ (34184794 <HAL_RCCEx_PeriphCLKConfig+0x1158>)
3418478c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184790:	e498      	b.n	341840c4 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184792:	bf00      	nop
34184794:	56028000 	.word	0x56028000
34184798:	56028144 	.word	0x56028144
3418479c:	03021414 	.word	0x03021414
341847a0:	03011414 	.word	0x03011414
341847a4:	56024800 	.word	0x56024800
341847a8:	2540      	movs	r5, #64	@ 0x40
341847aa:	49cf      	ldr	r1, [pc, #828]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847ac:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847b0:	e4ab      	b.n	3418410a <HAL_RCCEx_PeriphCLKConfig+0xace>
341847b2:	2540      	movs	r5, #64	@ 0x40
341847b4:	49cc      	ldr	r1, [pc, #816]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847b6:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847ba:	e532      	b.n	34184222 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341847bc:	2540      	movs	r5, #64	@ 0x40
341847be:	49ca      	ldr	r1, [pc, #808]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847c0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847c4:	e4e7      	b.n	34184196 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
341847c6:	2540      	movs	r5, #64	@ 0x40
341847c8:	49c7      	ldr	r1, [pc, #796]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847ca:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847ce:	e56e      	b.n	341842ae <HAL_RCCEx_PeriphCLKConfig+0xc72>
341847d0:	2540      	movs	r5, #64	@ 0x40
341847d2:	49c5      	ldr	r1, [pc, #788]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847d4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847d8:	e4ba      	b.n	34184150 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341847da:	2540      	movs	r5, #64	@ 0x40
341847dc:	49c2      	ldr	r1, [pc, #776]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847de:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847e2:	e541      	b.n	34184268 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
341847e4:	2540      	movs	r5, #64	@ 0x40
341847e6:	49c0      	ldr	r1, [pc, #768]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847e8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847ec:	e4f6      	b.n	341841dc <HAL_RCCEx_PeriphCLKConfig+0xba0>
341847ee:	2540      	movs	r5, #64	@ 0x40
341847f0:	49bd      	ldr	r1, [pc, #756]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847f2:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
341847f6:	e57d      	b.n	341842f4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
341847f8:	2540      	movs	r5, #64	@ 0x40
341847fa:	49bb      	ldr	r1, [pc, #748]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341847fc:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34184800:	e59b      	b.n	3418433a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34184802:	2540      	movs	r5, #64	@ 0x40
34184804:	49b8      	ldr	r1, [pc, #736]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184806:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418480a:	e5b9      	b.n	34184380 <HAL_RCCEx_PeriphCLKConfig+0xd44>
3418480c:	4db6      	ldr	r5, [pc, #728]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418480e:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
34184812:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34184816:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
3418481a:	4308      	orrs	r0, r1
3418481c:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
34184820:	f7fe bf28 	b.w	34183674 <HAL_RCCEx_PeriphCLKConfig+0x38>
34184824:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184828:	4daf      	ldr	r5, [pc, #700]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418482a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418482c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184830:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184832:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184836:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418483a:	3e01      	subs	r6, #1
3418483c:	4301      	orrs	r1, r0
3418483e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184842:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184846:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418484a:	e481      	b.n	34184150 <HAL_RCCEx_PeriphCLKConfig+0xb14>
3418484c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184850:	4da5      	ldr	r5, [pc, #660]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184852:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184854:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184858:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418485a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418485e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184862:	3e01      	subs	r6, #1
34184864:	4301      	orrs	r1, r0
34184866:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418486a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418486e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184872:	e4f9      	b.n	34184268 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34184874:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184878:	4e9b      	ldr	r6, [pc, #620]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418487a:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418487c:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184880:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184882:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184886:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418488a:	3f01      	subs	r7, #1
3418488c:	4305      	orrs	r5, r0
3418488e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184892:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184896:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418489a:	f7ff b9fe 	b.w	34183c9a <HAL_RCCEx_PeriphCLKConfig+0x65e>
3418489e:	2740      	movs	r7, #64	@ 0x40
341848a0:	4d91      	ldr	r5, [pc, #580]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848a2:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
341848a4:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
341848a8:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341848aa:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
341848ae:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
341848b2:	3e01      	subs	r6, #1
341848b4:	4303      	orrs	r3, r0
341848b6:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
341848ba:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
341848be:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848c2:	f7ff bb07 	b.w	34183ed4 <HAL_RCCEx_PeriphCLKConfig+0x898>
341848c6:	2780      	movs	r7, #128	@ 0x80
341848c8:	4d87      	ldr	r5, [pc, #540]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848ca:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341848cc:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341848d0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341848d2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848d6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848da:	3e01      	subs	r6, #1
341848dc:	4301      	orrs	r1, r0
341848de:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341848e2:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341848e6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848ea:	f7ff bb51 	b.w	34183f90 <HAL_RCCEx_PeriphCLKConfig+0x954>
341848ee:	f44f 7780 	mov.w	r7, #256	@ 0x100
341848f2:	4d7d      	ldr	r5, [pc, #500]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341848f4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341848f6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341848fa:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341848fc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184900:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184904:	3e01      	subs	r6, #1
34184906:	4301      	orrs	r1, r0
34184908:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418490c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184910:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184914:	f7ff bb82 	b.w	3418401c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184918:	f04f 0c08 	mov.w	ip, #8
3418491c:	4e72      	ldr	r6, [pc, #456]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418491e:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184920:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184924:	6a20      	ldr	r0, [r4, #32]
34184926:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418492a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418492e:	3f01      	subs	r7, #1
34184930:	4305      	orrs	r5, r0
34184932:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184936:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418493a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418493e:	f7fe bf77 	b.w	34183830 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34184942:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184946:	4e68      	ldr	r6, [pc, #416]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184948:	6d67      	ldr	r7, [r4, #84]	@ 0x54
3418494a:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418494e:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184950:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184954:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184958:	3f01      	subs	r7, #1
3418495a:	4305      	orrs	r5, r0
3418495c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184960:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184964:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184968:	f7ff b917 	b.w	34183b9a <HAL_RCCEx_PeriphCLKConfig+0x55e>
3418496c:	f04f 0c04 	mov.w	ip, #4
34184970:	4e5d      	ldr	r6, [pc, #372]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184972:	69e7      	ldr	r7, [r4, #28]
34184974:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184978:	69a0      	ldr	r0, [r4, #24]
3418497a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418497e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184982:	3f01      	subs	r7, #1
34184984:	4305      	orrs	r5, r0
34184986:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418498a:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
3418498e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184992:	f7fe beb4 	b.w	341836fe <HAL_RCCEx_PeriphCLKConfig+0xc2>
34184996:	f04f 0c04 	mov.w	ip, #4
3418499a:	4e53      	ldr	r6, [pc, #332]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418499c:	69e7      	ldr	r7, [r4, #28]
3418499e:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
341849a2:	69a0      	ldr	r0, [r4, #24]
341849a4:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849a8:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849ac:	3f01      	subs	r7, #1
341849ae:	4305      	orrs	r5, r0
341849b0:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341849b4:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341849b8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849bc:	f7fe bec0 	b.w	34183740 <HAL_RCCEx_PeriphCLKConfig+0x104>
341849c0:	f44f 7780 	mov.w	r7, #256	@ 0x100
341849c4:	4d48      	ldr	r5, [pc, #288]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341849c6:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341849c8:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341849cc:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341849ce:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849d2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849d6:	3e01      	subs	r6, #1
341849d8:	4301      	orrs	r1, r0
341849da:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341849de:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341849e2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341849e6:	e4a8      	b.n	3418433a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
341849e8:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341849ec:	4e3e      	ldr	r6, [pc, #248]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341849ee:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341849f0:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341849f4:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341849f6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341849fa:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341849fe:	3f01      	subs	r7, #1
34184a00:	4305      	orrs	r5, r0
34184a02:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a06:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184a0a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a0e:	f7ff b8a3 	b.w	34183b58 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184a12:	f04f 0c08 	mov.w	ip, #8
34184a16:	4e34      	ldr	r6, [pc, #208]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184a18:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184a1a:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184a1e:	6a20      	ldr	r0, [r4, #32]
34184a20:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a24:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a28:	3f01      	subs	r7, #1
34184a2a:	4305      	orrs	r5, r0
34184a2c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a30:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184a34:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a38:	f7fe bed9 	b.w	341837ee <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184a3c:	f04f 0c04 	mov.w	ip, #4
34184a40:	4e29      	ldr	r6, [pc, #164]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184a42:	69e7      	ldr	r7, [r4, #28]
34184a44:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184a48:	69a0      	ldr	r0, [r4, #24]
34184a4a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a4e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a52:	3f01      	subs	r7, #1
34184a54:	4305      	orrs	r5, r0
34184a56:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a5a:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184a5e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a62:	f7fe be8e 	b.w	34183782 <HAL_RCCEx_PeriphCLKConfig+0x146>
34184a66:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
34184a6a:	4e1f      	ldr	r6, [pc, #124]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184a6c:	6e67      	ldr	r7, [r4, #100]	@ 0x64
34184a6e:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
34184a72:	6e20      	ldr	r0, [r4, #96]	@ 0x60
34184a74:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a78:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a7c:	3f01      	subs	r7, #1
34184a7e:	4301      	orrs	r1, r0
34184a80:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184a84:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
34184a88:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a8c:	f7fe bf51 	b.w	34183932 <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34184a90:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
34184a94:	4e14      	ldr	r6, [pc, #80]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184a96:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
34184a9a:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
34184a9e:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
34184aa2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184aa6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184aaa:	3f01      	subs	r7, #1
34184aac:	4301      	orrs	r1, r0
34184aae:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184ab2:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
34184ab6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184aba:	f7fe bf23 	b.w	34183904 <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34184abe:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
34184ac2:	4d09      	ldr	r5, [pc, #36]	@ (34184ae8 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184ac4:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
34184ac6:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
34184aca:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
34184acc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ad0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ad4:	3f01      	subs	r7, #1
34184ad6:	4301      	orrs	r1, r0
34184ad8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184adc:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
34184ae0:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34184ae4:	f7fe bf82 	b.w	341839ec <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34184ae8:	56028000 	.word	0x56028000
34184aec:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184af0:	4edc      	ldr	r6, [pc, #880]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184af2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184af4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184af8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184afa:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184afe:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b02:	3f01      	subs	r7, #1
34184b04:	4305      	orrs	r5, r0
34184b06:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b0a:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184b0e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b12:	f7ff b862 	b.w	34183bda <HAL_RCCEx_PeriphCLKConfig+0x59e>
34184b16:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184b1a:	4ed2      	ldr	r6, [pc, #840]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b1c:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184b1e:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184b22:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184b24:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b28:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b2c:	3f01      	subs	r7, #1
34184b2e:	4305      	orrs	r5, r0
34184b30:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b34:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184b38:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b3c:	f7fe bf88 	b.w	34183a50 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184b40:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184b44:	4ec7      	ldr	r6, [pc, #796]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b46:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184b48:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184b4c:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184b4e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b52:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b56:	3f01      	subs	r7, #1
34184b58:	4305      	orrs	r5, r0
34184b5a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b5e:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184b62:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b66:	f7fe bfb5 	b.w	34183ad4 <HAL_RCCEx_PeriphCLKConfig+0x498>
34184b6a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184b6e:	4ebd      	ldr	r6, [pc, #756]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b70:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184b72:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184b76:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184b78:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b7c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b80:	3f01      	subs	r7, #1
34184b82:	4305      	orrs	r5, r0
34184b84:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b88:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184b8c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b90:	f7ff b863 	b.w	34183c5a <HAL_RCCEx_PeriphCLKConfig+0x61e>
34184b94:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
34184b98:	4eb2      	ldr	r6, [pc, #712]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184b9a:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
34184b9e:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
34184ba2:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34184ba6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184baa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bae:	3f01      	subs	r7, #1
34184bb0:	4301      	orrs	r1, r0
34184bb2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184bb6:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
34184bba:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184bbe:	f7ff b900 	b.w	34183dc2 <HAL_RCCEx_PeriphCLKConfig+0x786>
34184bc2:	2740      	movs	r7, #64	@ 0x40
34184bc4:	4da7      	ldr	r5, [pc, #668]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184bc6:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34184bc8:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
34184bcc:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184bce:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bd2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bd6:	3e01      	subs	r6, #1
34184bd8:	4301      	orrs	r1, r0
34184bda:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184bde:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
34184be2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184be6:	f7ff b955 	b.w	34183e94 <HAL_RCCEx_PeriphCLKConfig+0x858>
34184bea:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184bee:	4e9d      	ldr	r6, [pc, #628]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184bf0:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184bf2:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184bf6:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184bf8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184bfc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c00:	3f01      	subs	r7, #1
34184c02:	4305      	orrs	r5, r0
34184c04:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c08:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184c0c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c10:	f7fe bf81 	b.w	34183b16 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34184c14:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184c18:	4e92      	ldr	r6, [pc, #584]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c1a:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184c1c:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184c20:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184c22:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c26:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c2a:	3f01      	subs	r7, #1
34184c2c:	4301      	orrs	r1, r0
34184c2e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184c32:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184c36:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c3a:	f7fe be34 	b.w	341838a6 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184c3e:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184c42:	4e88      	ldr	r6, [pc, #544]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c44:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184c46:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184c4a:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184c4c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c50:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c54:	3f01      	subs	r7, #1
34184c56:	4305      	orrs	r5, r0
34184c58:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c5c:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184c60:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c64:	f7fe bfd9 	b.w	34183c1a <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184c68:	f04f 0c04 	mov.w	ip, #4
34184c6c:	4e7d      	ldr	r6, [pc, #500]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c6e:	69e7      	ldr	r7, [r4, #28]
34184c70:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
34184c74:	69a0      	ldr	r0, [r4, #24]
34184c76:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c7a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c7e:	3f01      	subs	r7, #1
34184c80:	4301      	orrs	r1, r0
34184c82:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184c86:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
34184c8a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c8e:	f7fe bd96 	b.w	341837be <HAL_RCCEx_PeriphCLKConfig+0x182>
34184c92:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34184c96:	4e73      	ldr	r6, [pc, #460]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184c98:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34184c9c:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
34184ca0:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34184ca4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ca8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cac:	3f01      	subs	r7, #1
34184cae:	4301      	orrs	r1, r0
34184cb0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184cb4:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
34184cb8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184cbc:	f7fe beb0 	b.w	34183a20 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34184cc0:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184cc4:	4e67      	ldr	r6, [pc, #412]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184cc6:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184cc8:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184ccc:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184cce:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184cd2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cd6:	3f01      	subs	r7, #1
34184cd8:	4301      	orrs	r1, r0
34184cda:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184cde:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184ce2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ce6:	f7fe bdc1 	b.w	3418386c <HAL_RCCEx_PeriphCLKConfig+0x230>
34184cea:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184cee:	4e5d      	ldr	r6, [pc, #372]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184cf0:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184cf2:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184cf6:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184cf8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184cfc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184d00:	3f01      	subs	r7, #1
34184d02:	4305      	orrs	r5, r0
34184d04:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184d08:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184d0c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184d10:	f7fe bebf 	b.w	34183a92 <HAL_RCCEx_PeriphCLKConfig+0x456>
34184d14:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184d18:	4d52      	ldr	r5, [pc, #328]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d1a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184d1c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184d20:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184d22:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d26:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d2a:	3e01      	subs	r6, #1
34184d2c:	4301      	orrs	r1, r0
34184d2e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d32:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184d36:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d3a:	f7ff badb 	b.w	341842f4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184d3e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184d42:	4d48      	ldr	r5, [pc, #288]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d44:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184d46:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184d4a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184d4c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d50:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d54:	3e01      	subs	r6, #1
34184d56:	4301      	orrs	r1, r0
34184d58:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d5c:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184d60:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d64:	f7ff ba3a 	b.w	341841dc <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184d68:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184d6c:	4d3d      	ldr	r5, [pc, #244]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d6e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184d70:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184d74:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184d76:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184d7a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184d7e:	3e01      	subs	r6, #1
34184d80:	4301      	orrs	r1, r0
34184d82:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184d86:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184d8a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184d8e:	f7ff baf7 	b.w	34184380 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184d92:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184d96:	4d33      	ldr	r5, [pc, #204]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184d98:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184d9a:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184d9e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184da0:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184da4:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184da8:	3e01      	subs	r6, #1
34184daa:	4301      	orrs	r1, r0
34184dac:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184db0:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184db4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184db8:	f7ff bb4e 	b.w	34184458 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
34184dbc:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
34184dc0:	4d28      	ldr	r5, [pc, #160]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184dc2:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184dc4:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184dc8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184dca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184dce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184dd2:	3e01      	subs	r6, #1
34184dd4:	4301      	orrs	r1, r0
34184dd6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184dda:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34184dde:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184de2:	f7ff bb67 	b.w	341844b4 <HAL_RCCEx_PeriphCLKConfig+0xe78>
34184de6:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184dea:	4d1e      	ldr	r5, [pc, #120]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184dec:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184dee:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184df2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184df4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184df8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184dfc:	3e01      	subs	r6, #1
34184dfe:	4301      	orrs	r1, r0
34184e00:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184e04:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184e08:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184e0c:	f7ff b8e3 	b.w	34183fd6 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184e10:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184e14:	4e13      	ldr	r6, [pc, #76]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184e16:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184e18:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184e1c:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184e1e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e22:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e26:	3f01      	subs	r7, #1
34184e28:	4301      	orrs	r1, r0
34184e2a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184e2e:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
34184e32:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184e36:	f7fe bfdc 	b.w	34183df2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184e3a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184e3e:	4e09      	ldr	r6, [pc, #36]	@ (34184e64 <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184e40:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184e42:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184e46:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184e48:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184e4c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184e50:	3f01      	subs	r7, #1
34184e52:	4305      	orrs	r5, r0
34184e54:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184e58:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184e5c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184e60:	f7fe bf77 	b.w	34183d52 <HAL_RCCEx_PeriphCLKConfig+0x716>
34184e64:	56028000 	.word	0x56028000
34184e68:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184e6c:	4eda      	ldr	r6, [pc, #872]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e6e:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34184e72:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
34184e76:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34184e7a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184e7e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184e82:	3f01      	subs	r7, #1
34184e84:	4301      	orrs	r1, r0
34184e86:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184e8a:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
34184e8e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184e92:	f7fe bfc3 	b.w	34183e1c <HAL_RCCEx_PeriphCLKConfig+0x7e0>
34184e96:	2780      	movs	r7, #128	@ 0x80
34184e98:	4dcf      	ldr	r5, [pc, #828]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184e9a:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184e9c:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184ea0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184ea2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ea6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184eaa:	3e01      	subs	r6, #1
34184eac:	4301      	orrs	r1, r0
34184eae:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184eb2:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184eb6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184eba:	f7ff b823 	b.w	34183f04 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34184ebe:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184ec2:	4dc5      	ldr	r5, [pc, #788]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184ec4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184ec6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184eca:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184ecc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184ed0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184ed4:	3e01      	subs	r6, #1
34184ed6:	4301      	orrs	r1, r0
34184ed8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184edc:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184ee0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184ee4:	f7ff b9e3 	b.w	341842ae <HAL_RCCEx_PeriphCLKConfig+0xc72>
34184ee8:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184eec:	4dba      	ldr	r5, [pc, #744]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184eee:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184ef0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184ef4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184ef6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184efa:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184efe:	3e01      	subs	r6, #1
34184f00:	4301      	orrs	r1, r0
34184f02:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f06:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184f0a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f0e:	f7ff b942 	b.w	34184196 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184f12:	f44f 7c80 	mov.w	ip, #256	@ 0x100
34184f16:	4eb0      	ldr	r6, [pc, #704]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f18:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
34184f1a:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
34184f1e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184f20:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f24:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f28:	3f01      	subs	r7, #1
34184f2a:	4301      	orrs	r1, r0
34184f2c:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184f30:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
34184f34:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184f38:	f7fe bf2c 	b.w	34183d94 <HAL_RCCEx_PeriphCLKConfig+0x758>
34184f3c:	2780      	movs	r7, #128	@ 0x80
34184f3e:	4da6      	ldr	r5, [pc, #664]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f40:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184f42:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184f46:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184f48:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f4c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f50:	3e01      	subs	r6, #1
34184f52:	4301      	orrs	r1, r0
34184f54:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f58:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184f5c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f60:	f7fe bff3 	b.w	34183f4a <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184f64:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184f68:	4d9b      	ldr	r5, [pc, #620]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f6a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184f6c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184f70:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184f72:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184f76:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184f7a:	3e01      	subs	r6, #1
34184f7c:	4301      	orrs	r1, r0
34184f7e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184f82:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184f86:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184f8a:	f7ff b8be 	b.w	3418410a <HAL_RCCEx_PeriphCLKConfig+0xace>
34184f8e:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184f92:	4d91      	ldr	r5, [pc, #580]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184f94:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184f96:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184f9a:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184f9c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fa0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184fa4:	3e01      	subs	r6, #1
34184fa6:	4301      	orrs	r1, r0
34184fa8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fac:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184fb0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fb4:	f7ff b935 	b.w	34184222 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34184fb8:	2780      	movs	r7, #128	@ 0x80
34184fba:	4d87      	ldr	r5, [pc, #540]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184fbc:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184fbe:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184fc2:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184fc4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184fc8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184fcc:	3e01      	subs	r6, #1
34184fce:	4301      	orrs	r1, r0
34184fd0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184fd4:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184fd8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184fdc:	f7ff b872 	b.w	341840c4 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34184fe0:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184fe4:	4e7c      	ldr	r6, [pc, #496]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184fe6:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184fe8:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
34184fec:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184fee:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184ff2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184ff6:	3f01      	subs	r7, #1
34184ff8:	4305      	orrs	r5, r0
34184ffa:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184ffe:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
34185002:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185006:	f7fe bf21 	b.w	34183e4c <HAL_RCCEx_PeriphCLKConfig+0x810>
3418500a:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418500e:	4d72      	ldr	r5, [pc, #456]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185010:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34185012:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34185016:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34185018:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418501c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185020:	3e01      	subs	r6, #1
34185022:	4301      	orrs	r1, r0
34185024:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185028:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418502c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185030:	f7ff b848 	b.w	341840c4 <HAL_RCCEx_PeriphCLKConfig+0xa88>
34185034:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185038:	4d67      	ldr	r5, [pc, #412]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418503a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418503c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185040:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185042:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185046:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418504a:	3e01      	subs	r6, #1
3418504c:	4301      	orrs	r1, r0
3418504e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185052:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185056:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418505a:	f7ff b856 	b.w	3418410a <HAL_RCCEx_PeriphCLKConfig+0xace>
3418505e:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185062:	4d5d      	ldr	r5, [pc, #372]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185064:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185066:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418506a:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418506c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185070:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185074:	3e01      	subs	r6, #1
34185076:	4301      	orrs	r1, r0
34185078:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418507c:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185080:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185084:	f7ff b887 	b.w	34184196 <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34185088:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418508c:	4d52      	ldr	r5, [pc, #328]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418508e:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185090:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185094:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185096:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418509a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418509e:	3e01      	subs	r6, #1
341850a0:	4301      	orrs	r1, r0
341850a2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341850a6:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341850aa:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341850ae:	f7ff b8b8 	b.w	34184222 <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341850b2:	2780      	movs	r7, #128	@ 0x80
341850b4:	4d48      	ldr	r5, [pc, #288]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341850b6:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341850b8:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341850bc:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341850be:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341850c2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341850c6:	3e01      	subs	r6, #1
341850c8:	4301      	orrs	r1, r0
341850ca:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341850ce:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341850d2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341850d6:	f7fe bedd 	b.w	34183e94 <HAL_RCCEx_PeriphCLKConfig+0x858>
341850da:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341850de:	4e3e      	ldr	r6, [pc, #248]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341850e0:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341850e2:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341850e6:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341850e8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341850ec:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341850f0:	3f01      	subs	r7, #1
341850f2:	4305      	orrs	r5, r0
341850f4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341850f8:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341850fc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185100:	f7fe bd09 	b.w	34183b16 <HAL_RCCEx_PeriphCLKConfig+0x4da>
34185104:	f04f 0c08 	mov.w	ip, #8
34185108:	4e33      	ldr	r6, [pc, #204]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418510a:	6a67      	ldr	r7, [r4, #36]	@ 0x24
3418510c:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
34185110:	6a20      	ldr	r0, [r4, #32]
34185112:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185116:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418511a:	3f01      	subs	r7, #1
3418511c:	4301      	orrs	r1, r0
3418511e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34185122:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
34185126:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418512a:	f7fe bb48 	b.w	341837be <HAL_RCCEx_PeriphCLKConfig+0x182>
3418512e:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34185132:	4e29      	ldr	r6, [pc, #164]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185134:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34185136:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
3418513a:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418513c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185140:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185144:	3f01      	subs	r7, #1
34185146:	4301      	orrs	r1, r0
34185148:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418514c:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34185150:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185154:	f7fe bba7 	b.w	341838a6 <HAL_RCCEx_PeriphCLKConfig+0x26a>
34185158:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418515c:	4d1e      	ldr	r5, [pc, #120]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418515e:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185160:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185164:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185166:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418516a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418516e:	3e01      	subs	r6, #1
34185170:	4301      	orrs	r1, r0
34185172:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185176:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418517a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418517e:	f7ff b8b9 	b.w	341842f4 <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34185182:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185186:	4d14      	ldr	r5, [pc, #80]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34185188:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418518a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418518e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185190:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185194:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185198:	3e01      	subs	r6, #1
3418519a:	4301      	orrs	r1, r0
3418519c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341851a0:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341851a4:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341851a8:	f7ff b8c7 	b.w	3418433a <HAL_RCCEx_PeriphCLKConfig+0xcfe>
341851ac:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341851b0:	4e09      	ldr	r6, [pc, #36]	@ (341851d8 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341851b2:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341851b4:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341851b8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341851ba:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341851be:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341851c2:	3f01      	subs	r7, #1
341851c4:	4301      	orrs	r1, r0
341851c6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341851ca:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341851ce:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341851d2:	f7fe bb4b 	b.w	3418386c <HAL_RCCEx_PeriphCLKConfig+0x230>
341851d6:	bf00      	nop
341851d8:	56028000 	.word	0x56028000
341851dc:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341851e0:	4eda      	ldr	r6, [pc, #872]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341851e2:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341851e4:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341851e8:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341851ea:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341851ee:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341851f2:	3f01      	subs	r7, #1
341851f4:	4305      	orrs	r5, r0
341851f6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341851fa:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341851fe:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185202:	f7fe bc46 	b.w	34183a92 <HAL_RCCEx_PeriphCLKConfig+0x456>
34185206:	f04f 0c80 	mov.w	ip, #128	@ 0x80
3418520a:	4ed0      	ldr	r6, [pc, #832]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418520c:	6c67      	ldr	r7, [r4, #68]	@ 0x44
3418520e:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
34185212:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34185214:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185218:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418521c:	3f01      	subs	r7, #1
3418521e:	4305      	orrs	r5, r0
34185220:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185224:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
34185228:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418522c:	f7fe be0e 	b.w	34183e4c <HAL_RCCEx_PeriphCLKConfig+0x810>
34185230:	f44f 7780 	mov.w	r7, #256	@ 0x100
34185234:	4dc5      	ldr	r5, [pc, #788]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185236:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34185238:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418523c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418523e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185242:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185246:	3e01      	subs	r6, #1
34185248:	4301      	orrs	r1, r0
3418524a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418524e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34185252:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185256:	f7fe be78 	b.w	34183f4a <HAL_RCCEx_PeriphCLKConfig+0x90e>
3418525a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418525e:	4dbb      	ldr	r5, [pc, #748]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185260:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185262:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185266:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185268:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418526c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185270:	3e01      	subs	r6, #1
34185272:	4301      	orrs	r1, r0
34185274:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185278:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418527c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185280:	f7ff b815 	b.w	341842ae <HAL_RCCEx_PeriphCLKConfig+0xc72>
34185284:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185288:	4db0      	ldr	r5, [pc, #704]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418528a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418528c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185290:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185292:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185296:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418529a:	3e01      	subs	r6, #1
3418529c:	4301      	orrs	r1, r0
3418529e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341852a2:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341852a6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341852aa:	f7fe bf51 	b.w	34184150 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341852ae:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
341852b2:	4ea6      	ldr	r6, [pc, #664]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341852b4:	6f67      	ldr	r7, [r4, #116]	@ 0x74
341852b6:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
341852ba:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341852bc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341852c0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341852c4:	3f01      	subs	r7, #1
341852c6:	4301      	orrs	r1, r0
341852c8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341852cc:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
341852d0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341852d4:	f7fe bd5e 	b.w	34183d94 <HAL_RCCEx_PeriphCLKConfig+0x758>
341852d8:	f44f 7780 	mov.w	r7, #256	@ 0x100
341852dc:	4d9b      	ldr	r5, [pc, #620]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341852de:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341852e0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341852e4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341852e6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341852ea:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341852ee:	3e01      	subs	r6, #1
341852f0:	4301      	orrs	r1, r0
341852f2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341852f6:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341852fa:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341852fe:	f7fe be01 	b.w	34183f04 <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34185302:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185306:	4d91      	ldr	r5, [pc, #580]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185308:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418530a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418530e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185310:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34185314:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185318:	3e01      	subs	r6, #1
3418531a:	4301      	orrs	r1, r0
3418531c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185320:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34185324:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185328:	f7ff b82a 	b.w	34184380 <HAL_RCCEx_PeriphCLKConfig+0xd44>
3418532c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34185330:	4d86      	ldr	r5, [pc, #536]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185332:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185334:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185338:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418533a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418533e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185342:	3e01      	subs	r6, #1
34185344:	4301      	orrs	r1, r0
34185346:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418534a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418534e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34185352:	f7fe be40 	b.w	34183fd6 <HAL_RCCEx_PeriphCLKConfig+0x99a>
34185356:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418535a:	4e7c      	ldr	r6, [pc, #496]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418535c:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418535e:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34185362:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185364:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185368:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418536c:	3f01      	subs	r7, #1
3418536e:	4305      	orrs	r5, r0
34185370:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185374:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34185378:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418537c:	f7fe bb68 	b.w	34183a50 <HAL_RCCEx_PeriphCLKConfig+0x414>
34185380:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34185384:	4e71      	ldr	r6, [pc, #452]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185386:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185388:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418538c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418538e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185392:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185396:	3f01      	subs	r7, #1
34185398:	4305      	orrs	r5, r0
3418539a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418539e:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341853a2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341853a6:	f7fe bb95 	b.w	34183ad4 <HAL_RCCEx_PeriphCLKConfig+0x498>
341853aa:	f04f 0c10 	mov.w	ip, #16
341853ae:	4e67      	ldr	r6, [pc, #412]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341853b0:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
341853b2:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
341853b6:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
341853b8:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341853bc:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341853c0:	3f01      	subs	r7, #1
341853c2:	4305      	orrs	r5, r0
341853c4:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341853c8:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
341853cc:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341853d0:	f7fe ba0d 	b.w	341837ee <HAL_RCCEx_PeriphCLKConfig+0x1b2>
341853d4:	f04f 0c08 	mov.w	ip, #8
341853d8:	4e5c      	ldr	r6, [pc, #368]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341853da:	6a67      	ldr	r7, [r4, #36]	@ 0x24
341853dc:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
341853e0:	6a20      	ldr	r0, [r4, #32]
341853e2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341853e6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341853ea:	3f01      	subs	r7, #1
341853ec:	4305      	orrs	r5, r0
341853ee:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341853f2:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
341853f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341853fa:	f7fe b9c2 	b.w	34183782 <HAL_RCCEx_PeriphCLKConfig+0x146>
341853fe:	f04f 0c08 	mov.w	ip, #8
34185402:	4e52      	ldr	r6, [pc, #328]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185404:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185406:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418540a:	6a20      	ldr	r0, [r4, #32]
3418540c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185410:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185414:	3f01      	subs	r7, #1
34185416:	4305      	orrs	r5, r0
34185418:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418541c:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34185420:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185424:	f7fe b96b 	b.w	341836fe <HAL_RCCEx_PeriphCLKConfig+0xc2>
34185428:	f04f 0c08 	mov.w	ip, #8
3418542c:	4e47      	ldr	r6, [pc, #284]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418542e:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34185430:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34185434:	6a20      	ldr	r0, [r4, #32]
34185436:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418543a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418543e:	3f01      	subs	r7, #1
34185440:	4305      	orrs	r5, r0
34185442:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185446:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418544a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418544e:	f7fe b977 	b.w	34183740 <HAL_RCCEx_PeriphCLKConfig+0x104>
34185452:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34185456:	4e3d      	ldr	r6, [pc, #244]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185458:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418545a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418545e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34185460:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185464:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185468:	3f01      	subs	r7, #1
3418546a:	4305      	orrs	r5, r0
3418546c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185470:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34185474:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185478:	f7fe bb6e 	b.w	34183b58 <HAL_RCCEx_PeriphCLKConfig+0x51c>
3418547c:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34185480:	4e32      	ldr	r6, [pc, #200]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185482:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34185484:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34185488:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418548a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418548e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185492:	3f01      	subs	r7, #1
34185494:	4301      	orrs	r1, r0
34185496:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418549a:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
3418549e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341854a2:	f7fe bca6 	b.w	34183df2 <HAL_RCCEx_PeriphCLKConfig+0x7b6>
341854a6:	2780      	movs	r7, #128	@ 0x80
341854a8:	4d28      	ldr	r5, [pc, #160]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341854aa:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341854ac:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
341854b0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341854b2:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
341854b6:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
341854ba:	3e01      	subs	r6, #1
341854bc:	4303      	orrs	r3, r0
341854be:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
341854c2:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
341854c6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341854ca:	f7fe bd03 	b.w	34183ed4 <HAL_RCCEx_PeriphCLKConfig+0x898>
341854ce:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341854d2:	4d1e      	ldr	r5, [pc, #120]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341854d4:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341854d6:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341854da:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341854dc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341854e0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341854e4:	3e01      	subs	r6, #1
341854e6:	4301      	orrs	r1, r0
341854e8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341854ec:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341854f0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341854f4:	f7fe be72 	b.w	341841dc <HAL_RCCEx_PeriphCLKConfig+0xba0>
341854f8:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341854fc:	4d13      	ldr	r5, [pc, #76]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341854fe:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34185500:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34185504:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34185506:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418550a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418550e:	3e01      	subs	r6, #1
34185510:	4301      	orrs	r1, r0
34185512:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185516:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418551a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418551e:	f7fe bea3 	b.w	34184268 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34185522:	f04f 0c10 	mov.w	ip, #16
34185526:	4e09      	ldr	r6, [pc, #36]	@ (3418554c <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34185528:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
3418552a:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
3418552e:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34185530:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185534:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185538:	3f01      	subs	r7, #1
3418553a:	4305      	orrs	r5, r0
3418553c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34185540:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34185544:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185548:	f7fe b972 	b.w	34183830 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
3418554c:	56028000 	.word	0x56028000
34185550:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34185554:	4e2b      	ldr	r6, [pc, #172]	@ (34185604 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34185556:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34185558:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418555c:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
3418555e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34185562:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34185566:	3f01      	subs	r7, #1
34185568:	4305      	orrs	r5, r0
3418556a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418556e:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34185572:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34185576:	f7fe bb10 	b.w	34183b9a <HAL_RCCEx_PeriphCLKConfig+0x55e>
3418557a:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418557e:	4d21      	ldr	r5, [pc, #132]	@ (34185604 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34185580:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34185582:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34185586:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34185588:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418558c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34185590:	3e01      	subs	r6, #1
34185592:	4301      	orrs	r1, r0
34185594:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34185598:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418559c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341855a0:	f7fe bcf6 	b.w	34183f90 <HAL_RCCEx_PeriphCLKConfig+0x954>
341855a4:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341855a8:	4d16      	ldr	r5, [pc, #88]	@ (34185604 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341855aa:	6f66      	ldr	r6, [r4, #116]	@ 0x74
341855ac:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
341855b0:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341855b2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341855b6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341855ba:	3e01      	subs	r6, #1
341855bc:	4301      	orrs	r1, r0
341855be:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341855c2:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341855c6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341855ca:	f7fe bd27 	b.w	3418401c <HAL_RCCEx_PeriphCLKConfig+0x9e0>
341855ce:	f7fc fd31 	bl	34182034 <HAL_GetTick>
341855d2:	4605      	mov	r5, r0
341855d4:	4e0b      	ldr	r6, [pc, #44]	@ (34185604 <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
341855d6:	6873      	ldr	r3, [r6, #4]
341855d8:	0798      	lsls	r0, r3, #30
341855da:	d505      	bpl.n	341855e8 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
341855dc:	e9d4 3200 	ldrd	r3, r2, [r4]
341855e0:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
341855e4:	f7fe b840 	b.w	34183668 <HAL_RCCEx_PeriphCLKConfig+0x2c>
341855e8:	f7fc fd24 	bl	34182034 <HAL_GetTick>
341855ec:	f241 3388 	movw	r3, #5000	@ 0x1388
341855f0:	1b40      	subs	r0, r0, r5
341855f2:	4298      	cmp	r0, r3
341855f4:	d9ef      	bls.n	341855d6 <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
341855f6:	f04f 0801 	mov.w	r8, #1
341855fa:	e9d4 3200 	ldrd	r3, r2, [r4]
341855fe:	f7fe b843 	b.w	34183688 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34185602:	bf00      	nop
34185604:	56028000 	.word	0x56028000

34185608 <HAL_RCCEx_GetPLL1CLKFreq>:
34185608:	4a55      	ldr	r2, [pc, #340]	@ (34185760 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
3418560a:	6853      	ldr	r3, [r2, #4]
3418560c:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
34185610:	d019      	beq.n	34185646 <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
34185612:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
34185616:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418561a:	d02d      	beq.n	34185678 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
3418561c:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34185620:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185624:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185628:	d02d      	beq.n	34185686 <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
3418562a:	d837      	bhi.n	3418569c <HAL_RCCEx_GetPLL1CLKFreq+0x94>
3418562c:	2b00      	cmp	r3, #0
3418562e:	f000 8085 	beq.w	3418573c <HAL_RCCEx_GetPLL1CLKFreq+0x134>
34185632:	6850      	ldr	r0, [r2, #4]
34185634:	f010 0004 	ands.w	r0, r0, #4
34185638:	d024      	beq.n	34185684 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
3418563a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418563c:	059a      	lsls	r2, r3, #22
3418563e:	f140 808c 	bpl.w	3418575a <HAL_RCCEx_GetPLL1CLKFreq+0x152>
34185642:	4948      	ldr	r1, [pc, #288]	@ (34185764 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34185644:	e02e      	b.n	341856a4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34185646:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
3418564a:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
3418564e:	d012      	beq.n	34185676 <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
34185650:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
34185654:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185658:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418565c:	d00d      	beq.n	3418567a <HAL_RCCEx_GetPLL1CLKFreq+0x72>
3418565e:	d818      	bhi.n	34185692 <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
34185660:	2900      	cmp	r1, #0
34185662:	d061      	beq.n	34185728 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
34185664:	6850      	ldr	r0, [r2, #4]
34185666:	f010 0004 	ands.w	r0, r0, #4
3418566a:	d00b      	beq.n	34185684 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
3418566c:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418566e:	059b      	lsls	r3, r3, #22
34185670:	d471      	bmi.n	34185756 <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
34185672:	483d      	ldr	r0, [pc, #244]	@ (34185768 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34185674:	4770      	bx	lr
34185676:	4770      	bx	lr
34185678:	4770      	bx	lr
3418567a:	6850      	ldr	r0, [r2, #4]
3418567c:	f010 0010 	ands.w	r0, r0, #16
34185680:	d068      	beq.n	34185754 <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
34185682:	483a      	ldr	r0, [pc, #232]	@ (3418576c <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34185684:	4770      	bx	lr
34185686:	6850      	ldr	r0, [r2, #4]
34185688:	f010 0010 	ands.w	r0, r0, #16
3418568c:	d0fa      	beq.n	34185684 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
3418568e:	4937      	ldr	r1, [pc, #220]	@ (3418576c <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34185690:	e008      	b.n	341856a4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34185692:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34185696:	d15b      	bne.n	34185750 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34185698:	4835      	ldr	r0, [pc, #212]	@ (34185770 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
3418569a:	4770      	bx	lr
3418569c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341856a0:	d156      	bne.n	34185750 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
341856a2:	4933      	ldr	r1, [pc, #204]	@ (34185770 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
341856a4:	4b2e      	ldr	r3, [pc, #184]	@ (34185760 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
341856a6:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
341856aa:	f3c2 5c05 	ubfx	ip, r2, #20, #6
341856ae:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
341856b2:	4660      	mov	r0, ip
341856b4:	d0e6      	beq.n	34185684 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
341856b6:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
341856ba:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
341856be:	f3c2 220b 	ubfx	r2, r2, #8, #12
341856c2:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341856c6:	ee07 0a10 	vmov	s14, r0
341856ca:	ee07 2a90 	vmov	s15, r2
341856ce:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341856d2:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185774 <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
341856d6:	ee07 1a10 	vmov	s14, r1
341856da:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341856de:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341856e2:	eee5 7a24 	vfma.f32	s15, s10, s9
341856e6:	ee06 ca90 	vmov	s13, ip
341856ea:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
341856ee:	ee67 7a27 	vmul.f32	s15, s14, s15
341856f2:	f3c2 62c2 	ubfx	r2, r2, #27, #3
341856f6:	ee06 2a10 	vmov	s12, r2
341856fa:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341856fe:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
34185702:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185706:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418570a:	ee87 5aa6 	vdiv.f32	s10, s15, s13
3418570e:	ee06 3a10 	vmov	s12, r3
34185712:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185716:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418571a:	eec7 7a06 	vdiv.f32	s15, s14, s12
3418571e:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185722:	ee17 0a90 	vmov	r0, s15
34185726:	4770      	bx	lr
34185728:	6850      	ldr	r0, [r2, #4]
3418572a:	f010 0008 	ands.w	r0, r0, #8
3418572e:	d0a9      	beq.n	34185684 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185730:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185732:	4811      	ldr	r0, [pc, #68]	@ (34185778 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34185734:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185738:	40d8      	lsrs	r0, r3
3418573a:	4770      	bx	lr
3418573c:	6850      	ldr	r0, [r2, #4]
3418573e:	f010 0008 	ands.w	r0, r0, #8
34185742:	d09f      	beq.n	34185684 <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34185744:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185746:	490c      	ldr	r1, [pc, #48]	@ (34185778 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34185748:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418574c:	40d9      	lsrs	r1, r3
3418574e:	e7a9      	b.n	341856a4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34185750:	2000      	movs	r0, #0
34185752:	4770      	bx	lr
34185754:	4770      	bx	lr
34185756:	4803      	ldr	r0, [pc, #12]	@ (34185764 <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34185758:	4770      	bx	lr
3418575a:	4903      	ldr	r1, [pc, #12]	@ (34185768 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
3418575c:	e7a2      	b.n	341856a4 <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
3418575e:	bf00      	nop
34185760:	56028000 	.word	0x56028000
34185764:	00f42400 	.word	0x00f42400
34185768:	003d0900 	.word	0x003d0900
3418576c:	02dc6c00 	.word	0x02dc6c00
34185770:	00bb8000 	.word	0x00bb8000
34185774:	33800000 	.word	0x33800000
34185778:	03d09000 	.word	0x03d09000

3418577c <HAL_RCCEx_GetPLL2CLKFreq>:
3418577c:	4a55      	ldr	r2, [pc, #340]	@ (341858d4 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
3418577e:	6853      	ldr	r3, [r2, #4]
34185780:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
34185784:	d019      	beq.n	341857ba <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
34185786:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
3418578a:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418578e:	d02d      	beq.n	341857ec <HAL_RCCEx_GetPLL2CLKFreq+0x70>
34185790:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34185794:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185798:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418579c:	d02d      	beq.n	341857fa <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
3418579e:	d837      	bhi.n	34185810 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
341857a0:	2b00      	cmp	r3, #0
341857a2:	f000 8085 	beq.w	341858b0 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
341857a6:	6850      	ldr	r0, [r2, #4]
341857a8:	f010 0004 	ands.w	r0, r0, #4
341857ac:	d024      	beq.n	341857f8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341857ae:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341857b0:	059a      	lsls	r2, r3, #22
341857b2:	f140 808c 	bpl.w	341858ce <HAL_RCCEx_GetPLL2CLKFreq+0x152>
341857b6:	4948      	ldr	r1, [pc, #288]	@ (341858d8 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
341857b8:	e02e      	b.n	34185818 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
341857ba:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
341857be:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341857c2:	d012      	beq.n	341857ea <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
341857c4:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
341857c8:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341857cc:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341857d0:	d00d      	beq.n	341857ee <HAL_RCCEx_GetPLL2CLKFreq+0x72>
341857d2:	d818      	bhi.n	34185806 <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
341857d4:	2900      	cmp	r1, #0
341857d6:	d061      	beq.n	3418589c <HAL_RCCEx_GetPLL2CLKFreq+0x120>
341857d8:	6850      	ldr	r0, [r2, #4]
341857da:	f010 0004 	ands.w	r0, r0, #4
341857de:	d00b      	beq.n	341857f8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341857e0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341857e2:	059b      	lsls	r3, r3, #22
341857e4:	d471      	bmi.n	341858ca <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
341857e6:	483d      	ldr	r0, [pc, #244]	@ (341858dc <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
341857e8:	4770      	bx	lr
341857ea:	4770      	bx	lr
341857ec:	4770      	bx	lr
341857ee:	6850      	ldr	r0, [r2, #4]
341857f0:	f010 0010 	ands.w	r0, r0, #16
341857f4:	d068      	beq.n	341858c8 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
341857f6:	483a      	ldr	r0, [pc, #232]	@ (341858e0 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
341857f8:	4770      	bx	lr
341857fa:	6850      	ldr	r0, [r2, #4]
341857fc:	f010 0010 	ands.w	r0, r0, #16
34185800:	d0fa      	beq.n	341857f8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34185802:	4937      	ldr	r1, [pc, #220]	@ (341858e0 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34185804:	e008      	b.n	34185818 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34185806:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
3418580a:	d15b      	bne.n	341858c4 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
3418580c:	4835      	ldr	r0, [pc, #212]	@ (341858e4 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
3418580e:	4770      	bx	lr
34185810:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185814:	d156      	bne.n	341858c4 <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34185816:	4933      	ldr	r1, [pc, #204]	@ (341858e4 <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34185818:	4b2e      	ldr	r3, [pc, #184]	@ (341858d4 <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
3418581a:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
3418581e:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185822:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185826:	4660      	mov	r0, ip
34185828:	d0e6      	beq.n	341857f8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
3418582a:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
3418582e:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
34185832:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185836:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
3418583a:	ee07 0a10 	vmov	s14, r0
3418583e:	ee07 2a90 	vmov	s15, r2
34185842:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185846:	eddf 4a28 	vldr	s9, [pc, #160]	@ 341858e8 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
3418584a:	ee07 1a10 	vmov	s14, r1
3418584e:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185852:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185856:	eee5 7a24 	vfma.f32	s15, s10, s9
3418585a:	ee06 ca90 	vmov	s13, ip
3418585e:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
34185862:	ee67 7a27 	vmul.f32	s15, s14, s15
34185866:	f3c2 62c2 	ubfx	r2, r2, #27, #3
3418586a:	ee06 2a10 	vmov	s12, r2
3418586e:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185872:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
34185876:	eef8 5ac6 	vcvt.f32.s32	s11, s12
3418587a:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418587e:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185882:	ee06 3a10 	vmov	s12, r3
34185886:	ee85 7a25 	vdiv.f32	s14, s10, s11
3418588a:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418588e:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185892:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185896:	ee17 0a90 	vmov	r0, s15
3418589a:	4770      	bx	lr
3418589c:	6850      	ldr	r0, [r2, #4]
3418589e:	f010 0008 	ands.w	r0, r0, #8
341858a2:	d0a9      	beq.n	341857f8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341858a4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341858a6:	4811      	ldr	r0, [pc, #68]	@ (341858ec <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
341858a8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341858ac:	40d8      	lsrs	r0, r3
341858ae:	4770      	bx	lr
341858b0:	6850      	ldr	r0, [r2, #4]
341858b2:	f010 0008 	ands.w	r0, r0, #8
341858b6:	d09f      	beq.n	341857f8 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
341858b8:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341858ba:	490c      	ldr	r1, [pc, #48]	@ (341858ec <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
341858bc:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341858c0:	40d9      	lsrs	r1, r3
341858c2:	e7a9      	b.n	34185818 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
341858c4:	2000      	movs	r0, #0
341858c6:	4770      	bx	lr
341858c8:	4770      	bx	lr
341858ca:	4803      	ldr	r0, [pc, #12]	@ (341858d8 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
341858cc:	4770      	bx	lr
341858ce:	4903      	ldr	r1, [pc, #12]	@ (341858dc <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
341858d0:	e7a2      	b.n	34185818 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
341858d2:	bf00      	nop
341858d4:	56028000 	.word	0x56028000
341858d8:	00f42400 	.word	0x00f42400
341858dc:	003d0900 	.word	0x003d0900
341858e0:	02dc6c00 	.word	0x02dc6c00
341858e4:	00bb8000 	.word	0x00bb8000
341858e8:	33800000 	.word	0x33800000
341858ec:	03d09000 	.word	0x03d09000

341858f0 <HAL_RCCEx_GetPLL3CLKFreq>:
341858f0:	4a55      	ldr	r2, [pc, #340]	@ (34185a48 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
341858f2:	6853      	ldr	r3, [r2, #4]
341858f4:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
341858f8:	d019      	beq.n	3418592e <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
341858fa:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
341858fe:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34185902:	d02d      	beq.n	34185960 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
34185904:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34185908:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
3418590c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185910:	d02d      	beq.n	3418596e <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
34185912:	d837      	bhi.n	34185984 <HAL_RCCEx_GetPLL3CLKFreq+0x94>
34185914:	2b00      	cmp	r3, #0
34185916:	f000 8085 	beq.w	34185a24 <HAL_RCCEx_GetPLL3CLKFreq+0x134>
3418591a:	6850      	ldr	r0, [r2, #4]
3418591c:	f010 0004 	ands.w	r0, r0, #4
34185920:	d024      	beq.n	3418596c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185922:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185924:	059a      	lsls	r2, r3, #22
34185926:	f140 808c 	bpl.w	34185a42 <HAL_RCCEx_GetPLL3CLKFreq+0x152>
3418592a:	4948      	ldr	r1, [pc, #288]	@ (34185a4c <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
3418592c:	e02e      	b.n	3418598c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
3418592e:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
34185932:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34185936:	d012      	beq.n	3418595e <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
34185938:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
3418593c:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185940:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185944:	d00d      	beq.n	34185962 <HAL_RCCEx_GetPLL3CLKFreq+0x72>
34185946:	d818      	bhi.n	3418597a <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
34185948:	2900      	cmp	r1, #0
3418594a:	d061      	beq.n	34185a10 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
3418594c:	6850      	ldr	r0, [r2, #4]
3418594e:	f010 0004 	ands.w	r0, r0, #4
34185952:	d00b      	beq.n	3418596c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185954:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185956:	059b      	lsls	r3, r3, #22
34185958:	d471      	bmi.n	34185a3e <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
3418595a:	483d      	ldr	r0, [pc, #244]	@ (34185a50 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
3418595c:	4770      	bx	lr
3418595e:	4770      	bx	lr
34185960:	4770      	bx	lr
34185962:	6850      	ldr	r0, [r2, #4]
34185964:	f010 0010 	ands.w	r0, r0, #16
34185968:	d068      	beq.n	34185a3c <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
3418596a:	483a      	ldr	r0, [pc, #232]	@ (34185a54 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
3418596c:	4770      	bx	lr
3418596e:	6850      	ldr	r0, [r2, #4]
34185970:	f010 0010 	ands.w	r0, r0, #16
34185974:	d0fa      	beq.n	3418596c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185976:	4937      	ldr	r1, [pc, #220]	@ (34185a54 <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34185978:	e008      	b.n	3418598c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
3418597a:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
3418597e:	d15b      	bne.n	34185a38 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34185980:	4835      	ldr	r0, [pc, #212]	@ (34185a58 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
34185982:	4770      	bx	lr
34185984:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185988:	d156      	bne.n	34185a38 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
3418598a:	4933      	ldr	r1, [pc, #204]	@ (34185a58 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
3418598c:	4b2e      	ldr	r3, [pc, #184]	@ (34185a48 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
3418598e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34185992:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185996:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
3418599a:	4660      	mov	r0, ip
3418599c:	d0e6      	beq.n	3418596c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418599e:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
341859a2:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
341859a6:	f3c2 220b 	ubfx	r2, r2, #8, #12
341859aa:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341859ae:	ee07 0a10 	vmov	s14, r0
341859b2:	ee07 2a90 	vmov	s15, r2
341859b6:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341859ba:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185a5c <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
341859be:	ee07 1a10 	vmov	s14, r1
341859c2:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341859c6:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341859ca:	eee5 7a24 	vfma.f32	s15, s10, s9
341859ce:	ee06 ca90 	vmov	s13, ip
341859d2:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
341859d6:	ee67 7a27 	vmul.f32	s15, s14, s15
341859da:	f3c2 62c2 	ubfx	r2, r2, #27, #3
341859de:	ee06 2a10 	vmov	s12, r2
341859e2:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341859e6:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
341859ea:	eef8 5ac6 	vcvt.f32.s32	s11, s12
341859ee:	f3c3 6302 	ubfx	r3, r3, #24, #3
341859f2:	ee87 5aa6 	vdiv.f32	s10, s15, s13
341859f6:	ee06 3a10 	vmov	s12, r3
341859fa:	ee85 7a25 	vdiv.f32	s14, s10, s11
341859fe:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185a02:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185a06:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185a0a:	ee17 0a90 	vmov	r0, s15
34185a0e:	4770      	bx	lr
34185a10:	6850      	ldr	r0, [r2, #4]
34185a12:	f010 0008 	ands.w	r0, r0, #8
34185a16:	d0a9      	beq.n	3418596c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185a18:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185a1a:	4811      	ldr	r0, [pc, #68]	@ (34185a60 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185a1c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185a20:	40d8      	lsrs	r0, r3
34185a22:	4770      	bx	lr
34185a24:	6850      	ldr	r0, [r2, #4]
34185a26:	f010 0008 	ands.w	r0, r0, #8
34185a2a:	d09f      	beq.n	3418596c <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185a2c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185a2e:	490c      	ldr	r1, [pc, #48]	@ (34185a60 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185a30:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185a34:	40d9      	lsrs	r1, r3
34185a36:	e7a9      	b.n	3418598c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185a38:	2000      	movs	r0, #0
34185a3a:	4770      	bx	lr
34185a3c:	4770      	bx	lr
34185a3e:	4803      	ldr	r0, [pc, #12]	@ (34185a4c <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185a40:	4770      	bx	lr
34185a42:	4903      	ldr	r1, [pc, #12]	@ (34185a50 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34185a44:	e7a2      	b.n	3418598c <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185a46:	bf00      	nop
34185a48:	56028000 	.word	0x56028000
34185a4c:	00f42400 	.word	0x00f42400
34185a50:	003d0900 	.word	0x003d0900
34185a54:	02dc6c00 	.word	0x02dc6c00
34185a58:	00bb8000 	.word	0x00bb8000
34185a5c:	33800000 	.word	0x33800000
34185a60:	03d09000 	.word	0x03d09000

34185a64 <HAL_RCCEx_GetPLL4CLKFreq>:
34185a64:	4a55      	ldr	r2, [pc, #340]	@ (34185bbc <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
34185a66:	6853      	ldr	r3, [r2, #4]
34185a68:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34185a6c:	d019      	beq.n	34185aa2 <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
34185a6e:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
34185a72:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34185a76:	d02d      	beq.n	34185ad4 <HAL_RCCEx_GetPLL4CLKFreq+0x70>
34185a78:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34185a7c:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185a80:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185a84:	d02d      	beq.n	34185ae2 <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
34185a86:	d837      	bhi.n	34185af8 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
34185a88:	2b00      	cmp	r3, #0
34185a8a:	f000 8085 	beq.w	34185b98 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
34185a8e:	6850      	ldr	r0, [r2, #4]
34185a90:	f010 0004 	ands.w	r0, r0, #4
34185a94:	d024      	beq.n	34185ae0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185a96:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185a98:	059a      	lsls	r2, r3, #22
34185a9a:	f140 808c 	bpl.w	34185bb6 <HAL_RCCEx_GetPLL4CLKFreq+0x152>
34185a9e:	4948      	ldr	r1, [pc, #288]	@ (34185bc0 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185aa0:	e02e      	b.n	34185b00 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185aa2:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
34185aa6:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34185aaa:	d012      	beq.n	34185ad2 <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
34185aac:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
34185ab0:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185ab4:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34185ab8:	d00d      	beq.n	34185ad6 <HAL_RCCEx_GetPLL4CLKFreq+0x72>
34185aba:	d818      	bhi.n	34185aee <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
34185abc:	2900      	cmp	r1, #0
34185abe:	d061      	beq.n	34185b84 <HAL_RCCEx_GetPLL4CLKFreq+0x120>
34185ac0:	6850      	ldr	r0, [r2, #4]
34185ac2:	f010 0004 	ands.w	r0, r0, #4
34185ac6:	d00b      	beq.n	34185ae0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185ac8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185aca:	059b      	lsls	r3, r3, #22
34185acc:	d471      	bmi.n	34185bb2 <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
34185ace:	483d      	ldr	r0, [pc, #244]	@ (34185bc4 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185ad0:	4770      	bx	lr
34185ad2:	4770      	bx	lr
34185ad4:	4770      	bx	lr
34185ad6:	6850      	ldr	r0, [r2, #4]
34185ad8:	f010 0010 	ands.w	r0, r0, #16
34185adc:	d068      	beq.n	34185bb0 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
34185ade:	483a      	ldr	r0, [pc, #232]	@ (34185bc8 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185ae0:	4770      	bx	lr
34185ae2:	6850      	ldr	r0, [r2, #4]
34185ae4:	f010 0010 	ands.w	r0, r0, #16
34185ae8:	d0fa      	beq.n	34185ae0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185aea:	4937      	ldr	r1, [pc, #220]	@ (34185bc8 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
34185aec:	e008      	b.n	34185b00 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185aee:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34185af2:	d15b      	bne.n	34185bac <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185af4:	4835      	ldr	r0, [pc, #212]	@ (34185bcc <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185af6:	4770      	bx	lr
34185af8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185afc:	d156      	bne.n	34185bac <HAL_RCCEx_GetPLL4CLKFreq+0x148>
34185afe:	4933      	ldr	r1, [pc, #204]	@ (34185bcc <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
34185b00:	4b2e      	ldr	r3, [pc, #184]	@ (34185bbc <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
34185b02:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185b06:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185b0a:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185b0e:	4660      	mov	r0, ip
34185b10:	d0e6      	beq.n	34185ae0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185b12:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34185b16:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
34185b1a:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185b1e:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34185b22:	ee07 0a10 	vmov	s14, r0
34185b26:	ee07 2a90 	vmov	s15, r2
34185b2a:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185b2e:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185bd0 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
34185b32:	ee07 1a10 	vmov	s14, r1
34185b36:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185b3a:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185b3e:	eee5 7a24 	vfma.f32	s15, s10, s9
34185b42:	ee06 ca90 	vmov	s13, ip
34185b46:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
34185b4a:	ee67 7a27 	vmul.f32	s15, s14, s15
34185b4e:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34185b52:	ee06 2a10 	vmov	s12, r2
34185b56:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185b5a:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
34185b5e:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34185b62:	f3c3 6302 	ubfx	r3, r3, #24, #3
34185b66:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185b6a:	ee06 3a10 	vmov	s12, r3
34185b6e:	ee85 7a25 	vdiv.f32	s14, s10, s11
34185b72:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34185b76:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185b7a:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185b7e:	ee17 0a90 	vmov	r0, s15
34185b82:	4770      	bx	lr
34185b84:	6850      	ldr	r0, [r2, #4]
34185b86:	f010 0008 	ands.w	r0, r0, #8
34185b8a:	d0a9      	beq.n	34185ae0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185b8c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185b8e:	4811      	ldr	r0, [pc, #68]	@ (34185bd4 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185b90:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185b94:	40d8      	lsrs	r0, r3
34185b96:	4770      	bx	lr
34185b98:	6850      	ldr	r0, [r2, #4]
34185b9a:	f010 0008 	ands.w	r0, r0, #8
34185b9e:	d09f      	beq.n	34185ae0 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185ba0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185ba2:	490c      	ldr	r1, [pc, #48]	@ (34185bd4 <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185ba4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185ba8:	40d9      	lsrs	r1, r3
34185baa:	e7a9      	b.n	34185b00 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185bac:	2000      	movs	r0, #0
34185bae:	4770      	bx	lr
34185bb0:	4770      	bx	lr
34185bb2:	4803      	ldr	r0, [pc, #12]	@ (34185bc0 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185bb4:	4770      	bx	lr
34185bb6:	4903      	ldr	r1, [pc, #12]	@ (34185bc4 <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
34185bb8:	e7a2      	b.n	34185b00 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
34185bba:	bf00      	nop
34185bbc:	56028000 	.word	0x56028000
34185bc0:	00f42400 	.word	0x00f42400
34185bc4:	003d0900 	.word	0x003d0900
34185bc8:	02dc6c00 	.word	0x02dc6c00
34185bcc:	00bb8000 	.word	0x00bb8000
34185bd0:	33800000 	.word	0x33800000
34185bd4:	03d09000 	.word	0x03d09000

34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>:
34185bd8:	4b43      	ldr	r3, [pc, #268]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185bda:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
34185bde:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185be2:	d00d      	beq.n	34185c00 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
34185be4:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34185be8:	b510      	push	{r4, lr}
34185bea:	f003 0307 	and.w	r3, r3, #7
34185bee:	3b01      	subs	r3, #1
34185bf0:	2b06      	cmp	r3, #6
34185bf2:	d86c      	bhi.n	34185cce <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
34185bf4:	e8df f003 	tbb	[pc, r3]
34185bf8:	291e1710 	.word	0x291e1710
34185bfc:	3f34      	.short	0x3f34
34185bfe:	05          	.byte	0x05
34185bff:	00          	.byte	0x00
34185c00:	4770      	bx	lr
34185c02:	4b39      	ldr	r3, [pc, #228]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c04:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c08:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
34185c0c:	d00a      	beq.n	34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185c0e:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
34185c12:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
34185c16:	e038      	b.n	34185c8a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185c18:	4b33      	ldr	r3, [pc, #204]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c1a:	6858      	ldr	r0, [r3, #4]
34185c1c:	f010 0004 	ands.w	r0, r0, #4
34185c20:	d000      	beq.n	34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185c22:	4832      	ldr	r0, [pc, #200]	@ (34185cec <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
34185c24:	bd10      	pop	{r4, pc}
34185c26:	4b30      	ldr	r3, [pc, #192]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c28:	6858      	ldr	r0, [r3, #4]
34185c2a:	f010 0010 	ands.w	r0, r0, #16
34185c2e:	d0f9      	beq.n	34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185c30:	482f      	ldr	r0, [pc, #188]	@ (34185cf0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
34185c32:	bd10      	pop	{r4, pc}
34185c34:	4b2c      	ldr	r3, [pc, #176]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c36:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c3a:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34185c3e:	d0f1      	beq.n	34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185c40:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
34185c44:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
34185c48:	e01f      	b.n	34185c8a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185c4a:	4b27      	ldr	r3, [pc, #156]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c4c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c50:	f010 0010 	ands.w	r0, r0, #16
34185c54:	d0e6      	beq.n	34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185c56:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
34185c5a:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
34185c5e:	e014      	b.n	34185c8a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185c60:	4b21      	ldr	r3, [pc, #132]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c62:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c66:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185c6a:	d0db      	beq.n	34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185c6c:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185c70:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34185c74:	e009      	b.n	34185c8a <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185c76:	4b1c      	ldr	r3, [pc, #112]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185c78:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185c7c:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185c80:	d0d0      	beq.n	34185c24 <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185c82:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185c86:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185c8a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185c8e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185c92:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185c96:	f100 0401 	add.w	r4, r0, #1
34185c9a:	d00e      	beq.n	34185cba <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
34185c9c:	d805      	bhi.n	34185caa <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
34185c9e:	b18b      	cbz	r3, 34185cc4 <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
34185ca0:	f7ff fd6c 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34185ca4:	fbb0 f0f4 	udiv	r0, r0, r4
34185ca8:	bd10      	pop	{r4, pc}
34185caa:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185cae:	d113      	bne.n	34185cd8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
34185cb0:	f7ff fed8 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34185cb4:	fbb0 f0f4 	udiv	r0, r0, r4
34185cb8:	bd10      	pop	{r4, pc}
34185cba:	f7ff fe19 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34185cbe:	fbb0 f0f4 	udiv	r0, r0, r4
34185cc2:	bd10      	pop	{r4, pc}
34185cc4:	f7ff fca0 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34185cc8:	fbb0 f0f4 	udiv	r0, r0, r4
34185ccc:	bd10      	pop	{r4, pc}
34185cce:	4a06      	ldr	r2, [pc, #24]	@ (34185ce8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185cd0:	6853      	ldr	r3, [r2, #4]
34185cd2:	f013 0308 	ands.w	r3, r3, #8
34185cd6:	d101      	bne.n	34185cdc <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
34185cd8:	2000      	movs	r0, #0
34185cda:	bd10      	pop	{r4, pc}
34185cdc:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185cde:	4805      	ldr	r0, [pc, #20]	@ (34185cf4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
34185ce0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185ce4:	40d8      	lsrs	r0, r3
34185ce6:	bd10      	pop	{r4, pc}
34185ce8:	56028000 	.word	0x56028000
34185cec:	003d0900 	.word	0x003d0900
34185cf0:	02dc6c00 	.word	0x02dc6c00
34185cf4:	03d09000 	.word	0x03d09000

34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
34185cf8:	4b35      	ldr	r3, [pc, #212]	@ (34185dd0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185cfa:	b510      	push	{r4, lr}
34185cfc:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
34185d00:	f003 0307 	and.w	r3, r3, #7
34185d04:	2b06      	cmp	r3, #6
34185d06:	d860      	bhi.n	34185dca <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185d08:	e8df f003 	tbb	[pc, r3]
34185d0c:	30161206 	.word	0x30161206
34185d10:	423b      	.short	0x423b
34185d12:	04          	.byte	0x04
34185d13:	00          	.byte	0x00
34185d14:	482f      	ldr	r0, [pc, #188]	@ (34185dd4 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
34185d16:	bd10      	pop	{r4, pc}
34185d18:	f7fd fbf0 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34185d1c:	4b2c      	ldr	r3, [pc, #176]	@ (34185dd0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185d1e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185d20:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185d22:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185d26:	f003 0307 	and.w	r3, r3, #7
34185d2a:	40d0      	lsrs	r0, r2
34185d2c:	40d8      	lsrs	r0, r3
34185d2e:	bd10      	pop	{r4, pc}
34185d30:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185d34:	f7ff bf50 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185d38:	4b25      	ldr	r3, [pc, #148]	@ (34185dd0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185d3a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185d3e:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185d42:	d0e8      	beq.n	34185d16 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185d44:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185d48:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185d4c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185d50:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185d54:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185d58:	f100 0401 	add.w	r4, r0, #1
34185d5c:	d030      	beq.n	34185dc0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
34185d5e:	d827      	bhi.n	34185db0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
34185d60:	b30b      	cbz	r3, 34185da6 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
34185d62:	f7ff fd0b 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34185d66:	fbb0 f0f4 	udiv	r0, r0, r4
34185d6a:	bd10      	pop	{r4, pc}
34185d6c:	4b18      	ldr	r3, [pc, #96]	@ (34185dd0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185d6e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185d72:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185d76:	d0ce      	beq.n	34185d16 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185d78:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185d7c:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185d80:	e7e4      	b.n	34185d4c <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
34185d82:	4b13      	ldr	r3, [pc, #76]	@ (34185dd0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185d84:	6858      	ldr	r0, [r3, #4]
34185d86:	f010 0004 	ands.w	r0, r0, #4
34185d8a:	d0c4      	beq.n	34185d16 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185d8c:	4812      	ldr	r0, [pc, #72]	@ (34185dd8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
34185d8e:	bd10      	pop	{r4, pc}
34185d90:	4b0f      	ldr	r3, [pc, #60]	@ (34185dd0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185d92:	6858      	ldr	r0, [r3, #4]
34185d94:	f010 0008 	ands.w	r0, r0, #8
34185d98:	d0bd      	beq.n	34185d16 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185d9a:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185d9c:	480f      	ldr	r0, [pc, #60]	@ (34185ddc <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
34185d9e:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185da2:	40d8      	lsrs	r0, r3
34185da4:	bd10      	pop	{r4, pc}
34185da6:	f7ff fc2f 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34185daa:	fbb0 f0f4 	udiv	r0, r0, r4
34185dae:	bd10      	pop	{r4, pc}
34185db0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185db4:	d109      	bne.n	34185dca <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185db6:	f7ff fe55 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34185dba:	fbb0 f0f4 	udiv	r0, r0, r4
34185dbe:	bd10      	pop	{r4, pc}
34185dc0:	f7ff fd96 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34185dc4:	fbb0 f0f4 	udiv	r0, r0, r4
34185dc8:	bd10      	pop	{r4, pc}
34185dca:	2000      	movs	r0, #0
34185dcc:	bd10      	pop	{r4, pc}
34185dce:	bf00      	nop
34185dd0:	56028000 	.word	0x56028000
34185dd4:	00bb8000 	.word	0x00bb8000
34185dd8:	003d0900 	.word	0x003d0900
34185ddc:	03d09000 	.word	0x03d09000

34185de0 <RCCEx_GetXSPICLKFreq>:
34185de0:	2303      	movs	r3, #3
34185de2:	4a3e      	ldr	r2, [pc, #248]	@ (34185edc <RCCEx_GetXSPICLKFreq+0xfc>)
34185de4:	b510      	push	{r4, lr}
34185de6:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185dea:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185dee:	4093      	lsls	r3, r2
34185df0:	4023      	ands	r3, r4
34185df2:	493b      	ldr	r1, [pc, #236]	@ (34185ee0 <RCCEx_GetXSPICLKFreq+0x100>)
34185df4:	40d3      	lsrs	r3, r2
34185df6:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185dfa:	4288      	cmp	r0, r1
34185dfc:	d02b      	beq.n	34185e56 <RCCEx_GetXSPICLKFreq+0x76>
34185dfe:	d815      	bhi.n	34185e2c <RCCEx_GetXSPICLKFreq+0x4c>
34185e00:	4b38      	ldr	r3, [pc, #224]	@ (34185ee4 <RCCEx_GetXSPICLKFreq+0x104>)
34185e02:	4298      	cmp	r0, r3
34185e04:	d039      	beq.n	34185e7a <RCCEx_GetXSPICLKFreq+0x9a>
34185e06:	d831      	bhi.n	34185e6c <RCCEx_GetXSPICLKFreq+0x8c>
34185e08:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185e0c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185e10:	429a      	cmp	r2, r3
34185e12:	d003      	beq.n	34185e1c <RCCEx_GetXSPICLKFreq+0x3c>
34185e14:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185e18:	4298      	cmp	r0, r3
34185e1a:	d112      	bne.n	34185e42 <RCCEx_GetXSPICLKFreq+0x62>
34185e1c:	f7fd fb6e 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34185e20:	4b2e      	ldr	r3, [pc, #184]	@ (34185edc <RCCEx_GetXSPICLKFreq+0xfc>)
34185e22:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185e24:	f3c3 5302 	ubfx	r3, r3, #20, #3
34185e28:	40d8      	lsrs	r0, r3
34185e2a:	bd10      	pop	{r4, pc}
34185e2c:	4b2e      	ldr	r3, [pc, #184]	@ (34185ee8 <RCCEx_GetXSPICLKFreq+0x108>)
34185e2e:	4298      	cmp	r0, r3
34185e30:	d027      	beq.n	34185e82 <RCCEx_GetXSPICLKFreq+0xa2>
34185e32:	d908      	bls.n	34185e46 <RCCEx_GetXSPICLKFreq+0x66>
34185e34:	4b2d      	ldr	r3, [pc, #180]	@ (34185eec <RCCEx_GetXSPICLKFreq+0x10c>)
34185e36:	4298      	cmp	r0, r3
34185e38:	d023      	beq.n	34185e82 <RCCEx_GetXSPICLKFreq+0xa2>
34185e3a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e3e:	4298      	cmp	r0, r3
34185e40:	d01f      	beq.n	34185e82 <RCCEx_GetXSPICLKFreq+0xa2>
34185e42:	2000      	movs	r0, #0
34185e44:	bd10      	pop	{r4, pc}
34185e46:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34185e4a:	4298      	cmp	r0, r3
34185e4c:	d003      	beq.n	34185e56 <RCCEx_GetXSPICLKFreq+0x76>
34185e4e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e52:	4298      	cmp	r0, r3
34185e54:	d1f5      	bne.n	34185e42 <RCCEx_GetXSPICLKFreq+0x62>
34185e56:	4b21      	ldr	r3, [pc, #132]	@ (34185edc <RCCEx_GetXSPICLKFreq+0xfc>)
34185e58:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185e5c:	f010 0004 	ands.w	r0, r0, #4
34185e60:	d0e3      	beq.n	34185e2a <RCCEx_GetXSPICLKFreq+0x4a>
34185e62:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
34185e66:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
34185e6a:	e014      	b.n	34185e96 <RCCEx_GetXSPICLKFreq+0xb6>
34185e6c:	4b20      	ldr	r3, [pc, #128]	@ (34185ef0 <RCCEx_GetXSPICLKFreq+0x110>)
34185e6e:	4298      	cmp	r0, r3
34185e70:	d003      	beq.n	34185e7a <RCCEx_GetXSPICLKFreq+0x9a>
34185e72:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185e76:	4298      	cmp	r0, r3
34185e78:	d1e3      	bne.n	34185e42 <RCCEx_GetXSPICLKFreq+0x62>
34185e7a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185e7e:	f7ff beab 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185e82:	4b16      	ldr	r3, [pc, #88]	@ (34185edc <RCCEx_GetXSPICLKFreq+0xfc>)
34185e84:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185e88:	f010 0008 	ands.w	r0, r0, #8
34185e8c:	d0cd      	beq.n	34185e2a <RCCEx_GetXSPICLKFreq+0x4a>
34185e8e:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34185e92:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34185e96:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185e9a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185e9e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185ea2:	f100 0401 	add.w	r4, r0, #1
34185ea6:	d013      	beq.n	34185ed0 <RCCEx_GetXSPICLKFreq+0xf0>
34185ea8:	d805      	bhi.n	34185eb6 <RCCEx_GetXSPICLKFreq+0xd6>
34185eaa:	b163      	cbz	r3, 34185ec6 <RCCEx_GetXSPICLKFreq+0xe6>
34185eac:	f7ff fc66 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34185eb0:	fbb0 f0f4 	udiv	r0, r0, r4
34185eb4:	bd10      	pop	{r4, pc}
34185eb6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185eba:	d1c2      	bne.n	34185e42 <RCCEx_GetXSPICLKFreq+0x62>
34185ebc:	f7ff fdd2 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34185ec0:	fbb0 f0f4 	udiv	r0, r0, r4
34185ec4:	bd10      	pop	{r4, pc}
34185ec6:	f7ff fb9f 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34185eca:	fbb0 f0f4 	udiv	r0, r0, r4
34185ece:	bd10      	pop	{r4, pc}
34185ed0:	f7ff fd0e 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34185ed4:	fbb0 f0f4 	udiv	r0, r0, r4
34185ed8:	bd10      	pop	{r4, pc}
34185eda:	bf00      	nop
34185edc:	56028000 	.word	0x56028000
34185ee0:	03020014 	.word	0x03020014
34185ee4:	03010014 	.word	0x03010014
34185ee8:	03030014 	.word	0x03030014
34185eec:	03030414 	.word	0x03030414
34185ef0:	03010414 	.word	0x03010414

34185ef4 <RCCEx_GetOTGPHYCLKFreq>:
34185ef4:	2303      	movs	r3, #3
34185ef6:	4a36      	ldr	r2, [pc, #216]	@ (34185fd0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185ef8:	b510      	push	{r4, lr}
34185efa:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
34185efe:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185f02:	4093      	lsls	r3, r2
34185f04:	4023      	ands	r3, r4
34185f06:	4933      	ldr	r1, [pc, #204]	@ (34185fd4 <RCCEx_GetOTGPHYCLKFreq+0xe0>)
34185f08:	40d3      	lsrs	r3, r2
34185f0a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185f0e:	4288      	cmp	r0, r1
34185f10:	d020      	beq.n	34185f54 <RCCEx_GetOTGPHYCLKFreq+0x60>
34185f12:	d812      	bhi.n	34185f3a <RCCEx_GetOTGPHYCLKFreq+0x46>
34185f14:	4b30      	ldr	r3, [pc, #192]	@ (34185fd8 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
34185f16:	4298      	cmp	r0, r3
34185f18:	d043      	beq.n	34185fa2 <RCCEx_GetOTGPHYCLKFreq+0xae>
34185f1a:	d83f      	bhi.n	34185f9c <RCCEx_GetOTGPHYCLKFreq+0xa8>
34185f1c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f20:	4298      	cmp	r0, r3
34185f22:	d003      	beq.n	34185f2c <RCCEx_GetOTGPHYCLKFreq+0x38>
34185f24:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185f28:	4298      	cmp	r0, r3
34185f2a:	d111      	bne.n	34185f50 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185f2c:	4b28      	ldr	r3, [pc, #160]	@ (34185fd0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185f2e:	6858      	ldr	r0, [r3, #4]
34185f30:	f010 0010 	ands.w	r0, r0, #16
34185f34:	d000      	beq.n	34185f38 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185f36:	4829      	ldr	r0, [pc, #164]	@ (34185fdc <RCCEx_GetOTGPHYCLKFreq+0xe8>)
34185f38:	bd10      	pop	{r4, pc}
34185f3a:	4b29      	ldr	r3, [pc, #164]	@ (34185fe0 <RCCEx_GetOTGPHYCLKFreq+0xec>)
34185f3c:	4298      	cmp	r0, r3
34185f3e:	d023      	beq.n	34185f88 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185f40:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185f44:	4298      	cmp	r0, r3
34185f46:	d01f      	beq.n	34185f88 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185f48:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f4c:	4298      	cmp	r0, r3
34185f4e:	d001      	beq.n	34185f54 <RCCEx_GetOTGPHYCLKFreq+0x60>
34185f50:	2000      	movs	r0, #0
34185f52:	bd10      	pop	{r4, pc}
34185f54:	4b1e      	ldr	r3, [pc, #120]	@ (34185fd0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185f56:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185f5a:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185f5e:	d0eb      	beq.n	34185f38 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185f60:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34185f64:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185f68:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185f6c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185f70:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185f74:	f100 0401 	add.w	r4, r0, #1
34185f78:	d024      	beq.n	34185fc4 <RCCEx_GetOTGPHYCLKFreq+0xd0>
34185f7a:	d81b      	bhi.n	34185fb4 <RCCEx_GetOTGPHYCLKFreq+0xc0>
34185f7c:	b1ab      	cbz	r3, 34185faa <RCCEx_GetOTGPHYCLKFreq+0xb6>
34185f7e:	f7ff fbfd 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34185f82:	fbb0 f0f4 	udiv	r0, r0, r4
34185f86:	bd10      	pop	{r4, pc}
34185f88:	4b11      	ldr	r3, [pc, #68]	@ (34185fd0 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185f8a:	6858      	ldr	r0, [r3, #4]
34185f8c:	f010 0010 	ands.w	r0, r0, #16
34185f90:	d0d2      	beq.n	34185f38 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185f92:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
34185f94:	065b      	lsls	r3, r3, #25
34185f96:	d4ce      	bmi.n	34185f36 <RCCEx_GetOTGPHYCLKFreq+0x42>
34185f98:	4812      	ldr	r0, [pc, #72]	@ (34185fe4 <RCCEx_GetOTGPHYCLKFreq+0xf0>)
34185f9a:	bd10      	pop	{r4, pc}
34185f9c:	4b12      	ldr	r3, [pc, #72]	@ (34185fe8 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
34185f9e:	4298      	cmp	r0, r3
34185fa0:	d1d6      	bne.n	34185f50 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185fa2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185fa6:	f7ff be17 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185faa:	f7ff fb2d 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34185fae:	fbb0 f0f4 	udiv	r0, r0, r4
34185fb2:	bd10      	pop	{r4, pc}
34185fb4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185fb8:	d1ca      	bne.n	34185f50 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185fba:	f7ff fd53 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34185fbe:	fbb0 f0f4 	udiv	r0, r0, r4
34185fc2:	bd10      	pop	{r4, pc}
34185fc4:	f7ff fc94 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34185fc8:	fbb0 f0f4 	udiv	r0, r0, r4
34185fcc:	bd10      	pop	{r4, pc}
34185fce:	bf00      	nop
34185fd0:	56028000 	.word	0x56028000
34185fd4:	03020c14 	.word	0x03020c14
34185fd8:	03010c14 	.word	0x03010c14
34185fdc:	016e3600 	.word	0x016e3600
34185fe0:	03030c14 	.word	0x03030c14
34185fe4:	02dc6c00 	.word	0x02dc6c00
34185fe8:	03011414 	.word	0x03011414

34185fec <RCCEx_GetUSARTCLKFreq>:
34185fec:	2307      	movs	r3, #7
34185fee:	4a86      	ldr	r2, [pc, #536]	@ (34186208 <RCCEx_GetUSARTCLKFreq+0x21c>)
34185ff0:	b510      	push	{r4, lr}
34185ff2:	b2c4      	uxtb	r4, r0
34185ff4:	58a4      	ldr	r4, [r4, r2]
34185ff6:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185ffa:	4093      	lsls	r3, r2
34185ffc:	4023      	ands	r3, r4
34185ffe:	4983      	ldr	r1, [pc, #524]	@ (3418620c <RCCEx_GetUSARTCLKFreq+0x220>)
34186000:	40d3      	lsrs	r3, r2
34186002:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186006:	4288      	cmp	r0, r1
34186008:	d063      	beq.n	341860d2 <RCCEx_GetUSARTCLKFreq+0xe6>
3418600a:	d91a      	bls.n	34186042 <RCCEx_GetUSARTCLKFreq+0x56>
3418600c:	4b80      	ldr	r3, [pc, #512]	@ (34186210 <RCCEx_GetUSARTCLKFreq+0x224>)
3418600e:	4298      	cmp	r0, r3
34186010:	f000 8094 	beq.w	3418613c <RCCEx_GetUSARTCLKFreq+0x150>
34186014:	d834      	bhi.n	34186080 <RCCEx_GetUSARTCLKFreq+0x94>
34186016:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418601a:	4298      	cmp	r0, r3
3418601c:	d06e      	beq.n	341860fc <RCCEx_GetUSARTCLKFreq+0x110>
3418601e:	d863      	bhi.n	341860e8 <RCCEx_GetUSARTCLKFreq+0xfc>
34186020:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
34186024:	3bfc      	subs	r3, #252	@ 0xfc
34186026:	4298      	cmp	r0, r3
34186028:	f000 80a4 	beq.w	34186174 <RCCEx_GetUSARTCLKFreq+0x188>
3418602c:	f200 809a 	bhi.w	34186164 <RCCEx_GetUSARTCLKFreq+0x178>
34186030:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34186034:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186038:	4298      	cmp	r0, r3
3418603a:	f000 809b 	beq.w	34186174 <RCCEx_GetUSARTCLKFreq+0x188>
3418603e:	2000      	movs	r0, #0
34186040:	bd10      	pop	{r4, pc}
34186042:	4b74      	ldr	r3, [pc, #464]	@ (34186214 <RCCEx_GetUSARTCLKFreq+0x228>)
34186044:	4298      	cmp	r0, r3
34186046:	f000 8081 	beq.w	3418614c <RCCEx_GetUSARTCLKFreq+0x160>
3418604a:	d833      	bhi.n	341860b4 <RCCEx_GetUSARTCLKFreq+0xc8>
3418604c:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34186050:	4298      	cmp	r0, r3
34186052:	d07b      	beq.n	3418614c <RCCEx_GetUSARTCLKFreq+0x160>
34186054:	f200 80a9 	bhi.w	341861aa <RCCEx_GetUSARTCLKFreq+0x1be>
34186058:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418605c:	4298      	cmp	r0, r3
3418605e:	d075      	beq.n	3418614c <RCCEx_GetUSARTCLKFreq+0x160>
34186060:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186064:	4298      	cmp	r0, r3
34186066:	d1ea      	bne.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
34186068:	f7fd fa48 	bl	341834fc <HAL_RCC_GetSysClockFreq>
3418606c:	4b6a      	ldr	r3, [pc, #424]	@ (34186218 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418606e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186070:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186072:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186076:	f003 0307 	and.w	r3, r3, #7
3418607a:	40d0      	lsrs	r0, r2
3418607c:	40d8      	lsrs	r0, r3
3418607e:	bd10      	pop	{r4, pc}
34186080:	4b66      	ldr	r3, [pc, #408]	@ (3418621c <RCCEx_GetUSARTCLKFreq+0x230>)
34186082:	4298      	cmp	r0, r3
34186084:	d00b      	beq.n	3418609e <RCCEx_GetUSARTCLKFreq+0xb2>
34186086:	d94e      	bls.n	34186126 <RCCEx_GetUSARTCLKFreq+0x13a>
34186088:	4b65      	ldr	r3, [pc, #404]	@ (34186220 <RCCEx_GetUSARTCLKFreq+0x234>)
3418608a:	4298      	cmp	r0, r3
3418608c:	d007      	beq.n	3418609e <RCCEx_GetUSARTCLKFreq+0xb2>
3418608e:	f200 80ac 	bhi.w	341861ea <RCCEx_GetUSARTCLKFreq+0x1fe>
34186092:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186096:	f020 0004 	bic.w	r0, r0, #4
3418609a:	4298      	cmp	r0, r3
3418609c:	d1cf      	bne.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
3418609e:	4b5e      	ldr	r3, [pc, #376]	@ (34186218 <RCCEx_GetUSARTCLKFreq+0x22c>)
341860a0:	6858      	ldr	r0, [r3, #4]
341860a2:	f010 0008 	ands.w	r0, r0, #8
341860a6:	d0cb      	beq.n	34186040 <RCCEx_GetUSARTCLKFreq+0x54>
341860a8:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341860aa:	485e      	ldr	r0, [pc, #376]	@ (34186224 <RCCEx_GetUSARTCLKFreq+0x238>)
341860ac:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341860b0:	40d8      	lsrs	r0, r3
341860b2:	bd10      	pop	{r4, pc}
341860b4:	4b5c      	ldr	r3, [pc, #368]	@ (34186228 <RCCEx_GetUSARTCLKFreq+0x23c>)
341860b6:	4298      	cmp	r0, r3
341860b8:	d031      	beq.n	3418611e <RCCEx_GetUSARTCLKFreq+0x132>
341860ba:	d925      	bls.n	34186108 <RCCEx_GetUSARTCLKFreq+0x11c>
341860bc:	4b5b      	ldr	r3, [pc, #364]	@ (3418622c <RCCEx_GetUSARTCLKFreq+0x240>)
341860be:	4298      	cmp	r0, r3
341860c0:	d007      	beq.n	341860d2 <RCCEx_GetUSARTCLKFreq+0xe6>
341860c2:	f200 8085 	bhi.w	341861d0 <RCCEx_GetUSARTCLKFreq+0x1e4>
341860c6:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
341860ca:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341860ce:	4298      	cmp	r0, r3
341860d0:	d1b5      	bne.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341860d2:	4b51      	ldr	r3, [pc, #324]	@ (34186218 <RCCEx_GetUSARTCLKFreq+0x22c>)
341860d4:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341860d8:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
341860dc:	d0b0      	beq.n	34186040 <RCCEx_GetUSARTCLKFreq+0x54>
341860de:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341860e2:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341860e6:	e050      	b.n	3418618a <RCCEx_GetUSARTCLKFreq+0x19e>
341860e8:	4b51      	ldr	r3, [pc, #324]	@ (34186230 <RCCEx_GetUSARTCLKFreq+0x244>)
341860ea:	4298      	cmp	r0, r3
341860ec:	d006      	beq.n	341860fc <RCCEx_GetUSARTCLKFreq+0x110>
341860ee:	d874      	bhi.n	341861da <RCCEx_GetUSARTCLKFreq+0x1ee>
341860f0:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341860f4:	f020 0004 	bic.w	r0, r0, #4
341860f8:	4298      	cmp	r0, r3
341860fa:	d1a0      	bne.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341860fc:	4b46      	ldr	r3, [pc, #280]	@ (34186218 <RCCEx_GetUSARTCLKFreq+0x22c>)
341860fe:	6858      	ldr	r0, [r3, #4]
34186100:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186104:	03c0      	lsls	r0, r0, #15
34186106:	bd10      	pop	{r4, pc}
34186108:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418610c:	4298      	cmp	r0, r3
3418610e:	d006      	beq.n	3418611e <RCCEx_GetUSARTCLKFreq+0x132>
34186110:	d870      	bhi.n	341861f4 <RCCEx_GetUSARTCLKFreq+0x208>
34186112:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34186116:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418611a:	4298      	cmp	r0, r3
3418611c:	d18f      	bne.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
3418611e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186122:	f7ff bd59 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186126:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
3418612a:	4298      	cmp	r0, r3
3418612c:	d006      	beq.n	3418613c <RCCEx_GetUSARTCLKFreq+0x150>
3418612e:	d858      	bhi.n	341861e2 <RCCEx_GetUSARTCLKFreq+0x1f6>
34186130:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186134:	f020 0004 	bic.w	r0, r0, #4
34186138:	4298      	cmp	r0, r3
3418613a:	d180      	bne.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
3418613c:	4b36      	ldr	r3, [pc, #216]	@ (34186218 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418613e:	6858      	ldr	r0, [r3, #4]
34186140:	f010 0004 	ands.w	r0, r0, #4
34186144:	f43f af7c 	beq.w	34186040 <RCCEx_GetUSARTCLKFreq+0x54>
34186148:	483a      	ldr	r0, [pc, #232]	@ (34186234 <RCCEx_GetUSARTCLKFreq+0x248>)
3418614a:	bd10      	pop	{r4, pc}
3418614c:	f7fd f9d6 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186150:	4b31      	ldr	r3, [pc, #196]	@ (34186218 <RCCEx_GetUSARTCLKFreq+0x22c>)
34186152:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186154:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186156:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418615a:	f3c3 1302 	ubfx	r3, r3, #4, #3
3418615e:	40d0      	lsrs	r0, r2
34186160:	40d8      	lsrs	r0, r3
34186162:	bd10      	pop	{r4, pc}
34186164:	4b34      	ldr	r3, [pc, #208]	@ (34186238 <RCCEx_GetUSARTCLKFreq+0x24c>)
34186166:	4298      	cmp	r0, r3
34186168:	d004      	beq.n	34186174 <RCCEx_GetUSARTCLKFreq+0x188>
3418616a:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
3418616e:	4298      	cmp	r0, r3
34186170:	f47f af65 	bne.w	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
34186174:	4b28      	ldr	r3, [pc, #160]	@ (34186218 <RCCEx_GetUSARTCLKFreq+0x22c>)
34186176:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418617a:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
3418617e:	f43f af5f 	beq.w	34186040 <RCCEx_GetUSARTCLKFreq+0x54>
34186182:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
34186186:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
3418618a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418618e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186192:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186196:	f100 0401 	add.w	r4, r0, #1
3418619a:	d02f      	beq.n	341861fc <RCCEx_GetUSARTCLKFreq+0x210>
3418619c:	d80f      	bhi.n	341861be <RCCEx_GetUSARTCLKFreq+0x1d2>
3418619e:	b14b      	cbz	r3, 341861b4 <RCCEx_GetUSARTCLKFreq+0x1c8>
341861a0:	f7ff faec 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
341861a4:	fbb0 f0f4 	udiv	r0, r0, r4
341861a8:	bd10      	pop	{r4, pc}
341861aa:	4b24      	ldr	r3, [pc, #144]	@ (3418623c <RCCEx_GetUSARTCLKFreq+0x250>)
341861ac:	4298      	cmp	r0, r3
341861ae:	f43f af5b 	beq.w	34186068 <RCCEx_GetUSARTCLKFreq+0x7c>
341861b2:	e744      	b.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341861b4:	f7ff fa28 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
341861b8:	fbb0 f0f4 	udiv	r0, r0, r4
341861bc:	bd10      	pop	{r4, pc}
341861be:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341861c2:	f47f af3c 	bne.w	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341861c6:	f7ff fc4d 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
341861ca:	fbb0 f0f4 	udiv	r0, r0, r4
341861ce:	bd10      	pop	{r4, pc}
341861d0:	4b1b      	ldr	r3, [pc, #108]	@ (34186240 <RCCEx_GetUSARTCLKFreq+0x254>)
341861d2:	4298      	cmp	r0, r3
341861d4:	f43f af7d 	beq.w	341860d2 <RCCEx_GetUSARTCLKFreq+0xe6>
341861d8:	e731      	b.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341861da:	4b1a      	ldr	r3, [pc, #104]	@ (34186244 <RCCEx_GetUSARTCLKFreq+0x258>)
341861dc:	4298      	cmp	r0, r3
341861de:	d08d      	beq.n	341860fc <RCCEx_GetUSARTCLKFreq+0x110>
341861e0:	e72d      	b.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341861e2:	4b19      	ldr	r3, [pc, #100]	@ (34186248 <RCCEx_GetUSARTCLKFreq+0x25c>)
341861e4:	4298      	cmp	r0, r3
341861e6:	d0a9      	beq.n	3418613c <RCCEx_GetUSARTCLKFreq+0x150>
341861e8:	e729      	b.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341861ea:	4b18      	ldr	r3, [pc, #96]	@ (3418624c <RCCEx_GetUSARTCLKFreq+0x260>)
341861ec:	4298      	cmp	r0, r3
341861ee:	f43f af56 	beq.w	3418609e <RCCEx_GetUSARTCLKFreq+0xb2>
341861f2:	e724      	b.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341861f4:	4b16      	ldr	r3, [pc, #88]	@ (34186250 <RCCEx_GetUSARTCLKFreq+0x264>)
341861f6:	4298      	cmp	r0, r3
341861f8:	d091      	beq.n	3418611e <RCCEx_GetUSARTCLKFreq+0x132>
341861fa:	e720      	b.n	3418603e <RCCEx_GetUSARTCLKFreq+0x52>
341861fc:	f7ff fb78 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34186200:	fbb0 f0f4 	udiv	r0, r0, r4
34186204:	bd10      	pop	{r4, pc}
34186206:	bf00      	nop
34186208:	56028144 	.word	0x56028144
3418620c:	07021430 	.word	0x07021430
34186210:	07050030 	.word	0x07050030
34186214:	07001430 	.word	0x07001430
34186218:	56028000 	.word	0x56028000
3418621c:	07060030 	.word	0x07060030
34186220:	07060830 	.word	0x07060830
34186224:	03d09000 	.word	0x03d09000
34186228:	07011430 	.word	0x07011430
3418622c:	07020434 	.word	0x07020434
34186230:	07040830 	.word	0x07040830
34186234:	003d0900 	.word	0x003d0900
34186238:	07030830 	.word	0x07030830
3418623c:	07000830 	.word	0x07000830
34186240:	07020830 	.word	0x07020830
34186244:	07041430 	.word	0x07041430
34186248:	07051430 	.word	0x07051430
3418624c:	07061430 	.word	0x07061430
34186250:	07010830 	.word	0x07010830

34186254 <RCCEx_GetUARTCLKFreq>:
34186254:	2307      	movs	r3, #7
34186256:	4a88      	ldr	r2, [pc, #544]	@ (34186478 <RCCEx_GetUARTCLKFreq+0x224>)
34186258:	b510      	push	{r4, lr}
3418625a:	b2c4      	uxtb	r4, r0
3418625c:	58a4      	ldr	r4, [r4, r2]
3418625e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186262:	4093      	lsls	r3, r2
34186264:	4023      	ands	r3, r4
34186266:	4985      	ldr	r1, [pc, #532]	@ (3418647c <RCCEx_GetUARTCLKFreq+0x228>)
34186268:	40d3      	lsrs	r3, r2
3418626a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418626e:	4288      	cmp	r0, r1
34186270:	d073      	beq.n	3418635a <RCCEx_GetUARTCLKFreq+0x106>
34186272:	d926      	bls.n	341862c2 <RCCEx_GetUARTCLKFreq+0x6e>
34186274:	4b82      	ldr	r3, [pc, #520]	@ (34186480 <RCCEx_GetUARTCLKFreq+0x22c>)
34186276:	4298      	cmp	r0, r3
34186278:	f000 80b5 	beq.w	341863e6 <RCCEx_GetUARTCLKFreq+0x192>
3418627c:	d83f      	bhi.n	341862fe <RCCEx_GetUARTCLKFreq+0xaa>
3418627e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186282:	4298      	cmp	r0, r3
34186284:	f000 80c2 	beq.w	3418640c <RCCEx_GetUARTCLKFreq+0x1b8>
34186288:	f200 80b4 	bhi.w	341863f4 <RCCEx_GetUARTCLKFreq+0x1a0>
3418628c:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186290:	3b04      	subs	r3, #4
34186292:	4298      	cmp	r0, r3
34186294:	d00a      	beq.n	341862ac <RCCEx_GetUARTCLKFreq+0x58>
34186296:	f200 80bf 	bhi.w	34186418 <RCCEx_GetUARTCLKFreq+0x1c4>
3418629a:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418629e:	4298      	cmp	r0, r3
341862a0:	d004      	beq.n	341862ac <RCCEx_GetUARTCLKFreq+0x58>
341862a2:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341862a6:	4298      	cmp	r0, r3
341862a8:	f040 80bc 	bne.w	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
341862ac:	4b75      	ldr	r3, [pc, #468]	@ (34186484 <RCCEx_GetUARTCLKFreq+0x230>)
341862ae:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341862b2:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341862b6:	d021      	beq.n	341862fc <RCCEx_GetUARTCLKFreq+0xa8>
341862b8:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341862bc:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341862c0:	e055      	b.n	3418636e <RCCEx_GetUARTCLKFreq+0x11a>
341862c2:	4b71      	ldr	r3, [pc, #452]	@ (34186488 <RCCEx_GetUARTCLKFreq+0x234>)
341862c4:	4298      	cmp	r0, r3
341862c6:	d00e      	beq.n	341862e6 <RCCEx_GetUARTCLKFreq+0x92>
341862c8:	d836      	bhi.n	34186338 <RCCEx_GetUARTCLKFreq+0xe4>
341862ca:	4b70      	ldr	r3, [pc, #448]	@ (3418648c <RCCEx_GetUARTCLKFreq+0x238>)
341862cc:	4298      	cmp	r0, r3
341862ce:	d05f      	beq.n	34186390 <RCCEx_GetUARTCLKFreq+0x13c>
341862d0:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
341862d4:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
341862d8:	429a      	cmp	r2, r3
341862da:	d004      	beq.n	341862e6 <RCCEx_GetUARTCLKFreq+0x92>
341862dc:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341862e0:	4298      	cmp	r0, r3
341862e2:	f040 809f 	bne.w	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
341862e6:	f7fd f909 	bl	341834fc <HAL_RCC_GetSysClockFreq>
341862ea:	4b66      	ldr	r3, [pc, #408]	@ (34186484 <RCCEx_GetUARTCLKFreq+0x230>)
341862ec:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341862ee:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341862f0:	f3c2 5202 	ubfx	r2, r2, #20, #3
341862f4:	f003 0307 	and.w	r3, r3, #7
341862f8:	40d0      	lsrs	r0, r2
341862fa:	40d8      	lsrs	r0, r3
341862fc:	bd10      	pop	{r4, pc}
341862fe:	4b64      	ldr	r3, [pc, #400]	@ (34186490 <RCCEx_GetUARTCLKFreq+0x23c>)
34186300:	4298      	cmp	r0, r3
34186302:	d00e      	beq.n	34186322 <RCCEx_GetUARTCLKFreq+0xce>
34186304:	d961      	bls.n	341863ca <RCCEx_GetUARTCLKFreq+0x176>
34186306:	4b63      	ldr	r3, [pc, #396]	@ (34186494 <RCCEx_GetUARTCLKFreq+0x240>)
34186308:	4298      	cmp	r0, r3
3418630a:	d00a      	beq.n	34186322 <RCCEx_GetUARTCLKFreq+0xce>
3418630c:	f200 8099 	bhi.w	34186442 <RCCEx_GetUARTCLKFreq+0x1ee>
34186310:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186314:	4298      	cmp	r0, r3
34186316:	d004      	beq.n	34186322 <RCCEx_GetUARTCLKFreq+0xce>
34186318:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418631c:	4298      	cmp	r0, r3
3418631e:	f040 8081 	bne.w	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
34186322:	4b58      	ldr	r3, [pc, #352]	@ (34186484 <RCCEx_GetUARTCLKFreq+0x230>)
34186324:	6858      	ldr	r0, [r3, #4]
34186326:	f010 0008 	ands.w	r0, r0, #8
3418632a:	d0e7      	beq.n	341862fc <RCCEx_GetUARTCLKFreq+0xa8>
3418632c:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
3418632e:	485a      	ldr	r0, [pc, #360]	@ (34186498 <RCCEx_GetUARTCLKFreq+0x244>)
34186330:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186334:	40d8      	lsrs	r0, r3
34186336:	bd10      	pop	{r4, pc}
34186338:	4b58      	ldr	r3, [pc, #352]	@ (3418649c <RCCEx_GetUARTCLKFreq+0x248>)
3418633a:	4298      	cmp	r0, r3
3418633c:	d041      	beq.n	341863c2 <RCCEx_GetUARTCLKFreq+0x16e>
3418633e:	d933      	bls.n	341863a8 <RCCEx_GetUARTCLKFreq+0x154>
34186340:	4b57      	ldr	r3, [pc, #348]	@ (341864a0 <RCCEx_GetUARTCLKFreq+0x24c>)
34186342:	4298      	cmp	r0, r3
34186344:	d009      	beq.n	3418635a <RCCEx_GetUARTCLKFreq+0x106>
34186346:	f200 8085 	bhi.w	34186454 <RCCEx_GetUARTCLKFreq+0x200>
3418634a:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
3418634e:	4298      	cmp	r0, r3
34186350:	d003      	beq.n	3418635a <RCCEx_GetUARTCLKFreq+0x106>
34186352:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34186356:	4298      	cmp	r0, r3
34186358:	d164      	bne.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
3418635a:	4b4a      	ldr	r3, [pc, #296]	@ (34186484 <RCCEx_GetUARTCLKFreq+0x230>)
3418635c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186360:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34186364:	d0ca      	beq.n	341862fc <RCCEx_GetUARTCLKFreq+0xa8>
34186366:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
3418636a:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
3418636e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186372:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186376:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418637a:	f100 0401 	add.w	r4, r0, #1
3418637e:	d076      	beq.n	3418646e <RCCEx_GetUARTCLKFreq+0x21a>
34186380:	d857      	bhi.n	34186432 <RCCEx_GetUARTCLKFreq+0x1de>
34186382:	2b00      	cmp	r3, #0
34186384:	d050      	beq.n	34186428 <RCCEx_GetUARTCLKFreq+0x1d4>
34186386:	f7ff f9f9 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
3418638a:	fbb0 f0f4 	udiv	r0, r0, r4
3418638e:	bd10      	pop	{r4, pc}
34186390:	f7fd f8b4 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186394:	4b3b      	ldr	r3, [pc, #236]	@ (34186484 <RCCEx_GetUARTCLKFreq+0x230>)
34186396:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186398:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418639a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418639e:	f3c3 1302 	ubfx	r3, r3, #4, #3
341863a2:	40d0      	lsrs	r0, r2
341863a4:	40d8      	lsrs	r0, r3
341863a6:	bd10      	pop	{r4, pc}
341863a8:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341863ac:	4298      	cmp	r0, r3
341863ae:	d008      	beq.n	341863c2 <RCCEx_GetUARTCLKFreq+0x16e>
341863b0:	d84c      	bhi.n	3418644c <RCCEx_GetUARTCLKFreq+0x1f8>
341863b2:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
341863b6:	4298      	cmp	r0, r3
341863b8:	d003      	beq.n	341863c2 <RCCEx_GetUARTCLKFreq+0x16e>
341863ba:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
341863be:	4298      	cmp	r0, r3
341863c0:	d130      	bne.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
341863c2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341863c6:	f7ff bc07 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341863ca:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
341863ce:	3b04      	subs	r3, #4
341863d0:	4298      	cmp	r0, r3
341863d2:	d008      	beq.n	341863e6 <RCCEx_GetUARTCLKFreq+0x192>
341863d4:	d847      	bhi.n	34186466 <RCCEx_GetUARTCLKFreq+0x212>
341863d6:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341863da:	4298      	cmp	r0, r3
341863dc:	d003      	beq.n	341863e6 <RCCEx_GetUARTCLKFreq+0x192>
341863de:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341863e2:	4298      	cmp	r0, r3
341863e4:	d11e      	bne.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
341863e6:	4b27      	ldr	r3, [pc, #156]	@ (34186484 <RCCEx_GetUARTCLKFreq+0x230>)
341863e8:	6858      	ldr	r0, [r3, #4]
341863ea:	f010 0004 	ands.w	r0, r0, #4
341863ee:	d085      	beq.n	341862fc <RCCEx_GetUARTCLKFreq+0xa8>
341863f0:	482c      	ldr	r0, [pc, #176]	@ (341864a4 <RCCEx_GetUARTCLKFreq+0x250>)
341863f2:	bd10      	pop	{r4, pc}
341863f4:	4b2c      	ldr	r3, [pc, #176]	@ (341864a8 <RCCEx_GetUARTCLKFreq+0x254>)
341863f6:	4298      	cmp	r0, r3
341863f8:	d008      	beq.n	3418640c <RCCEx_GetUARTCLKFreq+0x1b8>
341863fa:	d830      	bhi.n	3418645e <RCCEx_GetUARTCLKFreq+0x20a>
341863fc:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186400:	4298      	cmp	r0, r3
34186402:	d003      	beq.n	3418640c <RCCEx_GetUARTCLKFreq+0x1b8>
34186404:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186408:	4298      	cmp	r0, r3
3418640a:	d10b      	bne.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
3418640c:	4b1d      	ldr	r3, [pc, #116]	@ (34186484 <RCCEx_GetUARTCLKFreq+0x230>)
3418640e:	6858      	ldr	r0, [r3, #4]
34186410:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186414:	03c0      	lsls	r0, r0, #15
34186416:	bd10      	pop	{r4, pc}
34186418:	4b24      	ldr	r3, [pc, #144]	@ (341864ac <RCCEx_GetUARTCLKFreq+0x258>)
3418641a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418641e:	4298      	cmp	r0, r3
34186420:	f43f af44 	beq.w	341862ac <RCCEx_GetUARTCLKFreq+0x58>
34186424:	2000      	movs	r0, #0
34186426:	bd10      	pop	{r4, pc}
34186428:	f7ff f8ee 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
3418642c:	fbb0 f0f4 	udiv	r0, r0, r4
34186430:	bd10      	pop	{r4, pc}
34186432:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186436:	d1f5      	bne.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
34186438:	f7ff fb14 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
3418643c:	fbb0 f0f4 	udiv	r0, r0, r4
34186440:	bd10      	pop	{r4, pc}
34186442:	4b1b      	ldr	r3, [pc, #108]	@ (341864b0 <RCCEx_GetUARTCLKFreq+0x25c>)
34186444:	4298      	cmp	r0, r3
34186446:	f43f af6c 	beq.w	34186322 <RCCEx_GetUARTCLKFreq+0xce>
3418644a:	e7eb      	b.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
3418644c:	4b19      	ldr	r3, [pc, #100]	@ (341864b4 <RCCEx_GetUARTCLKFreq+0x260>)
3418644e:	4298      	cmp	r0, r3
34186450:	d0b7      	beq.n	341863c2 <RCCEx_GetUARTCLKFreq+0x16e>
34186452:	e7e7      	b.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
34186454:	4b18      	ldr	r3, [pc, #96]	@ (341864b8 <RCCEx_GetUARTCLKFreq+0x264>)
34186456:	4298      	cmp	r0, r3
34186458:	f43f af7f 	beq.w	3418635a <RCCEx_GetUARTCLKFreq+0x106>
3418645c:	e7e2      	b.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
3418645e:	4b17      	ldr	r3, [pc, #92]	@ (341864bc <RCCEx_GetUARTCLKFreq+0x268>)
34186460:	4298      	cmp	r0, r3
34186462:	d0d3      	beq.n	3418640c <RCCEx_GetUARTCLKFreq+0x1b8>
34186464:	e7de      	b.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
34186466:	4b16      	ldr	r3, [pc, #88]	@ (341864c0 <RCCEx_GetUARTCLKFreq+0x26c>)
34186468:	4298      	cmp	r0, r3
3418646a:	d0bc      	beq.n	341863e6 <RCCEx_GetUARTCLKFreq+0x192>
3418646c:	e7da      	b.n	34186424 <RCCEx_GetUARTCLKFreq+0x1d0>
3418646e:	f7ff fa3f 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34186472:	fbb0 f0f4 	udiv	r0, r0, r4
34186476:	bd10      	pop	{r4, pc}
34186478:	56028144 	.word	0x56028144
3418647c:	07021c30 	.word	0x07021c30
34186480:	07050034 	.word	0x07050034
34186484:	56028000 	.word	0x56028000
34186488:	07001c30 	.word	0x07001c30
3418648c:	07000034 	.word	0x07000034
34186490:	07060034 	.word	0x07060034
34186494:	07061830 	.word	0x07061830
34186498:	03d09000 	.word	0x03d09000
3418649c:	07011c30 	.word	0x07011c30
341864a0:	07021030 	.word	0x07021030
341864a4:	003d0900 	.word	0x003d0900
341864a8:	07041830 	.word	0x07041830
341864ac:	07031830 	.word	0x07031830
341864b0:	07061c30 	.word	0x07061c30
341864b4:	07011830 	.word	0x07011830
341864b8:	07021830 	.word	0x07021830
341864bc:	07041c30 	.word	0x07041c30
341864c0:	07051c30 	.word	0x07051c30

341864c4 <RCCEx_GetSPICLKFreq>:
341864c4:	b538      	push	{r3, r4, r5, lr}
341864c6:	2307      	movs	r3, #7
341864c8:	4ca1      	ldr	r4, [pc, #644]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
341864ca:	f3c0 2204 	ubfx	r2, r0, #8, #5
341864ce:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
341864d2:	4093      	lsls	r3, r2
341864d4:	402b      	ands	r3, r5
341864d6:	499f      	ldr	r1, [pc, #636]	@ (34186754 <RCCEx_GetSPICLKFreq+0x290>)
341864d8:	40d3      	lsrs	r3, r2
341864da:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341864de:	4288      	cmp	r0, r1
341864e0:	d060      	beq.n	341865a4 <RCCEx_GetSPICLKFreq+0xe0>
341864e2:	d81f      	bhi.n	34186524 <RCCEx_GetSPICLKFreq+0x60>
341864e4:	4b9c      	ldr	r3, [pc, #624]	@ (34186758 <RCCEx_GetSPICLKFreq+0x294>)
341864e6:	4298      	cmp	r0, r3
341864e8:	f000 80a2 	beq.w	34186630 <RCCEx_GetSPICLKFreq+0x16c>
341864ec:	d97d      	bls.n	341865ea <RCCEx_GetSPICLKFreq+0x126>
341864ee:	4b9b      	ldr	r3, [pc, #620]	@ (3418675c <RCCEx_GetSPICLKFreq+0x298>)
341864f0:	4298      	cmp	r0, r3
341864f2:	f000 80bd 	beq.w	34186670 <RCCEx_GetSPICLKFreq+0x1ac>
341864f6:	d860      	bhi.n	341865ba <RCCEx_GetSPICLKFreq+0xf6>
341864f8:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
341864fc:	4298      	cmp	r0, r3
341864fe:	d00d      	beq.n	3418651c <RCCEx_GetSPICLKFreq+0x58>
34186500:	f240 8101 	bls.w	34186706 <RCCEx_GetSPICLKFreq+0x242>
34186504:	4b96      	ldr	r3, [pc, #600]	@ (34186760 <RCCEx_GetSPICLKFreq+0x29c>)
34186506:	4298      	cmp	r0, r3
34186508:	d008      	beq.n	3418651c <RCCEx_GetSPICLKFreq+0x58>
3418650a:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
3418650e:	4298      	cmp	r0, r3
34186510:	f000 80ae 	beq.w	34186670 <RCCEx_GetSPICLKFreq+0x1ac>
34186514:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186518:	4298      	cmp	r0, r3
3418651a:	d137      	bne.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
3418651c:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186520:	f7ff bb5a 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186524:	4b8f      	ldr	r3, [pc, #572]	@ (34186764 <RCCEx_GetSPICLKFreq+0x2a0>)
34186526:	4298      	cmp	r0, r3
34186528:	f000 8097 	beq.w	3418665a <RCCEx_GetSPICLKFreq+0x196>
3418652c:	d81e      	bhi.n	3418656c <RCCEx_GetSPICLKFreq+0xa8>
3418652e:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
34186532:	4298      	cmp	r0, r3
34186534:	d036      	beq.n	341865a4 <RCCEx_GetSPICLKFreq+0xe0>
34186536:	d92b      	bls.n	34186590 <RCCEx_GetSPICLKFreq+0xcc>
34186538:	4b8b      	ldr	r3, [pc, #556]	@ (34186768 <RCCEx_GetSPICLKFreq+0x2a4>)
3418653a:	4298      	cmp	r0, r3
3418653c:	d00f      	beq.n	3418655e <RCCEx_GetSPICLKFreq+0x9a>
3418653e:	f200 80d5 	bhi.w	341866ec <RCCEx_GetSPICLKFreq+0x228>
34186542:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186546:	4298      	cmp	r0, r3
34186548:	d009      	beq.n	3418655e <RCCEx_GetSPICLKFreq+0x9a>
3418654a:	f200 80fc 	bhi.w	34186746 <RCCEx_GetSPICLKFreq+0x282>
3418654e:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186552:	4298      	cmp	r0, r3
34186554:	d003      	beq.n	3418655e <RCCEx_GetSPICLKFreq+0x9a>
34186556:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418655a:	4298      	cmp	r0, r3
3418655c:	d116      	bne.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
3418655e:	4b7c      	ldr	r3, [pc, #496]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
34186560:	6858      	ldr	r0, [r3, #4]
34186562:	f010 0004 	ands.w	r0, r0, #4
34186566:	d000      	beq.n	3418656a <RCCEx_GetSPICLKFreq+0xa6>
34186568:	4880      	ldr	r0, [pc, #512]	@ (3418676c <RCCEx_GetSPICLKFreq+0x2a8>)
3418656a:	bd38      	pop	{r3, r4, r5, pc}
3418656c:	4b80      	ldr	r3, [pc, #512]	@ (34186770 <RCCEx_GetSPICLKFreq+0x2ac>)
3418656e:	4298      	cmp	r0, r3
34186570:	d034      	beq.n	341865dc <RCCEx_GetSPICLKFreq+0x118>
34186572:	d830      	bhi.n	341865d6 <RCCEx_GetSPICLKFreq+0x112>
34186574:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186578:	4298      	cmp	r0, r3
3418657a:	f000 80ac 	beq.w	341866d6 <RCCEx_GetSPICLKFreq+0x212>
3418657e:	d962      	bls.n	34186646 <RCCEx_GetSPICLKFreq+0x182>
34186580:	4b7c      	ldr	r3, [pc, #496]	@ (34186774 <RCCEx_GetSPICLKFreq+0x2b0>)
34186582:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186586:	4298      	cmp	r0, r3
34186588:	f000 80a5 	beq.w	341866d6 <RCCEx_GetSPICLKFreq+0x212>
3418658c:	2000      	movs	r0, #0
3418658e:	bd38      	pop	{r3, r4, r5, pc}
34186590:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186594:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186598:	429a      	cmp	r2, r3
3418659a:	d03f      	beq.n	3418661c <RCCEx_GetSPICLKFreq+0x158>
3418659c:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341865a0:	4298      	cmp	r0, r3
341865a2:	d1f3      	bne.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
341865a4:	4b6a      	ldr	r3, [pc, #424]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
341865a6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341865aa:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
341865ae:	d0dc      	beq.n	3418656a <RCCEx_GetSPICLKFreq+0xa6>
341865b0:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341865b4:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341865b8:	e065      	b.n	34186686 <RCCEx_GetSPICLKFreq+0x1c2>
341865ba:	4b6f      	ldr	r3, [pc, #444]	@ (34186778 <RCCEx_GetSPICLKFreq+0x2b4>)
341865bc:	4298      	cmp	r0, r3
341865be:	d0f1      	beq.n	341865a4 <RCCEx_GetSPICLKFreq+0xe0>
341865c0:	f200 808b 	bhi.w	341866da <RCCEx_GetSPICLKFreq+0x216>
341865c4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341865c8:	4298      	cmp	r0, r3
341865ca:	d051      	beq.n	34186670 <RCCEx_GetSPICLKFreq+0x1ac>
341865cc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341865d0:	4298      	cmp	r0, r3
341865d2:	d0e7      	beq.n	341865a4 <RCCEx_GetSPICLKFreq+0xe0>
341865d4:	e7da      	b.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
341865d6:	4b69      	ldr	r3, [pc, #420]	@ (3418677c <RCCEx_GetSPICLKFreq+0x2b8>)
341865d8:	4298      	cmp	r0, r3
341865da:	d177      	bne.n	341866cc <RCCEx_GetSPICLKFreq+0x208>
341865dc:	4b5c      	ldr	r3, [pc, #368]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
341865de:	6858      	ldr	r0, [r3, #4]
341865e0:	f010 0010 	ands.w	r0, r0, #16
341865e4:	d0c1      	beq.n	3418656a <RCCEx_GetSPICLKFreq+0xa6>
341865e6:	4866      	ldr	r0, [pc, #408]	@ (34186780 <RCCEx_GetSPICLKFreq+0x2bc>)
341865e8:	bd38      	pop	{r3, r4, r5, pc}
341865ea:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
341865ee:	4298      	cmp	r0, r3
341865f0:	d008      	beq.n	34186604 <RCCEx_GetSPICLKFreq+0x140>
341865f2:	d859      	bhi.n	341866a8 <RCCEx_GetSPICLKFreq+0x1e4>
341865f4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341865f8:	4298      	cmp	r0, r3
341865fa:	d05b      	beq.n	341866b4 <RCCEx_GetSPICLKFreq+0x1f0>
341865fc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186600:	4298      	cmp	r0, r3
34186602:	d1c3      	bne.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
34186604:	f7fc ff7a 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186608:	4b51      	ldr	r3, [pc, #324]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
3418660a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418660c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418660e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186612:	f003 0307 	and.w	r3, r3, #7
34186616:	40d0      	lsrs	r0, r2
34186618:	40d8      	lsrs	r0, r3
3418661a:	bd38      	pop	{r3, r4, r5, pc}
3418661c:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186620:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34186624:	d0a1      	beq.n	3418656a <RCCEx_GetSPICLKFreq+0xa6>
34186626:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
3418662a:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
3418662e:	e02a      	b.n	34186686 <RCCEx_GetSPICLKFreq+0x1c2>
34186630:	f7fc ff64 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186634:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186636:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186638:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418663c:	40d0      	lsrs	r0, r2
3418663e:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186642:	40d8      	lsrs	r0, r3
34186644:	bd38      	pop	{r3, r4, r5, pc}
34186646:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
3418664a:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
3418664e:	429a      	cmp	r2, r3
34186650:	d003      	beq.n	3418665a <RCCEx_GetSPICLKFreq+0x196>
34186652:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186656:	4298      	cmp	r0, r3
34186658:	d198      	bne.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
3418665a:	4b3d      	ldr	r3, [pc, #244]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
3418665c:	6858      	ldr	r0, [r3, #4]
3418665e:	f010 0008 	ands.w	r0, r0, #8
34186662:	d082      	beq.n	3418656a <RCCEx_GetSPICLKFreq+0xa6>
34186664:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186666:	4847      	ldr	r0, [pc, #284]	@ (34186784 <RCCEx_GetSPICLKFreq+0x2c0>)
34186668:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418666c:	40d8      	lsrs	r0, r3
3418666e:	bd38      	pop	{r3, r4, r5, pc}
34186670:	4b37      	ldr	r3, [pc, #220]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
34186672:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186676:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
3418667a:	f43f af76 	beq.w	3418656a <RCCEx_GetSPICLKFreq+0xa6>
3418667e:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34186682:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34186686:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418668a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418668e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186692:	f100 0401 	add.w	r4, r0, #1
34186696:	d04c      	beq.n	34186732 <RCCEx_GetSPICLKFreq+0x26e>
34186698:	d842      	bhi.n	34186720 <RCCEx_GetSPICLKFreq+0x25c>
3418669a:	2b00      	cmp	r3, #0
3418669c:	d04e      	beq.n	3418673c <RCCEx_GetSPICLKFreq+0x278>
3418669e:	f7ff f86d 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
341866a2:	fbb0 f0f4 	udiv	r0, r0, r4
341866a6:	bd38      	pop	{r3, r4, r5, pc}
341866a8:	4b37      	ldr	r3, [pc, #220]	@ (34186788 <RCCEx_GetSPICLKFreq+0x2c4>)
341866aa:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341866ae:	4298      	cmp	r0, r3
341866b0:	f47f af6c 	bne.w	3418658c <RCCEx_GetSPICLKFreq+0xc8>
341866b4:	f7fc ff22 	bl	341834fc <HAL_RCC_GetSysClockFreq>
341866b8:	4b25      	ldr	r3, [pc, #148]	@ (34186750 <RCCEx_GetSPICLKFreq+0x28c>)
341866ba:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341866bc:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341866be:	f3c2 5202 	ubfx	r2, r2, #20, #3
341866c2:	f3c3 1302 	ubfx	r3, r3, #4, #3
341866c6:	40d0      	lsrs	r0, r2
341866c8:	40d8      	lsrs	r0, r3
341866ca:	bd38      	pop	{r3, r4, r5, pc}
341866cc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341866d0:	4298      	cmp	r0, r3
341866d2:	f47f af5b 	bne.w	3418658c <RCCEx_GetSPICLKFreq+0xc8>
341866d6:	482d      	ldr	r0, [pc, #180]	@ (3418678c <RCCEx_GetSPICLKFreq+0x2c8>)
341866d8:	bd38      	pop	{r3, r4, r5, pc}
341866da:	4b2d      	ldr	r3, [pc, #180]	@ (34186790 <RCCEx_GetSPICLKFreq+0x2cc>)
341866dc:	4298      	cmp	r0, r3
341866de:	d0c7      	beq.n	34186670 <RCCEx_GetSPICLKFreq+0x1ac>
341866e0:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
341866e4:	4298      	cmp	r0, r3
341866e6:	f43f af5d 	beq.w	341865a4 <RCCEx_GetSPICLKFreq+0xe0>
341866ea:	e74f      	b.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
341866ec:	4b29      	ldr	r3, [pc, #164]	@ (34186794 <RCCEx_GetSPICLKFreq+0x2d0>)
341866ee:	4298      	cmp	r0, r3
341866f0:	d0b3      	beq.n	3418665a <RCCEx_GetSPICLKFreq+0x196>
341866f2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341866f6:	4298      	cmp	r0, r3
341866f8:	d0af      	beq.n	3418665a <RCCEx_GetSPICLKFreq+0x196>
341866fa:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
341866fe:	4298      	cmp	r0, r3
34186700:	f43f af2d 	beq.w	3418655e <RCCEx_GetSPICLKFreq+0x9a>
34186704:	e742      	b.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
34186706:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418670a:	4298      	cmp	r0, r3
3418670c:	f43f af06 	beq.w	3418651c <RCCEx_GetSPICLKFreq+0x58>
34186710:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34186714:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
34186718:	4298      	cmp	r0, r3
3418671a:	f47f af37 	bne.w	3418658c <RCCEx_GetSPICLKFreq+0xc8>
3418671e:	e6fd      	b.n	3418651c <RCCEx_GetSPICLKFreq+0x58>
34186720:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186724:	f47f af32 	bne.w	3418658c <RCCEx_GetSPICLKFreq+0xc8>
34186728:	f7ff f99c 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
3418672c:	fbb0 f0f4 	udiv	r0, r0, r4
34186730:	bd38      	pop	{r3, r4, r5, pc}
34186732:	f7ff f8dd 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34186736:	fbb0 f0f4 	udiv	r0, r0, r4
3418673a:	bd38      	pop	{r3, r4, r5, pc}
3418673c:	f7fe ff64 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34186740:	fbb0 f0f4 	udiv	r0, r0, r4
34186744:	bd38      	pop	{r3, r4, r5, pc}
34186746:	4b14      	ldr	r3, [pc, #80]	@ (34186798 <RCCEx_GetSPICLKFreq+0x2d4>)
34186748:	4298      	cmp	r0, r3
3418674a:	f43f af08 	beq.w	3418655e <RCCEx_GetSPICLKFreq+0x9a>
3418674e:	e71d      	b.n	3418658c <RCCEx_GetSPICLKFreq+0xc8>
34186750:	56028000 	.word	0x56028000
34186754:	07030820 	.word	0x07030820
34186758:	07001820 	.word	0x07001820
3418675c:	07020820 	.word	0x07020820
34186760:	07011820 	.word	0x07011820
34186764:	07050c20 	.word	0x07050c20
34186768:	07041420 	.word	0x07041420
3418676c:	003d0900 	.word	0x003d0900
34186770:	07061020 	.word	0x07061020
34186774:	07060820 	.word	0x07060820
34186778:	07021420 	.word	0x07021420
3418677c:	07061420 	.word	0x07061420
34186780:	02dc6c00 	.word	0x02dc6c00
34186784:	03d09000 	.word	0x03d09000
34186788:	07001020 	.word	0x07001020
3418678c:	00bb8000 	.word	0x00bb8000
34186790:	07021820 	.word	0x07021820
34186794:	07050420 	.word	0x07050420
34186798:	07041020 	.word	0x07041020

3418679c <RCCEx_GetSAICLKFreq>:
3418679c:	2307      	movs	r3, #7
3418679e:	4a55      	ldr	r2, [pc, #340]	@ (341868f4 <RCCEx_GetSAICLKFreq+0x158>)
341867a0:	b510      	push	{r4, lr}
341867a2:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
341867a6:	f3c0 2204 	ubfx	r2, r0, #8, #5
341867aa:	4093      	lsls	r3, r2
341867ac:	4023      	ands	r3, r4
341867ae:	4952      	ldr	r1, [pc, #328]	@ (341868f8 <RCCEx_GetSAICLKFreq+0x15c>)
341867b0:	40d3      	lsrs	r3, r2
341867b2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341867b6:	4288      	cmp	r0, r1
341867b8:	d03a      	beq.n	34186830 <RCCEx_GetSAICLKFreq+0x94>
341867ba:	d81c      	bhi.n	341867f6 <RCCEx_GetSAICLKFreq+0x5a>
341867bc:	4b4f      	ldr	r3, [pc, #316]	@ (341868fc <RCCEx_GetSAICLKFreq+0x160>)
341867be:	4298      	cmp	r0, r3
341867c0:	d04f      	beq.n	34186862 <RCCEx_GetSAICLKFreq+0xc6>
341867c2:	d843      	bhi.n	3418684c <RCCEx_GetSAICLKFreq+0xb0>
341867c4:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341867c8:	4298      	cmp	r0, r3
341867ca:	d03b      	beq.n	34186844 <RCCEx_GetSAICLKFreq+0xa8>
341867cc:	d837      	bhi.n	3418683e <RCCEx_GetSAICLKFreq+0xa2>
341867ce:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
341867d2:	4298      	cmp	r0, r3
341867d4:	d003      	beq.n	341867de <RCCEx_GetSAICLKFreq+0x42>
341867d6:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341867da:	4298      	cmp	r0, r3
341867dc:	d15b      	bne.n	34186896 <RCCEx_GetSAICLKFreq+0xfa>
341867de:	f7fc fe8d 	bl	341834fc <HAL_RCC_GetSysClockFreq>
341867e2:	4b44      	ldr	r3, [pc, #272]	@ (341868f4 <RCCEx_GetSAICLKFreq+0x158>)
341867e4:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341867e6:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341867e8:	f3c2 5202 	ubfx	r2, r2, #20, #3
341867ec:	f3c3 1302 	ubfx	r3, r3, #4, #3
341867f0:	40d0      	lsrs	r0, r2
341867f2:	40d8      	lsrs	r0, r3
341867f4:	bd10      	pop	{r4, pc}
341867f6:	4b42      	ldr	r3, [pc, #264]	@ (34186900 <RCCEx_GetSAICLKFreq+0x164>)
341867f8:	4298      	cmp	r0, r3
341867fa:	d00b      	beq.n	34186814 <RCCEx_GetSAICLKFreq+0x78>
341867fc:	d90c      	bls.n	34186818 <RCCEx_GetSAICLKFreq+0x7c>
341867fe:	4b41      	ldr	r3, [pc, #260]	@ (34186904 <RCCEx_GetSAICLKFreq+0x168>)
34186800:	4298      	cmp	r0, r3
34186802:	d055      	beq.n	341868b0 <RCCEx_GetSAICLKFreq+0x114>
34186804:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186808:	4298      	cmp	r0, r3
3418680a:	d051      	beq.n	341868b0 <RCCEx_GetSAICLKFreq+0x114>
3418680c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186810:	4298      	cmp	r0, r3
34186812:	d140      	bne.n	34186896 <RCCEx_GetSAICLKFreq+0xfa>
34186814:	483c      	ldr	r0, [pc, #240]	@ (34186908 <RCCEx_GetSAICLKFreq+0x16c>)
34186816:	bd10      	pop	{r4, pc}
34186818:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418681c:	4298      	cmp	r0, r3
3418681e:	d04b      	beq.n	341868b8 <RCCEx_GetSAICLKFreq+0x11c>
34186820:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186824:	4298      	cmp	r0, r3
34186826:	d047      	beq.n	341868b8 <RCCEx_GetSAICLKFreq+0x11c>
34186828:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418682c:	4298      	cmp	r0, r3
3418682e:	d132      	bne.n	34186896 <RCCEx_GetSAICLKFreq+0xfa>
34186830:	4b30      	ldr	r3, [pc, #192]	@ (341868f4 <RCCEx_GetSAICLKFreq+0x158>)
34186832:	6858      	ldr	r0, [r3, #4]
34186834:	f010 0004 	ands.w	r0, r0, #4
34186838:	d0dc      	beq.n	341867f4 <RCCEx_GetSAICLKFreq+0x58>
3418683a:	4834      	ldr	r0, [pc, #208]	@ (3418690c <RCCEx_GetSAICLKFreq+0x170>)
3418683c:	bd10      	pop	{r4, pc}
3418683e:	4b34      	ldr	r3, [pc, #208]	@ (34186910 <RCCEx_GetSAICLKFreq+0x174>)
34186840:	4298      	cmp	r0, r3
34186842:	d128      	bne.n	34186896 <RCCEx_GetSAICLKFreq+0xfa>
34186844:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186848:	f7ff b9c6 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418684c:	4b31      	ldr	r3, [pc, #196]	@ (34186914 <RCCEx_GetSAICLKFreq+0x178>)
3418684e:	4298      	cmp	r0, r3
34186850:	d023      	beq.n	3418689a <RCCEx_GetSAICLKFreq+0xfe>
34186852:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186856:	4298      	cmp	r0, r3
34186858:	d01f      	beq.n	3418689a <RCCEx_GetSAICLKFreq+0xfe>
3418685a:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418685e:	4298      	cmp	r0, r3
34186860:	d119      	bne.n	34186896 <RCCEx_GetSAICLKFreq+0xfa>
34186862:	4b24      	ldr	r3, [pc, #144]	@ (341868f4 <RCCEx_GetSAICLKFreq+0x158>)
34186864:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186868:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
3418686c:	d0c2      	beq.n	341867f4 <RCCEx_GetSAICLKFreq+0x58>
3418686e:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34186872:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34186876:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418687a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418687e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186882:	f100 0401 	add.w	r4, r0, #1
34186886:	d02f      	beq.n	341868e8 <RCCEx_GetSAICLKFreq+0x14c>
34186888:	d826      	bhi.n	341868d8 <RCCEx_GetSAICLKFreq+0x13c>
3418688a:	b303      	cbz	r3, 341868ce <RCCEx_GetSAICLKFreq+0x132>
3418688c:	f7fe ff76 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34186890:	fbb0 f0f4 	udiv	r0, r0, r4
34186894:	bd10      	pop	{r4, pc}
34186896:	2000      	movs	r0, #0
34186898:	bd10      	pop	{r4, pc}
3418689a:	4b16      	ldr	r3, [pc, #88]	@ (341868f4 <RCCEx_GetSAICLKFreq+0x158>)
3418689c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341868a0:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
341868a4:	d0a6      	beq.n	341867f4 <RCCEx_GetSAICLKFreq+0x58>
341868a6:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
341868aa:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
341868ae:	e7e2      	b.n	34186876 <RCCEx_GetSAICLKFreq+0xda>
341868b0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868b4:	f7ff ba20 	b.w	34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
341868b8:	4b0e      	ldr	r3, [pc, #56]	@ (341868f4 <RCCEx_GetSAICLKFreq+0x158>)
341868ba:	6858      	ldr	r0, [r3, #4]
341868bc:	f010 0008 	ands.w	r0, r0, #8
341868c0:	d098      	beq.n	341867f4 <RCCEx_GetSAICLKFreq+0x58>
341868c2:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341868c4:	4814      	ldr	r0, [pc, #80]	@ (34186918 <RCCEx_GetSAICLKFreq+0x17c>)
341868c6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341868ca:	40d8      	lsrs	r0, r3
341868cc:	bd10      	pop	{r4, pc}
341868ce:	f7fe fe9b 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
341868d2:	fbb0 f0f4 	udiv	r0, r0, r4
341868d6:	bd10      	pop	{r4, pc}
341868d8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341868dc:	d1db      	bne.n	34186896 <RCCEx_GetSAICLKFreq+0xfa>
341868de:	f7ff f8c1 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
341868e2:	fbb0 f0f4 	udiv	r0, r0, r4
341868e6:	bd10      	pop	{r4, pc}
341868e8:	f7ff f802 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
341868ec:	fbb0 f0f4 	udiv	r0, r0, r4
341868f0:	bd10      	pop	{r4, pc}
341868f2:	bf00      	nop
341868f4:	56028000 	.word	0x56028000
341868f8:	07041418 	.word	0x07041418
341868fc:	07021418 	.word	0x07021418
34186900:	07061418 	.word	0x07061418
34186904:	07071418 	.word	0x07071418
34186908:	00bb8000 	.word	0x00bb8000
3418690c:	003d0900 	.word	0x003d0900
34186910:	07011818 	.word	0x07011818
34186914:	07031418 	.word	0x07031418
34186918:	03d09000 	.word	0x03d09000

3418691c <RCCEx_GetI3CCLKFreq>:
3418691c:	b538      	push	{r3, r4, r5, lr}
3418691e:	2307      	movs	r3, #7
34186920:	4a46      	ldr	r2, [pc, #280]	@ (34186a3c <RCCEx_GetI3CCLKFreq+0x120>)
34186922:	f3c0 2104 	ubfx	r1, r0, #8, #5
34186926:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
3418692a:	408b      	lsls	r3, r1
3418692c:	402b      	ands	r3, r5
3418692e:	4c44      	ldr	r4, [pc, #272]	@ (34186a40 <RCCEx_GetI3CCLKFreq+0x124>)
34186930:	40cb      	lsrs	r3, r1
34186932:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186936:	42a0      	cmp	r0, r4
34186938:	d062      	beq.n	34186a00 <RCCEx_GetI3CCLKFreq+0xe4>
3418693a:	d81b      	bhi.n	34186974 <RCCEx_GetI3CCLKFreq+0x58>
3418693c:	4b41      	ldr	r3, [pc, #260]	@ (34186a44 <RCCEx_GetI3CCLKFreq+0x128>)
3418693e:	4298      	cmp	r0, r3
34186940:	d05a      	beq.n	341869f8 <RCCEx_GetI3CCLKFreq+0xdc>
34186942:	d831      	bhi.n	341869a8 <RCCEx_GetI3CCLKFreq+0x8c>
34186944:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186948:	4298      	cmp	r0, r3
3418694a:	d007      	beq.n	3418695c <RCCEx_GetI3CCLKFreq+0x40>
3418694c:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34186950:	4298      	cmp	r0, r3
34186952:	d051      	beq.n	341869f8 <RCCEx_GetI3CCLKFreq+0xdc>
34186954:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186958:	4298      	cmp	r0, r3
3418695a:	d114      	bne.n	34186986 <RCCEx_GetI3CCLKFreq+0x6a>
3418695c:	f7fc fdce 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186960:	4b36      	ldr	r3, [pc, #216]	@ (34186a3c <RCCEx_GetI3CCLKFreq+0x120>)
34186962:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186964:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186966:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418696a:	f003 0307 	and.w	r3, r3, #7
3418696e:	40d0      	lsrs	r0, r2
34186970:	40d8      	lsrs	r0, r3
34186972:	bd38      	pop	{r3, r4, r5, pc}
34186974:	4b34      	ldr	r3, [pc, #208]	@ (34186a48 <RCCEx_GetI3CCLKFreq+0x12c>)
34186976:	4298      	cmp	r0, r3
34186978:	d00f      	beq.n	3418699a <RCCEx_GetI3CCLKFreq+0x7e>
3418697a:	d906      	bls.n	3418698a <RCCEx_GetI3CCLKFreq+0x6e>
3418697c:	4b33      	ldr	r3, [pc, #204]	@ (34186a4c <RCCEx_GetI3CCLKFreq+0x130>)
3418697e:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186982:	4298      	cmp	r0, r3
34186984:	d02e      	beq.n	341869e4 <RCCEx_GetI3CCLKFreq+0xc8>
34186986:	2000      	movs	r0, #0
34186988:	bd38      	pop	{r3, r4, r5, pc}
3418698a:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418698e:	4298      	cmp	r0, r3
34186990:	d036      	beq.n	34186a00 <RCCEx_GetI3CCLKFreq+0xe4>
34186992:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34186996:	4298      	cmp	r0, r3
34186998:	d1f5      	bne.n	34186986 <RCCEx_GetI3CCLKFreq+0x6a>
3418699a:	4b28      	ldr	r3, [pc, #160]	@ (34186a3c <RCCEx_GetI3CCLKFreq+0x120>)
3418699c:	6858      	ldr	r0, [r3, #4]
3418699e:	f010 0004 	ands.w	r0, r0, #4
341869a2:	bf18      	it	ne
341869a4:	482a      	ldrne	r0, [pc, #168]	@ (34186a50 <RCCEx_GetI3CCLKFreq+0x134>)
341869a6:	bd38      	pop	{r3, r4, r5, pc}
341869a8:	4b2a      	ldr	r3, [pc, #168]	@ (34186a54 <RCCEx_GetI3CCLKFreq+0x138>)
341869aa:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341869ae:	4298      	cmp	r0, r3
341869b0:	d1e9      	bne.n	34186986 <RCCEx_GetI3CCLKFreq+0x6a>
341869b2:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
341869b6:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
341869ba:	d0da      	beq.n	34186972 <RCCEx_GetI3CCLKFreq+0x56>
341869bc:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
341869c0:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
341869c4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341869c8:	f3c0 4007 	ubfx	r0, r0, #16, #8
341869cc:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341869d0:	f100 0401 	add.w	r4, r0, #1
341869d4:	d02c      	beq.n	34186a30 <RCCEx_GetI3CCLKFreq+0x114>
341869d6:	d823      	bhi.n	34186a20 <RCCEx_GetI3CCLKFreq+0x104>
341869d8:	b1eb      	cbz	r3, 34186a16 <RCCEx_GetI3CCLKFreq+0xfa>
341869da:	f7fe fecf 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
341869de:	fbb0 f0f4 	udiv	r0, r0, r4
341869e2:	bd38      	pop	{r3, r4, r5, pc}
341869e4:	6850      	ldr	r0, [r2, #4]
341869e6:	f010 0008 	ands.w	r0, r0, #8
341869ea:	d0c2      	beq.n	34186972 <RCCEx_GetI3CCLKFreq+0x56>
341869ec:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341869ee:	481a      	ldr	r0, [pc, #104]	@ (34186a58 <RCCEx_GetI3CCLKFreq+0x13c>)
341869f0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341869f4:	40d8      	lsrs	r0, r3
341869f6:	bd38      	pop	{r3, r4, r5, pc}
341869f8:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341869fc:	f7ff b8ec 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186a00:	4b0e      	ldr	r3, [pc, #56]	@ (34186a3c <RCCEx_GetI3CCLKFreq+0x120>)
34186a02:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186a06:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186a0a:	d0b2      	beq.n	34186972 <RCCEx_GetI3CCLKFreq+0x56>
34186a0c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186a10:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186a14:	e7d6      	b.n	341869c4 <RCCEx_GetI3CCLKFreq+0xa8>
34186a16:	f7fe fdf7 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34186a1a:	fbb0 f0f4 	udiv	r0, r0, r4
34186a1e:	bd38      	pop	{r3, r4, r5, pc}
34186a20:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186a24:	d1af      	bne.n	34186986 <RCCEx_GetI3CCLKFreq+0x6a>
34186a26:	f7ff f81d 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34186a2a:	fbb0 f0f4 	udiv	r0, r0, r4
34186a2e:	bd38      	pop	{r3, r4, r5, pc}
34186a30:	f7fe ff5e 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34186a34:	fbb0 f0f4 	udiv	r0, r0, r4
34186a38:	bd38      	pop	{r3, r4, r5, pc}
34186a3a:	bf00      	nop
34186a3c:	56028000 	.word	0x56028000
34186a40:	0703100c 	.word	0x0703100c
34186a44:	0701140c 	.word	0x0701140c
34186a48:	0704140c 	.word	0x0704140c
34186a4c:	0705100c 	.word	0x0705100c
34186a50:	003d0900 	.word	0x003d0900
34186a54:	0702100c 	.word	0x0702100c
34186a58:	03d09000 	.word	0x03d09000

34186a5c <RCCEx_GetSDMMCCLKFreq>:
34186a5c:	b538      	push	{r3, r4, r5, lr}
34186a5e:	2303      	movs	r3, #3
34186a60:	4c33      	ldr	r4, [pc, #204]	@ (34186b30 <RCCEx_GetSDMMCCLKFreq+0xd4>)
34186a62:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186a66:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
34186a6a:	4093      	lsls	r3, r2
34186a6c:	402b      	ands	r3, r5
34186a6e:	4931      	ldr	r1, [pc, #196]	@ (34186b34 <RCCEx_GetSDMMCCLKFreq+0xd8>)
34186a70:	40d3      	lsrs	r3, r2
34186a72:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186a76:	4288      	cmp	r0, r1
34186a78:	d015      	beq.n	34186aa6 <RCCEx_GetSDMMCCLKFreq+0x4a>
34186a7a:	d80b      	bhi.n	34186a94 <RCCEx_GetSDMMCCLKFreq+0x38>
34186a7c:	4b2e      	ldr	r3, [pc, #184]	@ (34186b38 <RCCEx_GetSDMMCCLKFreq+0xdc>)
34186a7e:	4298      	cmp	r0, r3
34186a80:	d026      	beq.n	34186ad0 <RCCEx_GetSDMMCCLKFreq+0x74>
34186a82:	d822      	bhi.n	34186aca <RCCEx_GetSDMMCCLKFreq+0x6e>
34186a84:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186a88:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186a8c:	4298      	cmp	r0, r3
34186a8e:	d015      	beq.n	34186abc <RCCEx_GetSDMMCCLKFreq+0x60>
34186a90:	2000      	movs	r0, #0
34186a92:	bd38      	pop	{r3, r4, r5, pc}
34186a94:	4b29      	ldr	r3, [pc, #164]	@ (34186b3c <RCCEx_GetSDMMCCLKFreq+0xe0>)
34186a96:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186a9a:	429a      	cmp	r2, r3
34186a9c:	d01c      	beq.n	34186ad8 <RCCEx_GetSDMMCCLKFreq+0x7c>
34186a9e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186aa2:	4298      	cmp	r0, r3
34186aa4:	d1f4      	bne.n	34186a90 <RCCEx_GetSDMMCCLKFreq+0x34>
34186aa6:	4b22      	ldr	r3, [pc, #136]	@ (34186b30 <RCCEx_GetSDMMCCLKFreq+0xd4>)
34186aa8:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186aac:	f010 0008 	ands.w	r0, r0, #8
34186ab0:	d0ef      	beq.n	34186a92 <RCCEx_GetSDMMCCLKFreq+0x36>
34186ab2:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
34186ab6:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
34186aba:	e016      	b.n	34186aea <RCCEx_GetSDMMCCLKFreq+0x8e>
34186abc:	f7fc fd1e 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186ac0:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186ac2:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186ac6:	40d8      	lsrs	r0, r3
34186ac8:	bd38      	pop	{r3, r4, r5, pc}
34186aca:	4b1d      	ldr	r3, [pc, #116]	@ (34186b40 <RCCEx_GetSDMMCCLKFreq+0xe4>)
34186acc:	4298      	cmp	r0, r3
34186ace:	d1df      	bne.n	34186a90 <RCCEx_GetSDMMCCLKFreq+0x34>
34186ad0:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186ad4:	f7ff b880 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186ad8:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186adc:	f010 0010 	ands.w	r0, r0, #16
34186ae0:	d0d7      	beq.n	34186a92 <RCCEx_GetSDMMCCLKFreq+0x36>
34186ae2:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
34186ae6:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
34186aea:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186aee:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186af2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186af6:	f100 0401 	add.w	r4, r0, #1
34186afa:	d013      	beq.n	34186b24 <RCCEx_GetSDMMCCLKFreq+0xc8>
34186afc:	d805      	bhi.n	34186b0a <RCCEx_GetSDMMCCLKFreq+0xae>
34186afe:	b163      	cbz	r3, 34186b1a <RCCEx_GetSDMMCCLKFreq+0xbe>
34186b00:	f7fe fe3c 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34186b04:	fbb0 f0f4 	udiv	r0, r0, r4
34186b08:	bd38      	pop	{r3, r4, r5, pc}
34186b0a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186b0e:	d1bf      	bne.n	34186a90 <RCCEx_GetSDMMCCLKFreq+0x34>
34186b10:	f7fe ffa8 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34186b14:	fbb0 f0f4 	udiv	r0, r0, r4
34186b18:	bd38      	pop	{r3, r4, r5, pc}
34186b1a:	f7fe fd75 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34186b1e:	fbb0 f0f4 	udiv	r0, r0, r4
34186b22:	bd38      	pop	{r3, r4, r5, pc}
34186b24:	f7fe fee4 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34186b28:	fbb0 f0f4 	udiv	r0, r0, r4
34186b2c:	bd38      	pop	{r3, r4, r5, pc}
34186b2e:	bf00      	nop
34186b30:	56028000 	.word	0x56028000
34186b34:	0302001c 	.word	0x0302001c
34186b38:	0301001c 	.word	0x0301001c
34186b3c:	0303001c 	.word	0x0303001c
34186b40:	0301041c 	.word	0x0301041c

34186b44 <RCCEx_GetI2CCLKFreq>:
34186b44:	2307      	movs	r3, #7
34186b46:	4a5f      	ldr	r2, [pc, #380]	@ (34186cc4 <RCCEx_GetI2CCLKFreq+0x180>)
34186b48:	b510      	push	{r4, lr}
34186b4a:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
34186b4e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186b52:	4093      	lsls	r3, r2
34186b54:	4023      	ands	r3, r4
34186b56:	495c      	ldr	r1, [pc, #368]	@ (34186cc8 <RCCEx_GetI2CCLKFreq+0x184>)
34186b58:	40d3      	lsrs	r3, r2
34186b5a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186b5e:	4288      	cmp	r0, r1
34186b60:	d026      	beq.n	34186bb0 <RCCEx_GetI2CCLKFreq+0x6c>
34186b62:	d814      	bhi.n	34186b8e <RCCEx_GetI2CCLKFreq+0x4a>
34186b64:	4b59      	ldr	r3, [pc, #356]	@ (34186ccc <RCCEx_GetI2CCLKFreq+0x188>)
34186b66:	4298      	cmp	r0, r3
34186b68:	d06f      	beq.n	34186c4a <RCCEx_GetI2CCLKFreq+0x106>
34186b6a:	d843      	bhi.n	34186bf4 <RCCEx_GetI2CCLKFreq+0xb0>
34186b6c:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186b70:	4298      	cmp	r0, r3
34186b72:	d07a      	beq.n	34186c6a <RCCEx_GetI2CCLKFreq+0x126>
34186b74:	d864      	bhi.n	34186c40 <RCCEx_GetI2CCLKFreq+0xfc>
34186b76:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186b7a:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186b7e:	429a      	cmp	r2, r3
34186b80:	d073      	beq.n	34186c6a <RCCEx_GetI2CCLKFreq+0x126>
34186b82:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186b86:	4298      	cmp	r0, r3
34186b88:	d06f      	beq.n	34186c6a <RCCEx_GetI2CCLKFreq+0x126>
34186b8a:	2000      	movs	r0, #0
34186b8c:	bd10      	pop	{r4, pc}
34186b8e:	4b50      	ldr	r3, [pc, #320]	@ (34186cd0 <RCCEx_GetI2CCLKFreq+0x18c>)
34186b90:	4298      	cmp	r0, r3
34186b92:	d063      	beq.n	34186c5c <RCCEx_GetI2CCLKFreq+0x118>
34186b94:	d817      	bhi.n	34186bc6 <RCCEx_GetI2CCLKFreq+0x82>
34186b96:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186b9a:	4298      	cmp	r0, r3
34186b9c:	d008      	beq.n	34186bb0 <RCCEx_GetI2CCLKFreq+0x6c>
34186b9e:	d858      	bhi.n	34186c52 <RCCEx_GetI2CCLKFreq+0x10e>
34186ba0:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186ba4:	4298      	cmp	r0, r3
34186ba6:	d003      	beq.n	34186bb0 <RCCEx_GetI2CCLKFreq+0x6c>
34186ba8:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186bac:	4298      	cmp	r0, r3
34186bae:	d1ec      	bne.n	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186bb0:	4b44      	ldr	r3, [pc, #272]	@ (34186cc4 <RCCEx_GetI2CCLKFreq+0x180>)
34186bb2:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186bb6:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186bba:	d0e7      	beq.n	34186b8c <RCCEx_GetI2CCLKFreq+0x48>
34186bbc:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186bc0:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186bc4:	e02c      	b.n	34186c20 <RCCEx_GetI2CCLKFreq+0xdc>
34186bc6:	4b43      	ldr	r3, [pc, #268]	@ (34186cd4 <RCCEx_GetI2CCLKFreq+0x190>)
34186bc8:	4298      	cmp	r0, r3
34186bca:	d008      	beq.n	34186bde <RCCEx_GetI2CCLKFreq+0x9a>
34186bcc:	d859      	bhi.n	34186c82 <RCCEx_GetI2CCLKFreq+0x13e>
34186bce:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186bd2:	4298      	cmp	r0, r3
34186bd4:	d042      	beq.n	34186c5c <RCCEx_GetI2CCLKFreq+0x118>
34186bd6:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186bda:	4298      	cmp	r0, r3
34186bdc:	d1d5      	bne.n	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186bde:	4b39      	ldr	r3, [pc, #228]	@ (34186cc4 <RCCEx_GetI2CCLKFreq+0x180>)
34186be0:	6858      	ldr	r0, [r3, #4]
34186be2:	f010 0008 	ands.w	r0, r0, #8
34186be6:	d0d1      	beq.n	34186b8c <RCCEx_GetI2CCLKFreq+0x48>
34186be8:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34186bea:	483b      	ldr	r0, [pc, #236]	@ (34186cd8 <RCCEx_GetI2CCLKFreq+0x194>)
34186bec:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186bf0:	40d8      	lsrs	r0, r3
34186bf2:	bd10      	pop	{r4, pc}
34186bf4:	4b39      	ldr	r3, [pc, #228]	@ (34186cdc <RCCEx_GetI2CCLKFreq+0x198>)
34186bf6:	4298      	cmp	r0, r3
34186bf8:	d008      	beq.n	34186c0c <RCCEx_GetI2CCLKFreq+0xc8>
34186bfa:	d849      	bhi.n	34186c90 <RCCEx_GetI2CCLKFreq+0x14c>
34186bfc:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34186c00:	4298      	cmp	r0, r3
34186c02:	d022      	beq.n	34186c4a <RCCEx_GetI2CCLKFreq+0x106>
34186c04:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186c08:	4298      	cmp	r0, r3
34186c0a:	d1be      	bne.n	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186c0c:	4b2d      	ldr	r3, [pc, #180]	@ (34186cc4 <RCCEx_GetI2CCLKFreq+0x180>)
34186c0e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186c12:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34186c16:	d0b9      	beq.n	34186b8c <RCCEx_GetI2CCLKFreq+0x48>
34186c18:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34186c1c:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34186c20:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186c24:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186c28:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186c2c:	f100 0401 	add.w	r4, r0, #1
34186c30:	d043      	beq.n	34186cba <RCCEx_GetI2CCLKFreq+0x176>
34186c32:	d839      	bhi.n	34186ca8 <RCCEx_GetI2CCLKFreq+0x164>
34186c34:	b39b      	cbz	r3, 34186c9e <RCCEx_GetI2CCLKFreq+0x15a>
34186c36:	f7fe fda1 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34186c3a:	fbb0 f0f4 	udiv	r0, r0, r4
34186c3e:	bd10      	pop	{r4, pc}
34186c40:	4b27      	ldr	r3, [pc, #156]	@ (34186ce0 <RCCEx_GetI2CCLKFreq+0x19c>)
34186c42:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186c46:	4298      	cmp	r0, r3
34186c48:	d19f      	bne.n	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186c4a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c4e:	f7fe bfc3 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186c52:	4b24      	ldr	r3, [pc, #144]	@ (34186ce4 <RCCEx_GetI2CCLKFreq+0x1a0>)
34186c54:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186c58:	4298      	cmp	r0, r3
34186c5a:	d196      	bne.n	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186c5c:	4b19      	ldr	r3, [pc, #100]	@ (34186cc4 <RCCEx_GetI2CCLKFreq+0x180>)
34186c5e:	6858      	ldr	r0, [r3, #4]
34186c60:	f010 0004 	ands.w	r0, r0, #4
34186c64:	bf18      	it	ne
34186c66:	4820      	ldrne	r0, [pc, #128]	@ (34186ce8 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186c68:	bd10      	pop	{r4, pc}
34186c6a:	f7fc fc47 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186c6e:	4b15      	ldr	r3, [pc, #84]	@ (34186cc4 <RCCEx_GetI2CCLKFreq+0x180>)
34186c70:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186c72:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186c74:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186c78:	f003 0307 	and.w	r3, r3, #7
34186c7c:	40d0      	lsrs	r0, r2
34186c7e:	40d8      	lsrs	r0, r3
34186c80:	bd10      	pop	{r4, pc}
34186c82:	4b1a      	ldr	r3, [pc, #104]	@ (34186cec <RCCEx_GetI2CCLKFreq+0x1a8>)
34186c84:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186c88:	4298      	cmp	r0, r3
34186c8a:	f47f af7e 	bne.w	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186c8e:	e7a6      	b.n	34186bde <RCCEx_GetI2CCLKFreq+0x9a>
34186c90:	4b17      	ldr	r3, [pc, #92]	@ (34186cf0 <RCCEx_GetI2CCLKFreq+0x1ac>)
34186c92:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186c96:	4298      	cmp	r0, r3
34186c98:	f47f af77 	bne.w	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186c9c:	e7b6      	b.n	34186c0c <RCCEx_GetI2CCLKFreq+0xc8>
34186c9e:	f7fe fcb3 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34186ca2:	fbb0 f0f4 	udiv	r0, r0, r4
34186ca6:	bd10      	pop	{r4, pc}
34186ca8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186cac:	f47f af6d 	bne.w	34186b8a <RCCEx_GetI2CCLKFreq+0x46>
34186cb0:	f7fe fed8 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34186cb4:	fbb0 f0f4 	udiv	r0, r0, r4
34186cb8:	bd10      	pop	{r4, pc}
34186cba:	f7fe fe19 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34186cbe:	fbb0 f0f4 	udiv	r0, r0, r4
34186cc2:	bd10      	pop	{r4, pc}
34186cc4:	56028000 	.word	0x56028000
34186cc8:	0703000c 	.word	0x0703000c
34186ccc:	0701080c 	.word	0x0701080c
34186cd0:	0704080c 	.word	0x0704080c
34186cd4:	0705040c 	.word	0x0705040c
34186cd8:	03d09000 	.word	0x03d09000
34186cdc:	0702040c 	.word	0x0702040c
34186ce0:	0701000c 	.word	0x0701000c
34186ce4:	0704000c 	.word	0x0704000c
34186ce8:	003d0900 	.word	0x003d0900
34186cec:	0705080c 	.word	0x0705080c
34186cf0:	0702080c 	.word	0x0702080c

34186cf4 <RCCEx_GetLPTIMCLKFreq>:
34186cf4:	b538      	push	{r3, r4, r5, lr}
34186cf6:	2307      	movs	r3, #7
34186cf8:	4c73      	ldr	r4, [pc, #460]	@ (34186ec8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186cfa:	f3c0 2204 	ubfx	r2, r0, #8, #5
34186cfe:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
34186d02:	4093      	lsls	r3, r2
34186d04:	402b      	ands	r3, r5
34186d06:	4971      	ldr	r1, [pc, #452]	@ (34186ecc <RCCEx_GetLPTIMCLKFreq+0x1d8>)
34186d08:	40d3      	lsrs	r3, r2
34186d0a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186d0e:	4288      	cmp	r0, r1
34186d10:	d02e      	beq.n	34186d70 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186d12:	d812      	bhi.n	34186d3a <RCCEx_GetLPTIMCLKFreq+0x46>
34186d14:	4b6e      	ldr	r3, [pc, #440]	@ (34186ed0 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
34186d16:	4298      	cmp	r0, r3
34186d18:	d076      	beq.n	34186e08 <RCCEx_GetLPTIMCLKFreq+0x114>
34186d1a:	d846      	bhi.n	34186daa <RCCEx_GetLPTIMCLKFreq+0xb6>
34186d1c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186d20:	4298      	cmp	r0, r3
34186d22:	d17d      	bne.n	34186e20 <RCCEx_GetLPTIMCLKFreq+0x12c>
34186d24:	f7fc fbea 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186d28:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186d2a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186d2c:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186d30:	40d0      	lsrs	r0, r2
34186d32:	f003 0307 	and.w	r3, r3, #7
34186d36:	40d8      	lsrs	r0, r3
34186d38:	bd38      	pop	{r3, r4, r5, pc}
34186d3a:	4b66      	ldr	r3, [pc, #408]	@ (34186ed4 <RCCEx_GetLPTIMCLKFreq+0x1e0>)
34186d3c:	4298      	cmp	r0, r3
34186d3e:	f000 809a 	beq.w	34186e76 <RCCEx_GetLPTIMCLKFreq+0x182>
34186d42:	d846      	bhi.n	34186dd2 <RCCEx_GetLPTIMCLKFreq+0xde>
34186d44:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186d48:	4298      	cmp	r0, r3
34186d4a:	f000 808e 	beq.w	34186e6a <RCCEx_GetLPTIMCLKFreq+0x176>
34186d4e:	f200 8081 	bhi.w	34186e54 <RCCEx_GetLPTIMCLKFreq+0x160>
34186d52:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186d56:	4298      	cmp	r0, r3
34186d58:	f000 8087 	beq.w	34186e6a <RCCEx_GetLPTIMCLKFreq+0x176>
34186d5c:	f200 809c 	bhi.w	34186e98 <RCCEx_GetLPTIMCLKFreq+0x1a4>
34186d60:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186d64:	4298      	cmp	r0, r3
34186d66:	d003      	beq.n	34186d70 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186d68:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186d6c:	4298      	cmp	r0, r3
34186d6e:	d13f      	bne.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186d70:	4b55      	ldr	r3, [pc, #340]	@ (34186ec8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186d72:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34186d76:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186d7a:	d0dd      	beq.n	34186d38 <RCCEx_GetLPTIMCLKFreq+0x44>
34186d7c:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186d80:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34186d84:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186d88:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186d8c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186d90:	f100 0401 	add.w	r4, r0, #1
34186d94:	f000 8092 	beq.w	34186ebc <RCCEx_GetLPTIMCLKFreq+0x1c8>
34186d98:	d876      	bhi.n	34186e88 <RCCEx_GetLPTIMCLKFreq+0x194>
34186d9a:	2b00      	cmp	r3, #0
34186d9c:	f000 8089 	beq.w	34186eb2 <RCCEx_GetLPTIMCLKFreq+0x1be>
34186da0:	f7fe fcec 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34186da4:	fbb0 f0f4 	udiv	r0, r0, r4
34186da8:	bd38      	pop	{r3, r4, r5, pc}
34186daa:	4b4b      	ldr	r3, [pc, #300]	@ (34186ed8 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
34186dac:	4298      	cmp	r0, r3
34186dae:	d00c      	beq.n	34186dca <RCCEx_GetLPTIMCLKFreq+0xd6>
34186db0:	d920      	bls.n	34186df4 <RCCEx_GetLPTIMCLKFreq+0x100>
34186db2:	4b4a      	ldr	r3, [pc, #296]	@ (34186edc <RCCEx_GetLPTIMCLKFreq+0x1e8>)
34186db4:	4298      	cmp	r0, r3
34186db6:	d0db      	beq.n	34186d70 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186db8:	d872      	bhi.n	34186ea0 <RCCEx_GetLPTIMCLKFreq+0x1ac>
34186dba:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186dbe:	4298      	cmp	r0, r3
34186dc0:	d003      	beq.n	34186dca <RCCEx_GetLPTIMCLKFreq+0xd6>
34186dc2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186dc6:	4298      	cmp	r0, r3
34186dc8:	d112      	bne.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186dca:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34186dce:	f7fe bf03 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186dd2:	4b43      	ldr	r3, [pc, #268]	@ (34186ee0 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
34186dd4:	4298      	cmp	r0, r3
34186dd6:	d035      	beq.n	34186e44 <RCCEx_GetLPTIMCLKFreq+0x150>
34186dd8:	d82b      	bhi.n	34186e32 <RCCEx_GetLPTIMCLKFreq+0x13e>
34186dda:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186dde:	4298      	cmp	r0, r3
34186de0:	d049      	beq.n	34186e76 <RCCEx_GetLPTIMCLKFreq+0x182>
34186de2:	d862      	bhi.n	34186eaa <RCCEx_GetLPTIMCLKFreq+0x1b6>
34186de4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186de8:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186dec:	4298      	cmp	r0, r3
34186dee:	d042      	beq.n	34186e76 <RCCEx_GetLPTIMCLKFreq+0x182>
34186df0:	2000      	movs	r0, #0
34186df2:	bd38      	pop	{r3, r4, r5, pc}
34186df4:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34186df8:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186dfc:	429a      	cmp	r2, r3
34186dfe:	d0e4      	beq.n	34186dca <RCCEx_GetLPTIMCLKFreq+0xd6>
34186e00:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34186e04:	4298      	cmp	r0, r3
34186e06:	d1f3      	bne.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e08:	f7fc fb78 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186e0c:	4b2e      	ldr	r3, [pc, #184]	@ (34186ec8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186e0e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186e10:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186e12:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186e16:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186e1a:	40d0      	lsrs	r0, r2
34186e1c:	40d8      	lsrs	r0, r3
34186e1e:	bd38      	pop	{r3, r4, r5, pc}
34186e20:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186e24:	4298      	cmp	r0, r3
34186e26:	d0ef      	beq.n	34186e08 <RCCEx_GetLPTIMCLKFreq+0x114>
34186e28:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186e2c:	4298      	cmp	r0, r3
34186e2e:	d0eb      	beq.n	34186e08 <RCCEx_GetLPTIMCLKFreq+0x114>
34186e30:	e7de      	b.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e32:	4b2c      	ldr	r3, [pc, #176]	@ (34186ee4 <RCCEx_GetLPTIMCLKFreq+0x1f0>)
34186e34:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186e38:	429a      	cmp	r2, r3
34186e3a:	d003      	beq.n	34186e44 <RCCEx_GetLPTIMCLKFreq+0x150>
34186e3c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186e40:	4298      	cmp	r0, r3
34186e42:	d1d5      	bne.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e44:	f7fc fb5a 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186e48:	4b1f      	ldr	r3, [pc, #124]	@ (34186ec8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186e4a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186e4c:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186e50:	40d8      	lsrs	r0, r3
34186e52:	bd38      	pop	{r3, r4, r5, pc}
34186e54:	4b24      	ldr	r3, [pc, #144]	@ (34186ee8 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
34186e56:	4298      	cmp	r0, r3
34186e58:	d007      	beq.n	34186e6a <RCCEx_GetLPTIMCLKFreq+0x176>
34186e5a:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
34186e5e:	4298      	cmp	r0, r3
34186e60:	d009      	beq.n	34186e76 <RCCEx_GetLPTIMCLKFreq+0x182>
34186e62:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34186e66:	4298      	cmp	r0, r3
34186e68:	d1c2      	bne.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e6a:	4b17      	ldr	r3, [pc, #92]	@ (34186ec8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186e6c:	6858      	ldr	r0, [r3, #4]
34186e6e:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186e72:	03c0      	lsls	r0, r0, #15
34186e74:	bd38      	pop	{r3, r4, r5, pc}
34186e76:	4b14      	ldr	r3, [pc, #80]	@ (34186ec8 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186e78:	685b      	ldr	r3, [r3, #4]
34186e7a:	f013 0f01 	tst.w	r3, #1
34186e7e:	bf14      	ite	ne
34186e80:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34186e84:	2000      	moveq	r0, #0
34186e86:	bd38      	pop	{r3, r4, r5, pc}
34186e88:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186e8c:	d1b0      	bne.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186e8e:	f7fe fde9 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34186e92:	fbb0 f0f4 	udiv	r0, r0, r4
34186e96:	bd38      	pop	{r3, r4, r5, pc}
34186e98:	4b14      	ldr	r3, [pc, #80]	@ (34186eec <RCCEx_GetLPTIMCLKFreq+0x1f8>)
34186e9a:	4298      	cmp	r0, r3
34186e9c:	d0e5      	beq.n	34186e6a <RCCEx_GetLPTIMCLKFreq+0x176>
34186e9e:	e7a7      	b.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186ea0:	4b13      	ldr	r3, [pc, #76]	@ (34186ef0 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
34186ea2:	4298      	cmp	r0, r3
34186ea4:	f43f af64 	beq.w	34186d70 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186ea8:	e7a2      	b.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186eaa:	4b12      	ldr	r3, [pc, #72]	@ (34186ef4 <RCCEx_GetLPTIMCLKFreq+0x200>)
34186eac:	4298      	cmp	r0, r3
34186eae:	d0c9      	beq.n	34186e44 <RCCEx_GetLPTIMCLKFreq+0x150>
34186eb0:	e79e      	b.n	34186df0 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186eb2:	f7fe fba9 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34186eb6:	fbb0 f0f4 	udiv	r0, r0, r4
34186eba:	bd38      	pop	{r3, r4, r5, pc}
34186ebc:	f7fe fd18 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34186ec0:	fbb0 f0f4 	udiv	r0, r0, r4
34186ec4:	bd38      	pop	{r3, r4, r5, pc}
34186ec6:	bf00      	nop
34186ec8:	56028000 	.word	0x56028000
34186ecc:	0702102c 	.word	0x0702102c
34186ed0:	0700142c 	.word	0x0700142c
34186ed4:	07040c2c 	.word	0x07040c2c
34186ed8:	0701102c 	.word	0x0701102c
34186edc:	0702082c 	.word	0x0702082c
34186ee0:	07050c2c 	.word	0x07050c2c
34186ee4:	0705102c 	.word	0x0705102c
34186ee8:	0703182c 	.word	0x0703182c
34186eec:	07030c2c 	.word	0x07030c2c
34186ef0:	07020c2c 	.word	0x07020c2c
34186ef4:	0705082c 	.word	0x0705082c

34186ef8 <HAL_RCCEx_GetPeriphCLKFreq>:
34186ef8:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
34186efc:	430b      	orrs	r3, r1
34186efe:	f000 840d 	beq.w	3418771c <HAL_RCCEx_GetPeriphCLKFreq+0x824>
34186f02:	4bc2      	ldr	r3, [pc, #776]	@ (3418720c <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
34186f04:	4298      	cmp	r0, r3
34186f06:	f171 0300 	sbcs.w	r3, r1, #0
34186f0a:	d333      	bcc.n	34186f74 <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
34186f0c:	2300      	movs	r3, #0
34186f0e:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
34186f12:	4291      	cmp	r1, r2
34186f14:	bf08      	it	eq
34186f16:	4298      	cmpeq	r0, r3
34186f18:	f000 8357 	beq.w	341875ca <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
34186f1c:	4283      	cmp	r3, r0
34186f1e:	418a      	sbcs	r2, r1
34186f20:	d374      	bcc.n	3418700c <HAL_RCCEx_GetPeriphCLKFreq+0x114>
34186f22:	2210      	movs	r2, #16
34186f24:	4291      	cmp	r1, r2
34186f26:	bf08      	it	eq
34186f28:	4298      	cmpeq	r0, r3
34186f2a:	f000 83f4 	beq.w	34187716 <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
34186f2e:	4283      	cmp	r3, r0
34186f30:	418a      	sbcs	r2, r1
34186f32:	f080 80d2 	bcs.w	341870da <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
34186f36:	f44f 7200 	mov.w	r2, #512	@ 0x200
34186f3a:	4291      	cmp	r1, r2
34186f3c:	bf08      	it	eq
34186f3e:	4298      	cmpeq	r0, r3
34186f40:	f000 83f7 	beq.w	34187732 <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
34186f44:	4283      	cmp	r3, r0
34186f46:	418a      	sbcs	r2, r1
34186f48:	f0c0 81b6 	bcc.w	341872b8 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
34186f4c:	2940      	cmp	r1, #64	@ 0x40
34186f4e:	bf08      	it	eq
34186f50:	4298      	cmpeq	r0, r3
34186f52:	f000 814d 	beq.w	341871f0 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
34186f56:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
34186f5a:	bf08      	it	eq
34186f5c:	4298      	cmpeq	r0, r3
34186f5e:	f000 8376 	beq.w	3418764e <HAL_RCCEx_GetPeriphCLKFreq+0x756>
34186f62:	2300      	movs	r3, #0
34186f64:	2920      	cmp	r1, #32
34186f66:	bf08      	it	eq
34186f68:	4298      	cmpeq	r0, r3
34186f6a:	f040 83e9 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186f6e:	48a8      	ldr	r0, [pc, #672]	@ (34187210 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186f70:	f7ff baa8 	b.w	341864c4 <RCCEx_GetSPICLKFreq>
34186f74:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
34186f78:	430b      	orrs	r3, r1
34186f7a:	f000 8399 	beq.w	341876b0 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
34186f7e:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
34186f82:	f171 0300 	sbcs.w	r3, r1, #0
34186f86:	b510      	push	{r4, lr}
34186f88:	d26b      	bcs.n	34187062 <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
34186f8a:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
34186f8e:	430b      	orrs	r3, r1
34186f90:	f000 8391 	beq.w	341876b6 <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
34186f94:	f240 2301 	movw	r3, #513	@ 0x201
34186f98:	4298      	cmp	r0, r3
34186f9a:	f171 0300 	sbcs.w	r3, r1, #0
34186f9e:	f0c0 808a 	bcc.w	341870b6 <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
34186fa2:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
34186fa6:	430b      	orrs	r3, r1
34186fa8:	f000 8349 	beq.w	3418763e <HAL_RCCEx_GetPeriphCLKFreq+0x746>
34186fac:	f242 0301 	movw	r3, #8193	@ 0x2001
34186fb0:	4298      	cmp	r0, r3
34186fb2:	f171 0300 	sbcs.w	r3, r1, #0
34186fb6:	f080 815d 	bcs.w	34187274 <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
34186fba:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
34186fbe:	430b      	orrs	r3, r1
34186fc0:	f000 8144 	beq.w	3418724c <HAL_RCCEx_GetPeriphCLKFreq+0x354>
34186fc4:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
34186fc8:	430b      	orrs	r3, r1
34186fca:	f000 8333 	beq.w	34187634 <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
34186fce:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
34186fd2:	4308      	orrs	r0, r1
34186fd4:	bf18      	it	ne
34186fd6:	2000      	movne	r0, #0
34186fd8:	d117      	bne.n	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186fda:	4c8e      	ldr	r4, [pc, #568]	@ (34187214 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186fdc:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
34186fe0:	f003 0303 	and.w	r3, r3, #3
34186fe4:	2b02      	cmp	r3, #2
34186fe6:	f000 84ba 	beq.w	3418795e <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
34186fea:	2b03      	cmp	r3, #3
34186fec:	f000 8496 	beq.w	3418791c <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
34186ff0:	2b01      	cmp	r3, #1
34186ff2:	f000 80d9 	beq.w	341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186ff6:	f7fc fa81 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34186ffa:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186ffc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186ffe:	f3c2 5202 	ubfx	r2, r2, #20, #3
34187002:	40d0      	lsrs	r0, r2
34187004:	f003 0307 	and.w	r3, r3, #7
34187008:	40d8      	lsrs	r0, r3
3418700a:	bd10      	pop	{r4, pc}
3418700c:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
34187010:	4291      	cmp	r1, r2
34187012:	bf08      	it	eq
34187014:	4298      	cmpeq	r0, r3
34187016:	f000 836b 	beq.w	341876f0 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
3418701a:	4283      	cmp	r3, r0
3418701c:	418a      	sbcs	r2, r1
3418701e:	d379      	bcc.n	34187114 <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
34187020:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
34187024:	4291      	cmp	r1, r2
34187026:	bf08      	it	eq
34187028:	4298      	cmpeq	r0, r3
3418702a:	f000 830d 	beq.w	34187648 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
3418702e:	4283      	cmp	r3, r0
34187030:	418a      	sbcs	r2, r1
34187032:	f0c0 815d 	bcc.w	341872f0 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
34187036:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
3418703a:	bf08      	it	eq
3418703c:	4298      	cmpeq	r0, r3
3418703e:	f000 80da 	beq.w	341871f6 <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
34187042:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
34187046:	bf08      	it	eq
34187048:	4298      	cmpeq	r0, r3
3418704a:	f000 836a 	beq.w	34187722 <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
3418704e:	2300      	movs	r3, #0
34187050:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
34187054:	bf08      	it	eq
34187056:	4298      	cmpeq	r0, r3
34187058:	f040 8372 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418705c:	486e      	ldr	r0, [pc, #440]	@ (34187218 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
3418705e:	f7fe bfc5 	b.w	34185fec <RCCEx_GetUSARTCLKFreq>
34187062:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
34187066:	430b      	orrs	r3, r1
34187068:	f000 8301 	beq.w	3418766e <HAL_RCCEx_GetPeriphCLKFreq+0x776>
3418706c:	4b6b      	ldr	r3, [pc, #428]	@ (3418721c <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
3418706e:	4298      	cmp	r0, r3
34187070:	f171 0300 	sbcs.w	r3, r1, #0
34187074:	d26e      	bcs.n	34187154 <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
34187076:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
3418707a:	430b      	orrs	r3, r1
3418707c:	f000 82a0 	beq.w	341875c0 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
34187080:	4b67      	ldr	r3, [pc, #412]	@ (34187220 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
34187082:	4298      	cmp	r0, r3
34187084:	f171 0300 	sbcs.w	r3, r1, #0
34187088:	f080 8105 	bcs.w	34187296 <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
3418708c:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
34187090:	430b      	orrs	r3, r1
34187092:	f000 80b3 	beq.w	341871fc <HAL_RCCEx_GetPeriphCLKFreq+0x304>
34187096:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
3418709a:	430b      	orrs	r3, r1
3418709c:	f000 825f 	beq.w	3418755e <HAL_RCCEx_GetPeriphCLKFreq+0x666>
341870a0:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
341870a4:	4308      	orrs	r0, r1
341870a6:	bf18      	it	ne
341870a8:	2000      	movne	r0, #0
341870aa:	d1ae      	bne.n	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341870ac:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341870b0:	485c      	ldr	r0, [pc, #368]	@ (34187224 <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
341870b2:	f7ff bc33 	b.w	3418691c <RCCEx_GetI3CCLKFreq>
341870b6:	1e43      	subs	r3, r0, #1
341870b8:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
341870bc:	2b20      	cmp	r3, #32
341870be:	f172 0200 	sbcs.w	r2, r2, #0
341870c2:	f080 8630 	bcs.w	34187d26 <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
341870c6:	3801      	subs	r0, #1
341870c8:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
341870cc:	2b20      	cmp	r3, #32
341870ce:	f171 0100 	sbcs.w	r1, r1, #0
341870d2:	f0c0 811c 	bcc.w	3418730e <HAL_RCCEx_GetPeriphCLKFreq+0x416>
341870d6:	2000      	movs	r0, #0
341870d8:	bd10      	pop	{r4, pc}
341870da:	2202      	movs	r2, #2
341870dc:	4291      	cmp	r1, r2
341870de:	bf08      	it	eq
341870e0:	4298      	cmpeq	r0, r3
341870e2:	f000 82a4 	beq.w	3418762e <HAL_RCCEx_GetPeriphCLKFreq+0x736>
341870e6:	4283      	cmp	r3, r0
341870e8:	418a      	sbcs	r2, r1
341870ea:	f0c0 80f4 	bcc.w	341872d6 <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
341870ee:	4299      	cmp	r1, r3
341870f0:	bf08      	it	eq
341870f2:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
341870f6:	f000 8086 	beq.w	34187206 <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
341870fa:	2901      	cmp	r1, #1
341870fc:	bf08      	it	eq
341870fe:	4298      	cmpeq	r0, r3
34187100:	f000 82b0 	beq.w	34187664 <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
34187104:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
34187108:	4308      	orrs	r0, r1
3418710a:	f040 8319 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418710e:	4846      	ldr	r0, [pc, #280]	@ (34187228 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
34187110:	f7ff bca4 	b.w	34186a5c <RCCEx_GetSDMMCCLKFreq>
34187114:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
34187118:	4291      	cmp	r1, r2
3418711a:	bf08      	it	eq
3418711c:	4298      	cmpeq	r0, r3
3418711e:	f000 82f7 	beq.w	34187710 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
34187122:	4283      	cmp	r3, r0
34187124:	418a      	sbcs	r2, r1
34187126:	d354      	bcc.n	341871d2 <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
34187128:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
3418712c:	bf08      	it	eq
3418712e:	4298      	cmpeq	r0, r3
34187130:	d00d      	beq.n	3418714e <HAL_RCCEx_GetPeriphCLKFreq+0x256>
34187132:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
34187136:	bf08      	it	eq
34187138:	4298      	cmpeq	r0, r3
3418713a:	f040 8301 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
3418713e:	4a35      	ldr	r2, [pc, #212]	@ (34187214 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34187140:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34187144:	f3c3 6300 	ubfx	r3, r3, #24, #1
34187148:	2b00      	cmp	r3, #0
3418714a:	f040 82d7 	bne.w	341876fc <HAL_RCCEx_GetPeriphCLKFreq+0x804>
3418714e:	4837      	ldr	r0, [pc, #220]	@ (3418722c <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
34187150:	f7fe bed0 	b.w	34185ef4 <RCCEx_GetOTGPHYCLKFreq>
34187154:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
34187158:	430b      	orrs	r3, r1
3418715a:	f000 823c 	beq.w	341875d6 <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
3418715e:	4b34      	ldr	r3, [pc, #208]	@ (34187230 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
34187160:	4298      	cmp	r0, r3
34187162:	f171 0300 	sbcs.w	r3, r1, #0
34187166:	d223      	bcs.n	341871b0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
34187168:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
3418716c:	430b      	orrs	r3, r1
3418716e:	f000 81fb 	beq.w	34187568 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
34187172:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
34187176:	4308      	orrs	r0, r1
34187178:	bf18      	it	ne
3418717a:	2000      	movne	r0, #0
3418717c:	f47f af45 	bne.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187180:	4c24      	ldr	r4, [pc, #144]	@ (34187214 <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34187182:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34187186:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
3418718a:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
3418718e:	f000 8579 	beq.w	34187c84 <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
34187192:	f200 82fd 	bhi.w	34187790 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
34187196:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
3418719a:	f000 8539 	beq.w	34187c10 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
3418719e:	f200 84be 	bhi.w	34187b1e <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
341871a2:	2b00      	cmp	r3, #0
341871a4:	f000 857b 	beq.w	34187c9e <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
341871a8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341871ac:	f7fe bd14 	b.w	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341871b0:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
341871b4:	430b      	orrs	r3, r1
341871b6:	f000 8223 	beq.w	34187600 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
341871ba:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
341871be:	4308      	orrs	r0, r1
341871c0:	bf18      	it	ne
341871c2:	2000      	movne	r0, #0
341871c4:	f47f af21 	bne.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341871c8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341871cc:	4819      	ldr	r0, [pc, #100]	@ (34187234 <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
341871ce:	f7ff bae5 	b.w	3418679c <RCCEx_GetSAICLKFreq>
341871d2:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
341871d6:	bf08      	it	eq
341871d8:	4298      	cmpeq	r0, r3
341871da:	f000 81f9 	beq.w	341875d0 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
341871de:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
341871e2:	bf08      	it	eq
341871e4:	4298      	cmpeq	r0, r3
341871e6:	f040 82ab 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341871ea:	4813      	ldr	r0, [pc, #76]	@ (34187238 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
341871ec:	f7fe bdf8 	b.w	34185de0 <RCCEx_GetXSPICLKFreq>
341871f0:	4812      	ldr	r0, [pc, #72]	@ (3418723c <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
341871f2:	f7ff b967 	b.w	341864c4 <RCCEx_GetSPICLKFreq>
341871f6:	4812      	ldr	r0, [pc, #72]	@ (34187240 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
341871f8:	f7ff b82c 	b.w	34186254 <RCCEx_GetUARTCLKFreq>
341871fc:	4811      	ldr	r0, [pc, #68]	@ (34187244 <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
341871fe:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187202:	f7ff bd77 	b.w	34186cf4 <RCCEx_GetLPTIMCLKFreq>
34187206:	4810      	ldr	r0, [pc, #64]	@ (34187248 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
34187208:	f7ff bc28 	b.w	34186a5c <RCCEx_GetSDMMCCLKFreq>
3418720c:	20000001 	.word	0x20000001
34187210:	07001420 	.word	0x07001420
34187214:	56028000 	.word	0x56028000
34187218:	07001430 	.word	0x07001430
3418721c:	00800001 	.word	0x00800001
34187220:	00100001 	.word	0x00100001
34187224:	0700140c 	.word	0x0700140c
34187228:	0300001c 	.word	0x0300001c
3418722c:	03001414 	.word	0x03001414
34187230:	04000001 	.word	0x04000001
34187234:	07001418 	.word	0x07001418
34187238:	03000814 	.word	0x03000814
3418723c:	07001820 	.word	0x07001820
34187240:	07001830 	.word	0x07001830
34187244:	0700082c 	.word	0x0700082c
34187248:	0300041c 	.word	0x0300041c
3418724c:	4bd3      	ldr	r3, [pc, #844]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418724e:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
34187252:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34187256:	2b20      	cmp	r3, #32
34187258:	f000 83be 	beq.w	341879d8 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
3418725c:	f200 82bf 	bhi.w	341877de <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
34187260:	2b00      	cmp	r3, #0
34187262:	d1a1      	bne.n	341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187264:	f7fc f94a 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187268:	4bcc      	ldr	r3, [pc, #816]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418726a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418726c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187270:	40d8      	lsrs	r0, r3
34187272:	bd10      	pop	{r4, pc}
34187274:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
34187278:	430b      	orrs	r3, r1
3418727a:	f000 81eb 	beq.w	34187654 <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
3418727e:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
34187282:	4308      	orrs	r0, r1
34187284:	bf18      	it	ne
34187286:	2000      	movne	r0, #0
34187288:	f47f aebf 	bne.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418728c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187290:	48c3      	ldr	r0, [pc, #780]	@ (341875a0 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
34187292:	f7ff bc57 	b.w	34186b44 <RCCEx_GetI2CCLKFreq>
34187296:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
3418729a:	430b      	orrs	r3, r1
3418729c:	f000 8244 	beq.w	34187728 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
341872a0:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
341872a4:	4308      	orrs	r0, r1
341872a6:	bf18      	it	ne
341872a8:	2000      	movne	r0, #0
341872aa:	f47f aeae 	bne.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341872ae:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341872b2:	48bc      	ldr	r0, [pc, #752]	@ (341875a4 <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
341872b4:	f7ff bd1e 	b.w	34186cf4 <RCCEx_GetLPTIMCLKFreq>
341872b8:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
341872bc:	bf08      	it	eq
341872be:	4298      	cmpeq	r0, r3
341872c0:	f000 81cd 	beq.w	3418765e <HAL_RCCEx_GetPeriphCLKFreq+0x766>
341872c4:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
341872c8:	bf08      	it	eq
341872ca:	4298      	cmpeq	r0, r3
341872cc:	f040 8238 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341872d0:	48b5      	ldr	r0, [pc, #724]	@ (341875a8 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
341872d2:	f7fe bfbf 	b.w	34186254 <RCCEx_GetUARTCLKFreq>
341872d6:	2904      	cmp	r1, #4
341872d8:	bf08      	it	eq
341872da:	4298      	cmpeq	r0, r3
341872dc:	f000 81c4 	beq.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
341872e0:	2908      	cmp	r1, #8
341872e2:	bf08      	it	eq
341872e4:	4298      	cmpeq	r0, r3
341872e6:	f040 822b 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341872ea:	48b0      	ldr	r0, [pc, #704]	@ (341875ac <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
341872ec:	f7ff b8ea 	b.w	341864c4 <RCCEx_GetSPICLKFreq>
341872f0:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
341872f4:	bf08      	it	eq
341872f6:	4298      	cmpeq	r0, r3
341872f8:	f000 821e 	beq.w	34187738 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
341872fc:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
34187300:	bf08      	it	eq
34187302:	4298      	cmpeq	r0, r3
34187304:	f040 821c 	bne.w	34187740 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34187308:	48a9      	ldr	r0, [pc, #676]	@ (341875b0 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
3418730a:	f7fe bdf3 	b.w	34185ef4 <RCCEx_GetOTGPHYCLKFreq>
3418730e:	2b1f      	cmp	r3, #31
34187310:	f63f aee1 	bhi.w	341870d6 <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
34187314:	a201      	add	r2, pc, #4	@ (adr r2, 3418731c <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
34187316:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
3418731a:	bf00      	nop
3418731c:	34187525 	.word	0x34187525
34187320:	34187437 	.word	0x34187437
34187324:	341870d7 	.word	0x341870d7
34187328:	341871a9 	.word	0x341871a9
3418732c:	341870d7 	.word	0x341870d7
34187330:	341870d7 	.word	0x341870d7
34187334:	341870d7 	.word	0x341870d7
34187338:	341873f9 	.word	0x341873f9
3418733c:	341870d7 	.word	0x341870d7
34187340:	341870d7 	.word	0x341870d7
34187344:	341870d7 	.word	0x341870d7
34187348:	341870d7 	.word	0x341870d7
3418734c:	341870d7 	.word	0x341870d7
34187350:	341870d7 	.word	0x341870d7
34187354:	341870d7 	.word	0x341870d7
34187358:	341873c7 	.word	0x341873c7
3418735c:	341870d7 	.word	0x341870d7
34187360:	341870d7 	.word	0x341870d7
34187364:	341870d7 	.word	0x341870d7
34187368:	341870d7 	.word	0x341870d7
3418736c:	341870d7 	.word	0x341870d7
34187370:	341870d7 	.word	0x341870d7
34187374:	341870d7 	.word	0x341870d7
34187378:	341870d7 	.word	0x341870d7
3418737c:	341870d7 	.word	0x341870d7
34187380:	341870d7 	.word	0x341870d7
34187384:	341870d7 	.word	0x341870d7
34187388:	341870d7 	.word	0x341870d7
3418738c:	341870d7 	.word	0x341870d7
34187390:	341870d7 	.word	0x341870d7
34187394:	341870d7 	.word	0x341870d7
34187398:	3418739d 	.word	0x3418739d
3418739c:	4c7f      	ldr	r4, [pc, #508]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418739e:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341873a2:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
341873a6:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
341873aa:	f000 8334 	beq.w	34187a16 <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
341873ae:	f200 8247 	bhi.w	34187840 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
341873b2:	2b00      	cmp	r3, #0
341873b4:	f47f aef8 	bne.w	341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341873b8:	f7fc f8a0 	bl	341834fc <HAL_RCC_GetSysClockFreq>
341873bc:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341873be:	f3c3 5302 	ubfx	r3, r3, #20, #3
341873c2:	40d8      	lsrs	r0, r3
341873c4:	bd10      	pop	{r4, pc}
341873c6:	4c75      	ldr	r4, [pc, #468]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341873c8:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
341873cc:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341873d0:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341873d4:	f000 833d 	beq.w	34187a52 <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
341873d8:	f200 823d 	bhi.w	34187856 <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
341873dc:	2b00      	cmp	r3, #0
341873de:	f47f aee3 	bne.w	341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341873e2:	f7fc f88b 	bl	341834fc <HAL_RCC_GetSysClockFreq>
341873e6:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341873e8:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341873ea:	f3c2 5202 	ubfx	r2, r2, #20, #3
341873ee:	40d0      	lsrs	r0, r2
341873f0:	f3c3 4302 	ubfx	r3, r3, #16, #3
341873f4:	40d8      	lsrs	r0, r3
341873f6:	bd10      	pop	{r4, pc}
341873f8:	4a68      	ldr	r2, [pc, #416]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341873fa:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
341873fe:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
34187402:	f43f ae02 	beq.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187406:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
3418740a:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
3418740e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34187412:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34187416:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
3418741a:	f103 0401 	add.w	r4, r3, #1
3418741e:	f000 8465 	beq.w	34187cec <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
34187422:	f200 8352 	bhi.w	34187aca <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
34187426:	2a00      	cmp	r2, #0
34187428:	f000 844d 	beq.w	34187cc6 <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
3418742c:	f7fe f9a6 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187430:	fbb0 f0f4 	udiv	r0, r0, r4
34187434:	bd10      	pop	{r4, pc}
34187436:	4b59      	ldr	r3, [pc, #356]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187438:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
3418743c:	f003 0307 	and.w	r3, r3, #7
34187440:	3b01      	subs	r3, #1
34187442:	2b06      	cmp	r3, #6
34187444:	f200 85c3 	bhi.w	34187fce <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
34187448:	a201      	add	r2, pc, #4	@ (adr r2, 34187450 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
3418744a:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
3418744e:	bf00      	nop
34187450:	341871a9 	.word	0x341871a9
34187454:	34187499 	.word	0x34187499
34187458:	341874d7 	.word	0x341874d7
3418745c:	34187489 	.word	0x34187489
34187460:	34187471 	.word	0x34187471
34187464:	3418746d 	.word	0x3418746d
34187468:	34187515 	.word	0x34187515
3418746c:	4851      	ldr	r0, [pc, #324]	@ (341875b4 <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
3418746e:	bd10      	pop	{r4, pc}
34187470:	4a4a      	ldr	r2, [pc, #296]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187472:	6853      	ldr	r3, [r2, #4]
34187474:	f013 0308 	ands.w	r3, r3, #8
34187478:	f000 845d 	beq.w	34187d36 <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
3418747c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418747e:	484e      	ldr	r0, [pc, #312]	@ (341875b8 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
34187480:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187484:	40d8      	lsrs	r0, r3
34187486:	bd10      	pop	{r4, pc}
34187488:	4b44      	ldr	r3, [pc, #272]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418748a:	685b      	ldr	r3, [r3, #4]
3418748c:	f013 0304 	ands.w	r3, r3, #4
34187490:	f040 8457 	bne.w	34187d42 <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
34187494:	4618      	mov	r0, r3
34187496:	bd10      	pop	{r4, pc}
34187498:	4a40      	ldr	r2, [pc, #256]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418749a:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418749e:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
341874a2:	f000 843c 	beq.w	34187d1e <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
341874a6:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
341874aa:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
341874ae:	f3c0 4007 	ubfx	r0, r0, #16, #8
341874b2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341874b6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341874ba:	f100 0401 	add.w	r4, r0, #1
341874be:	f000 855c 	beq.w	34187f7a <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
341874c2:	f200 8513 	bhi.w	34187eec <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
341874c6:	2b00      	cmp	r3, #0
341874c8:	f000 855c 	beq.w	34187f84 <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
341874cc:	f7fe f956 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
341874d0:	fbb0 f0f4 	udiv	r0, r0, r4
341874d4:	bd10      	pop	{r4, pc}
341874d6:	4a31      	ldr	r2, [pc, #196]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
341874d8:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341874dc:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
341874e0:	f000 841f 	beq.w	34187d22 <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
341874e4:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
341874e8:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
341874ec:	f3c0 4007 	ubfx	r0, r0, #16, #8
341874f0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341874f4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341874f8:	f100 0401 	add.w	r4, r0, #1
341874fc:	f000 8521 	beq.w	34187f42 <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34187500:	f200 8504 	bhi.w	34187f0c <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
34187504:	2b00      	cmp	r3, #0
34187506:	f000 8551 	beq.w	34187fac <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
3418750a:	f7fe f937 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
3418750e:	fbb0 f0f4 	udiv	r0, r0, r4
34187512:	bd10      	pop	{r4, pc}
34187514:	f7fb fff2 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187518:	4b20      	ldr	r3, [pc, #128]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418751a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418751c:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187520:	40d8      	lsrs	r0, r3
34187522:	bd10      	pop	{r4, pc}
34187524:	4c1d      	ldr	r4, [pc, #116]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34187526:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
3418752a:	f003 0370 	and.w	r3, r3, #112	@ 0x70
3418752e:	2b40      	cmp	r3, #64	@ 0x40
34187530:	f000 8367 	beq.w	34187c02 <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
34187534:	f200 8118 	bhi.w	34187768 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
34187538:	2b20      	cmp	r3, #32
3418753a:	f000 83b7 	beq.w	34187cac <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
3418753e:	f200 82cd 	bhi.w	34187adc <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
34187542:	2b00      	cmp	r3, #0
34187544:	f000 838b 	beq.w	34187c5e <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
34187548:	f7fe fb46 	bl	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418754c:	4b13      	ldr	r3, [pc, #76]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418754e:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34187552:	f3c3 2307 	ubfx	r3, r3, #8, #8
34187556:	3301      	adds	r3, #1
34187558:	fbb0 f0f3 	udiv	r0, r0, r3
3418755c:	bd10      	pop	{r4, pc}
3418755e:	4817      	ldr	r0, [pc, #92]	@ (341875bc <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
34187560:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187564:	f7ff bbc6 	b.w	34186cf4 <RCCEx_GetLPTIMCLKFreq>
34187568:	4b0c      	ldr	r3, [pc, #48]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418756a:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
3418756e:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
34187572:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34187576:	f000 8210 	beq.w	3418799a <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
3418757a:	f200 8120 	bhi.w	341877be <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
3418757e:	2b00      	cmp	r3, #0
34187580:	f47f ae12 	bne.w	341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34187584:	f7fb ffba 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187588:	4b04      	ldr	r3, [pc, #16]	@ (3418759c <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
3418758a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418758c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418758e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34187592:	f3c3 4302 	ubfx	r3, r3, #16, #3
34187596:	40d0      	lsrs	r0, r2
34187598:	40d8      	lsrs	r0, r3
3418759a:	bd10      	pop	{r4, pc}
3418759c:	56028000 	.word	0x56028000
341875a0:	07000c0c 	.word	0x07000c0c
341875a4:	0700182c 	.word	0x0700182c
341875a8:	07000c30 	.word	0x07000c30
341875ac:	07000c20 	.word	0x07000c20
341875b0:	03000c14 	.word	0x03000c14
341875b4:	00bb8000 	.word	0x00bb8000
341875b8:	03d09000 	.word	0x03d09000
341875bc:	07000c2c 	.word	0x07000c2c
341875c0:	48c0      	ldr	r0, [pc, #768]	@ (341878c4 <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
341875c2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341875c6:	f7ff bb95 	b.w	34186cf4 <RCCEx_GetLPTIMCLKFreq>
341875ca:	48bf      	ldr	r0, [pc, #764]	@ (341878c8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
341875cc:	f7fe be42 	b.w	34186254 <RCCEx_GetUARTCLKFreq>
341875d0:	48be      	ldr	r0, [pc, #760]	@ (341878cc <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
341875d2:	f7fe bc05 	b.w	34185de0 <RCCEx_GetXSPICLKFreq>
341875d6:	4abe      	ldr	r2, [pc, #760]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341875d8:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
341875dc:	f003 0330 	and.w	r3, r3, #48	@ 0x30
341875e0:	2b20      	cmp	r3, #32
341875e2:	f000 8254 	beq.w	34187a8e <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
341875e6:	f200 811c 	bhi.w	34187822 <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
341875ea:	2b00      	cmp	r3, #0
341875ec:	f47f addc 	bne.w	341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341875f0:	f7fb ff84 	bl	341834fc <HAL_RCC_GetSysClockFreq>
341875f4:	4bb6      	ldr	r3, [pc, #728]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341875f6:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341875f8:	f3c3 5302 	ubfx	r3, r3, #20, #3
341875fc:	40d8      	lsrs	r0, r3
341875fe:	bd10      	pop	{r4, pc}
34187600:	4bb3      	ldr	r3, [pc, #716]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187602:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34187606:	f403 7340 	and.w	r3, r3, #768	@ 0x300
3418760a:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
3418760e:	f000 819d 	beq.w	3418794c <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
34187612:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34187616:	f000 818a 	beq.w	3418792e <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
3418761a:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
3418761e:	f040 8184 	bne.w	3418792a <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
34187622:	4bab      	ldr	r3, [pc, #684]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187624:	6858      	ldr	r0, [r3, #4]
34187626:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418762a:	03c0      	lsls	r0, r0, #15
3418762c:	bd10      	pop	{r4, pc}
3418762e:	48a9      	ldr	r0, [pc, #676]	@ (341878d4 <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
34187630:	f7fe bf48 	b.w	341864c4 <RCCEx_GetSPICLKFreq>
34187634:	48a8      	ldr	r0, [pc, #672]	@ (341878d8 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
34187636:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418763a:	f7ff ba83 	b.w	34186b44 <RCCEx_GetI2CCLKFreq>
3418763e:	48a7      	ldr	r0, [pc, #668]	@ (341878dc <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
34187640:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34187644:	f7ff ba7e 	b.w	34186b44 <RCCEx_GetI2CCLKFreq>
34187648:	48a5      	ldr	r0, [pc, #660]	@ (341878e0 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
3418764a:	f7fe be03 	b.w	34186254 <RCCEx_GetUARTCLKFreq>
3418764e:	48a5      	ldr	r0, [pc, #660]	@ (341878e4 <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
34187650:	f7fe bccc 	b.w	34185fec <RCCEx_GetUSARTCLKFreq>
34187654:	48a4      	ldr	r0, [pc, #656]	@ (341878e8 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
34187656:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418765a:	f7ff ba73 	b.w	34186b44 <RCCEx_GetI2CCLKFreq>
3418765e:	48a3      	ldr	r0, [pc, #652]	@ (341878ec <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
34187660:	f7fe bcc4 	b.w	34185fec <RCCEx_GetUSARTCLKFreq>
34187664:	f7fe bb48 	b.w	34185cf8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34187668:	48a1      	ldr	r0, [pc, #644]	@ (341878f0 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
3418766a:	f7fe bf2b 	b.w	341864c4 <RCCEx_GetSPICLKFreq>
3418766e:	4a98      	ldr	r2, [pc, #608]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34187670:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
34187674:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34187678:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
3418767c:	f000 8273 	beq.w	34187b66 <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
34187680:	d860      	bhi.n	34187744 <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
34187682:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34187686:	f43f ad8f 	beq.w	341871a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418768a:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
3418768e:	f000 829a 	beq.w	34187bc6 <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
34187692:	2b00      	cmp	r3, #0
34187694:	f040 8351 	bne.w	34187d3a <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
34187698:	f7fb ff30 	bl	341834fc <HAL_RCC_GetSysClockFreq>
3418769c:	4b8c      	ldr	r3, [pc, #560]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418769e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341876a0:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341876a2:	f3c2 5202 	ubfx	r2, r2, #20, #3
341876a6:	f3c3 3302 	ubfx	r3, r3, #12, #3
341876aa:	40d0      	lsrs	r0, r2
341876ac:	40d8      	lsrs	r0, r3
341876ae:	bd10      	pop	{r4, pc}
341876b0:	4890      	ldr	r0, [pc, #576]	@ (341878f4 <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
341876b2:	f7ff b933 	b.w	3418691c <RCCEx_GetI3CCLKFreq>
341876b6:	4c86      	ldr	r4, [pc, #536]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341876b8:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341876bc:	f003 0303 	and.w	r3, r3, #3
341876c0:	2b02      	cmp	r3, #2
341876c2:	f000 80dd 	beq.w	34187880 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
341876c6:	2b03      	cmp	r3, #3
341876c8:	f000 80d4 	beq.w	34187874 <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
341876cc:	2b01      	cmp	r3, #1
341876ce:	f000 80f5 	beq.w	341878bc <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
341876d2:	f7fb ff13 	bl	341834fc <HAL_RCC_GetSysClockFreq>
341876d6:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341876d8:	f3c3 5302 	ubfx	r3, r3, #20, #3
341876dc:	40d8      	lsrs	r0, r3
341876de:	4b7c      	ldr	r3, [pc, #496]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341876e0:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
341876e4:	f3c3 1303 	ubfx	r3, r3, #4, #4
341876e8:	3301      	adds	r3, #1
341876ea:	fbb0 f0f3 	udiv	r0, r0, r3
341876ee:	bd10      	pop	{r4, pc}
341876f0:	4a77      	ldr	r2, [pc, #476]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341876f2:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
341876f6:	03d9      	lsls	r1, r3, #15
341876f8:	f57f ae06 	bpl.w	34187308 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
341876fc:	6850      	ldr	r0, [r2, #4]
341876fe:	f010 0010 	ands.w	r0, r0, #16
34187702:	d01c      	beq.n	3418773e <HAL_RCCEx_GetPeriphCLKFreq+0x846>
34187704:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34187706:	065b      	lsls	r3, r3, #25
34187708:	f100 822b 	bmi.w	34187b62 <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
3418770c:	487a      	ldr	r0, [pc, #488]	@ (341878f8 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
3418770e:	4770      	bx	lr
34187710:	487a      	ldr	r0, [pc, #488]	@ (341878fc <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
34187712:	f7fe bb65 	b.w	34185de0 <RCCEx_GetXSPICLKFreq>
34187716:	487a      	ldr	r0, [pc, #488]	@ (34187900 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
34187718:	f7fe bed4 	b.w	341864c4 <RCCEx_GetSPICLKFreq>
3418771c:	4879      	ldr	r0, [pc, #484]	@ (34187904 <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
3418771e:	f7ff b83d 	b.w	3418679c <RCCEx_GetSAICLKFreq>
34187722:	4879      	ldr	r0, [pc, #484]	@ (34187908 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
34187724:	f7fe bd96 	b.w	34186254 <RCCEx_GetUARTCLKFreq>
34187728:	4878      	ldr	r0, [pc, #480]	@ (3418790c <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
3418772a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418772e:	f7ff bae1 	b.w	34186cf4 <RCCEx_GetLPTIMCLKFreq>
34187732:	4877      	ldr	r0, [pc, #476]	@ (34187910 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
34187734:	f7fe bc5a 	b.w	34185fec <RCCEx_GetUSARTCLKFreq>
34187738:	4876      	ldr	r0, [pc, #472]	@ (34187914 <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
3418773a:	f7fe bc57 	b.w	34185fec <RCCEx_GetUSARTCLKFreq>
3418773e:	4770      	bx	lr
34187740:	2000      	movs	r0, #0
34187742:	4770      	bx	lr
34187744:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
34187748:	f000 8236 	beq.w	34187bb8 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
3418774c:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
34187750:	f000 8227 	beq.w	34187ba2 <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
34187754:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
34187758:	f040 82eb 	bne.w	34187d32 <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
3418775c:	4b5c      	ldr	r3, [pc, #368]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418775e:	6858      	ldr	r0, [r3, #4]
34187760:	f3c0 0040 	ubfx	r0, r0, #1, #1
34187764:	03c0      	lsls	r0, r0, #15
34187766:	bd10      	pop	{r4, pc}
34187768:	2b60      	cmp	r3, #96	@ 0x60
3418776a:	f000 8276 	beq.w	34187c5a <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
3418776e:	2b70      	cmp	r3, #112	@ 0x70
34187770:	f000 826c 	beq.w	34187c4c <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
34187774:	2b50      	cmp	r3, #80	@ 0x50
34187776:	f040 82ce 	bne.w	34187d16 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
3418777a:	6860      	ldr	r0, [r4, #4]
3418777c:	f010 0008 	ands.w	r0, r0, #8
34187780:	f43f aee4 	beq.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187784:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34187786:	4864      	ldr	r0, [pc, #400]	@ (34187918 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187788:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418778c:	40d8      	lsrs	r0, r3
3418778e:	e6dd      	b.n	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187790:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
34187794:	f000 8295 	beq.w	34187cc2 <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
34187798:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
3418779c:	f000 8278 	beq.w	34187c90 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
341877a0:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
341877a4:	f040 82d7 	bne.w	34187d56 <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
341877a8:	6863      	ldr	r3, [r4, #4]
341877aa:	f013 0308 	ands.w	r3, r3, #8
341877ae:	f000 82d0 	beq.w	34187d52 <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
341877b2:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
341877b4:	4858      	ldr	r0, [pc, #352]	@ (34187918 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341877b6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341877ba:	40d8      	lsrs	r0, r3
341877bc:	bd10      	pop	{r4, pc}
341877be:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
341877c2:	f040 8291 	bne.w	34187ce8 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
341877c6:	4a42      	ldr	r2, [pc, #264]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341877c8:	6853      	ldr	r3, [r2, #4]
341877ca:	f013 0308 	ands.w	r3, r3, #8
341877ce:	f000 8289 	beq.w	34187ce4 <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
341877d2:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341877d4:	4850      	ldr	r0, [pc, #320]	@ (34187918 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
341877d6:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341877da:	40d8      	lsrs	r0, r3
341877dc:	bd10      	pop	{r4, pc}
341877de:	2b30      	cmp	r3, #48	@ 0x30
341877e0:	f040 8293 	bne.w	34187d0a <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
341877e4:	4a3a      	ldr	r2, [pc, #232]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
341877e6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341877ea:	f013 0308 	ands.w	r3, r3, #8
341877ee:	f000 828a 	beq.w	34187d06 <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
341877f2:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
341877f6:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
341877fa:	f3c0 4007 	ubfx	r0, r0, #16, #8
341877fe:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187802:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187806:	f100 0401 	add.w	r4, r0, #1
3418780a:	f000 832d 	beq.w	34187e68 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
3418780e:	f200 82d3 	bhi.w	34187db8 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
34187812:	2b00      	cmp	r3, #0
34187814:	f000 8348 	beq.w	34187ea8 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
34187818:	f7fd ffb0 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
3418781c:	fbb0 f0f4 	udiv	r0, r0, r4
34187820:	bd10      	pop	{r4, pc}
34187822:	2b30      	cmp	r3, #48	@ 0x30
34187824:	f040 8269 	bne.w	34187cfa <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
34187828:	4a29      	ldr	r2, [pc, #164]	@ (341878d0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
3418782a:	6853      	ldr	r3, [r2, #4]
3418782c:	f013 0308 	ands.w	r3, r3, #8
34187830:	f000 8261 	beq.w	34187cf6 <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
34187834:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34187836:	4838      	ldr	r0, [pc, #224]	@ (34187918 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34187838:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418783c:	40d8      	lsrs	r0, r3
3418783e:	bd10      	pop	{r4, pc}
34187840:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
34187844:	f040 825d 	bne.w	34187d02 <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
34187848:	6863      	ldr	r3, [r4, #4]
3418784a:	f013 0310 	ands.w	r3, r3, #16
3418784e:	f040 8256 	bne.w	34187cfe <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
34187852:	4618      	mov	r0, r3
34187854:	bd10      	pop	{r4, pc}
34187856:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
3418785a:	f040 8241 	bne.w	34187ce0 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
3418785e:	6863      	ldr	r3, [r4, #4]
34187860:	f013 0308 	ands.w	r3, r3, #8
34187864:	f000 823a 	beq.w	34187cdc <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
34187868:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
3418786a:	482b      	ldr	r0, [pc, #172]	@ (34187918 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
3418786c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187870:	40d8      	lsrs	r0, r3
34187872:	bd10      	pop	{r4, pc}
34187874:	6860      	ldr	r0, [r4, #4]
34187876:	f010 0010 	ands.w	r0, r0, #16
3418787a:	bf18      	it	ne
3418787c:	481e      	ldrne	r0, [pc, #120]	@ (341878f8 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
3418787e:	e72e      	b.n	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187880:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187884:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
34187888:	f43f af29 	beq.w	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
3418788c:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
34187890:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
34187894:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187898:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418789c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341878a0:	f100 0401 	add.w	r4, r0, #1
341878a4:	f000 82b8 	beq.w	34187e18 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
341878a8:	f200 8259 	bhi.w	34187d5e <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
341878ac:	2b00      	cmp	r3, #0
341878ae:	f000 82ae 	beq.w	34187e0e <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
341878b2:	f7fd ff63 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
341878b6:	fbb0 f0f4 	udiv	r0, r0, r4
341878ba:	e710      	b.n	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341878bc:	f7fe f98c 	bl	34185bd8 <RCCEx_GetCLKPCLKFreq.constprop.0>
341878c0:	e70d      	b.n	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
341878c2:	bf00      	nop
341878c4:	0700102c 	.word	0x0700102c
341878c8:	07001030 	.word	0x07001030
341878cc:	03000414 	.word	0x03000414
341878d0:	56028000 	.word	0x56028000
341878d4:	07000420 	.word	0x07000420
341878d8:	0700000c 	.word	0x0700000c
341878dc:	0700040c 	.word	0x0700040c
341878e0:	07000034 	.word	0x07000034
341878e4:	07000030 	.word	0x07000030
341878e8:	0700080c 	.word	0x0700080c
341878ec:	07000830 	.word	0x07000830
341878f0:	07000820 	.word	0x07000820
341878f4:	0700100c 	.word	0x0700100c
341878f8:	02dc6c00 	.word	0x02dc6c00
341878fc:	03000014 	.word	0x03000014
34187900:	07001020 	.word	0x07001020
34187904:	07001818 	.word	0x07001818
34187908:	07001c30 	.word	0x07001c30
3418790c:	0700142c 	.word	0x0700142c
34187910:	07000430 	.word	0x07000430
34187914:	07000434 	.word	0x07000434
34187918:	03d09000 	.word	0x03d09000
3418791c:	6860      	ldr	r0, [r4, #4]
3418791e:	f010 0010 	ands.w	r0, r0, #16
34187922:	f43f ab72 	beq.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187926:	48d1      	ldr	r0, [pc, #836]	@ (34187c6c <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187928:	bd10      	pop	{r4, pc}
3418792a:	2000      	movs	r0, #0
3418792c:	bd10      	pop	{r4, pc}
3418792e:	4ad0      	ldr	r2, [pc, #832]	@ (34187c70 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187930:	6850      	ldr	r0, [r2, #4]
34187932:	f010 0010 	ands.w	r0, r0, #16
34187936:	f43f ab68 	beq.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418793a:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
3418793e:	48cb      	ldr	r0, [pc, #812]	@ (34187c6c <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187940:	f3c3 3305 	ubfx	r3, r3, #12, #6
34187944:	3301      	adds	r3, #1
34187946:	fbb0 f0f3 	udiv	r0, r0, r3
3418794a:	bd10      	pop	{r4, pc}
3418794c:	4bc8      	ldr	r3, [pc, #800]	@ (34187c70 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
3418794e:	685b      	ldr	r3, [r3, #4]
34187950:	f013 0f01 	tst.w	r3, #1
34187954:	bf14      	ite	ne
34187956:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
3418795a:	2000      	moveq	r0, #0
3418795c:	bd10      	pop	{r4, pc}
3418795e:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187962:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34187966:	f43f ab50 	beq.w	3418700a <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418796a:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
3418796e:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
34187972:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187976:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418797a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418797e:	f100 0401 	add.w	r4, r0, #1
34187982:	f000 823f 	beq.w	34187e04 <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
34187986:	f200 81f3 	bhi.w	34187d70 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
3418798a:	2b00      	cmp	r3, #0
3418798c:	f000 8249 	beq.w	34187e22 <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
34187990:	f7fd fef4 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187994:	fbb0 f0f4 	udiv	r0, r0, r4
34187998:	bd10      	pop	{r4, pc}
3418799a:	4ab5      	ldr	r2, [pc, #724]	@ (34187c70 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
3418799c:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341879a0:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
341879a4:	f000 8196 	beq.w	34187cd4 <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
341879a8:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
341879ac:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
341879b0:	f3c0 4007 	ubfx	r0, r0, #16, #8
341879b4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341879b8:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341879bc:	f100 0401 	add.w	r4, r0, #1
341879c0:	f000 8239 	beq.w	34187e36 <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
341879c4:	f200 81dd 	bhi.w	34187d82 <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
341879c8:	2b00      	cmp	r3, #0
341879ca:	f000 8243 	beq.w	34187e54 <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
341879ce:	f7fd fed5 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
341879d2:	fbb0 f0f4 	udiv	r0, r0, r4
341879d6:	bd10      	pop	{r4, pc}
341879d8:	4aa5      	ldr	r2, [pc, #660]	@ (34187c70 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341879da:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341879de:	f013 0304 	ands.w	r3, r3, #4
341879e2:	f000 8179 	beq.w	34187cd8 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
341879e6:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
341879ea:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
341879ee:	f3c0 4007 	ubfx	r0, r0, #16, #8
341879f2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341879f6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341879fa:	f100 0401 	add.w	r4, r0, #1
341879fe:	f000 821f 	beq.w	34187e40 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
34187a02:	f200 81f4 	bhi.w	34187dee <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
34187a06:	2b00      	cmp	r3, #0
34187a08:	f000 8253 	beq.w	34187eb2 <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
34187a0c:	f7fd feb6 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187a10:	fbb0 f0f4 	udiv	r0, r0, r4
34187a14:	bd10      	pop	{r4, pc}
34187a16:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187a1a:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34187a1e:	f000 8176 	beq.w	34187d0e <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
34187a22:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
34187a26:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
34187a2a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187a2e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187a32:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187a36:	f100 0401 	add.w	r4, r0, #1
34187a3a:	f000 81f7 	beq.w	34187e2c <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
34187a3e:	f200 81a9 	bhi.w	34187d94 <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
34187a42:	2b00      	cmp	r3, #0
34187a44:	f000 820b 	beq.w	34187e5e <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
34187a48:	f7fd fe98 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187a4c:	fbb0 f0f4 	udiv	r0, r0, r4
34187a50:	bd10      	pop	{r4, pc}
34187a52:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187a56:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
34187a5a:	f000 8139 	beq.w	34187cd0 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
34187a5e:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
34187a62:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
34187a66:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187a6a:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187a6e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187a72:	f100 0401 	add.w	r4, r0, #1
34187a76:	f000 820d 	beq.w	34187e94 <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
34187a7a:	f200 8194 	bhi.w	34187da6 <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
34187a7e:	2b00      	cmp	r3, #0
34187a80:	f000 820d 	beq.w	34187e9e <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
34187a84:	f7fd fe7a 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187a88:	fbb0 f0f4 	udiv	r0, r0, r4
34187a8c:	bd10      	pop	{r4, pc}
34187a8e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187a92:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
34187a96:	f000 813c 	beq.w	34187d12 <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
34187a9a:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
34187a9e:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
34187aa2:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187aa6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187aaa:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187aae:	f100 0401 	add.w	r4, r0, #1
34187ab2:	f000 81de 	beq.w	34187e72 <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
34187ab6:	f200 8191 	bhi.w	34187ddc <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
34187aba:	2b00      	cmp	r3, #0
34187abc:	f000 81c5 	beq.w	34187e4a <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
34187ac0:	f7fd fe5c 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187ac4:	fbb0 f0f4 	udiv	r0, r0, r4
34187ac8:	bd10      	pop	{r4, pc}
34187aca:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
34187ace:	f040 8144 	bne.w	34187d5a <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
34187ad2:	f7fd ffc7 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187ad6:	fbb0 f0f4 	udiv	r0, r0, r4
34187ada:	bd10      	pop	{r4, pc}
34187adc:	2b30      	cmp	r3, #48	@ 0x30
34187ade:	f040 811a 	bne.w	34187d16 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187ae2:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187ae6:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34187aea:	f43f ad2f 	beq.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187aee:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
34187af2:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187af6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187afa:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187afe:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187b02:	f100 0401 	add.w	r4, r0, #1
34187b06:	f000 81bf 	beq.w	34187e88 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
34187b0a:	f200 815e 	bhi.w	34187dca <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
34187b0e:	2b00      	cmp	r3, #0
34187b10:	f000 81b4 	beq.w	34187e7c <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
34187b14:	f7fd fe32 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187b18:	fbb0 f0f4 	udiv	r0, r0, r4
34187b1c:	e516      	b.n	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187b1e:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
34187b22:	f040 816d 	bne.w	34187e00 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
34187b26:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187b2a:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187b2e:	f000 810c 	beq.w	34187d4a <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
34187b32:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
34187b36:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187b3a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187b3e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187b42:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187b46:	f100 0401 	add.w	r4, r0, #1
34187b4a:	f000 820c 	beq.w	34187f66 <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
34187b4e:	f200 81bd 	bhi.w	34187ecc <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
34187b52:	2b00      	cmp	r3, #0
34187b54:	f000 81e4 	beq.w	34187f20 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
34187b58:	f7fd fe10 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187b5c:	fbb0 f0f4 	udiv	r0, r0, r4
34187b60:	bd10      	pop	{r4, pc}
34187b62:	4844      	ldr	r0, [pc, #272]	@ (34187c74 <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
34187b64:	4770      	bx	lr
34187b66:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187b6a:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
34187b6e:	f000 80dc 	beq.w	34187d2a <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
34187b72:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
34187b76:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
34187b7a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187b7e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187b82:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187b86:	f100 0401 	add.w	r4, r0, #1
34187b8a:	f000 81e3 	beq.w	34187f54 <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
34187b8e:	f200 81a5 	bhi.w	34187edc <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
34187b92:	2b00      	cmp	r3, #0
34187b94:	f000 8200 	beq.w	34187f98 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
34187b98:	f7fd fdf0 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187b9c:	fbb0 f0f4 	udiv	r0, r0, r4
34187ba0:	bd10      	pop	{r4, pc}
34187ba2:	6853      	ldr	r3, [r2, #4]
34187ba4:	0718      	lsls	r0, r3, #28
34187ba6:	f140 80c2 	bpl.w	34187d2e <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
34187baa:	4b31      	ldr	r3, [pc, #196]	@ (34187c70 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187bac:	4832      	ldr	r0, [pc, #200]	@ (34187c78 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
34187bae:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34187bb0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34187bb4:	40d8      	lsrs	r0, r3
34187bb6:	bd10      	pop	{r4, pc}
34187bb8:	6853      	ldr	r3, [r2, #4]
34187bba:	f013 0304 	ands.w	r3, r3, #4
34187bbe:	f040 80be 	bne.w	34187d3e <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
34187bc2:	4618      	mov	r0, r3
34187bc4:	bd10      	pop	{r4, pc}
34187bc6:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187bca:	05dc      	lsls	r4, r3, #23
34187bcc:	f140 80a5 	bpl.w	34187d1a <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
34187bd0:	4b27      	ldr	r3, [pc, #156]	@ (34187c70 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187bd2:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34187bd6:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34187bda:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187bde:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187be2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187be6:	f100 0401 	add.w	r4, r0, #1
34187bea:	f000 81c1 	beq.w	34187f70 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
34187bee:	f200 8185 	bhi.w	34187efc <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
34187bf2:	2b00      	cmp	r3, #0
34187bf4:	f000 81d5 	beq.w	34187fa2 <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
34187bf8:	f7fd fdc0 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187bfc:	fbb0 f0f4 	udiv	r0, r0, r4
34187c00:	bd10      	pop	{r4, pc}
34187c02:	6860      	ldr	r0, [r4, #4]
34187c04:	f010 0004 	ands.w	r0, r0, #4
34187c08:	f43f aca0 	beq.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c0c:	481b      	ldr	r0, [pc, #108]	@ (34187c7c <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
34187c0e:	e49d      	b.n	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c10:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187c14:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34187c18:	f000 8095 	beq.w	34187d46 <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
34187c1c:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187c20:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187c24:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187c28:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187c2c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187c30:	f100 0401 	add.w	r4, r0, #1
34187c34:	f000 8180 	beq.w	34187f38 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
34187c38:	f200 8140 	bhi.w	34187ebc <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
34187c3c:	2b00      	cmp	r3, #0
34187c3e:	f000 8176 	beq.w	34187f2e <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
34187c42:	f7fd fd9b 	bl	3418577c <HAL_RCCEx_GetPLL2CLKFreq>
34187c46:	fbb0 f0f4 	udiv	r0, r0, r4
34187c4a:	bd10      	pop	{r4, pc}
34187c4c:	f7fb fc56 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187c50:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187c52:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187c56:	40d8      	lsrs	r0, r3
34187c58:	e478      	b.n	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c5a:	4809      	ldr	r0, [pc, #36]	@ (34187c80 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
34187c5c:	e476      	b.n	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c5e:	f7fb fc4d 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187c62:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187c64:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187c68:	40d8      	lsrs	r0, r3
34187c6a:	e46f      	b.n	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187c6c:	02dc6c00 	.word	0x02dc6c00
34187c70:	56028000 	.word	0x56028000
34187c74:	016e3600 	.word	0x016e3600
34187c78:	03d09000 	.word	0x03d09000
34187c7c:	003d0900 	.word	0x003d0900
34187c80:	00bb8000 	.word	0x00bb8000
34187c84:	6863      	ldr	r3, [r4, #4]
34187c86:	f013 0304 	ands.w	r3, r3, #4
34187c8a:	d160      	bne.n	34187d4e <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
34187c8c:	4618      	mov	r0, r3
34187c8e:	bd10      	pop	{r4, pc}
34187c90:	f7fb fc34 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187c94:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187c96:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187c9a:	40d8      	lsrs	r0, r3
34187c9c:	bd10      	pop	{r4, pc}
34187c9e:	f7fb fc2d 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187ca2:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34187ca4:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187ca8:	40d8      	lsrs	r0, r3
34187caa:	bd10      	pop	{r4, pc}
34187cac:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34187cb0:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34187cb4:	f43f ac4a 	beq.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187cb8:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187cbc:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
34187cc0:	e719      	b.n	34187af6 <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
34187cc2:	48c7      	ldr	r0, [pc, #796]	@ (34187fe0 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
34187cc4:	bd10      	pop	{r4, pc}
34187cc6:	f7fd fc9f 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187cca:	fbb0 f0f4 	udiv	r0, r0, r4
34187cce:	bd10      	pop	{r4, pc}
34187cd0:	4618      	mov	r0, r3
34187cd2:	bd10      	pop	{r4, pc}
34187cd4:	4618      	mov	r0, r3
34187cd6:	bd10      	pop	{r4, pc}
34187cd8:	4618      	mov	r0, r3
34187cda:	bd10      	pop	{r4, pc}
34187cdc:	4618      	mov	r0, r3
34187cde:	bd10      	pop	{r4, pc}
34187ce0:	2000      	movs	r0, #0
34187ce2:	bd10      	pop	{r4, pc}
34187ce4:	4618      	mov	r0, r3
34187ce6:	bd10      	pop	{r4, pc}
34187ce8:	2000      	movs	r0, #0
34187cea:	bd10      	pop	{r4, pc}
34187cec:	f7fd fe00 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187cf0:	fbb0 f0f4 	udiv	r0, r0, r4
34187cf4:	bd10      	pop	{r4, pc}
34187cf6:	4618      	mov	r0, r3
34187cf8:	bd10      	pop	{r4, pc}
34187cfa:	2000      	movs	r0, #0
34187cfc:	bd10      	pop	{r4, pc}
34187cfe:	48b9      	ldr	r0, [pc, #740]	@ (34187fe4 <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
34187d00:	bd10      	pop	{r4, pc}
34187d02:	2000      	movs	r0, #0
34187d04:	bd10      	pop	{r4, pc}
34187d06:	4618      	mov	r0, r3
34187d08:	bd10      	pop	{r4, pc}
34187d0a:	2000      	movs	r0, #0
34187d0c:	bd10      	pop	{r4, pc}
34187d0e:	4618      	mov	r0, r3
34187d10:	bd10      	pop	{r4, pc}
34187d12:	4618      	mov	r0, r3
34187d14:	bd10      	pop	{r4, pc}
34187d16:	2000      	movs	r0, #0
34187d18:	e418      	b.n	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187d1a:	2000      	movs	r0, #0
34187d1c:	bd10      	pop	{r4, pc}
34187d1e:	4618      	mov	r0, r3
34187d20:	bd10      	pop	{r4, pc}
34187d22:	4618      	mov	r0, r3
34187d24:	bd10      	pop	{r4, pc}
34187d26:	2000      	movs	r0, #0
34187d28:	bd10      	pop	{r4, pc}
34187d2a:	4618      	mov	r0, r3
34187d2c:	bd10      	pop	{r4, pc}
34187d2e:	2000      	movs	r0, #0
34187d30:	bd10      	pop	{r4, pc}
34187d32:	2000      	movs	r0, #0
34187d34:	bd10      	pop	{r4, pc}
34187d36:	4618      	mov	r0, r3
34187d38:	bd10      	pop	{r4, pc}
34187d3a:	2000      	movs	r0, #0
34187d3c:	bd10      	pop	{r4, pc}
34187d3e:	48aa      	ldr	r0, [pc, #680]	@ (34187fe8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187d40:	bd10      	pop	{r4, pc}
34187d42:	48a9      	ldr	r0, [pc, #676]	@ (34187fe8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187d44:	bd10      	pop	{r4, pc}
34187d46:	4618      	mov	r0, r3
34187d48:	bd10      	pop	{r4, pc}
34187d4a:	4618      	mov	r0, r3
34187d4c:	bd10      	pop	{r4, pc}
34187d4e:	48a6      	ldr	r0, [pc, #664]	@ (34187fe8 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187d50:	bd10      	pop	{r4, pc}
34187d52:	4618      	mov	r0, r3
34187d54:	bd10      	pop	{r4, pc}
34187d56:	2000      	movs	r0, #0
34187d58:	bd10      	pop	{r4, pc}
34187d5a:	2000      	movs	r0, #0
34187d5c:	bd10      	pop	{r4, pc}
34187d5e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d62:	f040 8114 	bne.w	34187f8e <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
34187d66:	f7fd fe7d 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187d6a:	fbb0 f0f4 	udiv	r0, r0, r4
34187d6e:	e4b6      	b.n	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187d70:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d74:	f040 810e 	bne.w	34187f94 <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
34187d78:	f7fd fe74 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187d7c:	fbb0 f0f4 	udiv	r0, r0, r4
34187d80:	bd10      	pop	{r4, pc}
34187d82:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d86:	f040 80ea 	bne.w	34187f5e <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
34187d8a:	f7fd fe6b 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187d8e:	fbb0 f0f4 	udiv	r0, r0, r4
34187d92:	bd10      	pop	{r4, pc}
34187d94:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187d98:	f040 80c0 	bne.w	34187f1c <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
34187d9c:	f7fd fe62 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187da0:	fbb0 f0f4 	udiv	r0, r0, r4
34187da4:	bd10      	pop	{r4, pc}
34187da6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187daa:	f040 80da 	bne.w	34187f62 <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
34187dae:	f7fd fe59 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187db2:	fbb0 f0f4 	udiv	r0, r0, r4
34187db6:	bd10      	pop	{r4, pc}
34187db8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187dbc:	f040 80c8 	bne.w	34187f50 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
34187dc0:	f7fd fe50 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187dc4:	fbb0 f0f4 	udiv	r0, r0, r4
34187dc8:	bd10      	pop	{r4, pc}
34187dca:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187dce:	d1a2      	bne.n	34187d16 <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34187dd0:	f7fd fe48 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187dd4:	fbb0 f0f4 	udiv	r0, r0, r4
34187dd8:	f7ff bbb8 	b.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187ddc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187de0:	f040 80a3 	bne.w	34187f2a <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
34187de4:	f7fd fe3e 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187de8:	fbb0 f0f4 	udiv	r0, r0, r4
34187dec:	bd10      	pop	{r4, pc}
34187dee:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187df2:	f040 80ab 	bne.w	34187f4c <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
34187df6:	f7fd fe35 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187dfa:	fbb0 f0f4 	udiv	r0, r0, r4
34187dfe:	bd10      	pop	{r4, pc}
34187e00:	2000      	movs	r0, #0
34187e02:	bd10      	pop	{r4, pc}
34187e04:	f7fd fd74 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e08:	fbb0 f0f4 	udiv	r0, r0, r4
34187e0c:	bd10      	pop	{r4, pc}
34187e0e:	f7fd fbfb 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187e12:	fbb0 f0f4 	udiv	r0, r0, r4
34187e16:	e462      	b.n	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187e18:	f7fd fd6a 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e1c:	fbb0 f0f4 	udiv	r0, r0, r4
34187e20:	e45d      	b.n	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187e22:	f7fd fbf1 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187e26:	fbb0 f0f4 	udiv	r0, r0, r4
34187e2a:	bd10      	pop	{r4, pc}
34187e2c:	f7fd fd60 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e30:	fbb0 f0f4 	udiv	r0, r0, r4
34187e34:	bd10      	pop	{r4, pc}
34187e36:	f7fd fd5b 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e3a:	fbb0 f0f4 	udiv	r0, r0, r4
34187e3e:	bd10      	pop	{r4, pc}
34187e40:	f7fd fd56 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e44:	fbb0 f0f4 	udiv	r0, r0, r4
34187e48:	bd10      	pop	{r4, pc}
34187e4a:	f7fd fbdd 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187e4e:	fbb0 f0f4 	udiv	r0, r0, r4
34187e52:	bd10      	pop	{r4, pc}
34187e54:	f7fd fbd8 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187e58:	fbb0 f0f4 	udiv	r0, r0, r4
34187e5c:	bd10      	pop	{r4, pc}
34187e5e:	f7fd fbd3 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187e62:	fbb0 f0f4 	udiv	r0, r0, r4
34187e66:	bd10      	pop	{r4, pc}
34187e68:	f7fd fd42 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e6c:	fbb0 f0f4 	udiv	r0, r0, r4
34187e70:	bd10      	pop	{r4, pc}
34187e72:	f7fd fd3d 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e76:	fbb0 f0f4 	udiv	r0, r0, r4
34187e7a:	bd10      	pop	{r4, pc}
34187e7c:	f7fd fbc4 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187e80:	fbb0 f0f4 	udiv	r0, r0, r4
34187e84:	f7ff bb62 	b.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187e88:	f7fd fd32 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e8c:	fbb0 f0f4 	udiv	r0, r0, r4
34187e90:	f7ff bb5c 	b.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187e94:	f7fd fd2c 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187e98:	fbb0 f0f4 	udiv	r0, r0, r4
34187e9c:	bd10      	pop	{r4, pc}
34187e9e:	f7fd fbb3 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187ea2:	fbb0 f0f4 	udiv	r0, r0, r4
34187ea6:	bd10      	pop	{r4, pc}
34187ea8:	f7fd fbae 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187eac:	fbb0 f0f4 	udiv	r0, r0, r4
34187eb0:	bd10      	pop	{r4, pc}
34187eb2:	f7fd fba9 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187eb6:	fbb0 f0f4 	udiv	r0, r0, r4
34187eba:	bd10      	pop	{r4, pc}
34187ebc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187ec0:	d17f      	bne.n	34187fc2 <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
34187ec2:	f7fd fdcf 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187ec6:	fbb0 f0f4 	udiv	r0, r0, r4
34187eca:	bd10      	pop	{r4, pc}
34187ecc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187ed0:	d173      	bne.n	34187fba <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
34187ed2:	f7fd fdc7 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187ed6:	fbb0 f0f4 	udiv	r0, r0, r4
34187eda:	bd10      	pop	{r4, pc}
34187edc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187ee0:	d171      	bne.n	34187fc6 <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
34187ee2:	f7fd fdbf 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187ee6:	fbb0 f0f4 	udiv	r0, r0, r4
34187eea:	bd10      	pop	{r4, pc}
34187eec:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187ef0:	d165      	bne.n	34187fbe <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
34187ef2:	f7fd fdb7 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187ef6:	fbb0 f0f4 	udiv	r0, r0, r4
34187efa:	bd10      	pop	{r4, pc}
34187efc:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187f00:	d159      	bne.n	34187fb6 <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
34187f02:	f7fd fdaf 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187f06:	fbb0 f0f4 	udiv	r0, r0, r4
34187f0a:	bd10      	pop	{r4, pc}
34187f0c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187f10:	d15b      	bne.n	34187fca <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
34187f12:	f7fd fda7 	bl	34185a64 <HAL_RCCEx_GetPLL4CLKFreq>
34187f16:	fbb0 f0f4 	udiv	r0, r0, r4
34187f1a:	bd10      	pop	{r4, pc}
34187f1c:	2000      	movs	r0, #0
34187f1e:	bd10      	pop	{r4, pc}
34187f20:	f7fd fb72 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187f24:	fbb0 f0f4 	udiv	r0, r0, r4
34187f28:	bd10      	pop	{r4, pc}
34187f2a:	2000      	movs	r0, #0
34187f2c:	bd10      	pop	{r4, pc}
34187f2e:	f7fd fb6b 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187f32:	fbb0 f0f4 	udiv	r0, r0, r4
34187f36:	bd10      	pop	{r4, pc}
34187f38:	f7fd fcda 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187f3c:	fbb0 f0f4 	udiv	r0, r0, r4
34187f40:	bd10      	pop	{r4, pc}
34187f42:	f7fd fcd5 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187f46:	fbb0 f0f4 	udiv	r0, r0, r4
34187f4a:	bd10      	pop	{r4, pc}
34187f4c:	2000      	movs	r0, #0
34187f4e:	bd10      	pop	{r4, pc}
34187f50:	2000      	movs	r0, #0
34187f52:	bd10      	pop	{r4, pc}
34187f54:	f7fd fccc 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187f58:	fbb0 f0f4 	udiv	r0, r0, r4
34187f5c:	bd10      	pop	{r4, pc}
34187f5e:	2000      	movs	r0, #0
34187f60:	bd10      	pop	{r4, pc}
34187f62:	2000      	movs	r0, #0
34187f64:	bd10      	pop	{r4, pc}
34187f66:	f7fd fcc3 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187f6a:	fbb0 f0f4 	udiv	r0, r0, r4
34187f6e:	bd10      	pop	{r4, pc}
34187f70:	f7fd fcbe 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187f74:	fbb0 f0f4 	udiv	r0, r0, r4
34187f78:	bd10      	pop	{r4, pc}
34187f7a:	f7fd fcb9 	bl	341858f0 <HAL_RCCEx_GetPLL3CLKFreq>
34187f7e:	fbb0 f0f4 	udiv	r0, r0, r4
34187f82:	bd10      	pop	{r4, pc}
34187f84:	f7fd fb40 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187f88:	fbb0 f0f4 	udiv	r0, r0, r4
34187f8c:	bd10      	pop	{r4, pc}
34187f8e:	2000      	movs	r0, #0
34187f90:	f7ff bba5 	b.w	341876de <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187f94:	2000      	movs	r0, #0
34187f96:	bd10      	pop	{r4, pc}
34187f98:	f7fd fb36 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187f9c:	fbb0 f0f4 	udiv	r0, r0, r4
34187fa0:	bd10      	pop	{r4, pc}
34187fa2:	f7fd fb31 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187fa6:	fbb0 f0f4 	udiv	r0, r0, r4
34187faa:	bd10      	pop	{r4, pc}
34187fac:	f7fd fb2c 	bl	34185608 <HAL_RCCEx_GetPLL1CLKFreq>
34187fb0:	fbb0 f0f4 	udiv	r0, r0, r4
34187fb4:	bd10      	pop	{r4, pc}
34187fb6:	2000      	movs	r0, #0
34187fb8:	bd10      	pop	{r4, pc}
34187fba:	2000      	movs	r0, #0
34187fbc:	bd10      	pop	{r4, pc}
34187fbe:	2000      	movs	r0, #0
34187fc0:	bd10      	pop	{r4, pc}
34187fc2:	2000      	movs	r0, #0
34187fc4:	bd10      	pop	{r4, pc}
34187fc6:	2000      	movs	r0, #0
34187fc8:	bd10      	pop	{r4, pc}
34187fca:	2000      	movs	r0, #0
34187fcc:	bd10      	pop	{r4, pc}
34187fce:	f7fb fa95 	bl	341834fc <HAL_RCC_GetSysClockFreq>
34187fd2:	4b06      	ldr	r3, [pc, #24]	@ (34187fec <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
34187fd4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34187fd6:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187fda:	40d8      	lsrs	r0, r3
34187fdc:	bd10      	pop	{r4, pc}
34187fde:	bf00      	nop
34187fe0:	00bb8000 	.word	0x00bb8000
34187fe4:	02dc6c00 	.word	0x02dc6c00
34187fe8:	003d0900 	.word	0x003d0900
34187fec:	56028000 	.word	0x56028000

34187ff0 <HAL_UART_Transmit>:
34187ff0:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34187ff4:	4698      	mov	r8, r3
34187ff6:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187ffa:	2b20      	cmp	r3, #32
34187ffc:	d16d      	bne.n	341880da <HAL_UART_Transmit+0xea>
34187ffe:	460f      	mov	r7, r1
34188000:	b109      	cbz	r1, 34188006 <HAL_UART_Transmit+0x16>
34188002:	4616      	mov	r6, r2
34188004:	b912      	cbnz	r2, 3418800c <HAL_UART_Transmit+0x1c>
34188006:	2001      	movs	r0, #1
34188008:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418800c:	2321      	movs	r3, #33	@ 0x21
3418800e:	f04f 0900 	mov.w	r9, #0
34188012:	4604      	mov	r4, r0
34188014:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
34188018:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
3418801c:	f7fa f80a 	bl	34182034 <HAL_GetTick>
34188020:	68a3      	ldr	r3, [r4, #8]
34188022:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
34188026:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
3418802a:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
3418802e:	4605      	mov	r5, r0
34188030:	464e      	mov	r6, r9
34188032:	d055      	beq.n	341880e0 <HAL_UART_Transmit+0xf0>
34188034:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34188038:	6823      	ldr	r3, [r4, #0]
3418803a:	b292      	uxth	r2, r2
3418803c:	b342      	cbz	r2, 34188090 <HAL_UART_Transmit+0xa0>
3418803e:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34188042:	d03d      	beq.n	341880c0 <HAL_UART_Transmit+0xd0>
34188044:	f1b8 0f00 	cmp.w	r8, #0
34188048:	d057      	beq.n	341880fa <HAL_UART_Transmit+0x10a>
3418804a:	69da      	ldr	r2, [r3, #28]
3418804c:	0612      	lsls	r2, r2, #24
3418804e:	d409      	bmi.n	34188064 <HAL_UART_Transmit+0x74>
34188050:	f7f9 fff0 	bl	34182034 <HAL_GetTick>
34188054:	1b40      	subs	r0, r0, r5
34188056:	4580      	cmp	r8, r0
34188058:	d354      	bcc.n	34188104 <HAL_UART_Transmit+0x114>
3418805a:	6823      	ldr	r3, [r4, #0]
3418805c:	681a      	ldr	r2, [r3, #0]
3418805e:	69da      	ldr	r2, [r3, #28]
34188060:	0612      	lsls	r2, r2, #24
34188062:	d5f5      	bpl.n	34188050 <HAL_UART_Transmit+0x60>
34188064:	2f00      	cmp	r7, #0
34188066:	d032      	beq.n	341880ce <HAL_UART_Transmit+0xde>
34188068:	f817 2b01 	ldrb.w	r2, [r7], #1
3418806c:	629a      	str	r2, [r3, #40]	@ 0x28
3418806e:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
34188072:	f002 0221 	and.w	r2, r2, #33	@ 0x21
34188076:	2a21      	cmp	r2, #33	@ 0x21
34188078:	d1c5      	bne.n	34188006 <HAL_UART_Transmit+0x16>
3418807a:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
3418807e:	3a01      	subs	r2, #1
34188080:	b292      	uxth	r2, r2
34188082:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
34188086:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
3418808a:	b292      	uxth	r2, r2
3418808c:	2a00      	cmp	r2, #0
3418808e:	d1d6      	bne.n	3418803e <HAL_UART_Transmit+0x4e>
34188090:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
34188094:	d02a      	beq.n	341880ec <HAL_UART_Transmit+0xfc>
34188096:	f1b8 0f00 	cmp.w	r8, #0
3418809a:	d039      	beq.n	34188110 <HAL_UART_Transmit+0x120>
3418809c:	69db      	ldr	r3, [r3, #28]
3418809e:	0659      	lsls	r1, r3, #25
341880a0:	d409      	bmi.n	341880b6 <HAL_UART_Transmit+0xc6>
341880a2:	f7f9 ffc7 	bl	34182034 <HAL_GetTick>
341880a6:	1b43      	subs	r3, r0, r5
341880a8:	4598      	cmp	r8, r3
341880aa:	d32b      	bcc.n	34188104 <HAL_UART_Transmit+0x114>
341880ac:	6823      	ldr	r3, [r4, #0]
341880ae:	681a      	ldr	r2, [r3, #0]
341880b0:	69db      	ldr	r3, [r3, #28]
341880b2:	0659      	lsls	r1, r3, #25
341880b4:	d5f5      	bpl.n	341880a2 <HAL_UART_Transmit+0xb2>
341880b6:	2320      	movs	r3, #32
341880b8:	2000      	movs	r0, #0
341880ba:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341880be:	e7a3      	b.n	34188008 <HAL_UART_Transmit+0x18>
341880c0:	69da      	ldr	r2, [r3, #28]
341880c2:	0610      	lsls	r0, r2, #24
341880c4:	d4ce      	bmi.n	34188064 <HAL_UART_Transmit+0x74>
341880c6:	69da      	ldr	r2, [r3, #28]
341880c8:	0610      	lsls	r0, r2, #24
341880ca:	d5f9      	bpl.n	341880c0 <HAL_UART_Transmit+0xd0>
341880cc:	e7ca      	b.n	34188064 <HAL_UART_Transmit+0x74>
341880ce:	f836 2b02 	ldrh.w	r2, [r6], #2
341880d2:	f3c2 0208 	ubfx	r2, r2, #0, #9
341880d6:	629a      	str	r2, [r3, #40]	@ 0x28
341880d8:	e7c9      	b.n	3418806e <HAL_UART_Transmit+0x7e>
341880da:	2002      	movs	r0, #2
341880dc:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341880e0:	6923      	ldr	r3, [r4, #16]
341880e2:	2b00      	cmp	r3, #0
341880e4:	d1a6      	bne.n	34188034 <HAL_UART_Transmit+0x44>
341880e6:	463e      	mov	r6, r7
341880e8:	461f      	mov	r7, r3
341880ea:	e7a3      	b.n	34188034 <HAL_UART_Transmit+0x44>
341880ec:	69da      	ldr	r2, [r3, #28]
341880ee:	0652      	lsls	r2, r2, #25
341880f0:	d4e1      	bmi.n	341880b6 <HAL_UART_Transmit+0xc6>
341880f2:	69da      	ldr	r2, [r3, #28]
341880f4:	0652      	lsls	r2, r2, #25
341880f6:	d4de      	bmi.n	341880b6 <HAL_UART_Transmit+0xc6>
341880f8:	e7f8      	b.n	341880ec <HAL_UART_Transmit+0xfc>
341880fa:	69da      	ldr	r2, [r3, #28]
341880fc:	0611      	lsls	r1, r2, #24
341880fe:	d4b1      	bmi.n	34188064 <HAL_UART_Transmit+0x74>
34188100:	f7f9 ff98 	bl	34182034 <HAL_GetTick>
34188104:	2320      	movs	r3, #32
34188106:	2003      	movs	r0, #3
34188108:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418810c:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34188110:	69db      	ldr	r3, [r3, #28]
34188112:	065b      	lsls	r3, r3, #25
34188114:	d5f4      	bpl.n	34188100 <HAL_UART_Transmit+0x110>
34188116:	e7ce      	b.n	341880b6 <HAL_UART_Transmit+0xc6>

34188118 <UART_AdvFeatureConfig>:
34188118:	6a83      	ldr	r3, [r0, #40]	@ 0x28
3418811a:	b410      	push	{r4}
3418811c:	071a      	lsls	r2, r3, #28
3418811e:	d506      	bpl.n	3418812e <UART_AdvFeatureConfig+0x16>
34188120:	6801      	ldr	r1, [r0, #0]
34188122:	6b84      	ldr	r4, [r0, #56]	@ 0x38
34188124:	684a      	ldr	r2, [r1, #4]
34188126:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
3418812a:	4322      	orrs	r2, r4
3418812c:	604a      	str	r2, [r1, #4]
3418812e:	07dc      	lsls	r4, r3, #31
34188130:	d506      	bpl.n	34188140 <UART_AdvFeatureConfig+0x28>
34188132:	6801      	ldr	r1, [r0, #0]
34188134:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
34188136:	684a      	ldr	r2, [r1, #4]
34188138:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
3418813c:	4322      	orrs	r2, r4
3418813e:	604a      	str	r2, [r1, #4]
34188140:	0799      	lsls	r1, r3, #30
34188142:	d506      	bpl.n	34188152 <UART_AdvFeatureConfig+0x3a>
34188144:	6801      	ldr	r1, [r0, #0]
34188146:	6b04      	ldr	r4, [r0, #48]	@ 0x30
34188148:	684a      	ldr	r2, [r1, #4]
3418814a:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
3418814e:	4322      	orrs	r2, r4
34188150:	604a      	str	r2, [r1, #4]
34188152:	075a      	lsls	r2, r3, #29
34188154:	d506      	bpl.n	34188164 <UART_AdvFeatureConfig+0x4c>
34188156:	6801      	ldr	r1, [r0, #0]
34188158:	6b44      	ldr	r4, [r0, #52]	@ 0x34
3418815a:	684a      	ldr	r2, [r1, #4]
3418815c:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
34188160:	4322      	orrs	r2, r4
34188162:	604a      	str	r2, [r1, #4]
34188164:	06dc      	lsls	r4, r3, #27
34188166:	d506      	bpl.n	34188176 <UART_AdvFeatureConfig+0x5e>
34188168:	6801      	ldr	r1, [r0, #0]
3418816a:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
3418816c:	688a      	ldr	r2, [r1, #8]
3418816e:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
34188172:	4322      	orrs	r2, r4
34188174:	608a      	str	r2, [r1, #8]
34188176:	0699      	lsls	r1, r3, #26
34188178:	d506      	bpl.n	34188188 <UART_AdvFeatureConfig+0x70>
3418817a:	6801      	ldr	r1, [r0, #0]
3418817c:	6c04      	ldr	r4, [r0, #64]	@ 0x40
3418817e:	688a      	ldr	r2, [r1, #8]
34188180:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
34188184:	4322      	orrs	r2, r4
34188186:	608a      	str	r2, [r1, #8]
34188188:	065a      	lsls	r2, r3, #25
3418818a:	d50a      	bpl.n	341881a2 <UART_AdvFeatureConfig+0x8a>
3418818c:	6801      	ldr	r1, [r0, #0]
3418818e:	6c44      	ldr	r4, [r0, #68]	@ 0x44
34188190:	684a      	ldr	r2, [r1, #4]
34188192:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
34188196:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
3418819a:	ea42 0204 	orr.w	r2, r2, r4
3418819e:	604a      	str	r2, [r1, #4]
341881a0:	d00b      	beq.n	341881ba <UART_AdvFeatureConfig+0xa2>
341881a2:	061b      	lsls	r3, r3, #24
341881a4:	d506      	bpl.n	341881b4 <UART_AdvFeatureConfig+0x9c>
341881a6:	6802      	ldr	r2, [r0, #0]
341881a8:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
341881aa:	6853      	ldr	r3, [r2, #4]
341881ac:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
341881b0:	430b      	orrs	r3, r1
341881b2:	6053      	str	r3, [r2, #4]
341881b4:	f85d 4b04 	ldr.w	r4, [sp], #4
341881b8:	4770      	bx	lr
341881ba:	684a      	ldr	r2, [r1, #4]
341881bc:	6c84      	ldr	r4, [r0, #72]	@ 0x48
341881be:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
341881c2:	4322      	orrs	r2, r4
341881c4:	604a      	str	r2, [r1, #4]
341881c6:	e7ec      	b.n	341881a2 <UART_AdvFeatureConfig+0x8a>

341881c8 <UART_CheckIdleState>:
341881c8:	b538      	push	{r3, r4, r5, lr}
341881ca:	2300      	movs	r3, #0
341881cc:	4604      	mov	r4, r0
341881ce:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
341881d2:	f7f9 ff2f 	bl	34182034 <HAL_GetTick>
341881d6:	6821      	ldr	r1, [r4, #0]
341881d8:	4605      	mov	r5, r0
341881da:	680b      	ldr	r3, [r1, #0]
341881dc:	071b      	lsls	r3, r3, #28
341881de:	d40f      	bmi.n	34188200 <UART_CheckIdleState+0x38>
341881e0:	680b      	ldr	r3, [r1, #0]
341881e2:	075a      	lsls	r2, r3, #29
341881e4:	d431      	bmi.n	3418824a <UART_CheckIdleState+0x82>
341881e6:	2300      	movs	r3, #0
341881e8:	2220      	movs	r2, #32
341881ea:	4618      	mov	r0, r3
341881ec:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
341881f0:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
341881f4:	66e3      	str	r3, [r4, #108]	@ 0x6c
341881f6:	6723      	str	r3, [r4, #112]	@ 0x70
341881f8:	2300      	movs	r3, #0
341881fa:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
341881fe:	bd38      	pop	{r3, r4, r5, pc}
34188200:	69cb      	ldr	r3, [r1, #28]
34188202:	0298      	lsls	r0, r3, #10
34188204:	d4ec      	bmi.n	341881e0 <UART_CheckIdleState+0x18>
34188206:	e00b      	b.n	34188220 <UART_CheckIdleState+0x58>
34188208:	681a      	ldr	r2, [r3, #0]
3418820a:	0752      	lsls	r2, r2, #29
3418820c:	d505      	bpl.n	3418821a <UART_CheckIdleState+0x52>
3418820e:	69da      	ldr	r2, [r3, #28]
34188210:	0710      	lsls	r0, r2, #28
34188212:	d44b      	bmi.n	341882ac <UART_CheckIdleState+0xe4>
34188214:	69da      	ldr	r2, [r3, #28]
34188216:	0512      	lsls	r2, r2, #20
34188218:	d476      	bmi.n	34188308 <UART_CheckIdleState+0x140>
3418821a:	69db      	ldr	r3, [r3, #28]
3418821c:	0298      	lsls	r0, r3, #10
3418821e:	d4df      	bmi.n	341881e0 <UART_CheckIdleState+0x18>
34188220:	f7f9 ff08 	bl	34182034 <HAL_GetTick>
34188224:	6823      	ldr	r3, [r4, #0]
34188226:	1b42      	subs	r2, r0, r5
34188228:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
3418822c:	4619      	mov	r1, r3
3418822e:	d3eb      	bcc.n	34188208 <UART_CheckIdleState+0x40>
34188230:	e853 2f00 	ldrex	r2, [r3]
34188234:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
34188238:	e843 2100 	strex	r1, r2, [r3]
3418823c:	2900      	cmp	r1, #0
3418823e:	d1f7      	bne.n	34188230 <UART_CheckIdleState+0x68>
34188240:	2320      	movs	r3, #32
34188242:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34188246:	2003      	movs	r0, #3
34188248:	e7d6      	b.n	341881f8 <UART_CheckIdleState+0x30>
3418824a:	69cb      	ldr	r3, [r1, #28]
3418824c:	025b      	lsls	r3, r3, #9
3418824e:	d4ca      	bmi.n	341881e6 <UART_CheckIdleState+0x1e>
34188250:	e00d      	b.n	3418826e <UART_CheckIdleState+0xa6>
34188252:	681a      	ldr	r2, [r3, #0]
34188254:	0750      	lsls	r0, r2, #29
34188256:	d507      	bpl.n	34188268 <UART_CheckIdleState+0xa0>
34188258:	69da      	ldr	r2, [r3, #28]
3418825a:	0711      	lsls	r1, r2, #28
3418825c:	f100 8082 	bmi.w	34188364 <UART_CheckIdleState+0x19c>
34188260:	69da      	ldr	r2, [r3, #28]
34188262:	0512      	lsls	r2, r2, #20
34188264:	f100 80ac 	bmi.w	341883c0 <UART_CheckIdleState+0x1f8>
34188268:	69db      	ldr	r3, [r3, #28]
3418826a:	025b      	lsls	r3, r3, #9
3418826c:	d4bb      	bmi.n	341881e6 <UART_CheckIdleState+0x1e>
3418826e:	f7f9 fee1 	bl	34182034 <HAL_GetTick>
34188272:	1b43      	subs	r3, r0, r5
34188274:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34188278:	6823      	ldr	r3, [r4, #0]
3418827a:	d3ea      	bcc.n	34188252 <UART_CheckIdleState+0x8a>
3418827c:	e853 2f00 	ldrex	r2, [r3]
34188280:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188284:	e843 2100 	strex	r1, r2, [r3]
34188288:	2900      	cmp	r1, #0
3418828a:	d1f7      	bne.n	3418827c <UART_CheckIdleState+0xb4>
3418828c:	f103 0208 	add.w	r2, r3, #8
34188290:	e852 2f00 	ldrex	r2, [r2]
34188294:	f022 0201 	bic.w	r2, r2, #1
34188298:	f103 0008 	add.w	r0, r3, #8
3418829c:	e840 2100 	strex	r1, r2, [r0]
341882a0:	2900      	cmp	r1, #0
341882a2:	d1f3      	bne.n	3418828c <UART_CheckIdleState+0xc4>
341882a4:	2320      	movs	r3, #32
341882a6:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
341882aa:	e7cc      	b.n	34188246 <UART_CheckIdleState+0x7e>
341882ac:	2208      	movs	r2, #8
341882ae:	621a      	str	r2, [r3, #32]
341882b0:	e853 2f00 	ldrex	r2, [r3]
341882b4:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341882b8:	e843 2100 	strex	r1, r2, [r3]
341882bc:	2900      	cmp	r1, #0
341882be:	d1f7      	bne.n	341882b0 <UART_CheckIdleState+0xe8>
341882c0:	4856      	ldr	r0, [pc, #344]	@ (3418841c <UART_CheckIdleState+0x254>)
341882c2:	f103 0208 	add.w	r2, r3, #8
341882c6:	e852 2f00 	ldrex	r2, [r2]
341882ca:	4002      	ands	r2, r0
341882cc:	f103 0508 	add.w	r5, r3, #8
341882d0:	e845 2100 	strex	r1, r2, [r5]
341882d4:	2900      	cmp	r1, #0
341882d6:	d1f4      	bne.n	341882c2 <UART_CheckIdleState+0xfa>
341882d8:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341882da:	2a01      	cmp	r2, #1
341882dc:	d00b      	beq.n	341882f6 <UART_CheckIdleState+0x12e>
341882de:	2200      	movs	r2, #0
341882e0:	2020      	movs	r0, #32
341882e2:	2108      	movs	r1, #8
341882e4:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
341882e8:	6762      	str	r2, [r4, #116]	@ 0x74
341882ea:	66e2      	str	r2, [r4, #108]	@ 0x6c
341882ec:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341882f0:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341882f4:	e79c      	b.n	34188230 <UART_CheckIdleState+0x68>
341882f6:	e853 2f00 	ldrex	r2, [r3]
341882fa:	f022 0210 	bic.w	r2, r2, #16
341882fe:	e843 2100 	strex	r1, r2, [r3]
34188302:	2900      	cmp	r1, #0
34188304:	d1f7      	bne.n	341882f6 <UART_CheckIdleState+0x12e>
34188306:	e7ea      	b.n	341882de <UART_CheckIdleState+0x116>
34188308:	f44f 6200 	mov.w	r2, #2048	@ 0x800
3418830c:	621a      	str	r2, [r3, #32]
3418830e:	e853 2f00 	ldrex	r2, [r3]
34188312:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188316:	e843 2100 	strex	r1, r2, [r3]
3418831a:	2900      	cmp	r1, #0
3418831c:	d1f7      	bne.n	3418830e <UART_CheckIdleState+0x146>
3418831e:	483f      	ldr	r0, [pc, #252]	@ (3418841c <UART_CheckIdleState+0x254>)
34188320:	f103 0208 	add.w	r2, r3, #8
34188324:	e852 2f00 	ldrex	r2, [r2]
34188328:	4002      	ands	r2, r0
3418832a:	f103 0508 	add.w	r5, r3, #8
3418832e:	e845 2100 	strex	r1, r2, [r5]
34188332:	2900      	cmp	r1, #0
34188334:	d1f4      	bne.n	34188320 <UART_CheckIdleState+0x158>
34188336:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188338:	2a01      	cmp	r2, #1
3418833a:	d00a      	beq.n	34188352 <UART_CheckIdleState+0x18a>
3418833c:	2200      	movs	r2, #0
3418833e:	2120      	movs	r1, #32
34188340:	6762      	str	r2, [r4, #116]	@ 0x74
34188342:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34188346:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
3418834a:	66e2      	str	r2, [r4, #108]	@ 0x6c
3418834c:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34188350:	e76e      	b.n	34188230 <UART_CheckIdleState+0x68>
34188352:	e853 2f00 	ldrex	r2, [r3]
34188356:	f022 0210 	bic.w	r2, r2, #16
3418835a:	e843 2100 	strex	r1, r2, [r3]
3418835e:	2900      	cmp	r1, #0
34188360:	d1f7      	bne.n	34188352 <UART_CheckIdleState+0x18a>
34188362:	e7eb      	b.n	3418833c <UART_CheckIdleState+0x174>
34188364:	2208      	movs	r2, #8
34188366:	621a      	str	r2, [r3, #32]
34188368:	e853 2f00 	ldrex	r2, [r3]
3418836c:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34188370:	e843 2100 	strex	r1, r2, [r3]
34188374:	2900      	cmp	r1, #0
34188376:	d1f7      	bne.n	34188368 <UART_CheckIdleState+0x1a0>
34188378:	4828      	ldr	r0, [pc, #160]	@ (3418841c <UART_CheckIdleState+0x254>)
3418837a:	f103 0208 	add.w	r2, r3, #8
3418837e:	e852 2f00 	ldrex	r2, [r2]
34188382:	4002      	ands	r2, r0
34188384:	f103 0508 	add.w	r5, r3, #8
34188388:	e845 2100 	strex	r1, r2, [r5]
3418838c:	2900      	cmp	r1, #0
3418838e:	d1f4      	bne.n	3418837a <UART_CheckIdleState+0x1b2>
34188390:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34188392:	2a01      	cmp	r2, #1
34188394:	d00b      	beq.n	341883ae <UART_CheckIdleState+0x1e6>
34188396:	2200      	movs	r2, #0
34188398:	2020      	movs	r0, #32
3418839a:	2108      	movs	r1, #8
3418839c:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
341883a0:	6762      	str	r2, [r4, #116]	@ 0x74
341883a2:	66e2      	str	r2, [r4, #108]	@ 0x6c
341883a4:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341883a8:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341883ac:	e766      	b.n	3418827c <UART_CheckIdleState+0xb4>
341883ae:	e853 2f00 	ldrex	r2, [r3]
341883b2:	f022 0210 	bic.w	r2, r2, #16
341883b6:	e843 2100 	strex	r1, r2, [r3]
341883ba:	2900      	cmp	r1, #0
341883bc:	d1f7      	bne.n	341883ae <UART_CheckIdleState+0x1e6>
341883be:	e7ea      	b.n	34188396 <UART_CheckIdleState+0x1ce>
341883c0:	f44f 6200 	mov.w	r2, #2048	@ 0x800
341883c4:	621a      	str	r2, [r3, #32]
341883c6:	e853 2f00 	ldrex	r2, [r3]
341883ca:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341883ce:	e843 2100 	strex	r1, r2, [r3]
341883d2:	2900      	cmp	r1, #0
341883d4:	d1f7      	bne.n	341883c6 <UART_CheckIdleState+0x1fe>
341883d6:	4811      	ldr	r0, [pc, #68]	@ (3418841c <UART_CheckIdleState+0x254>)
341883d8:	f103 0208 	add.w	r2, r3, #8
341883dc:	e852 2f00 	ldrex	r2, [r2]
341883e0:	4002      	ands	r2, r0
341883e2:	f103 0508 	add.w	r5, r3, #8
341883e6:	e845 2100 	strex	r1, r2, [r5]
341883ea:	2900      	cmp	r1, #0
341883ec:	d1f4      	bne.n	341883d8 <UART_CheckIdleState+0x210>
341883ee:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341883f0:	2a01      	cmp	r2, #1
341883f2:	d00a      	beq.n	3418840a <UART_CheckIdleState+0x242>
341883f4:	2200      	movs	r2, #0
341883f6:	2120      	movs	r1, #32
341883f8:	6762      	str	r2, [r4, #116]	@ 0x74
341883fa:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
341883fe:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34188402:	66e2      	str	r2, [r4, #108]	@ 0x6c
34188404:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34188408:	e738      	b.n	3418827c <UART_CheckIdleState+0xb4>
3418840a:	e853 2f00 	ldrex	r2, [r3]
3418840e:	f022 0210 	bic.w	r2, r2, #16
34188412:	e843 2100 	strex	r1, r2, [r3]
34188416:	2900      	cmp	r1, #0
34188418:	d1f7      	bne.n	3418840a <UART_CheckIdleState+0x242>
3418841a:	e7eb      	b.n	341883f4 <UART_CheckIdleState+0x22c>
3418841c:	effffffe 	.word	0xeffffffe

34188420 <HAL_UART_Init>:
34188420:	2800      	cmp	r0, #0
34188422:	f000 80e2 	beq.w	341885ea <HAL_UART_Init+0x1ca>
34188426:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
3418842a:	b570      	push	{r4, r5, r6, lr}
3418842c:	4604      	mov	r4, r0
3418842e:	2b00      	cmp	r3, #0
34188430:	d061      	beq.n	341884f6 <HAL_UART_Init+0xd6>
34188432:	2324      	movs	r3, #36	@ 0x24
34188434:	6825      	ldr	r5, [r4, #0]
34188436:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418843a:	682b      	ldr	r3, [r5, #0]
3418843c:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
3418843e:	f023 0301 	bic.w	r3, r3, #1
34188442:	602b      	str	r3, [r5, #0]
34188444:	2a00      	cmp	r2, #0
34188446:	d152      	bne.n	341884ee <HAL_UART_Init+0xce>
34188448:	6926      	ldr	r6, [r4, #16]
3418844a:	68a3      	ldr	r3, [r4, #8]
3418844c:	6961      	ldr	r1, [r4, #20]
3418844e:	4333      	orrs	r3, r6
34188450:	6828      	ldr	r0, [r5, #0]
34188452:	69e2      	ldr	r2, [r4, #28]
34188454:	430b      	orrs	r3, r1
34188456:	499a      	ldr	r1, [pc, #616]	@ (341886c0 <HAL_UART_Init+0x2a0>)
34188458:	4313      	orrs	r3, r2
3418845a:	4001      	ands	r1, r0
3418845c:	430b      	orrs	r3, r1
3418845e:	602b      	str	r3, [r5, #0]
34188460:	686b      	ldr	r3, [r5, #4]
34188462:	68e0      	ldr	r0, [r4, #12]
34188464:	4997      	ldr	r1, [pc, #604]	@ (341886c4 <HAL_UART_Init+0x2a4>)
34188466:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
3418846a:	4303      	orrs	r3, r0
3418846c:	428d      	cmp	r5, r1
3418846e:	606b      	str	r3, [r5, #4]
34188470:	6a66      	ldr	r6, [r4, #36]	@ 0x24
34188472:	69a3      	ldr	r3, [r4, #24]
34188474:	f000 8113 	beq.w	3418869e <HAL_UART_Init+0x27e>
34188478:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
3418847c:	428d      	cmp	r5, r1
3418847e:	f000 80b9 	beq.w	341885f4 <HAL_UART_Init+0x1d4>
34188482:	68a9      	ldr	r1, [r5, #8]
34188484:	6a20      	ldr	r0, [r4, #32]
34188486:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
3418848a:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
3418848e:	4303      	orrs	r3, r0
34188490:	430b      	orrs	r3, r1
34188492:	60ab      	str	r3, [r5, #8]
34188494:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34188496:	498c      	ldr	r1, [pc, #560]	@ (341886c8 <HAL_UART_Init+0x2a8>)
34188498:	f023 030f 	bic.w	r3, r3, #15
3418849c:	4333      	orrs	r3, r6
3418849e:	428d      	cmp	r5, r1
341884a0:	62eb      	str	r3, [r5, #44]	@ 0x2c
341884a2:	d02d      	beq.n	34188500 <HAL_UART_Init+0xe0>
341884a4:	4b89      	ldr	r3, [pc, #548]	@ (341886cc <HAL_UART_Init+0x2ac>)
341884a6:	429d      	cmp	r5, r3
341884a8:	d065      	beq.n	34188576 <HAL_UART_Init+0x156>
341884aa:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341884ae:	429d      	cmp	r5, r3
341884b0:	f000 8098 	beq.w	341885e4 <HAL_UART_Init+0x1c4>
341884b4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341884b8:	429d      	cmp	r5, r3
341884ba:	f000 8088 	beq.w	341885ce <HAL_UART_Init+0x1ae>
341884be:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
341884c2:	f000 8094 	beq.w	341885ee <HAL_UART_Init+0x1ce>
341884c6:	4b82      	ldr	r3, [pc, #520]	@ (341886d0 <HAL_UART_Init+0x2b0>)
341884c8:	429d      	cmp	r5, r3
341884ca:	f000 80da 	beq.w	34188682 <HAL_UART_Init+0x262>
341884ce:	4b81      	ldr	r3, [pc, #516]	@ (341886d4 <HAL_UART_Init+0x2b4>)
341884d0:	429d      	cmp	r5, r3
341884d2:	f000 80cc 	beq.w	3418866e <HAL_UART_Init+0x24e>
341884d6:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341884da:	429d      	cmp	r5, r3
341884dc:	f000 80d4 	beq.w	34188688 <HAL_UART_Init+0x268>
341884e0:	4b7d      	ldr	r3, [pc, #500]	@ (341886d8 <HAL_UART_Init+0x2b8>)
341884e2:	429d      	cmp	r5, r3
341884e4:	f040 80d3 	bne.w	3418868e <HAL_UART_Init+0x26e>
341884e8:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
341884ec:	e00a      	b.n	34188504 <HAL_UART_Init+0xe4>
341884ee:	4620      	mov	r0, r4
341884f0:	f7ff fe12 	bl	34188118 <UART_AdvFeatureConfig>
341884f4:	e7a8      	b.n	34188448 <HAL_UART_Init+0x28>
341884f6:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
341884fa:	f000 f9dd 	bl	341888b8 <HAL_UART_MspInit>
341884fe:	e798      	b.n	34188432 <HAL_UART_Init+0x12>
34188500:	f44f 7180 	mov.w	r1, #256	@ 0x100
34188504:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34188508:	f04f 0000 	mov.w	r0, #0
3418850c:	d03a      	beq.n	34188584 <HAL_UART_Init+0x164>
3418850e:	f7fe fcf3 	bl	34186ef8 <HAL_RCCEx_GetPeriphCLKFreq>
34188512:	b1c8      	cbz	r0, 34188548 <HAL_UART_Init+0x128>
34188514:	4a71      	ldr	r2, [pc, #452]	@ (341886dc <HAL_UART_Init+0x2bc>)
34188516:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34188518:	6863      	ldr	r3, [r4, #4]
3418851a:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
3418851e:	f64f 72ef 	movw	r2, #65519	@ 0xffef
34188522:	fbb0 f0f1 	udiv	r0, r0, r1
34188526:	eb00 0053 	add.w	r0, r0, r3, lsr #1
3418852a:	fbb0 f0f3 	udiv	r0, r0, r3
3418852e:	f1a0 0310 	sub.w	r3, r0, #16
34188532:	4293      	cmp	r3, r2
34188534:	d84e      	bhi.n	341885d4 <HAL_UART_Init+0x1b4>
34188536:	2200      	movs	r2, #0
34188538:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
3418853c:	6823      	ldr	r3, [r4, #0]
3418853e:	60d8      	str	r0, [r3, #12]
34188540:	6762      	str	r2, [r4, #116]	@ 0x74
34188542:	66a1      	str	r1, [r4, #104]	@ 0x68
34188544:	67a2      	str	r2, [r4, #120]	@ 0x78
34188546:	e005      	b.n	34188554 <HAL_UART_Init+0x134>
34188548:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
3418854c:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34188550:	6823      	ldr	r3, [r4, #0]
34188552:	66a2      	str	r2, [r4, #104]	@ 0x68
34188554:	685a      	ldr	r2, [r3, #4]
34188556:	4620      	mov	r0, r4
34188558:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
3418855c:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
34188560:	605a      	str	r2, [r3, #4]
34188562:	689a      	ldr	r2, [r3, #8]
34188564:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
34188568:	609a      	str	r2, [r3, #8]
3418856a:	681a      	ldr	r2, [r3, #0]
3418856c:	f042 0201 	orr.w	r2, r2, #1
34188570:	601a      	str	r2, [r3, #0]
34188572:	f7ff be29 	b.w	341881c8 <UART_CheckIdleState>
34188576:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
3418857a:	f44f 7100 	mov.w	r1, #512	@ 0x200
3418857e:	f04f 0000 	mov.w	r0, #0
34188582:	d1c4      	bne.n	3418850e <HAL_UART_Init+0xee>
34188584:	f7fe fcb8 	bl	34186ef8 <HAL_RCCEx_GetPeriphCLKFreq>
34188588:	2800      	cmp	r0, #0
3418858a:	d0dd      	beq.n	34188548 <HAL_UART_Init+0x128>
3418858c:	4a53      	ldr	r2, [pc, #332]	@ (341886dc <HAL_UART_Init+0x2bc>)
3418858e:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34188590:	6863      	ldr	r3, [r4, #4]
34188592:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34188596:	085a      	lsrs	r2, r3, #1
34188598:	fbb0 f0f1 	udiv	r0, r0, r1
3418859c:	eb02 0240 	add.w	r2, r2, r0, lsl #1
341885a0:	fbb2 f2f3 	udiv	r2, r2, r3
341885a4:	f64f 71ef 	movw	r1, #65519	@ 0xffef
341885a8:	f1a2 0310 	sub.w	r3, r2, #16
341885ac:	428b      	cmp	r3, r1
341885ae:	d811      	bhi.n	341885d4 <HAL_UART_Init+0x1b4>
341885b0:	2000      	movs	r0, #0
341885b2:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
341885b6:	f022 010f 	bic.w	r1, r2, #15
341885ba:	6823      	ldr	r3, [r4, #0]
341885bc:	b289      	uxth	r1, r1
341885be:	f3c2 0242 	ubfx	r2, r2, #1, #3
341885c2:	430a      	orrs	r2, r1
341885c4:	60da      	str	r2, [r3, #12]
341885c6:	6760      	str	r0, [r4, #116]	@ 0x74
341885c8:	66a5      	str	r5, [r4, #104]	@ 0x68
341885ca:	67a0      	str	r0, [r4, #120]	@ 0x78
341885cc:	e7c2      	b.n	34188554 <HAL_UART_Init+0x134>
341885ce:	f44f 6100 	mov.w	r1, #2048	@ 0x800
341885d2:	e797      	b.n	34188504 <HAL_UART_Init+0xe4>
341885d4:	2300      	movs	r3, #0
341885d6:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
341885da:	2001      	movs	r0, #1
341885dc:	6763      	str	r3, [r4, #116]	@ 0x74
341885de:	66a2      	str	r2, [r4, #104]	@ 0x68
341885e0:	67a3      	str	r3, [r4, #120]	@ 0x78
341885e2:	bd70      	pop	{r4, r5, r6, pc}
341885e4:	f44f 6180 	mov.w	r1, #1024	@ 0x400
341885e8:	e78c      	b.n	34188504 <HAL_UART_Init+0xe4>
341885ea:	2001      	movs	r0, #1
341885ec:	4770      	bx	lr
341885ee:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
341885f2:	e787      	b.n	34188504 <HAL_UART_Init+0xe4>
341885f4:	2000      	movs	r0, #0
341885f6:	2100      	movs	r1, #0
341885f8:	68aa      	ldr	r2, [r5, #8]
341885fa:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
341885fe:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34188602:	431a      	orrs	r2, r3
34188604:	60aa      	str	r2, [r5, #8]
34188606:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34188608:	f023 030f 	bic.w	r3, r3, #15
3418860c:	4333      	orrs	r3, r6
3418860e:	62eb      	str	r3, [r5, #44]	@ 0x2c
34188610:	f7fe fc72 	bl	34186ef8 <HAL_RCCEx_GetPeriphCLKFreq>
34188614:	b370      	cbz	r0, 34188674 <HAL_UART_Init+0x254>
34188616:	4b31      	ldr	r3, [pc, #196]	@ (341886dc <HAL_UART_Init+0x2bc>)
34188618:	6a62      	ldr	r2, [r4, #36]	@ 0x24
3418861a:	6865      	ldr	r5, [r4, #4]
3418861c:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
34188620:	eb05 0345 	add.w	r3, r5, r5, lsl #1
34188624:	fbb0 f1f2 	udiv	r1, r0, r2
34188628:	4299      	cmp	r1, r3
3418862a:	d3d3      	bcc.n	341885d4 <HAL_UART_Init+0x1b4>
3418862c:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
34188630:	d8d0      	bhi.n	341885d4 <HAL_UART_Init+0x1b4>
34188632:	2300      	movs	r3, #0
34188634:	4619      	mov	r1, r3
34188636:	f7f8 f8ab 	bl	34180790 <__aeabi_uldivmod>
3418863a:	0869      	lsrs	r1, r5, #1
3418863c:	4603      	mov	r3, r0
3418863e:	f44f 7680 	mov.w	r6, #256	@ 0x100
34188642:	4608      	mov	r0, r1
34188644:	2100      	movs	r1, #0
34188646:	462a      	mov	r2, r5
34188648:	fbe3 0106 	umlal	r0, r1, r3, r6
3418864c:	2300      	movs	r3, #0
3418864e:	f7f8 f89f 	bl	34180790 <__aeabi_uldivmod>
34188652:	4b23      	ldr	r3, [pc, #140]	@ (341886e0 <HAL_UART_Init+0x2c0>)
34188654:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
34188658:	429a      	cmp	r2, r3
3418865a:	d8bb      	bhi.n	341885d4 <HAL_UART_Init+0x1b4>
3418865c:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34188660:	2100      	movs	r1, #0
34188662:	6823      	ldr	r3, [r4, #0]
34188664:	60d8      	str	r0, [r3, #12]
34188666:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
3418866a:	66a2      	str	r2, [r4, #104]	@ 0x68
3418866c:	e772      	b.n	34188554 <HAL_UART_Init+0x134>
3418866e:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
34188672:	e747      	b.n	34188504 <HAL_UART_Init+0xe4>
34188674:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34188678:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
3418867c:	6823      	ldr	r3, [r4, #0]
3418867e:	66a2      	str	r2, [r4, #104]	@ 0x68
34188680:	e768      	b.n	34188554 <HAL_UART_Init+0x134>
34188682:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
34188686:	e73d      	b.n	34188504 <HAL_UART_Init+0xe4>
34188688:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
3418868c:	e73a      	b.n	34188504 <HAL_UART_Init+0xe4>
3418868e:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
34188692:	1a69      	subs	r1, r5, r1
34188694:	fab1 f181 	clz	r1, r1
34188698:	0949      	lsrs	r1, r1, #5
3418869a:	0449      	lsls	r1, r1, #17
3418869c:	e732      	b.n	34188504 <HAL_UART_Init+0xe4>
3418869e:	68aa      	ldr	r2, [r5, #8]
341886a0:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
341886a4:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
341886a8:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
341886ac:	431a      	orrs	r2, r3
341886ae:	60aa      	str	r2, [r5, #8]
341886b0:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
341886b2:	2100      	movs	r1, #0
341886b4:	f023 030f 	bic.w	r3, r3, #15
341886b8:	4333      	orrs	r3, r6
341886ba:	62eb      	str	r3, [r5, #44]	@ 0x2c
341886bc:	e7a8      	b.n	34188610 <HAL_UART_Init+0x1f0>
341886be:	bf00      	nop
341886c0:	cfff69f3 	.word	0xcfff69f3
341886c4:	56000c00 	.word	0x56000c00
341886c8:	52001000 	.word	0x52001000
341886cc:	50004400 	.word	0x50004400
341886d0:	52001400 	.word	0x52001400
341886d4:	50007800 	.word	0x50007800
341886d8:	52001800 	.word	0x52001800
341886dc:	3418bf98 	.word	0x3418bf98
341886e0:	000ffcff 	.word	0x000ffcff

341886e4 <HAL_UARTEx_DisableFifoMode>:
341886e4:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
341886e8:	2a01      	cmp	r2, #1
341886ea:	d017      	beq.n	3418871c <HAL_UARTEx_DisableFifoMode+0x38>
341886ec:	4603      	mov	r3, r0
341886ee:	2024      	movs	r0, #36	@ 0x24
341886f0:	2100      	movs	r1, #0
341886f2:	b430      	push	{r4, r5}
341886f4:	2520      	movs	r5, #32
341886f6:	681a      	ldr	r2, [r3, #0]
341886f8:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
341886fc:	6814      	ldr	r4, [r2, #0]
341886fe:	6810      	ldr	r0, [r2, #0]
34188700:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
34188704:	f020 0001 	bic.w	r0, r0, #1
34188708:	6010      	str	r0, [r2, #0]
3418870a:	6659      	str	r1, [r3, #100]	@ 0x64
3418870c:	6014      	str	r4, [r2, #0]
3418870e:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
34188712:	4608      	mov	r0, r1
34188714:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34188718:	bc30      	pop	{r4, r5}
3418871a:	4770      	bx	lr
3418871c:	2002      	movs	r0, #2
3418871e:	4770      	bx	lr

34188720 <HAL_UARTEx_SetTxFifoThreshold>:
34188720:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34188724:	2a01      	cmp	r2, #1
34188726:	d038      	beq.n	3418879a <HAL_UARTEx_SetTxFifoThreshold+0x7a>
34188728:	4603      	mov	r3, r0
3418872a:	2024      	movs	r0, #36	@ 0x24
3418872c:	681a      	ldr	r2, [r3, #0]
3418872e:	b570      	push	{r4, r5, r6, lr}
34188730:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34188734:	6814      	ldr	r4, [r2, #0]
34188736:	6810      	ldr	r0, [r2, #0]
34188738:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
3418873a:	f020 0001 	bic.w	r0, r0, #1
3418873e:	6010      	str	r0, [r2, #0]
34188740:	6890      	ldr	r0, [r2, #8]
34188742:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
34188746:	4301      	orrs	r1, r0
34188748:	6091      	str	r1, [r2, #8]
3418874a:	b31d      	cbz	r5, 34188794 <HAL_UARTEx_SetTxFifoThreshold+0x74>
3418874c:	6891      	ldr	r1, [r2, #8]
3418874e:	6890      	ldr	r0, [r2, #8]
34188750:	4e13      	ldr	r6, [pc, #76]	@ (341887a0 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
34188752:	4d14      	ldr	r5, [pc, #80]	@ (341887a4 <HAL_UARTEx_SetTxFifoThreshold+0x84>)
34188754:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34188758:	f3c1 6c42 	ubfx	ip, r1, #25, #3
3418875c:	f816 000e 	ldrb.w	r0, [r6, lr]
34188760:	f816 100c 	ldrb.w	r1, [r6, ip]
34188764:	f815 600e 	ldrb.w	r6, [r5, lr]
34188768:	f815 500c 	ldrb.w	r5, [r5, ip]
3418876c:	0100      	lsls	r0, r0, #4
3418876e:	0109      	lsls	r1, r1, #4
34188770:	fbb0 f0f6 	udiv	r0, r0, r6
34188774:	fbb1 f1f5 	udiv	r1, r1, r5
34188778:	f04f 0c00 	mov.w	ip, #0
3418877c:	2520      	movs	r5, #32
3418877e:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34188782:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34188786:	6014      	str	r4, [r2, #0]
34188788:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
3418878c:	4660      	mov	r0, ip
3418878e:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34188792:	bd70      	pop	{r4, r5, r6, pc}
34188794:	2101      	movs	r1, #1
34188796:	4608      	mov	r0, r1
34188798:	e7ee      	b.n	34188778 <HAL_UARTEx_SetTxFifoThreshold+0x58>
3418879a:	2002      	movs	r0, #2
3418879c:	4770      	bx	lr
3418879e:	bf00      	nop
341887a0:	3418bfb8 	.word	0x3418bfb8
341887a4:	3418bfb0 	.word	0x3418bfb0

341887a8 <HAL_UARTEx_SetRxFifoThreshold>:
341887a8:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
341887ac:	2a01      	cmp	r2, #1
341887ae:	d038      	beq.n	34188822 <HAL_UARTEx_SetRxFifoThreshold+0x7a>
341887b0:	4603      	mov	r3, r0
341887b2:	2024      	movs	r0, #36	@ 0x24
341887b4:	681a      	ldr	r2, [r3, #0]
341887b6:	b570      	push	{r4, r5, r6, lr}
341887b8:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
341887bc:	6814      	ldr	r4, [r2, #0]
341887be:	6810      	ldr	r0, [r2, #0]
341887c0:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
341887c2:	f020 0001 	bic.w	r0, r0, #1
341887c6:	6010      	str	r0, [r2, #0]
341887c8:	6890      	ldr	r0, [r2, #8]
341887ca:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
341887ce:	4301      	orrs	r1, r0
341887d0:	6091      	str	r1, [r2, #8]
341887d2:	b31d      	cbz	r5, 3418881c <HAL_UARTEx_SetRxFifoThreshold+0x74>
341887d4:	6891      	ldr	r1, [r2, #8]
341887d6:	6890      	ldr	r0, [r2, #8]
341887d8:	4e13      	ldr	r6, [pc, #76]	@ (34188828 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
341887da:	4d14      	ldr	r5, [pc, #80]	@ (3418882c <HAL_UARTEx_SetRxFifoThreshold+0x84>)
341887dc:	ea4f 7e50 	mov.w	lr, r0, lsr #29
341887e0:	f3c1 6c42 	ubfx	ip, r1, #25, #3
341887e4:	f816 000e 	ldrb.w	r0, [r6, lr]
341887e8:	f816 100c 	ldrb.w	r1, [r6, ip]
341887ec:	f815 600e 	ldrb.w	r6, [r5, lr]
341887f0:	f815 500c 	ldrb.w	r5, [r5, ip]
341887f4:	0100      	lsls	r0, r0, #4
341887f6:	0109      	lsls	r1, r1, #4
341887f8:	fbb0 f0f6 	udiv	r0, r0, r6
341887fc:	fbb1 f1f5 	udiv	r1, r1, r5
34188800:	f04f 0c00 	mov.w	ip, #0
34188804:	2520      	movs	r5, #32
34188806:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
3418880a:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
3418880e:	6014      	str	r4, [r2, #0]
34188810:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34188814:	4660      	mov	r0, ip
34188816:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
3418881a:	bd70      	pop	{r4, r5, r6, pc}
3418881c:	2101      	movs	r1, #1
3418881e:	4608      	mov	r0, r1
34188820:	e7ee      	b.n	34188800 <HAL_UARTEx_SetRxFifoThreshold+0x58>
34188822:	2002      	movs	r0, #2
34188824:	4770      	bx	lr
34188826:	bf00      	nop
34188828:	3418bfb8 	.word	0x3418bfb8
3418882c:	3418bfb0 	.word	0x3418bfb0

34188830 <BSP_LED_Init>:
34188830:	2140      	movs	r1, #64	@ 0x40
34188832:	b5f0      	push	{r4, r5, r6, r7, lr}
34188834:	4a14      	ldr	r2, [pc, #80]	@ (34188888 <BSP_LED_Init+0x58>)
34188836:	b089      	sub	sp, #36	@ 0x24
34188838:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
3418883c:	4603      	mov	r3, r0
3418883e:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
34188842:	b9d0      	cbnz	r0, 3418887a <BSP_LED_Init+0x4a>
34188844:	9200      	str	r2, [sp, #0]
34188846:	9a00      	ldr	r2, [sp, #0]
34188848:	2701      	movs	r7, #1
3418884a:	2400      	movs	r4, #0
3418884c:	2203      	movs	r2, #3
3418884e:	480f      	ldr	r0, [pc, #60]	@ (3418888c <BSP_LED_Init+0x5c>)
34188850:	490f      	ldr	r1, [pc, #60]	@ (34188890 <BSP_LED_Init+0x60>)
34188852:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
34188856:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
3418885a:	4628      	mov	r0, r5
3418885c:	a903      	add	r1, sp, #12
3418885e:	e9cd 4205 	strd	r4, r2, [sp, #20]
34188862:	e9cd 6703 	strd	r6, r7, [sp, #12]
34188866:	f7f9 fc51 	bl	3418210c <HAL_GPIO_Init>
3418886a:	4628      	mov	r0, r5
3418886c:	463a      	mov	r2, r7
3418886e:	4631      	mov	r1, r6
34188870:	f7f9 fe46 	bl	34182500 <HAL_GPIO_WritePin>
34188874:	4620      	mov	r0, r4
34188876:	b009      	add	sp, #36	@ 0x24
34188878:	bdf0      	pop	{r4, r5, r6, r7, pc}
3418887a:	2801      	cmp	r0, #1
3418887c:	bf0b      	itete	eq
3418887e:	9201      	streq	r2, [sp, #4]
34188880:	9202      	strne	r2, [sp, #8]
34188882:	9a01      	ldreq	r2, [sp, #4]
34188884:	9a02      	ldrne	r2, [sp, #8]
34188886:	e7df      	b.n	34188848 <BSP_LED_Init+0x18>
34188888:	56028000 	.word	0x56028000
3418888c:	3418bfc0 	.word	0x3418bfc0
34188890:	3418bfcc 	.word	0x3418bfcc

34188894 <BSP_LED_On>:
34188894:	b508      	push	{r3, lr}
34188896:	4905      	ldr	r1, [pc, #20]	@ (341888ac <BSP_LED_On+0x18>)
34188898:	4b05      	ldr	r3, [pc, #20]	@ (341888b0 <BSP_LED_On+0x1c>)
3418889a:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
3418889e:	2200      	movs	r2, #0
341888a0:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
341888a4:	f7f9 fe2c 	bl	34182500 <HAL_GPIO_WritePin>
341888a8:	2000      	movs	r0, #0
341888aa:	bd08      	pop	{r3, pc}
341888ac:	3418bfcc 	.word	0x3418bfcc
341888b0:	3418bfc0 	.word	0x3418bfc0

341888b4 <HAL_MspInit>:
341888b4:	4770      	bx	lr
341888b6:	bf00      	nop

341888b8 <HAL_UART_MspInit>:
341888b8:	b570      	push	{r4, r5, r6, lr}
341888ba:	2100      	movs	r1, #0
341888bc:	4604      	mov	r4, r0
341888be:	b0ec      	sub	sp, #432	@ 0x1b0
341888c0:	f44f 72c8 	mov.w	r2, #400	@ 0x190
341888c4:	a808      	add	r0, sp, #32
341888c6:	e9cd 1102 	strd	r1, r1, [sp, #8]
341888ca:	e9cd 1104 	strd	r1, r1, [sp, #16]
341888ce:	9106      	str	r1, [sp, #24]
341888d0:	f001 fc5e 	bl	3418a190 <memset>
341888d4:	4b1c      	ldr	r3, [pc, #112]	@ (34188948 <HAL_UART_MspInit+0x90>)
341888d6:	6822      	ldr	r2, [r4, #0]
341888d8:	429a      	cmp	r2, r3
341888da:	d001      	beq.n	341888e0 <HAL_UART_MspInit+0x28>
341888dc:	b06c      	add	sp, #432	@ 0x1b0
341888de:	bd70      	pop	{r4, r5, r6, pc}
341888e0:	2200      	movs	r2, #0
341888e2:	f44f 7380 	mov.w	r3, #256	@ 0x100
341888e6:	4919      	ldr	r1, [pc, #100]	@ (3418894c <HAL_UART_MspInit+0x94>)
341888e8:	a808      	add	r0, sp, #32
341888ea:	e9cd 2308 	strd	r2, r3, [sp, #32]
341888ee:	915c      	str	r1, [sp, #368]	@ 0x170
341888f0:	f7fa fea4 	bl	3418363c <HAL_RCCEx_PeriphCLKConfig>
341888f4:	b9d8      	cbnz	r0, 3418892e <HAL_UART_MspInit+0x76>
341888f6:	2410      	movs	r4, #16
341888f8:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 34188938 <HAL_UART_MspInit+0x80>
341888fc:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 34188940 <HAL_UART_MspInit+0x88>
34188900:	2507      	movs	r5, #7
34188902:	4b13      	ldr	r3, [pc, #76]	@ (34188950 <HAL_UART_MspInit+0x98>)
34188904:	a902      	add	r1, sp, #8
34188906:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
3418890a:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
3418890e:	4811      	ldr	r0, [pc, #68]	@ (34188954 <HAL_UART_MspInit+0x9c>)
34188910:	9601      	str	r6, [sp, #4]
34188912:	9e01      	ldr	r6, [sp, #4]
34188914:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
34188918:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
3418891c:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34188920:	9300      	str	r3, [sp, #0]
34188922:	9b00      	ldr	r3, [sp, #0]
34188924:	9506      	str	r5, [sp, #24]
34188926:	f7f9 fbf1 	bl	3418210c <HAL_GPIO_Init>
3418892a:	b06c      	add	sp, #432	@ 0x1b0
3418892c:	bd70      	pop	{r4, r5, r6, pc}
3418892e:	f7f8 fab3 	bl	34180e98 <Error_Handler>
34188932:	e7e0      	b.n	341888f6 <HAL_UART_MspInit+0x3e>
34188934:	f3af 8000 	nop.w
34188938:	00000060 	.word	0x00000060
3418893c:	00000002 	.word	0x00000002
34188940:	00000001 	.word	0x00000001
34188944:	00000003 	.word	0x00000003
34188948:	52001000 	.word	0x52001000
3418894c:	07000030 	.word	0x07000030
34188950:	56028000 	.word	0x56028000
34188954:	56021000 	.word	0x56021000

34188958 <NMI_Handler>:
34188958:	e7fe      	b.n	34188958 <NMI_Handler>
3418895a:	bf00      	nop

3418895c <HardFault_Handler>:
3418895c:	e7fe      	b.n	3418895c <HardFault_Handler>
3418895e:	bf00      	nop

34188960 <MemManage_Handler>:
34188960:	e7fe      	b.n	34188960 <MemManage_Handler>
34188962:	bf00      	nop

34188964 <BusFault_Handler>:
34188964:	e7fe      	b.n	34188964 <BusFault_Handler>
34188966:	bf00      	nop

34188968 <UsageFault_Handler>:
34188968:	e7fe      	b.n	34188968 <UsageFault_Handler>
3418896a:	bf00      	nop

3418896c <SecureFault_Handler>:
3418896c:	e7fe      	b.n	3418896c <SecureFault_Handler>
3418896e:	bf00      	nop

34188970 <SVC_Handler>:
34188970:	4770      	bx	lr
34188972:	bf00      	nop

34188974 <DebugMon_Handler>:
34188974:	4770      	bx	lr
34188976:	bf00      	nop

34188978 <PendSV_Handler>:
34188978:	4770      	bx	lr
3418897a:	bf00      	nop

3418897c <SysTick_Handler>:
3418897c:	f7f9 bb4e 	b.w	3418201c <HAL_IncTick>

34188980 <_getpid>:
34188980:	2001      	movs	r0, #1
34188982:	4770      	bx	lr

34188984 <_kill>:
34188984:	b508      	push	{r3, lr}
34188986:	f001 fc55 	bl	3418a234 <__errno>
3418898a:	2216      	movs	r2, #22
3418898c:	4603      	mov	r3, r0
3418898e:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188992:	601a      	str	r2, [r3, #0]
34188994:	bd08      	pop	{r3, pc}
34188996:	bf00      	nop

34188998 <_exit>:
34188998:	b508      	push	{r3, lr}
3418899a:	f001 fc4b 	bl	3418a234 <__errno>
3418899e:	2316      	movs	r3, #22
341889a0:	6003      	str	r3, [r0, #0]
341889a2:	e7fe      	b.n	341889a2 <_exit+0xa>

341889a4 <_read>:
341889a4:	b570      	push	{r4, r5, r6, lr}
341889a6:	1e16      	subs	r6, r2, #0
341889a8:	dd07      	ble.n	341889ba <_read+0x16>
341889aa:	460c      	mov	r4, r1
341889ac:	198d      	adds	r5, r1, r6
341889ae:	f3af 8000 	nop.w
341889b2:	f804 0b01 	strb.w	r0, [r4], #1
341889b6:	42a5      	cmp	r5, r4
341889b8:	d1f9      	bne.n	341889ae <_read+0xa>
341889ba:	4630      	mov	r0, r6
341889bc:	bd70      	pop	{r4, r5, r6, pc}
341889be:	bf00      	nop

341889c0 <_write>:
341889c0:	b570      	push	{r4, r5, r6, lr}
341889c2:	1e16      	subs	r6, r2, #0
341889c4:	dd07      	ble.n	341889d6 <_write+0x16>
341889c6:	460c      	mov	r4, r1
341889c8:	198d      	adds	r5, r1, r6
341889ca:	f814 0b01 	ldrb.w	r0, [r4], #1
341889ce:	f7f8 fa53 	bl	34180e78 <__io_putchar>
341889d2:	42a5      	cmp	r5, r4
341889d4:	d1f9      	bne.n	341889ca <_write+0xa>
341889d6:	4630      	mov	r0, r6
341889d8:	bd70      	pop	{r4, r5, r6, pc}
341889da:	bf00      	nop

341889dc <_close>:
341889dc:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341889e0:	4770      	bx	lr
341889e2:	bf00      	nop

341889e4 <_fstat>:
341889e4:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
341889e8:	2000      	movs	r0, #0
341889ea:	604b      	str	r3, [r1, #4]
341889ec:	4770      	bx	lr
341889ee:	bf00      	nop

341889f0 <_isatty>:
341889f0:	2001      	movs	r0, #1
341889f2:	4770      	bx	lr

341889f4 <_lseek>:
341889f4:	2000      	movs	r0, #0
341889f6:	4770      	bx	lr

341889f8 <_sbrk>:
341889f8:	490d      	ldr	r1, [pc, #52]	@ (34188a30 <_sbrk+0x38>)
341889fa:	4603      	mov	r3, r0
341889fc:	b510      	push	{r4, lr}
341889fe:	4a0d      	ldr	r2, [pc, #52]	@ (34188a34 <_sbrk+0x3c>)
34188a00:	4c0d      	ldr	r4, [pc, #52]	@ (34188a38 <_sbrk+0x40>)
34188a02:	6808      	ldr	r0, [r1, #0]
34188a04:	1b12      	subs	r2, r2, r4
34188a06:	b120      	cbz	r0, 34188a12 <_sbrk+0x1a>
34188a08:	4403      	add	r3, r0
34188a0a:	4293      	cmp	r3, r2
34188a0c:	d807      	bhi.n	34188a1e <_sbrk+0x26>
34188a0e:	600b      	str	r3, [r1, #0]
34188a10:	bd10      	pop	{r4, pc}
34188a12:	4c0a      	ldr	r4, [pc, #40]	@ (34188a3c <_sbrk+0x44>)
34188a14:	4620      	mov	r0, r4
34188a16:	4403      	add	r3, r0
34188a18:	4293      	cmp	r3, r2
34188a1a:	600c      	str	r4, [r1, #0]
34188a1c:	d9f7      	bls.n	34188a0e <_sbrk+0x16>
34188a1e:	f001 fc09 	bl	3418a234 <__errno>
34188a22:	220c      	movs	r2, #12
34188a24:	4603      	mov	r3, r0
34188a26:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188a2a:	601a      	str	r2, [r3, #0]
34188a2c:	bd10      	pop	{r4, pc}
34188a2e:	bf00      	nop
34188a30:	341c5154 	.word	0x341c5154
34188a34:	34200000 	.word	0x34200000
34188a38:	00002000 	.word	0x00002000
34188a3c:	341c52a8 	.word	0x341c52a8

34188a40 <SystemInit>:
34188a40:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
34188a44:	4b54      	ldr	r3, [pc, #336]	@ (34188b98 <SystemInit+0x158>)
34188a46:	4c55      	ldr	r4, [pc, #340]	@ (34188b9c <SystemInit+0x15c>)
34188a48:	2200      	movs	r2, #0
34188a4a:	609c      	str	r4, [r3, #8]
34188a4c:	2001      	movs	r0, #1
34188a4e:	f04f 0e04 	mov.w	lr, #4
34188a52:	2705      	movs	r7, #5
34188a54:	2606      	movs	r6, #6
34188a56:	2407      	movs	r4, #7
34188a58:	f04f 0902 	mov.w	r9, #2
34188a5c:	f04f 0803 	mov.w	r8, #3
34188a60:	f240 2587 	movw	r5, #647	@ 0x287
34188a64:	494e      	ldr	r1, [pc, #312]	@ (34188ba0 <SystemInit+0x160>)
34188a66:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
34188a6a:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
34188a6e:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
34188a72:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
34188a76:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
34188a7a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a7e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a82:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
34188a86:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a8a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a8e:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
34188a92:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188a96:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188a9a:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
34188a9e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188aa2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188aa6:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
34188aaa:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188aae:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188ab2:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
34188ab6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188aba:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188abe:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
34188ac2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188ac6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188aca:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
34188ace:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188ad2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188ad6:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
34188ada:	4c32      	ldr	r4, [pc, #200]	@ (34188ba4 <SystemInit+0x164>)
34188adc:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188ae0:	689a      	ldr	r2, [r3, #8]
34188ae2:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
34188ae6:	6122      	str	r2, [r4, #16]
34188ae8:	4a2f      	ldr	r2, [pc, #188]	@ (34188ba8 <SystemInit+0x168>)
34188aea:	2740      	movs	r7, #64	@ 0x40
34188aec:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
34188af0:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188af4:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
34188af8:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
34188afc:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
34188b00:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
34188b04:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
34188b08:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
34188b0c:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
34188b10:	6565      	str	r5, [r4, #84]	@ 0x54
34188b12:	65e5      	str	r5, [r4, #92]	@ 0x5c
34188b14:	6465      	str	r5, [r4, #68]	@ 0x44
34188b16:	64e5      	str	r5, [r4, #76]	@ 0x4c
34188b18:	6665      	str	r5, [r4, #100]	@ 0x64
34188b1a:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188b1c:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
34188b20:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188b22:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188b24:	f045 0510 	orr.w	r5, r5, #16
34188b28:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188b2a:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
34188b2c:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
34188b30:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34188b34:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
34188b38:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188b3c:	f042 0210 	orr.w	r2, r2, #16
34188b40:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188b44:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188b48:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188b4c:	f022 0210 	bic.w	r2, r2, #16
34188b50:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
34188b54:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
34188b58:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
34188b5c:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
34188b60:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
34188b64:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188b68:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
34188b6c:	6922      	ldr	r2, [r4, #16]
34188b6e:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
34188b72:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34188b76:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
34188b7a:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
34188b7e:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
34188b82:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
34188b86:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
34188b8a:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
34188b8e:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
34188b92:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
34188b96:	bf00      	nop
34188b98:	e000ed00 	.word	0xe000ed00
34188b9c:	34180400 	.word	0x34180400
34188ba0:	56028000 	.word	0x56028000
34188ba4:	56008000 	.word	0x56008000
34188ba8:	56024800 	.word	0x56024800

34188bac <SystemCoreClockUpdate>:
34188bac:	4a71      	ldr	r2, [pc, #452]	@ (34188d74 <SystemCoreClockUpdate+0x1c8>)
34188bae:	6a13      	ldr	r3, [r2, #32]
34188bb0:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188bb4:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188bb8:	d03a      	beq.n	34188c30 <SystemCoreClockUpdate+0x84>
34188bba:	d808      	bhi.n	34188bce <SystemCoreClockUpdate+0x22>
34188bbc:	2b00      	cmp	r3, #0
34188bbe:	d03b      	beq.n	34188c38 <SystemCoreClockUpdate+0x8c>
34188bc0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188bc2:	0598      	lsls	r0, r3, #22
34188bc4:	d444      	bmi.n	34188c50 <SystemCoreClockUpdate+0xa4>
34188bc6:	4b6c      	ldr	r3, [pc, #432]	@ (34188d78 <SystemCoreClockUpdate+0x1cc>)
34188bc8:	4a6c      	ldr	r2, [pc, #432]	@ (34188d7c <SystemCoreClockUpdate+0x1d0>)
34188bca:	6013      	str	r3, [r2, #0]
34188bcc:	4770      	bx	lr
34188bce:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188bd2:	d139      	bne.n	34188c48 <SystemCoreClockUpdate+0x9c>
34188bd4:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188bd8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188bdc:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188be0:	d03a      	beq.n	34188c58 <SystemCoreClockUpdate+0xac>
34188be2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188be6:	f000 8089 	beq.w	34188cfc <SystemCoreClockUpdate+0x150>
34188bea:	2b00      	cmp	r3, #0
34188bec:	d17b      	bne.n	34188ce6 <SystemCoreClockUpdate+0x13a>
34188bee:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188bf2:	0119      	lsls	r1, r3, #4
34188bf4:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188bf8:	f140 808c 	bpl.w	34188d14 <SystemCoreClockUpdate+0x168>
34188bfc:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188c00:	f000 809f 	beq.w	34188d42 <SystemCoreClockUpdate+0x196>
34188c04:	f200 8092 	bhi.w	34188d2c <SystemCoreClockUpdate+0x180>
34188c08:	2800      	cmp	r0, #0
34188c0a:	f000 8088 	beq.w	34188d1e <SystemCoreClockUpdate+0x172>
34188c0e:	4b59      	ldr	r3, [pc, #356]	@ (34188d74 <SystemCoreClockUpdate+0x1c8>)
34188c10:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188c12:	059b      	lsls	r3, r3, #22
34188c14:	f100 80a3 	bmi.w	34188d5e <SystemCoreClockUpdate+0x1b2>
34188c18:	4b57      	ldr	r3, [pc, #348]	@ (34188d78 <SystemCoreClockUpdate+0x1cc>)
34188c1a:	4a56      	ldr	r2, [pc, #344]	@ (34188d74 <SystemCoreClockUpdate+0x1c8>)
34188c1c:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
34188c20:	f3c2 4207 	ubfx	r2, r2, #16, #8
34188c24:	3201      	adds	r2, #1
34188c26:	fbb3 f3f2 	udiv	r3, r3, r2
34188c2a:	4a54      	ldr	r2, [pc, #336]	@ (34188d7c <SystemCoreClockUpdate+0x1d0>)
34188c2c:	6013      	str	r3, [r2, #0]
34188c2e:	4770      	bx	lr
34188c30:	4b53      	ldr	r3, [pc, #332]	@ (34188d80 <SystemCoreClockUpdate+0x1d4>)
34188c32:	4a52      	ldr	r2, [pc, #328]	@ (34188d7c <SystemCoreClockUpdate+0x1d0>)
34188c34:	6013      	str	r3, [r2, #0]
34188c36:	4770      	bx	lr
34188c38:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188c3a:	4b52      	ldr	r3, [pc, #328]	@ (34188d84 <SystemCoreClockUpdate+0x1d8>)
34188c3c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188c40:	40d3      	lsrs	r3, r2
34188c42:	4a4e      	ldr	r2, [pc, #312]	@ (34188d7c <SystemCoreClockUpdate+0x1d0>)
34188c44:	6013      	str	r3, [r2, #0]
34188c46:	4770      	bx	lr
34188c48:	2300      	movs	r3, #0
34188c4a:	4a4c      	ldr	r2, [pc, #304]	@ (34188d7c <SystemCoreClockUpdate+0x1d0>)
34188c4c:	6013      	str	r3, [r2, #0]
34188c4e:	4770      	bx	lr
34188c50:	4b4d      	ldr	r3, [pc, #308]	@ (34188d88 <SystemCoreClockUpdate+0x1dc>)
34188c52:	4a4a      	ldr	r2, [pc, #296]	@ (34188d7c <SystemCoreClockUpdate+0x1d0>)
34188c54:	6013      	str	r3, [r2, #0]
34188c56:	4770      	bx	lr
34188c58:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188c5c:	0119      	lsls	r1, r3, #4
34188c5e:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188c62:	d4cb      	bmi.n	34188bfc <SystemCoreClockUpdate+0x50>
34188c64:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188c68:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188c6c:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188c70:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188c74:	ee07 3a90 	vmov	s15, r3
34188c78:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188c7c:	ee06 3a90 	vmov	s13, r3
34188c80:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188c84:	ee06 3a10 	vmov	s12, r3
34188c88:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188c8c:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188c90:	ee05 ca90 	vmov	s11, ip
34188c94:	ee07 3a10 	vmov	s14, r3
34188c98:	d05e      	beq.n	34188d58 <SystemCoreClockUpdate+0x1ac>
34188c9a:	d84c      	bhi.n	34188d36 <SystemCoreClockUpdate+0x18a>
34188c9c:	2800      	cmp	r0, #0
34188c9e:	d052      	beq.n	34188d46 <SystemCoreClockUpdate+0x19a>
34188ca0:	4b34      	ldr	r3, [pc, #208]	@ (34188d74 <SystemCoreClockUpdate+0x1c8>)
34188ca2:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188ca4:	059a      	lsls	r2, r3, #22
34188ca6:	d561      	bpl.n	34188d6c <SystemCoreClockUpdate+0x1c0>
34188ca8:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188d88 <SystemCoreClockUpdate+0x1dc>
34188cac:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188cb0:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188cb4:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188cb8:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188d8c <SystemCoreClockUpdate+0x1e0>
34188cbc:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188cc0:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188cc4:	ee67 7a85 	vmul.f32	s15, s15, s10
34188cc8:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188ccc:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188cd0:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188cd4:	ee26 7a07 	vmul.f32	s14, s12, s14
34188cd8:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188cdc:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188ce0:	ee17 3a90 	vmov	r3, s15
34188ce4:	e799      	b.n	34188c1a <SystemCoreClockUpdate+0x6e>
34188ce6:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188cea:	0119      	lsls	r1, r3, #4
34188cec:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188cf0:	d484      	bmi.n	34188bfc <SystemCoreClockUpdate+0x50>
34188cf2:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188cf6:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188cfa:	e7b7      	b.n	34188c6c <SystemCoreClockUpdate+0xc0>
34188cfc:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188d00:	0119      	lsls	r1, r3, #4
34188d02:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188d06:	f53f af79 	bmi.w	34188bfc <SystemCoreClockUpdate+0x50>
34188d0a:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188d0e:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188d12:	e7ab      	b.n	34188c6c <SystemCoreClockUpdate+0xc0>
34188d14:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188d18:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188d1c:	e7a6      	b.n	34188c6c <SystemCoreClockUpdate+0xc0>
34188d1e:	4a15      	ldr	r2, [pc, #84]	@ (34188d74 <SystemCoreClockUpdate+0x1c8>)
34188d20:	4b18      	ldr	r3, [pc, #96]	@ (34188d84 <SystemCoreClockUpdate+0x1d8>)
34188d22:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188d24:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188d28:	40d3      	lsrs	r3, r2
34188d2a:	e776      	b.n	34188c1a <SystemCoreClockUpdate+0x6e>
34188d2c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188d30:	d11a      	bne.n	34188d68 <SystemCoreClockUpdate+0x1bc>
34188d32:	4b17      	ldr	r3, [pc, #92]	@ (34188d90 <SystemCoreClockUpdate+0x1e4>)
34188d34:	e771      	b.n	34188c1a <SystemCoreClockUpdate+0x6e>
34188d36:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188d3a:	d112      	bne.n	34188d62 <SystemCoreClockUpdate+0x1b6>
34188d3c:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188d90 <SystemCoreClockUpdate+0x1e4>
34188d40:	e7b4      	b.n	34188cac <SystemCoreClockUpdate+0x100>
34188d42:	4b0f      	ldr	r3, [pc, #60]	@ (34188d80 <SystemCoreClockUpdate+0x1d4>)
34188d44:	e769      	b.n	34188c1a <SystemCoreClockUpdate+0x6e>
34188d46:	4a0b      	ldr	r2, [pc, #44]	@ (34188d74 <SystemCoreClockUpdate+0x1c8>)
34188d48:	4b0e      	ldr	r3, [pc, #56]	@ (34188d84 <SystemCoreClockUpdate+0x1d8>)
34188d4a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188d4c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188d50:	40d3      	lsrs	r3, r2
34188d52:	ee05 3a10 	vmov	s10, r3
34188d56:	e7a9      	b.n	34188cac <SystemCoreClockUpdate+0x100>
34188d58:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 34188d80 <SystemCoreClockUpdate+0x1d4>
34188d5c:	e7a6      	b.n	34188cac <SystemCoreClockUpdate+0x100>
34188d5e:	4b0a      	ldr	r3, [pc, #40]	@ (34188d88 <SystemCoreClockUpdate+0x1dc>)
34188d60:	e75b      	b.n	34188c1a <SystemCoreClockUpdate+0x6e>
34188d62:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188d94 <SystemCoreClockUpdate+0x1e8>
34188d66:	e7a3      	b.n	34188cb0 <SystemCoreClockUpdate+0x104>
34188d68:	2300      	movs	r3, #0
34188d6a:	e756      	b.n	34188c1a <SystemCoreClockUpdate+0x6e>
34188d6c:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188d78 <SystemCoreClockUpdate+0x1cc>
34188d70:	e79c      	b.n	34188cac <SystemCoreClockUpdate+0x100>
34188d72:	bf00      	nop
34188d74:	56028000 	.word	0x56028000
34188d78:	003d0900 	.word	0x003d0900
34188d7c:	341c0368 	.word	0x341c0368
34188d80:	02dc6c00 	.word	0x02dc6c00
34188d84:	03d09000 	.word	0x03d09000
34188d88:	00f42400 	.word	0x00f42400
34188d8c:	33800000 	.word	0x33800000
34188d90:	00bb8000 	.word	0x00bb8000
34188d94:	00000000 	.word	0x00000000

34188d98 <__acle_se_SECURE_SystemCoreClockUpdate>:
34188d98:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
34188d9c:	4a6f      	ldr	r2, [pc, #444]	@ (34188f5c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188d9e:	6a13      	ldr	r3, [r2, #32]
34188da0:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34188da4:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34188da8:	d036      	beq.n	34188e18 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
34188daa:	d806      	bhi.n	34188dba <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
34188dac:	2b00      	cmp	r3, #0
34188dae:	d03d      	beq.n	34188e2c <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
34188db0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34188db2:	0598      	lsls	r0, r3, #22
34188db4:	d442      	bmi.n	34188e3c <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
34188db6:	486a      	ldr	r0, [pc, #424]	@ (34188f60 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188db8:	e02f      	b.n	34188e1a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188dba:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34188dbe:	d13b      	bne.n	34188e38 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
34188dc0:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
34188dc4:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34188dc8:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34188dcc:	d038      	beq.n	34188e40 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
34188dce:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34188dd2:	f000 8087 	beq.w	34188ee4 <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
34188dd6:	2b00      	cmp	r3, #0
34188dd8:	d179      	bne.n	34188ece <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
34188dda:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34188dde:	0119      	lsls	r1, r3, #4
34188de0:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188de4:	f140 808a 	bpl.w	34188efc <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
34188de8:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188dec:	f000 809d 	beq.w	34188f2a <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
34188df0:	f200 8090 	bhi.w	34188f14 <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
34188df4:	2800      	cmp	r0, #0
34188df6:	f000 8086 	beq.w	34188f06 <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
34188dfa:	4b58      	ldr	r3, [pc, #352]	@ (34188f5c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188dfc:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188dfe:	059b      	lsls	r3, r3, #22
34188e00:	f100 80a1 	bmi.w	34188f46 <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
34188e04:	4856      	ldr	r0, [pc, #344]	@ (34188f60 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
34188e06:	4b55      	ldr	r3, [pc, #340]	@ (34188f5c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188e08:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
34188e0c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34188e10:	3301      	adds	r3, #1
34188e12:	fbb0 f0f3 	udiv	r0, r0, r3
34188e16:	e000      	b.n	34188e1a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188e18:	4852      	ldr	r0, [pc, #328]	@ (34188f64 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188e1a:	4b53      	ldr	r3, [pc, #332]	@ (34188f68 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
34188e1c:	6018      	str	r0, [r3, #0]
34188e1e:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
34188e22:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
34188e26:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
34188e2a:	4774      	bxns	lr
34188e2c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34188e2e:	484f      	ldr	r0, [pc, #316]	@ (34188f6c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188e30:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188e34:	40d8      	lsrs	r0, r3
34188e36:	e7f0      	b.n	34188e1a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188e38:	2000      	movs	r0, #0
34188e3a:	e7ee      	b.n	34188e1a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188e3c:	484c      	ldr	r0, [pc, #304]	@ (34188f70 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188e3e:	e7ec      	b.n	34188e1a <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188e40:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188e44:	0119      	lsls	r1, r3, #4
34188e46:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188e4a:	d4cd      	bmi.n	34188de8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188e4c:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188e50:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188e54:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188e58:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188e5c:	ee07 3a90 	vmov	s15, r3
34188e60:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188e64:	ee06 3a90 	vmov	s13, r3
34188e68:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188e6c:	ee06 3a10 	vmov	s12, r3
34188e70:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188e74:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188e78:	ee05 ca90 	vmov	s11, ip
34188e7c:	ee07 3a10 	vmov	s14, r3
34188e80:	d05e      	beq.n	34188f40 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
34188e82:	d84c      	bhi.n	34188f1e <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
34188e84:	2800      	cmp	r0, #0
34188e86:	d052      	beq.n	34188f2e <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
34188e88:	4b34      	ldr	r3, [pc, #208]	@ (34188f5c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188e8a:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188e8c:	059a      	lsls	r2, r3, #22
34188e8e:	d561      	bpl.n	34188f54 <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
34188e90:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188f70 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
34188e94:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188e98:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188e9c:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188ea0:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188f74 <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
34188ea4:	eee6 7aa4 	vfma.f32	s15, s13, s9
34188ea8:	eef8 5ae5 	vcvt.f32.s32	s11, s11
34188eac:	ee67 7a85 	vmul.f32	s15, s15, s10
34188eb0:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34188eb4:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34188eb8:	eec7 6aa5 	vdiv.f32	s13, s15, s11
34188ebc:	ee26 7a07 	vmul.f32	s14, s12, s14
34188ec0:	eec6 7a87 	vdiv.f32	s15, s13, s14
34188ec4:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34188ec8:	ee17 0a90 	vmov	r0, s15
34188ecc:	e79b      	b.n	34188e06 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188ece:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34188ed2:	0119      	lsls	r1, r3, #4
34188ed4:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188ed8:	d486      	bmi.n	34188de8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188eda:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
34188ede:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
34188ee2:	e7b7      	b.n	34188e54 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188ee4:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34188ee8:	0119      	lsls	r1, r3, #4
34188eea:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188eee:	f53f af7b 	bmi.w	34188de8 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188ef2:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188ef6:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
34188efa:	e7ab      	b.n	34188e54 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188efc:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188f00:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188f04:	e7a6      	b.n	34188e54 <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
34188f06:	4b15      	ldr	r3, [pc, #84]	@ (34188f5c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188f08:	4818      	ldr	r0, [pc, #96]	@ (34188f6c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188f0a:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34188f0c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188f10:	40d8      	lsrs	r0, r3
34188f12:	e778      	b.n	34188e06 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188f14:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188f18:	d11a      	bne.n	34188f50 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
34188f1a:	4817      	ldr	r0, [pc, #92]	@ (34188f78 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
34188f1c:	e773      	b.n	34188e06 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188f1e:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188f22:	d112      	bne.n	34188f4a <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
34188f24:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188f78 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
34188f28:	e7b4      	b.n	34188e94 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188f2a:	480e      	ldr	r0, [pc, #56]	@ (34188f64 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188f2c:	e76b      	b.n	34188e06 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188f2e:	4a0b      	ldr	r2, [pc, #44]	@ (34188f5c <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188f30:	4b0e      	ldr	r3, [pc, #56]	@ (34188f6c <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188f32:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188f34:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188f38:	40d3      	lsrs	r3, r2
34188f3a:	ee05 3a10 	vmov	s10, r3
34188f3e:	e7a9      	b.n	34188e94 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188f40:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 34188f64 <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
34188f44:	e7a6      	b.n	34188e94 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188f46:	480a      	ldr	r0, [pc, #40]	@ (34188f70 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188f48:	e75d      	b.n	34188e06 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188f4a:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188f7c <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
34188f4e:	e7a3      	b.n	34188e98 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188f50:	2000      	movs	r0, #0
34188f52:	e758      	b.n	34188e06 <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188f54:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188f60 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188f58:	e79c      	b.n	34188e94 <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188f5a:	bf00      	nop
34188f5c:	56028000 	.word	0x56028000
34188f60:	003d0900 	.word	0x003d0900
34188f64:	02dc6c00 	.word	0x02dc6c00
34188f68:	341c0368 	.word	0x341c0368
34188f6c:	03d09000 	.word	0x03d09000
34188f70:	00f42400 	.word	0x00f42400
34188f74:	33800000 	.word	0x33800000
34188f78:	00bb8000 	.word	0x00bb8000
34188f7c:	00000000 	.word	0x00000000

34188f80 <Reset_Handler>:
34188f80:	480f      	ldr	r0, [pc, #60]	@ (34188fc0 <LoopForever+0x4>)
34188f82:	f380 880a 	msr	MSPLIM, r0
34188f86:	480f      	ldr	r0, [pc, #60]	@ (34188fc4 <LoopForever+0x8>)
34188f88:	4685      	mov	sp, r0
34188f8a:	f7ff fd59 	bl	34188a40 <SystemInit>
34188f8e:	480e      	ldr	r0, [pc, #56]	@ (34188fc8 <LoopForever+0xc>)
34188f90:	490e      	ldr	r1, [pc, #56]	@ (34188fcc <LoopForever+0x10>)
34188f92:	4a0f      	ldr	r2, [pc, #60]	@ (34188fd0 <LoopForever+0x14>)
34188f94:	2300      	movs	r3, #0
34188f96:	e002      	b.n	34188f9e <LoopCopyDataInit>

34188f98 <CopyDataInit>:
34188f98:	58d4      	ldr	r4, [r2, r3]
34188f9a:	50c4      	str	r4, [r0, r3]
34188f9c:	3304      	adds	r3, #4

34188f9e <LoopCopyDataInit>:
34188f9e:	18c4      	adds	r4, r0, r3
34188fa0:	428c      	cmp	r4, r1
34188fa2:	d3f9      	bcc.n	34188f98 <CopyDataInit>
34188fa4:	4a0b      	ldr	r2, [pc, #44]	@ (34188fd4 <LoopForever+0x18>)
34188fa6:	4c0c      	ldr	r4, [pc, #48]	@ (34188fd8 <LoopForever+0x1c>)
34188fa8:	2300      	movs	r3, #0
34188faa:	e001      	b.n	34188fb0 <LoopFillZerobss>

34188fac <FillZerobss>:
34188fac:	6013      	str	r3, [r2, #0]
34188fae:	3204      	adds	r2, #4

34188fb0 <LoopFillZerobss>:
34188fb0:	42a2      	cmp	r2, r4
34188fb2:	d3fb      	bcc.n	34188fac <FillZerobss>
34188fb4:	f001 f944 	bl	3418a240 <__libc_init_array>
34188fb8:	f7f8 f80e 	bl	34180fd8 <main>

34188fbc <LoopForever>:
34188fbc:	e7fe      	b.n	34188fbc <LoopForever>
34188fbe:	0000      	.short	0x0000
34188fc0:	341fe000 	.word	0x341fe000
34188fc4:	34200000 	.word	0x34200000
34188fc8:	341c0000 	.word	0x341c0000
34188fcc:	341c0534 	.word	0x341c0534
34188fd0:	3418c354 	.word	0x3418c354
34188fd4:	341c0540 	.word	0x341c0540
34188fd8:	341c52a4 	.word	0x341c52a4

34188fdc <ADC1_2_IRQHandler>:
34188fdc:	e7fe      	b.n	34188fdc <ADC1_2_IRQHandler>
	...

34188fe0 <arm_dot_prod_f16>:
34188fe0:	b530      	push	{r4, r5, lr}
34188fe2:	f240 0400 	movw	r4, #0
34188fe6:	08d5      	lsrs	r5, r2, #3
34188fe8:	eea6 4b30 	vdup.16	q3, r4
34188fec:	d00f      	beq.n	3418900e <arm_dot_prod_f16+0x2e>
34188fee:	460c      	mov	r4, r1
34188ff0:	4684      	mov	ip, r0
34188ff2:	f045 e001 	dls	lr, r5
34188ff6:	ecbc 5e88 	vldrh.u16	q2, [ip], #16
34188ffa:	ecb4 3e88 	vldrh.u16	q1, [r4], #16
34188ffe:	ef14 6c52 	vfma.f16	q3, q2, q1
34189002:	f00f c009 	le	lr, 34188ff6 <arm_dot_prod_f16+0x16>
34189006:	eb01 1105 	add.w	r1, r1, r5, lsl #4
3418900a:	eb00 1005 	add.w	r0, r0, r5, lsl #4
3418900e:	f012 0207 	ands.w	r2, r2, #7
34189012:	d009      	beq.n	34189028 <arm_dot_prod_f16+0x48>
34189014:	f012 e801 	vctp.16	r2
34189018:	ed90 5e80 	vldrh.u16	q2, [r0, #0]
3418901c:	ed91 3e80 	vldrh.u16	q1, [r1, #0]
34189020:	fe71 0f4d 	vpst
34189024:	ef14 6c52 	vfmat.f16	q3, q2, q1
34189028:	ffb4 40c6 	vrev32.16	q2, q3
3418902c:	ef14 4d46 	vadd.f16	q2, q2, q3
34189030:	ffb8 6044 	vrev64.32	q3, q2
34189034:	ef16 6d44 	vadd.f16	q3, q3, q2
34189038:	ee97 2b30 	vmov.u16	r2, d7[0]
3418903c:	eef0 5a46 	vmov.f32	s11, s12
34189040:	ee07 2990 	vmov.f16	s15, r2
34189044:	ee75 79a7 	vadd.f16	s15, s11, s15
34189048:	edc3 7900 	vstr.16	s15, [r3]
3418904c:	bd30      	pop	{r4, r5, pc}
3418904e:	bf00      	nop

34189050 <arm_fir_decimate_f32>:
34189050:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189054:	ed2d 8b10 	vpush	{d8-d15}
34189058:	7806      	ldrb	r6, [r0, #0]
3418905a:	468c      	mov	ip, r1
3418905c:	fbb3 f7f6 	udiv	r7, r3, r6
34189060:	8843      	ldrh	r3, [r0, #2]
34189062:	6841      	ldr	r1, [r0, #4]
34189064:	b08d      	sub	sp, #52	@ 0x34
34189066:	6884      	ldr	r4, [r0, #8]
34189068:	f103 4580 	add.w	r5, r3, #1073741824	@ 0x40000000
3418906c:	9103      	str	r1, [sp, #12]
3418906e:	3d01      	subs	r5, #1
34189070:	f007 0103 	and.w	r1, r7, #3
34189074:	08bf      	lsrs	r7, r7, #2
34189076:	4686      	mov	lr, r0
34189078:	eb04 0585 	add.w	r5, r4, r5, lsl #2
3418907c:	9108      	str	r1, [sp, #32]
3418907e:	f000 81bd 	beq.w	341893fc <arm_fir_decimate_f32+0x3ac>
34189082:	f003 0003 	and.w	r0, r3, #3
34189086:	9903      	ldr	r1, [sp, #12]
34189088:	f020 e801 	vctp.32	r0
3418908c:	9004      	str	r0, [sp, #16]
3418908e:	0898      	lsrs	r0, r3, #2
34189090:	eb01 1100 	add.w	r1, r1, r0, lsl #4
34189094:	9106      	str	r1, [sp, #24]
34189096:	9903      	ldr	r1, [sp, #12]
34189098:	ef80 c050 	vmov.i32	q6, #0	@ 0x00000000
3418909c:	eb01 1100 	add.w	r1, r1, r0, lsl #4
341890a0:	9107      	str	r1, [sp, #28]
341890a2:	4631      	mov	r1, r6
341890a4:	4666      	mov	r6, ip
341890a6:	e9cd 2700 	strd	r2, r7, [sp]
341890aa:	e9cd 3709 	strd	r3, r7, [sp, #36]	@ 0x24
341890ae:	9005      	str	r0, [sp, #20]
341890b0:	ea4f 1b00 	mov.w	fp, r0, lsl #4
341890b4:	f8cd e008 	str.w	lr, [sp, #8]
341890b8:	920b      	str	r2, [sp, #44]	@ 0x2c
341890ba:	462a      	mov	r2, r5
341890bc:	4633      	mov	r3, r6
341890be:	f041 e001 	dls	lr, r1
341890c2:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
341890c6:	eca2 7f04 	vstrw.32	q3, [r2], #16
341890ca:	f00f c007 	le	lr, 341890c2 <arm_fir_decimate_f32+0x72>
341890ce:	2300      	movs	r3, #0
341890d0:	eea4 3b10 	vdup.32	q2, r3
341890d4:	9b02      	ldr	r3, [sp, #8]
341890d6:	ef24 2154 	vmov	q1, q2
341890da:	f893 8000 	ldrb.w	r8, [r3]
341890de:	9b05      	ldr	r3, [sp, #20]
341890e0:	eb04 0cc8 	add.w	ip, r4, r8, lsl #3
341890e4:	ef24 0154 	vmov	q0, q2
341890e8:	eb05 1501 	add.w	r5, r5, r1, lsl #4
341890ec:	eb06 1601 	add.w	r6, r6, r1, lsl #4
341890f0:	eb04 0a88 	add.w	sl, r4, r8, lsl #2
341890f4:	eb0c 0988 	add.w	r9, ip, r8, lsl #2
341890f8:	2b00      	cmp	r3, #0
341890fa:	f000 80ab 	beq.w	34189254 <arm_fir_decimate_f32+0x204>
341890fe:	9a06      	ldr	r2, [sp, #24]
34189100:	9b03      	ldr	r3, [sp, #12]
34189102:	ef24 8154 	vmov	q4, q2
34189106:	eba2 0e03 	sub.w	lr, r2, r3
3418910a:	f1ae 0e10 	sub.w	lr, lr, #16
3418910e:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
34189112:	f10e 0e01 	add.w	lr, lr, #1
34189116:	f04e e001 	dls	lr, lr
3418911a:	464f      	mov	r7, r9
3418911c:	4660      	mov	r0, ip
3418911e:	4651      	mov	r1, sl
34189120:	4622      	mov	r2, r4
34189122:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
34189126:	ecb2 bf04 	vldrw.u32	q5, [r2], #16
3418912a:	ef0a 4c56 	vfma.f32	q2, q5, q3
3418912e:	ecb1 bf04 	vldrw.u32	q5, [r1], #16
34189132:	ecb0 ff04 	vldrw.u32	q7, [r0], #16
34189136:	ef0a 8c56 	vfma.f32	q4, q5, q3
3418913a:	ecb7 bf04 	vldrw.u32	q5, [r7], #16
3418913e:	ef0e 0c56 	vfma.f32	q0, q7, q3
34189142:	ef0a 2c56 	vfma.f32	q1, q5, q3
34189146:	f00f c015 	le	lr, 34189122 <arm_fir_decimate_f32+0xd2>
3418914a:	9a07      	ldr	r2, [sp, #28]
3418914c:	44d9      	add	r9, fp
3418914e:	44dc      	add	ip, fp
34189150:	44da      	add	sl, fp
34189152:	eb04 030b 	add.w	r3, r4, fp
34189156:	9904      	ldr	r1, [sp, #16]
34189158:	b199      	cbz	r1, 34189182 <arm_fir_decimate_f32+0x132>
3418915a:	fe71 0f4d 	vpst
3418915e:	ed92 7f00 	vldrwt.u32	q3, [r2, #0]
34189162:	ed93 bf00 	vldrw.u32	q5, [r3, #0]
34189166:	ef0a 4c56 	vfma.f32	q2, q5, q3
3418916a:	ed9a bf00 	vldrw.u32	q5, [sl, #0]
3418916e:	ef0a 8c56 	vfma.f32	q4, q5, q3
34189172:	ed9c bf00 	vldrw.u32	q5, [ip, #0]
34189176:	ef0a 0c56 	vfma.f32	q0, q5, q3
3418917a:	ed99 bf00 	vldrw.u32	q5, [r9, #0]
3418917e:	ef0a 2c56 	vfma.f32	q1, q5, q3
34189182:	ee34 3b10 	vmov.32	r3, d4[1]
34189186:	ee0a 3a90 	vmov	s21, r3
3418918a:	ee38 3b10 	vmov.32	r3, d8[1]
3418918e:	ee0a 3a10 	vmov	s20, r3
34189192:	ee30 3b10 	vmov.32	r3, d0[1]
34189196:	ee35 cb10 	vmov.32	ip, d5[1]
3418919a:	eeb0 6a44 	vmov.f32	s12, s8
3418919e:	eb04 1408 	add.w	r4, r4, r8, lsl #4
341891a2:	ee15 8b10 	vmov.32	r8, d5[0]
341891a6:	ee05 3a10 	vmov	s10, r3
341891aa:	ee11 3b10 	vmov.32	r3, d1[0]
341891ae:	ee30 7a05 	vadd.f32	s14, s0, s10
341891b2:	ee05 3a90 	vmov	s11, r3
341891b6:	ee05 8a10 	vmov	s10, r8
341891ba:	ee19 ab10 	vmov.32	sl, d9[0]
341891be:	ee36 6a2a 	vadd.f32	s12, s12, s21
341891c2:	ee32 3b10 	vmov.32	r3, d2[1]
341891c6:	ee36 6a05 	vadd.f32	s12, s12, s10
341891ca:	ee37 7a25 	vadd.f32	s14, s14, s11
341891ce:	ee39 9b10 	vmov.32	r9, d9[1]
341891d2:	ee05 ca90 	vmov	s11, ip
341891d6:	ee78 6a0a 	vadd.f32	s13, s16, s20
341891da:	ee05 aa10 	vmov	s10, sl
341891de:	ee04 3a10 	vmov	s8, r3
341891e2:	ee36 6a25 	vadd.f32	s12, s12, s11
341891e6:	ee13 3b10 	vmov.32	r3, d3[0]
341891ea:	ee05 9a90 	vmov	s11, r9
341891ee:	ee31 0b10 	vmov.32	r0, d1[1]
341891f2:	ee76 6a85 	vadd.f32	s13, s13, s10
341891f6:	ee04 3a90 	vmov	s9, r3
341891fa:	ee76 6aa5 	vadd.f32	s13, s13, s11
341891fe:	ee16 3a10 	vmov	r3, s12
34189202:	ee05 0a90 	vmov	s11, r0
34189206:	ee33 1b10 	vmov.32	r1, d3[1]
3418920a:	ee72 7a04 	vadd.f32	s15, s4, s8
3418920e:	ee37 7a25 	vadd.f32	s14, s14, s11
34189212:	ee0c 3b10 	vmov.32	d12[0], r3
34189216:	ee77 7aa4 	vadd.f32	s15, s15, s9
3418921a:	ee16 3a90 	vmov	r3, s13
3418921e:	ee05 1a90 	vmov	s11, r1
34189222:	ee2c 3b10 	vmov.32	d12[1], r3
34189226:	ee77 7aa5 	vadd.f32	s15, s15, s11
3418922a:	ee17 3a10 	vmov	r3, s14
3418922e:	ee0d 3b10 	vmov.32	d13[0], r3
34189232:	ee17 3a90 	vmov	r3, s15
34189236:	ee2d 3b10 	vmov.32	d13[1], r3
3418923a:	9b00      	ldr	r3, [sp, #0]
3418923c:	461a      	mov	r2, r3
3418923e:	3310      	adds	r3, #16
34189240:	ed82 df00 	vstrw.32	q6, [r2, #0]
34189244:	9300      	str	r3, [sp, #0]
34189246:	9b01      	ldr	r3, [sp, #4]
34189248:	3b01      	subs	r3, #1
3418924a:	9301      	str	r3, [sp, #4]
3418924c:	d007      	beq.n	3418925e <arm_fir_decimate_f32+0x20e>
3418924e:	9b02      	ldr	r3, [sp, #8]
34189250:	7819      	ldrb	r1, [r3, #0]
34189252:	e732      	b.n	341890ba <arm_fir_decimate_f32+0x6a>
34189254:	4623      	mov	r3, r4
34189256:	ef24 8154 	vmov	q4, q2
3418925a:	9a03      	ldr	r2, [sp, #12]
3418925c:	e77b      	b.n	34189156 <arm_fir_decimate_f32+0x106>
3418925e:	46b4      	mov	ip, r6
34189260:	e9dd 3709 	ldrd	r3, r7, [sp, #36]	@ 0x24
34189264:	f8dd e008 	ldr.w	lr, [sp, #8]
34189268:	9a0b      	ldr	r2, [sp, #44]	@ 0x2c
3418926a:	f8de 0008 	ldr.w	r0, [lr, #8]
3418926e:	eb02 1207 	add.w	r2, r2, r7, lsl #4
34189272:	9908      	ldr	r1, [sp, #32]
34189274:	2900      	cmp	r1, #0
34189276:	f000 8091 	beq.w	3418939c <arm_fir_decimate_f32+0x34c>
3418927a:	9e03      	ldr	r6, [sp, #12]
3418927c:	ea4f 0993 	mov.w	r9, r3, lsr #2
34189280:	f003 0b03 	and.w	fp, r3, #3
34189284:	eb06 1609 	add.w	r6, r6, r9, lsl #4
34189288:	f02b e801 	vctp.32	fp
3418928c:	e9cd 6301 	strd	r6, r3, [sp, #4]
34189290:	ea4f 1809 	mov.w	r8, r9, lsl #4
34189294:	f8cd b000 	str.w	fp, [sp]
34189298:	9004      	str	r0, [sp, #16]
3418929a:	468b      	mov	fp, r1
3418929c:	4648      	mov	r0, r9
3418929e:	4666      	mov	r6, ip
341892a0:	46f1      	mov	r9, lr
341892a2:	f89e 7000 	ldrb.w	r7, [lr]
341892a6:	f107 3aff 	add.w	sl, r7, #4294967295	@ 0xffffffff
341892aa:	f1ba 0f05 	cmp.w	sl, #5
341892ae:	f240 8097 	bls.w	341893e0 <arm_fir_decimate_f32+0x390>
341892b2:	1f2b      	subs	r3, r5, #4
341892b4:	eba3 0c06 	sub.w	ip, r3, r6
341892b8:	f1bc 0f08 	cmp.w	ip, #8
341892bc:	4629      	mov	r1, r5
341892be:	4633      	mov	r3, r6
341892c0:	f240 808e 	bls.w	341893e0 <arm_fir_decimate_f32+0x390>
341892c4:	f1a7 0c04 	sub.w	ip, r7, #4
341892c8:	ea4f 0c9c 	mov.w	ip, ip, lsr #2
341892cc:	f10c 0c01 	add.w	ip, ip, #1
341892d0:	f04c e001 	dls	lr, ip
341892d4:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
341892d8:	eca1 7f04 	vstrw.32	q3, [r1], #16
341892dc:	f00f c007 	le	lr, 341892d4 <arm_fir_decimate_f32+0x284>
341892e0:	ebb7 0f8c 	cmp.w	r7, ip, lsl #2
341892e4:	ea4f 038c 	mov.w	r3, ip, lsl #2
341892e8:	d011      	beq.n	3418930e <arm_fir_decimate_f32+0x2be>
341892ea:	eb06 110c 	add.w	r1, r6, ip, lsl #4
341892ee:	1afb      	subs	r3, r7, r3
341892f0:	680f      	ldr	r7, [r1, #0]
341892f2:	eb05 1c0c 	add.w	ip, r5, ip, lsl #4
341892f6:	2b01      	cmp	r3, #1
341892f8:	f8cc 7000 	str.w	r7, [ip]
341892fc:	d007      	beq.n	3418930e <arm_fir_decimate_f32+0x2be>
341892fe:	684f      	ldr	r7, [r1, #4]
34189300:	2b02      	cmp	r3, #2
34189302:	f8cc 7004 	str.w	r7, [ip, #4]
34189306:	d002      	beq.n	3418930e <arm_fir_decimate_f32+0x2be>
34189308:	688b      	ldr	r3, [r1, #8]
3418930a:	f8cc 3008 	str.w	r3, [ip, #8]
3418930e:	2300      	movs	r3, #0
34189310:	3504      	adds	r5, #4
34189312:	3604      	adds	r6, #4
34189314:	eea6 3b10 	vdup.32	q3, r3
34189318:	eb05 058a 	add.w	r5, r5, sl, lsl #2
3418931c:	eb06 068a 	add.w	r6, r6, sl, lsl #2
34189320:	2800      	cmp	r0, #0
34189322:	d068      	beq.n	341893f6 <arm_fir_decimate_f32+0x3a6>
34189324:	f1a8 0e10 	sub.w	lr, r8, #16
34189328:	ea4f 1e1e 	mov.w	lr, lr, lsr #4
3418932c:	f10e 0e01 	add.w	lr, lr, #1
34189330:	f04e e001 	dls	lr, lr
34189334:	4623      	mov	r3, r4
34189336:	9903      	ldr	r1, [sp, #12]
34189338:	eb04 0708 	add.w	r7, r4, r8
3418933c:	ecb1 3f04 	vldrw.u32	q1, [r1], #16
34189340:	ecb3 5f04 	vldrw.u32	q2, [r3], #16
34189344:	ef04 6c52 	vfma.f32	q3, q2, q1
34189348:	f00f c009 	le	lr, 3418933c <arm_fir_decimate_f32+0x2ec>
3418934c:	9b01      	ldr	r3, [sp, #4]
3418934e:	9900      	ldr	r1, [sp, #0]
34189350:	b139      	cbz	r1, 34189362 <arm_fir_decimate_f32+0x312>
34189352:	fe71 0f4d 	vpst
34189356:	ed93 3f00 	vldrwt.u32	q1, [r3, #0]
3418935a:	ed97 5f00 	vldrw.u32	q2, [r7, #0]
3418935e:	ef04 6c52 	vfma.f32	q3, q2, q1
34189362:	ee36 ab10 	vmov.32	sl, d6[1]
34189366:	ee37 1b10 	vmov.32	r1, d7[1]
3418936a:	ee17 cb10 	vmov.32	ip, d7[0]
3418936e:	ee07 aa90 	vmov	s15, sl
34189372:	ee07 ca10 	vmov	s14, ip
34189376:	ee76 7a27 	vadd.f32	s15, s12, s15
3418937a:	ee77 7a87 	vadd.f32	s15, s15, s14
3418937e:	ee07 1a10 	vmov	s14, r1
34189382:	ee77 7a87 	vadd.f32	s15, s15, s14
34189386:	f899 7000 	ldrb.w	r7, [r9]
3418938a:	f1bb 0b01 	subs.w	fp, fp, #1
3418938e:	ece2 7a01 	vstmia	r2!, {s15}
34189392:	eb04 0487 	add.w	r4, r4, r7, lsl #2
34189396:	d186      	bne.n	341892a6 <arm_fir_decimate_f32+0x256>
34189398:	9b02      	ldr	r3, [sp, #8]
3418939a:	9804      	ldr	r0, [sp, #16]
3418939c:	3b01      	subs	r3, #1
3418939e:	089d      	lsrs	r5, r3, #2
341893a0:	4602      	mov	r2, r0
341893a2:	d00d      	beq.n	341893c0 <arm_fir_decimate_f32+0x370>
341893a4:	4601      	mov	r1, r0
341893a6:	4622      	mov	r2, r4
341893a8:	f045 e001 	dls	lr, r5
341893ac:	ecb2 7f04 	vldrw.u32	q3, [r2], #16
341893b0:	eca1 7f04 	vstrw.32	q3, [r1], #16
341893b4:	f00f c007 	le	lr, 341893ac <arm_fir_decimate_f32+0x35c>
341893b8:	eb00 1205 	add.w	r2, r0, r5, lsl #4
341893bc:	eb04 1405 	add.w	r4, r4, r5, lsl #4
341893c0:	f013 0303 	ands.w	r3, r3, #3
341893c4:	d007      	beq.n	341893d6 <arm_fir_decimate_f32+0x386>
341893c6:	f023 e801 	vctp.32	r3
341893ca:	ed94 7f00 	vldrw.u32	q3, [r4, #0]
341893ce:	fe71 0f4d 	vpst
341893d2:	ed82 7f00 	vstrwt.32	q3, [r2, #0]
341893d6:	b00d      	add	sp, #52	@ 0x34
341893d8:	ecbd 8b10 	vpop	{d8-d15}
341893dc:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341893e0:	f047 e001 	dls	lr, r7
341893e4:	4629      	mov	r1, r5
341893e6:	4633      	mov	r3, r6
341893e8:	f853 7b04 	ldr.w	r7, [r3], #4
341893ec:	f841 7b04 	str.w	r7, [r1], #4
341893f0:	f00f c007 	le	lr, 341893e8 <arm_fir_decimate_f32+0x398>
341893f4:	e78b      	b.n	3418930e <arm_fir_decimate_f32+0x2be>
341893f6:	4627      	mov	r7, r4
341893f8:	9b03      	ldr	r3, [sp, #12]
341893fa:	e7a8      	b.n	3418934e <arm_fir_decimate_f32+0x2fe>
341893fc:	4620      	mov	r0, r4
341893fe:	e738      	b.n	34189272 <arm_fir_decimate_f32+0x222>

34189400 <arm_fir_decimate_init_f32>:
34189400:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
34189402:	e9dd 7e06 	ldrd	r7, lr, [sp, #24]
34189406:	fbbe f4f2 	udiv	r4, lr, r2
3418940a:	fb02 e414 	mls	r4, r2, r4, lr
3418940e:	b984      	cbnz	r4, 34189432 <arm_fir_decimate_init_f32+0x32>
34189410:	4605      	mov	r5, r0
34189412:	4616      	mov	r6, r2
34189414:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
34189418:	44f4      	add	ip, lr
3418941a:	6043      	str	r3, [r0, #4]
3418941c:	8041      	strh	r1, [r0, #2]
3418941e:	ea4f 028c 	mov.w	r2, ip, lsl #2
34189422:	4621      	mov	r1, r4
34189424:	4638      	mov	r0, r7
34189426:	f000 feb3 	bl	3418a190 <memset>
3418942a:	702e      	strb	r6, [r5, #0]
3418942c:	4620      	mov	r0, r4
3418942e:	60af      	str	r7, [r5, #8]
34189430:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
34189432:	f06f 0001 	mvn.w	r0, #1
34189436:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}

34189438 <arm_copy_f16>:
34189438:	b500      	push	{lr}
3418943a:	f012 e001 	dlstp.16	lr, r2
3418943e:	ecb0 7e88 	vldrh.u16	q3, [r0], #16
34189442:	eca1 7e88 	vstrh.16	q3, [r1], #16
34189446:	f01f c007 	letp	lr, 3418943e <arm_copy_f16+0x6>
3418944a:	bd00      	pop	{pc}

3418944c <arm_copy_f32>:
3418944c:	b510      	push	{r4, lr}
3418944e:	0894      	lsrs	r4, r2, #2
34189450:	d00d      	beq.n	3418946e <arm_copy_f32+0x22>
34189452:	468c      	mov	ip, r1
34189454:	4603      	mov	r3, r0
34189456:	f044 e001 	dls	lr, r4
3418945a:	ecb3 7f04 	vldrw.u32	q3, [r3], #16
3418945e:	ecac 7f04 	vstrw.32	q3, [ip], #16
34189462:	f00f c007 	le	lr, 3418945a <arm_copy_f32+0xe>
34189466:	eb01 1104 	add.w	r1, r1, r4, lsl #4
3418946a:	eb00 1004 	add.w	r0, r0, r4, lsl #4
3418946e:	f012 0203 	ands.w	r2, r2, #3
34189472:	d009      	beq.n	34189488 <arm_copy_f32+0x3c>
34189474:	6803      	ldr	r3, [r0, #0]
34189476:	2a01      	cmp	r2, #1
34189478:	600b      	str	r3, [r1, #0]
3418947a:	d005      	beq.n	34189488 <arm_copy_f32+0x3c>
3418947c:	6843      	ldr	r3, [r0, #4]
3418947e:	2a02      	cmp	r2, #2
34189480:	604b      	str	r3, [r1, #4]
34189482:	bf1c      	itt	ne
34189484:	6883      	ldrne	r3, [r0, #8]
34189486:	608b      	strne	r3, [r1, #8]
34189488:	bd10      	pop	{r4, pc}
3418948a:	bf00      	nop

3418948c <arm_fill_f16>:
3418948c:	ee10 3910 	vmov.f16	r3, s0
34189490:	b500      	push	{lr}
34189492:	f011 e001 	dlstp.16	lr, r1
34189496:	eea6 3b30 	vdup.16	q3, r3
3418949a:	eca0 7e88 	vstrh.16	q3, [r0], #16
3418949e:	f01f c007 	letp	lr, 34189496 <arm_fill_f16+0xa>
341894a2:	bd00      	pop	{pc}

341894a4 <arm_fill_f32>:
341894a4:	ea5f 0c91 	movs.w	ip, r1, lsr #2
341894a8:	ee10 2a10 	vmov	r2, s0
341894ac:	d016      	beq.n	341894dc <arm_fill_f32+0x38>
341894ae:	b500      	push	{lr}
341894b0:	4603      	mov	r3, r0
341894b2:	eea6 2b10 	vdup.32	q3, r2
341894b6:	f04c e001 	dls	lr, ip
341894ba:	eca3 7f04 	vstrw.32	q3, [r3], #16
341894be:	f00f c005 	le	lr, 341894ba <arm_fill_f32+0x16>
341894c2:	f011 0103 	ands.w	r1, r1, #3
341894c6:	eb00 100c 	add.w	r0, r0, ip, lsl #4
341894ca:	d006      	beq.n	341894da <arm_fill_f32+0x36>
341894cc:	2901      	cmp	r1, #1
341894ce:	6002      	str	r2, [r0, #0]
341894d0:	d003      	beq.n	341894da <arm_fill_f32+0x36>
341894d2:	2902      	cmp	r1, #2
341894d4:	6042      	str	r2, [r0, #4]
341894d6:	bf18      	it	ne
341894d8:	6082      	strne	r2, [r0, #8]
341894da:	bd00      	pop	{pc}
341894dc:	f011 0103 	ands.w	r1, r1, #3
341894e0:	d00a      	beq.n	341894f8 <arm_fill_f32+0x54>
341894e2:	2901      	cmp	r1, #1
341894e4:	ed80 0a00 	vstr	s0, [r0]
341894e8:	d006      	beq.n	341894f8 <arm_fill_f32+0x54>
341894ea:	2902      	cmp	r1, #2
341894ec:	ed80 0a01 	vstr	s0, [r0, #4]
341894f0:	d002      	beq.n	341894f8 <arm_fill_f32+0x54>
341894f2:	ed80 0a02 	vstr	s0, [r0, #8]
341894f6:	4770      	bx	lr
341894f8:	4770      	bx	lr
341894fa:	bf00      	nop

341894fc <__cvt>:
341894fc:	b5f0      	push	{r4, r5, r6, r7, lr}
341894fe:	ed2d 8b02 	vpush	{d8}
34189502:	eeb0 8b40 	vmov.f64	d8, d0
34189506:	b085      	sub	sp, #20
34189508:	4617      	mov	r7, r2
3418950a:	460c      	mov	r4, r1
3418950c:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
3418950e:	ee18 2a90 	vmov	r2, s17
34189512:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189514:	f025 0520 	bic.w	r5, r5, #32
34189518:	2a00      	cmp	r2, #0
3418951a:	bfb6      	itet	lt
3418951c:	222d      	movlt	r2, #45	@ 0x2d
3418951e:	2200      	movge	r2, #0
34189520:	eeb1 8b40 	vneglt.f64	d8, d0
34189524:	2d46      	cmp	r5, #70	@ 0x46
34189526:	701a      	strb	r2, [r3, #0]
34189528:	d004      	beq.n	34189534 <__cvt+0x38>
3418952a:	2d45      	cmp	r5, #69	@ 0x45
3418952c:	d100      	bne.n	34189530 <__cvt+0x34>
3418952e:	3401      	adds	r4, #1
34189530:	2102      	movs	r1, #2
34189532:	e000      	b.n	34189536 <__cvt+0x3a>
34189534:	2103      	movs	r1, #3
34189536:	ab03      	add	r3, sp, #12
34189538:	eeb0 0b48 	vmov.f64	d0, d8
3418953c:	4622      	mov	r2, r4
3418953e:	9301      	str	r3, [sp, #4]
34189540:	ab02      	add	r3, sp, #8
34189542:	9300      	str	r3, [sp, #0]
34189544:	4633      	mov	r3, r6
34189546:	f000 ff4b 	bl	3418a3e0 <_dtoa_r>
3418954a:	2d47      	cmp	r5, #71	@ 0x47
3418954c:	d114      	bne.n	34189578 <__cvt+0x7c>
3418954e:	07fb      	lsls	r3, r7, #31
34189550:	d50a      	bpl.n	34189568 <__cvt+0x6c>
34189552:	1902      	adds	r2, r0, r4
34189554:	eeb5 8b40 	vcmp.f64	d8, #0.0
34189558:	2130      	movs	r1, #48	@ 0x30
3418955a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418955e:	bf08      	it	eq
34189560:	9203      	streq	r2, [sp, #12]
34189562:	9b03      	ldr	r3, [sp, #12]
34189564:	4293      	cmp	r3, r2
34189566:	d319      	bcc.n	3418959c <__cvt+0xa0>
34189568:	9b03      	ldr	r3, [sp, #12]
3418956a:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418956c:	1a1b      	subs	r3, r3, r0
3418956e:	6013      	str	r3, [r2, #0]
34189570:	b005      	add	sp, #20
34189572:	ecbd 8b02 	vpop	{d8}
34189576:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189578:	2d46      	cmp	r5, #70	@ 0x46
3418957a:	eb00 0204 	add.w	r2, r0, r4
3418957e:	d1e9      	bne.n	34189554 <__cvt+0x58>
34189580:	7803      	ldrb	r3, [r0, #0]
34189582:	2b30      	cmp	r3, #48	@ 0x30
34189584:	d107      	bne.n	34189596 <__cvt+0x9a>
34189586:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418958a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418958e:	bf1c      	itt	ne
34189590:	f1c4 0401 	rsbne	r4, r4, #1
34189594:	6034      	strne	r4, [r6, #0]
34189596:	6833      	ldr	r3, [r6, #0]
34189598:	441a      	add	r2, r3
3418959a:	e7db      	b.n	34189554 <__cvt+0x58>
3418959c:	1c5c      	adds	r4, r3, #1
3418959e:	9403      	str	r4, [sp, #12]
341895a0:	7019      	strb	r1, [r3, #0]
341895a2:	e7de      	b.n	34189562 <__cvt+0x66>

341895a4 <__exponent>:
341895a4:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
341895a6:	2900      	cmp	r1, #0
341895a8:	7002      	strb	r2, [r0, #0]
341895aa:	bfba      	itte	lt
341895ac:	4249      	neglt	r1, r1
341895ae:	232d      	movlt	r3, #45	@ 0x2d
341895b0:	232b      	movge	r3, #43	@ 0x2b
341895b2:	2909      	cmp	r1, #9
341895b4:	7043      	strb	r3, [r0, #1]
341895b6:	dd28      	ble.n	3418960a <__exponent+0x66>
341895b8:	f10d 0407 	add.w	r4, sp, #7
341895bc:	270a      	movs	r7, #10
341895be:	4625      	mov	r5, r4
341895c0:	4622      	mov	r2, r4
341895c2:	3c01      	subs	r4, #1
341895c4:	fbb1 f6f7 	udiv	r6, r1, r7
341895c8:	fb07 1316 	mls	r3, r7, r6, r1
341895cc:	3330      	adds	r3, #48	@ 0x30
341895ce:	f802 3c01 	strb.w	r3, [r2, #-1]
341895d2:	460b      	mov	r3, r1
341895d4:	4631      	mov	r1, r6
341895d6:	2b63      	cmp	r3, #99	@ 0x63
341895d8:	dcf2      	bgt.n	341895c0 <__exponent+0x1c>
341895da:	3130      	adds	r1, #48	@ 0x30
341895dc:	1e93      	subs	r3, r2, #2
341895de:	f804 1c01 	strb.w	r1, [r4, #-1]
341895e2:	1c41      	adds	r1, r0, #1
341895e4:	461c      	mov	r4, r3
341895e6:	42ab      	cmp	r3, r5
341895e8:	d30a      	bcc.n	34189600 <__exponent+0x5c>
341895ea:	f10d 0309 	add.w	r3, sp, #9
341895ee:	1a9b      	subs	r3, r3, r2
341895f0:	1c82      	adds	r2, r0, #2
341895f2:	42a5      	cmp	r5, r4
341895f4:	bf38      	it	cc
341895f6:	2300      	movcc	r3, #0
341895f8:	4413      	add	r3, r2
341895fa:	1a18      	subs	r0, r3, r0
341895fc:	b003      	add	sp, #12
341895fe:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189600:	f813 6b01 	ldrb.w	r6, [r3], #1
34189604:	f801 6f01 	strb.w	r6, [r1, #1]!
34189608:	e7ed      	b.n	341895e6 <__exponent+0x42>
3418960a:	2330      	movs	r3, #48	@ 0x30
3418960c:	3130      	adds	r1, #48	@ 0x30
3418960e:	7083      	strb	r3, [r0, #2]
34189610:	1d03      	adds	r3, r0, #4
34189612:	70c1      	strb	r1, [r0, #3]
34189614:	e7f1      	b.n	341895fa <__exponent+0x56>
	...

34189618 <_printf_float>:
34189618:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418961c:	b08d      	sub	sp, #52	@ 0x34
3418961e:	460c      	mov	r4, r1
34189620:	4616      	mov	r6, r2
34189622:	461f      	mov	r7, r3
34189624:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
34189628:	4605      	mov	r5, r0
3418962a:	f000 fdb9 	bl	3418a1a0 <_localeconv_r>
3418962e:	f8d0 b000 	ldr.w	fp, [r0]
34189632:	4658      	mov	r0, fp
34189634:	f7f7 fa6c 	bl	34180b10 <strlen>
34189638:	2300      	movs	r3, #0
3418963a:	f894 9018 	ldrb.w	r9, [r4, #24]
3418963e:	930a      	str	r3, [sp, #40]	@ 0x28
34189640:	f8d8 3000 	ldr.w	r3, [r8]
34189644:	6822      	ldr	r2, [r4, #0]
34189646:	3307      	adds	r3, #7
34189648:	9005      	str	r0, [sp, #20]
3418964a:	f023 0307 	bic.w	r3, r3, #7
3418964e:	ecb3 0b02 	vldmia	r3!, {d0}
34189652:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 341898b8 <_printf_float+0x2a0>
34189656:	eeb0 6bc0 	vabs.f64	d6, d0
3418965a:	f8c8 3000 	str.w	r3, [r8]
3418965e:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
34189662:	eeb4 6b47 	vcmp.f64	d6, d7
34189666:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418966a:	dd24      	ble.n	341896b6 <_printf_float+0x9e>
3418966c:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
34189670:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189674:	d502      	bpl.n	3418967c <_printf_float+0x64>
34189676:	232d      	movs	r3, #45	@ 0x2d
34189678:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
3418967c:	4990      	ldr	r1, [pc, #576]	@ (341898c0 <_printf_float+0x2a8>)
3418967e:	4b91      	ldr	r3, [pc, #580]	@ (341898c4 <_printf_float+0x2ac>)
34189680:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
34189684:	bf8c      	ite	hi
34189686:	4688      	movhi	r8, r1
34189688:	4698      	movls	r8, r3
3418968a:	f022 0204 	bic.w	r2, r2, #4
3418968e:	2303      	movs	r3, #3
34189690:	f04f 0a00 	mov.w	sl, #0
34189694:	6022      	str	r2, [r4, #0]
34189696:	6123      	str	r3, [r4, #16]
34189698:	4633      	mov	r3, r6
3418969a:	aa0b      	add	r2, sp, #44	@ 0x2c
3418969c:	4621      	mov	r1, r4
3418969e:	4628      	mov	r0, r5
341896a0:	9700      	str	r7, [sp, #0]
341896a2:	f000 f9d3 	bl	34189a4c <_printf_common>
341896a6:	3001      	adds	r0, #1
341896a8:	f040 8089 	bne.w	341897be <_printf_float+0x1a6>
341896ac:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341896b0:	b00d      	add	sp, #52	@ 0x34
341896b2:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
341896b6:	eeb4 0b40 	vcmp.f64	d0, d0
341896ba:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341896be:	d709      	bvc.n	341896d4 <_printf_float+0xbc>
341896c0:	ee10 3a90 	vmov	r3, s1
341896c4:	4980      	ldr	r1, [pc, #512]	@ (341898c8 <_printf_float+0x2b0>)
341896c6:	2b00      	cmp	r3, #0
341896c8:	bfbc      	itt	lt
341896ca:	232d      	movlt	r3, #45	@ 0x2d
341896cc:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
341896d0:	4b7e      	ldr	r3, [pc, #504]	@ (341898cc <_printf_float+0x2b4>)
341896d2:	e7d5      	b.n	34189680 <_printf_float+0x68>
341896d4:	6863      	ldr	r3, [r4, #4]
341896d6:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
341896da:	1c59      	adds	r1, r3, #1
341896dc:	d139      	bne.n	34189752 <_printf_float+0x13a>
341896de:	2306      	movs	r3, #6
341896e0:	6063      	str	r3, [r4, #4]
341896e2:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
341896e6:	2300      	movs	r3, #0
341896e8:	4628      	mov	r0, r5
341896ea:	6022      	str	r2, [r4, #0]
341896ec:	9303      	str	r3, [sp, #12]
341896ee:	ab0a      	add	r3, sp, #40	@ 0x28
341896f0:	e9cd 9301 	strd	r9, r3, [sp, #4]
341896f4:	ab09      	add	r3, sp, #36	@ 0x24
341896f6:	9300      	str	r3, [sp, #0]
341896f8:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
341896fc:	6861      	ldr	r1, [r4, #4]
341896fe:	f7ff fefd 	bl	341894fc <__cvt>
34189702:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34189706:	4680      	mov	r8, r0
34189708:	9909      	ldr	r1, [sp, #36]	@ 0x24
3418970a:	d129      	bne.n	34189760 <_printf_float+0x148>
3418970c:	1cc8      	adds	r0, r1, #3
3418970e:	db02      	blt.n	34189716 <_printf_float+0xfe>
34189710:	6863      	ldr	r3, [r4, #4]
34189712:	428b      	cmp	r3, r1
34189714:	da41      	bge.n	3418979a <_printf_float+0x182>
34189716:	f1a9 0902 	sub.w	r9, r9, #2
3418971a:	fa5f f989 	uxtb.w	r9, r9
3418971e:	3901      	subs	r1, #1
34189720:	464a      	mov	r2, r9
34189722:	f104 0050 	add.w	r0, r4, #80	@ 0x50
34189726:	9109      	str	r1, [sp, #36]	@ 0x24
34189728:	f7ff ff3c 	bl	341895a4 <__exponent>
3418972c:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
3418972e:	4682      	mov	sl, r0
34189730:	1813      	adds	r3, r2, r0
34189732:	2a01      	cmp	r2, #1
34189734:	6123      	str	r3, [r4, #16]
34189736:	dc02      	bgt.n	3418973e <_printf_float+0x126>
34189738:	6822      	ldr	r2, [r4, #0]
3418973a:	07d2      	lsls	r2, r2, #31
3418973c:	d501      	bpl.n	34189742 <_printf_float+0x12a>
3418973e:	3301      	adds	r3, #1
34189740:	6123      	str	r3, [r4, #16]
34189742:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
34189746:	2b00      	cmp	r3, #0
34189748:	d0a6      	beq.n	34189698 <_printf_float+0x80>
3418974a:	232d      	movs	r3, #45	@ 0x2d
3418974c:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189750:	e7a2      	b.n	34189698 <_printf_float+0x80>
34189752:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
34189756:	d1c4      	bne.n	341896e2 <_printf_float+0xca>
34189758:	2b00      	cmp	r3, #0
3418975a:	d1c2      	bne.n	341896e2 <_printf_float+0xca>
3418975c:	2301      	movs	r3, #1
3418975e:	e7bf      	b.n	341896e0 <_printf_float+0xc8>
34189760:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189764:	d9db      	bls.n	3418971e <_printf_float+0x106>
34189766:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
3418976a:	d118      	bne.n	3418979e <_printf_float+0x186>
3418976c:	2900      	cmp	r1, #0
3418976e:	6863      	ldr	r3, [r4, #4]
34189770:	dd0b      	ble.n	3418978a <_printf_float+0x172>
34189772:	6121      	str	r1, [r4, #16]
34189774:	b913      	cbnz	r3, 3418977c <_printf_float+0x164>
34189776:	6822      	ldr	r2, [r4, #0]
34189778:	07d0      	lsls	r0, r2, #31
3418977a:	d502      	bpl.n	34189782 <_printf_float+0x16a>
3418977c:	3301      	adds	r3, #1
3418977e:	440b      	add	r3, r1
34189780:	6123      	str	r3, [r4, #16]
34189782:	f04f 0a00 	mov.w	sl, #0
34189786:	65a1      	str	r1, [r4, #88]	@ 0x58
34189788:	e7db      	b.n	34189742 <_printf_float+0x12a>
3418978a:	b913      	cbnz	r3, 34189792 <_printf_float+0x17a>
3418978c:	6822      	ldr	r2, [r4, #0]
3418978e:	07d2      	lsls	r2, r2, #31
34189790:	d501      	bpl.n	34189796 <_printf_float+0x17e>
34189792:	3302      	adds	r3, #2
34189794:	e7f4      	b.n	34189780 <_printf_float+0x168>
34189796:	2301      	movs	r3, #1
34189798:	e7f2      	b.n	34189780 <_printf_float+0x168>
3418979a:	f04f 0967 	mov.w	r9, #103	@ 0x67
3418979e:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
341897a0:	428b      	cmp	r3, r1
341897a2:	dc05      	bgt.n	341897b0 <_printf_float+0x198>
341897a4:	6823      	ldr	r3, [r4, #0]
341897a6:	6121      	str	r1, [r4, #16]
341897a8:	07d8      	lsls	r0, r3, #31
341897aa:	d5ea      	bpl.n	34189782 <_printf_float+0x16a>
341897ac:	1c4b      	adds	r3, r1, #1
341897ae:	e7e7      	b.n	34189780 <_printf_float+0x168>
341897b0:	2900      	cmp	r1, #0
341897b2:	bfd4      	ite	le
341897b4:	f1c1 0202 	rsble	r2, r1, #2
341897b8:	2201      	movgt	r2, #1
341897ba:	4413      	add	r3, r2
341897bc:	e7e0      	b.n	34189780 <_printf_float+0x168>
341897be:	6823      	ldr	r3, [r4, #0]
341897c0:	055a      	lsls	r2, r3, #21
341897c2:	d407      	bmi.n	341897d4 <_printf_float+0x1bc>
341897c4:	6923      	ldr	r3, [r4, #16]
341897c6:	4642      	mov	r2, r8
341897c8:	4631      	mov	r1, r6
341897ca:	4628      	mov	r0, r5
341897cc:	47b8      	blx	r7
341897ce:	3001      	adds	r0, #1
341897d0:	d12a      	bne.n	34189828 <_printf_float+0x210>
341897d2:	e76b      	b.n	341896ac <_printf_float+0x94>
341897d4:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
341897d8:	f240 80e2 	bls.w	341899a0 <_printf_float+0x388>
341897dc:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
341897e0:	eeb5 7b40 	vcmp.f64	d7, #0.0
341897e4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341897e8:	d133      	bne.n	34189852 <_printf_float+0x23a>
341897ea:	2301      	movs	r3, #1
341897ec:	4a38      	ldr	r2, [pc, #224]	@ (341898d0 <_printf_float+0x2b8>)
341897ee:	4631      	mov	r1, r6
341897f0:	4628      	mov	r0, r5
341897f2:	47b8      	blx	r7
341897f4:	3001      	adds	r0, #1
341897f6:	f43f af59 	beq.w	341896ac <_printf_float+0x94>
341897fa:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
341897fe:	4543      	cmp	r3, r8
34189800:	db02      	blt.n	34189808 <_printf_float+0x1f0>
34189802:	6823      	ldr	r3, [r4, #0]
34189804:	07d8      	lsls	r0, r3, #31
34189806:	d50f      	bpl.n	34189828 <_printf_float+0x210>
34189808:	9b05      	ldr	r3, [sp, #20]
3418980a:	465a      	mov	r2, fp
3418980c:	4631      	mov	r1, r6
3418980e:	4628      	mov	r0, r5
34189810:	47b8      	blx	r7
34189812:	3001      	adds	r0, #1
34189814:	f43f af4a 	beq.w	341896ac <_printf_float+0x94>
34189818:	f04f 0900 	mov.w	r9, #0
3418981c:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189820:	f104 0a1a 	add.w	sl, r4, #26
34189824:	45c8      	cmp	r8, r9
34189826:	dc09      	bgt.n	3418983c <_printf_float+0x224>
34189828:	6823      	ldr	r3, [r4, #0]
3418982a:	079b      	lsls	r3, r3, #30
3418982c:	f100 8109 	bmi.w	34189a42 <_printf_float+0x42a>
34189830:	68e0      	ldr	r0, [r4, #12]
34189832:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
34189834:	4298      	cmp	r0, r3
34189836:	bfb8      	it	lt
34189838:	4618      	movlt	r0, r3
3418983a:	e739      	b.n	341896b0 <_printf_float+0x98>
3418983c:	2301      	movs	r3, #1
3418983e:	4652      	mov	r2, sl
34189840:	4631      	mov	r1, r6
34189842:	4628      	mov	r0, r5
34189844:	47b8      	blx	r7
34189846:	3001      	adds	r0, #1
34189848:	f43f af30 	beq.w	341896ac <_printf_float+0x94>
3418984c:	f109 0901 	add.w	r9, r9, #1
34189850:	e7e8      	b.n	34189824 <_printf_float+0x20c>
34189852:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189854:	2b00      	cmp	r3, #0
34189856:	dc3d      	bgt.n	341898d4 <_printf_float+0x2bc>
34189858:	2301      	movs	r3, #1
3418985a:	4a1d      	ldr	r2, [pc, #116]	@ (341898d0 <_printf_float+0x2b8>)
3418985c:	4631      	mov	r1, r6
3418985e:	4628      	mov	r0, r5
34189860:	47b8      	blx	r7
34189862:	3001      	adds	r0, #1
34189864:	f43f af22 	beq.w	341896ac <_printf_float+0x94>
34189868:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
3418986c:	ea59 0303 	orrs.w	r3, r9, r3
34189870:	d102      	bne.n	34189878 <_printf_float+0x260>
34189872:	6823      	ldr	r3, [r4, #0]
34189874:	07d9      	lsls	r1, r3, #31
34189876:	d5d7      	bpl.n	34189828 <_printf_float+0x210>
34189878:	9b05      	ldr	r3, [sp, #20]
3418987a:	465a      	mov	r2, fp
3418987c:	4631      	mov	r1, r6
3418987e:	4628      	mov	r0, r5
34189880:	47b8      	blx	r7
34189882:	3001      	adds	r0, #1
34189884:	f43f af12 	beq.w	341896ac <_printf_float+0x94>
34189888:	f04f 0a00 	mov.w	sl, #0
3418988c:	f104 0b1a 	add.w	fp, r4, #26
34189890:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189892:	425b      	negs	r3, r3
34189894:	4553      	cmp	r3, sl
34189896:	dc01      	bgt.n	3418989c <_printf_float+0x284>
34189898:	464b      	mov	r3, r9
3418989a:	e794      	b.n	341897c6 <_printf_float+0x1ae>
3418989c:	2301      	movs	r3, #1
3418989e:	465a      	mov	r2, fp
341898a0:	4631      	mov	r1, r6
341898a2:	4628      	mov	r0, r5
341898a4:	47b8      	blx	r7
341898a6:	3001      	adds	r0, #1
341898a8:	f43f af00 	beq.w	341896ac <_printf_float+0x94>
341898ac:	f10a 0a01 	add.w	sl, sl, #1
341898b0:	e7ee      	b.n	34189890 <_printf_float+0x278>
341898b2:	bf00      	nop
341898b4:	f3af 8000 	nop.w
341898b8:	ffffffff 	.word	0xffffffff
341898bc:	7fefffff 	.word	0x7fefffff
341898c0:	3418bfd6 	.word	0x3418bfd6
341898c4:	3418bfd2 	.word	0x3418bfd2
341898c8:	3418bfde 	.word	0x3418bfde
341898cc:	3418bfda 	.word	0x3418bfda
341898d0:	3418bfe2 	.word	0x3418bfe2
341898d4:	6da3      	ldr	r3, [r4, #88]	@ 0x58
341898d6:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
341898da:	4553      	cmp	r3, sl
341898dc:	bfa8      	it	ge
341898de:	4653      	movge	r3, sl
341898e0:	2b00      	cmp	r3, #0
341898e2:	4699      	mov	r9, r3
341898e4:	dc37      	bgt.n	34189956 <_printf_float+0x33e>
341898e6:	2300      	movs	r3, #0
341898e8:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
341898ec:	f104 021a 	add.w	r2, r4, #26
341898f0:	9307      	str	r3, [sp, #28]
341898f2:	6da3      	ldr	r3, [r4, #88]	@ 0x58
341898f4:	9907      	ldr	r1, [sp, #28]
341898f6:	9306      	str	r3, [sp, #24]
341898f8:	eba3 0309 	sub.w	r3, r3, r9
341898fc:	428b      	cmp	r3, r1
341898fe:	dc31      	bgt.n	34189964 <_printf_float+0x34c>
34189900:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189902:	459a      	cmp	sl, r3
34189904:	dc3b      	bgt.n	3418997e <_printf_float+0x366>
34189906:	6823      	ldr	r3, [r4, #0]
34189908:	07da      	lsls	r2, r3, #31
3418990a:	d438      	bmi.n	3418997e <_printf_float+0x366>
3418990c:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418990e:	ebaa 0903 	sub.w	r9, sl, r3
34189912:	9b06      	ldr	r3, [sp, #24]
34189914:	ebaa 0303 	sub.w	r3, sl, r3
34189918:	4599      	cmp	r9, r3
3418991a:	bfa8      	it	ge
3418991c:	4699      	movge	r9, r3
3418991e:	f1b9 0f00 	cmp.w	r9, #0
34189922:	dc34      	bgt.n	3418998e <_printf_float+0x376>
34189924:	f04f 0800 	mov.w	r8, #0
34189928:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
3418992c:	f104 0b1a 	add.w	fp, r4, #26
34189930:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189932:	ebaa 0303 	sub.w	r3, sl, r3
34189936:	eba3 0309 	sub.w	r3, r3, r9
3418993a:	4543      	cmp	r3, r8
3418993c:	f77f af74 	ble.w	34189828 <_printf_float+0x210>
34189940:	2301      	movs	r3, #1
34189942:	465a      	mov	r2, fp
34189944:	4631      	mov	r1, r6
34189946:	4628      	mov	r0, r5
34189948:	47b8      	blx	r7
3418994a:	3001      	adds	r0, #1
3418994c:	f43f aeae 	beq.w	341896ac <_printf_float+0x94>
34189950:	f108 0801 	add.w	r8, r8, #1
34189954:	e7ec      	b.n	34189930 <_printf_float+0x318>
34189956:	4642      	mov	r2, r8
34189958:	4631      	mov	r1, r6
3418995a:	4628      	mov	r0, r5
3418995c:	47b8      	blx	r7
3418995e:	3001      	adds	r0, #1
34189960:	d1c1      	bne.n	341898e6 <_printf_float+0x2ce>
34189962:	e6a3      	b.n	341896ac <_printf_float+0x94>
34189964:	2301      	movs	r3, #1
34189966:	4631      	mov	r1, r6
34189968:	4628      	mov	r0, r5
3418996a:	9206      	str	r2, [sp, #24]
3418996c:	47b8      	blx	r7
3418996e:	3001      	adds	r0, #1
34189970:	f43f ae9c 	beq.w	341896ac <_printf_float+0x94>
34189974:	9b07      	ldr	r3, [sp, #28]
34189976:	9a06      	ldr	r2, [sp, #24]
34189978:	3301      	adds	r3, #1
3418997a:	9307      	str	r3, [sp, #28]
3418997c:	e7b9      	b.n	341898f2 <_printf_float+0x2da>
3418997e:	9b05      	ldr	r3, [sp, #20]
34189980:	465a      	mov	r2, fp
34189982:	4631      	mov	r1, r6
34189984:	4628      	mov	r0, r5
34189986:	47b8      	blx	r7
34189988:	3001      	adds	r0, #1
3418998a:	d1bf      	bne.n	3418990c <_printf_float+0x2f4>
3418998c:	e68e      	b.n	341896ac <_printf_float+0x94>
3418998e:	9a06      	ldr	r2, [sp, #24]
34189990:	464b      	mov	r3, r9
34189992:	4631      	mov	r1, r6
34189994:	4628      	mov	r0, r5
34189996:	4442      	add	r2, r8
34189998:	47b8      	blx	r7
3418999a:	3001      	adds	r0, #1
3418999c:	d1c2      	bne.n	34189924 <_printf_float+0x30c>
3418999e:	e685      	b.n	341896ac <_printf_float+0x94>
341899a0:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
341899a4:	f1b9 0f01 	cmp.w	r9, #1
341899a8:	dc01      	bgt.n	341899ae <_printf_float+0x396>
341899aa:	07db      	lsls	r3, r3, #31
341899ac:	d536      	bpl.n	34189a1c <_printf_float+0x404>
341899ae:	2301      	movs	r3, #1
341899b0:	4642      	mov	r2, r8
341899b2:	4631      	mov	r1, r6
341899b4:	4628      	mov	r0, r5
341899b6:	47b8      	blx	r7
341899b8:	3001      	adds	r0, #1
341899ba:	f43f ae77 	beq.w	341896ac <_printf_float+0x94>
341899be:	9b05      	ldr	r3, [sp, #20]
341899c0:	465a      	mov	r2, fp
341899c2:	4631      	mov	r1, r6
341899c4:	4628      	mov	r0, r5
341899c6:	47b8      	blx	r7
341899c8:	3001      	adds	r0, #1
341899ca:	f43f ae6f 	beq.w	341896ac <_printf_float+0x94>
341899ce:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
341899d2:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
341899d6:	eeb5 7b40 	vcmp.f64	d7, #0.0
341899da:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341899de:	d018      	beq.n	34189a12 <_printf_float+0x3fa>
341899e0:	464b      	mov	r3, r9
341899e2:	f108 0201 	add.w	r2, r8, #1
341899e6:	4631      	mov	r1, r6
341899e8:	4628      	mov	r0, r5
341899ea:	47b8      	blx	r7
341899ec:	3001      	adds	r0, #1
341899ee:	d10c      	bne.n	34189a0a <_printf_float+0x3f2>
341899f0:	e65c      	b.n	341896ac <_printf_float+0x94>
341899f2:	2301      	movs	r3, #1
341899f4:	465a      	mov	r2, fp
341899f6:	4631      	mov	r1, r6
341899f8:	4628      	mov	r0, r5
341899fa:	47b8      	blx	r7
341899fc:	3001      	adds	r0, #1
341899fe:	f43f ae55 	beq.w	341896ac <_printf_float+0x94>
34189a02:	f108 0801 	add.w	r8, r8, #1
34189a06:	45c8      	cmp	r8, r9
34189a08:	dbf3      	blt.n	341899f2 <_printf_float+0x3da>
34189a0a:	4653      	mov	r3, sl
34189a0c:	f104 0250 	add.w	r2, r4, #80	@ 0x50
34189a10:	e6da      	b.n	341897c8 <_printf_float+0x1b0>
34189a12:	f04f 0800 	mov.w	r8, #0
34189a16:	f104 0b1a 	add.w	fp, r4, #26
34189a1a:	e7f4      	b.n	34189a06 <_printf_float+0x3ee>
34189a1c:	2301      	movs	r3, #1
34189a1e:	4642      	mov	r2, r8
34189a20:	e7e1      	b.n	341899e6 <_printf_float+0x3ce>
34189a22:	2301      	movs	r3, #1
34189a24:	464a      	mov	r2, r9
34189a26:	4631      	mov	r1, r6
34189a28:	4628      	mov	r0, r5
34189a2a:	47b8      	blx	r7
34189a2c:	3001      	adds	r0, #1
34189a2e:	f43f ae3d 	beq.w	341896ac <_printf_float+0x94>
34189a32:	f108 0801 	add.w	r8, r8, #1
34189a36:	68e3      	ldr	r3, [r4, #12]
34189a38:	990b      	ldr	r1, [sp, #44]	@ 0x2c
34189a3a:	1a5b      	subs	r3, r3, r1
34189a3c:	4543      	cmp	r3, r8
34189a3e:	dcf0      	bgt.n	34189a22 <_printf_float+0x40a>
34189a40:	e6f6      	b.n	34189830 <_printf_float+0x218>
34189a42:	f04f 0800 	mov.w	r8, #0
34189a46:	f104 0919 	add.w	r9, r4, #25
34189a4a:	e7f4      	b.n	34189a36 <_printf_float+0x41e>

34189a4c <_printf_common>:
34189a4c:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34189a50:	4616      	mov	r6, r2
34189a52:	4698      	mov	r8, r3
34189a54:	688a      	ldr	r2, [r1, #8]
34189a56:	4607      	mov	r7, r0
34189a58:	690b      	ldr	r3, [r1, #16]
34189a5a:	460c      	mov	r4, r1
34189a5c:	f8dd 9020 	ldr.w	r9, [sp, #32]
34189a60:	4293      	cmp	r3, r2
34189a62:	bfb8      	it	lt
34189a64:	4613      	movlt	r3, r2
34189a66:	6033      	str	r3, [r6, #0]
34189a68:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
34189a6c:	b10a      	cbz	r2, 34189a72 <_printf_common+0x26>
34189a6e:	3301      	adds	r3, #1
34189a70:	6033      	str	r3, [r6, #0]
34189a72:	6823      	ldr	r3, [r4, #0]
34189a74:	0699      	lsls	r1, r3, #26
34189a76:	bf42      	ittt	mi
34189a78:	6833      	ldrmi	r3, [r6, #0]
34189a7a:	3302      	addmi	r3, #2
34189a7c:	6033      	strmi	r3, [r6, #0]
34189a7e:	6825      	ldr	r5, [r4, #0]
34189a80:	f015 0506 	ands.w	r5, r5, #6
34189a84:	d106      	bne.n	34189a94 <_printf_common+0x48>
34189a86:	f104 0a19 	add.w	sl, r4, #25
34189a8a:	68e3      	ldr	r3, [r4, #12]
34189a8c:	6832      	ldr	r2, [r6, #0]
34189a8e:	1a9b      	subs	r3, r3, r2
34189a90:	42ab      	cmp	r3, r5
34189a92:	dc2b      	bgt.n	34189aec <_printf_common+0xa0>
34189a94:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
34189a98:	6822      	ldr	r2, [r4, #0]
34189a9a:	3b00      	subs	r3, #0
34189a9c:	bf18      	it	ne
34189a9e:	2301      	movne	r3, #1
34189aa0:	0692      	lsls	r2, r2, #26
34189aa2:	d430      	bmi.n	34189b06 <_printf_common+0xba>
34189aa4:	f104 0243 	add.w	r2, r4, #67	@ 0x43
34189aa8:	4641      	mov	r1, r8
34189aaa:	4638      	mov	r0, r7
34189aac:	47c8      	blx	r9
34189aae:	3001      	adds	r0, #1
34189ab0:	d023      	beq.n	34189afa <_printf_common+0xae>
34189ab2:	6823      	ldr	r3, [r4, #0]
34189ab4:	341a      	adds	r4, #26
34189ab6:	f854 2c0a 	ldr.w	r2, [r4, #-10]
34189aba:	f003 0306 	and.w	r3, r3, #6
34189abe:	2b04      	cmp	r3, #4
34189ac0:	bf0a      	itet	eq
34189ac2:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
34189ac6:	2500      	movne	r5, #0
34189ac8:	6833      	ldreq	r3, [r6, #0]
34189aca:	f04f 0600 	mov.w	r6, #0
34189ace:	bf08      	it	eq
34189ad0:	1aed      	subeq	r5, r5, r3
34189ad2:	f854 3c12 	ldr.w	r3, [r4, #-18]
34189ad6:	bf08      	it	eq
34189ad8:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
34189adc:	4293      	cmp	r3, r2
34189ade:	bfc4      	itt	gt
34189ae0:	1a9b      	subgt	r3, r3, r2
34189ae2:	18ed      	addgt	r5, r5, r3
34189ae4:	42b5      	cmp	r5, r6
34189ae6:	d11a      	bne.n	34189b1e <_printf_common+0xd2>
34189ae8:	2000      	movs	r0, #0
34189aea:	e008      	b.n	34189afe <_printf_common+0xb2>
34189aec:	2301      	movs	r3, #1
34189aee:	4652      	mov	r2, sl
34189af0:	4641      	mov	r1, r8
34189af2:	4638      	mov	r0, r7
34189af4:	47c8      	blx	r9
34189af6:	3001      	adds	r0, #1
34189af8:	d103      	bne.n	34189b02 <_printf_common+0xb6>
34189afa:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189afe:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34189b02:	3501      	adds	r5, #1
34189b04:	e7c1      	b.n	34189a8a <_printf_common+0x3e>
34189b06:	18e1      	adds	r1, r4, r3
34189b08:	1c5a      	adds	r2, r3, #1
34189b0a:	2030      	movs	r0, #48	@ 0x30
34189b0c:	3302      	adds	r3, #2
34189b0e:	4422      	add	r2, r4
34189b10:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
34189b14:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
34189b18:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
34189b1c:	e7c2      	b.n	34189aa4 <_printf_common+0x58>
34189b1e:	2301      	movs	r3, #1
34189b20:	4622      	mov	r2, r4
34189b22:	4641      	mov	r1, r8
34189b24:	4638      	mov	r0, r7
34189b26:	47c8      	blx	r9
34189b28:	3001      	adds	r0, #1
34189b2a:	d0e6      	beq.n	34189afa <_printf_common+0xae>
34189b2c:	3601      	adds	r6, #1
34189b2e:	e7d9      	b.n	34189ae4 <_printf_common+0x98>

34189b30 <_printf_i>:
34189b30:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
34189b34:	7e0d      	ldrb	r5, [r1, #24]
34189b36:	b085      	sub	sp, #20
34189b38:	4690      	mov	r8, r2
34189b3a:	4607      	mov	r7, r0
34189b3c:	2d78      	cmp	r5, #120	@ 0x78
34189b3e:	460c      	mov	r4, r1
34189b40:	4699      	mov	r9, r3
34189b42:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189b44:	f101 0243 	add.w	r2, r1, #67	@ 0x43
34189b48:	d807      	bhi.n	34189b5a <_printf_i+0x2a>
34189b4a:	2d62      	cmp	r5, #98	@ 0x62
34189b4c:	d80a      	bhi.n	34189b64 <_printf_i+0x34>
34189b4e:	2d00      	cmp	r5, #0
34189b50:	f000 80d7 	beq.w	34189d02 <_printf_i+0x1d2>
34189b54:	2d58      	cmp	r5, #88	@ 0x58
34189b56:	f000 80bc 	beq.w	34189cd2 <_printf_i+0x1a2>
34189b5a:	f104 0642 	add.w	r6, r4, #66	@ 0x42
34189b5e:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
34189b62:	e03b      	b.n	34189bdc <_printf_i+0xac>
34189b64:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
34189b68:	2b15      	cmp	r3, #21
34189b6a:	d8f6      	bhi.n	34189b5a <_printf_i+0x2a>
34189b6c:	a101      	add	r1, pc, #4	@ (adr r1, 34189b74 <_printf_i+0x44>)
34189b6e:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
34189b72:	bf00      	nop
34189b74:	34189bcd 	.word	0x34189bcd
34189b78:	34189be1 	.word	0x34189be1
34189b7c:	34189b5b 	.word	0x34189b5b
34189b80:	34189b5b 	.word	0x34189b5b
34189b84:	34189b5b 	.word	0x34189b5b
34189b88:	34189b5b 	.word	0x34189b5b
34189b8c:	34189be1 	.word	0x34189be1
34189b90:	34189b5b 	.word	0x34189b5b
34189b94:	34189b5b 	.word	0x34189b5b
34189b98:	34189b5b 	.word	0x34189b5b
34189b9c:	34189b5b 	.word	0x34189b5b
34189ba0:	34189ce9 	.word	0x34189ce9
34189ba4:	34189c0b 	.word	0x34189c0b
34189ba8:	34189c9b 	.word	0x34189c9b
34189bac:	34189b5b 	.word	0x34189b5b
34189bb0:	34189b5b 	.word	0x34189b5b
34189bb4:	34189d0b 	.word	0x34189d0b
34189bb8:	34189b5b 	.word	0x34189b5b
34189bbc:	34189c0b 	.word	0x34189c0b
34189bc0:	34189b5b 	.word	0x34189b5b
34189bc4:	34189b5b 	.word	0x34189b5b
34189bc8:	34189ca3 	.word	0x34189ca3
34189bcc:	6833      	ldr	r3, [r6, #0]
34189bce:	1d1a      	adds	r2, r3, #4
34189bd0:	681b      	ldr	r3, [r3, #0]
34189bd2:	6032      	str	r2, [r6, #0]
34189bd4:	f104 0642 	add.w	r6, r4, #66	@ 0x42
34189bd8:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
34189bdc:	2301      	movs	r3, #1
34189bde:	e0a1      	b.n	34189d24 <_printf_i+0x1f4>
34189be0:	6833      	ldr	r3, [r6, #0]
34189be2:	6820      	ldr	r0, [r4, #0]
34189be4:	1d19      	adds	r1, r3, #4
34189be6:	6031      	str	r1, [r6, #0]
34189be8:	0606      	lsls	r6, r0, #24
34189bea:	d501      	bpl.n	34189bf0 <_printf_i+0xc0>
34189bec:	681d      	ldr	r5, [r3, #0]
34189bee:	e003      	b.n	34189bf8 <_printf_i+0xc8>
34189bf0:	0645      	lsls	r5, r0, #25
34189bf2:	d5fb      	bpl.n	34189bec <_printf_i+0xbc>
34189bf4:	f9b3 5000 	ldrsh.w	r5, [r3]
34189bf8:	2d00      	cmp	r5, #0
34189bfa:	da03      	bge.n	34189c04 <_printf_i+0xd4>
34189bfc:	232d      	movs	r3, #45	@ 0x2d
34189bfe:	426d      	negs	r5, r5
34189c00:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189c04:	485b      	ldr	r0, [pc, #364]	@ (34189d74 <_printf_i+0x244>)
34189c06:	230a      	movs	r3, #10
34189c08:	e011      	b.n	34189c2e <_printf_i+0xfe>
34189c0a:	6821      	ldr	r1, [r4, #0]
34189c0c:	6833      	ldr	r3, [r6, #0]
34189c0e:	0608      	lsls	r0, r1, #24
34189c10:	f853 5b04 	ldr.w	r5, [r3], #4
34189c14:	d402      	bmi.n	34189c1c <_printf_i+0xec>
34189c16:	0649      	lsls	r1, r1, #25
34189c18:	bf48      	it	mi
34189c1a:	b2ad      	uxthmi	r5, r5
34189c1c:	6033      	str	r3, [r6, #0]
34189c1e:	7e23      	ldrb	r3, [r4, #24]
34189c20:	4854      	ldr	r0, [pc, #336]	@ (34189d74 <_printf_i+0x244>)
34189c22:	2b6f      	cmp	r3, #111	@ 0x6f
34189c24:	d15c      	bne.n	34189ce0 <_printf_i+0x1b0>
34189c26:	2308      	movs	r3, #8
34189c28:	2100      	movs	r1, #0
34189c2a:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
34189c2e:	6866      	ldr	r6, [r4, #4]
34189c30:	2e00      	cmp	r6, #0
34189c32:	60a6      	str	r6, [r4, #8]
34189c34:	db05      	blt.n	34189c42 <_printf_i+0x112>
34189c36:	6821      	ldr	r1, [r4, #0]
34189c38:	432e      	orrs	r6, r5
34189c3a:	f021 0104 	bic.w	r1, r1, #4
34189c3e:	6021      	str	r1, [r4, #0]
34189c40:	d050      	beq.n	34189ce4 <_printf_i+0x1b4>
34189c42:	4616      	mov	r6, r2
34189c44:	fbb5 f1f3 	udiv	r1, r5, r3
34189c48:	fb03 5c11 	mls	ip, r3, r1, r5
34189c4c:	f810 c00c 	ldrb.w	ip, [r0, ip]
34189c50:	f806 cd01 	strb.w	ip, [r6, #-1]!
34189c54:	46ac      	mov	ip, r5
34189c56:	460d      	mov	r5, r1
34189c58:	4563      	cmp	r3, ip
34189c5a:	d9f3      	bls.n	34189c44 <_printf_i+0x114>
34189c5c:	2b08      	cmp	r3, #8
34189c5e:	d10b      	bne.n	34189c78 <_printf_i+0x148>
34189c60:	6823      	ldr	r3, [r4, #0]
34189c62:	07db      	lsls	r3, r3, #31
34189c64:	d508      	bpl.n	34189c78 <_printf_i+0x148>
34189c66:	6923      	ldr	r3, [r4, #16]
34189c68:	6861      	ldr	r1, [r4, #4]
34189c6a:	4299      	cmp	r1, r3
34189c6c:	bfde      	ittt	le
34189c6e:	2330      	movle	r3, #48	@ 0x30
34189c70:	f806 3c01 	strble.w	r3, [r6, #-1]
34189c74:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
34189c78:	1b92      	subs	r2, r2, r6
34189c7a:	6122      	str	r2, [r4, #16]
34189c7c:	4643      	mov	r3, r8
34189c7e:	aa03      	add	r2, sp, #12
34189c80:	4621      	mov	r1, r4
34189c82:	4638      	mov	r0, r7
34189c84:	f8cd 9000 	str.w	r9, [sp]
34189c88:	f7ff fee0 	bl	34189a4c <_printf_common>
34189c8c:	3001      	adds	r0, #1
34189c8e:	d14e      	bne.n	34189d2e <_printf_i+0x1fe>
34189c90:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189c94:	b005      	add	sp, #20
34189c96:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
34189c9a:	6823      	ldr	r3, [r4, #0]
34189c9c:	f043 0320 	orr.w	r3, r3, #32
34189ca0:	6023      	str	r3, [r4, #0]
34189ca2:	2578      	movs	r5, #120	@ 0x78
34189ca4:	4834      	ldr	r0, [pc, #208]	@ (34189d78 <_printf_i+0x248>)
34189ca6:	6823      	ldr	r3, [r4, #0]
34189ca8:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
34189cac:	f013 0f80 	tst.w	r3, #128	@ 0x80
34189cb0:	6831      	ldr	r1, [r6, #0]
34189cb2:	f851 5b04 	ldr.w	r5, [r1], #4
34189cb6:	d103      	bne.n	34189cc0 <_printf_i+0x190>
34189cb8:	f013 0f40 	tst.w	r3, #64	@ 0x40
34189cbc:	bf18      	it	ne
34189cbe:	b2ad      	uxthne	r5, r5
34189cc0:	6031      	str	r1, [r6, #0]
34189cc2:	07d9      	lsls	r1, r3, #31
34189cc4:	bf44      	itt	mi
34189cc6:	f043 0320 	orrmi.w	r3, r3, #32
34189cca:	6023      	strmi	r3, [r4, #0]
34189ccc:	b11d      	cbz	r5, 34189cd6 <_printf_i+0x1a6>
34189cce:	2310      	movs	r3, #16
34189cd0:	e7aa      	b.n	34189c28 <_printf_i+0xf8>
34189cd2:	4828      	ldr	r0, [pc, #160]	@ (34189d74 <_printf_i+0x244>)
34189cd4:	e7e7      	b.n	34189ca6 <_printf_i+0x176>
34189cd6:	6823      	ldr	r3, [r4, #0]
34189cd8:	f023 0320 	bic.w	r3, r3, #32
34189cdc:	6023      	str	r3, [r4, #0]
34189cde:	e7f6      	b.n	34189cce <_printf_i+0x19e>
34189ce0:	230a      	movs	r3, #10
34189ce2:	e7a1      	b.n	34189c28 <_printf_i+0xf8>
34189ce4:	4616      	mov	r6, r2
34189ce6:	e7b9      	b.n	34189c5c <_printf_i+0x12c>
34189ce8:	6833      	ldr	r3, [r6, #0]
34189cea:	6825      	ldr	r5, [r4, #0]
34189cec:	1d18      	adds	r0, r3, #4
34189cee:	6961      	ldr	r1, [r4, #20]
34189cf0:	6030      	str	r0, [r6, #0]
34189cf2:	062e      	lsls	r6, r5, #24
34189cf4:	681b      	ldr	r3, [r3, #0]
34189cf6:	d501      	bpl.n	34189cfc <_printf_i+0x1cc>
34189cf8:	6019      	str	r1, [r3, #0]
34189cfa:	e002      	b.n	34189d02 <_printf_i+0x1d2>
34189cfc:	0668      	lsls	r0, r5, #25
34189cfe:	d5fb      	bpl.n	34189cf8 <_printf_i+0x1c8>
34189d00:	8019      	strh	r1, [r3, #0]
34189d02:	2300      	movs	r3, #0
34189d04:	4616      	mov	r6, r2
34189d06:	6123      	str	r3, [r4, #16]
34189d08:	e7b8      	b.n	34189c7c <_printf_i+0x14c>
34189d0a:	6833      	ldr	r3, [r6, #0]
34189d0c:	2100      	movs	r1, #0
34189d0e:	1d1a      	adds	r2, r3, #4
34189d10:	6032      	str	r2, [r6, #0]
34189d12:	681e      	ldr	r6, [r3, #0]
34189d14:	6862      	ldr	r2, [r4, #4]
34189d16:	4630      	mov	r0, r6
34189d18:	f000 fab9 	bl	3418a28e <memchr>
34189d1c:	b108      	cbz	r0, 34189d22 <_printf_i+0x1f2>
34189d1e:	1b80      	subs	r0, r0, r6
34189d20:	6060      	str	r0, [r4, #4]
34189d22:	6863      	ldr	r3, [r4, #4]
34189d24:	6123      	str	r3, [r4, #16]
34189d26:	2300      	movs	r3, #0
34189d28:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189d2c:	e7a6      	b.n	34189c7c <_printf_i+0x14c>
34189d2e:	6923      	ldr	r3, [r4, #16]
34189d30:	4632      	mov	r2, r6
34189d32:	4641      	mov	r1, r8
34189d34:	4638      	mov	r0, r7
34189d36:	47c8      	blx	r9
34189d38:	3001      	adds	r0, #1
34189d3a:	d0a9      	beq.n	34189c90 <_printf_i+0x160>
34189d3c:	6823      	ldr	r3, [r4, #0]
34189d3e:	079b      	lsls	r3, r3, #30
34189d40:	d413      	bmi.n	34189d6a <_printf_i+0x23a>
34189d42:	68e0      	ldr	r0, [r4, #12]
34189d44:	9b03      	ldr	r3, [sp, #12]
34189d46:	4298      	cmp	r0, r3
34189d48:	bfb8      	it	lt
34189d4a:	4618      	movlt	r0, r3
34189d4c:	e7a2      	b.n	34189c94 <_printf_i+0x164>
34189d4e:	2301      	movs	r3, #1
34189d50:	4632      	mov	r2, r6
34189d52:	4641      	mov	r1, r8
34189d54:	4638      	mov	r0, r7
34189d56:	47c8      	blx	r9
34189d58:	3001      	adds	r0, #1
34189d5a:	d099      	beq.n	34189c90 <_printf_i+0x160>
34189d5c:	3501      	adds	r5, #1
34189d5e:	68e3      	ldr	r3, [r4, #12]
34189d60:	9903      	ldr	r1, [sp, #12]
34189d62:	1a5b      	subs	r3, r3, r1
34189d64:	42ab      	cmp	r3, r5
34189d66:	dcf2      	bgt.n	34189d4e <_printf_i+0x21e>
34189d68:	e7eb      	b.n	34189d42 <_printf_i+0x212>
34189d6a:	2500      	movs	r5, #0
34189d6c:	f104 0619 	add.w	r6, r4, #25
34189d70:	e7f5      	b.n	34189d5e <_printf_i+0x22e>
34189d72:	bf00      	nop
34189d74:	3418bfe4 	.word	0x3418bfe4
34189d78:	3418bff5 	.word	0x3418bff5

34189d7c <std>:
34189d7c:	2300      	movs	r3, #0
34189d7e:	b510      	push	{r4, lr}
34189d80:	4604      	mov	r4, r0
34189d82:	6083      	str	r3, [r0, #8]
34189d84:	8181      	strh	r1, [r0, #12]
34189d86:	4619      	mov	r1, r3
34189d88:	6643      	str	r3, [r0, #100]	@ 0x64
34189d8a:	81c2      	strh	r2, [r0, #14]
34189d8c:	2208      	movs	r2, #8
34189d8e:	6183      	str	r3, [r0, #24]
34189d90:	e9c0 3300 	strd	r3, r3, [r0]
34189d94:	e9c0 3304 	strd	r3, r3, [r0, #16]
34189d98:	305c      	adds	r0, #92	@ 0x5c
34189d9a:	f000 f9f9 	bl	3418a190 <memset>
34189d9e:	4b0d      	ldr	r3, [pc, #52]	@ (34189dd4 <std+0x58>)
34189da0:	6224      	str	r4, [r4, #32]
34189da2:	6263      	str	r3, [r4, #36]	@ 0x24
34189da4:	4b0c      	ldr	r3, [pc, #48]	@ (34189dd8 <std+0x5c>)
34189da6:	62a3      	str	r3, [r4, #40]	@ 0x28
34189da8:	4b0c      	ldr	r3, [pc, #48]	@ (34189ddc <std+0x60>)
34189daa:	62e3      	str	r3, [r4, #44]	@ 0x2c
34189dac:	4b0c      	ldr	r3, [pc, #48]	@ (34189de0 <std+0x64>)
34189dae:	6323      	str	r3, [r4, #48]	@ 0x30
34189db0:	4b0c      	ldr	r3, [pc, #48]	@ (34189de4 <std+0x68>)
34189db2:	429c      	cmp	r4, r3
34189db4:	d006      	beq.n	34189dc4 <std+0x48>
34189db6:	f103 0268 	add.w	r2, r3, #104	@ 0x68
34189dba:	4294      	cmp	r4, r2
34189dbc:	d002      	beq.n	34189dc4 <std+0x48>
34189dbe:	33d0      	adds	r3, #208	@ 0xd0
34189dc0:	429c      	cmp	r4, r3
34189dc2:	d105      	bne.n	34189dd0 <std+0x54>
34189dc4:	f104 0058 	add.w	r0, r4, #88	@ 0x58
34189dc8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189dcc:	f000 ba5c 	b.w	3418a288 <__retarget_lock_init_recursive>
34189dd0:	bd10      	pop	{r4, pc}
34189dd2:	bf00      	nop
34189dd4:	34189fe5 	.word	0x34189fe5
34189dd8:	3418a007 	.word	0x3418a007
34189ddc:	3418a03f 	.word	0x3418a03f
34189de0:	3418a065 	.word	0x3418a065
34189de4:	341c5158 	.word	0x341c5158

34189de8 <stdio_exit_handler>:
34189de8:	4a02      	ldr	r2, [pc, #8]	@ (34189df4 <stdio_exit_handler+0xc>)
34189dea:	4903      	ldr	r1, [pc, #12]	@ (34189df8 <stdio_exit_handler+0x10>)
34189dec:	4803      	ldr	r0, [pc, #12]	@ (34189dfc <stdio_exit_handler+0x14>)
34189dee:	f000 b86b 	b.w	34189ec8 <_fwalk_sglue>
34189df2:	bf00      	nop
34189df4:	341c036c 	.word	0x341c036c
34189df8:	3418bb09 	.word	0x3418bb09
34189dfc:	341c037c 	.word	0x341c037c

34189e00 <cleanup_stdio>:
34189e00:	6841      	ldr	r1, [r0, #4]
34189e02:	4b0c      	ldr	r3, [pc, #48]	@ (34189e34 <cleanup_stdio+0x34>)
34189e04:	4299      	cmp	r1, r3
34189e06:	b510      	push	{r4, lr}
34189e08:	4604      	mov	r4, r0
34189e0a:	d001      	beq.n	34189e10 <cleanup_stdio+0x10>
34189e0c:	f001 fe7c 	bl	3418bb08 <_fflush_r>
34189e10:	68a1      	ldr	r1, [r4, #8]
34189e12:	4b09      	ldr	r3, [pc, #36]	@ (34189e38 <cleanup_stdio+0x38>)
34189e14:	4299      	cmp	r1, r3
34189e16:	d002      	beq.n	34189e1e <cleanup_stdio+0x1e>
34189e18:	4620      	mov	r0, r4
34189e1a:	f001 fe75 	bl	3418bb08 <_fflush_r>
34189e1e:	68e1      	ldr	r1, [r4, #12]
34189e20:	4b06      	ldr	r3, [pc, #24]	@ (34189e3c <cleanup_stdio+0x3c>)
34189e22:	4299      	cmp	r1, r3
34189e24:	d004      	beq.n	34189e30 <cleanup_stdio+0x30>
34189e26:	4620      	mov	r0, r4
34189e28:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189e2c:	f001 be6c 	b.w	3418bb08 <_fflush_r>
34189e30:	bd10      	pop	{r4, pc}
34189e32:	bf00      	nop
34189e34:	341c5158 	.word	0x341c5158
34189e38:	341c51c0 	.word	0x341c51c0
34189e3c:	341c5228 	.word	0x341c5228

34189e40 <global_stdio_init.part.0>:
34189e40:	4b0c      	ldr	r3, [pc, #48]	@ (34189e74 <global_stdio_init.part.0+0x34>)
34189e42:	2104      	movs	r1, #4
34189e44:	4a0c      	ldr	r2, [pc, #48]	@ (34189e78 <global_stdio_init.part.0+0x38>)
34189e46:	480d      	ldr	r0, [pc, #52]	@ (34189e7c <global_stdio_init.part.0+0x3c>)
34189e48:	b510      	push	{r4, lr}
34189e4a:	601a      	str	r2, [r3, #0]
34189e4c:	2200      	movs	r2, #0
34189e4e:	f7ff ff95 	bl	34189d7c <std>
34189e52:	4b0a      	ldr	r3, [pc, #40]	@ (34189e7c <global_stdio_init.part.0+0x3c>)
34189e54:	2201      	movs	r2, #1
34189e56:	2109      	movs	r1, #9
34189e58:	461c      	mov	r4, r3
34189e5a:	f103 0068 	add.w	r0, r3, #104	@ 0x68
34189e5e:	f7ff ff8d 	bl	34189d7c <std>
34189e62:	2202      	movs	r2, #2
34189e64:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
34189e68:	2112      	movs	r1, #18
34189e6a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189e6e:	f7ff bf85 	b.w	34189d7c <std>
34189e72:	bf00      	nop
34189e74:	341c5290 	.word	0x341c5290
34189e78:	34189de9 	.word	0x34189de9
34189e7c:	341c5158 	.word	0x341c5158

34189e80 <__sfp_lock_acquire>:
34189e80:	4801      	ldr	r0, [pc, #4]	@ (34189e88 <__sfp_lock_acquire+0x8>)
34189e82:	f000 ba02 	b.w	3418a28a <__retarget_lock_acquire_recursive>
34189e86:	bf00      	nop
34189e88:	341c5299 	.word	0x341c5299

34189e8c <__sfp_lock_release>:
34189e8c:	4801      	ldr	r0, [pc, #4]	@ (34189e94 <__sfp_lock_release+0x8>)
34189e8e:	f000 b9fd 	b.w	3418a28c <__retarget_lock_release_recursive>
34189e92:	bf00      	nop
34189e94:	341c5299 	.word	0x341c5299

34189e98 <__sinit>:
34189e98:	b510      	push	{r4, lr}
34189e9a:	4604      	mov	r4, r0
34189e9c:	f7ff fff0 	bl	34189e80 <__sfp_lock_acquire>
34189ea0:	6a23      	ldr	r3, [r4, #32]
34189ea2:	b11b      	cbz	r3, 34189eac <__sinit+0x14>
34189ea4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189ea8:	f7ff bff0 	b.w	34189e8c <__sfp_lock_release>
34189eac:	4b04      	ldr	r3, [pc, #16]	@ (34189ec0 <__sinit+0x28>)
34189eae:	6223      	str	r3, [r4, #32]
34189eb0:	4b04      	ldr	r3, [pc, #16]	@ (34189ec4 <__sinit+0x2c>)
34189eb2:	681b      	ldr	r3, [r3, #0]
34189eb4:	2b00      	cmp	r3, #0
34189eb6:	d1f5      	bne.n	34189ea4 <__sinit+0xc>
34189eb8:	f7ff ffc2 	bl	34189e40 <global_stdio_init.part.0>
34189ebc:	e7f2      	b.n	34189ea4 <__sinit+0xc>
34189ebe:	bf00      	nop
34189ec0:	34189e01 	.word	0x34189e01
34189ec4:	341c5290 	.word	0x341c5290

34189ec8 <_fwalk_sglue>:
34189ec8:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34189ecc:	4607      	mov	r7, r0
34189ece:	4688      	mov	r8, r1
34189ed0:	4614      	mov	r4, r2
34189ed2:	2600      	movs	r6, #0
34189ed4:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
34189ed8:	f1b9 0901 	subs.w	r9, r9, #1
34189edc:	d505      	bpl.n	34189eea <_fwalk_sglue+0x22>
34189ede:	6824      	ldr	r4, [r4, #0]
34189ee0:	2c00      	cmp	r4, #0
34189ee2:	d1f7      	bne.n	34189ed4 <_fwalk_sglue+0xc>
34189ee4:	4630      	mov	r0, r6
34189ee6:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34189eea:	89ab      	ldrh	r3, [r5, #12]
34189eec:	2b01      	cmp	r3, #1
34189eee:	d907      	bls.n	34189f00 <_fwalk_sglue+0x38>
34189ef0:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
34189ef4:	3301      	adds	r3, #1
34189ef6:	d003      	beq.n	34189f00 <_fwalk_sglue+0x38>
34189ef8:	4629      	mov	r1, r5
34189efa:	4638      	mov	r0, r7
34189efc:	47c0      	blx	r8
34189efe:	4306      	orrs	r6, r0
34189f00:	3568      	adds	r5, #104	@ 0x68
34189f02:	e7e9      	b.n	34189ed8 <_fwalk_sglue+0x10>

34189f04 <iprintf>:
34189f04:	b40f      	push	{r0, r1, r2, r3}
34189f06:	b507      	push	{r0, r1, r2, lr}
34189f08:	4906      	ldr	r1, [pc, #24]	@ (34189f24 <iprintf+0x20>)
34189f0a:	ab04      	add	r3, sp, #16
34189f0c:	6808      	ldr	r0, [r1, #0]
34189f0e:	f853 2b04 	ldr.w	r2, [r3], #4
34189f12:	6881      	ldr	r1, [r0, #8]
34189f14:	9301      	str	r3, [sp, #4]
34189f16:	f001 fc63 	bl	3418b7e0 <_vfiprintf_r>
34189f1a:	b003      	add	sp, #12
34189f1c:	f85d eb04 	ldr.w	lr, [sp], #4
34189f20:	b004      	add	sp, #16
34189f22:	4770      	bx	lr
34189f24:	341c0378 	.word	0x341c0378

34189f28 <_puts_r>:
34189f28:	6a03      	ldr	r3, [r0, #32]
34189f2a:	b570      	push	{r4, r5, r6, lr}
34189f2c:	4605      	mov	r5, r0
34189f2e:	460e      	mov	r6, r1
34189f30:	6884      	ldr	r4, [r0, #8]
34189f32:	b90b      	cbnz	r3, 34189f38 <_puts_r+0x10>
34189f34:	f7ff ffb0 	bl	34189e98 <__sinit>
34189f38:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189f3a:	07db      	lsls	r3, r3, #31
34189f3c:	d405      	bmi.n	34189f4a <_puts_r+0x22>
34189f3e:	89a3      	ldrh	r3, [r4, #12]
34189f40:	0598      	lsls	r0, r3, #22
34189f42:	d402      	bmi.n	34189f4a <_puts_r+0x22>
34189f44:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189f46:	f000 f9a0 	bl	3418a28a <__retarget_lock_acquire_recursive>
34189f4a:	89a3      	ldrh	r3, [r4, #12]
34189f4c:	0719      	lsls	r1, r3, #28
34189f4e:	d502      	bpl.n	34189f56 <_puts_r+0x2e>
34189f50:	6923      	ldr	r3, [r4, #16]
34189f52:	2b00      	cmp	r3, #0
34189f54:	d135      	bne.n	34189fc2 <_puts_r+0x9a>
34189f56:	4621      	mov	r1, r4
34189f58:	4628      	mov	r0, r5
34189f5a:	f000 f8c5 	bl	3418a0e8 <__swsetup_r>
34189f5e:	b380      	cbz	r0, 34189fc2 <_puts_r+0x9a>
34189f60:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
34189f64:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189f66:	07da      	lsls	r2, r3, #31
34189f68:	d405      	bmi.n	34189f76 <_puts_r+0x4e>
34189f6a:	89a3      	ldrh	r3, [r4, #12]
34189f6c:	059b      	lsls	r3, r3, #22
34189f6e:	d402      	bmi.n	34189f76 <_puts_r+0x4e>
34189f70:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189f72:	f000 f98b 	bl	3418a28c <__retarget_lock_release_recursive>
34189f76:	4628      	mov	r0, r5
34189f78:	bd70      	pop	{r4, r5, r6, pc}
34189f7a:	2b00      	cmp	r3, #0
34189f7c:	da04      	bge.n	34189f88 <_puts_r+0x60>
34189f7e:	69a2      	ldr	r2, [r4, #24]
34189f80:	4293      	cmp	r3, r2
34189f82:	db17      	blt.n	34189fb4 <_puts_r+0x8c>
34189f84:	290a      	cmp	r1, #10
34189f86:	d015      	beq.n	34189fb4 <_puts_r+0x8c>
34189f88:	6823      	ldr	r3, [r4, #0]
34189f8a:	1c5a      	adds	r2, r3, #1
34189f8c:	6022      	str	r2, [r4, #0]
34189f8e:	7019      	strb	r1, [r3, #0]
34189f90:	68a3      	ldr	r3, [r4, #8]
34189f92:	f816 1f01 	ldrb.w	r1, [r6, #1]!
34189f96:	3b01      	subs	r3, #1
34189f98:	60a3      	str	r3, [r4, #8]
34189f9a:	2900      	cmp	r1, #0
34189f9c:	d1ed      	bne.n	34189f7a <_puts_r+0x52>
34189f9e:	2b00      	cmp	r3, #0
34189fa0:	da11      	bge.n	34189fc6 <_puts_r+0x9e>
34189fa2:	4622      	mov	r2, r4
34189fa4:	210a      	movs	r1, #10
34189fa6:	4628      	mov	r0, r5
34189fa8:	f000 f860 	bl	3418a06c <__swbuf_r>
34189fac:	3001      	adds	r0, #1
34189fae:	d0d7      	beq.n	34189f60 <_puts_r+0x38>
34189fb0:	250a      	movs	r5, #10
34189fb2:	e7d7      	b.n	34189f64 <_puts_r+0x3c>
34189fb4:	4622      	mov	r2, r4
34189fb6:	4628      	mov	r0, r5
34189fb8:	f000 f858 	bl	3418a06c <__swbuf_r>
34189fbc:	3001      	adds	r0, #1
34189fbe:	d1e7      	bne.n	34189f90 <_puts_r+0x68>
34189fc0:	e7ce      	b.n	34189f60 <_puts_r+0x38>
34189fc2:	3e01      	subs	r6, #1
34189fc4:	e7e4      	b.n	34189f90 <_puts_r+0x68>
34189fc6:	6823      	ldr	r3, [r4, #0]
34189fc8:	1c5a      	adds	r2, r3, #1
34189fca:	6022      	str	r2, [r4, #0]
34189fcc:	220a      	movs	r2, #10
34189fce:	701a      	strb	r2, [r3, #0]
34189fd0:	e7ee      	b.n	34189fb0 <_puts_r+0x88>
	...

34189fd4 <puts>:
34189fd4:	4b02      	ldr	r3, [pc, #8]	@ (34189fe0 <puts+0xc>)
34189fd6:	4601      	mov	r1, r0
34189fd8:	6818      	ldr	r0, [r3, #0]
34189fda:	f7ff bfa5 	b.w	34189f28 <_puts_r>
34189fde:	bf00      	nop
34189fe0:	341c0378 	.word	0x341c0378

34189fe4 <__sread>:
34189fe4:	b510      	push	{r4, lr}
34189fe6:	460c      	mov	r4, r1
34189fe8:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
34189fec:	f000 f8fe 	bl	3418a1ec <_read_r>
34189ff0:	2800      	cmp	r0, #0
34189ff2:	bfab      	itete	ge
34189ff4:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
34189ff6:	89a3      	ldrhlt	r3, [r4, #12]
34189ff8:	181b      	addge	r3, r3, r0
34189ffa:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
34189ffe:	bfac      	ite	ge
3418a000:	6563      	strge	r3, [r4, #84]	@ 0x54
3418a002:	81a3      	strhlt	r3, [r4, #12]
3418a004:	bd10      	pop	{r4, pc}

3418a006 <__swrite>:
3418a006:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418a00a:	461f      	mov	r7, r3
3418a00c:	898b      	ldrh	r3, [r1, #12]
3418a00e:	4605      	mov	r5, r0
3418a010:	460c      	mov	r4, r1
3418a012:	05db      	lsls	r3, r3, #23
3418a014:	4616      	mov	r6, r2
3418a016:	d505      	bpl.n	3418a024 <__swrite+0x1e>
3418a018:	2302      	movs	r3, #2
3418a01a:	2200      	movs	r2, #0
3418a01c:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a020:	f000 f8d2 	bl	3418a1c8 <_lseek_r>
3418a024:	89a3      	ldrh	r3, [r4, #12]
3418a026:	4632      	mov	r2, r6
3418a028:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418a02c:	4628      	mov	r0, r5
3418a02e:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
3418a032:	81a3      	strh	r3, [r4, #12]
3418a034:	463b      	mov	r3, r7
3418a036:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
3418a03a:	f000 b8e9 	b.w	3418a210 <_write_r>

3418a03e <__sseek>:
3418a03e:	b510      	push	{r4, lr}
3418a040:	460c      	mov	r4, r1
3418a042:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a046:	f000 f8bf 	bl	3418a1c8 <_lseek_r>
3418a04a:	1c42      	adds	r2, r0, #1
3418a04c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a050:	bf15      	itete	ne
3418a052:	6560      	strne	r0, [r4, #84]	@ 0x54
3418a054:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
3418a058:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
3418a05c:	81a3      	strheq	r3, [r4, #12]
3418a05e:	bf18      	it	ne
3418a060:	81a3      	strhne	r3, [r4, #12]
3418a062:	bd10      	pop	{r4, pc}

3418a064 <__sclose>:
3418a064:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a068:	f000 b89e 	b.w	3418a1a8 <_close_r>

3418a06c <__swbuf_r>:
3418a06c:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418a06e:	460e      	mov	r6, r1
3418a070:	4614      	mov	r4, r2
3418a072:	4605      	mov	r5, r0
3418a074:	b118      	cbz	r0, 3418a07e <__swbuf_r+0x12>
3418a076:	6a03      	ldr	r3, [r0, #32]
3418a078:	b90b      	cbnz	r3, 3418a07e <__swbuf_r+0x12>
3418a07a:	f7ff ff0d 	bl	34189e98 <__sinit>
3418a07e:	69a3      	ldr	r3, [r4, #24]
3418a080:	60a3      	str	r3, [r4, #8]
3418a082:	89a3      	ldrh	r3, [r4, #12]
3418a084:	071a      	lsls	r2, r3, #28
3418a086:	d501      	bpl.n	3418a08c <__swbuf_r+0x20>
3418a088:	6923      	ldr	r3, [r4, #16]
3418a08a:	b943      	cbnz	r3, 3418a09e <__swbuf_r+0x32>
3418a08c:	4621      	mov	r1, r4
3418a08e:	4628      	mov	r0, r5
3418a090:	f000 f82a 	bl	3418a0e8 <__swsetup_r>
3418a094:	b118      	cbz	r0, 3418a09e <__swbuf_r+0x32>
3418a096:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
3418a09a:	4638      	mov	r0, r7
3418a09c:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
3418a09e:	6823      	ldr	r3, [r4, #0]
3418a0a0:	b2f6      	uxtb	r6, r6
3418a0a2:	6922      	ldr	r2, [r4, #16]
3418a0a4:	4637      	mov	r7, r6
3418a0a6:	1a98      	subs	r0, r3, r2
3418a0a8:	6963      	ldr	r3, [r4, #20]
3418a0aa:	4283      	cmp	r3, r0
3418a0ac:	dc05      	bgt.n	3418a0ba <__swbuf_r+0x4e>
3418a0ae:	4621      	mov	r1, r4
3418a0b0:	4628      	mov	r0, r5
3418a0b2:	f001 fd29 	bl	3418bb08 <_fflush_r>
3418a0b6:	2800      	cmp	r0, #0
3418a0b8:	d1ed      	bne.n	3418a096 <__swbuf_r+0x2a>
3418a0ba:	68a3      	ldr	r3, [r4, #8]
3418a0bc:	3b01      	subs	r3, #1
3418a0be:	60a3      	str	r3, [r4, #8]
3418a0c0:	6823      	ldr	r3, [r4, #0]
3418a0c2:	1c5a      	adds	r2, r3, #1
3418a0c4:	6022      	str	r2, [r4, #0]
3418a0c6:	701e      	strb	r6, [r3, #0]
3418a0c8:	1c43      	adds	r3, r0, #1
3418a0ca:	6962      	ldr	r2, [r4, #20]
3418a0cc:	429a      	cmp	r2, r3
3418a0ce:	d004      	beq.n	3418a0da <__swbuf_r+0x6e>
3418a0d0:	89a3      	ldrh	r3, [r4, #12]
3418a0d2:	07db      	lsls	r3, r3, #31
3418a0d4:	d5e1      	bpl.n	3418a09a <__swbuf_r+0x2e>
3418a0d6:	2e0a      	cmp	r6, #10
3418a0d8:	d1df      	bne.n	3418a09a <__swbuf_r+0x2e>
3418a0da:	4621      	mov	r1, r4
3418a0dc:	4628      	mov	r0, r5
3418a0de:	f001 fd13 	bl	3418bb08 <_fflush_r>
3418a0e2:	2800      	cmp	r0, #0
3418a0e4:	d0d9      	beq.n	3418a09a <__swbuf_r+0x2e>
3418a0e6:	e7d6      	b.n	3418a096 <__swbuf_r+0x2a>

3418a0e8 <__swsetup_r>:
3418a0e8:	b538      	push	{r3, r4, r5, lr}
3418a0ea:	4b28      	ldr	r3, [pc, #160]	@ (3418a18c <__swsetup_r+0xa4>)
3418a0ec:	4605      	mov	r5, r0
3418a0ee:	460c      	mov	r4, r1
3418a0f0:	6818      	ldr	r0, [r3, #0]
3418a0f2:	b118      	cbz	r0, 3418a0fc <__swsetup_r+0x14>
3418a0f4:	6a03      	ldr	r3, [r0, #32]
3418a0f6:	b90b      	cbnz	r3, 3418a0fc <__swsetup_r+0x14>
3418a0f8:	f7ff fece 	bl	34189e98 <__sinit>
3418a0fc:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a100:	071a      	lsls	r2, r3, #28
3418a102:	d421      	bmi.n	3418a148 <__swsetup_r+0x60>
3418a104:	06d8      	lsls	r0, r3, #27
3418a106:	d407      	bmi.n	3418a118 <__swsetup_r+0x30>
3418a108:	2209      	movs	r2, #9
3418a10a:	602a      	str	r2, [r5, #0]
3418a10c:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418a110:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a114:	81a3      	strh	r3, [r4, #12]
3418a116:	e030      	b.n	3418a17a <__swsetup_r+0x92>
3418a118:	0759      	lsls	r1, r3, #29
3418a11a:	d512      	bpl.n	3418a142 <__swsetup_r+0x5a>
3418a11c:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418a11e:	b141      	cbz	r1, 3418a132 <__swsetup_r+0x4a>
3418a120:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418a124:	4299      	cmp	r1, r3
3418a126:	d002      	beq.n	3418a12e <__swsetup_r+0x46>
3418a128:	4628      	mov	r0, r5
3418a12a:	f000 fea3 	bl	3418ae74 <_free_r>
3418a12e:	2300      	movs	r3, #0
3418a130:	6363      	str	r3, [r4, #52]	@ 0x34
3418a132:	2200      	movs	r2, #0
3418a134:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a138:	6062      	str	r2, [r4, #4]
3418a13a:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
3418a13e:	6922      	ldr	r2, [r4, #16]
3418a140:	6022      	str	r2, [r4, #0]
3418a142:	f043 0308 	orr.w	r3, r3, #8
3418a146:	81a3      	strh	r3, [r4, #12]
3418a148:	6922      	ldr	r2, [r4, #16]
3418a14a:	b93a      	cbnz	r2, 3418a15c <__swsetup_r+0x74>
3418a14c:	059a      	lsls	r2, r3, #22
3418a14e:	d501      	bpl.n	3418a154 <__swsetup_r+0x6c>
3418a150:	0618      	lsls	r0, r3, #24
3418a152:	d503      	bpl.n	3418a15c <__swsetup_r+0x74>
3418a154:	4621      	mov	r1, r4
3418a156:	4628      	mov	r0, r5
3418a158:	f001 fd22 	bl	3418bba0 <__smakebuf_r>
3418a15c:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a160:	f013 0201 	ands.w	r2, r3, #1
3418a164:	d00a      	beq.n	3418a17c <__swsetup_r+0x94>
3418a166:	2200      	movs	r2, #0
3418a168:	60a2      	str	r2, [r4, #8]
3418a16a:	6962      	ldr	r2, [r4, #20]
3418a16c:	4252      	negs	r2, r2
3418a16e:	61a2      	str	r2, [r4, #24]
3418a170:	6922      	ldr	r2, [r4, #16]
3418a172:	b942      	cbnz	r2, 3418a186 <__swsetup_r+0x9e>
3418a174:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
3418a178:	d1c8      	bne.n	3418a10c <__swsetup_r+0x24>
3418a17a:	bd38      	pop	{r3, r4, r5, pc}
3418a17c:	0799      	lsls	r1, r3, #30
3418a17e:	bf58      	it	pl
3418a180:	6962      	ldrpl	r2, [r4, #20]
3418a182:	60a2      	str	r2, [r4, #8]
3418a184:	e7f4      	b.n	3418a170 <__swsetup_r+0x88>
3418a186:	2000      	movs	r0, #0
3418a188:	e7f7      	b.n	3418a17a <__swsetup_r+0x92>
3418a18a:	bf00      	nop
3418a18c:	341c0378 	.word	0x341c0378

3418a190 <memset>:
3418a190:	4402      	add	r2, r0
3418a192:	4603      	mov	r3, r0
3418a194:	4293      	cmp	r3, r2
3418a196:	d100      	bne.n	3418a19a <memset+0xa>
3418a198:	4770      	bx	lr
3418a19a:	f803 1b01 	strb.w	r1, [r3], #1
3418a19e:	e7f9      	b.n	3418a194 <memset+0x4>

3418a1a0 <_localeconv_r>:
3418a1a0:	4800      	ldr	r0, [pc, #0]	@ (3418a1a4 <_localeconv_r+0x4>)
3418a1a2:	4770      	bx	lr
3418a1a4:	341c04b8 	.word	0x341c04b8

3418a1a8 <_close_r>:
3418a1a8:	b538      	push	{r3, r4, r5, lr}
3418a1aa:	2300      	movs	r3, #0
3418a1ac:	4d05      	ldr	r5, [pc, #20]	@ (3418a1c4 <_close_r+0x1c>)
3418a1ae:	4604      	mov	r4, r0
3418a1b0:	4608      	mov	r0, r1
3418a1b2:	602b      	str	r3, [r5, #0]
3418a1b4:	f7fe fc12 	bl	341889dc <_close>
3418a1b8:	1c43      	adds	r3, r0, #1
3418a1ba:	d102      	bne.n	3418a1c2 <_close_r+0x1a>
3418a1bc:	682b      	ldr	r3, [r5, #0]
3418a1be:	b103      	cbz	r3, 3418a1c2 <_close_r+0x1a>
3418a1c0:	6023      	str	r3, [r4, #0]
3418a1c2:	bd38      	pop	{r3, r4, r5, pc}
3418a1c4:	341c5294 	.word	0x341c5294

3418a1c8 <_lseek_r>:
3418a1c8:	b538      	push	{r3, r4, r5, lr}
3418a1ca:	4604      	mov	r4, r0
3418a1cc:	4d06      	ldr	r5, [pc, #24]	@ (3418a1e8 <_lseek_r+0x20>)
3418a1ce:	4608      	mov	r0, r1
3418a1d0:	4611      	mov	r1, r2
3418a1d2:	2200      	movs	r2, #0
3418a1d4:	602a      	str	r2, [r5, #0]
3418a1d6:	461a      	mov	r2, r3
3418a1d8:	f7fe fc0c 	bl	341889f4 <_lseek>
3418a1dc:	1c43      	adds	r3, r0, #1
3418a1de:	d102      	bne.n	3418a1e6 <_lseek_r+0x1e>
3418a1e0:	682b      	ldr	r3, [r5, #0]
3418a1e2:	b103      	cbz	r3, 3418a1e6 <_lseek_r+0x1e>
3418a1e4:	6023      	str	r3, [r4, #0]
3418a1e6:	bd38      	pop	{r3, r4, r5, pc}
3418a1e8:	341c5294 	.word	0x341c5294

3418a1ec <_read_r>:
3418a1ec:	b538      	push	{r3, r4, r5, lr}
3418a1ee:	4604      	mov	r4, r0
3418a1f0:	4d06      	ldr	r5, [pc, #24]	@ (3418a20c <_read_r+0x20>)
3418a1f2:	4608      	mov	r0, r1
3418a1f4:	4611      	mov	r1, r2
3418a1f6:	2200      	movs	r2, #0
3418a1f8:	602a      	str	r2, [r5, #0]
3418a1fa:	461a      	mov	r2, r3
3418a1fc:	f7fe fbd2 	bl	341889a4 <_read>
3418a200:	1c43      	adds	r3, r0, #1
3418a202:	d102      	bne.n	3418a20a <_read_r+0x1e>
3418a204:	682b      	ldr	r3, [r5, #0]
3418a206:	b103      	cbz	r3, 3418a20a <_read_r+0x1e>
3418a208:	6023      	str	r3, [r4, #0]
3418a20a:	bd38      	pop	{r3, r4, r5, pc}
3418a20c:	341c5294 	.word	0x341c5294

3418a210 <_write_r>:
3418a210:	b538      	push	{r3, r4, r5, lr}
3418a212:	4604      	mov	r4, r0
3418a214:	4d06      	ldr	r5, [pc, #24]	@ (3418a230 <_write_r+0x20>)
3418a216:	4608      	mov	r0, r1
3418a218:	4611      	mov	r1, r2
3418a21a:	2200      	movs	r2, #0
3418a21c:	602a      	str	r2, [r5, #0]
3418a21e:	461a      	mov	r2, r3
3418a220:	f7fe fbce 	bl	341889c0 <_write>
3418a224:	1c43      	adds	r3, r0, #1
3418a226:	d102      	bne.n	3418a22e <_write_r+0x1e>
3418a228:	682b      	ldr	r3, [r5, #0]
3418a22a:	b103      	cbz	r3, 3418a22e <_write_r+0x1e>
3418a22c:	6023      	str	r3, [r4, #0]
3418a22e:	bd38      	pop	{r3, r4, r5, pc}
3418a230:	341c5294 	.word	0x341c5294

3418a234 <__errno>:
3418a234:	4b01      	ldr	r3, [pc, #4]	@ (3418a23c <__errno+0x8>)
3418a236:	6818      	ldr	r0, [r3, #0]
3418a238:	4770      	bx	lr
3418a23a:	bf00      	nop
3418a23c:	341c0378 	.word	0x341c0378

3418a240 <__libc_init_array>:
3418a240:	b570      	push	{r4, r5, r6, lr}
3418a242:	4b0d      	ldr	r3, [pc, #52]	@ (3418a278 <__libc_init_array+0x38>)
3418a244:	2600      	movs	r6, #0
3418a246:	4d0d      	ldr	r5, [pc, #52]	@ (3418a27c <__libc_init_array+0x3c>)
3418a248:	1b5b      	subs	r3, r3, r5
3418a24a:	109c      	asrs	r4, r3, #2
3418a24c:	42a6      	cmp	r6, r4
3418a24e:	d109      	bne.n	3418a264 <__libc_init_array+0x24>
3418a250:	4d0b      	ldr	r5, [pc, #44]	@ (3418a280 <__libc_init_array+0x40>)
3418a252:	f001 fdc1 	bl	3418bdd8 <_init>
3418a256:	4b0b      	ldr	r3, [pc, #44]	@ (3418a284 <__libc_init_array+0x44>)
3418a258:	2600      	movs	r6, #0
3418a25a:	1b5b      	subs	r3, r3, r5
3418a25c:	109c      	asrs	r4, r3, #2
3418a25e:	42a6      	cmp	r6, r4
3418a260:	d105      	bne.n	3418a26e <__libc_init_array+0x2e>
3418a262:	bd70      	pop	{r4, r5, r6, pc}
3418a264:	f855 3b04 	ldr.w	r3, [r5], #4
3418a268:	3601      	adds	r6, #1
3418a26a:	4798      	blx	r3
3418a26c:	e7ee      	b.n	3418a24c <__libc_init_array+0xc>
3418a26e:	f855 3b04 	ldr.w	r3, [r5], #4
3418a272:	3601      	adds	r6, #1
3418a274:	4798      	blx	r3
3418a276:	e7f2      	b.n	3418a25e <__libc_init_array+0x1e>
3418a278:	3418c34c 	.word	0x3418c34c
3418a27c:	3418c34c 	.word	0x3418c34c
3418a280:	3418c34c 	.word	0x3418c34c
3418a284:	3418c350 	.word	0x3418c350

3418a288 <__retarget_lock_init_recursive>:
3418a288:	4770      	bx	lr

3418a28a <__retarget_lock_acquire_recursive>:
3418a28a:	4770      	bx	lr

3418a28c <__retarget_lock_release_recursive>:
3418a28c:	4770      	bx	lr

3418a28e <memchr>:
3418a28e:	b2c9      	uxtb	r1, r1
3418a290:	4603      	mov	r3, r0
3418a292:	4402      	add	r2, r0
3418a294:	b510      	push	{r4, lr}
3418a296:	4293      	cmp	r3, r2
3418a298:	4618      	mov	r0, r3
3418a29a:	d101      	bne.n	3418a2a0 <memchr+0x12>
3418a29c:	2000      	movs	r0, #0
3418a29e:	e003      	b.n	3418a2a8 <memchr+0x1a>
3418a2a0:	7804      	ldrb	r4, [r0, #0]
3418a2a2:	3301      	adds	r3, #1
3418a2a4:	428c      	cmp	r4, r1
3418a2a6:	d1f6      	bne.n	3418a296 <memchr+0x8>
3418a2a8:	bd10      	pop	{r4, pc}

3418a2aa <memcpy>:
3418a2aa:	440a      	add	r2, r1
3418a2ac:	1e43      	subs	r3, r0, #1
3418a2ae:	4291      	cmp	r1, r2
3418a2b0:	d100      	bne.n	3418a2b4 <memcpy+0xa>
3418a2b2:	4770      	bx	lr
3418a2b4:	b510      	push	{r4, lr}
3418a2b6:	f811 4b01 	ldrb.w	r4, [r1], #1
3418a2ba:	4291      	cmp	r1, r2
3418a2bc:	f803 4f01 	strb.w	r4, [r3, #1]!
3418a2c0:	d1f9      	bne.n	3418a2b6 <memcpy+0xc>
3418a2c2:	bd10      	pop	{r4, pc}

3418a2c4 <quorem>:
3418a2c4:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418a2c8:	6903      	ldr	r3, [r0, #16]
3418a2ca:	4607      	mov	r7, r0
3418a2cc:	690c      	ldr	r4, [r1, #16]
3418a2ce:	42a3      	cmp	r3, r4
3418a2d0:	f2c0 8083 	blt.w	3418a3da <quorem+0x116>
3418a2d4:	3c01      	subs	r4, #1
3418a2d6:	f100 0514 	add.w	r5, r0, #20
3418a2da:	f101 0814 	add.w	r8, r1, #20
3418a2de:	00a3      	lsls	r3, r4, #2
3418a2e0:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418a2e4:	eb08 0984 	add.w	r9, r8, r4, lsl #2
3418a2e8:	9300      	str	r3, [sp, #0]
3418a2ea:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418a2ee:	9301      	str	r3, [sp, #4]
3418a2f0:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
3418a2f4:	3301      	adds	r3, #1
3418a2f6:	429a      	cmp	r2, r3
3418a2f8:	fbb2 f6f3 	udiv	r6, r2, r3
3418a2fc:	d331      	bcc.n	3418a362 <quorem+0x9e>
3418a2fe:	f04f 0a00 	mov.w	sl, #0
3418a302:	46c4      	mov	ip, r8
3418a304:	46ae      	mov	lr, r5
3418a306:	46d3      	mov	fp, sl
3418a308:	f85c 3b04 	ldr.w	r3, [ip], #4
3418a30c:	b298      	uxth	r0, r3
3418a30e:	45e1      	cmp	r9, ip
3418a310:	ea4f 4313 	mov.w	r3, r3, lsr #16
3418a314:	fb06 a000 	mla	r0, r6, r0, sl
3418a318:	ea4f 4210 	mov.w	r2, r0, lsr #16
3418a31c:	b280      	uxth	r0, r0
3418a31e:	fb06 2303 	mla	r3, r6, r3, r2
3418a322:	f8de 2000 	ldr.w	r2, [lr]
3418a326:	b292      	uxth	r2, r2
3418a328:	ea4f 4a13 	mov.w	sl, r3, lsr #16
3418a32c:	eba2 0200 	sub.w	r2, r2, r0
3418a330:	b29b      	uxth	r3, r3
3418a332:	f8de 0000 	ldr.w	r0, [lr]
3418a336:	445a      	add	r2, fp
3418a338:	ebc3 4322 	rsb	r3, r3, r2, asr #16
3418a33c:	b292      	uxth	r2, r2
3418a33e:	eb03 4310 	add.w	r3, r3, r0, lsr #16
3418a342:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
3418a346:	ea4f 4b23 	mov.w	fp, r3, asr #16
3418a34a:	f84e 2b04 	str.w	r2, [lr], #4
3418a34e:	d2db      	bcs.n	3418a308 <quorem+0x44>
3418a350:	9b00      	ldr	r3, [sp, #0]
3418a352:	58eb      	ldr	r3, [r5, r3]
3418a354:	b92b      	cbnz	r3, 3418a362 <quorem+0x9e>
3418a356:	9b01      	ldr	r3, [sp, #4]
3418a358:	3b04      	subs	r3, #4
3418a35a:	429d      	cmp	r5, r3
3418a35c:	461a      	mov	r2, r3
3418a35e:	d330      	bcc.n	3418a3c2 <quorem+0xfe>
3418a360:	613c      	str	r4, [r7, #16]
3418a362:	4638      	mov	r0, r7
3418a364:	f001 f902 	bl	3418b56c <__mcmp>
3418a368:	2800      	cmp	r0, #0
3418a36a:	db26      	blt.n	3418a3ba <quorem+0xf6>
3418a36c:	4629      	mov	r1, r5
3418a36e:	2000      	movs	r0, #0
3418a370:	f858 2b04 	ldr.w	r2, [r8], #4
3418a374:	f8d1 c000 	ldr.w	ip, [r1]
3418a378:	fa1f fe82 	uxth.w	lr, r2
3418a37c:	45c1      	cmp	r9, r8
3418a37e:	fa1f f38c 	uxth.w	r3, ip
3418a382:	ea4f 4212 	mov.w	r2, r2, lsr #16
3418a386:	eba3 030e 	sub.w	r3, r3, lr
3418a38a:	4403      	add	r3, r0
3418a38c:	ebc2 4223 	rsb	r2, r2, r3, asr #16
3418a390:	b29b      	uxth	r3, r3
3418a392:	eb02 421c 	add.w	r2, r2, ip, lsr #16
3418a396:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
3418a39a:	ea4f 4022 	mov.w	r0, r2, asr #16
3418a39e:	f841 3b04 	str.w	r3, [r1], #4
3418a3a2:	d2e5      	bcs.n	3418a370 <quorem+0xac>
3418a3a4:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418a3a8:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418a3ac:	b922      	cbnz	r2, 3418a3b8 <quorem+0xf4>
3418a3ae:	3b04      	subs	r3, #4
3418a3b0:	429d      	cmp	r5, r3
3418a3b2:	461a      	mov	r2, r3
3418a3b4:	d30b      	bcc.n	3418a3ce <quorem+0x10a>
3418a3b6:	613c      	str	r4, [r7, #16]
3418a3b8:	3601      	adds	r6, #1
3418a3ba:	4630      	mov	r0, r6
3418a3bc:	b003      	add	sp, #12
3418a3be:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418a3c2:	6812      	ldr	r2, [r2, #0]
3418a3c4:	3b04      	subs	r3, #4
3418a3c6:	2a00      	cmp	r2, #0
3418a3c8:	d1ca      	bne.n	3418a360 <quorem+0x9c>
3418a3ca:	3c01      	subs	r4, #1
3418a3cc:	e7c5      	b.n	3418a35a <quorem+0x96>
3418a3ce:	6812      	ldr	r2, [r2, #0]
3418a3d0:	3b04      	subs	r3, #4
3418a3d2:	2a00      	cmp	r2, #0
3418a3d4:	d1ef      	bne.n	3418a3b6 <quorem+0xf2>
3418a3d6:	3c01      	subs	r4, #1
3418a3d8:	e7ea      	b.n	3418a3b0 <quorem+0xec>
3418a3da:	2000      	movs	r0, #0
3418a3dc:	e7ee      	b.n	3418a3bc <quorem+0xf8>
	...

3418a3e0 <_dtoa_r>:
3418a3e0:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418a3e4:	ed2d 8b02 	vpush	{d8}
3418a3e8:	b091      	sub	sp, #68	@ 0x44
3418a3ea:	4681      	mov	r9, r0
3418a3ec:	9207      	str	r2, [sp, #28]
3418a3ee:	69c2      	ldr	r2, [r0, #28]
3418a3f0:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
3418a3f2:	9105      	str	r1, [sp, #20]
3418a3f4:	930d      	str	r3, [sp, #52]	@ 0x34
3418a3f6:	ec55 4b10 	vmov	r4, r5, d0
3418a3fa:	ed8d 0b08 	vstr	d0, [sp, #32]
3418a3fe:	b982      	cbnz	r2, 3418a422 <_dtoa_r+0x42>
3418a400:	2010      	movs	r0, #16
3418a402:	f000 fd81 	bl	3418af08 <malloc>
3418a406:	4602      	mov	r2, r0
3418a408:	f8c9 001c 	str.w	r0, [r9, #28]
3418a40c:	b920      	cbnz	r0, 3418a418 <_dtoa_r+0x38>
3418a40e:	4b9e      	ldr	r3, [pc, #632]	@ (3418a688 <_dtoa_r+0x2a8>)
3418a410:	21ef      	movs	r1, #239	@ 0xef
3418a412:	489e      	ldr	r0, [pc, #632]	@ (3418a68c <_dtoa_r+0x2ac>)
3418a414:	f001 fc30 	bl	3418bc78 <__assert_func>
3418a418:	2300      	movs	r3, #0
3418a41a:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418a41e:	6003      	str	r3, [r0, #0]
3418a420:	60c3      	str	r3, [r0, #12]
3418a422:	6811      	ldr	r1, [r2, #0]
3418a424:	b159      	cbz	r1, 3418a43e <_dtoa_r+0x5e>
3418a426:	6852      	ldr	r2, [r2, #4]
3418a428:	2301      	movs	r3, #1
3418a42a:	4648      	mov	r0, r9
3418a42c:	4093      	lsls	r3, r2
3418a42e:	604a      	str	r2, [r1, #4]
3418a430:	608b      	str	r3, [r1, #8]
3418a432:	f000 fe5d 	bl	3418b0f0 <_Bfree>
3418a436:	f8d9 301c 	ldr.w	r3, [r9, #28]
3418a43a:	2200      	movs	r2, #0
3418a43c:	601a      	str	r2, [r3, #0]
3418a43e:	1e2f      	subs	r7, r5, #0
3418a440:	bfb7      	itett	lt
3418a442:	2301      	movlt	r3, #1
3418a444:	2300      	movge	r3, #0
3418a446:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
3418a44a:	6033      	strlt	r3, [r6, #0]
3418a44c:	bfa8      	it	ge
3418a44e:	6033      	strge	r3, [r6, #0]
3418a450:	4b8f      	ldr	r3, [pc, #572]	@ (3418a690 <_dtoa_r+0x2b0>)
3418a452:	bfb8      	it	lt
3418a454:	9709      	strlt	r7, [sp, #36]	@ 0x24
3418a456:	43bb      	bics	r3, r7
3418a458:	d110      	bne.n	3418a47c <_dtoa_r+0x9c>
3418a45a:	f3c7 0713 	ubfx	r7, r7, #0, #20
3418a45e:	f242 730f 	movw	r3, #9999	@ 0x270f
3418a462:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a464:	4327      	orrs	r7, r4
3418a466:	6013      	str	r3, [r2, #0]
3418a468:	f000 84d3 	beq.w	3418ae12 <_dtoa_r+0xa32>
3418a46c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a46e:	4f89      	ldr	r7, [pc, #548]	@ (3418a694 <_dtoa_r+0x2b4>)
3418a470:	2b00      	cmp	r3, #0
3418a472:	f000 84d5 	beq.w	3418ae20 <_dtoa_r+0xa40>
3418a476:	1cfb      	adds	r3, r7, #3
3418a478:	f000 bcd0 	b.w	3418ae1c <_dtoa_r+0xa3c>
3418a47c:	ed9d 8b08 	vldr	d8, [sp, #32]
3418a480:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a484:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a488:	d10a      	bne.n	3418a4a0 <_dtoa_r+0xc0>
3418a48a:	2301      	movs	r3, #1
3418a48c:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a48e:	6013      	str	r3, [r2, #0]
3418a490:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a492:	b113      	cbz	r3, 3418a49a <_dtoa_r+0xba>
3418a494:	4b80      	ldr	r3, [pc, #512]	@ (3418a698 <_dtoa_r+0x2b8>)
3418a496:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418a498:	6013      	str	r3, [r2, #0]
3418a49a:	4f80      	ldr	r7, [pc, #512]	@ (3418a69c <_dtoa_r+0x2bc>)
3418a49c:	f000 bcc0 	b.w	3418ae20 <_dtoa_r+0xa40>
3418a4a0:	aa0e      	add	r2, sp, #56	@ 0x38
3418a4a2:	eeb0 0b48 	vmov.f64	d0, d8
3418a4a6:	a90f      	add	r1, sp, #60	@ 0x3c
3418a4a8:	4648      	mov	r0, r9
3418a4aa:	f001 f917 	bl	3418b6dc <__d2b>
3418a4ae:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a4b0:	0d3b      	lsrs	r3, r7, #20
3418a4b2:	9001      	str	r0, [sp, #4]
3418a4b4:	d046      	beq.n	3418a544 <_dtoa_r+0x164>
3418a4b6:	ee18 1a90 	vmov	r1, s17
3418a4ba:	eeb0 7b48 	vmov.f64	d7, d8
3418a4be:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
3418a4c2:	2000      	movs	r0, #0
3418a4c4:	f3c1 0113 	ubfx	r1, r1, #0, #20
3418a4c8:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
3418a4cc:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
3418a4d0:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
3418a4d4:	ee07 1a90 	vmov	s15, r1
3418a4d8:	900b      	str	r0, [sp, #44]	@ 0x2c
3418a4da:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a4de:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 3418a670 <_dtoa_r+0x290>
3418a4e2:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 3418a678 <_dtoa_r+0x298>
3418a4e6:	eea7 6b05 	vfma.f64	d6, d7, d5
3418a4ea:	ee07 3a90 	vmov	s15, r3
3418a4ee:	eeb8 4be7 	vcvt.f64.s32	d4, s15
3418a4f2:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 3418a680 <_dtoa_r+0x2a0>
3418a4f6:	eeb0 7b46 	vmov.f64	d7, d6
3418a4fa:	eea4 7b05 	vfma.f64	d7, d4, d5
3418a4fe:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
3418a502:	eefd 6bc7 	vcvt.s32.f64	s13, d7
3418a506:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a50a:	ee16 8a90 	vmov	r8, s13
3418a50e:	d508      	bpl.n	3418a522 <_dtoa_r+0x142>
3418a510:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a514:	eeb4 6b47 	vcmp.f64	d6, d7
3418a518:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a51c:	bf18      	it	ne
3418a51e:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
3418a522:	f1b8 0f16 	cmp.w	r8, #22
3418a526:	d82d      	bhi.n	3418a584 <_dtoa_r+0x1a4>
3418a528:	495d      	ldr	r1, [pc, #372]	@ (3418a6a0 <_dtoa_r+0x2c0>)
3418a52a:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
3418a52e:	ed91 7b00 	vldr	d7, [r1]
3418a532:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a536:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a53a:	d501      	bpl.n	3418a540 <_dtoa_r+0x160>
3418a53c:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
3418a540:	2100      	movs	r1, #0
3418a542:	e020      	b.n	3418a586 <_dtoa_r+0x1a6>
3418a544:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418a546:	2001      	movs	r0, #1
3418a548:	4413      	add	r3, r2
3418a54a:	f203 4132 	addw	r1, r3, #1074	@ 0x432
3418a54e:	2920      	cmp	r1, #32
3418a550:	bfc9      	itett	gt
3418a552:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
3418a556:	f1c1 0120 	rsble	r1, r1, #32
3418a55a:	408f      	lslgt	r7, r1
3418a55c:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
3418a560:	bfd8      	it	le
3418a562:	fa04 f101 	lslle.w	r1, r4, r1
3418a566:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
3418a56a:	bfc4      	itt	gt
3418a56c:	fa24 f101 	lsrgt.w	r1, r4, r1
3418a570:	4339      	orrgt	r1, r7
3418a572:	ee07 1a90 	vmov	s15, r1
3418a576:	eeb8 7b67 	vcvt.f64.u32	d7, s15
3418a57a:	ee17 1a90 	vmov	r1, s15
3418a57e:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
3418a582:	e7a5      	b.n	3418a4d0 <_dtoa_r+0xf0>
3418a584:	2101      	movs	r1, #1
3418a586:	1ad2      	subs	r2, r2, r3
3418a588:	910c      	str	r1, [sp, #48]	@ 0x30
3418a58a:	1e53      	subs	r3, r2, #1
3418a58c:	9304      	str	r3, [sp, #16]
3418a58e:	bf49      	itett	mi
3418a590:	f1c2 0301 	rsbmi	r3, r2, #1
3418a594:	2300      	movpl	r3, #0
3418a596:	9302      	strmi	r3, [sp, #8]
3418a598:	2300      	movmi	r3, #0
3418a59a:	bf54      	ite	pl
3418a59c:	9302      	strpl	r3, [sp, #8]
3418a59e:	9304      	strmi	r3, [sp, #16]
3418a5a0:	f1b8 0f00 	cmp.w	r8, #0
3418a5a4:	db16      	blt.n	3418a5d4 <_dtoa_r+0x1f4>
3418a5a6:	9b04      	ldr	r3, [sp, #16]
3418a5a8:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
3418a5ac:	4443      	add	r3, r8
3418a5ae:	9304      	str	r3, [sp, #16]
3418a5b0:	2300      	movs	r3, #0
3418a5b2:	9a05      	ldr	r2, [sp, #20]
3418a5b4:	2a09      	cmp	r2, #9
3418a5b6:	d843      	bhi.n	3418a640 <_dtoa_r+0x260>
3418a5b8:	2a05      	cmp	r2, #5
3418a5ba:	bfc5      	ittet	gt
3418a5bc:	3a04      	subgt	r2, #4
3418a5be:	2400      	movgt	r4, #0
3418a5c0:	2401      	movle	r4, #1
3418a5c2:	9205      	strgt	r2, [sp, #20]
3418a5c4:	9a05      	ldr	r2, [sp, #20]
3418a5c6:	3a02      	subs	r2, #2
3418a5c8:	2a03      	cmp	r2, #3
3418a5ca:	d844      	bhi.n	3418a656 <_dtoa_r+0x276>
3418a5cc:	e8df f002 	tbb	[pc, r2]
3418a5d0:	0b173634 	.word	0x0b173634
3418a5d4:	9b02      	ldr	r3, [sp, #8]
3418a5d6:	2200      	movs	r2, #0
3418a5d8:	eba3 0308 	sub.w	r3, r3, r8
3418a5dc:	920a      	str	r2, [sp, #40]	@ 0x28
3418a5de:	9302      	str	r3, [sp, #8]
3418a5e0:	f1c8 0300 	rsb	r3, r8, #0
3418a5e4:	e7e5      	b.n	3418a5b2 <_dtoa_r+0x1d2>
3418a5e6:	2201      	movs	r2, #1
3418a5e8:	9206      	str	r2, [sp, #24]
3418a5ea:	9a07      	ldr	r2, [sp, #28]
3418a5ec:	eb08 0b02 	add.w	fp, r8, r2
3418a5f0:	f10b 0a01 	add.w	sl, fp, #1
3418a5f4:	4652      	mov	r2, sl
3418a5f6:	2a01      	cmp	r2, #1
3418a5f8:	bfb8      	it	lt
3418a5fa:	2201      	movlt	r2, #1
3418a5fc:	e006      	b.n	3418a60c <_dtoa_r+0x22c>
3418a5fe:	2201      	movs	r2, #1
3418a600:	9206      	str	r2, [sp, #24]
3418a602:	9a07      	ldr	r2, [sp, #28]
3418a604:	2a00      	cmp	r2, #0
3418a606:	dd29      	ble.n	3418a65c <_dtoa_r+0x27c>
3418a608:	4693      	mov	fp, r2
3418a60a:	4692      	mov	sl, r2
3418a60c:	f8d9 501c 	ldr.w	r5, [r9, #28]
3418a610:	2100      	movs	r1, #0
3418a612:	2004      	movs	r0, #4
3418a614:	f100 0614 	add.w	r6, r0, #20
3418a618:	4296      	cmp	r6, r2
3418a61a:	d926      	bls.n	3418a66a <_dtoa_r+0x28a>
3418a61c:	4648      	mov	r0, r9
3418a61e:	6069      	str	r1, [r5, #4]
3418a620:	9303      	str	r3, [sp, #12]
3418a622:	f000 fd27 	bl	3418b074 <_Balloc>
3418a626:	9b03      	ldr	r3, [sp, #12]
3418a628:	4607      	mov	r7, r0
3418a62a:	2800      	cmp	r0, #0
3418a62c:	d13c      	bne.n	3418a6a8 <_dtoa_r+0x2c8>
3418a62e:	4b1d      	ldr	r3, [pc, #116]	@ (3418a6a4 <_dtoa_r+0x2c4>)
3418a630:	4602      	mov	r2, r0
3418a632:	f240 11af 	movw	r1, #431	@ 0x1af
3418a636:	e6ec      	b.n	3418a412 <_dtoa_r+0x32>
3418a638:	2200      	movs	r2, #0
3418a63a:	e7e1      	b.n	3418a600 <_dtoa_r+0x220>
3418a63c:	2200      	movs	r2, #0
3418a63e:	e7d3      	b.n	3418a5e8 <_dtoa_r+0x208>
3418a640:	2401      	movs	r4, #1
3418a642:	2200      	movs	r2, #0
3418a644:	e9cd 2405 	strd	r2, r4, [sp, #20]
3418a648:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
3418a64c:	2100      	movs	r1, #0
3418a64e:	2212      	movs	r2, #18
3418a650:	46da      	mov	sl, fp
3418a652:	9107      	str	r1, [sp, #28]
3418a654:	e7da      	b.n	3418a60c <_dtoa_r+0x22c>
3418a656:	2201      	movs	r2, #1
3418a658:	9206      	str	r2, [sp, #24]
3418a65a:	e7f5      	b.n	3418a648 <_dtoa_r+0x268>
3418a65c:	f04f 0b01 	mov.w	fp, #1
3418a660:	46da      	mov	sl, fp
3418a662:	465a      	mov	r2, fp
3418a664:	f8cd b01c 	str.w	fp, [sp, #28]
3418a668:	e7d0      	b.n	3418a60c <_dtoa_r+0x22c>
3418a66a:	3101      	adds	r1, #1
3418a66c:	0040      	lsls	r0, r0, #1
3418a66e:	e7d1      	b.n	3418a614 <_dtoa_r+0x234>
3418a670:	636f4361 	.word	0x636f4361
3418a674:	3fd287a7 	.word	0x3fd287a7
3418a678:	8b60c8b3 	.word	0x8b60c8b3
3418a67c:	3fc68a28 	.word	0x3fc68a28
3418a680:	509f79fb 	.word	0x509f79fb
3418a684:	3fd34413 	.word	0x3fd34413
3418a688:	3418c013 	.word	0x3418c013
3418a68c:	3418c02a 	.word	0x3418c02a
3418a690:	7ff00000 	.word	0x7ff00000
3418a694:	3418c00f 	.word	0x3418c00f
3418a698:	3418bfe3 	.word	0x3418bfe3
3418a69c:	3418bfe2 	.word	0x3418bfe2
3418a6a0:	3418c178 	.word	0x3418c178
3418a6a4:	3418c082 	.word	0x3418c082
3418a6a8:	f8d9 201c 	ldr.w	r2, [r9, #28]
3418a6ac:	f1ba 0f0e 	cmp.w	sl, #14
3418a6b0:	6010      	str	r0, [r2, #0]
3418a6b2:	d860      	bhi.n	3418a776 <_dtoa_r+0x396>
3418a6b4:	2c00      	cmp	r4, #0
3418a6b6:	d05e      	beq.n	3418a776 <_dtoa_r+0x396>
3418a6b8:	f1b8 0f00 	cmp.w	r8, #0
3418a6bc:	f340 80a5 	ble.w	3418a80a <_dtoa_r+0x42a>
3418a6c0:	f008 010f 	and.w	r1, r8, #15
3418a6c4:	4abd      	ldr	r2, [pc, #756]	@ (3418a9bc <_dtoa_r+0x5dc>)
3418a6c6:	f418 7f80 	tst.w	r8, #256	@ 0x100
3418a6ca:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
3418a6ce:	ea4f 1128 	mov.w	r1, r8, asr #4
3418a6d2:	ed92 6b00 	vldr	d6, [r2]
3418a6d6:	f000 808a 	beq.w	3418a7ee <_dtoa_r+0x40e>
3418a6da:	4ab9      	ldr	r2, [pc, #740]	@ (3418a9c0 <_dtoa_r+0x5e0>)
3418a6dc:	f001 010f 	and.w	r1, r1, #15
3418a6e0:	ed92 7b08 	vldr	d7, [r2, #32]
3418a6e4:	2203      	movs	r2, #3
3418a6e6:	ee88 5b07 	vdiv.f64	d5, d8, d7
3418a6ea:	48b5      	ldr	r0, [pc, #724]	@ (3418a9c0 <_dtoa_r+0x5e0>)
3418a6ec:	2900      	cmp	r1, #0
3418a6ee:	f040 8082 	bne.w	3418a7f6 <_dtoa_r+0x416>
3418a6f2:	ee85 7b06 	vdiv.f64	d7, d5, d6
3418a6f6:	990c      	ldr	r1, [sp, #48]	@ 0x30
3418a6f8:	2900      	cmp	r1, #0
3418a6fa:	f000 80ac 	beq.w	3418a856 <_dtoa_r+0x476>
3418a6fe:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
3418a702:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a706:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a70a:	f140 80a4 	bpl.w	3418a856 <_dtoa_r+0x476>
3418a70e:	f1ba 0f00 	cmp.w	sl, #0
3418a712:	f000 80a0 	beq.w	3418a856 <_dtoa_r+0x476>
3418a716:	f1bb 0f00 	cmp.w	fp, #0
3418a71a:	dd2c      	ble.n	3418a776 <_dtoa_r+0x396>
3418a71c:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
3418a720:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
3418a724:	3201      	adds	r2, #1
3418a726:	465e      	mov	r6, fp
3418a728:	9103      	str	r1, [sp, #12]
3418a72a:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a72e:	ee06 2a90 	vmov	s13, r2
3418a732:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
3418a736:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a73a:	eea6 5b07 	vfma.f64	d5, d6, d7
3418a73e:	ee15 2a90 	vmov	r2, s11
3418a742:	ec51 0b15 	vmov	r0, r1, d5
3418a746:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
3418a74a:	ec41 0b16 	vmov	d6, r0, r1
3418a74e:	2e00      	cmp	r6, #0
3418a750:	f040 8085 	bne.w	3418a85e <_dtoa_r+0x47e>
3418a754:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
3418a758:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a75c:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a760:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a764:	f300 8263 	bgt.w	3418ac2e <_dtoa_r+0x84e>
3418a768:	eeb1 6b46 	vneg.f64	d6, d6
3418a76c:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a770:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a774:	d41f      	bmi.n	3418a7b6 <_dtoa_r+0x3d6>
3418a776:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
3418a778:	2a00      	cmp	r2, #0
3418a77a:	f2c0 8123 	blt.w	3418a9c4 <_dtoa_r+0x5e4>
3418a77e:	f1b8 0f0e 	cmp.w	r8, #14
3418a782:	f300 811f 	bgt.w	3418a9c4 <_dtoa_r+0x5e4>
3418a786:	4b8d      	ldr	r3, [pc, #564]	@ (3418a9bc <_dtoa_r+0x5dc>)
3418a788:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
3418a78c:	ed93 7b00 	vldr	d7, [r3]
3418a790:	9b07      	ldr	r3, [sp, #28]
3418a792:	2b00      	cmp	r3, #0
3418a794:	f280 80c5 	bge.w	3418a922 <_dtoa_r+0x542>
3418a798:	f1ba 0f00 	cmp.w	sl, #0
3418a79c:	f300 80c1 	bgt.w	3418a922 <_dtoa_r+0x542>
3418a7a0:	d109      	bne.n	3418a7b6 <_dtoa_r+0x3d6>
3418a7a2:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
3418a7a6:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a7aa:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a7ae:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a7b2:	f200 8239 	bhi.w	3418ac28 <_dtoa_r+0x848>
3418a7b6:	2600      	movs	r6, #0
3418a7b8:	4634      	mov	r4, r6
3418a7ba:	9b07      	ldr	r3, [sp, #28]
3418a7bc:	463d      	mov	r5, r7
3418a7be:	43db      	mvns	r3, r3
3418a7c0:	9303      	str	r3, [sp, #12]
3418a7c2:	46a0      	mov	r8, r4
3418a7c4:	2400      	movs	r4, #0
3418a7c6:	4631      	mov	r1, r6
3418a7c8:	4648      	mov	r0, r9
3418a7ca:	f000 fc91 	bl	3418b0f0 <_Bfree>
3418a7ce:	f1b8 0f00 	cmp.w	r8, #0
3418a7d2:	f000 80a0 	beq.w	3418a916 <_dtoa_r+0x536>
3418a7d6:	b12c      	cbz	r4, 3418a7e4 <_dtoa_r+0x404>
3418a7d8:	4544      	cmp	r4, r8
3418a7da:	d003      	beq.n	3418a7e4 <_dtoa_r+0x404>
3418a7dc:	4621      	mov	r1, r4
3418a7de:	4648      	mov	r0, r9
3418a7e0:	f000 fc86 	bl	3418b0f0 <_Bfree>
3418a7e4:	4641      	mov	r1, r8
3418a7e6:	4648      	mov	r0, r9
3418a7e8:	f000 fc82 	bl	3418b0f0 <_Bfree>
3418a7ec:	e093      	b.n	3418a916 <_dtoa_r+0x536>
3418a7ee:	eeb0 5b48 	vmov.f64	d5, d8
3418a7f2:	2202      	movs	r2, #2
3418a7f4:	e779      	b.n	3418a6ea <_dtoa_r+0x30a>
3418a7f6:	07ce      	lsls	r6, r1, #31
3418a7f8:	d504      	bpl.n	3418a804 <_dtoa_r+0x424>
3418a7fa:	3201      	adds	r2, #1
3418a7fc:	ed90 7b00 	vldr	d7, [r0]
3418a800:	ee26 6b07 	vmul.f64	d6, d6, d7
3418a804:	1049      	asrs	r1, r1, #1
3418a806:	3008      	adds	r0, #8
3418a808:	e770      	b.n	3418a6ec <_dtoa_r+0x30c>
3418a80a:	d020      	beq.n	3418a84e <_dtoa_r+0x46e>
3418a80c:	f1c8 0100 	rsb	r1, r8, #0
3418a810:	4a6a      	ldr	r2, [pc, #424]	@ (3418a9bc <_dtoa_r+0x5dc>)
3418a812:	2400      	movs	r4, #0
3418a814:	f001 000f 	and.w	r0, r1, #15
3418a818:	1109      	asrs	r1, r1, #4
3418a81a:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
3418a81e:	4868      	ldr	r0, [pc, #416]	@ (3418a9c0 <_dtoa_r+0x5e0>)
3418a820:	ed92 7b00 	vldr	d7, [r2]
3418a824:	2202      	movs	r2, #2
3418a826:	ee28 7b07 	vmul.f64	d7, d8, d7
3418a82a:	eeb0 6b47 	vmov.f64	d6, d7
3418a82e:	b919      	cbnz	r1, 3418a838 <_dtoa_r+0x458>
3418a830:	2c00      	cmp	r4, #0
3418a832:	fe07 7b06 	vseleq.f64	d7, d7, d6
3418a836:	e75e      	b.n	3418a6f6 <_dtoa_r+0x316>
3418a838:	07cd      	lsls	r5, r1, #31
3418a83a:	d505      	bpl.n	3418a848 <_dtoa_r+0x468>
3418a83c:	3201      	adds	r2, #1
3418a83e:	2401      	movs	r4, #1
3418a840:	ed90 5b00 	vldr	d5, [r0]
3418a844:	ee26 6b05 	vmul.f64	d6, d6, d5
3418a848:	1049      	asrs	r1, r1, #1
3418a84a:	3008      	adds	r0, #8
3418a84c:	e7ef      	b.n	3418a82e <_dtoa_r+0x44e>
3418a84e:	eeb0 7b48 	vmov.f64	d7, d8
3418a852:	2202      	movs	r2, #2
3418a854:	e74f      	b.n	3418a6f6 <_dtoa_r+0x316>
3418a856:	4656      	mov	r6, sl
3418a858:	f8cd 800c 	str.w	r8, [sp, #12]
3418a85c:	e767      	b.n	3418a72e <_dtoa_r+0x34e>
3418a85e:	4a57      	ldr	r2, [pc, #348]	@ (3418a9bc <_dtoa_r+0x5dc>)
3418a860:	19b9      	adds	r1, r7, r6
3418a862:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
3418a866:	ed12 4b02 	vldr	d4, [r2, #-8]
3418a86a:	9a06      	ldr	r2, [sp, #24]
3418a86c:	b34a      	cbz	r2, 3418a8c2 <_dtoa_r+0x4e2>
3418a86e:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
3418a872:	463d      	mov	r5, r7
3418a874:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
3418a878:	ee83 5b04 	vdiv.f64	d5, d3, d4
3418a87c:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a880:	ee35 6b46 	vsub.f64	d6, d5, d6
3418a884:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a888:	eeb8 5be4 	vcvt.f64.s32	d5, s9
3418a88c:	ee14 2a90 	vmov	r2, s9
3418a890:	3230      	adds	r2, #48	@ 0x30
3418a892:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a896:	f805 2b01 	strb.w	r2, [r5], #1
3418a89a:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a89e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a8a2:	d438      	bmi.n	3418a916 <_dtoa_r+0x536>
3418a8a4:	ee32 5b47 	vsub.f64	d5, d2, d7
3418a8a8:	eeb4 5bc6 	vcmpe.f64	d5, d6
3418a8ac:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a8b0:	d46c      	bmi.n	3418a98c <_dtoa_r+0x5ac>
3418a8b2:	428d      	cmp	r5, r1
3418a8b4:	f43f af5f 	beq.w	3418a776 <_dtoa_r+0x396>
3418a8b8:	ee26 6b03 	vmul.f64	d6, d6, d3
3418a8bc:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a8c0:	e7e0      	b.n	3418a884 <_dtoa_r+0x4a4>
3418a8c2:	ee24 5b06 	vmul.f64	d5, d4, d6
3418a8c6:	4638      	mov	r0, r7
3418a8c8:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a8cc:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a8d0:	ee14 2a90 	vmov	r2, s9
3418a8d4:	eeb8 6be4 	vcvt.f64.s32	d6, s9
3418a8d8:	3230      	adds	r2, #48	@ 0x30
3418a8da:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a8de:	f800 2b01 	strb.w	r2, [r0], #1
3418a8e2:	4288      	cmp	r0, r1
3418a8e4:	d11a      	bne.n	3418a91c <_dtoa_r+0x53c>
3418a8e6:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
3418a8ea:	19bd      	adds	r5, r7, r6
3418a8ec:	ee35 4b06 	vadd.f64	d4, d5, d6
3418a8f0:	eeb4 7bc4 	vcmpe.f64	d7, d4
3418a8f4:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a8f8:	dc48      	bgt.n	3418a98c <_dtoa_r+0x5ac>
3418a8fa:	ee36 6b45 	vsub.f64	d6, d6, d5
3418a8fe:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a902:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a906:	f57f af36 	bpl.w	3418a776 <_dtoa_r+0x396>
3418a90a:	462b      	mov	r3, r5
3418a90c:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
3418a910:	2a30      	cmp	r2, #48	@ 0x30
3418a912:	d0fa      	beq.n	3418a90a <_dtoa_r+0x52a>
3418a914:	461d      	mov	r5, r3
3418a916:	f8dd 800c 	ldr.w	r8, [sp, #12]
3418a91a:	e025      	b.n	3418a968 <_dtoa_r+0x588>
3418a91c:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a920:	e7d4      	b.n	3418a8cc <_dtoa_r+0x4ec>
3418a922:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418a926:	463d      	mov	r5, r7
3418a928:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418a92c:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418a930:	ee16 3a10 	vmov	r3, s12
3418a934:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418a938:	3330      	adds	r3, #48	@ 0x30
3418a93a:	eea4 8b47 	vfms.f64	d8, d4, d7
3418a93e:	f805 3b01 	strb.w	r3, [r5], #1
3418a942:	1beb      	subs	r3, r5, r7
3418a944:	459a      	cmp	sl, r3
3418a946:	d130      	bne.n	3418a9aa <_dtoa_r+0x5ca>
3418a948:	ee38 8b08 	vadd.f64	d8, d8, d8
3418a94c:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a950:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a954:	dc18      	bgt.n	3418a988 <_dtoa_r+0x5a8>
3418a956:	eeb4 8b47 	vcmp.f64	d8, d7
3418a95a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a95e:	d103      	bne.n	3418a968 <_dtoa_r+0x588>
3418a960:	ee16 3a10 	vmov	r3, s12
3418a964:	07db      	lsls	r3, r3, #31
3418a966:	d40f      	bmi.n	3418a988 <_dtoa_r+0x5a8>
3418a968:	9901      	ldr	r1, [sp, #4]
3418a96a:	4648      	mov	r0, r9
3418a96c:	f000 fbc0 	bl	3418b0f0 <_Bfree>
3418a970:	2300      	movs	r3, #0
3418a972:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a974:	702b      	strb	r3, [r5, #0]
3418a976:	f108 0301 	add.w	r3, r8, #1
3418a97a:	6013      	str	r3, [r2, #0]
3418a97c:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a97e:	2b00      	cmp	r3, #0
3418a980:	f000 824e 	beq.w	3418ae20 <_dtoa_r+0xa40>
3418a984:	601d      	str	r5, [r3, #0]
3418a986:	e24b      	b.n	3418ae20 <_dtoa_r+0xa40>
3418a988:	f8cd 800c 	str.w	r8, [sp, #12]
3418a98c:	462b      	mov	r3, r5
3418a98e:	461d      	mov	r5, r3
3418a990:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418a994:	2a39      	cmp	r2, #57	@ 0x39
3418a996:	d105      	bne.n	3418a9a4 <_dtoa_r+0x5c4>
3418a998:	429f      	cmp	r7, r3
3418a99a:	d1f8      	bne.n	3418a98e <_dtoa_r+0x5ae>
3418a99c:	9a03      	ldr	r2, [sp, #12]
3418a99e:	3201      	adds	r2, #1
3418a9a0:	9203      	str	r2, [sp, #12]
3418a9a2:	2230      	movs	r2, #48	@ 0x30
3418a9a4:	3201      	adds	r2, #1
3418a9a6:	701a      	strb	r2, [r3, #0]
3418a9a8:	e7b5      	b.n	3418a916 <_dtoa_r+0x536>
3418a9aa:	ee28 8b05 	vmul.f64	d8, d8, d5
3418a9ae:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a9b2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a9b6:	d1b7      	bne.n	3418a928 <_dtoa_r+0x548>
3418a9b8:	e7d6      	b.n	3418a968 <_dtoa_r+0x588>
3418a9ba:	bf00      	nop
3418a9bc:	3418c178 	.word	0x3418c178
3418a9c0:	3418c150 	.word	0x3418c150
3418a9c4:	9906      	ldr	r1, [sp, #24]
3418a9c6:	2900      	cmp	r1, #0
3418a9c8:	f000 80ea 	beq.w	3418aba0 <_dtoa_r+0x7c0>
3418a9cc:	9905      	ldr	r1, [sp, #20]
3418a9ce:	2901      	cmp	r1, #1
3418a9d0:	f300 80cc 	bgt.w	3418ab6c <_dtoa_r+0x78c>
3418a9d4:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418a9d6:	2900      	cmp	r1, #0
3418a9d8:	f000 80c4 	beq.w	3418ab64 <_dtoa_r+0x784>
3418a9dc:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418a9e0:	461e      	mov	r6, r3
3418a9e2:	9d02      	ldr	r5, [sp, #8]
3418a9e4:	9303      	str	r3, [sp, #12]
3418a9e6:	2101      	movs	r1, #1
3418a9e8:	9b02      	ldr	r3, [sp, #8]
3418a9ea:	4648      	mov	r0, r9
3418a9ec:	4413      	add	r3, r2
3418a9ee:	9302      	str	r3, [sp, #8]
3418a9f0:	9b04      	ldr	r3, [sp, #16]
3418a9f2:	4413      	add	r3, r2
3418a9f4:	9304      	str	r3, [sp, #16]
3418a9f6:	f000 fc31 	bl	3418b25c <__i2b>
3418a9fa:	9b03      	ldr	r3, [sp, #12]
3418a9fc:	4604      	mov	r4, r0
3418a9fe:	b165      	cbz	r5, 3418aa1a <_dtoa_r+0x63a>
3418aa00:	9a04      	ldr	r2, [sp, #16]
3418aa02:	2a00      	cmp	r2, #0
3418aa04:	dd09      	ble.n	3418aa1a <_dtoa_r+0x63a>
3418aa06:	42aa      	cmp	r2, r5
3418aa08:	9902      	ldr	r1, [sp, #8]
3418aa0a:	bfa8      	it	ge
3418aa0c:	462a      	movge	r2, r5
3418aa0e:	1a89      	subs	r1, r1, r2
3418aa10:	1aad      	subs	r5, r5, r2
3418aa12:	9102      	str	r1, [sp, #8]
3418aa14:	9904      	ldr	r1, [sp, #16]
3418aa16:	1a8a      	subs	r2, r1, r2
3418aa18:	9204      	str	r2, [sp, #16]
3418aa1a:	b30b      	cbz	r3, 3418aa60 <_dtoa_r+0x680>
3418aa1c:	9a06      	ldr	r2, [sp, #24]
3418aa1e:	2a00      	cmp	r2, #0
3418aa20:	f000 80c5 	beq.w	3418abae <_dtoa_r+0x7ce>
3418aa24:	2e00      	cmp	r6, #0
3418aa26:	f000 80bf 	beq.w	3418aba8 <_dtoa_r+0x7c8>
3418aa2a:	4621      	mov	r1, r4
3418aa2c:	4632      	mov	r2, r6
3418aa2e:	4648      	mov	r0, r9
3418aa30:	930b      	str	r3, [sp, #44]	@ 0x2c
3418aa32:	f000 fcd3 	bl	3418b3dc <__pow5mult>
3418aa36:	9a01      	ldr	r2, [sp, #4]
3418aa38:	4601      	mov	r1, r0
3418aa3a:	4604      	mov	r4, r0
3418aa3c:	4648      	mov	r0, r9
3418aa3e:	f000 fc23 	bl	3418b288 <__multiply>
3418aa42:	9901      	ldr	r1, [sp, #4]
3418aa44:	9003      	str	r0, [sp, #12]
3418aa46:	4648      	mov	r0, r9
3418aa48:	f000 fb52 	bl	3418b0f0 <_Bfree>
3418aa4c:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418aa4e:	1b9b      	subs	r3, r3, r6
3418aa50:	f000 80b0 	beq.w	3418abb4 <_dtoa_r+0x7d4>
3418aa54:	461a      	mov	r2, r3
3418aa56:	9903      	ldr	r1, [sp, #12]
3418aa58:	4648      	mov	r0, r9
3418aa5a:	f000 fcbf 	bl	3418b3dc <__pow5mult>
3418aa5e:	9001      	str	r0, [sp, #4]
3418aa60:	2101      	movs	r1, #1
3418aa62:	4648      	mov	r0, r9
3418aa64:	f000 fbfa 	bl	3418b25c <__i2b>
3418aa68:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418aa6a:	4606      	mov	r6, r0
3418aa6c:	2b00      	cmp	r3, #0
3418aa6e:	f000 81dd 	beq.w	3418ae2c <_dtoa_r+0xa4c>
3418aa72:	461a      	mov	r2, r3
3418aa74:	4601      	mov	r1, r0
3418aa76:	4648      	mov	r0, r9
3418aa78:	f000 fcb0 	bl	3418b3dc <__pow5mult>
3418aa7c:	9b05      	ldr	r3, [sp, #20]
3418aa7e:	4606      	mov	r6, r0
3418aa80:	2b01      	cmp	r3, #1
3418aa82:	f300 80a0 	bgt.w	3418abc6 <_dtoa_r+0x7e6>
3418aa86:	9b08      	ldr	r3, [sp, #32]
3418aa88:	2b00      	cmp	r3, #0
3418aa8a:	f040 8096 	bne.w	3418abba <_dtoa_r+0x7da>
3418aa8e:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418aa90:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418aa94:	2a00      	cmp	r2, #0
3418aa96:	f040 8092 	bne.w	3418abbe <_dtoa_r+0x7de>
3418aa9a:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418aa9e:	0d12      	lsrs	r2, r2, #20
3418aaa0:	0512      	lsls	r2, r2, #20
3418aaa2:	2a00      	cmp	r2, #0
3418aaa4:	f000 808d 	beq.w	3418abc2 <_dtoa_r+0x7e2>
3418aaa8:	9b02      	ldr	r3, [sp, #8]
3418aaaa:	3301      	adds	r3, #1
3418aaac:	9302      	str	r3, [sp, #8]
3418aaae:	9b04      	ldr	r3, [sp, #16]
3418aab0:	3301      	adds	r3, #1
3418aab2:	9304      	str	r3, [sp, #16]
3418aab4:	2301      	movs	r3, #1
3418aab6:	930b      	str	r3, [sp, #44]	@ 0x2c
3418aab8:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418aaba:	2b00      	cmp	r3, #0
3418aabc:	f000 81bc 	beq.w	3418ae38 <_dtoa_r+0xa58>
3418aac0:	6932      	ldr	r2, [r6, #16]
3418aac2:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418aac6:	6910      	ldr	r0, [r2, #16]
3418aac8:	f000 fb7c 	bl	3418b1c4 <__hi0bits>
3418aacc:	f1c0 0020 	rsb	r0, r0, #32
3418aad0:	9b04      	ldr	r3, [sp, #16]
3418aad2:	4418      	add	r0, r3
3418aad4:	f010 001f 	ands.w	r0, r0, #31
3418aad8:	f000 8081 	beq.w	3418abde <_dtoa_r+0x7fe>
3418aadc:	f1c0 0220 	rsb	r2, r0, #32
3418aae0:	2a04      	cmp	r2, #4
3418aae2:	dd73      	ble.n	3418abcc <_dtoa_r+0x7ec>
3418aae4:	f1c0 001c 	rsb	r0, r0, #28
3418aae8:	9b02      	ldr	r3, [sp, #8]
3418aaea:	4403      	add	r3, r0
3418aaec:	4405      	add	r5, r0
3418aaee:	9302      	str	r3, [sp, #8]
3418aaf0:	9b04      	ldr	r3, [sp, #16]
3418aaf2:	4403      	add	r3, r0
3418aaf4:	9304      	str	r3, [sp, #16]
3418aaf6:	9b02      	ldr	r3, [sp, #8]
3418aaf8:	2b00      	cmp	r3, #0
3418aafa:	dd05      	ble.n	3418ab08 <_dtoa_r+0x728>
3418aafc:	461a      	mov	r2, r3
3418aafe:	9901      	ldr	r1, [sp, #4]
3418ab00:	4648      	mov	r0, r9
3418ab02:	f000 fcc7 	bl	3418b494 <__lshift>
3418ab06:	9001      	str	r0, [sp, #4]
3418ab08:	9b04      	ldr	r3, [sp, #16]
3418ab0a:	2b00      	cmp	r3, #0
3418ab0c:	dd05      	ble.n	3418ab1a <_dtoa_r+0x73a>
3418ab0e:	4631      	mov	r1, r6
3418ab10:	461a      	mov	r2, r3
3418ab12:	4648      	mov	r0, r9
3418ab14:	f000 fcbe 	bl	3418b494 <__lshift>
3418ab18:	4606      	mov	r6, r0
3418ab1a:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418ab1c:	2b00      	cmp	r3, #0
3418ab1e:	d060      	beq.n	3418abe2 <_dtoa_r+0x802>
3418ab20:	4631      	mov	r1, r6
3418ab22:	9801      	ldr	r0, [sp, #4]
3418ab24:	f000 fd22 	bl	3418b56c <__mcmp>
3418ab28:	2800      	cmp	r0, #0
3418ab2a:	da5a      	bge.n	3418abe2 <_dtoa_r+0x802>
3418ab2c:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418ab30:	220a      	movs	r2, #10
3418ab32:	9901      	ldr	r1, [sp, #4]
3418ab34:	4648      	mov	r0, r9
3418ab36:	9303      	str	r3, [sp, #12]
3418ab38:	2300      	movs	r3, #0
3418ab3a:	f000 fafb 	bl	3418b134 <__multadd>
3418ab3e:	9b06      	ldr	r3, [sp, #24]
3418ab40:	9001      	str	r0, [sp, #4]
3418ab42:	2b00      	cmp	r3, #0
3418ab44:	f000 817a 	beq.w	3418ae3c <_dtoa_r+0xa5c>
3418ab48:	4621      	mov	r1, r4
3418ab4a:	2300      	movs	r3, #0
3418ab4c:	220a      	movs	r2, #10
3418ab4e:	4648      	mov	r0, r9
3418ab50:	f000 faf0 	bl	3418b134 <__multadd>
3418ab54:	f1bb 0f00 	cmp.w	fp, #0
3418ab58:	4604      	mov	r4, r0
3418ab5a:	dc6e      	bgt.n	3418ac3a <_dtoa_r+0x85a>
3418ab5c:	9b05      	ldr	r3, [sp, #20]
3418ab5e:	2b02      	cmp	r3, #2
3418ab60:	dc48      	bgt.n	3418abf4 <_dtoa_r+0x814>
3418ab62:	e06a      	b.n	3418ac3a <_dtoa_r+0x85a>
3418ab64:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418ab66:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418ab6a:	e739      	b.n	3418a9e0 <_dtoa_r+0x600>
3418ab6c:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418ab70:	42b3      	cmp	r3, r6
3418ab72:	db07      	blt.n	3418ab84 <_dtoa_r+0x7a4>
3418ab74:	f1ba 0f00 	cmp.w	sl, #0
3418ab78:	eba3 0606 	sub.w	r6, r3, r6
3418ab7c:	db0b      	blt.n	3418ab96 <_dtoa_r+0x7b6>
3418ab7e:	9d02      	ldr	r5, [sp, #8]
3418ab80:	4652      	mov	r2, sl
3418ab82:	e72f      	b.n	3418a9e4 <_dtoa_r+0x604>
3418ab84:	1af2      	subs	r2, r6, r3
3418ab86:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418ab88:	9d02      	ldr	r5, [sp, #8]
3418ab8a:	4413      	add	r3, r2
3418ab8c:	4652      	mov	r2, sl
3418ab8e:	930a      	str	r3, [sp, #40]	@ 0x28
3418ab90:	4633      	mov	r3, r6
3418ab92:	2600      	movs	r6, #0
3418ab94:	e726      	b.n	3418a9e4 <_dtoa_r+0x604>
3418ab96:	9a02      	ldr	r2, [sp, #8]
3418ab98:	eba2 050a 	sub.w	r5, r2, sl
3418ab9c:	2200      	movs	r2, #0
3418ab9e:	e721      	b.n	3418a9e4 <_dtoa_r+0x604>
3418aba0:	461e      	mov	r6, r3
3418aba2:	9d02      	ldr	r5, [sp, #8]
3418aba4:	9c06      	ldr	r4, [sp, #24]
3418aba6:	e72a      	b.n	3418a9fe <_dtoa_r+0x61e>
3418aba8:	9a01      	ldr	r2, [sp, #4]
3418abaa:	9203      	str	r2, [sp, #12]
3418abac:	e752      	b.n	3418aa54 <_dtoa_r+0x674>
3418abae:	461a      	mov	r2, r3
3418abb0:	9901      	ldr	r1, [sp, #4]
3418abb2:	e751      	b.n	3418aa58 <_dtoa_r+0x678>
3418abb4:	9b03      	ldr	r3, [sp, #12]
3418abb6:	9301      	str	r3, [sp, #4]
3418abb8:	e752      	b.n	3418aa60 <_dtoa_r+0x680>
3418abba:	2300      	movs	r3, #0
3418abbc:	e77b      	b.n	3418aab6 <_dtoa_r+0x6d6>
3418abbe:	9b08      	ldr	r3, [sp, #32]
3418abc0:	e779      	b.n	3418aab6 <_dtoa_r+0x6d6>
3418abc2:	920b      	str	r2, [sp, #44]	@ 0x2c
3418abc4:	e778      	b.n	3418aab8 <_dtoa_r+0x6d8>
3418abc6:	2300      	movs	r3, #0
3418abc8:	930b      	str	r3, [sp, #44]	@ 0x2c
3418abca:	e779      	b.n	3418aac0 <_dtoa_r+0x6e0>
3418abcc:	d093      	beq.n	3418aaf6 <_dtoa_r+0x716>
3418abce:	321c      	adds	r2, #28
3418abd0:	9b02      	ldr	r3, [sp, #8]
3418abd2:	4413      	add	r3, r2
3418abd4:	4415      	add	r5, r2
3418abd6:	9302      	str	r3, [sp, #8]
3418abd8:	9b04      	ldr	r3, [sp, #16]
3418abda:	4413      	add	r3, r2
3418abdc:	e78a      	b.n	3418aaf4 <_dtoa_r+0x714>
3418abde:	4602      	mov	r2, r0
3418abe0:	e7f5      	b.n	3418abce <_dtoa_r+0x7ee>
3418abe2:	f1ba 0f00 	cmp.w	sl, #0
3418abe6:	46d3      	mov	fp, sl
3418abe8:	f8cd 800c 	str.w	r8, [sp, #12]
3418abec:	dc21      	bgt.n	3418ac32 <_dtoa_r+0x852>
3418abee:	9b05      	ldr	r3, [sp, #20]
3418abf0:	2b02      	cmp	r3, #2
3418abf2:	dd1e      	ble.n	3418ac32 <_dtoa_r+0x852>
3418abf4:	f1bb 0f00 	cmp.w	fp, #0
3418abf8:	f47f addf 	bne.w	3418a7ba <_dtoa_r+0x3da>
3418abfc:	4631      	mov	r1, r6
3418abfe:	465b      	mov	r3, fp
3418ac00:	2205      	movs	r2, #5
3418ac02:	4648      	mov	r0, r9
3418ac04:	f000 fa96 	bl	3418b134 <__multadd>
3418ac08:	4601      	mov	r1, r0
3418ac0a:	4606      	mov	r6, r0
3418ac0c:	9801      	ldr	r0, [sp, #4]
3418ac0e:	f000 fcad 	bl	3418b56c <__mcmp>
3418ac12:	2800      	cmp	r0, #0
3418ac14:	f77f add1 	ble.w	3418a7ba <_dtoa_r+0x3da>
3418ac18:	2331      	movs	r3, #49	@ 0x31
3418ac1a:	463d      	mov	r5, r7
3418ac1c:	f805 3b01 	strb.w	r3, [r5], #1
3418ac20:	9b03      	ldr	r3, [sp, #12]
3418ac22:	3301      	adds	r3, #1
3418ac24:	9303      	str	r3, [sp, #12]
3418ac26:	e5cc      	b.n	3418a7c2 <_dtoa_r+0x3e2>
3418ac28:	4656      	mov	r6, sl
3418ac2a:	f8cd 800c 	str.w	r8, [sp, #12]
3418ac2e:	4634      	mov	r4, r6
3418ac30:	e7f2      	b.n	3418ac18 <_dtoa_r+0x838>
3418ac32:	9b06      	ldr	r3, [sp, #24]
3418ac34:	2b00      	cmp	r3, #0
3418ac36:	f000 8105 	beq.w	3418ae44 <_dtoa_r+0xa64>
3418ac3a:	2d00      	cmp	r5, #0
3418ac3c:	dd05      	ble.n	3418ac4a <_dtoa_r+0x86a>
3418ac3e:	4621      	mov	r1, r4
3418ac40:	462a      	mov	r2, r5
3418ac42:	4648      	mov	r0, r9
3418ac44:	f000 fc26 	bl	3418b494 <__lshift>
3418ac48:	4604      	mov	r4, r0
3418ac4a:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418ac4c:	2b00      	cmp	r3, #0
3418ac4e:	d057      	beq.n	3418ad00 <_dtoa_r+0x920>
3418ac50:	6861      	ldr	r1, [r4, #4]
3418ac52:	4648      	mov	r0, r9
3418ac54:	f000 fa0e 	bl	3418b074 <_Balloc>
3418ac58:	4605      	mov	r5, r0
3418ac5a:	b928      	cbnz	r0, 3418ac68 <_dtoa_r+0x888>
3418ac5c:	4b83      	ldr	r3, [pc, #524]	@ (3418ae6c <_dtoa_r+0xa8c>)
3418ac5e:	4602      	mov	r2, r0
3418ac60:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418ac64:	f7ff bbd5 	b.w	3418a412 <_dtoa_r+0x32>
3418ac68:	6922      	ldr	r2, [r4, #16]
3418ac6a:	f104 010c 	add.w	r1, r4, #12
3418ac6e:	300c      	adds	r0, #12
3418ac70:	3202      	adds	r2, #2
3418ac72:	0092      	lsls	r2, r2, #2
3418ac74:	f7ff fb19 	bl	3418a2aa <memcpy>
3418ac78:	2201      	movs	r2, #1
3418ac7a:	4629      	mov	r1, r5
3418ac7c:	4648      	mov	r0, r9
3418ac7e:	f000 fc09 	bl	3418b494 <__lshift>
3418ac82:	4680      	mov	r8, r0
3418ac84:	1c7b      	adds	r3, r7, #1
3418ac86:	9302      	str	r3, [sp, #8]
3418ac88:	eb07 030b 	add.w	r3, r7, fp
3418ac8c:	930a      	str	r3, [sp, #40]	@ 0x28
3418ac8e:	9b08      	ldr	r3, [sp, #32]
3418ac90:	f003 0301 	and.w	r3, r3, #1
3418ac94:	9307      	str	r3, [sp, #28]
3418ac96:	9b02      	ldr	r3, [sp, #8]
3418ac98:	4631      	mov	r1, r6
3418ac9a:	9801      	ldr	r0, [sp, #4]
3418ac9c:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418aca0:	f7ff fb10 	bl	3418a2c4 <quorem>
3418aca4:	4621      	mov	r1, r4
3418aca6:	9004      	str	r0, [sp, #16]
3418aca8:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418acac:	9801      	ldr	r0, [sp, #4]
3418acae:	f000 fc5d 	bl	3418b56c <__mcmp>
3418acb2:	4642      	mov	r2, r8
3418acb4:	9006      	str	r0, [sp, #24]
3418acb6:	4631      	mov	r1, r6
3418acb8:	4648      	mov	r0, r9
3418acba:	f000 fc73 	bl	3418b5a4 <__mdiff>
3418acbe:	68c2      	ldr	r2, [r0, #12]
3418acc0:	4605      	mov	r5, r0
3418acc2:	b9fa      	cbnz	r2, 3418ad04 <_dtoa_r+0x924>
3418acc4:	4601      	mov	r1, r0
3418acc6:	9801      	ldr	r0, [sp, #4]
3418acc8:	f000 fc50 	bl	3418b56c <__mcmp>
3418accc:	4602      	mov	r2, r0
3418acce:	4629      	mov	r1, r5
3418acd0:	4648      	mov	r0, r9
3418acd2:	9208      	str	r2, [sp, #32]
3418acd4:	f000 fa0c 	bl	3418b0f0 <_Bfree>
3418acd8:	9b05      	ldr	r3, [sp, #20]
3418acda:	9a08      	ldr	r2, [sp, #32]
3418acdc:	9d02      	ldr	r5, [sp, #8]
3418acde:	ea42 0103 	orr.w	r1, r2, r3
3418ace2:	9b07      	ldr	r3, [sp, #28]
3418ace4:	4319      	orrs	r1, r3
3418ace6:	d10f      	bne.n	3418ad08 <_dtoa_r+0x928>
3418ace8:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418acec:	d028      	beq.n	3418ad40 <_dtoa_r+0x960>
3418acee:	9b06      	ldr	r3, [sp, #24]
3418acf0:	2b00      	cmp	r3, #0
3418acf2:	dd02      	ble.n	3418acfa <_dtoa_r+0x91a>
3418acf4:	9b04      	ldr	r3, [sp, #16]
3418acf6:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418acfa:	f88b a000 	strb.w	sl, [fp]
3418acfe:	e562      	b.n	3418a7c6 <_dtoa_r+0x3e6>
3418ad00:	46a0      	mov	r8, r4
3418ad02:	e7bf      	b.n	3418ac84 <_dtoa_r+0x8a4>
3418ad04:	2201      	movs	r2, #1
3418ad06:	e7e2      	b.n	3418acce <_dtoa_r+0x8ee>
3418ad08:	9b06      	ldr	r3, [sp, #24]
3418ad0a:	2b00      	cmp	r3, #0
3418ad0c:	db04      	blt.n	3418ad18 <_dtoa_r+0x938>
3418ad0e:	9905      	ldr	r1, [sp, #20]
3418ad10:	430b      	orrs	r3, r1
3418ad12:	9907      	ldr	r1, [sp, #28]
3418ad14:	430b      	orrs	r3, r1
3418ad16:	d120      	bne.n	3418ad5a <_dtoa_r+0x97a>
3418ad18:	2a00      	cmp	r2, #0
3418ad1a:	ddee      	ble.n	3418acfa <_dtoa_r+0x91a>
3418ad1c:	2201      	movs	r2, #1
3418ad1e:	9901      	ldr	r1, [sp, #4]
3418ad20:	4648      	mov	r0, r9
3418ad22:	f000 fbb7 	bl	3418b494 <__lshift>
3418ad26:	4631      	mov	r1, r6
3418ad28:	9001      	str	r0, [sp, #4]
3418ad2a:	f000 fc1f 	bl	3418b56c <__mcmp>
3418ad2e:	2800      	cmp	r0, #0
3418ad30:	dc03      	bgt.n	3418ad3a <_dtoa_r+0x95a>
3418ad32:	d1e2      	bne.n	3418acfa <_dtoa_r+0x91a>
3418ad34:	f01a 0f01 	tst.w	sl, #1
3418ad38:	d0df      	beq.n	3418acfa <_dtoa_r+0x91a>
3418ad3a:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418ad3e:	d1d9      	bne.n	3418acf4 <_dtoa_r+0x914>
3418ad40:	2339      	movs	r3, #57	@ 0x39
3418ad42:	f88b 3000 	strb.w	r3, [fp]
3418ad46:	462b      	mov	r3, r5
3418ad48:	461d      	mov	r5, r3
3418ad4a:	3b01      	subs	r3, #1
3418ad4c:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418ad50:	2a39      	cmp	r2, #57	@ 0x39
3418ad52:	d056      	beq.n	3418ae02 <_dtoa_r+0xa22>
3418ad54:	3201      	adds	r2, #1
3418ad56:	701a      	strb	r2, [r3, #0]
3418ad58:	e535      	b.n	3418a7c6 <_dtoa_r+0x3e6>
3418ad5a:	2a00      	cmp	r2, #0
3418ad5c:	dd07      	ble.n	3418ad6e <_dtoa_r+0x98e>
3418ad5e:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418ad62:	d0ed      	beq.n	3418ad40 <_dtoa_r+0x960>
3418ad64:	f10a 0301 	add.w	r3, sl, #1
3418ad68:	f88b 3000 	strb.w	r3, [fp]
3418ad6c:	e52b      	b.n	3418a7c6 <_dtoa_r+0x3e6>
3418ad6e:	9b02      	ldr	r3, [sp, #8]
3418ad70:	9a02      	ldr	r2, [sp, #8]
3418ad72:	f803 ac01 	strb.w	sl, [r3, #-1]
3418ad76:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418ad78:	4293      	cmp	r3, r2
3418ad7a:	d02c      	beq.n	3418add6 <_dtoa_r+0x9f6>
3418ad7c:	2300      	movs	r3, #0
3418ad7e:	220a      	movs	r2, #10
3418ad80:	9901      	ldr	r1, [sp, #4]
3418ad82:	4648      	mov	r0, r9
3418ad84:	f000 f9d6 	bl	3418b134 <__multadd>
3418ad88:	4544      	cmp	r4, r8
3418ad8a:	9001      	str	r0, [sp, #4]
3418ad8c:	f04f 0300 	mov.w	r3, #0
3418ad90:	f04f 020a 	mov.w	r2, #10
3418ad94:	4621      	mov	r1, r4
3418ad96:	4648      	mov	r0, r9
3418ad98:	d107      	bne.n	3418adaa <_dtoa_r+0x9ca>
3418ad9a:	f000 f9cb 	bl	3418b134 <__multadd>
3418ad9e:	4604      	mov	r4, r0
3418ada0:	4680      	mov	r8, r0
3418ada2:	9b02      	ldr	r3, [sp, #8]
3418ada4:	3301      	adds	r3, #1
3418ada6:	9302      	str	r3, [sp, #8]
3418ada8:	e775      	b.n	3418ac96 <_dtoa_r+0x8b6>
3418adaa:	f000 f9c3 	bl	3418b134 <__multadd>
3418adae:	4641      	mov	r1, r8
3418adb0:	4604      	mov	r4, r0
3418adb2:	2300      	movs	r3, #0
3418adb4:	220a      	movs	r2, #10
3418adb6:	4648      	mov	r0, r9
3418adb8:	f000 f9bc 	bl	3418b134 <__multadd>
3418adbc:	4680      	mov	r8, r0
3418adbe:	e7f0      	b.n	3418ada2 <_dtoa_r+0x9c2>
3418adc0:	f1bb 0f00 	cmp.w	fp, #0
3418adc4:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418adc8:	f107 0201 	add.w	r2, r7, #1
3418adcc:	46a0      	mov	r8, r4
3418adce:	bfd8      	it	le
3418add0:	2500      	movle	r5, #0
3418add2:	2400      	movs	r4, #0
3418add4:	4415      	add	r5, r2
3418add6:	2201      	movs	r2, #1
3418add8:	9901      	ldr	r1, [sp, #4]
3418adda:	4648      	mov	r0, r9
3418addc:	f000 fb5a 	bl	3418b494 <__lshift>
3418ade0:	4631      	mov	r1, r6
3418ade2:	9001      	str	r0, [sp, #4]
3418ade4:	f000 fbc2 	bl	3418b56c <__mcmp>
3418ade8:	2800      	cmp	r0, #0
3418adea:	dcac      	bgt.n	3418ad46 <_dtoa_r+0x966>
3418adec:	d102      	bne.n	3418adf4 <_dtoa_r+0xa14>
3418adee:	f01a 0f01 	tst.w	sl, #1
3418adf2:	d1a8      	bne.n	3418ad46 <_dtoa_r+0x966>
3418adf4:	462b      	mov	r3, r5
3418adf6:	461d      	mov	r5, r3
3418adf8:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418adfc:	2a30      	cmp	r2, #48	@ 0x30
3418adfe:	d0fa      	beq.n	3418adf6 <_dtoa_r+0xa16>
3418ae00:	e4e1      	b.n	3418a7c6 <_dtoa_r+0x3e6>
3418ae02:	429f      	cmp	r7, r3
3418ae04:	d1a0      	bne.n	3418ad48 <_dtoa_r+0x968>
3418ae06:	9b03      	ldr	r3, [sp, #12]
3418ae08:	3301      	adds	r3, #1
3418ae0a:	9303      	str	r3, [sp, #12]
3418ae0c:	2331      	movs	r3, #49	@ 0x31
3418ae0e:	703b      	strb	r3, [r7, #0]
3418ae10:	e4d9      	b.n	3418a7c6 <_dtoa_r+0x3e6>
3418ae12:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418ae14:	4f16      	ldr	r7, [pc, #88]	@ (3418ae70 <_dtoa_r+0xa90>)
3418ae16:	b11b      	cbz	r3, 3418ae20 <_dtoa_r+0xa40>
3418ae18:	f107 0308 	add.w	r3, r7, #8
3418ae1c:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418ae1e:	6013      	str	r3, [r2, #0]
3418ae20:	4638      	mov	r0, r7
3418ae22:	b011      	add	sp, #68	@ 0x44
3418ae24:	ecbd 8b02 	vpop	{d8}
3418ae28:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418ae2c:	9b05      	ldr	r3, [sp, #20]
3418ae2e:	2b01      	cmp	r3, #1
3418ae30:	f77f ae29 	ble.w	3418aa86 <_dtoa_r+0x6a6>
3418ae34:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418ae36:	930b      	str	r3, [sp, #44]	@ 0x2c
3418ae38:	2001      	movs	r0, #1
3418ae3a:	e649      	b.n	3418aad0 <_dtoa_r+0x6f0>
3418ae3c:	f1bb 0f00 	cmp.w	fp, #0
3418ae40:	f77f aed5 	ble.w	3418abee <_dtoa_r+0x80e>
3418ae44:	463d      	mov	r5, r7
3418ae46:	4631      	mov	r1, r6
3418ae48:	9801      	ldr	r0, [sp, #4]
3418ae4a:	f7ff fa3b 	bl	3418a2c4 <quorem>
3418ae4e:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418ae52:	f805 ab01 	strb.w	sl, [r5], #1
3418ae56:	1bea      	subs	r2, r5, r7
3418ae58:	4593      	cmp	fp, r2
3418ae5a:	ddb1      	ble.n	3418adc0 <_dtoa_r+0x9e0>
3418ae5c:	2300      	movs	r3, #0
3418ae5e:	220a      	movs	r2, #10
3418ae60:	9901      	ldr	r1, [sp, #4]
3418ae62:	4648      	mov	r0, r9
3418ae64:	f000 f966 	bl	3418b134 <__multadd>
3418ae68:	9001      	str	r0, [sp, #4]
3418ae6a:	e7ec      	b.n	3418ae46 <_dtoa_r+0xa66>
3418ae6c:	3418c082 	.word	0x3418c082
3418ae70:	3418c006 	.word	0x3418c006

3418ae74 <_free_r>:
3418ae74:	b538      	push	{r3, r4, r5, lr}
3418ae76:	4605      	mov	r5, r0
3418ae78:	2900      	cmp	r1, #0
3418ae7a:	d041      	beq.n	3418af00 <_free_r+0x8c>
3418ae7c:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418ae80:	1f0c      	subs	r4, r1, #4
3418ae82:	2b00      	cmp	r3, #0
3418ae84:	bfb8      	it	lt
3418ae86:	18e4      	addlt	r4, r4, r3
3418ae88:	f000 f8e8 	bl	3418b05c <__malloc_lock>
3418ae8c:	4a1d      	ldr	r2, [pc, #116]	@ (3418af04 <_free_r+0x90>)
3418ae8e:	6813      	ldr	r3, [r2, #0]
3418ae90:	b933      	cbnz	r3, 3418aea0 <_free_r+0x2c>
3418ae92:	6063      	str	r3, [r4, #4]
3418ae94:	6014      	str	r4, [r2, #0]
3418ae96:	4628      	mov	r0, r5
3418ae98:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418ae9c:	f000 b8e4 	b.w	3418b068 <__malloc_unlock>
3418aea0:	42a3      	cmp	r3, r4
3418aea2:	d908      	bls.n	3418aeb6 <_free_r+0x42>
3418aea4:	6820      	ldr	r0, [r4, #0]
3418aea6:	1821      	adds	r1, r4, r0
3418aea8:	428b      	cmp	r3, r1
3418aeaa:	bf01      	itttt	eq
3418aeac:	6819      	ldreq	r1, [r3, #0]
3418aeae:	685b      	ldreq	r3, [r3, #4]
3418aeb0:	1809      	addeq	r1, r1, r0
3418aeb2:	6021      	streq	r1, [r4, #0]
3418aeb4:	e7ed      	b.n	3418ae92 <_free_r+0x1e>
3418aeb6:	461a      	mov	r2, r3
3418aeb8:	685b      	ldr	r3, [r3, #4]
3418aeba:	b10b      	cbz	r3, 3418aec0 <_free_r+0x4c>
3418aebc:	42a3      	cmp	r3, r4
3418aebe:	d9fa      	bls.n	3418aeb6 <_free_r+0x42>
3418aec0:	6811      	ldr	r1, [r2, #0]
3418aec2:	1850      	adds	r0, r2, r1
3418aec4:	42a0      	cmp	r0, r4
3418aec6:	d10b      	bne.n	3418aee0 <_free_r+0x6c>
3418aec8:	6820      	ldr	r0, [r4, #0]
3418aeca:	4401      	add	r1, r0
3418aecc:	1850      	adds	r0, r2, r1
3418aece:	6011      	str	r1, [r2, #0]
3418aed0:	4283      	cmp	r3, r0
3418aed2:	d1e0      	bne.n	3418ae96 <_free_r+0x22>
3418aed4:	6818      	ldr	r0, [r3, #0]
3418aed6:	685b      	ldr	r3, [r3, #4]
3418aed8:	4408      	add	r0, r1
3418aeda:	6053      	str	r3, [r2, #4]
3418aedc:	6010      	str	r0, [r2, #0]
3418aede:	e7da      	b.n	3418ae96 <_free_r+0x22>
3418aee0:	d902      	bls.n	3418aee8 <_free_r+0x74>
3418aee2:	230c      	movs	r3, #12
3418aee4:	602b      	str	r3, [r5, #0]
3418aee6:	e7d6      	b.n	3418ae96 <_free_r+0x22>
3418aee8:	6820      	ldr	r0, [r4, #0]
3418aeea:	1821      	adds	r1, r4, r0
3418aeec:	428b      	cmp	r3, r1
3418aeee:	bf02      	ittt	eq
3418aef0:	6819      	ldreq	r1, [r3, #0]
3418aef2:	685b      	ldreq	r3, [r3, #4]
3418aef4:	1809      	addeq	r1, r1, r0
3418aef6:	6063      	str	r3, [r4, #4]
3418aef8:	bf08      	it	eq
3418aefa:	6021      	streq	r1, [r4, #0]
3418aefc:	6054      	str	r4, [r2, #4]
3418aefe:	e7ca      	b.n	3418ae96 <_free_r+0x22>
3418af00:	bd38      	pop	{r3, r4, r5, pc}
3418af02:	bf00      	nop
3418af04:	341c52a0 	.word	0x341c52a0

3418af08 <malloc>:
3418af08:	4b02      	ldr	r3, [pc, #8]	@ (3418af14 <malloc+0xc>)
3418af0a:	4601      	mov	r1, r0
3418af0c:	6818      	ldr	r0, [r3, #0]
3418af0e:	f000 b825 	b.w	3418af5c <_malloc_r>
3418af12:	bf00      	nop
3418af14:	341c0378 	.word	0x341c0378

3418af18 <sbrk_aligned>:
3418af18:	b570      	push	{r4, r5, r6, lr}
3418af1a:	4e0f      	ldr	r6, [pc, #60]	@ (3418af58 <sbrk_aligned+0x40>)
3418af1c:	460c      	mov	r4, r1
3418af1e:	4605      	mov	r5, r0
3418af20:	6831      	ldr	r1, [r6, #0]
3418af22:	b911      	cbnz	r1, 3418af2a <sbrk_aligned+0x12>
3418af24:	f000 fe98 	bl	3418bc58 <_sbrk_r>
3418af28:	6030      	str	r0, [r6, #0]
3418af2a:	4621      	mov	r1, r4
3418af2c:	4628      	mov	r0, r5
3418af2e:	f000 fe93 	bl	3418bc58 <_sbrk_r>
3418af32:	1c43      	adds	r3, r0, #1
3418af34:	d103      	bne.n	3418af3e <sbrk_aligned+0x26>
3418af36:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418af3a:	4620      	mov	r0, r4
3418af3c:	bd70      	pop	{r4, r5, r6, pc}
3418af3e:	1cc4      	adds	r4, r0, #3
3418af40:	f024 0403 	bic.w	r4, r4, #3
3418af44:	42a0      	cmp	r0, r4
3418af46:	d0f8      	beq.n	3418af3a <sbrk_aligned+0x22>
3418af48:	1a21      	subs	r1, r4, r0
3418af4a:	4628      	mov	r0, r5
3418af4c:	f000 fe84 	bl	3418bc58 <_sbrk_r>
3418af50:	3001      	adds	r0, #1
3418af52:	d1f2      	bne.n	3418af3a <sbrk_aligned+0x22>
3418af54:	e7ef      	b.n	3418af36 <sbrk_aligned+0x1e>
3418af56:	bf00      	nop
3418af58:	341c529c 	.word	0x341c529c

3418af5c <_malloc_r>:
3418af5c:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418af60:	1ccd      	adds	r5, r1, #3
3418af62:	4606      	mov	r6, r0
3418af64:	f025 0503 	bic.w	r5, r5, #3
3418af68:	3508      	adds	r5, #8
3418af6a:	2d0c      	cmp	r5, #12
3418af6c:	bf38      	it	cc
3418af6e:	250c      	movcc	r5, #12
3418af70:	2d00      	cmp	r5, #0
3418af72:	db01      	blt.n	3418af78 <_malloc_r+0x1c>
3418af74:	42a9      	cmp	r1, r5
3418af76:	d904      	bls.n	3418af82 <_malloc_r+0x26>
3418af78:	230c      	movs	r3, #12
3418af7a:	6033      	str	r3, [r6, #0]
3418af7c:	2000      	movs	r0, #0
3418af7e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418af82:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418b058 <_malloc_r+0xfc>
3418af86:	f000 f869 	bl	3418b05c <__malloc_lock>
3418af8a:	f8d8 3000 	ldr.w	r3, [r8]
3418af8e:	461c      	mov	r4, r3
3418af90:	bb44      	cbnz	r4, 3418afe4 <_malloc_r+0x88>
3418af92:	4629      	mov	r1, r5
3418af94:	4630      	mov	r0, r6
3418af96:	f7ff ffbf 	bl	3418af18 <sbrk_aligned>
3418af9a:	1c43      	adds	r3, r0, #1
3418af9c:	4604      	mov	r4, r0
3418af9e:	d158      	bne.n	3418b052 <_malloc_r+0xf6>
3418afa0:	f8d8 4000 	ldr.w	r4, [r8]
3418afa4:	4627      	mov	r7, r4
3418afa6:	2f00      	cmp	r7, #0
3418afa8:	d143      	bne.n	3418b032 <_malloc_r+0xd6>
3418afaa:	2c00      	cmp	r4, #0
3418afac:	d04b      	beq.n	3418b046 <_malloc_r+0xea>
3418afae:	6823      	ldr	r3, [r4, #0]
3418afb0:	4639      	mov	r1, r7
3418afb2:	4630      	mov	r0, r6
3418afb4:	eb04 0903 	add.w	r9, r4, r3
3418afb8:	f000 fe4e 	bl	3418bc58 <_sbrk_r>
3418afbc:	4581      	cmp	r9, r0
3418afbe:	d142      	bne.n	3418b046 <_malloc_r+0xea>
3418afc0:	6821      	ldr	r1, [r4, #0]
3418afc2:	4630      	mov	r0, r6
3418afc4:	1a6d      	subs	r5, r5, r1
3418afc6:	4629      	mov	r1, r5
3418afc8:	f7ff ffa6 	bl	3418af18 <sbrk_aligned>
3418afcc:	3001      	adds	r0, #1
3418afce:	d03a      	beq.n	3418b046 <_malloc_r+0xea>
3418afd0:	6823      	ldr	r3, [r4, #0]
3418afd2:	442b      	add	r3, r5
3418afd4:	6023      	str	r3, [r4, #0]
3418afd6:	f8d8 3000 	ldr.w	r3, [r8]
3418afda:	685a      	ldr	r2, [r3, #4]
3418afdc:	bb62      	cbnz	r2, 3418b038 <_malloc_r+0xdc>
3418afde:	f8c8 7000 	str.w	r7, [r8]
3418afe2:	e00f      	b.n	3418b004 <_malloc_r+0xa8>
3418afe4:	6822      	ldr	r2, [r4, #0]
3418afe6:	1b52      	subs	r2, r2, r5
3418afe8:	d420      	bmi.n	3418b02c <_malloc_r+0xd0>
3418afea:	2a0b      	cmp	r2, #11
3418afec:	d917      	bls.n	3418b01e <_malloc_r+0xc2>
3418afee:	1961      	adds	r1, r4, r5
3418aff0:	42a3      	cmp	r3, r4
3418aff2:	6025      	str	r5, [r4, #0]
3418aff4:	bf18      	it	ne
3418aff6:	6059      	strne	r1, [r3, #4]
3418aff8:	6863      	ldr	r3, [r4, #4]
3418affa:	bf08      	it	eq
3418affc:	f8c8 1000 	streq.w	r1, [r8]
3418b000:	5162      	str	r2, [r4, r5]
3418b002:	604b      	str	r3, [r1, #4]
3418b004:	4630      	mov	r0, r6
3418b006:	f000 f82f 	bl	3418b068 <__malloc_unlock>
3418b00a:	f104 000b 	add.w	r0, r4, #11
3418b00e:	1d23      	adds	r3, r4, #4
3418b010:	f020 0007 	bic.w	r0, r0, #7
3418b014:	1ac2      	subs	r2, r0, r3
3418b016:	bf1c      	itt	ne
3418b018:	1a1b      	subne	r3, r3, r0
3418b01a:	50a3      	strne	r3, [r4, r2]
3418b01c:	e7af      	b.n	3418af7e <_malloc_r+0x22>
3418b01e:	6862      	ldr	r2, [r4, #4]
3418b020:	42a3      	cmp	r3, r4
3418b022:	bf0c      	ite	eq
3418b024:	f8c8 2000 	streq.w	r2, [r8]
3418b028:	605a      	strne	r2, [r3, #4]
3418b02a:	e7eb      	b.n	3418b004 <_malloc_r+0xa8>
3418b02c:	4623      	mov	r3, r4
3418b02e:	6864      	ldr	r4, [r4, #4]
3418b030:	e7ae      	b.n	3418af90 <_malloc_r+0x34>
3418b032:	463c      	mov	r4, r7
3418b034:	687f      	ldr	r7, [r7, #4]
3418b036:	e7b6      	b.n	3418afa6 <_malloc_r+0x4a>
3418b038:	461a      	mov	r2, r3
3418b03a:	685b      	ldr	r3, [r3, #4]
3418b03c:	42a3      	cmp	r3, r4
3418b03e:	d1fb      	bne.n	3418b038 <_malloc_r+0xdc>
3418b040:	2300      	movs	r3, #0
3418b042:	6053      	str	r3, [r2, #4]
3418b044:	e7de      	b.n	3418b004 <_malloc_r+0xa8>
3418b046:	230c      	movs	r3, #12
3418b048:	4630      	mov	r0, r6
3418b04a:	6033      	str	r3, [r6, #0]
3418b04c:	f000 f80c 	bl	3418b068 <__malloc_unlock>
3418b050:	e794      	b.n	3418af7c <_malloc_r+0x20>
3418b052:	6005      	str	r5, [r0, #0]
3418b054:	e7d6      	b.n	3418b004 <_malloc_r+0xa8>
3418b056:	bf00      	nop
3418b058:	341c52a0 	.word	0x341c52a0

3418b05c <__malloc_lock>:
3418b05c:	4801      	ldr	r0, [pc, #4]	@ (3418b064 <__malloc_lock+0x8>)
3418b05e:	f7ff b914 	b.w	3418a28a <__retarget_lock_acquire_recursive>
3418b062:	bf00      	nop
3418b064:	341c5298 	.word	0x341c5298

3418b068 <__malloc_unlock>:
3418b068:	4801      	ldr	r0, [pc, #4]	@ (3418b070 <__malloc_unlock+0x8>)
3418b06a:	f7ff b90f 	b.w	3418a28c <__retarget_lock_release_recursive>
3418b06e:	bf00      	nop
3418b070:	341c5298 	.word	0x341c5298

3418b074 <_Balloc>:
3418b074:	b570      	push	{r4, r5, r6, lr}
3418b076:	69c4      	ldr	r4, [r0, #28]
3418b078:	4605      	mov	r5, r0
3418b07a:	460e      	mov	r6, r1
3418b07c:	b984      	cbnz	r4, 3418b0a0 <_Balloc+0x2c>
3418b07e:	2010      	movs	r0, #16
3418b080:	f7ff ff42 	bl	3418af08 <malloc>
3418b084:	4604      	mov	r4, r0
3418b086:	61e8      	str	r0, [r5, #28]
3418b088:	b928      	cbnz	r0, 3418b096 <_Balloc+0x22>
3418b08a:	4602      	mov	r2, r0
3418b08c:	4b16      	ldr	r3, [pc, #88]	@ (3418b0e8 <_Balloc+0x74>)
3418b08e:	216b      	movs	r1, #107	@ 0x6b
3418b090:	4816      	ldr	r0, [pc, #88]	@ (3418b0ec <_Balloc+0x78>)
3418b092:	f000 fdf1 	bl	3418bc78 <__assert_func>
3418b096:	2300      	movs	r3, #0
3418b098:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b09c:	6003      	str	r3, [r0, #0]
3418b09e:	60c3      	str	r3, [r0, #12]
3418b0a0:	68e3      	ldr	r3, [r4, #12]
3418b0a2:	b953      	cbnz	r3, 3418b0ba <_Balloc+0x46>
3418b0a4:	2221      	movs	r2, #33	@ 0x21
3418b0a6:	2104      	movs	r1, #4
3418b0a8:	4628      	mov	r0, r5
3418b0aa:	f000 fe03 	bl	3418bcb4 <_calloc_r>
3418b0ae:	69eb      	ldr	r3, [r5, #28]
3418b0b0:	60e0      	str	r0, [r4, #12]
3418b0b2:	68db      	ldr	r3, [r3, #12]
3418b0b4:	b90b      	cbnz	r3, 3418b0ba <_Balloc+0x46>
3418b0b6:	2000      	movs	r0, #0
3418b0b8:	bd70      	pop	{r4, r5, r6, pc}
3418b0ba:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418b0be:	b130      	cbz	r0, 3418b0ce <_Balloc+0x5a>
3418b0c0:	6802      	ldr	r2, [r0, #0]
3418b0c2:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418b0c6:	2300      	movs	r3, #0
3418b0c8:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418b0cc:	e7f4      	b.n	3418b0b8 <_Balloc+0x44>
3418b0ce:	2101      	movs	r1, #1
3418b0d0:	4628      	mov	r0, r5
3418b0d2:	fa01 f406 	lsl.w	r4, r1, r6
3418b0d6:	1d62      	adds	r2, r4, #5
3418b0d8:	0092      	lsls	r2, r2, #2
3418b0da:	f000 fdeb 	bl	3418bcb4 <_calloc_r>
3418b0de:	2800      	cmp	r0, #0
3418b0e0:	d0e9      	beq.n	3418b0b6 <_Balloc+0x42>
3418b0e2:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418b0e6:	e7ee      	b.n	3418b0c6 <_Balloc+0x52>
3418b0e8:	3418c013 	.word	0x3418c013
3418b0ec:	3418c093 	.word	0x3418c093

3418b0f0 <_Bfree>:
3418b0f0:	b570      	push	{r4, r5, r6, lr}
3418b0f2:	69c6      	ldr	r6, [r0, #28]
3418b0f4:	4605      	mov	r5, r0
3418b0f6:	460c      	mov	r4, r1
3418b0f8:	b976      	cbnz	r6, 3418b118 <_Bfree+0x28>
3418b0fa:	2010      	movs	r0, #16
3418b0fc:	f7ff ff04 	bl	3418af08 <malloc>
3418b100:	4602      	mov	r2, r0
3418b102:	61e8      	str	r0, [r5, #28]
3418b104:	b920      	cbnz	r0, 3418b110 <_Bfree+0x20>
3418b106:	4b09      	ldr	r3, [pc, #36]	@ (3418b12c <_Bfree+0x3c>)
3418b108:	218f      	movs	r1, #143	@ 0x8f
3418b10a:	4809      	ldr	r0, [pc, #36]	@ (3418b130 <_Bfree+0x40>)
3418b10c:	f000 fdb4 	bl	3418bc78 <__assert_func>
3418b110:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418b114:	6006      	str	r6, [r0, #0]
3418b116:	60c6      	str	r6, [r0, #12]
3418b118:	b13c      	cbz	r4, 3418b12a <_Bfree+0x3a>
3418b11a:	69eb      	ldr	r3, [r5, #28]
3418b11c:	6862      	ldr	r2, [r4, #4]
3418b11e:	68db      	ldr	r3, [r3, #12]
3418b120:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418b124:	6021      	str	r1, [r4, #0]
3418b126:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418b12a:	bd70      	pop	{r4, r5, r6, pc}
3418b12c:	3418c013 	.word	0x3418c013
3418b130:	3418c093 	.word	0x3418c093

3418b134 <__multadd>:
3418b134:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b138:	f101 0c14 	add.w	ip, r1, #20
3418b13c:	4607      	mov	r7, r0
3418b13e:	460c      	mov	r4, r1
3418b140:	461e      	mov	r6, r3
3418b142:	690d      	ldr	r5, [r1, #16]
3418b144:	2000      	movs	r0, #0
3418b146:	f8dc 3000 	ldr.w	r3, [ip]
3418b14a:	3001      	adds	r0, #1
3418b14c:	b299      	uxth	r1, r3
3418b14e:	4285      	cmp	r5, r0
3418b150:	fb02 6101 	mla	r1, r2, r1, r6
3418b154:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b158:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418b15c:	b289      	uxth	r1, r1
3418b15e:	fb02 3306 	mla	r3, r2, r6, r3
3418b162:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418b166:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b16a:	f84c 1b04 	str.w	r1, [ip], #4
3418b16e:	dcea      	bgt.n	3418b146 <__multadd+0x12>
3418b170:	b30e      	cbz	r6, 3418b1b6 <__multadd+0x82>
3418b172:	68a3      	ldr	r3, [r4, #8]
3418b174:	42ab      	cmp	r3, r5
3418b176:	dc19      	bgt.n	3418b1ac <__multadd+0x78>
3418b178:	6861      	ldr	r1, [r4, #4]
3418b17a:	4638      	mov	r0, r7
3418b17c:	3101      	adds	r1, #1
3418b17e:	f7ff ff79 	bl	3418b074 <_Balloc>
3418b182:	4680      	mov	r8, r0
3418b184:	b928      	cbnz	r0, 3418b192 <__multadd+0x5e>
3418b186:	4602      	mov	r2, r0
3418b188:	4b0c      	ldr	r3, [pc, #48]	@ (3418b1bc <__multadd+0x88>)
3418b18a:	21ba      	movs	r1, #186	@ 0xba
3418b18c:	480c      	ldr	r0, [pc, #48]	@ (3418b1c0 <__multadd+0x8c>)
3418b18e:	f000 fd73 	bl	3418bc78 <__assert_func>
3418b192:	6922      	ldr	r2, [r4, #16]
3418b194:	f104 010c 	add.w	r1, r4, #12
3418b198:	300c      	adds	r0, #12
3418b19a:	3202      	adds	r2, #2
3418b19c:	0092      	lsls	r2, r2, #2
3418b19e:	f7ff f884 	bl	3418a2aa <memcpy>
3418b1a2:	4621      	mov	r1, r4
3418b1a4:	4644      	mov	r4, r8
3418b1a6:	4638      	mov	r0, r7
3418b1a8:	f7ff ffa2 	bl	3418b0f0 <_Bfree>
3418b1ac:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418b1b0:	3501      	adds	r5, #1
3418b1b2:	615e      	str	r6, [r3, #20]
3418b1b4:	6125      	str	r5, [r4, #16]
3418b1b6:	4620      	mov	r0, r4
3418b1b8:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b1bc:	3418c082 	.word	0x3418c082
3418b1c0:	3418c093 	.word	0x3418c093

3418b1c4 <__hi0bits>:
3418b1c4:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418b1c8:	4603      	mov	r3, r0
3418b1ca:	bf36      	itet	cc
3418b1cc:	0403      	lslcc	r3, r0, #16
3418b1ce:	2000      	movcs	r0, #0
3418b1d0:	2010      	movcc	r0, #16
3418b1d2:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418b1d6:	bf3c      	itt	cc
3418b1d8:	021b      	lslcc	r3, r3, #8
3418b1da:	3008      	addcc	r0, #8
3418b1dc:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418b1e0:	bf3c      	itt	cc
3418b1e2:	011b      	lslcc	r3, r3, #4
3418b1e4:	3004      	addcc	r0, #4
3418b1e6:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418b1ea:	bf3c      	itt	cc
3418b1ec:	009b      	lslcc	r3, r3, #2
3418b1ee:	3002      	addcc	r0, #2
3418b1f0:	2b00      	cmp	r3, #0
3418b1f2:	db05      	blt.n	3418b200 <__hi0bits+0x3c>
3418b1f4:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418b1f8:	f100 0001 	add.w	r0, r0, #1
3418b1fc:	bf08      	it	eq
3418b1fe:	2020      	moveq	r0, #32
3418b200:	4770      	bx	lr

3418b202 <__lo0bits>:
3418b202:	6803      	ldr	r3, [r0, #0]
3418b204:	4602      	mov	r2, r0
3418b206:	f013 0007 	ands.w	r0, r3, #7
3418b20a:	d00b      	beq.n	3418b224 <__lo0bits+0x22>
3418b20c:	07d9      	lsls	r1, r3, #31
3418b20e:	d421      	bmi.n	3418b254 <__lo0bits+0x52>
3418b210:	0798      	lsls	r0, r3, #30
3418b212:	bf47      	ittee	mi
3418b214:	085b      	lsrmi	r3, r3, #1
3418b216:	2001      	movmi	r0, #1
3418b218:	089b      	lsrpl	r3, r3, #2
3418b21a:	2002      	movpl	r0, #2
3418b21c:	bf4c      	ite	mi
3418b21e:	6013      	strmi	r3, [r2, #0]
3418b220:	6013      	strpl	r3, [r2, #0]
3418b222:	4770      	bx	lr
3418b224:	b299      	uxth	r1, r3
3418b226:	b909      	cbnz	r1, 3418b22c <__lo0bits+0x2a>
3418b228:	0c1b      	lsrs	r3, r3, #16
3418b22a:	2010      	movs	r0, #16
3418b22c:	b2d9      	uxtb	r1, r3
3418b22e:	b909      	cbnz	r1, 3418b234 <__lo0bits+0x32>
3418b230:	3008      	adds	r0, #8
3418b232:	0a1b      	lsrs	r3, r3, #8
3418b234:	0719      	lsls	r1, r3, #28
3418b236:	bf04      	itt	eq
3418b238:	091b      	lsreq	r3, r3, #4
3418b23a:	3004      	addeq	r0, #4
3418b23c:	0799      	lsls	r1, r3, #30
3418b23e:	bf04      	itt	eq
3418b240:	089b      	lsreq	r3, r3, #2
3418b242:	3002      	addeq	r0, #2
3418b244:	07d9      	lsls	r1, r3, #31
3418b246:	d403      	bmi.n	3418b250 <__lo0bits+0x4e>
3418b248:	085b      	lsrs	r3, r3, #1
3418b24a:	f100 0001 	add.w	r0, r0, #1
3418b24e:	d003      	beq.n	3418b258 <__lo0bits+0x56>
3418b250:	6013      	str	r3, [r2, #0]
3418b252:	4770      	bx	lr
3418b254:	2000      	movs	r0, #0
3418b256:	4770      	bx	lr
3418b258:	2020      	movs	r0, #32
3418b25a:	4770      	bx	lr

3418b25c <__i2b>:
3418b25c:	b510      	push	{r4, lr}
3418b25e:	460c      	mov	r4, r1
3418b260:	2101      	movs	r1, #1
3418b262:	f7ff ff07 	bl	3418b074 <_Balloc>
3418b266:	4602      	mov	r2, r0
3418b268:	b928      	cbnz	r0, 3418b276 <__i2b+0x1a>
3418b26a:	4b05      	ldr	r3, [pc, #20]	@ (3418b280 <__i2b+0x24>)
3418b26c:	f240 1145 	movw	r1, #325	@ 0x145
3418b270:	4804      	ldr	r0, [pc, #16]	@ (3418b284 <__i2b+0x28>)
3418b272:	f000 fd01 	bl	3418bc78 <__assert_func>
3418b276:	2301      	movs	r3, #1
3418b278:	6144      	str	r4, [r0, #20]
3418b27a:	6103      	str	r3, [r0, #16]
3418b27c:	bd10      	pop	{r4, pc}
3418b27e:	bf00      	nop
3418b280:	3418c082 	.word	0x3418c082
3418b284:	3418c093 	.word	0x3418c093

3418b288 <__multiply>:
3418b288:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b28c:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418b290:	b085      	sub	sp, #20
3418b292:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418b296:	4688      	mov	r8, r1
3418b298:	4614      	mov	r4, r2
3418b29a:	45d1      	cmp	r9, sl
3418b29c:	db04      	blt.n	3418b2a8 <__multiply+0x20>
3418b29e:	4653      	mov	r3, sl
3418b2a0:	460c      	mov	r4, r1
3418b2a2:	46ca      	mov	sl, r9
3418b2a4:	4690      	mov	r8, r2
3418b2a6:	4699      	mov	r9, r3
3418b2a8:	eb0a 0609 	add.w	r6, sl, r9
3418b2ac:	68a3      	ldr	r3, [r4, #8]
3418b2ae:	6861      	ldr	r1, [r4, #4]
3418b2b0:	42b3      	cmp	r3, r6
3418b2b2:	bfb8      	it	lt
3418b2b4:	3101      	addlt	r1, #1
3418b2b6:	f7ff fedd 	bl	3418b074 <_Balloc>
3418b2ba:	b930      	cbnz	r0, 3418b2ca <__multiply+0x42>
3418b2bc:	4602      	mov	r2, r0
3418b2be:	4b45      	ldr	r3, [pc, #276]	@ (3418b3d4 <__multiply+0x14c>)
3418b2c0:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418b2c4:	4844      	ldr	r0, [pc, #272]	@ (3418b3d8 <__multiply+0x150>)
3418b2c6:	f000 fcd7 	bl	3418bc78 <__assert_func>
3418b2ca:	f100 0514 	add.w	r5, r0, #20
3418b2ce:	2200      	movs	r2, #0
3418b2d0:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418b2d4:	462b      	mov	r3, r5
3418b2d6:	42bb      	cmp	r3, r7
3418b2d8:	d31f      	bcc.n	3418b31a <__multiply+0x92>
3418b2da:	f104 0c14 	add.w	ip, r4, #20
3418b2de:	f108 0114 	add.w	r1, r8, #20
3418b2e2:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418b2e6:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418b2ea:	9202      	str	r2, [sp, #8]
3418b2ec:	1b1a      	subs	r2, r3, r4
3418b2ee:	3415      	adds	r4, #21
3418b2f0:	3a15      	subs	r2, #21
3418b2f2:	f022 0203 	bic.w	r2, r2, #3
3418b2f6:	429c      	cmp	r4, r3
3418b2f8:	bf88      	it	hi
3418b2fa:	2200      	movhi	r2, #0
3418b2fc:	9201      	str	r2, [sp, #4]
3418b2fe:	9a02      	ldr	r2, [sp, #8]
3418b300:	9103      	str	r1, [sp, #12]
3418b302:	428a      	cmp	r2, r1
3418b304:	d80c      	bhi.n	3418b320 <__multiply+0x98>
3418b306:	2e00      	cmp	r6, #0
3418b308:	dd03      	ble.n	3418b312 <__multiply+0x8a>
3418b30a:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418b30e:	2b00      	cmp	r3, #0
3418b310:	d05d      	beq.n	3418b3ce <__multiply+0x146>
3418b312:	6106      	str	r6, [r0, #16]
3418b314:	b005      	add	sp, #20
3418b316:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b31a:	f843 2b04 	str.w	r2, [r3], #4
3418b31e:	e7da      	b.n	3418b2d6 <__multiply+0x4e>
3418b320:	f8b1 a000 	ldrh.w	sl, [r1]
3418b324:	f1ba 0f00 	cmp.w	sl, #0
3418b328:	d024      	beq.n	3418b374 <__multiply+0xec>
3418b32a:	46e0      	mov	r8, ip
3418b32c:	46a9      	mov	r9, r5
3418b32e:	f04f 0e00 	mov.w	lr, #0
3418b332:	f858 2b04 	ldr.w	r2, [r8], #4
3418b336:	f8d9 4000 	ldr.w	r4, [r9]
3418b33a:	fa1f fb82 	uxth.w	fp, r2
3418b33e:	4543      	cmp	r3, r8
3418b340:	b2a4      	uxth	r4, r4
3418b342:	fb0a 440b 	mla	r4, sl, fp, r4
3418b346:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b34a:	f8d9 2000 	ldr.w	r2, [r9]
3418b34e:	4474      	add	r4, lr
3418b350:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418b354:	fb0a e20b 	mla	r2, sl, fp, lr
3418b358:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418b35c:	b2a4      	uxth	r4, r4
3418b35e:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418b362:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418b366:	f849 4b04 	str.w	r4, [r9], #4
3418b36a:	d8e2      	bhi.n	3418b332 <__multiply+0xaa>
3418b36c:	9a01      	ldr	r2, [sp, #4]
3418b36e:	18aa      	adds	r2, r5, r2
3418b370:	f8c2 e004 	str.w	lr, [r2, #4]
3418b374:	9a03      	ldr	r2, [sp, #12]
3418b376:	3104      	adds	r1, #4
3418b378:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418b37c:	f1b8 0f00 	cmp.w	r8, #0
3418b380:	d023      	beq.n	3418b3ca <__multiply+0x142>
3418b382:	682a      	ldr	r2, [r5, #0]
3418b384:	46e6      	mov	lr, ip
3418b386:	46aa      	mov	sl, r5
3418b388:	f04f 0b00 	mov.w	fp, #0
3418b38c:	4691      	mov	r9, r2
3418b38e:	f8be 4000 	ldrh.w	r4, [lr]
3418b392:	b292      	uxth	r2, r2
3418b394:	fb08 b404 	mla	r4, r8, r4, fp
3418b398:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418b39c:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418b3a0:	f84a 2b04 	str.w	r2, [sl], #4
3418b3a4:	f85e 2b04 	ldr.w	r2, [lr], #4
3418b3a8:	f8da 9000 	ldr.w	r9, [sl]
3418b3ac:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b3b0:	4573      	cmp	r3, lr
3418b3b2:	fa1f f289 	uxth.w	r2, r9
3418b3b6:	fb08 220b 	mla	r2, r8, fp, r2
3418b3ba:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418b3be:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b3c2:	d8e4      	bhi.n	3418b38e <__multiply+0x106>
3418b3c4:	9c01      	ldr	r4, [sp, #4]
3418b3c6:	192c      	adds	r4, r5, r4
3418b3c8:	6062      	str	r2, [r4, #4]
3418b3ca:	3504      	adds	r5, #4
3418b3cc:	e797      	b.n	3418b2fe <__multiply+0x76>
3418b3ce:	3e01      	subs	r6, #1
3418b3d0:	e799      	b.n	3418b306 <__multiply+0x7e>
3418b3d2:	bf00      	nop
3418b3d4:	3418c082 	.word	0x3418c082
3418b3d8:	3418c093 	.word	0x3418c093

3418b3dc <__pow5mult>:
3418b3dc:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418b3e0:	4617      	mov	r7, r2
3418b3e2:	f012 0203 	ands.w	r2, r2, #3
3418b3e6:	4680      	mov	r8, r0
3418b3e8:	460d      	mov	r5, r1
3418b3ea:	d007      	beq.n	3418b3fc <__pow5mult+0x20>
3418b3ec:	3a01      	subs	r2, #1
3418b3ee:	4c26      	ldr	r4, [pc, #152]	@ (3418b488 <__pow5mult+0xac>)
3418b3f0:	2300      	movs	r3, #0
3418b3f2:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418b3f6:	f7ff fe9d 	bl	3418b134 <__multadd>
3418b3fa:	4605      	mov	r5, r0
3418b3fc:	10bf      	asrs	r7, r7, #2
3418b3fe:	d03f      	beq.n	3418b480 <__pow5mult+0xa4>
3418b400:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418b404:	b994      	cbnz	r4, 3418b42c <__pow5mult+0x50>
3418b406:	2010      	movs	r0, #16
3418b408:	f7ff fd7e 	bl	3418af08 <malloc>
3418b40c:	4604      	mov	r4, r0
3418b40e:	f8c8 001c 	str.w	r0, [r8, #28]
3418b412:	b930      	cbnz	r0, 3418b422 <__pow5mult+0x46>
3418b414:	4602      	mov	r2, r0
3418b416:	4b1d      	ldr	r3, [pc, #116]	@ (3418b48c <__pow5mult+0xb0>)
3418b418:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418b41c:	481c      	ldr	r0, [pc, #112]	@ (3418b490 <__pow5mult+0xb4>)
3418b41e:	f000 fc2b 	bl	3418bc78 <__assert_func>
3418b422:	2300      	movs	r3, #0
3418b424:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b428:	6003      	str	r3, [r0, #0]
3418b42a:	60c3      	str	r3, [r0, #12]
3418b42c:	68a6      	ldr	r6, [r4, #8]
3418b42e:	b946      	cbnz	r6, 3418b442 <__pow5mult+0x66>
3418b430:	f240 2171 	movw	r1, #625	@ 0x271
3418b434:	4640      	mov	r0, r8
3418b436:	f7ff ff11 	bl	3418b25c <__i2b>
3418b43a:	2300      	movs	r3, #0
3418b43c:	4606      	mov	r6, r0
3418b43e:	60a0      	str	r0, [r4, #8]
3418b440:	6003      	str	r3, [r0, #0]
3418b442:	462c      	mov	r4, r5
3418b444:	f04f 0900 	mov.w	r9, #0
3418b448:	f007 0301 	and.w	r3, r7, #1
3418b44c:	107f      	asrs	r7, r7, #1
3418b44e:	b153      	cbz	r3, 3418b466 <__pow5mult+0x8a>
3418b450:	4629      	mov	r1, r5
3418b452:	4632      	mov	r2, r6
3418b454:	4640      	mov	r0, r8
3418b456:	f7ff ff17 	bl	3418b288 <__multiply>
3418b45a:	4621      	mov	r1, r4
3418b45c:	4605      	mov	r5, r0
3418b45e:	4640      	mov	r0, r8
3418b460:	f7ff fe46 	bl	3418b0f0 <_Bfree>
3418b464:	b167      	cbz	r7, 3418b480 <__pow5mult+0xa4>
3418b466:	6830      	ldr	r0, [r6, #0]
3418b468:	b938      	cbnz	r0, 3418b47a <__pow5mult+0x9e>
3418b46a:	4632      	mov	r2, r6
3418b46c:	4631      	mov	r1, r6
3418b46e:	4640      	mov	r0, r8
3418b470:	f7ff ff0a 	bl	3418b288 <__multiply>
3418b474:	6030      	str	r0, [r6, #0]
3418b476:	f8c0 9000 	str.w	r9, [r0]
3418b47a:	4606      	mov	r6, r0
3418b47c:	462c      	mov	r4, r5
3418b47e:	e7e3      	b.n	3418b448 <__pow5mult+0x6c>
3418b480:	4628      	mov	r0, r5
3418b482:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418b486:	bf00      	nop
3418b488:	3418c144 	.word	0x3418c144
3418b48c:	3418c013 	.word	0x3418c013
3418b490:	3418c093 	.word	0x3418c093

3418b494 <__lshift>:
3418b494:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b498:	460c      	mov	r4, r1
3418b49a:	4607      	mov	r7, r0
3418b49c:	4615      	mov	r5, r2
3418b49e:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418b4a2:	6923      	ldr	r3, [r4, #16]
3418b4a4:	6849      	ldr	r1, [r1, #4]
3418b4a6:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418b4aa:	68a3      	ldr	r3, [r4, #8]
3418b4ac:	f108 0901 	add.w	r9, r8, #1
3418b4b0:	454b      	cmp	r3, r9
3418b4b2:	db0b      	blt.n	3418b4cc <__lshift+0x38>
3418b4b4:	4638      	mov	r0, r7
3418b4b6:	f7ff fddd 	bl	3418b074 <_Balloc>
3418b4ba:	4606      	mov	r6, r0
3418b4bc:	b948      	cbnz	r0, 3418b4d2 <__lshift+0x3e>
3418b4be:	4602      	mov	r2, r0
3418b4c0:	4b28      	ldr	r3, [pc, #160]	@ (3418b564 <__lshift+0xd0>)
3418b4c2:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418b4c6:	4828      	ldr	r0, [pc, #160]	@ (3418b568 <__lshift+0xd4>)
3418b4c8:	f000 fbd6 	bl	3418bc78 <__assert_func>
3418b4cc:	3101      	adds	r1, #1
3418b4ce:	005b      	lsls	r3, r3, #1
3418b4d0:	e7ee      	b.n	3418b4b0 <__lshift+0x1c>
3418b4d2:	2300      	movs	r3, #0
3418b4d4:	f100 0c14 	add.w	ip, r0, #20
3418b4d8:	f100 0210 	add.w	r2, r0, #16
3418b4dc:	4619      	mov	r1, r3
3418b4de:	4553      	cmp	r3, sl
3418b4e0:	db34      	blt.n	3418b54c <__lshift+0xb8>
3418b4e2:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418b4e6:	f104 0314 	add.w	r3, r4, #20
3418b4ea:	6922      	ldr	r2, [r4, #16]
3418b4ec:	f015 0e1f 	ands.w	lr, r5, #31
3418b4f0:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418b4f4:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418b4f8:	4661      	mov	r1, ip
3418b4fa:	d02b      	beq.n	3418b554 <__lshift+0xc0>
3418b4fc:	f1ce 0a20 	rsb	sl, lr, #32
3418b500:	2500      	movs	r5, #0
3418b502:	6818      	ldr	r0, [r3, #0]
3418b504:	468b      	mov	fp, r1
3418b506:	3104      	adds	r1, #4
3418b508:	fa00 f00e 	lsl.w	r0, r0, lr
3418b50c:	4328      	orrs	r0, r5
3418b50e:	f8cb 0000 	str.w	r0, [fp]
3418b512:	f853 5b04 	ldr.w	r5, [r3], #4
3418b516:	429a      	cmp	r2, r3
3418b518:	fa25 f50a 	lsr.w	r5, r5, sl
3418b51c:	d8f1      	bhi.n	3418b502 <__lshift+0x6e>
3418b51e:	1b13      	subs	r3, r2, r4
3418b520:	f104 0115 	add.w	r1, r4, #21
3418b524:	3b15      	subs	r3, #21
3418b526:	f023 0303 	bic.w	r3, r3, #3
3418b52a:	428a      	cmp	r2, r1
3418b52c:	bf38      	it	cc
3418b52e:	2300      	movcc	r3, #0
3418b530:	449c      	add	ip, r3
3418b532:	f8cc 5004 	str.w	r5, [ip, #4]
3418b536:	b905      	cbnz	r5, 3418b53a <__lshift+0xa6>
3418b538:	46c1      	mov	r9, r8
3418b53a:	4638      	mov	r0, r7
3418b53c:	4621      	mov	r1, r4
3418b53e:	f8c6 9010 	str.w	r9, [r6, #16]
3418b542:	f7ff fdd5 	bl	3418b0f0 <_Bfree>
3418b546:	4630      	mov	r0, r6
3418b548:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b54c:	3301      	adds	r3, #1
3418b54e:	f842 1f04 	str.w	r1, [r2, #4]!
3418b552:	e7c4      	b.n	3418b4de <__lshift+0x4a>
3418b554:	f853 5b04 	ldr.w	r5, [r3], #4
3418b558:	3104      	adds	r1, #4
3418b55a:	429a      	cmp	r2, r3
3418b55c:	f841 5c04 	str.w	r5, [r1, #-4]
3418b560:	d8f8      	bhi.n	3418b554 <__lshift+0xc0>
3418b562:	e7e9      	b.n	3418b538 <__lshift+0xa4>
3418b564:	3418c082 	.word	0x3418c082
3418b568:	3418c093 	.word	0x3418c093

3418b56c <__mcmp>:
3418b56c:	4603      	mov	r3, r0
3418b56e:	690a      	ldr	r2, [r1, #16]
3418b570:	6900      	ldr	r0, [r0, #16]
3418b572:	1a80      	subs	r0, r0, r2
3418b574:	b530      	push	{r4, r5, lr}
3418b576:	d10e      	bne.n	3418b596 <__mcmp+0x2a>
3418b578:	3314      	adds	r3, #20
3418b57a:	3114      	adds	r1, #20
3418b57c:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418b580:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418b584:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418b588:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418b58c:	4295      	cmp	r5, r2
3418b58e:	d003      	beq.n	3418b598 <__mcmp+0x2c>
3418b590:	d205      	bcs.n	3418b59e <__mcmp+0x32>
3418b592:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b596:	bd30      	pop	{r4, r5, pc}
3418b598:	42a3      	cmp	r3, r4
3418b59a:	d3f3      	bcc.n	3418b584 <__mcmp+0x18>
3418b59c:	e7fb      	b.n	3418b596 <__mcmp+0x2a>
3418b59e:	2001      	movs	r0, #1
3418b5a0:	e7f9      	b.n	3418b596 <__mcmp+0x2a>
	...

3418b5a4 <__mdiff>:
3418b5a4:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b5a8:	468a      	mov	sl, r1
3418b5aa:	4606      	mov	r6, r0
3418b5ac:	4611      	mov	r1, r2
3418b5ae:	4614      	mov	r4, r2
3418b5b0:	4650      	mov	r0, sl
3418b5b2:	f7ff ffdb 	bl	3418b56c <__mcmp>
3418b5b6:	1e05      	subs	r5, r0, #0
3418b5b8:	d112      	bne.n	3418b5e0 <__mdiff+0x3c>
3418b5ba:	4629      	mov	r1, r5
3418b5bc:	4630      	mov	r0, r6
3418b5be:	f7ff fd59 	bl	3418b074 <_Balloc>
3418b5c2:	4602      	mov	r2, r0
3418b5c4:	b928      	cbnz	r0, 3418b5d2 <__mdiff+0x2e>
3418b5c6:	4b43      	ldr	r3, [pc, #268]	@ (3418b6d4 <__mdiff+0x130>)
3418b5c8:	f240 2137 	movw	r1, #567	@ 0x237
3418b5cc:	4842      	ldr	r0, [pc, #264]	@ (3418b6d8 <__mdiff+0x134>)
3418b5ce:	f000 fb53 	bl	3418bc78 <__assert_func>
3418b5d2:	2301      	movs	r3, #1
3418b5d4:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418b5d8:	4610      	mov	r0, r2
3418b5da:	b003      	add	sp, #12
3418b5dc:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b5e0:	bfbc      	itt	lt
3418b5e2:	4653      	movlt	r3, sl
3418b5e4:	46a2      	movlt	sl, r4
3418b5e6:	4630      	mov	r0, r6
3418b5e8:	bfb8      	it	lt
3418b5ea:	2501      	movlt	r5, #1
3418b5ec:	f8da 1004 	ldr.w	r1, [sl, #4]
3418b5f0:	bfb4      	ite	lt
3418b5f2:	461c      	movlt	r4, r3
3418b5f4:	2500      	movge	r5, #0
3418b5f6:	f7ff fd3d 	bl	3418b074 <_Balloc>
3418b5fa:	4602      	mov	r2, r0
3418b5fc:	b918      	cbnz	r0, 3418b606 <__mdiff+0x62>
3418b5fe:	4b35      	ldr	r3, [pc, #212]	@ (3418b6d4 <__mdiff+0x130>)
3418b600:	f240 2145 	movw	r1, #581	@ 0x245
3418b604:	e7e2      	b.n	3418b5cc <__mdiff+0x28>
3418b606:	f8da 7010 	ldr.w	r7, [sl, #16]
3418b60a:	f10a 0914 	add.w	r9, sl, #20
3418b60e:	f104 0e14 	add.w	lr, r4, #20
3418b612:	6926      	ldr	r6, [r4, #16]
3418b614:	60c5      	str	r5, [r0, #12]
3418b616:	f100 0514 	add.w	r5, r0, #20
3418b61a:	f10a 0310 	add.w	r3, sl, #16
3418b61e:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418b622:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418b626:	46ab      	mov	fp, r5
3418b628:	f04f 0c00 	mov.w	ip, #0
3418b62c:	9301      	str	r3, [sp, #4]
3418b62e:	9b01      	ldr	r3, [sp, #4]
3418b630:	f85e 0b04 	ldr.w	r0, [lr], #4
3418b634:	f853 af04 	ldr.w	sl, [r3, #4]!
3418b638:	4576      	cmp	r6, lr
3418b63a:	9301      	str	r3, [sp, #4]
3418b63c:	fa1f f38a 	uxth.w	r3, sl
3418b640:	4619      	mov	r1, r3
3418b642:	b283      	uxth	r3, r0
3418b644:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418b648:	eba1 0303 	sub.w	r3, r1, r3
3418b64c:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418b650:	4463      	add	r3, ip
3418b652:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418b656:	b29b      	uxth	r3, r3
3418b658:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418b65c:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418b660:	f84b 3b04 	str.w	r3, [fp], #4
3418b664:	d8e3      	bhi.n	3418b62e <__mdiff+0x8a>
3418b666:	1b33      	subs	r3, r6, r4
3418b668:	3415      	adds	r4, #21
3418b66a:	3b15      	subs	r3, #21
3418b66c:	f023 0303 	bic.w	r3, r3, #3
3418b670:	42a6      	cmp	r6, r4
3418b672:	bf38      	it	cc
3418b674:	2300      	movcc	r3, #0
3418b676:	18e8      	adds	r0, r5, r3
3418b678:	444b      	add	r3, r9
3418b67a:	eba5 0509 	sub.w	r5, r5, r9
3418b67e:	1d1c      	adds	r4, r3, #4
3418b680:	3004      	adds	r0, #4
3418b682:	4626      	mov	r6, r4
3418b684:	4546      	cmp	r6, r8
3418b686:	eb06 0e05 	add.w	lr, r6, r5
3418b68a:	d30e      	bcc.n	3418b6aa <__mdiff+0x106>
3418b68c:	f108 0103 	add.w	r1, r8, #3
3418b690:	3301      	adds	r3, #1
3418b692:	1b09      	subs	r1, r1, r4
3418b694:	f021 0103 	bic.w	r1, r1, #3
3418b698:	4598      	cmp	r8, r3
3418b69a:	bf38      	it	cc
3418b69c:	2100      	movcc	r1, #0
3418b69e:	4401      	add	r1, r0
3418b6a0:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418b6a4:	b1a3      	cbz	r3, 3418b6d0 <__mdiff+0x12c>
3418b6a6:	6117      	str	r7, [r2, #16]
3418b6a8:	e796      	b.n	3418b5d8 <__mdiff+0x34>
3418b6aa:	f856 1b04 	ldr.w	r1, [r6], #4
3418b6ae:	46e2      	mov	sl, ip
3418b6b0:	fa1f fc81 	uxth.w	ip, r1
3418b6b4:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418b6b8:	4451      	add	r1, sl
3418b6ba:	44d4      	add	ip, sl
3418b6bc:	b289      	uxth	r1, r1
3418b6be:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418b6c2:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418b6c6:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418b6ca:	f8ce 1000 	str.w	r1, [lr]
3418b6ce:	e7d9      	b.n	3418b684 <__mdiff+0xe0>
3418b6d0:	3f01      	subs	r7, #1
3418b6d2:	e7e5      	b.n	3418b6a0 <__mdiff+0xfc>
3418b6d4:	3418c082 	.word	0x3418c082
3418b6d8:	3418c093 	.word	0x3418c093

3418b6dc <__d2b>:
3418b6dc:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418b6e0:	460f      	mov	r7, r1
3418b6e2:	2101      	movs	r1, #1
3418b6e4:	4616      	mov	r6, r2
3418b6e6:	ec59 8b10 	vmov	r8, r9, d0
3418b6ea:	f7ff fcc3 	bl	3418b074 <_Balloc>
3418b6ee:	4604      	mov	r4, r0
3418b6f0:	b930      	cbnz	r0, 3418b700 <__d2b+0x24>
3418b6f2:	4602      	mov	r2, r0
3418b6f4:	4b23      	ldr	r3, [pc, #140]	@ (3418b784 <__d2b+0xa8>)
3418b6f6:	f240 310f 	movw	r1, #783	@ 0x30f
3418b6fa:	4823      	ldr	r0, [pc, #140]	@ (3418b788 <__d2b+0xac>)
3418b6fc:	f000 fabc 	bl	3418bc78 <__assert_func>
3418b700:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418b704:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418b708:	b10d      	cbz	r5, 3418b70e <__d2b+0x32>
3418b70a:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418b70e:	9301      	str	r3, [sp, #4]
3418b710:	f1b8 0300 	subs.w	r3, r8, #0
3418b714:	d023      	beq.n	3418b75e <__d2b+0x82>
3418b716:	4668      	mov	r0, sp
3418b718:	9300      	str	r3, [sp, #0]
3418b71a:	f7ff fd72 	bl	3418b202 <__lo0bits>
3418b71e:	9900      	ldr	r1, [sp, #0]
3418b720:	b1d8      	cbz	r0, 3418b75a <__d2b+0x7e>
3418b722:	9a01      	ldr	r2, [sp, #4]
3418b724:	f1c0 0320 	rsb	r3, r0, #32
3418b728:	fa02 f303 	lsl.w	r3, r2, r3
3418b72c:	40c2      	lsrs	r2, r0
3418b72e:	430b      	orrs	r3, r1
3418b730:	9201      	str	r2, [sp, #4]
3418b732:	6163      	str	r3, [r4, #20]
3418b734:	9b01      	ldr	r3, [sp, #4]
3418b736:	2b00      	cmp	r3, #0
3418b738:	61a3      	str	r3, [r4, #24]
3418b73a:	bf0c      	ite	eq
3418b73c:	2201      	moveq	r2, #1
3418b73e:	2202      	movne	r2, #2
3418b740:	6122      	str	r2, [r4, #16]
3418b742:	b1a5      	cbz	r5, 3418b76e <__d2b+0x92>
3418b744:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418b748:	4405      	add	r5, r0
3418b74a:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418b74e:	603d      	str	r5, [r7, #0]
3418b750:	6030      	str	r0, [r6, #0]
3418b752:	4620      	mov	r0, r4
3418b754:	b003      	add	sp, #12
3418b756:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418b75a:	6161      	str	r1, [r4, #20]
3418b75c:	e7ea      	b.n	3418b734 <__d2b+0x58>
3418b75e:	a801      	add	r0, sp, #4
3418b760:	f7ff fd4f 	bl	3418b202 <__lo0bits>
3418b764:	9b01      	ldr	r3, [sp, #4]
3418b766:	3020      	adds	r0, #32
3418b768:	2201      	movs	r2, #1
3418b76a:	6163      	str	r3, [r4, #20]
3418b76c:	e7e8      	b.n	3418b740 <__d2b+0x64>
3418b76e:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418b772:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418b776:	6038      	str	r0, [r7, #0]
3418b778:	6918      	ldr	r0, [r3, #16]
3418b77a:	f7ff fd23 	bl	3418b1c4 <__hi0bits>
3418b77e:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418b782:	e7e5      	b.n	3418b750 <__d2b+0x74>
3418b784:	3418c082 	.word	0x3418c082
3418b788:	3418c093 	.word	0x3418c093

3418b78c <__sfputc_r>:
3418b78c:	6893      	ldr	r3, [r2, #8]
3418b78e:	3b01      	subs	r3, #1
3418b790:	2b00      	cmp	r3, #0
3418b792:	b410      	push	{r4}
3418b794:	6093      	str	r3, [r2, #8]
3418b796:	da08      	bge.n	3418b7aa <__sfputc_r+0x1e>
3418b798:	6994      	ldr	r4, [r2, #24]
3418b79a:	42a3      	cmp	r3, r4
3418b79c:	db01      	blt.n	3418b7a2 <__sfputc_r+0x16>
3418b79e:	290a      	cmp	r1, #10
3418b7a0:	d103      	bne.n	3418b7aa <__sfputc_r+0x1e>
3418b7a2:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b7a6:	f7fe bc61 	b.w	3418a06c <__swbuf_r>
3418b7aa:	6813      	ldr	r3, [r2, #0]
3418b7ac:	1c58      	adds	r0, r3, #1
3418b7ae:	6010      	str	r0, [r2, #0]
3418b7b0:	4608      	mov	r0, r1
3418b7b2:	7019      	strb	r1, [r3, #0]
3418b7b4:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b7b8:	4770      	bx	lr

3418b7ba <__sfputs_r>:
3418b7ba:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b7bc:	4606      	mov	r6, r0
3418b7be:	460f      	mov	r7, r1
3418b7c0:	4614      	mov	r4, r2
3418b7c2:	18d5      	adds	r5, r2, r3
3418b7c4:	42ac      	cmp	r4, r5
3418b7c6:	d101      	bne.n	3418b7cc <__sfputs_r+0x12>
3418b7c8:	2000      	movs	r0, #0
3418b7ca:	e007      	b.n	3418b7dc <__sfputs_r+0x22>
3418b7cc:	463a      	mov	r2, r7
3418b7ce:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b7d2:	4630      	mov	r0, r6
3418b7d4:	f7ff ffda 	bl	3418b78c <__sfputc_r>
3418b7d8:	1c43      	adds	r3, r0, #1
3418b7da:	d1f3      	bne.n	3418b7c4 <__sfputs_r+0xa>
3418b7dc:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418b7e0 <_vfiprintf_r>:
3418b7e0:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418b7e4:	460d      	mov	r5, r1
3418b7e6:	b09c      	sub	sp, #112	@ 0x70
3418b7e8:	4614      	mov	r4, r2
3418b7ea:	461f      	mov	r7, r3
3418b7ec:	4606      	mov	r6, r0
3418b7ee:	b118      	cbz	r0, 3418b7f8 <_vfiprintf_r+0x18>
3418b7f0:	6a03      	ldr	r3, [r0, #32]
3418b7f2:	b90b      	cbnz	r3, 3418b7f8 <_vfiprintf_r+0x18>
3418b7f4:	f7fe fb50 	bl	34189e98 <__sinit>
3418b7f8:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b7fa:	07d9      	lsls	r1, r3, #31
3418b7fc:	d405      	bmi.n	3418b80a <_vfiprintf_r+0x2a>
3418b7fe:	89ab      	ldrh	r3, [r5, #12]
3418b800:	059a      	lsls	r2, r3, #22
3418b802:	d402      	bmi.n	3418b80a <_vfiprintf_r+0x2a>
3418b804:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b806:	f7fe fd40 	bl	3418a28a <__retarget_lock_acquire_recursive>
3418b80a:	89ab      	ldrh	r3, [r5, #12]
3418b80c:	071b      	lsls	r3, r3, #28
3418b80e:	d501      	bpl.n	3418b814 <_vfiprintf_r+0x34>
3418b810:	692b      	ldr	r3, [r5, #16]
3418b812:	b99b      	cbnz	r3, 3418b83c <_vfiprintf_r+0x5c>
3418b814:	4629      	mov	r1, r5
3418b816:	4630      	mov	r0, r6
3418b818:	f7fe fc66 	bl	3418a0e8 <__swsetup_r>
3418b81c:	b170      	cbz	r0, 3418b83c <_vfiprintf_r+0x5c>
3418b81e:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b820:	07dc      	lsls	r4, r3, #31
3418b822:	d504      	bpl.n	3418b82e <_vfiprintf_r+0x4e>
3418b824:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b828:	b01c      	add	sp, #112	@ 0x70
3418b82a:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418b82e:	89ab      	ldrh	r3, [r5, #12]
3418b830:	0598      	lsls	r0, r3, #22
3418b832:	d4f7      	bmi.n	3418b824 <_vfiprintf_r+0x44>
3418b834:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b836:	f7fe fd29 	bl	3418a28c <__retarget_lock_release_recursive>
3418b83a:	e7f3      	b.n	3418b824 <_vfiprintf_r+0x44>
3418b83c:	2300      	movs	r3, #0
3418b83e:	9703      	str	r7, [sp, #12]
3418b840:	f04f 0801 	mov.w	r8, #1
3418b844:	4f6b      	ldr	r7, [pc, #428]	@ (3418b9f4 <_vfiprintf_r+0x214>)
3418b846:	9309      	str	r3, [sp, #36]	@ 0x24
3418b848:	2320      	movs	r3, #32
3418b84a:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418b84e:	2330      	movs	r3, #48	@ 0x30
3418b850:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418b854:	4623      	mov	r3, r4
3418b856:	4699      	mov	r9, r3
3418b858:	f813 2b01 	ldrb.w	r2, [r3], #1
3418b85c:	b10a      	cbz	r2, 3418b862 <_vfiprintf_r+0x82>
3418b85e:	2a25      	cmp	r2, #37	@ 0x25
3418b860:	d1f9      	bne.n	3418b856 <_vfiprintf_r+0x76>
3418b862:	ebb9 0a04 	subs.w	sl, r9, r4
3418b866:	d00b      	beq.n	3418b880 <_vfiprintf_r+0xa0>
3418b868:	4653      	mov	r3, sl
3418b86a:	4622      	mov	r2, r4
3418b86c:	4629      	mov	r1, r5
3418b86e:	4630      	mov	r0, r6
3418b870:	f7ff ffa3 	bl	3418b7ba <__sfputs_r>
3418b874:	3001      	adds	r0, #1
3418b876:	f000 80a4 	beq.w	3418b9c2 <_vfiprintf_r+0x1e2>
3418b87a:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418b87c:	4452      	add	r2, sl
3418b87e:	9209      	str	r2, [sp, #36]	@ 0x24
3418b880:	f899 3000 	ldrb.w	r3, [r9]
3418b884:	2b00      	cmp	r3, #0
3418b886:	f000 809c 	beq.w	3418b9c2 <_vfiprintf_r+0x1e2>
3418b88a:	2300      	movs	r3, #0
3418b88c:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418b890:	f109 0901 	add.w	r9, r9, #1
3418b894:	9304      	str	r3, [sp, #16]
3418b896:	9307      	str	r3, [sp, #28]
3418b898:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418b89c:	931a      	str	r3, [sp, #104]	@ 0x68
3418b89e:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418b8a2:	464c      	mov	r4, r9
3418b8a4:	2205      	movs	r2, #5
3418b8a6:	4853      	ldr	r0, [pc, #332]	@ (3418b9f4 <_vfiprintf_r+0x214>)
3418b8a8:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b8ac:	f7fe fcef 	bl	3418a28e <memchr>
3418b8b0:	9b04      	ldr	r3, [sp, #16]
3418b8b2:	b9d0      	cbnz	r0, 3418b8ea <_vfiprintf_r+0x10a>
3418b8b4:	06d9      	lsls	r1, r3, #27
3418b8b6:	bf44      	itt	mi
3418b8b8:	2220      	movmi	r2, #32
3418b8ba:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b8be:	071a      	lsls	r2, r3, #28
3418b8c0:	bf44      	itt	mi
3418b8c2:	222b      	movmi	r2, #43	@ 0x2b
3418b8c4:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b8c8:	f899 2000 	ldrb.w	r2, [r9]
3418b8cc:	2a2a      	cmp	r2, #42	@ 0x2a
3418b8ce:	d013      	beq.n	3418b8f8 <_vfiprintf_r+0x118>
3418b8d0:	9a07      	ldr	r2, [sp, #28]
3418b8d2:	464c      	mov	r4, r9
3418b8d4:	2000      	movs	r0, #0
3418b8d6:	f04f 0c0a 	mov.w	ip, #10
3418b8da:	4621      	mov	r1, r4
3418b8dc:	f811 3b01 	ldrb.w	r3, [r1], #1
3418b8e0:	3b30      	subs	r3, #48	@ 0x30
3418b8e2:	2b09      	cmp	r3, #9
3418b8e4:	d949      	bls.n	3418b97a <_vfiprintf_r+0x19a>
3418b8e6:	b968      	cbnz	r0, 3418b904 <_vfiprintf_r+0x124>
3418b8e8:	e013      	b.n	3418b912 <_vfiprintf_r+0x132>
3418b8ea:	1bc0      	subs	r0, r0, r7
3418b8ec:	46a1      	mov	r9, r4
3418b8ee:	fa08 f000 	lsl.w	r0, r8, r0
3418b8f2:	4318      	orrs	r0, r3
3418b8f4:	9004      	str	r0, [sp, #16]
3418b8f6:	e7d4      	b.n	3418b8a2 <_vfiprintf_r+0xc2>
3418b8f8:	9a03      	ldr	r2, [sp, #12]
3418b8fa:	1d11      	adds	r1, r2, #4
3418b8fc:	6812      	ldr	r2, [r2, #0]
3418b8fe:	2a00      	cmp	r2, #0
3418b900:	9103      	str	r1, [sp, #12]
3418b902:	db01      	blt.n	3418b908 <_vfiprintf_r+0x128>
3418b904:	9207      	str	r2, [sp, #28]
3418b906:	e004      	b.n	3418b912 <_vfiprintf_r+0x132>
3418b908:	4252      	negs	r2, r2
3418b90a:	f043 0302 	orr.w	r3, r3, #2
3418b90e:	9207      	str	r2, [sp, #28]
3418b910:	9304      	str	r3, [sp, #16]
3418b912:	7823      	ldrb	r3, [r4, #0]
3418b914:	2b2e      	cmp	r3, #46	@ 0x2e
3418b916:	d10a      	bne.n	3418b92e <_vfiprintf_r+0x14e>
3418b918:	7863      	ldrb	r3, [r4, #1]
3418b91a:	2b2a      	cmp	r3, #42	@ 0x2a
3418b91c:	d132      	bne.n	3418b984 <_vfiprintf_r+0x1a4>
3418b91e:	9b03      	ldr	r3, [sp, #12]
3418b920:	3402      	adds	r4, #2
3418b922:	1d1a      	adds	r2, r3, #4
3418b924:	681b      	ldr	r3, [r3, #0]
3418b926:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418b92a:	9203      	str	r2, [sp, #12]
3418b92c:	9305      	str	r3, [sp, #20]
3418b92e:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418ba04 <_vfiprintf_r+0x224>
3418b932:	2203      	movs	r2, #3
3418b934:	7821      	ldrb	r1, [r4, #0]
3418b936:	4648      	mov	r0, r9
3418b938:	f7fe fca9 	bl	3418a28e <memchr>
3418b93c:	b138      	cbz	r0, 3418b94e <_vfiprintf_r+0x16e>
3418b93e:	eba0 0009 	sub.w	r0, r0, r9
3418b942:	2240      	movs	r2, #64	@ 0x40
3418b944:	9b04      	ldr	r3, [sp, #16]
3418b946:	3401      	adds	r4, #1
3418b948:	4082      	lsls	r2, r0
3418b94a:	4313      	orrs	r3, r2
3418b94c:	9304      	str	r3, [sp, #16]
3418b94e:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b952:	2206      	movs	r2, #6
3418b954:	4828      	ldr	r0, [pc, #160]	@ (3418b9f8 <_vfiprintf_r+0x218>)
3418b956:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418b95a:	f7fe fc98 	bl	3418a28e <memchr>
3418b95e:	2800      	cmp	r0, #0
3418b960:	d03e      	beq.n	3418b9e0 <_vfiprintf_r+0x200>
3418b962:	4826      	ldr	r0, [pc, #152]	@ (3418b9fc <_vfiprintf_r+0x21c>)
3418b964:	bb18      	cbnz	r0, 3418b9ae <_vfiprintf_r+0x1ce>
3418b966:	9b03      	ldr	r3, [sp, #12]
3418b968:	3307      	adds	r3, #7
3418b96a:	f023 0307 	bic.w	r3, r3, #7
3418b96e:	3308      	adds	r3, #8
3418b970:	9303      	str	r3, [sp, #12]
3418b972:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b974:	4403      	add	r3, r0
3418b976:	9309      	str	r3, [sp, #36]	@ 0x24
3418b978:	e76c      	b.n	3418b854 <_vfiprintf_r+0x74>
3418b97a:	fb0c 3202 	mla	r2, ip, r2, r3
3418b97e:	460c      	mov	r4, r1
3418b980:	2001      	movs	r0, #1
3418b982:	e7aa      	b.n	3418b8da <_vfiprintf_r+0xfa>
3418b984:	2300      	movs	r3, #0
3418b986:	3401      	adds	r4, #1
3418b988:	f04f 0c0a 	mov.w	ip, #10
3418b98c:	4619      	mov	r1, r3
3418b98e:	9305      	str	r3, [sp, #20]
3418b990:	4620      	mov	r0, r4
3418b992:	f810 2b01 	ldrb.w	r2, [r0], #1
3418b996:	3a30      	subs	r2, #48	@ 0x30
3418b998:	2a09      	cmp	r2, #9
3418b99a:	d903      	bls.n	3418b9a4 <_vfiprintf_r+0x1c4>
3418b99c:	2b00      	cmp	r3, #0
3418b99e:	d0c6      	beq.n	3418b92e <_vfiprintf_r+0x14e>
3418b9a0:	9105      	str	r1, [sp, #20]
3418b9a2:	e7c4      	b.n	3418b92e <_vfiprintf_r+0x14e>
3418b9a4:	fb0c 2101 	mla	r1, ip, r1, r2
3418b9a8:	4604      	mov	r4, r0
3418b9aa:	2301      	movs	r3, #1
3418b9ac:	e7f0      	b.n	3418b990 <_vfiprintf_r+0x1b0>
3418b9ae:	ab03      	add	r3, sp, #12
3418b9b0:	462a      	mov	r2, r5
3418b9b2:	a904      	add	r1, sp, #16
3418b9b4:	4630      	mov	r0, r6
3418b9b6:	9300      	str	r3, [sp, #0]
3418b9b8:	4b11      	ldr	r3, [pc, #68]	@ (3418ba00 <_vfiprintf_r+0x220>)
3418b9ba:	f7fd fe2d 	bl	34189618 <_printf_float>
3418b9be:	1c43      	adds	r3, r0, #1
3418b9c0:	d1d7      	bne.n	3418b972 <_vfiprintf_r+0x192>
3418b9c2:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b9c4:	07d9      	lsls	r1, r3, #31
3418b9c6:	d405      	bmi.n	3418b9d4 <_vfiprintf_r+0x1f4>
3418b9c8:	89ab      	ldrh	r3, [r5, #12]
3418b9ca:	059a      	lsls	r2, r3, #22
3418b9cc:	d402      	bmi.n	3418b9d4 <_vfiprintf_r+0x1f4>
3418b9ce:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b9d0:	f7fe fc5c 	bl	3418a28c <__retarget_lock_release_recursive>
3418b9d4:	89ab      	ldrh	r3, [r5, #12]
3418b9d6:	065b      	lsls	r3, r3, #25
3418b9d8:	f53f af24 	bmi.w	3418b824 <_vfiprintf_r+0x44>
3418b9dc:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418b9de:	e723      	b.n	3418b828 <_vfiprintf_r+0x48>
3418b9e0:	ab03      	add	r3, sp, #12
3418b9e2:	462a      	mov	r2, r5
3418b9e4:	a904      	add	r1, sp, #16
3418b9e6:	4630      	mov	r0, r6
3418b9e8:	9300      	str	r3, [sp, #0]
3418b9ea:	4b05      	ldr	r3, [pc, #20]	@ (3418ba00 <_vfiprintf_r+0x220>)
3418b9ec:	f7fe f8a0 	bl	34189b30 <_printf_i>
3418b9f0:	e7e5      	b.n	3418b9be <_vfiprintf_r+0x1de>
3418b9f2:	bf00      	nop
3418b9f4:	3418c0ec 	.word	0x3418c0ec
3418b9f8:	3418c0f6 	.word	0x3418c0f6
3418b9fc:	34189619 	.word	0x34189619
3418ba00:	3418b7bb 	.word	0x3418b7bb
3418ba04:	3418c0f2 	.word	0x3418c0f2

3418ba08 <__sflush_r>:
3418ba08:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418ba0c:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418ba10:	0716      	lsls	r6, r2, #28
3418ba12:	4605      	mov	r5, r0
3418ba14:	460c      	mov	r4, r1
3418ba16:	d451      	bmi.n	3418babc <__sflush_r+0xb4>
3418ba18:	684b      	ldr	r3, [r1, #4]
3418ba1a:	2b00      	cmp	r3, #0
3418ba1c:	dc02      	bgt.n	3418ba24 <__sflush_r+0x1c>
3418ba1e:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418ba20:	2b00      	cmp	r3, #0
3418ba22:	dd49      	ble.n	3418bab8 <__sflush_r+0xb0>
3418ba24:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418ba26:	2e00      	cmp	r6, #0
3418ba28:	d046      	beq.n	3418bab8 <__sflush_r+0xb0>
3418ba2a:	2300      	movs	r3, #0
3418ba2c:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418ba30:	682f      	ldr	r7, [r5, #0]
3418ba32:	602b      	str	r3, [r5, #0]
3418ba34:	d031      	beq.n	3418ba9a <__sflush_r+0x92>
3418ba36:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418ba38:	89a3      	ldrh	r3, [r4, #12]
3418ba3a:	0759      	lsls	r1, r3, #29
3418ba3c:	d505      	bpl.n	3418ba4a <__sflush_r+0x42>
3418ba3e:	6863      	ldr	r3, [r4, #4]
3418ba40:	1ad2      	subs	r2, r2, r3
3418ba42:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418ba44:	b10b      	cbz	r3, 3418ba4a <__sflush_r+0x42>
3418ba46:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418ba48:	1ad2      	subs	r2, r2, r3
3418ba4a:	2300      	movs	r3, #0
3418ba4c:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418ba4e:	6a21      	ldr	r1, [r4, #32]
3418ba50:	4628      	mov	r0, r5
3418ba52:	47b0      	blx	r6
3418ba54:	1c42      	adds	r2, r0, #1
3418ba56:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418ba5a:	d106      	bne.n	3418ba6a <__sflush_r+0x62>
3418ba5c:	6829      	ldr	r1, [r5, #0]
3418ba5e:	291d      	cmp	r1, #29
3418ba60:	d845      	bhi.n	3418baee <__sflush_r+0xe6>
3418ba62:	4a28      	ldr	r2, [pc, #160]	@ (3418bb04 <__sflush_r+0xfc>)
3418ba64:	40ca      	lsrs	r2, r1
3418ba66:	07d6      	lsls	r6, r2, #31
3418ba68:	d541      	bpl.n	3418baee <__sflush_r+0xe6>
3418ba6a:	2200      	movs	r2, #0
3418ba6c:	04d9      	lsls	r1, r3, #19
3418ba6e:	6062      	str	r2, [r4, #4]
3418ba70:	6922      	ldr	r2, [r4, #16]
3418ba72:	6022      	str	r2, [r4, #0]
3418ba74:	d504      	bpl.n	3418ba80 <__sflush_r+0x78>
3418ba76:	1c42      	adds	r2, r0, #1
3418ba78:	d101      	bne.n	3418ba7e <__sflush_r+0x76>
3418ba7a:	682b      	ldr	r3, [r5, #0]
3418ba7c:	b903      	cbnz	r3, 3418ba80 <__sflush_r+0x78>
3418ba7e:	6560      	str	r0, [r4, #84]	@ 0x54
3418ba80:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418ba82:	602f      	str	r7, [r5, #0]
3418ba84:	b1c1      	cbz	r1, 3418bab8 <__sflush_r+0xb0>
3418ba86:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418ba8a:	4299      	cmp	r1, r3
3418ba8c:	d002      	beq.n	3418ba94 <__sflush_r+0x8c>
3418ba8e:	4628      	mov	r0, r5
3418ba90:	f7ff f9f0 	bl	3418ae74 <_free_r>
3418ba94:	2300      	movs	r3, #0
3418ba96:	6363      	str	r3, [r4, #52]	@ 0x34
3418ba98:	e00e      	b.n	3418bab8 <__sflush_r+0xb0>
3418ba9a:	2301      	movs	r3, #1
3418ba9c:	6a21      	ldr	r1, [r4, #32]
3418ba9e:	4628      	mov	r0, r5
3418baa0:	47b0      	blx	r6
3418baa2:	4602      	mov	r2, r0
3418baa4:	1c50      	adds	r0, r2, #1
3418baa6:	d1c7      	bne.n	3418ba38 <__sflush_r+0x30>
3418baa8:	682b      	ldr	r3, [r5, #0]
3418baaa:	2b00      	cmp	r3, #0
3418baac:	d0c4      	beq.n	3418ba38 <__sflush_r+0x30>
3418baae:	2b1d      	cmp	r3, #29
3418bab0:	d001      	beq.n	3418bab6 <__sflush_r+0xae>
3418bab2:	2b16      	cmp	r3, #22
3418bab4:	d119      	bne.n	3418baea <__sflush_r+0xe2>
3418bab6:	602f      	str	r7, [r5, #0]
3418bab8:	2000      	movs	r0, #0
3418baba:	e01d      	b.n	3418baf8 <__sflush_r+0xf0>
3418babc:	690f      	ldr	r7, [r1, #16]
3418babe:	2f00      	cmp	r7, #0
3418bac0:	d0fa      	beq.n	3418bab8 <__sflush_r+0xb0>
3418bac2:	0793      	lsls	r3, r2, #30
3418bac4:	680e      	ldr	r6, [r1, #0]
3418bac6:	600f      	str	r7, [r1, #0]
3418bac8:	bf0c      	ite	eq
3418baca:	694b      	ldreq	r3, [r1, #20]
3418bacc:	2300      	movne	r3, #0
3418bace:	eba6 0807 	sub.w	r8, r6, r7
3418bad2:	608b      	str	r3, [r1, #8]
3418bad4:	f1b8 0f00 	cmp.w	r8, #0
3418bad8:	ddee      	ble.n	3418bab8 <__sflush_r+0xb0>
3418bada:	4643      	mov	r3, r8
3418badc:	463a      	mov	r2, r7
3418bade:	6a21      	ldr	r1, [r4, #32]
3418bae0:	4628      	mov	r0, r5
3418bae2:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418bae4:	47b0      	blx	r6
3418bae6:	2800      	cmp	r0, #0
3418bae8:	dc08      	bgt.n	3418bafc <__sflush_r+0xf4>
3418baea:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418baee:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418baf2:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418baf6:	81a3      	strh	r3, [r4, #12]
3418baf8:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418bafc:	4407      	add	r7, r0
3418bafe:	eba8 0800 	sub.w	r8, r8, r0
3418bb02:	e7e7      	b.n	3418bad4 <__sflush_r+0xcc>
3418bb04:	20400001 	.word	0x20400001

3418bb08 <_fflush_r>:
3418bb08:	b538      	push	{r3, r4, r5, lr}
3418bb0a:	690b      	ldr	r3, [r1, #16]
3418bb0c:	4605      	mov	r5, r0
3418bb0e:	460c      	mov	r4, r1
3418bb10:	b913      	cbnz	r3, 3418bb18 <_fflush_r+0x10>
3418bb12:	2500      	movs	r5, #0
3418bb14:	4628      	mov	r0, r5
3418bb16:	bd38      	pop	{r3, r4, r5, pc}
3418bb18:	b118      	cbz	r0, 3418bb22 <_fflush_r+0x1a>
3418bb1a:	6a03      	ldr	r3, [r0, #32]
3418bb1c:	b90b      	cbnz	r3, 3418bb22 <_fflush_r+0x1a>
3418bb1e:	f7fe f9bb 	bl	34189e98 <__sinit>
3418bb22:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418bb26:	2b00      	cmp	r3, #0
3418bb28:	d0f3      	beq.n	3418bb12 <_fflush_r+0xa>
3418bb2a:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418bb2c:	07d0      	lsls	r0, r2, #31
3418bb2e:	d404      	bmi.n	3418bb3a <_fflush_r+0x32>
3418bb30:	0599      	lsls	r1, r3, #22
3418bb32:	d402      	bmi.n	3418bb3a <_fflush_r+0x32>
3418bb34:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418bb36:	f7fe fba8 	bl	3418a28a <__retarget_lock_acquire_recursive>
3418bb3a:	4628      	mov	r0, r5
3418bb3c:	4621      	mov	r1, r4
3418bb3e:	f7ff ff63 	bl	3418ba08 <__sflush_r>
3418bb42:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418bb44:	4605      	mov	r5, r0
3418bb46:	07da      	lsls	r2, r3, #31
3418bb48:	d4e4      	bmi.n	3418bb14 <_fflush_r+0xc>
3418bb4a:	89a3      	ldrh	r3, [r4, #12]
3418bb4c:	059b      	lsls	r3, r3, #22
3418bb4e:	d4e1      	bmi.n	3418bb14 <_fflush_r+0xc>
3418bb50:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418bb52:	f7fe fb9b 	bl	3418a28c <__retarget_lock_release_recursive>
3418bb56:	e7dd      	b.n	3418bb14 <_fflush_r+0xc>

3418bb58 <__swhatbuf_r>:
3418bb58:	b570      	push	{r4, r5, r6, lr}
3418bb5a:	460c      	mov	r4, r1
3418bb5c:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418bb60:	b096      	sub	sp, #88	@ 0x58
3418bb62:	4615      	mov	r5, r2
3418bb64:	2900      	cmp	r1, #0
3418bb66:	461e      	mov	r6, r3
3418bb68:	da0a      	bge.n	3418bb80 <__swhatbuf_r+0x28>
3418bb6a:	89a1      	ldrh	r1, [r4, #12]
3418bb6c:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418bb70:	d113      	bne.n	3418bb9a <__swhatbuf_r+0x42>
3418bb72:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418bb76:	2000      	movs	r0, #0
3418bb78:	6031      	str	r1, [r6, #0]
3418bb7a:	602a      	str	r2, [r5, #0]
3418bb7c:	b016      	add	sp, #88	@ 0x58
3418bb7e:	bd70      	pop	{r4, r5, r6, pc}
3418bb80:	466a      	mov	r2, sp
3418bb82:	f000 f847 	bl	3418bc14 <_fstat_r>
3418bb86:	2800      	cmp	r0, #0
3418bb88:	dbef      	blt.n	3418bb6a <__swhatbuf_r+0x12>
3418bb8a:	9901      	ldr	r1, [sp, #4]
3418bb8c:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418bb90:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418bb94:	4259      	negs	r1, r3
3418bb96:	4159      	adcs	r1, r3
3418bb98:	e7eb      	b.n	3418bb72 <__swhatbuf_r+0x1a>
3418bb9a:	2100      	movs	r1, #0
3418bb9c:	2240      	movs	r2, #64	@ 0x40
3418bb9e:	e7ea      	b.n	3418bb76 <__swhatbuf_r+0x1e>

3418bba0 <__smakebuf_r>:
3418bba0:	898b      	ldrh	r3, [r1, #12]
3418bba2:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418bba4:	079e      	lsls	r6, r3, #30
3418bba6:	4605      	mov	r5, r0
3418bba8:	460c      	mov	r4, r1
3418bbaa:	d507      	bpl.n	3418bbbc <__smakebuf_r+0x1c>
3418bbac:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418bbb0:	6023      	str	r3, [r4, #0]
3418bbb2:	6123      	str	r3, [r4, #16]
3418bbb4:	2301      	movs	r3, #1
3418bbb6:	6163      	str	r3, [r4, #20]
3418bbb8:	b002      	add	sp, #8
3418bbba:	bd70      	pop	{r4, r5, r6, pc}
3418bbbc:	ab01      	add	r3, sp, #4
3418bbbe:	466a      	mov	r2, sp
3418bbc0:	f7ff ffca 	bl	3418bb58 <__swhatbuf_r>
3418bbc4:	9e00      	ldr	r6, [sp, #0]
3418bbc6:	4628      	mov	r0, r5
3418bbc8:	4631      	mov	r1, r6
3418bbca:	f7ff f9c7 	bl	3418af5c <_malloc_r>
3418bbce:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418bbd2:	b938      	cbnz	r0, 3418bbe4 <__smakebuf_r+0x44>
3418bbd4:	059a      	lsls	r2, r3, #22
3418bbd6:	d4ef      	bmi.n	3418bbb8 <__smakebuf_r+0x18>
3418bbd8:	f023 0303 	bic.w	r3, r3, #3
3418bbdc:	f043 0302 	orr.w	r3, r3, #2
3418bbe0:	81a3      	strh	r3, [r4, #12]
3418bbe2:	e7e3      	b.n	3418bbac <__smakebuf_r+0xc>
3418bbe4:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418bbe8:	6020      	str	r0, [r4, #0]
3418bbea:	81a3      	strh	r3, [r4, #12]
3418bbec:	9b01      	ldr	r3, [sp, #4]
3418bbee:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418bbf2:	2b00      	cmp	r3, #0
3418bbf4:	d0e0      	beq.n	3418bbb8 <__smakebuf_r+0x18>
3418bbf6:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418bbfa:	4628      	mov	r0, r5
3418bbfc:	f000 f81c 	bl	3418bc38 <_isatty_r>
3418bc00:	2800      	cmp	r0, #0
3418bc02:	d0d9      	beq.n	3418bbb8 <__smakebuf_r+0x18>
3418bc04:	89a3      	ldrh	r3, [r4, #12]
3418bc06:	f023 0303 	bic.w	r3, r3, #3
3418bc0a:	f043 0301 	orr.w	r3, r3, #1
3418bc0e:	81a3      	strh	r3, [r4, #12]
3418bc10:	e7d2      	b.n	3418bbb8 <__smakebuf_r+0x18>
	...

3418bc14 <_fstat_r>:
3418bc14:	b538      	push	{r3, r4, r5, lr}
3418bc16:	2300      	movs	r3, #0
3418bc18:	4d06      	ldr	r5, [pc, #24]	@ (3418bc34 <_fstat_r+0x20>)
3418bc1a:	4604      	mov	r4, r0
3418bc1c:	4608      	mov	r0, r1
3418bc1e:	4611      	mov	r1, r2
3418bc20:	602b      	str	r3, [r5, #0]
3418bc22:	f7fc fedf 	bl	341889e4 <_fstat>
3418bc26:	1c43      	adds	r3, r0, #1
3418bc28:	d102      	bne.n	3418bc30 <_fstat_r+0x1c>
3418bc2a:	682b      	ldr	r3, [r5, #0]
3418bc2c:	b103      	cbz	r3, 3418bc30 <_fstat_r+0x1c>
3418bc2e:	6023      	str	r3, [r4, #0]
3418bc30:	bd38      	pop	{r3, r4, r5, pc}
3418bc32:	bf00      	nop
3418bc34:	341c5294 	.word	0x341c5294

3418bc38 <_isatty_r>:
3418bc38:	b538      	push	{r3, r4, r5, lr}
3418bc3a:	2300      	movs	r3, #0
3418bc3c:	4d05      	ldr	r5, [pc, #20]	@ (3418bc54 <_isatty_r+0x1c>)
3418bc3e:	4604      	mov	r4, r0
3418bc40:	4608      	mov	r0, r1
3418bc42:	602b      	str	r3, [r5, #0]
3418bc44:	f7fc fed4 	bl	341889f0 <_isatty>
3418bc48:	1c43      	adds	r3, r0, #1
3418bc4a:	d102      	bne.n	3418bc52 <_isatty_r+0x1a>
3418bc4c:	682b      	ldr	r3, [r5, #0]
3418bc4e:	b103      	cbz	r3, 3418bc52 <_isatty_r+0x1a>
3418bc50:	6023      	str	r3, [r4, #0]
3418bc52:	bd38      	pop	{r3, r4, r5, pc}
3418bc54:	341c5294 	.word	0x341c5294

3418bc58 <_sbrk_r>:
3418bc58:	b538      	push	{r3, r4, r5, lr}
3418bc5a:	2300      	movs	r3, #0
3418bc5c:	4d05      	ldr	r5, [pc, #20]	@ (3418bc74 <_sbrk_r+0x1c>)
3418bc5e:	4604      	mov	r4, r0
3418bc60:	4608      	mov	r0, r1
3418bc62:	602b      	str	r3, [r5, #0]
3418bc64:	f7fc fec8 	bl	341889f8 <_sbrk>
3418bc68:	1c43      	adds	r3, r0, #1
3418bc6a:	d102      	bne.n	3418bc72 <_sbrk_r+0x1a>
3418bc6c:	682b      	ldr	r3, [r5, #0]
3418bc6e:	b103      	cbz	r3, 3418bc72 <_sbrk_r+0x1a>
3418bc70:	6023      	str	r3, [r4, #0]
3418bc72:	bd38      	pop	{r3, r4, r5, pc}
3418bc74:	341c5294 	.word	0x341c5294

3418bc78 <__assert_func>:
3418bc78:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418bc7a:	4614      	mov	r4, r2
3418bc7c:	461a      	mov	r2, r3
3418bc7e:	4b09      	ldr	r3, [pc, #36]	@ (3418bca4 <__assert_func+0x2c>)
3418bc80:	4605      	mov	r5, r0
3418bc82:	681b      	ldr	r3, [r3, #0]
3418bc84:	68d8      	ldr	r0, [r3, #12]
3418bc86:	b14c      	cbz	r4, 3418bc9c <__assert_func+0x24>
3418bc88:	4b07      	ldr	r3, [pc, #28]	@ (3418bca8 <__assert_func+0x30>)
3418bc8a:	9100      	str	r1, [sp, #0]
3418bc8c:	4907      	ldr	r1, [pc, #28]	@ (3418bcac <__assert_func+0x34>)
3418bc8e:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418bc92:	462b      	mov	r3, r5
3418bc94:	f000 f842 	bl	3418bd1c <fiprintf>
3418bc98:	f000 f852 	bl	3418bd40 <abort>
3418bc9c:	4b04      	ldr	r3, [pc, #16]	@ (3418bcb0 <__assert_func+0x38>)
3418bc9e:	461c      	mov	r4, r3
3418bca0:	e7f3      	b.n	3418bc8a <__assert_func+0x12>
3418bca2:	bf00      	nop
3418bca4:	341c0378 	.word	0x341c0378
3418bca8:	3418c107 	.word	0x3418c107
3418bcac:	3418c114 	.word	0x3418c114
3418bcb0:	3418c142 	.word	0x3418c142

3418bcb4 <_calloc_r>:
3418bcb4:	b570      	push	{r4, r5, r6, lr}
3418bcb6:	fba1 5402 	umull	r5, r4, r1, r2
3418bcba:	b934      	cbnz	r4, 3418bcca <_calloc_r+0x16>
3418bcbc:	4629      	mov	r1, r5
3418bcbe:	f7ff f94d 	bl	3418af5c <_malloc_r>
3418bcc2:	4606      	mov	r6, r0
3418bcc4:	b928      	cbnz	r0, 3418bcd2 <_calloc_r+0x1e>
3418bcc6:	4630      	mov	r0, r6
3418bcc8:	bd70      	pop	{r4, r5, r6, pc}
3418bcca:	220c      	movs	r2, #12
3418bccc:	2600      	movs	r6, #0
3418bcce:	6002      	str	r2, [r0, #0]
3418bcd0:	e7f9      	b.n	3418bcc6 <_calloc_r+0x12>
3418bcd2:	462a      	mov	r2, r5
3418bcd4:	4621      	mov	r1, r4
3418bcd6:	f7fe fa5b 	bl	3418a190 <memset>
3418bcda:	e7f4      	b.n	3418bcc6 <_calloc_r+0x12>

3418bcdc <__ascii_mbtowc>:
3418bcdc:	b082      	sub	sp, #8
3418bcde:	b901      	cbnz	r1, 3418bce2 <__ascii_mbtowc+0x6>
3418bce0:	a901      	add	r1, sp, #4
3418bce2:	b142      	cbz	r2, 3418bcf6 <__ascii_mbtowc+0x1a>
3418bce4:	b14b      	cbz	r3, 3418bcfa <__ascii_mbtowc+0x1e>
3418bce6:	7813      	ldrb	r3, [r2, #0]
3418bce8:	600b      	str	r3, [r1, #0]
3418bcea:	7812      	ldrb	r2, [r2, #0]
3418bcec:	1e10      	subs	r0, r2, #0
3418bcee:	bf18      	it	ne
3418bcf0:	2001      	movne	r0, #1
3418bcf2:	b002      	add	sp, #8
3418bcf4:	4770      	bx	lr
3418bcf6:	4610      	mov	r0, r2
3418bcf8:	e7fb      	b.n	3418bcf2 <__ascii_mbtowc+0x16>
3418bcfa:	f06f 0001 	mvn.w	r0, #1
3418bcfe:	e7f8      	b.n	3418bcf2 <__ascii_mbtowc+0x16>

3418bd00 <__ascii_wctomb>:
3418bd00:	4603      	mov	r3, r0
3418bd02:	4608      	mov	r0, r1
3418bd04:	b141      	cbz	r1, 3418bd18 <__ascii_wctomb+0x18>
3418bd06:	2aff      	cmp	r2, #255	@ 0xff
3418bd08:	d904      	bls.n	3418bd14 <__ascii_wctomb+0x14>
3418bd0a:	228a      	movs	r2, #138	@ 0x8a
3418bd0c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bd10:	601a      	str	r2, [r3, #0]
3418bd12:	4770      	bx	lr
3418bd14:	2001      	movs	r0, #1
3418bd16:	700a      	strb	r2, [r1, #0]
3418bd18:	4770      	bx	lr
	...

3418bd1c <fiprintf>:
3418bd1c:	b40e      	push	{r1, r2, r3}
3418bd1e:	b503      	push	{r0, r1, lr}
3418bd20:	ab03      	add	r3, sp, #12
3418bd22:	4601      	mov	r1, r0
3418bd24:	4805      	ldr	r0, [pc, #20]	@ (3418bd3c <fiprintf+0x20>)
3418bd26:	f853 2b04 	ldr.w	r2, [r3], #4
3418bd2a:	6800      	ldr	r0, [r0, #0]
3418bd2c:	9301      	str	r3, [sp, #4]
3418bd2e:	f7ff fd57 	bl	3418b7e0 <_vfiprintf_r>
3418bd32:	b002      	add	sp, #8
3418bd34:	f85d eb04 	ldr.w	lr, [sp], #4
3418bd38:	b003      	add	sp, #12
3418bd3a:	4770      	bx	lr
3418bd3c:	341c0378 	.word	0x341c0378

3418bd40 <abort>:
3418bd40:	2006      	movs	r0, #6
3418bd42:	b508      	push	{r3, lr}
3418bd44:	f000 f82c 	bl	3418bda0 <raise>
3418bd48:	2001      	movs	r0, #1
3418bd4a:	f7fc fe25 	bl	34188998 <_exit>

3418bd4e <_raise_r>:
3418bd4e:	291f      	cmp	r1, #31
3418bd50:	b538      	push	{r3, r4, r5, lr}
3418bd52:	4605      	mov	r5, r0
3418bd54:	460c      	mov	r4, r1
3418bd56:	d904      	bls.n	3418bd62 <_raise_r+0x14>
3418bd58:	2316      	movs	r3, #22
3418bd5a:	6003      	str	r3, [r0, #0]
3418bd5c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bd60:	bd38      	pop	{r3, r4, r5, pc}
3418bd62:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418bd64:	b112      	cbz	r2, 3418bd6c <_raise_r+0x1e>
3418bd66:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418bd6a:	b94b      	cbnz	r3, 3418bd80 <_raise_r+0x32>
3418bd6c:	4628      	mov	r0, r5
3418bd6e:	f000 f831 	bl	3418bdd4 <_getpid_r>
3418bd72:	4622      	mov	r2, r4
3418bd74:	4601      	mov	r1, r0
3418bd76:	4628      	mov	r0, r5
3418bd78:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418bd7c:	f000 b818 	b.w	3418bdb0 <_kill_r>
3418bd80:	2b01      	cmp	r3, #1
3418bd82:	d00a      	beq.n	3418bd9a <_raise_r+0x4c>
3418bd84:	1c59      	adds	r1, r3, #1
3418bd86:	d103      	bne.n	3418bd90 <_raise_r+0x42>
3418bd88:	2316      	movs	r3, #22
3418bd8a:	6003      	str	r3, [r0, #0]
3418bd8c:	2001      	movs	r0, #1
3418bd8e:	e7e7      	b.n	3418bd60 <_raise_r+0x12>
3418bd90:	2100      	movs	r1, #0
3418bd92:	4620      	mov	r0, r4
3418bd94:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418bd98:	4798      	blx	r3
3418bd9a:	2000      	movs	r0, #0
3418bd9c:	e7e0      	b.n	3418bd60 <_raise_r+0x12>
	...

3418bda0 <raise>:
3418bda0:	4b02      	ldr	r3, [pc, #8]	@ (3418bdac <raise+0xc>)
3418bda2:	4601      	mov	r1, r0
3418bda4:	6818      	ldr	r0, [r3, #0]
3418bda6:	f7ff bfd2 	b.w	3418bd4e <_raise_r>
3418bdaa:	bf00      	nop
3418bdac:	341c0378 	.word	0x341c0378

3418bdb0 <_kill_r>:
3418bdb0:	b538      	push	{r3, r4, r5, lr}
3418bdb2:	2300      	movs	r3, #0
3418bdb4:	4d06      	ldr	r5, [pc, #24]	@ (3418bdd0 <_kill_r+0x20>)
3418bdb6:	4604      	mov	r4, r0
3418bdb8:	4608      	mov	r0, r1
3418bdba:	4611      	mov	r1, r2
3418bdbc:	602b      	str	r3, [r5, #0]
3418bdbe:	f7fc fde1 	bl	34188984 <_kill>
3418bdc2:	1c43      	adds	r3, r0, #1
3418bdc4:	d102      	bne.n	3418bdcc <_kill_r+0x1c>
3418bdc6:	682b      	ldr	r3, [r5, #0]
3418bdc8:	b103      	cbz	r3, 3418bdcc <_kill_r+0x1c>
3418bdca:	6023      	str	r3, [r4, #0]
3418bdcc:	bd38      	pop	{r3, r4, r5, pc}
3418bdce:	bf00      	nop
3418bdd0:	341c5294 	.word	0x341c5294

3418bdd4 <_getpid_r>:
3418bdd4:	f7fc bdd4 	b.w	34188980 <_getpid>

3418bdd8 <_init>:
3418bdd8:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418bdda:	bf00      	nop
3418bddc:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418bdde:	bc08      	pop	{r3}
3418bde0:	469e      	mov	lr, r3
3418bde2:	4770      	bx	lr

3418bde4 <_fini>:
3418bde4:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418bde6:	bf00      	nop
3418bde8:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418bdea:	bc08      	pop	{r3}
3418bdec:	469e      	mov	lr, r3
3418bdee:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

3418c8a0 <SECURE_SystemCoreClockUpdate>:
3418c8a0:	e97f e97f 	sg
3418c8a4:	f7fc ba78 	b.w	34188d98 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
