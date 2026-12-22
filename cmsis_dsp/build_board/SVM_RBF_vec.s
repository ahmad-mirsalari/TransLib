
build_board/SVM_RBF.elf:     file format elf32-littlearm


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
34180768:	341d43e8 	.word	0x341d43e8
3418076c:	00000000 	.word	0x00000000
34180770:	3418be50 	.word	0x3418be50

34180774 <frame_dummy>:
34180774:	b508      	push	{r3, lr}
34180776:	4b03      	ldr	r3, [pc, #12]	@ (34180784 <frame_dummy+0x10>)
34180778:	b11b      	cbz	r3, 34180782 <frame_dummy+0xe>
3418077a:	4903      	ldr	r1, [pc, #12]	@ (34180788 <frame_dummy+0x14>)
3418077c:	4803      	ldr	r0, [pc, #12]	@ (3418078c <frame_dummy+0x18>)
3418077e:	f3af 8000 	nop.w
34180782:	bd08      	pop	{r3, pc}
34180784:	00000000 	.word	0x00000000
34180788:	341d43ec 	.word	0x341d43ec
3418078c:	3418be50 	.word	0x3418be50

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
34180b58:	f009 fa10 	bl	34189f7c <iprintf>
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
34180c78:	f009 f980 	bl	34189f7c <iprintf>
34180c7c:	f8d9 300c 	ldr.w	r3, [r9, #12]
34180c80:	2b00      	cmp	r3, #0
34180c82:	f040 80b9 	bne.w	34180df8 <cmsis_bench_run_all+0x2d8>
34180c86:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180c8a:	ed8d 9b00 	vstr	d9, [sp]
34180c8e:	ec53 2b17 	vmov	r2, r3, d7
34180c92:	4872      	ldr	r0, [pc, #456]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180c94:	f009 f972 	bl	34189f7c <iprintf>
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
34180dd4:	f009 f8d2 	bl	34189f7c <iprintf>
34180dd8:	f8d8 300c 	ldr.w	r3, [r8, #12]
34180ddc:	b18b      	cbz	r3, 34180e02 <cmsis_bench_run_all+0x2e2>
34180dde:	4629      	mov	r1, r5
34180de0:	4821      	ldr	r0, [pc, #132]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180de2:	f009 f8cb 	bl	34189f7c <iprintf>
34180de6:	4b21      	ldr	r3, [pc, #132]	@ (34180e6c <cmsis_bench_run_all+0x34c>)
34180de8:	459b      	cmp	fp, r3
34180dea:	f47f af59 	bne.w	34180ca0 <cmsis_bench_run_all+0x180>
34180dee:	b00b      	add	sp, #44	@ 0x2c
34180df0:	ecbd 8b08 	vpop	{d8-d11}
34180df4:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34180df8:	4629      	mov	r1, r5
34180dfa:	481b      	ldr	r0, [pc, #108]	@ (34180e68 <cmsis_bench_run_all+0x348>)
34180dfc:	f009 f8be 	bl	34189f7c <iprintf>
34180e00:	e74a      	b.n	34180c98 <cmsis_bench_run_all+0x178>
34180e02:	ee88 7b0b 	vdiv.f64	d7, d8, d11
34180e06:	ed8d 9b00 	vstr	d9, [sp]
34180e0a:	ec53 2b17 	vmov	r2, r3, d7
34180e0e:	4813      	ldr	r0, [pc, #76]	@ (34180e5c <cmsis_bench_run_all+0x33c>)
34180e10:	f009 f8b4 	bl	34189f7c <iprintf>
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
34180e48:	3418be68 	.word	0x3418be68
34180e4c:	3418be70 	.word	0x3418be70
34180e50:	51eb851f 	.word	0x51eb851f
34180e54:	c28f5c29 	.word	0xc28f5c29
34180e58:	3418becc 	.word	0x3418becc
34180e5c:	3418bee8 	.word	0x3418bee8
34180e60:	8f5c28f5 	.word	0x8f5c28f5
34180e64:	341d4408 	.word	0x341d4408
34180e68:	3418bee0 	.word	0x3418bee0
34180e6c:	3418bf8c 	.word	0x3418bf8c
34180e70:	3418bfd0 	.word	0x3418bfd0
34180e74:	3418bf80 	.word	0x3418bf80

34180e78 <__io_putchar>:
34180e78:	b500      	push	{lr}
34180e7a:	b083      	sub	sp, #12
34180e7c:	9001      	str	r0, [sp, #4]
34180e7e:	f64f 73ff 	movw	r3, #65535	@ 0xffff
34180e82:	2201      	movs	r2, #1
34180e84:	a901      	add	r1, sp, #4
34180e86:	4803      	ldr	r0, [pc, #12]	@ (34180e94 <__io_putchar+0x1c>)
34180e88:	f006 fc2e 	bl	341876e8 <HAL_UART_Transmit>
34180e8c:	9801      	ldr	r0, [sp, #4]
34180e8e:	b003      	add	sp, #12
34180e90:	bd00      	pop	{pc}
34180e92:	bf00      	nop
34180e94:	341d8008 	.word	0x341d8008

34180e98 <Error_Handler>:
34180e98:	2001      	movs	r0, #1
34180e9a:	b508      	push	{r3, lr}
34180e9c:	f007 f876 	bl	34187f8c <BSP_LED_On>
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
34180eb2:	f009 f9a9 	bl	3418a208 <memset>
34180eb6:	2240      	movs	r2, #64	@ 0x40
34180eb8:	2100      	movs	r1, #0
34180eba:	4668      	mov	r0, sp
34180ebc:	f009 f9a4 	bl	3418a208 <memset>
34180ec0:	2000      	movs	r0, #0
34180ec2:	f000 fe9f 	bl	34181c04 <HAL_PWREx_ConfigSupply>
34180ec6:	2800      	cmp	r0, #0
34180ec8:	d159      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180eca:	f000 feb5 	bl	34181c38 <HAL_PWREx_ControlVoltageScaling>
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
34180eea:	f001 f803 	bl	34181ef4 <HAL_RCC_OscConfig>
34180eee:	2800      	cmp	r0, #0
34180ef0:	d145      	bne.n	34180f7e <SystemClock_Config+0xd6>
34180ef2:	4668      	mov	r0, sp
34180ef4:	f001 fed0 	bl	34182c98 <HAL_RCC_GetClockConfig>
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
34180f2a:	f000 ffe3 	bl	34181ef4 <HAL_RCC_OscConfig>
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
34180f5e:	f001 fcd1 	bl	34182904 <HAL_RCC_ClockConfig>
34180f62:	b960      	cbnz	r0, 34180f7e <SystemClock_Config+0xd6>
34180f64:	b037      	add	sp, #220	@ 0xdc
34180f66:	bd30      	pop	{r4, r5, pc}
34180f68:	2403      	movs	r4, #3
34180f6a:	2500      	movs	r5, #0
34180f6c:	2300      	movs	r3, #0
34180f6e:	4668      	mov	r0, sp
34180f70:	e9cd 4500 	strd	r4, r5, [sp]
34180f74:	9302      	str	r3, [sp, #8]
34180f76:	f001 fcc5 	bl	34182904 <HAL_RCC_ClockConfig>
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
3418106c:	f000 fb40 	bl	341816f0 <HAL_Init>
34181070:	f7ff ff1a 	bl	34180ea8 <SystemClock_Config>
34181074:	2001      	movs	r0, #1
34181076:	f006 ff57 	bl	34187f28 <BSP_LED_Init>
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
3418109c:	f000 fdac 	bl	34181bf8 <HAL_GPIO_WritePin>
341810a0:	ed9f 6b21 	vldr	d6, [pc, #132]	@ 34181128 <main+0x150>
341810a4:	ed9f 7b22 	vldr	d7, [pc, #136]	@ 34181130 <main+0x158>
341810a8:	ad02      	add	r5, sp, #8
341810aa:	4629      	mov	r1, r5
341810ac:	482c      	ldr	r0, [pc, #176]	@ (34181160 <main+0x188>)
341810ae:	ed8d 7f02 	vstrw.32	q3, [sp, #8]
341810b2:	f000 fba7 	bl	34181804 <HAL_GPIO_Init>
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
341810de:	f006 fd1b 	bl	34187b18 <HAL_UART_Init>
341810e2:	4601      	mov	r1, r0
341810e4:	b9d8      	cbnz	r0, 3418111e <main+0x146>
341810e6:	481f      	ldr	r0, [pc, #124]	@ (34181164 <main+0x18c>)
341810e8:	f006 fe96 	bl	34187e18 <HAL_UARTEx_SetTxFifoThreshold>
341810ec:	4601      	mov	r1, r0
341810ee:	b9b0      	cbnz	r0, 3418111e <main+0x146>
341810f0:	481c      	ldr	r0, [pc, #112]	@ (34181164 <main+0x18c>)
341810f2:	f006 fed5 	bl	34187ea0 <HAL_UARTEx_SetRxFifoThreshold>
341810f6:	b990      	cbnz	r0, 3418111e <main+0x146>
341810f8:	481a      	ldr	r0, [pc, #104]	@ (34181164 <main+0x18c>)
341810fa:	f006 fe6f 	bl	34187ddc <HAL_UARTEx_DisableFifoMode>
341810fe:	b970      	cbnz	r0, 3418111e <main+0x146>
34181100:	481a      	ldr	r0, [pc, #104]	@ (3418116c <main+0x194>)
34181102:	f008 ffa3 	bl	3418a04c <puts>
34181106:	f001 fbad 	bl	34182864 <HAL_RCC_GetCpuClockFreq>
3418110a:	4601      	mov	r1, r0
3418110c:	4818      	ldr	r0, [pc, #96]	@ (34181170 <main+0x198>)
3418110e:	f008 ff35 	bl	34189f7c <iprintf>
34181112:	f7ff fd05 	bl	34180b20 <cmsis_bench_run_all>
34181116:	4817      	ldr	r0, [pc, #92]	@ (34181174 <main+0x19c>)
34181118:	f008 ff98 	bl	3418a04c <puts>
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
34181164:	341d8008 	.word	0x341d8008
34181168:	52001000 	.word	0x52001000
3418116c:	3418bef8 	.word	0x3418bef8
34181170:	3418bf04 	.word	0x3418bf04
34181174:	3418bf1c 	.word	0x3418bf1c

34181178 <plp_rbf>:
34181178:	2a01      	cmp	r2, #1
3418117a:	b570      	push	{r4, r5, r6, lr}
3418117c:	d967      	bls.n	3418124e <plp_rbf+0xd6>
3418117e:	f240 0400 	movw	r4, #0
34181182:	f022 0501 	bic.w	r5, r2, #1
34181186:	f105 3eff 	add.w	lr, r5, #4294967295	@ 0xffffffff
3418118a:	1c6e      	adds	r6, r5, #1
3418118c:	ea4f 0e5e 	mov.w	lr, lr, lsr #1
34181190:	2e02      	cmp	r6, #2
34181192:	ee06 4990 	vmov.f16	s13, r4
34181196:	f04f 0300 	mov.w	r3, #0
3418119a:	f100 0c02 	add.w	ip, r0, #2
3418119e:	f10e 0e01 	add.w	lr, lr, #1
341811a2:	f101 0402 	add.w	r4, r1, #2
341811a6:	d34a      	bcc.n	3418123e <plp_rbf+0xc6>
341811a8:	2d00      	cmp	r5, #0
341811aa:	d048      	beq.n	3418123e <plp_rbf+0xc6>
341811ac:	f04e e001 	dls	lr, lr
341811b0:	eb00 0543 	add.w	r5, r0, r3, lsl #1
341811b4:	ed95 7900 	vldr.16	s14, [r5]
341811b8:	eb01 0543 	add.w	r5, r1, r3, lsl #1
341811bc:	edd5 5900 	vldr.16	s11, [r5]
341811c0:	eb0c 0543 	add.w	r5, ip, r3, lsl #1
341811c4:	edd5 7900 	vldr.16	s15, [r5]
341811c8:	eb04 0543 	add.w	r5, r4, r3, lsl #1
341811cc:	ed95 6900 	vldr.16	s12, [r5]
341811d0:	ee37 7965 	vsub.f16	s14, s14, s11
341811d4:	ee77 79c6 	vsub.f16	s15, s15, s12
341811d8:	eee7 6907 	vfma.f16	s13, s14, s14
341811dc:	3302      	adds	r3, #2
341811de:	eee7 69a7 	vfma.f16	s13, s15, s15
341811e2:	f00f c81b 	le	lr, 341811b0 <plp_rbf+0x38>
341811e6:	07d3      	lsls	r3, r2, #31
341811e8:	d50b      	bpl.n	34181202 <plp_rbf+0x8a>
341811ea:	eb00 0342 	add.w	r3, r0, r2, lsl #1
341811ee:	ed53 7901 	vldr.16	s15, [r3, #-2]
341811f2:	eb01 0342 	add.w	r3, r1, r2, lsl #1
341811f6:	ed13 7901 	vldr.16	s14, [r3, #-2]
341811fa:	ee77 79c7 	vsub.f16	s15, s15, s14
341811fe:	eee7 69a7 	vfma.f16	s13, s15, s15
34181202:	ee60 7966 	vnmul.f16	s15, s0, s13
34181206:	ed9f 6a14 	vldr	s12, [pc, #80]	@ 34181258 <plp_rbf+0xe0>
3418120a:	ed9f 7a14 	vldr	s14, [pc, #80]	@ 3418125c <plp_rbf+0xe4>
3418120e:	eef2 7a67 	vcvtb.f32.f16	s15, s15
34181212:	eddf 6a13 	vldr	s13, [pc, #76]	@ 34181260 <plp_rbf+0xe8>
34181216:	eea7 7a86 	vfma.f32	s14, s15, s12
3418121a:	eeb4 7ae6 	vcmpe.f32	s14, s13
3418121e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34181222:	d40f      	bmi.n	34181244 <plp_rbf+0xcc>
34181224:	eddf 7a0f 	vldr	s15, [pc, #60]	@ 34181264 <plp_rbf+0xec>
34181228:	eeb4 7ae7 	vcmpe.f32	s14, s15
3418122c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34181230:	fe37 0a87 	vselgt.f32	s0, s15, s14
34181234:	eebc 0ac0 	vcvt.u32.f32	s0, s0
34181238:	eeb3 0a40 	vcvtb.f16.f32	s0, s0
3418123c:	bd70      	pop	{r4, r5, r6, pc}
3418123e:	f04f 0e01 	mov.w	lr, #1
34181242:	e7b3      	b.n	341811ac <plp_rbf+0x34>
34181244:	f240 0300 	movw	r3, #0
34181248:	ee00 3910 	vmov.f16	s0, r3
3418124c:	bd70      	pop	{r4, r5, r6, pc}
3418124e:	f240 0300 	movw	r3, #0
34181252:	ee06 3990 	vmov.f16	s13, r3
34181256:	e7c6      	b.n	341811e6 <plp_rbf+0x6e>
34181258:	4b38aa3b 	.word	0x4b38aa3b
3418125c:	4e7de9a3 	.word	0x4e7de9a3
34181260:	4b000000 	.word	0x4b000000
34181264:	4eff0000 	.word	0x4eff0000

34181268 <out>:
34181268:	4b03      	ldr	r3, [pc, #12]	@ (34181278 <out+0x10>)
3418126a:	eb03 0380 	add.w	r3, r3, r0, lsl #2
3418126e:	ed93 0a00 	vldr	s0, [r3]
34181272:	eeb8 0ac0 	vcvt.f32.s32	s0, s0
34181276:	4770      	bx	lr
34181278:	341d80ec 	.word	0x341d80ec

3418127c <run_cmsis>:
3418127c:	b570      	push	{r4, r5, r6, lr}
3418127e:	4c07      	ldr	r4, [pc, #28]	@ (3418129c <run_cmsis+0x20>)
34181280:	4d07      	ldr	r5, [pc, #28]	@ (341812a0 <run_cmsis+0x24>)
34181282:	4e08      	ldr	r6, [pc, #32]	@ (341812a4 <run_cmsis+0x28>)
34181284:	462a      	mov	r2, r5
34181286:	4621      	mov	r1, r4
34181288:	4807      	ldr	r0, [pc, #28]	@ (341812a8 <run_cmsis+0x2c>)
3418128a:	343c      	adds	r4, #60	@ 0x3c
3418128c:	f007 fa3c 	bl	34188708 <arm_svm_rbf_predict_f16>
34181290:	42b4      	cmp	r4, r6
34181292:	f105 0504 	add.w	r5, r5, #4
34181296:	d1f5      	bne.n	34181284 <run_cmsis+0x8>
34181298:	bd70      	pop	{r4, r5, r6, pc}
3418129a:	bf00      	nop
3418129c:	341c412c 	.word	0x341c412c
341812a0:	341d80ec 	.word	0x341d80ec
341812a4:	341c6b5c 	.word	0x341c6b5c
341812a8:	341d809c 	.word	0x341d809c

341812ac <prepare>:
341812ac:	f242 6366 	movw	r3, #9830	@ 0x2666
341812b0:	b570      	push	{r4, r5, r6, lr}
341812b2:	ee00 3990 	vmov.f16	s1, r3
341812b6:	218b      	movs	r1, #139	@ 0x8b
341812b8:	221e      	movs	r2, #30
341812ba:	2502      	movs	r5, #2
341812bc:	24b4      	movs	r4, #180	@ 0xb4
341812be:	4e0f      	ldr	r6, [pc, #60]	@ (341812fc <prepare+0x50>)
341812c0:	4b0f      	ldr	r3, [pc, #60]	@ (34181300 <prepare+0x54>)
341812c2:	b082      	sub	sp, #8
341812c4:	480f      	ldr	r0, [pc, #60]	@ (34181304 <prepare+0x58>)
341812c6:	ed96 0900 	vldr.16	s0, [r6]
341812ca:	9301      	str	r3, [sp, #4]
341812cc:	4b0e      	ldr	r3, [pc, #56]	@ (34181308 <prepare+0x5c>)
341812ce:	9300      	str	r3, [sp, #0]
341812d0:	6045      	str	r5, [r0, #4]
341812d2:	4b0e      	ldr	r3, [pc, #56]	@ (3418130c <prepare+0x60>)
341812d4:	edc0 0906 	vstr.16	s1, [r0, #12]
341812d8:	6144      	str	r4, [r0, #20]
341812da:	61c1      	str	r1, [r0, #28]
341812dc:	6202      	str	r2, [r0, #32]
341812de:	6245      	str	r5, [r0, #36]	@ 0x24
341812e0:	6284      	str	r4, [r0, #40]	@ 0x28
341812e2:	480b      	ldr	r0, [pc, #44]	@ (34181310 <prepare+0x64>)
341812e4:	f007 f9f8 	bl	341886d8 <arm_svm_rbf_init_f16>
341812e8:	f44f 7234 	mov.w	r2, #720	@ 0x2d0
341812ec:	21ff      	movs	r1, #255	@ 0xff
341812ee:	4809      	ldr	r0, [pc, #36]	@ (34181314 <prepare+0x68>)
341812f0:	b002      	add	sp, #8
341812f2:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
341812f6:	f008 bf87 	b.w	3418a208 <memset>
341812fa:	bf00      	nop
341812fc:	341c0000 	.word	0x341c0000
34181300:	3418bfc8 	.word	0x3418bfc8
34181304:	341d80b8 	.word	0x341d80b8
34181308:	341c2098 	.word	0x341c2098
3418130c:	341c0004 	.word	0x341c0004
34181310:	341d809c 	.word	0x341d809c
34181314:	341d80ec 	.word	0x341d80ec

34181318 <tl_svm_rbf_rbf_f16>:
34181318:	b084      	sub	sp, #16
3418131a:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418131e:	ac0a      	add	r4, sp, #40	@ 0x28
34181320:	e884 000f 	stmia.w	r4, {r0, r1, r2, r3}
34181324:	eddd 491a 	vldr.16	s9, [sp, #52]	@ 0x34
34181328:	f8dd 803c 	ldr.w	r8, [sp, #60]	@ 0x3c
3418132c:	f8dd 9064 	ldr.w	r9, [sp, #100]	@ 0x64
34181330:	f1b8 0f00 	cmp.w	r8, #0
34181334:	9f11      	ldr	r7, [sp, #68]	@ 0x44
34181336:	9a12      	ldr	r2, [sp, #72]	@ 0x48
34181338:	dd31      	ble.n	3418139e <tl_svm_rbf_rbf_f16+0x86>
3418133a:	f04f 0b00 	mov.w	fp, #0
3418133e:	9b1b      	ldr	r3, [sp, #108]	@ 0x6c
34181340:	9817      	ldr	r0, [sp, #92]	@ 0x5c
34181342:	f1a3 0a04 	sub.w	sl, r3, #4
34181346:	9b18      	ldr	r3, [sp, #96]	@ 0x60
34181348:	0055      	lsls	r5, r2, #1
3418134a:	eb03 0647 	add.w	r6, r3, r7, lsl #1
3418134e:	2f00      	cmp	r7, #0
34181350:	dd31      	ble.n	341813b6 <tl_svm_rbf_rbf_f16+0x9e>
34181352:	f240 0300 	movw	r3, #0
34181356:	ee05 3910 	vmov.f16	s10, r3
3418135a:	991a      	ldr	r1, [sp, #104]	@ 0x68
3418135c:	9c18      	ldr	r4, [sp, #96]	@ 0x60
3418135e:	eeb0 0a64 	vmov.f32	s0, s9
34181362:	f7ff ff09 	bl	34181178 <plp_rbf>
34181366:	4623      	mov	r3, r4
34181368:	edd3 7900 	vldr.16	s15, [r3]
3418136c:	3402      	adds	r4, #2
3418136e:	42a6      	cmp	r6, r4
34181370:	eea7 5980 	vfma.f16	s10, s15, s0
34181374:	4429      	add	r1, r5
34181376:	d1f2      	bne.n	3418135e <tl_svm_rbf_rbf_f16+0x46>
34181378:	edd9 7900 	vldr.16	s15, [r9]
3418137c:	ee35 5927 	vadd.f16	s10, s10, s15
34181380:	eeb2 5a45 	vcvtb.f32.f16	s10, s10
34181384:	eeb5 5ac0 	vcmpe.f32	s10, #0.0
34181388:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418138c:	f10b 0b01 	add.w	fp, fp, #1
34181390:	db09      	blt.n	341813a6 <tl_svm_rbf_rbf_f16+0x8e>
34181392:	2301      	movs	r3, #1
34181394:	45d8      	cmp	r8, fp
34181396:	f84a 3f04 	str.w	r3, [sl, #4]!
3418139a:	4428      	add	r0, r5
3418139c:	d1d7      	bne.n	3418134e <tl_svm_rbf_rbf_f16+0x36>
3418139e:	e8bd 4ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
341813a2:	b004      	add	sp, #16
341813a4:	4770      	bx	lr
341813a6:	2300      	movs	r3, #0
341813a8:	45c3      	cmp	fp, r8
341813aa:	f84a 3f04 	str.w	r3, [sl, #4]!
341813ae:	4428      	add	r0, r5
341813b0:	d0f5      	beq.n	3418139e <tl_svm_rbf_rbf_f16+0x86>
341813b2:	2f00      	cmp	r7, #0
341813b4:	dccd      	bgt.n	34181352 <tl_svm_rbf_rbf_f16+0x3a>
341813b6:	f240 0300 	movw	r3, #0
341813ba:	ee05 3910 	vmov.f16	s10, r3
341813be:	e7db      	b.n	34181378 <tl_svm_rbf_rbf_f16+0x60>

341813c0 <run_translib>:
341813c0:	b530      	push	{r4, r5, lr}
341813c2:	b08f      	sub	sp, #60	@ 0x3c
341813c4:	46ec      	mov	ip, sp
341813c6:	480f      	ldr	r0, [pc, #60]	@ (34181404 <run_translib+0x44>)
341813c8:	4b0f      	ldr	r3, [pc, #60]	@ (34181408 <run_translib+0x48>)
341813ca:	4910      	ldr	r1, [pc, #64]	@ (3418140c <run_translib+0x4c>)
341813cc:	4a10      	ldr	r2, [pc, #64]	@ (34181410 <run_translib+0x50>)
341813ce:	e9cd 300c 	strd	r3, r0, [sp, #48]	@ 0x30
341813d2:	e9cd 210a 	strd	r2, r1, [sp, #40]	@ 0x28
341813d6:	4c0f      	ldr	r4, [pc, #60]	@ (34181414 <run_translib+0x54>)
341813d8:	4b0f      	ldr	r3, [pc, #60]	@ (34181418 <run_translib+0x58>)
341813da:	f104 0e10 	add.w	lr, r4, #16
341813de:	9309      	str	r3, [sp, #36]	@ 0x24
341813e0:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
341813e4:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
341813e8:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
341813ec:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
341813f0:	f8de 5000 	ldr.w	r5, [lr]
341813f4:	e894 000f 	ldmia.w	r4, {r0, r1, r2, r3}
341813f8:	f8cc 5000 	str.w	r5, [ip]
341813fc:	f7ff ff8c 	bl	34181318 <tl_svm_rbf_rbf_f16>
34181400:	b00f      	add	sp, #60	@ 0x3c
34181402:	bd30      	pop	{r4, r5, pc}
34181404:	341d80ec 	.word	0x341d80ec
34181408:	341c2098 	.word	0x341c2098
3418140c:	341c0000 	.word	0x341c0000
34181410:	341c0004 	.word	0x341c0004
34181414:	341d80b8 	.word	0x341d80b8
34181418:	341c412c 	.word	0x341c412c

3418141c <plp_rbf>:
3418141c:	2a01      	cmp	r2, #1
3418141e:	b510      	push	{r4, lr}
34181420:	eeb1 0a40 	vneg.f32	s0, s0
34181424:	f002 0401 	and.w	r4, r2, #1
34181428:	d93f      	bls.n	341814aa <plp_rbf+0x8e>
3418142a:	f022 0301 	bic.w	r3, r2, #1
3418142e:	3b01      	subs	r3, #1
34181430:	085b      	lsrs	r3, r3, #1
34181432:	3301      	adds	r3, #1
34181434:	f043 e001 	dls	lr, r3
34181438:	4684      	mov	ip, r0
3418143a:	eddf 6a27 	vldr	s13, [pc, #156]	@ 341814d8 <plp_rbf+0xbc>
3418143e:	460b      	mov	r3, r1
34181440:	ed9c 7a00 	vldr	s14, [ip]
34181444:	edd3 5a00 	vldr	s11, [r3]
34181448:	eddc 7a01 	vldr	s15, [ip, #4]
3418144c:	ed93 6a01 	vldr	s12, [r3, #4]
34181450:	ee37 7a65 	vsub.f32	s14, s14, s11
34181454:	ee77 7ac6 	vsub.f32	s15, s15, s12
34181458:	eee7 6a07 	vfma.f32	s13, s14, s14
3418145c:	f10c 0c08 	add.w	ip, ip, #8
34181460:	eee7 6aa7 	vfma.f32	s13, s15, s15
34181464:	3308      	adds	r3, #8
34181466:	f00f c815 	le	lr, 34181440 <plp_rbf+0x24>
3418146a:	b98c      	cbnz	r4, 34181490 <plp_rbf+0x74>
3418146c:	ee66 6a80 	vmul.f32	s13, s13, s0
34181470:	ed9f 6a1a 	vldr	s12, [pc, #104]	@ 341814dc <plp_rbf+0xc0>
34181474:	eddf 7a1a 	vldr	s15, [pc, #104]	@ 341814e0 <plp_rbf+0xc4>
34181478:	ed9f 7a1a 	vldr	s14, [pc, #104]	@ 341814e4 <plp_rbf+0xc8>
3418147c:	eee6 7a86 	vfma.f32	s15, s13, s12
34181480:	eef4 7ac7 	vcmpe.f32	s15, s14
34181484:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34181488:	d51b      	bpl.n	341814c2 <plp_rbf+0xa6>
3418148a:	ed9f 0a13 	vldr	s0, [pc, #76]	@ 341814d8 <plp_rbf+0xbc>
3418148e:	bd10      	pop	{r4, pc}
34181490:	eb00 0082 	add.w	r0, r0, r2, lsl #2
34181494:	eb01 0182 	add.w	r1, r1, r2, lsl #2
34181498:	ed50 7a01 	vldr	s15, [r0, #-4]
3418149c:	ed11 7a01 	vldr	s14, [r1, #-4]
341814a0:	ee77 7ac7 	vsub.f32	s15, s15, s14
341814a4:	eee7 6aa7 	vfma.f32	s13, s15, s15
341814a8:	e7e0      	b.n	3418146c <plp_rbf+0x50>
341814aa:	eddf 6a0b 	vldr	s13, [pc, #44]	@ 341814d8 <plp_rbf+0xbc>
341814ae:	2c00      	cmp	r4, #0
341814b0:	d1ee      	bne.n	34181490 <plp_rbf+0x74>
341814b2:	ed9f 7a0a 	vldr	s14, [pc, #40]	@ 341814dc <plp_rbf+0xc0>
341814b6:	eddf 7a0a 	vldr	s15, [pc, #40]	@ 341814e0 <plp_rbf+0xc4>
341814ba:	ee20 0a26 	vmul.f32	s0, s0, s13
341814be:	eee0 7a07 	vfma.f32	s15, s0, s14
341814c2:	ed9f 0a09 	vldr	s0, [pc, #36]	@ 341814e8 <plp_rbf+0xcc>
341814c6:	eef4 7ac0 	vcmpe.f32	s15, s0
341814ca:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341814ce:	fe30 0a27 	vselgt.f32	s0, s0, s15
341814d2:	eebc 0ac0 	vcvt.u32.f32	s0, s0
341814d6:	bd10      	pop	{r4, pc}
341814d8:	00000000 	.word	0x00000000
341814dc:	4b38aa3b 	.word	0x4b38aa3b
341814e0:	4e7de9a3 	.word	0x4e7de9a3
341814e4:	4b000000 	.word	0x4b000000
341814e8:	4eff0000 	.word	0x4eff0000

341814ec <out>:
341814ec:	4b03      	ldr	r3, [pc, #12]	@ (341814fc <out+0x10>)
341814ee:	eb03 0380 	add.w	r3, r3, r0, lsl #2
341814f2:	ed93 0a00 	vldr	s0, [r3]
341814f6:	eeb8 0ac0 	vcvt.f32.s32	s0, s0
341814fa:	4770      	bx	lr
341814fc:	341d840c 	.word	0x341d840c

34181500 <run_cmsis>:
34181500:	b570      	push	{r4, r5, r6, lr}
34181502:	4c07      	ldr	r4, [pc, #28]	@ (34181520 <run_cmsis+0x20>)
34181504:	4d07      	ldr	r5, [pc, #28]	@ (34181524 <run_cmsis+0x24>)
34181506:	4e08      	ldr	r6, [pc, #32]	@ (34181528 <run_cmsis+0x28>)
34181508:	462a      	mov	r2, r5
3418150a:	4621      	mov	r1, r4
3418150c:	4807      	ldr	r0, [pc, #28]	@ (3418152c <run_cmsis+0x2c>)
3418150e:	3478      	adds	r4, #120	@ 0x78
34181510:	f007 fcae 	bl	34188e70 <arm_svm_rbf_predict_f32>
34181514:	42b4      	cmp	r4, r6
34181516:	f105 0504 	add.w	r5, r5, #4
3418151a:	d1f5      	bne.n	34181508 <run_cmsis+0x8>
3418151c:	bd70      	pop	{r4, r5, r6, pc}
3418151e:	bf00      	nop
34181520:	341cedb0 	.word	0x341cedb0
34181524:	341d840c 	.word	0x341d840c
34181528:	341d4210 	.word	0x341d4210
3418152c:	341d83bc 	.word	0x341d83bc

34181530 <prepare>:
34181530:	b570      	push	{r4, r5, r6, lr}
34181532:	eddf 0a12 	vldr	s1, [pc, #72]	@ 3418157c <prepare+0x4c>
34181536:	218b      	movs	r1, #139	@ 0x8b
34181538:	221e      	movs	r2, #30
3418153a:	2502      	movs	r5, #2
3418153c:	24b4      	movs	r4, #180	@ 0xb4
3418153e:	4e10      	ldr	r6, [pc, #64]	@ (34181580 <prepare+0x50>)
34181540:	4b10      	ldr	r3, [pc, #64]	@ (34181584 <prepare+0x54>)
34181542:	b082      	sub	sp, #8
34181544:	4810      	ldr	r0, [pc, #64]	@ (34181588 <prepare+0x58>)
34181546:	ed96 0a00 	vldr	s0, [r6]
3418154a:	9301      	str	r3, [sp, #4]
3418154c:	4b0f      	ldr	r3, [pc, #60]	@ (3418158c <prepare+0x5c>)
3418154e:	9300      	str	r3, [sp, #0]
34181550:	6045      	str	r5, [r0, #4]
34181552:	4b0f      	ldr	r3, [pc, #60]	@ (34181590 <prepare+0x60>)
34181554:	edc0 0a03 	vstr	s1, [r0, #12]
34181558:	6144      	str	r4, [r0, #20]
3418155a:	61c1      	str	r1, [r0, #28]
3418155c:	6202      	str	r2, [r0, #32]
3418155e:	6245      	str	r5, [r0, #36]	@ 0x24
34181560:	6284      	str	r4, [r0, #40]	@ 0x28
34181562:	480c      	ldr	r0, [pc, #48]	@ (34181594 <prepare+0x64>)
34181564:	f007 f8c4 	bl	341886f0 <arm_svm_rbf_init_f32>
34181568:	f44f 7234 	mov.w	r2, #720	@ 0x2d0
3418156c:	21ff      	movs	r1, #255	@ 0xff
3418156e:	480a      	ldr	r0, [pc, #40]	@ (34181598 <prepare+0x68>)
34181570:	b002      	add	sp, #8
34181572:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34181576:	f008 be47 	b.w	3418a208 <memset>
3418157a:	bf00      	nop
3418157c:	3ccccda6 	.word	0x3ccccda6
34181580:	341c6b5c 	.word	0x341c6b5c
34181584:	3418c008 	.word	0x3418c008
34181588:	341d83d8 	.word	0x341d83d8
3418158c:	341cac88 	.word	0x341cac88
34181590:	341c6b60 	.word	0x341c6b60
34181594:	341d83bc 	.word	0x341d83bc
34181598:	341d840c 	.word	0x341d840c

3418159c <tl_svm_rbf_rbf_f32>:
3418159c:	b084      	sub	sp, #16
3418159e:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
341815a2:	b083      	sub	sp, #12
341815a4:	ac0c      	add	r4, sp, #48	@ 0x30
341815a6:	e884 000f 	stmia.w	r4, {r0, r1, r2, r3}
341815aa:	eddd 4a0f 	vldr	s9, [sp, #60]	@ 0x3c
341815ae:	9a11      	ldr	r2, [sp, #68]	@ 0x44
341815b0:	9b1b      	ldr	r3, [sp, #108]	@ 0x6c
341815b2:	4611      	mov	r1, r2
341815b4:	2900      	cmp	r1, #0
341815b6:	9f13      	ldr	r7, [sp, #76]	@ 0x4c
341815b8:	9201      	str	r2, [sp, #4]
341815ba:	9a14      	ldr	r2, [sp, #80]	@ 0x50
341815bc:	dd31      	ble.n	34181622 <tl_svm_rbf_rbf_f32+0x86>
341815be:	f04f 0b00 	mov.w	fp, #0
341815c2:	991d      	ldr	r1, [sp, #116]	@ 0x74
341815c4:	f8dd a064 	ldr.w	sl, [sp, #100]	@ 0x64
341815c8:	f1a1 0904 	sub.w	r9, r1, #4
341815cc:	ea4f 0882 	mov.w	r8, r2, lsl #2
341815d0:	2f00      	cmp	r7, #0
341815d2:	dd34      	ble.n	3418163e <tl_svm_rbf_rbf_f32+0xa2>
341815d4:	2400      	movs	r4, #0
341815d6:	ed9f 5a1b 	vldr	s10, [pc, #108]	@ 34181644 <tl_svm_rbf_rbf_f32+0xa8>
341815da:	9d1c      	ldr	r5, [sp, #112]	@ 0x70
341815dc:	9e1a      	ldr	r6, [sp, #104]	@ 0x68
341815de:	931b      	str	r3, [sp, #108]	@ 0x6c
341815e0:	4629      	mov	r1, r5
341815e2:	eeb0 0a64 	vmov.f32	s0, s9
341815e6:	4650      	mov	r0, sl
341815e8:	f7ff ff18 	bl	3418141c <plp_rbf>
341815ec:	ecf6 7a01 	vldmia	r6!, {s15}
341815f0:	3401      	adds	r4, #1
341815f2:	42a7      	cmp	r7, r4
341815f4:	eea7 5a80 	vfma.f32	s10, s15, s0
341815f8:	4445      	add	r5, r8
341815fa:	d1f1      	bne.n	341815e0 <tl_svm_rbf_rbf_f32+0x44>
341815fc:	9b1b      	ldr	r3, [sp, #108]	@ 0x6c
341815fe:	edd3 7a00 	vldr	s15, [r3]
34181602:	ee35 5a27 	vadd.f32	s10, s10, s15
34181606:	eeb5 5ac0 	vcmpe.f32	s10, #0.0
3418160a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418160e:	f10b 0b01 	add.w	fp, fp, #1
34181612:	db0b      	blt.n	3418162c <tl_svm_rbf_rbf_f32+0x90>
34181614:	2101      	movs	r1, #1
34181616:	f849 1f04 	str.w	r1, [r9, #4]!
3418161a:	9901      	ldr	r1, [sp, #4]
3418161c:	44c2      	add	sl, r8
3418161e:	4559      	cmp	r1, fp
34181620:	d1d6      	bne.n	341815d0 <tl_svm_rbf_rbf_f32+0x34>
34181622:	b003      	add	sp, #12
34181624:	e8bd 4ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181628:	b004      	add	sp, #16
3418162a:	4770      	bx	lr
3418162c:	2100      	movs	r1, #0
3418162e:	f849 1f04 	str.w	r1, [r9, #4]!
34181632:	9901      	ldr	r1, [sp, #4]
34181634:	44c2      	add	sl, r8
34181636:	458b      	cmp	fp, r1
34181638:	d0f3      	beq.n	34181622 <tl_svm_rbf_rbf_f32+0x86>
3418163a:	2f00      	cmp	r7, #0
3418163c:	dcca      	bgt.n	341815d4 <tl_svm_rbf_rbf_f32+0x38>
3418163e:	ed9f 5a01 	vldr	s10, [pc, #4]	@ 34181644 <tl_svm_rbf_rbf_f32+0xa8>
34181642:	e7dc      	b.n	341815fe <tl_svm_rbf_rbf_f32+0x62>
34181644:	00000000 	.word	0x00000000

34181648 <run_translib>:
34181648:	b530      	push	{r4, r5, lr}
3418164a:	b08f      	sub	sp, #60	@ 0x3c
3418164c:	46ec      	mov	ip, sp
3418164e:	480f      	ldr	r0, [pc, #60]	@ (3418168c <run_translib+0x44>)
34181650:	4b0f      	ldr	r3, [pc, #60]	@ (34181690 <run_translib+0x48>)
34181652:	4910      	ldr	r1, [pc, #64]	@ (34181694 <run_translib+0x4c>)
34181654:	4a10      	ldr	r2, [pc, #64]	@ (34181698 <run_translib+0x50>)
34181656:	e9cd 300c 	strd	r3, r0, [sp, #48]	@ 0x30
3418165a:	e9cd 210a 	strd	r2, r1, [sp, #40]	@ 0x28
3418165e:	4c0f      	ldr	r4, [pc, #60]	@ (3418169c <run_translib+0x54>)
34181660:	4b0f      	ldr	r3, [pc, #60]	@ (341816a0 <run_translib+0x58>)
34181662:	f104 0e10 	add.w	lr, r4, #16
34181666:	9309      	str	r3, [sp, #36]	@ 0x24
34181668:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
3418166c:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
34181670:	e8be 000f 	ldmia.w	lr!, {r0, r1, r2, r3}
34181674:	e8ac 000f 	stmia.w	ip!, {r0, r1, r2, r3}
34181678:	f8de 5000 	ldr.w	r5, [lr]
3418167c:	e894 000f 	ldmia.w	r4, {r0, r1, r2, r3}
34181680:	f8cc 5000 	str.w	r5, [ip]
34181684:	f7ff ff8a 	bl	3418159c <tl_svm_rbf_rbf_f32>
34181688:	b00f      	add	sp, #60	@ 0x3c
3418168a:	bd30      	pop	{r4, r5, pc}
3418168c:	341d840c 	.word	0x341d840c
34181690:	341cac88 	.word	0x341cac88
34181694:	341c6b5c 	.word	0x341c6b5c
34181698:	341c6b60 	.word	0x341c6b60
3418169c:	341d83d8 	.word	0x341d83d8
341816a0:	341cedb0 	.word	0x341cedb0

341816a4 <HAL_InitTick>:
341816a4:	b538      	push	{r3, r4, r5, lr}
341816a6:	4b0f      	ldr	r3, [pc, #60]	@ (341816e4 <HAL_InitTick+0x40>)
341816a8:	781b      	ldrb	r3, [r3, #0]
341816aa:	b90b      	cbnz	r3, 341816b0 <HAL_InitTick+0xc>
341816ac:	2001      	movs	r0, #1
341816ae:	bd38      	pop	{r3, r4, r5, pc}
341816b0:	f44f 727a 	mov.w	r2, #1000	@ 0x3e8
341816b4:	fbb2 f3f3 	udiv	r3, r2, r3
341816b8:	490b      	ldr	r1, [pc, #44]	@ (341816e8 <HAL_InitTick+0x44>)
341816ba:	4605      	mov	r5, r0
341816bc:	6808      	ldr	r0, [r1, #0]
341816be:	fbb0 f0f3 	udiv	r0, r0, r3
341816c2:	f000 f885 	bl	341817d0 <HAL_SYSTICK_Config>
341816c6:	4604      	mov	r4, r0
341816c8:	2800      	cmp	r0, #0
341816ca:	d1ef      	bne.n	341816ac <HAL_InitTick+0x8>
341816cc:	2d0f      	cmp	r5, #15
341816ce:	d8ed      	bhi.n	341816ac <HAL_InitTick+0x8>
341816d0:	4602      	mov	r2, r0
341816d2:	4629      	mov	r1, r5
341816d4:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341816d8:	f000 f840 	bl	3418175c <HAL_NVIC_SetPriority>
341816dc:	4b03      	ldr	r3, [pc, #12]	@ (341816ec <HAL_InitTick+0x48>)
341816de:	4620      	mov	r0, r4
341816e0:	601d      	str	r5, [r3, #0]
341816e2:	bd38      	pop	{r3, r4, r5, pc}
341816e4:	341d4210 	.word	0x341d4210
341816e8:	341d4218 	.word	0x341d4218
341816ec:	341d4214 	.word	0x341d4214

341816f0 <HAL_Init>:
341816f0:	2003      	movs	r0, #3
341816f2:	b510      	push	{r4, lr}
341816f4:	f000 f820 	bl	34181738 <HAL_NVIC_SetPriorityGrouping>
341816f8:	f006 fdd4 	bl	341882a4 <SystemCoreClockUpdate>
341816fc:	200f      	movs	r0, #15
341816fe:	f7ff ffd1 	bl	341816a4 <HAL_InitTick>
34181702:	b110      	cbz	r0, 3418170a <HAL_Init+0x1a>
34181704:	2401      	movs	r4, #1
34181706:	4620      	mov	r0, r4
34181708:	bd10      	pop	{r4, pc}
3418170a:	4604      	mov	r4, r0
3418170c:	f006 fc4e 	bl	34187fac <HAL_MspInit>
34181710:	4620      	mov	r0, r4
34181712:	bd10      	pop	{r4, pc}

34181714 <HAL_IncTick>:
34181714:	4a03      	ldr	r2, [pc, #12]	@ (34181724 <HAL_IncTick+0x10>)
34181716:	4b04      	ldr	r3, [pc, #16]	@ (34181728 <HAL_IncTick+0x14>)
34181718:	6811      	ldr	r1, [r2, #0]
3418171a:	781b      	ldrb	r3, [r3, #0]
3418171c:	440b      	add	r3, r1
3418171e:	6013      	str	r3, [r2, #0]
34181720:	4770      	bx	lr
34181722:	bf00      	nop
34181724:	341d86dc 	.word	0x341d86dc
34181728:	341d4210 	.word	0x341d4210

3418172c <HAL_GetTick>:
3418172c:	4b01      	ldr	r3, [pc, #4]	@ (34181734 <HAL_GetTick+0x8>)
3418172e:	6818      	ldr	r0, [r3, #0]
34181730:	4770      	bx	lr
34181732:	bf00      	nop
34181734:	341d86dc 	.word	0x341d86dc

34181738 <HAL_NVIC_SetPriorityGrouping>:
34181738:	f64f 0cff 	movw	ip, #63743	@ 0xf8ff
3418173c:	4906      	ldr	r1, [pc, #24]	@ (34181758 <HAL_NVIC_SetPriorityGrouping+0x20>)
3418173e:	0203      	lsls	r3, r0, #8
34181740:	68ca      	ldr	r2, [r1, #12]
34181742:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34181746:	ea02 020c 	and.w	r2, r2, ip
3418174a:	4313      	orrs	r3, r2
3418174c:	f043 63bf 	orr.w	r3, r3, #100139008	@ 0x5f80000
34181750:	f443 3300 	orr.w	r3, r3, #131072	@ 0x20000
34181754:	60cb      	str	r3, [r1, #12]
34181756:	4770      	bx	lr
34181758:	e000ed00 	.word	0xe000ed00

3418175c <HAL_NVIC_SetPriority>:
3418175c:	4b1a      	ldr	r3, [pc, #104]	@ (341817c8 <HAL_NVIC_SetPriority+0x6c>)
3418175e:	b510      	push	{r4, lr}
34181760:	68db      	ldr	r3, [r3, #12]
34181762:	f3c3 2302 	ubfx	r3, r3, #8, #3
34181766:	f1c3 0e07 	rsb	lr, r3, #7
3418176a:	f1be 0f04 	cmp.w	lr, #4
3418176e:	f103 0404 	add.w	r4, r3, #4
34181772:	bf28      	it	cs
34181774:	f04f 0e04 	movcs.w	lr, #4
34181778:	2c06      	cmp	r4, #6
3418177a:	d91b      	bls.n	341817b4 <HAL_NVIC_SetPriority+0x58>
3418177c:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
34181780:	f1a3 0c03 	sub.w	ip, r3, #3
34181784:	fa04 f30c 	lsl.w	r3, r4, ip
34181788:	ea22 0203 	bic.w	r2, r2, r3
3418178c:	f04f 33ff 	mov.w	r3, #4294967295	@ 0xffffffff
34181790:	fa03 f30e 	lsl.w	r3, r3, lr
34181794:	ea21 0303 	bic.w	r3, r1, r3
34181798:	fa03 f30c 	lsl.w	r3, r3, ip
3418179c:	4313      	orrs	r3, r2
3418179e:	011b      	lsls	r3, r3, #4
341817a0:	2800      	cmp	r0, #0
341817a2:	b2db      	uxtb	r3, r3
341817a4:	db09      	blt.n	341817ba <HAL_NVIC_SetPriority+0x5e>
341817a6:	f100 4060 	add.w	r0, r0, #3758096384	@ 0xe0000000
341817aa:	f500 4061 	add.w	r0, r0, #57600	@ 0xe100
341817ae:	f880 3300 	strb.w	r3, [r0, #768]	@ 0x300
341817b2:	bd10      	pop	{r4, pc}
341817b4:	2200      	movs	r2, #0
341817b6:	4694      	mov	ip, r2
341817b8:	e7e8      	b.n	3418178c <HAL_NVIC_SetPriority+0x30>
341817ba:	4a04      	ldr	r2, [pc, #16]	@ (341817cc <HAL_NVIC_SetPriority+0x70>)
341817bc:	f000 000f 	and.w	r0, r0, #15
341817c0:	4402      	add	r2, r0
341817c2:	7613      	strb	r3, [r2, #24]
341817c4:	bd10      	pop	{r4, pc}
341817c6:	bf00      	nop
341817c8:	e000ed00 	.word	0xe000ed00
341817cc:	e000ecfc 	.word	0xe000ecfc

341817d0 <HAL_SYSTICK_Config>:
341817d0:	3801      	subs	r0, #1
341817d2:	f1b0 7f80 	cmp.w	r0, #16777216	@ 0x1000000
341817d6:	d301      	bcc.n	341817dc <HAL_SYSTICK_Config+0xc>
341817d8:	2001      	movs	r0, #1
341817da:	4770      	bx	lr
341817dc:	f04f 23e0 	mov.w	r3, #3758153728	@ 0xe000e000
341817e0:	f04f 0cf0 	mov.w	ip, #240	@ 0xf0
341817e4:	2200      	movs	r2, #0
341817e6:	2107      	movs	r1, #7
341817e8:	b410      	push	{r4}
341817ea:	4c05      	ldr	r4, [pc, #20]	@ (34181800 <HAL_SYSTICK_Config+0x30>)
341817ec:	6158      	str	r0, [r3, #20]
341817ee:	f884 c023 	strb.w	ip, [r4, #35]	@ 0x23
341817f2:	4610      	mov	r0, r2
341817f4:	619a      	str	r2, [r3, #24]
341817f6:	f85d 4b04 	ldr.w	r4, [sp], #4
341817fa:	6119      	str	r1, [r3, #16]
341817fc:	4770      	bx	lr
341817fe:	bf00      	nop
34181800:	e000ed00 	.word	0xe000ed00

34181804 <HAL_GPIO_Init>:
34181804:	680b      	ldr	r3, [r1, #0]
34181806:	2b00      	cmp	r3, #0
34181808:	f000 81d1 	beq.w	34181bae <HAL_GPIO_Init+0x3aa>
3418180c:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181810:	4a81      	ldr	r2, [pc, #516]	@ (34181a18 <HAL_GPIO_Init+0x214>)
34181812:	b083      	sub	sp, #12
34181814:	4290      	cmp	r0, r2
34181816:	f04f 0200 	mov.w	r2, #0
3418181a:	f000 80f9 	beq.w	34181a10 <HAL_GPIO_Init+0x20c>
3418181e:	f04f 0b01 	mov.w	fp, #1
34181822:	f8df 8200 	ldr.w	r8, [pc, #512]	@ 34181a24 <HAL_GPIO_Init+0x220>
34181826:	9100      	str	r1, [sp, #0]
34181828:	fa0b fc02 	lsl.w	ip, fp, r2
3418182c:	ea1c 0903 	ands.w	r9, ip, r3
34181830:	f000 80a3 	beq.w	3418197a <HAL_GPIO_Init+0x176>
34181834:	9900      	ldr	r1, [sp, #0]
34181836:	0054      	lsls	r4, r2, #1
34181838:	684d      	ldr	r5, [r1, #4]
3418183a:	2103      	movs	r1, #3
3418183c:	f005 0703 	and.w	r7, r5, #3
34181840:	fa01 f604 	lsl.w	r6, r1, r4
34181844:	f107 3eff 	add.w	lr, r7, #4294967295	@ 0xffffffff
34181848:	9900      	ldr	r1, [sp, #0]
3418184a:	f1be 0f01 	cmp.w	lr, #1
3418184e:	ea6f 0606 	mvn.w	r6, r6
34181852:	f8d1 a008 	ldr.w	sl, [r1, #8]
34181856:	f240 8098 	bls.w	3418198a <HAL_GPIO_Init+0x186>
3418185a:	2f03      	cmp	r7, #3
3418185c:	d102      	bne.n	34181864 <HAL_GPIO_Init+0x60>
3418185e:	f1ba 0f01 	cmp.w	sl, #1
34181862:	d009      	beq.n	34181878 <HAL_GPIO_Init+0x74>
34181864:	f8d0 c00c 	ldr.w	ip, [r0, #12]
34181868:	fa0a fa04 	lsl.w	sl, sl, r4
3418186c:	ea0c 0c06 	and.w	ip, ip, r6
34181870:	ea4a 0a0c 	orr.w	sl, sl, ip
34181874:	f8c0 a00c 	str.w	sl, [r0, #12]
34181878:	fa07 f404 	lsl.w	r4, r7, r4
3418187c:	6807      	ldr	r7, [r0, #0]
3418187e:	f415 3f40 	tst.w	r5, #196608	@ 0x30000
34181882:	ea06 0607 	and.w	r6, r6, r7
34181886:	ea44 0406 	orr.w	r4, r4, r6
3418188a:	6004      	str	r4, [r0, #0]
3418188c:	d075      	beq.n	3418197a <HAL_GPIO_Init+0x176>
3418188e:	210f      	movs	r1, #15
34181890:	f022 0403 	bic.w	r4, r2, #3
34181894:	f002 0703 	and.w	r7, r2, #3
34181898:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
3418189c:	00ff      	lsls	r7, r7, #3
3418189e:	fa01 fc07 	lsl.w	ip, r1, r7
341818a2:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
341818a6:	495d      	ldr	r1, [pc, #372]	@ (34181a1c <HAL_GPIO_Init+0x218>)
341818a8:	6e26      	ldr	r6, [r4, #96]	@ 0x60
341818aa:	4288      	cmp	r0, r1
341818ac:	ea26 060c 	bic.w	r6, r6, ip
341818b0:	f000 80a8 	beq.w	34181a04 <HAL_GPIO_Init+0x200>
341818b4:	495a      	ldr	r1, [pc, #360]	@ (34181a20 <HAL_GPIO_Init+0x21c>)
341818b6:	4288      	cmp	r0, r1
341818b8:	d033      	beq.n	34181922 <HAL_GPIO_Init+0x11e>
341818ba:	f8df c16c 	ldr.w	ip, [pc, #364]	@ 34181a28 <HAL_GPIO_Init+0x224>
341818be:	4560      	cmp	r0, ip
341818c0:	f000 816f 	beq.w	34181ba2 <HAL_GPIO_Init+0x39e>
341818c4:	f8df c164 	ldr.w	ip, [pc, #356]	@ 34181a2c <HAL_GPIO_Init+0x228>
341818c8:	4560      	cmp	r0, ip
341818ca:	f000 8171 	beq.w	34181bb0 <HAL_GPIO_Init+0x3ac>
341818ce:	f8df c160 	ldr.w	ip, [pc, #352]	@ 34181a30 <HAL_GPIO_Init+0x22c>
341818d2:	4560      	cmp	r0, ip
341818d4:	f000 815f 	beq.w	34181b96 <HAL_GPIO_Init+0x392>
341818d8:	f8df c158 	ldr.w	ip, [pc, #344]	@ 34181a34 <HAL_GPIO_Init+0x230>
341818dc:	4560      	cmp	r0, ip
341818de:	f000 8173 	beq.w	34181bc8 <HAL_GPIO_Init+0x3c4>
341818e2:	f8df c154 	ldr.w	ip, [pc, #340]	@ 34181a38 <HAL_GPIO_Init+0x234>
341818e6:	4560      	cmp	r0, ip
341818e8:	f000 8174 	beq.w	34181bd4 <HAL_GPIO_Init+0x3d0>
341818ec:	f8df c14c 	ldr.w	ip, [pc, #332]	@ 34181a3c <HAL_GPIO_Init+0x238>
341818f0:	4560      	cmp	r0, ip
341818f2:	f000 8175 	beq.w	34181be0 <HAL_GPIO_Init+0x3dc>
341818f6:	f8df c148 	ldr.w	ip, [pc, #328]	@ 34181a40 <HAL_GPIO_Init+0x23c>
341818fa:	4560      	cmp	r0, ip
341818fc:	f000 815e 	beq.w	34181bbc <HAL_GPIO_Init+0x3b8>
34181900:	f8df c140 	ldr.w	ip, [pc, #320]	@ 34181a44 <HAL_GPIO_Init+0x240>
34181904:	4560      	cmp	r0, ip
34181906:	f000 8171 	beq.w	34181bec <HAL_GPIO_Init+0x3e8>
3418190a:	f8df c13c 	ldr.w	ip, [pc, #316]	@ 34181a48 <HAL_GPIO_Init+0x244>
3418190e:	4560      	cmp	r0, ip
34181910:	bf0c      	ite	eq
34181912:	f04f 0c0b 	moveq.w	ip, #11
34181916:	f04f 0c10 	movne.w	ip, #16
3418191a:	fa0c f707 	lsl.w	r7, ip, r7
3418191e:	433e      	orrs	r6, r7
34181920:	e004      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181922:	f04f 0c02 	mov.w	ip, #2
34181926:	fa0c f707 	lsl.w	r7, ip, r7
3418192a:	433e      	orrs	r6, r7
3418192c:	6626      	str	r6, [r4, #96]	@ 0x60
3418192e:	ea6f 0609 	mvn.w	r6, r9
34181932:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34181936:	03ef      	lsls	r7, r5, #15
34181938:	bf54      	ite	pl
3418193a:	4034      	andpl	r4, r6
3418193c:	ea49 0404 	orrmi.w	r4, r9, r4
34181940:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34181944:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181948:	03a9      	lsls	r1, r5, #14
3418194a:	bf54      	ite	pl
3418194c:	4034      	andpl	r4, r6
3418194e:	ea49 0404 	orrmi.w	r4, r9, r4
34181952:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
34181956:	f8d8 4000 	ldr.w	r4, [r8]
3418195a:	02ef      	lsls	r7, r5, #11
3418195c:	bf54      	ite	pl
3418195e:	4034      	andpl	r4, r6
34181960:	ea49 0404 	orrmi.w	r4, r9, r4
34181964:	f8c8 4000 	str.w	r4, [r8]
34181968:	f8d8 4004 	ldr.w	r4, [r8, #4]
3418196c:	02a9      	lsls	r1, r5, #10
3418196e:	bf54      	ite	pl
34181970:	4034      	andpl	r4, r6
34181972:	ea49 0404 	orrmi.w	r4, r9, r4
34181976:	f8c8 4004 	str.w	r4, [r8, #4]
3418197a:	3201      	adds	r2, #1
3418197c:	fa33 f402 	lsrs.w	r4, r3, r2
34181980:	f47f af52 	bne.w	34181828 <HAL_GPIO_Init+0x24>
34181984:	b003      	add	sp, #12
34181986:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418198a:	f8d0 e008 	ldr.w	lr, [r0, #8]
3418198e:	68c9      	ldr	r1, [r1, #12]
34181990:	ea0e 0e06 	and.w	lr, lr, r6
34181994:	40a1      	lsls	r1, r4
34181996:	ea41 0e0e 	orr.w	lr, r1, lr
3418199a:	f8c0 e008 	str.w	lr, [r0, #8]
3418199e:	f8d0 e004 	ldr.w	lr, [r0, #4]
341819a2:	fa0a fa04 	lsl.w	sl, sl, r4
341819a6:	ea2e 0e0c 	bic.w	lr, lr, ip
341819aa:	f3c5 1c00 	ubfx	ip, r5, #4, #1
341819ae:	fa0c fc02 	lsl.w	ip, ip, r2
341819b2:	ea4c 0c0e 	orr.w	ip, ip, lr
341819b6:	f8c0 c004 	str.w	ip, [r0, #4]
341819ba:	f8d0 c00c 	ldr.w	ip, [r0, #12]
341819be:	2f02      	cmp	r7, #2
341819c0:	ea0c 0c06 	and.w	ip, ip, r6
341819c4:	ea4a 0a0c 	orr.w	sl, sl, ip
341819c8:	f8c0 a00c 	str.w	sl, [r0, #12]
341819cc:	f47f af54 	bne.w	34181878 <HAL_GPIO_Init+0x74>
341819d0:	ea4f 0ed2 	mov.w	lr, r2, lsr #3
341819d4:	eb00 0e8e 	add.w	lr, r0, lr, lsl #2
341819d8:	f8de 1020 	ldr.w	r1, [lr, #32]
341819dc:	f002 0c07 	and.w	ip, r2, #7
341819e0:	9101      	str	r1, [sp, #4]
341819e2:	9900      	ldr	r1, [sp, #0]
341819e4:	ea4f 0c8c 	mov.w	ip, ip, lsl #2
341819e8:	6909      	ldr	r1, [r1, #16]
341819ea:	fa01 fa0c 	lsl.w	sl, r1, ip
341819ee:	210f      	movs	r1, #15
341819f0:	fa01 fc0c 	lsl.w	ip, r1, ip
341819f4:	9901      	ldr	r1, [sp, #4]
341819f6:	ea21 0c0c 	bic.w	ip, r1, ip
341819fa:	ea4a 0a0c 	orr.w	sl, sl, ip
341819fe:	f8ce a020 	str.w	sl, [lr, #32]
34181a02:	e739      	b.n	34181878 <HAL_GPIO_Init+0x74>
34181a04:	f04f 0c01 	mov.w	ip, #1
34181a08:	fa0c f707 	lsl.w	r7, ip, r7
34181a0c:	433e      	orrs	r6, r7
34181a0e:	e78d      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181a10:	f8df 8010 	ldr.w	r8, [pc, #16]	@ 34181a24 <HAL_GPIO_Init+0x220>
34181a14:	e062      	b.n	34181adc <HAL_GPIO_Init+0x2d8>
34181a16:	bf00      	nop
34181a18:	56020000 	.word	0x56020000
34181a1c:	56020400 	.word	0x56020400
34181a20:	56020800 	.word	0x56020800
34181a24:	56025000 	.word	0x56025000
34181a28:	56020c00 	.word	0x56020c00
34181a2c:	56021000 	.word	0x56021000
34181a30:	56021400 	.word	0x56021400
34181a34:	56021800 	.word	0x56021800
34181a38:	56021c00 	.word	0x56021c00
34181a3c:	56023400 	.word	0x56023400
34181a40:	56023800 	.word	0x56023800
34181a44:	56023c00 	.word	0x56023c00
34181a48:	56024000 	.word	0x56024000
34181a4c:	2c03      	cmp	r4, #3
34181a4e:	d101      	bne.n	34181a54 <HAL_GPIO_Init+0x250>
34181a50:	2e01      	cmp	r6, #1
34181a52:	d006      	beq.n	34181a62 <HAL_GPIO_Init+0x25e>
34181a54:	68c5      	ldr	r5, [r0, #12]
34181a56:	fa06 f60e 	lsl.w	r6, r6, lr
34181a5a:	ea0c 0505 	and.w	r5, ip, r5
34181a5e:	432e      	orrs	r6, r5
34181a60:	60c6      	str	r6, [r0, #12]
34181a62:	6805      	ldr	r5, [r0, #0]
34181a64:	fa04 f40e 	lsl.w	r4, r4, lr
34181a68:	ea05 050c 	and.w	r5, r5, ip
34181a6c:	432c      	orrs	r4, r5
34181a6e:	f417 3f40 	tst.w	r7, #196608	@ 0x30000
34181a72:	6004      	str	r4, [r0, #0]
34181a74:	d02d      	beq.n	34181ad2 <HAL_GPIO_Init+0x2ce>
34181a76:	260f      	movs	r6, #15
34181a78:	f022 0403 	bic.w	r4, r2, #3
34181a7c:	f104 44ac 	add.w	r4, r4, #1442840576	@ 0x56000000
34181a80:	f002 0503 	and.w	r5, r2, #3
34181a84:	f504 3414 	add.w	r4, r4, #151552	@ 0x25000
34181a88:	00ed      	lsls	r5, r5, #3
34181a8a:	fa06 f505 	lsl.w	r5, r6, r5
34181a8e:	6e26      	ldr	r6, [r4, #96]	@ 0x60
34181a90:	ea26 0505 	bic.w	r5, r6, r5
34181a94:	6625      	str	r5, [r4, #96]	@ 0x60
34181a96:	03fe      	lsls	r6, r7, #15
34181a98:	ea6f 0509 	mvn.w	r5, r9
34181a9c:	f8d8 4080 	ldr.w	r4, [r8, #128]	@ 0x80
34181aa0:	d476      	bmi.n	34181b90 <HAL_GPIO_Init+0x38c>
34181aa2:	402c      	ands	r4, r5
34181aa4:	f8c8 4080 	str.w	r4, [r8, #128]	@ 0x80
34181aa8:	03be      	lsls	r6, r7, #14
34181aaa:	f8d8 4084 	ldr.w	r4, [r8, #132]	@ 0x84
34181aae:	d46c      	bmi.n	34181b8a <HAL_GPIO_Init+0x386>
34181ab0:	402c      	ands	r4, r5
34181ab2:	f8c8 4084 	str.w	r4, [r8, #132]	@ 0x84
34181ab6:	02fe      	lsls	r6, r7, #11
34181ab8:	f8d8 4000 	ldr.w	r4, [r8]
34181abc:	d462      	bmi.n	34181b84 <HAL_GPIO_Init+0x380>
34181abe:	402c      	ands	r4, r5
34181ac0:	f8c8 4000 	str.w	r4, [r8]
34181ac4:	02be      	lsls	r6, r7, #10
34181ac6:	f8d8 4004 	ldr.w	r4, [r8, #4]
34181aca:	d458      	bmi.n	34181b7e <HAL_GPIO_Init+0x37a>
34181acc:	402c      	ands	r4, r5
34181ace:	f8c8 4004 	str.w	r4, [r8, #4]
34181ad2:	3201      	adds	r2, #1
34181ad4:	fa33 f402 	lsrs.w	r4, r3, r2
34181ad8:	f43f af54 	beq.w	34181984 <HAL_GPIO_Init+0x180>
34181adc:	2401      	movs	r4, #1
34181ade:	fa04 f502 	lsl.w	r5, r4, r2
34181ae2:	ea13 0905 	ands.w	r9, r3, r5
34181ae6:	d0f4      	beq.n	34181ad2 <HAL_GPIO_Init+0x2ce>
34181ae8:	2603      	movs	r6, #3
34181aea:	684f      	ldr	r7, [r1, #4]
34181aec:	fa02 fe04 	lsl.w	lr, r2, r4
34181af0:	f007 0403 	and.w	r4, r7, #3
34181af4:	f104 3aff 	add.w	sl, r4, #4294967295	@ 0xffffffff
34181af8:	fa06 fc0e 	lsl.w	ip, r6, lr
34181afc:	f1ba 0f01 	cmp.w	sl, #1
34181b00:	ea6f 0c0c 	mvn.w	ip, ip
34181b04:	688e      	ldr	r6, [r1, #8]
34181b06:	d8a1      	bhi.n	34181a4c <HAL_GPIO_Init+0x248>
34181b08:	fa06 f60e 	lsl.w	r6, r6, lr
34181b0c:	f8d0 b008 	ldr.w	fp, [r0, #8]
34181b10:	9600      	str	r6, [sp, #0]
34181b12:	68ce      	ldr	r6, [r1, #12]
34181b14:	ea0c 0b0b 	and.w	fp, ip, fp
34181b18:	fa06 fa0e 	lsl.w	sl, r6, lr
34181b1c:	ea4a 0a0b 	orr.w	sl, sl, fp
34181b20:	f8c0 a008 	str.w	sl, [r0, #8]
34181b24:	f8d0 a004 	ldr.w	sl, [r0, #4]
34181b28:	9e00      	ldr	r6, [sp, #0]
34181b2a:	ea2a 0a05 	bic.w	sl, sl, r5
34181b2e:	f3c7 1500 	ubfx	r5, r7, #4, #1
34181b32:	4095      	lsls	r5, r2
34181b34:	ea45 050a 	orr.w	r5, r5, sl
34181b38:	6045      	str	r5, [r0, #4]
34181b3a:	68c5      	ldr	r5, [r0, #12]
34181b3c:	2c02      	cmp	r4, #2
34181b3e:	ea0c 0505 	and.w	r5, ip, r5
34181b42:	ea46 0605 	orr.w	r6, r6, r5
34181b46:	60c6      	str	r6, [r0, #12]
34181b48:	d18b      	bne.n	34181a62 <HAL_GPIO_Init+0x25e>
34181b4a:	690d      	ldr	r5, [r1, #16]
34181b4c:	f002 0a07 	and.w	sl, r2, #7
34181b50:	ea4f 0a8a 	mov.w	sl, sl, lsl #2
34181b54:	fa05 f50a 	lsl.w	r5, r5, sl
34181b58:	9500      	str	r5, [sp, #0]
34181b5a:	250f      	movs	r5, #15
34181b5c:	08d6      	lsrs	r6, r2, #3
34181b5e:	00b6      	lsls	r6, r6, #2
34181b60:	f106 46ac 	add.w	r6, r6, #1442840576	@ 0x56000000
34181b64:	f506 3600 	add.w	r6, r6, #131072	@ 0x20000
34181b68:	f8d6 b020 	ldr.w	fp, [r6, #32]
34181b6c:	fa05 fa0a 	lsl.w	sl, r5, sl
34181b70:	9d00      	ldr	r5, [sp, #0]
34181b72:	ea2b 0b0a 	bic.w	fp, fp, sl
34181b76:	ea45 050b 	orr.w	r5, r5, fp
34181b7a:	6235      	str	r5, [r6, #32]
34181b7c:	e771      	b.n	34181a62 <HAL_GPIO_Init+0x25e>
34181b7e:	ea49 0404 	orr.w	r4, r9, r4
34181b82:	e7a4      	b.n	34181ace <HAL_GPIO_Init+0x2ca>
34181b84:	ea44 0409 	orr.w	r4, r4, r9
34181b88:	e79a      	b.n	34181ac0 <HAL_GPIO_Init+0x2bc>
34181b8a:	ea44 0409 	orr.w	r4, r4, r9
34181b8e:	e790      	b.n	34181ab2 <HAL_GPIO_Init+0x2ae>
34181b90:	ea44 0409 	orr.w	r4, r4, r9
34181b94:	e786      	b.n	34181aa4 <HAL_GPIO_Init+0x2a0>
34181b96:	f04f 0c05 	mov.w	ip, #5
34181b9a:	fa0c f707 	lsl.w	r7, ip, r7
34181b9e:	433e      	orrs	r6, r7
34181ba0:	e6c4      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181ba2:	f04f 0c03 	mov.w	ip, #3
34181ba6:	fa0c f707 	lsl.w	r7, ip, r7
34181baa:	433e      	orrs	r6, r7
34181bac:	e6be      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181bae:	4770      	bx	lr
34181bb0:	f04f 0c04 	mov.w	ip, #4
34181bb4:	fa0c f707 	lsl.w	r7, ip, r7
34181bb8:	433e      	orrs	r6, r7
34181bba:	e6b7      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181bbc:	f04f 0c09 	mov.w	ip, #9
34181bc0:	fa0c f707 	lsl.w	r7, ip, r7
34181bc4:	433e      	orrs	r6, r7
34181bc6:	e6b1      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181bc8:	f04f 0c06 	mov.w	ip, #6
34181bcc:	fa0c f707 	lsl.w	r7, ip, r7
34181bd0:	433e      	orrs	r6, r7
34181bd2:	e6ab      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181bd4:	f04f 0c07 	mov.w	ip, #7
34181bd8:	fa0c f707 	lsl.w	r7, ip, r7
34181bdc:	433e      	orrs	r6, r7
34181bde:	e6a5      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181be0:	f04f 0c08 	mov.w	ip, #8
34181be4:	fa0c f707 	lsl.w	r7, ip, r7
34181be8:	433e      	orrs	r6, r7
34181bea:	e69f      	b.n	3418192c <HAL_GPIO_Init+0x128>
34181bec:	f04f 0c0a 	mov.w	ip, #10
34181bf0:	fa0c f707 	lsl.w	r7, ip, r7
34181bf4:	433e      	orrs	r6, r7
34181bf6:	e699      	b.n	3418192c <HAL_GPIO_Init+0x128>

34181bf8 <HAL_GPIO_WritePin>:
34181bf8:	b10a      	cbz	r2, 34181bfe <HAL_GPIO_WritePin+0x6>
34181bfa:	6181      	str	r1, [r0, #24]
34181bfc:	4770      	bx	lr
34181bfe:	6281      	str	r1, [r0, #40]	@ 0x28
34181c00:	4770      	bx	lr
34181c02:	bf00      	nop

34181c04 <HAL_PWREx_ConfigSupply>:
34181c04:	b538      	push	{r3, r4, r5, lr}
34181c06:	4c0b      	ldr	r4, [pc, #44]	@ (34181c34 <HAL_PWREx_ConfigSupply+0x30>)
34181c08:	6823      	ldr	r3, [r4, #0]
34181c0a:	f023 0304 	bic.w	r3, r3, #4
34181c0e:	4303      	orrs	r3, r0
34181c10:	6023      	str	r3, [r4, #0]
34181c12:	f7ff fd8b 	bl	3418172c <HAL_GetTick>
34181c16:	4605      	mov	r5, r0
34181c18:	e005      	b.n	34181c26 <HAL_PWREx_ConfigSupply+0x22>
34181c1a:	f7ff fd87 	bl	3418172c <HAL_GetTick>
34181c1e:	1b40      	subs	r0, r0, r5
34181c20:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181c24:	d804      	bhi.n	34181c30 <HAL_PWREx_ConfigSupply+0x2c>
34181c26:	6a23      	ldr	r3, [r4, #32]
34181c28:	039b      	lsls	r3, r3, #14
34181c2a:	d5f6      	bpl.n	34181c1a <HAL_PWREx_ConfigSupply+0x16>
34181c2c:	2000      	movs	r0, #0
34181c2e:	bd38      	pop	{r3, r4, r5, pc}
34181c30:	2001      	movs	r0, #1
34181c32:	bd38      	pop	{r3, r4, r5, pc}
34181c34:	56024800 	.word	0x56024800

34181c38 <HAL_PWREx_ControlVoltageScaling>:
34181c38:	b538      	push	{r3, r4, r5, lr}
34181c3a:	4c0b      	ldr	r4, [pc, #44]	@ (34181c68 <HAL_PWREx_ControlVoltageScaling+0x30>)
34181c3c:	6a23      	ldr	r3, [r4, #32]
34181c3e:	f023 0301 	bic.w	r3, r3, #1
34181c42:	4303      	orrs	r3, r0
34181c44:	6223      	str	r3, [r4, #32]
34181c46:	f7ff fd71 	bl	3418172c <HAL_GetTick>
34181c4a:	4605      	mov	r5, r0
34181c4c:	e005      	b.n	34181c5a <HAL_PWREx_ControlVoltageScaling+0x22>
34181c4e:	f7ff fd6d 	bl	3418172c <HAL_GetTick>
34181c52:	1b40      	subs	r0, r0, r5
34181c54:	f5b0 7f7a 	cmp.w	r0, #1000	@ 0x3e8
34181c58:	d804      	bhi.n	34181c64 <HAL_PWREx_ControlVoltageScaling+0x2c>
34181c5a:	6a23      	ldr	r3, [r4, #32]
34181c5c:	079b      	lsls	r3, r3, #30
34181c5e:	d5f6      	bpl.n	34181c4e <HAL_PWREx_ControlVoltageScaling+0x16>
34181c60:	2000      	movs	r0, #0
34181c62:	bd38      	pop	{r3, r4, r5, pc}
34181c64:	2001      	movs	r0, #1
34181c66:	bd38      	pop	{r3, r4, r5, pc}
34181c68:	56024800 	.word	0x56024800

34181c6c <RCC_IC_CheckPLLSources>:
34181c6c:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34181c70:	d042      	beq.n	34181cf8 <RCC_IC_CheckPLLSources+0x8c>
34181c72:	d813      	bhi.n	34181c9c <RCC_IC_CheckPLLSources+0x30>
34181c74:	2800      	cmp	r0, #0
34181c76:	d048      	beq.n	34181d0a <RCC_IC_CheckPLLSources+0x9e>
34181c78:	4b2e      	ldr	r3, [pc, #184]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181c7a:	685a      	ldr	r2, [r3, #4]
34181c7c:	0590      	lsls	r0, r2, #22
34181c7e:	d554      	bpl.n	34181d2a <RCC_IC_CheckPLLSources+0xbe>
34181c80:	2001      	movs	r0, #1
34181c82:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181c86:	d017      	beq.n	34181cb8 <RCC_IC_CheckPLLSources+0x4c>
34181c88:	d81f      	bhi.n	34181cca <RCC_IC_CheckPLLSources+0x5e>
34181c8a:	b361      	cbz	r1, 34181ce6 <RCC_IC_CheckPLLSources+0x7a>
34181c8c:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34181c90:	d127      	bne.n	34181ce2 <RCC_IC_CheckPLLSources+0x76>
34181c92:	4b28      	ldr	r3, [pc, #160]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181c94:	685a      	ldr	r2, [r3, #4]
34181c96:	0592      	lsls	r2, r2, #22
34181c98:	d540      	bpl.n	34181d1c <RCC_IC_CheckPLLSources+0xb0>
34181c9a:	4770      	bx	lr
34181c9c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34181ca0:	d141      	bne.n	34181d26 <RCC_IC_CheckPLLSources+0xba>
34181ca2:	4b24      	ldr	r3, [pc, #144]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181ca4:	685a      	ldr	r2, [r3, #4]
34181ca6:	0510      	lsls	r0, r2, #20
34181ca8:	d4ea      	bmi.n	34181c80 <RCC_IC_CheckPLLSources+0x14>
34181caa:	f8d3 00b0 	ldr.w	r0, [r3, #176]	@ 0xb0
34181cae:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34181cb2:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181cb6:	d1e7      	bne.n	34181c88 <RCC_IC_CheckPLLSources+0x1c>
34181cb8:	4b1e      	ldr	r3, [pc, #120]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181cba:	685a      	ldr	r2, [r3, #4]
34181cbc:	0551      	lsls	r1, r2, #21
34181cbe:	d4ec      	bmi.n	34181c9a <RCC_IC_CheckPLLSources+0x2e>
34181cc0:	f8d3 30a0 	ldr.w	r3, [r3, #160]	@ 0xa0
34181cc4:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181cc8:	4770      	bx	lr
34181cca:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34181cce:	d108      	bne.n	34181ce2 <RCC_IC_CheckPLLSources+0x76>
34181cd0:	4b18      	ldr	r3, [pc, #96]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181cd2:	685a      	ldr	r2, [r3, #4]
34181cd4:	0512      	lsls	r2, r2, #20
34181cd6:	bf5c      	itt	pl
34181cd8:	f8d3 30b0 	ldrpl.w	r3, [r3, #176]	@ 0xb0
34181cdc:	ea00 60d3 	andpl.w	r0, r0, r3, lsr #27
34181ce0:	4770      	bx	lr
34181ce2:	2000      	movs	r0, #0
34181ce4:	4770      	bx	lr
34181ce6:	4b13      	ldr	r3, [pc, #76]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181ce8:	685a      	ldr	r2, [r3, #4]
34181cea:	05d1      	lsls	r1, r2, #23
34181cec:	d4d5      	bmi.n	34181c9a <RCC_IC_CheckPLLSources+0x2e>
34181cee:	f8d3 3080 	ldr.w	r3, [r3, #128]	@ 0x80
34181cf2:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181cf6:	4770      	bx	lr
34181cf8:	4b0e      	ldr	r3, [pc, #56]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181cfa:	685a      	ldr	r2, [r3, #4]
34181cfc:	0552      	lsls	r2, r2, #21
34181cfe:	d4bf      	bmi.n	34181c80 <RCC_IC_CheckPLLSources+0x14>
34181d00:	f8d3 00a0 	ldr.w	r0, [r3, #160]	@ 0xa0
34181d04:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181d08:	e7bb      	b.n	34181c82 <RCC_IC_CheckPLLSources+0x16>
34181d0a:	4b0a      	ldr	r3, [pc, #40]	@ (34181d34 <RCC_IC_CheckPLLSources+0xc8>)
34181d0c:	685a      	ldr	r2, [r3, #4]
34181d0e:	05d2      	lsls	r2, r2, #23
34181d10:	d4b6      	bmi.n	34181c80 <RCC_IC_CheckPLLSources+0x14>
34181d12:	f8d3 0080 	ldr.w	r0, [r3, #128]	@ 0x80
34181d16:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181d1a:	e7b2      	b.n	34181c82 <RCC_IC_CheckPLLSources+0x16>
34181d1c:	f8d3 3090 	ldr.w	r3, [r3, #144]	@ 0x90
34181d20:	ea00 60d3 	and.w	r0, r0, r3, lsr #27
34181d24:	4770      	bx	lr
34181d26:	2000      	movs	r0, #0
34181d28:	e7ab      	b.n	34181c82 <RCC_IC_CheckPLLSources+0x16>
34181d2a:	f8d3 0090 	ldr.w	r0, [r3, #144]	@ 0x90
34181d2e:	f3c0 60c0 	ubfx	r0, r0, #27, #1
34181d32:	e7a6      	b.n	34181c82 <RCC_IC_CheckPLLSources+0x16>
34181d34:	56028000 	.word	0x56028000

34181d38 <RCC_PLL_Config>:
34181d38:	680b      	ldr	r3, [r1, #0]
34181d3a:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34181d3e:	2b02      	cmp	r3, #2
34181d40:	460c      	mov	r4, r1
34181d42:	4e66      	ldr	r6, [pc, #408]	@ (34181edc <RCC_PLL_Config+0x1a4>)
34181d44:	f8df 91a8 	ldr.w	r9, [pc, #424]	@ 34181ef0 <RCC_PLL_Config+0x1b8>
34181d48:	ea4f 1700 	mov.w	r7, r0, lsl #4
34181d4c:	d007      	beq.n	34181d5e <RCC_PLL_Config+0x26>
34181d4e:	2b03      	cmp	r3, #3
34181d50:	d06b      	beq.n	34181e2a <RCC_PLL_Config+0xf2>
34181d52:	2b01      	cmp	r3, #1
34181d54:	f000 8091 	beq.w	34181e7a <RCC_PLL_Config+0x142>
34181d58:	2000      	movs	r0, #0
34181d5a:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181d5e:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181d62:	4b5f      	ldr	r3, [pc, #380]	@ (34181ee0 <RCC_PLL_Config+0x1a8>)
34181d64:	4085      	lsls	r5, r0
34181d66:	601d      	str	r5, [r3, #0]
34181d68:	f7ff fce0 	bl	3418172c <HAL_GetTick>
34181d6c:	f8df a17c 	ldr.w	sl, [pc, #380]	@ 34181eec <RCC_PLL_Config+0x1b4>
34181d70:	4680      	mov	r8, r0
34181d72:	e005      	b.n	34181d80 <RCC_PLL_Config+0x48>
34181d74:	f7ff fcda 	bl	3418172c <HAL_GetTick>
34181d78:	eba0 0308 	sub.w	r3, r0, r8
34181d7c:	2b01      	cmp	r3, #1
34181d7e:	d851      	bhi.n	34181e24 <RCC_PLL_Config+0xec>
34181d80:	f8da 3004 	ldr.w	r3, [sl, #4]
34181d84:	ea35 0303 	bics.w	r3, r5, r3
34181d88:	d0f4      	beq.n	34181d74 <RCC_PLL_Config+0x3c>
34181d8a:	f857 3009 	ldr.w	r3, [r7, r9]
34181d8e:	4a55      	ldr	r2, [pc, #340]	@ (34181ee4 <RCC_PLL_Config+0x1ac>)
34181d90:	f043 0304 	orr.w	r3, r3, #4
34181d94:	f847 3009 	str.w	r3, [r7, r9]
34181d98:	59bb      	ldr	r3, [r7, r6]
34181d9a:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181d9e:	51bb      	str	r3, [r7, r6]
34181da0:	6923      	ldr	r3, [r4, #16]
34181da2:	68a1      	ldr	r1, [r4, #8]
34181da4:	021b      	lsls	r3, r3, #8
34181da6:	ea43 5301 	orr.w	r3, r3, r1, lsl #20
34181daa:	6861      	ldr	r1, [r4, #4]
34181dac:	59b8      	ldr	r0, [r7, r6]
34181dae:	430b      	orrs	r3, r1
34181db0:	494d      	ldr	r1, [pc, #308]	@ (34181ee8 <RCC_PLL_Config+0x1b0>)
34181db2:	4001      	ands	r1, r0
34181db4:	430b      	orrs	r3, r1
34181db6:	51bb      	str	r3, [r7, r6]
34181db8:	69a3      	ldr	r3, [r4, #24]
34181dba:	f857 1009 	ldr.w	r1, [r7, r9]
34181dbe:	6960      	ldr	r0, [r4, #20]
34181dc0:	061b      	lsls	r3, r3, #24
34181dc2:	f021 517c 	bic.w	r1, r1, #1056964608	@ 0x3f000000
34181dc6:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34181dca:	430b      	orrs	r3, r1
34181dcc:	f847 3009 	str.w	r3, [r7, r9]
34181dd0:	58bb      	ldr	r3, [r7, r2]
34181dd2:	68e1      	ldr	r1, [r4, #12]
34181dd4:	f003 437f 	and.w	r3, r3, #4278190080	@ 0xff000000
34181dd8:	430b      	orrs	r3, r1
34181dda:	50bb      	str	r3, [r7, r2]
34181ddc:	f857 3009 	ldr.w	r3, [r7, r9]
34181de0:	f023 0308 	bic.w	r3, r3, #8
34181de4:	f847 3009 	str.w	r3, [r7, r9]
34181de8:	68e3      	ldr	r3, [r4, #12]
34181dea:	b12b      	cbz	r3, 34181df8 <RCC_PLL_Config+0xc0>
34181dec:	f857 3009 	ldr.w	r3, [r7, r9]
34181df0:	f043 030a 	orr.w	r3, r3, #10
34181df4:	f847 3009 	str.w	r3, [r7, r9]
34181df8:	f857 3009 	ldr.w	r3, [r7, r9]
34181dfc:	4e3b      	ldr	r6, [pc, #236]	@ (34181eec <RCC_PLL_Config+0x1b4>)
34181dfe:	f043 4380 	orr.w	r3, r3, #1073741824	@ 0x40000000
34181e02:	f043 0301 	orr.w	r3, r3, #1
34181e06:	f847 3009 	str.w	r3, [r7, r9]
34181e0a:	f8c6 5800 	str.w	r5, [r6, #2048]	@ 0x800
34181e0e:	f7ff fc8d 	bl	3418172c <HAL_GetTick>
34181e12:	4604      	mov	r4, r0
34181e14:	6873      	ldr	r3, [r6, #4]
34181e16:	421d      	tst	r5, r3
34181e18:	d19e      	bne.n	34181d58 <RCC_PLL_Config+0x20>
34181e1a:	f7ff fc87 	bl	3418172c <HAL_GetTick>
34181e1e:	1b00      	subs	r0, r0, r4
34181e20:	2801      	cmp	r0, #1
34181e22:	d9f7      	bls.n	34181e14 <RCC_PLL_Config+0xdc>
34181e24:	2003      	movs	r0, #3
34181e26:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34181e2a:	684b      	ldr	r3, [r1, #4]
34181e2c:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
34181e30:	d04e      	beq.n	34181ed0 <RCC_PLL_Config+0x198>
34181e32:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181e36:	d046      	beq.n	34181ec6 <RCC_PLL_Config+0x18e>
34181e38:	2b00      	cmp	r3, #0
34181e3a:	d03e      	beq.n	34181eba <RCC_PLL_Config+0x182>
34181e3c:	f44f 7580 	mov.w	r5, #256	@ 0x100
34181e40:	4b27      	ldr	r3, [pc, #156]	@ (34181ee0 <RCC_PLL_Config+0x1a8>)
34181e42:	4085      	lsls	r5, r0
34181e44:	601d      	str	r5, [r3, #0]
34181e46:	f7ff fc71 	bl	3418172c <HAL_GetTick>
34181e4a:	f8df 90a0 	ldr.w	r9, [pc, #160]	@ 34181eec <RCC_PLL_Config+0x1b4>
34181e4e:	4680      	mov	r8, r0
34181e50:	e005      	b.n	34181e5e <RCC_PLL_Config+0x126>
34181e52:	f7ff fc6b 	bl	3418172c <HAL_GetTick>
34181e56:	eba0 0308 	sub.w	r3, r0, r8
34181e5a:	2b01      	cmp	r3, #1
34181e5c:	d8e2      	bhi.n	34181e24 <RCC_PLL_Config+0xec>
34181e5e:	f8d9 3004 	ldr.w	r3, [r9, #4]
34181e62:	ea35 0303 	bics.w	r3, r5, r3
34181e66:	d0f4      	beq.n	34181e52 <RCC_PLL_Config+0x11a>
34181e68:	59bb      	ldr	r3, [r7, r6]
34181e6a:	6862      	ldr	r2, [r4, #4]
34181e6c:	f023 43f0 	bic.w	r3, r3, #2013265920	@ 0x78000000
34181e70:	4313      	orrs	r3, r2
34181e72:	f043 6300 	orr.w	r3, r3, #134217728	@ 0x8000000
34181e76:	51bb      	str	r3, [r7, r6]
34181e78:	e76e      	b.n	34181d58 <RCC_PLL_Config+0x20>
34181e7a:	f44f 7480 	mov.w	r4, #256	@ 0x100
34181e7e:	f857 3009 	ldr.w	r3, [r7, r9]
34181e82:	4084      	lsls	r4, r0
34181e84:	f023 4380 	bic.w	r3, r3, #1073741824	@ 0x40000000
34181e88:	f847 3009 	str.w	r3, [r7, r9]
34181e8c:	4b14      	ldr	r3, [pc, #80]	@ (34181ee0 <RCC_PLL_Config+0x1a8>)
34181e8e:	f8df 805c 	ldr.w	r8, [pc, #92]	@ 34181eec <RCC_PLL_Config+0x1b4>
34181e92:	601c      	str	r4, [r3, #0]
34181e94:	f7ff fc4a 	bl	3418172c <HAL_GetTick>
34181e98:	4605      	mov	r5, r0
34181e9a:	e004      	b.n	34181ea6 <RCC_PLL_Config+0x16e>
34181e9c:	f7ff fc46 	bl	3418172c <HAL_GetTick>
34181ea0:	1b43      	subs	r3, r0, r5
34181ea2:	2b01      	cmp	r3, #1
34181ea4:	d8be      	bhi.n	34181e24 <RCC_PLL_Config+0xec>
34181ea6:	f8d8 3004 	ldr.w	r3, [r8, #4]
34181eaa:	ea34 0303 	bics.w	r3, r4, r3
34181eae:	d0f5      	beq.n	34181e9c <RCC_PLL_Config+0x164>
34181eb0:	59bb      	ldr	r3, [r7, r6]
34181eb2:	f023 6300 	bic.w	r3, r3, #134217728	@ 0x8000000
34181eb6:	51bb      	str	r3, [r7, r6]
34181eb8:	e74e      	b.n	34181d58 <RCC_PLL_Config+0x20>
34181eba:	4b0c      	ldr	r3, [pc, #48]	@ (34181eec <RCC_PLL_Config+0x1b4>)
34181ebc:	685b      	ldr	r3, [r3, #4]
34181ebe:	0719      	lsls	r1, r3, #28
34181ec0:	d4bc      	bmi.n	34181e3c <RCC_PLL_Config+0x104>
34181ec2:	2001      	movs	r0, #1
34181ec4:	e749      	b.n	34181d5a <RCC_PLL_Config+0x22>
34181ec6:	4b09      	ldr	r3, [pc, #36]	@ (34181eec <RCC_PLL_Config+0x1b4>)
34181ec8:	685b      	ldr	r3, [r3, #4]
34181eca:	06db      	lsls	r3, r3, #27
34181ecc:	d4b6      	bmi.n	34181e3c <RCC_PLL_Config+0x104>
34181ece:	e7f8      	b.n	34181ec2 <RCC_PLL_Config+0x18a>
34181ed0:	4b06      	ldr	r3, [pc, #24]	@ (34181eec <RCC_PLL_Config+0x1b4>)
34181ed2:	685b      	ldr	r3, [r3, #4]
34181ed4:	075a      	lsls	r2, r3, #29
34181ed6:	d4b1      	bmi.n	34181e3c <RCC_PLL_Config+0x104>
34181ed8:	e7f3      	b.n	34181ec2 <RCC_PLL_Config+0x18a>
34181eda:	bf00      	nop
34181edc:	56028080 	.word	0x56028080
34181ee0:	56029000 	.word	0x56029000
34181ee4:	56028084 	.word	0x56028084
34181ee8:	8c0000ff 	.word	0x8c0000ff
34181eec:	56028000 	.word	0x56028000
34181ef0:	56028088 	.word	0x56028088

34181ef4 <HAL_RCC_OscConfig>:
34181ef4:	2800      	cmp	r0, #0
34181ef6:	f000 8291 	beq.w	3418241c <HAL_RCC_OscConfig+0x528>
34181efa:	4b9a      	ldr	r3, [pc, #616]	@ (34182164 <HAL_RCC_OscConfig+0x270>)
34181efc:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34181f00:	6a1d      	ldr	r5, [r3, #32]
34181f02:	6a1e      	ldr	r6, [r3, #32]
34181f04:	f8d3 7080 	ldr.w	r7, [r3, #128]	@ 0x80
34181f08:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34181f0c:	b083      	sub	sp, #12
34181f0e:	f002 48e0 	and.w	r8, r2, #1879048192	@ 0x70000000
34181f12:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
34181f16:	4604      	mov	r4, r0
34181f18:	f002 4be0 	and.w	fp, r2, #1879048192	@ 0x70000000
34181f1c:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
34181f20:	685b      	ldr	r3, [r3, #4]
34181f22:	f405 1540 	and.w	r5, r5, #3145728	@ 0x300000
34181f26:	9300      	str	r3, [sp, #0]
34181f28:	f002 43e0 	and.w	r3, r2, #1879048192	@ 0x70000000
34181f2c:	9301      	str	r3, [sp, #4]
34181f2e:	6803      	ldr	r3, [r0, #0]
34181f30:	f006 5640 	and.w	r6, r6, #805306368	@ 0x30000000
34181f34:	07d9      	lsls	r1, r3, #31
34181f36:	f007 47e0 	and.w	r7, r7, #1879048192	@ 0x70000000
34181f3a:	d53c      	bpl.n	34181fb6 <HAL_RCC_OscConfig+0xc2>
34181f3c:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34181f40:	f000 80dd 	beq.w	341820fe <HAL_RCC_OscConfig+0x20a>
34181f44:	f1b6 5f00 	cmp.w	r6, #536870912	@ 0x20000000
34181f48:	f000 80d9 	beq.w	341820fe <HAL_RCC_OscConfig+0x20a>
34181f4c:	f1b7 5f00 	cmp.w	r7, #536870912	@ 0x20000000
34181f50:	f000 80d1 	beq.w	341820f6 <HAL_RCC_OscConfig+0x202>
34181f54:	f1b8 5f00 	cmp.w	r8, #536870912	@ 0x20000000
34181f58:	f000 8276 	beq.w	34182448 <HAL_RCC_OscConfig+0x554>
34181f5c:	f1bb 5f00 	cmp.w	fp, #536870912	@ 0x20000000
34181f60:	f000 82f1 	beq.w	34182546 <HAL_RCC_OscConfig+0x652>
34181f64:	9b01      	ldr	r3, [sp, #4]
34181f66:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34181f6a:	f000 82f1 	beq.w	34182550 <HAL_RCC_OscConfig+0x65c>
34181f6e:	6863      	ldr	r3, [r4, #4]
34181f70:	2b10      	cmp	r3, #16
34181f72:	f000 833e 	beq.w	341825f2 <HAL_RCC_OscConfig+0x6fe>
34181f76:	2b00      	cmp	r3, #0
34181f78:	f040 827c 	bne.w	34182474 <HAL_RCC_OscConfig+0x580>
34181f7c:	2210      	movs	r2, #16
34181f7e:	4b7a      	ldr	r3, [pc, #488]	@ (34182168 <HAL_RCC_OscConfig+0x274>)
34181f80:	601a      	str	r2, [r3, #0]
34181f82:	4a78      	ldr	r2, [pc, #480]	@ (34182164 <HAL_RCC_OscConfig+0x270>)
34181f84:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34181f86:	f423 33c0 	bic.w	r3, r3, #98304	@ 0x18000
34181f8a:	6553      	str	r3, [r2, #84]	@ 0x54
34181f8c:	f7ff fbce 	bl	3418172c <HAL_GetTick>
34181f90:	6863      	ldr	r3, [r4, #4]
34181f92:	4681      	mov	r9, r0
34181f94:	f8df a1cc 	ldr.w	sl, [pc, #460]	@ 34182164 <HAL_RCC_OscConfig+0x270>
34181f98:	2b00      	cmp	r3, #0
34181f9a:	f000 8266 	beq.w	3418246a <HAL_RCC_OscConfig+0x576>
34181f9e:	e005      	b.n	34181fac <HAL_RCC_OscConfig+0xb8>
34181fa0:	f7ff fbc4 	bl	3418172c <HAL_GetTick>
34181fa4:	eba0 0009 	sub.w	r0, r0, r9
34181fa8:	2864      	cmp	r0, #100	@ 0x64
34181faa:	d83c      	bhi.n	34182026 <HAL_RCC_OscConfig+0x132>
34181fac:	f8da 3004 	ldr.w	r3, [sl, #4]
34181fb0:	06db      	lsls	r3, r3, #27
34181fb2:	d5f5      	bpl.n	34181fa0 <HAL_RCC_OscConfig+0xac>
34181fb4:	6823      	ldr	r3, [r4, #0]
34181fb6:	0799      	lsls	r1, r3, #30
34181fb8:	d439      	bmi.n	3418202e <HAL_RCC_OscConfig+0x13a>
34181fba:	06d9      	lsls	r1, r3, #27
34181fbc:	d553      	bpl.n	34182066 <HAL_RCC_OscConfig+0x172>
34181fbe:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34181fc2:	f000 8189 	beq.w	341822d8 <HAL_RCC_OscConfig+0x3e4>
34181fc6:	f1b6 5f80 	cmp.w	r6, #268435456	@ 0x10000000
34181fca:	f000 8185 	beq.w	341822d8 <HAL_RCC_OscConfig+0x3e4>
34181fce:	f1b7 5f80 	cmp.w	r7, #268435456	@ 0x10000000
34181fd2:	f000 817d 	beq.w	341822d0 <HAL_RCC_OscConfig+0x3dc>
34181fd6:	f1b8 5f80 	cmp.w	r8, #268435456	@ 0x10000000
34181fda:	f000 830e 	beq.w	341825fa <HAL_RCC_OscConfig+0x706>
34181fde:	f1bb 5f80 	cmp.w	fp, #268435456	@ 0x10000000
34181fe2:	f000 8288 	beq.w	341824f6 <HAL_RCC_OscConfig+0x602>
34181fe6:	9a01      	ldr	r2, [sp, #4]
34181fe8:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34181fec:	f000 8288 	beq.w	34182500 <HAL_RCC_OscConfig+0x60c>
34181ff0:	69e3      	ldr	r3, [r4, #28]
34181ff2:	2b00      	cmp	r3, #0
34181ff4:	f000 832c 	beq.w	34182650 <HAL_RCC_OscConfig+0x75c>
34181ff8:	2204      	movs	r2, #4
34181ffa:	4f5a      	ldr	r7, [pc, #360]	@ (34182164 <HAL_RCC_OscConfig+0x270>)
34181ffc:	6a21      	ldr	r1, [r4, #32]
34181ffe:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
34182000:	f423 7300 	bic.w	r3, r3, #512	@ 0x200
34182004:	430b      	orrs	r3, r1
34182006:	647b      	str	r3, [r7, #68]	@ 0x44
34182008:	f8c7 2800 	str.w	r2, [r7, #2048]	@ 0x800
3418200c:	f7ff fb8e 	bl	3418172c <HAL_GetTick>
34182010:	4680      	mov	r8, r0
34182012:	687b      	ldr	r3, [r7, #4]
34182014:	075a      	lsls	r2, r3, #29
34182016:	f100 8329 	bmi.w	3418266c <HAL_RCC_OscConfig+0x778>
3418201a:	f7ff fb87 	bl	3418172c <HAL_GetTick>
3418201e:	eba0 0308 	sub.w	r3, r0, r8
34182022:	2b01      	cmp	r3, #1
34182024:	d9f5      	bls.n	34182012 <HAL_RCC_OscConfig+0x11e>
34182026:	2003      	movs	r0, #3
34182028:	b003      	add	sp, #12
3418202a:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418202e:	b13d      	cbz	r5, 34182040 <HAL_RCC_OscConfig+0x14c>
34182030:	b136      	cbz	r6, 34182040 <HAL_RCC_OscConfig+0x14c>
34182032:	2f00      	cmp	r7, #0
34182034:	f040 81bd 	bne.w	341823b2 <HAL_RCC_OscConfig+0x4be>
34182038:	9a00      	ldr	r2, [sp, #0]
3418203a:	05d2      	lsls	r2, r2, #23
3418203c:	f140 81b9 	bpl.w	341823b2 <HAL_RCC_OscConfig+0x4be>
34182040:	68e2      	ldr	r2, [r4, #12]
34182042:	2a00      	cmp	r2, #0
34182044:	d05d      	beq.n	34182102 <HAL_RCC_OscConfig+0x20e>
34182046:	4947      	ldr	r1, [pc, #284]	@ (34182164 <HAL_RCC_OscConfig+0x270>)
34182048:	6920      	ldr	r0, [r4, #16]
3418204a:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
3418204c:	f422 72c0 	bic.w	r2, r2, #384	@ 0x180
34182050:	4302      	orrs	r2, r0
34182052:	648a      	str	r2, [r1, #72]	@ 0x48
34182054:	6c8a      	ldr	r2, [r1, #72]	@ 0x48
34182056:	6960      	ldr	r0, [r4, #20]
34182058:	f422 02fe 	bic.w	r2, r2, #8323072	@ 0x7f0000
3418205c:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
34182060:	648a      	str	r2, [r1, #72]	@ 0x48
34182062:	06d9      	lsls	r1, r3, #27
34182064:	d4ab      	bmi.n	34181fbe <HAL_RCC_OscConfig+0xca>
34182066:	071f      	lsls	r7, r3, #28
34182068:	d516      	bpl.n	34182098 <HAL_RCC_OscConfig+0x1a4>
3418206a:	69a3      	ldr	r3, [r4, #24]
3418206c:	2b00      	cmp	r3, #0
3418206e:	f000 81d7 	beq.w	34182420 <HAL_RCC_OscConfig+0x52c>
34182072:	2301      	movs	r3, #1
34182074:	f8df 80ec 	ldr.w	r8, [pc, #236]	@ 34182164 <HAL_RCC_OscConfig+0x270>
34182078:	f8c8 3800 	str.w	r3, [r8, #2048]	@ 0x800
3418207c:	f7ff fb56 	bl	3418172c <HAL_GetTick>
34182080:	4607      	mov	r7, r0
34182082:	e004      	b.n	3418208e <HAL_RCC_OscConfig+0x19a>
34182084:	f7ff fb52 	bl	3418172c <HAL_GetTick>
34182088:	1bc0      	subs	r0, r0, r7
3418208a:	2801      	cmp	r0, #1
3418208c:	d8cb      	bhi.n	34182026 <HAL_RCC_OscConfig+0x132>
3418208e:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182092:	07d8      	lsls	r0, r3, #31
34182094:	d5f6      	bpl.n	34182084 <HAL_RCC_OscConfig+0x190>
34182096:	6823      	ldr	r3, [r4, #0]
34182098:	075a      	lsls	r2, r3, #29
3418209a:	d536      	bpl.n	3418210a <HAL_RCC_OscConfig+0x216>
3418209c:	68a3      	ldr	r3, [r4, #8]
3418209e:	2b02      	cmp	r3, #2
341820a0:	f000 824d 	beq.w	3418253e <HAL_RCC_OscConfig+0x64a>
341820a4:	2b00      	cmp	r3, #0
341820a6:	f000 8168 	beq.w	3418237a <HAL_RCC_OscConfig+0x486>
341820aa:	f248 0202 	movw	r2, #32770	@ 0x8002
341820ae:	4293      	cmp	r3, r2
341820b0:	f000 82eb 	beq.w	3418268a <HAL_RCC_OscConfig+0x796>
341820b4:	4a2d      	ldr	r2, [pc, #180]	@ (3418216c <HAL_RCC_OscConfig+0x278>)
341820b6:	2102      	movs	r1, #2
341820b8:	4293      	cmp	r3, r2
341820ba:	f000 82f3 	beq.w	341826a4 <HAL_RCC_OscConfig+0x7b0>
341820be:	4a2a      	ldr	r2, [pc, #168]	@ (34182168 <HAL_RCC_OscConfig+0x274>)
341820c0:	4b28      	ldr	r3, [pc, #160]	@ (34182164 <HAL_RCC_OscConfig+0x270>)
341820c2:	6011      	str	r1, [r2, #0]
341820c4:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341820c6:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
341820ca:	641a      	str	r2, [r3, #64]	@ 0x40
341820cc:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341820ce:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
341820d2:	641a      	str	r2, [r3, #64]	@ 0x40
341820d4:	f7ff fb2a 	bl	3418172c <HAL_GetTick>
341820d8:	4607      	mov	r7, r0
341820da:	f8df 8088 	ldr.w	r8, [pc, #136]	@ 34182164 <HAL_RCC_OscConfig+0x270>
341820de:	f8d8 3004 	ldr.w	r3, [r8, #4]
341820e2:	079b      	lsls	r3, r3, #30
341820e4:	d411      	bmi.n	3418210a <HAL_RCC_OscConfig+0x216>
341820e6:	f7ff fb21 	bl	3418172c <HAL_GetTick>
341820ea:	f241 3388 	movw	r3, #5000	@ 0x1388
341820ee:	1bc0      	subs	r0, r0, r7
341820f0:	4298      	cmp	r0, r3
341820f2:	d9f4      	bls.n	341820de <HAL_RCC_OscConfig+0x1ea>
341820f4:	e797      	b.n	34182026 <HAL_RCC_OscConfig+0x132>
341820f6:	9b00      	ldr	r3, [sp, #0]
341820f8:	05da      	lsls	r2, r3, #23
341820fa:	f57f af2b 	bpl.w	34181f54 <HAL_RCC_OscConfig+0x60>
341820fe:	6863      	ldr	r3, [r4, #4]
34182100:	b9a3      	cbnz	r3, 3418212c <HAL_RCC_OscConfig+0x238>
34182102:	2001      	movs	r0, #1
34182104:	b003      	add	sp, #12
34182106:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418210a:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
3418210c:	bb82      	cbnz	r2, 34182170 <HAL_RCC_OscConfig+0x27c>
3418210e:	6c62      	ldr	r2, [r4, #68]	@ 0x44
34182110:	2a00      	cmp	r2, #0
34182112:	d161      	bne.n	341821d8 <HAL_RCC_OscConfig+0x2e4>
34182114:	6e22      	ldr	r2, [r4, #96]	@ 0x60
34182116:	2a00      	cmp	r2, #0
34182118:	f040 809c 	bne.w	34182254 <HAL_RCC_OscConfig+0x360>
3418211c:	6fe2      	ldr	r2, [r4, #124]	@ 0x7c
3418211e:	2a00      	cmp	r2, #0
34182120:	f040 80ea 	bne.w	341822f8 <HAL_RCC_OscConfig+0x404>
34182124:	2000      	movs	r0, #0
34182126:	b003      	add	sp, #12
34182128:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418212c:	f7ff fafe 	bl	3418172c <HAL_GetTick>
34182130:	f8df a030 	ldr.w	sl, [pc, #48]	@ 34182164 <HAL_RCC_OscConfig+0x270>
34182134:	4681      	mov	r9, r0
34182136:	e006      	b.n	34182146 <HAL_RCC_OscConfig+0x252>
34182138:	f7ff faf8 	bl	3418172c <HAL_GetTick>
3418213c:	eba0 0009 	sub.w	r0, r0, r9
34182140:	2864      	cmp	r0, #100	@ 0x64
34182142:	f63f af70 	bhi.w	34182026 <HAL_RCC_OscConfig+0x132>
34182146:	f8da 3004 	ldr.w	r3, [sl, #4]
3418214a:	06da      	lsls	r2, r3, #27
3418214c:	d5f4      	bpl.n	34182138 <HAL_RCC_OscConfig+0x244>
3418214e:	f7ff faed 	bl	3418172c <HAL_GetTick>
34182152:	4681      	mov	r9, r0
34182154:	f7ff faea 	bl	3418172c <HAL_GetTick>
34182158:	eba0 0009 	sub.w	r0, r0, r9
3418215c:	2801      	cmp	r0, #1
3418215e:	d9f9      	bls.n	34182154 <HAL_RCC_OscConfig+0x260>
34182160:	e728      	b.n	34181fb4 <HAL_RCC_OscConfig+0xc0>
34182162:	bf00      	nop
34182164:	56028000 	.word	0x56028000
34182168:	56029000 	.word	0x56029000
3418216c:	00018002 	.word	0x00018002
34182170:	4fb8      	ldr	r7, [pc, #736]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182172:	6ba3      	ldr	r3, [r4, #56]	@ 0x38
34182174:	6b20      	ldr	r0, [r4, #48]	@ 0x30
34182176:	f8d7 1080 	ldr.w	r1, [r7, #128]	@ 0x80
3418217a:	021b      	lsls	r3, r3, #8
3418217c:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182180:	6ae0      	ldr	r0, [r4, #44]	@ 0x2c
34182182:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182186:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
3418218a:	4303      	orrs	r3, r0
3418218c:	4299      	cmp	r1, r3
3418218e:	f000 81e4 	beq.w	3418255a <HAL_RCC_OscConfig+0x666>
34182192:	4bb0      	ldr	r3, [pc, #704]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182194:	685b      	ldr	r3, [r3, #4]
34182196:	4baf      	ldr	r3, [pc, #700]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182198:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
3418219c:	f8d3 10c4 	ldr.w	r1, [r3, #196]	@ 0xc4
341821a0:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
341821a4:	f8d3 00d8 	ldr.w	r0, [r3, #216]	@ 0xd8
341821a8:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
341821ac:	f000 81ad 	beq.w	3418250a <HAL_RCC_OscConfig+0x616>
341821b0:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
341821b4:	d108      	bne.n	341821c8 <HAL_RCC_OscConfig+0x2d4>
341821b6:	f012 5f40 	tst.w	r2, #805306368	@ 0x30000000
341821ba:	d0a2      	beq.n	34182102 <HAL_RCC_OscConfig+0x20e>
341821bc:	f010 5f40 	tst.w	r0, #805306368	@ 0x30000000
341821c0:	d09f      	beq.n	34182102 <HAL_RCC_OscConfig+0x20e>
341821c2:	f013 5f40 	tst.w	r3, #805306368	@ 0x30000000
341821c6:	d09c      	beq.n	34182102 <HAL_RCC_OscConfig+0x20e>
341821c8:	2000      	movs	r0, #0
341821ca:	f104 0128 	add.w	r1, r4, #40	@ 0x28
341821ce:	f7ff fdb3 	bl	34181d38 <RCC_PLL_Config>
341821d2:	2800      	cmp	r0, #0
341821d4:	d09b      	beq.n	3418210e <HAL_RCC_OscConfig+0x21a>
341821d6:	e794      	b.n	34182102 <HAL_RCC_OscConfig+0x20e>
341821d8:	4f9e      	ldr	r7, [pc, #632]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
341821da:	6d63      	ldr	r3, [r4, #84]	@ 0x54
341821dc:	6ce0      	ldr	r0, [r4, #76]	@ 0x4c
341821de:	f8d7 1090 	ldr.w	r1, [r7, #144]	@ 0x90
341821e2:	021b      	lsls	r3, r3, #8
341821e4:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
341821e8:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341821ea:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
341821ee:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
341821f2:	4303      	orrs	r3, r0
341821f4:	4299      	cmp	r1, r3
341821f6:	f000 81d6 	beq.w	341825a6 <HAL_RCC_OscConfig+0x6b2>
341821fa:	4b96      	ldr	r3, [pc, #600]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
341821fc:	685b      	ldr	r3, [r3, #4]
341821fe:	4b95      	ldr	r3, [pc, #596]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182200:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182204:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182208:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
3418220c:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182210:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182214:	f000 817e 	beq.w	34182514 <HAL_RCC_OscConfig+0x620>
34182218:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
3418221c:	d111      	bne.n	34182242 <HAL_RCC_OscConfig+0x34e>
3418221e:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182222:	f1b2 5f80 	cmp.w	r2, #268435456	@ 0x10000000
34182226:	f43f af6c 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
3418222a:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
3418222e:	f1b1 5f80 	cmp.w	r1, #268435456	@ 0x10000000
34182232:	f43f af66 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
34182236:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418223a:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418223e:	f43f af60 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
34182242:	2001      	movs	r0, #1
34182244:	f104 0144 	add.w	r1, r4, #68	@ 0x44
34182248:	f7ff fd76 	bl	34181d38 <RCC_PLL_Config>
3418224c:	2800      	cmp	r0, #0
3418224e:	f43f af61 	beq.w	34182114 <HAL_RCC_OscConfig+0x220>
34182252:	e756      	b.n	34182102 <HAL_RCC_OscConfig+0x20e>
34182254:	4f7f      	ldr	r7, [pc, #508]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182256:	6f23      	ldr	r3, [r4, #112]	@ 0x70
34182258:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
3418225a:	f8d7 10a0 	ldr.w	r1, [r7, #160]	@ 0xa0
3418225e:	021b      	lsls	r3, r3, #8
34182260:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
34182264:	6e60      	ldr	r0, [r4, #100]	@ 0x64
34182266:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
3418226a:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
3418226e:	4303      	orrs	r3, r0
34182270:	4299      	cmp	r1, r3
34182272:	f000 81c7 	beq.w	34182604 <HAL_RCC_OscConfig+0x710>
34182276:	4b77      	ldr	r3, [pc, #476]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182278:	685b      	ldr	r3, [r3, #4]
3418227a:	4b76      	ldr	r3, [pc, #472]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
3418227c:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
34182280:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
34182284:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182288:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
3418228c:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182290:	f000 8147 	beq.w	34182522 <HAL_RCC_OscConfig+0x62e>
34182294:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182298:	d111      	bne.n	341822be <HAL_RCC_OscConfig+0x3ca>
3418229a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
3418229e:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
341822a2:	f43f af2e 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
341822a6:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
341822aa:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341822ae:	f43f af28 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
341822b2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341822b6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341822ba:	f43f af22 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
341822be:	2002      	movs	r0, #2
341822c0:	f104 0160 	add.w	r1, r4, #96	@ 0x60
341822c4:	f7ff fd38 	bl	34181d38 <RCC_PLL_Config>
341822c8:	2800      	cmp	r0, #0
341822ca:	f43f af27 	beq.w	3418211c <HAL_RCC_OscConfig+0x228>
341822ce:	e718      	b.n	34182102 <HAL_RCC_OscConfig+0x20e>
341822d0:	9a00      	ldr	r2, [sp, #0]
341822d2:	05d2      	lsls	r2, r2, #23
341822d4:	f57f ae7f 	bpl.w	34181fd6 <HAL_RCC_OscConfig+0xe2>
341822d8:	69e2      	ldr	r2, [r4, #28]
341822da:	2a00      	cmp	r2, #0
341822dc:	f43f af11 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
341822e0:	495c      	ldr	r1, [pc, #368]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
341822e2:	6a60      	ldr	r0, [r4, #36]	@ 0x24
341822e4:	6c4a      	ldr	r2, [r1, #68]	@ 0x44
341822e6:	071f      	lsls	r7, r3, #28
341822e8:	f422 12f8 	bic.w	r2, r2, #2031616	@ 0x1f0000
341822ec:	ea42 4200 	orr.w	r2, r2, r0, lsl #16
341822f0:	644a      	str	r2, [r1, #68]	@ 0x44
341822f2:	f57f aed1 	bpl.w	34182098 <HAL_RCC_OscConfig+0x1a4>
341822f6:	e6b8      	b.n	3418206a <HAL_RCC_OscConfig+0x176>
341822f8:	4f56      	ldr	r7, [pc, #344]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
341822fa:	f8d4 308c 	ldr.w	r3, [r4, #140]	@ 0x8c
341822fe:	f8d4 0084 	ldr.w	r0, [r4, #132]	@ 0x84
34182302:	f8d7 10b0 	ldr.w	r1, [r7, #176]	@ 0xb0
34182306:	021b      	lsls	r3, r3, #8
34182308:	ea43 5300 	orr.w	r3, r3, r0, lsl #20
3418230c:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
34182310:	f021 410c 	bic.w	r1, r1, #2348810240	@ 0x8c000000
34182314:	f021 01ff 	bic.w	r1, r1, #255	@ 0xff
34182318:	4303      	orrs	r3, r0
3418231a:	4299      	cmp	r1, r3
3418231c:	f000 80bc 	beq.w	34182498 <HAL_RCC_OscConfig+0x5a4>
34182320:	4b4c      	ldr	r3, [pc, #304]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182322:	685b      	ldr	r3, [r3, #4]
34182324:	4b4b      	ldr	r3, [pc, #300]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182326:	f5b5 1f40 	cmp.w	r5, #3145728	@ 0x300000
3418232a:	f8d3 00c4 	ldr.w	r0, [r3, #196]	@ 0xc4
3418232e:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182332:	f8d3 10d8 	ldr.w	r1, [r3, #216]	@ 0xd8
34182336:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
3418233a:	f000 80f9 	beq.w	34182530 <HAL_RCC_OscConfig+0x63c>
3418233e:	f1b6 5f40 	cmp.w	r6, #805306368	@ 0x30000000
34182342:	d111      	bne.n	34182368 <HAL_RCC_OscConfig+0x474>
34182344:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182348:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
3418234c:	f43f aed9 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
34182350:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182354:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182358:	f43f aed3 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
3418235c:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182360:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182364:	f43f aecd 	beq.w	34182102 <HAL_RCC_OscConfig+0x20e>
34182368:	2003      	movs	r0, #3
3418236a:	f104 017c 	add.w	r1, r4, #124	@ 0x7c
3418236e:	f7ff fce3 	bl	34181d38 <RCC_PLL_Config>
34182372:	3800      	subs	r0, #0
34182374:	bf18      	it	ne
34182376:	2001      	movne	r0, #1
34182378:	e6c4      	b.n	34182104 <HAL_RCC_OscConfig+0x210>
3418237a:	2202      	movs	r2, #2
3418237c:	4b36      	ldr	r3, [pc, #216]	@ (34182458 <HAL_RCC_OscConfig+0x564>)
3418237e:	4f35      	ldr	r7, [pc, #212]	@ (34182454 <HAL_RCC_OscConfig+0x560>)
34182380:	601a      	str	r2, [r3, #0]
34182382:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
34182384:	f423 3380 	bic.w	r3, r3, #65536	@ 0x10000
34182388:	643b      	str	r3, [r7, #64]	@ 0x40
3418238a:	6c3b      	ldr	r3, [r7, #64]	@ 0x40
3418238c:	f423 4300 	bic.w	r3, r3, #32768	@ 0x8000
34182390:	643b      	str	r3, [r7, #64]	@ 0x40
34182392:	f7ff f9cb 	bl	3418172c <HAL_GetTick>
34182396:	4680      	mov	r8, r0
34182398:	687b      	ldr	r3, [r7, #4]
3418239a:	0798      	lsls	r0, r3, #30
3418239c:	f57f aeb5 	bpl.w	3418210a <HAL_RCC_OscConfig+0x216>
341823a0:	f7ff f9c4 	bl	3418172c <HAL_GetTick>
341823a4:	f241 3388 	movw	r3, #5000	@ 0x1388
341823a8:	eba0 0008 	sub.w	r0, r0, r8
341823ac:	4298      	cmp	r0, r3
341823ae:	d9f3      	bls.n	34182398 <HAL_RCC_OscConfig+0x4a4>
341823b0:	e639      	b.n	34182026 <HAL_RCC_OscConfig+0x132>
341823b2:	f1b8 0f00 	cmp.w	r8, #0
341823b6:	f000 8099 	beq.w	341824ec <HAL_RCC_OscConfig+0x5f8>
341823ba:	f1bb 0f00 	cmp.w	fp, #0
341823be:	d103      	bne.n	341823c8 <HAL_RCC_OscConfig+0x4d4>
341823c0:	9a00      	ldr	r2, [sp, #0]
341823c2:	0551      	lsls	r1, r2, #21
341823c4:	f53f ae3c 	bmi.w	34182040 <HAL_RCC_OscConfig+0x14c>
341823c8:	9a01      	ldr	r2, [sp, #4]
341823ca:	b91a      	cbnz	r2, 341823d4 <HAL_RCC_OscConfig+0x4e0>
341823cc:	9a00      	ldr	r2, [sp, #0]
341823ce:	0512      	lsls	r2, r2, #20
341823d0:	f53f ae36 	bmi.w	34182040 <HAL_RCC_OscConfig+0x14c>
341823d4:	68e3      	ldr	r3, [r4, #12]
341823d6:	2b00      	cmp	r3, #0
341823d8:	f000 8170 	beq.w	341826bc <HAL_RCC_OscConfig+0x7c8>
341823dc:	2308      	movs	r3, #8
341823de:	f8df 9074 	ldr.w	r9, [pc, #116]	@ 34182454 <HAL_RCC_OscConfig+0x560>
341823e2:	f8c9 3800 	str.w	r3, [r9, #2048]	@ 0x800
341823e6:	f7ff f9a1 	bl	3418172c <HAL_GetTick>
341823ea:	4682      	mov	sl, r0
341823ec:	f8d9 3004 	ldr.w	r3, [r9, #4]
341823f0:	071b      	lsls	r3, r3, #28
341823f2:	f140 8171 	bpl.w	341826d8 <HAL_RCC_OscConfig+0x7e4>
341823f6:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
341823fa:	6922      	ldr	r2, [r4, #16]
341823fc:	f423 73c0 	bic.w	r3, r3, #384	@ 0x180
34182400:	4313      	orrs	r3, r2
34182402:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182406:	f8d9 3048 	ldr.w	r3, [r9, #72]	@ 0x48
3418240a:	6962      	ldr	r2, [r4, #20]
3418240c:	f423 03fe 	bic.w	r3, r3, #8323072	@ 0x7f0000
34182410:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182414:	f8c9 3048 	str.w	r3, [r9, #72]	@ 0x48
34182418:	6823      	ldr	r3, [r4, #0]
3418241a:	e5ce      	b.n	34181fba <HAL_RCC_OscConfig+0xc6>
3418241c:	2001      	movs	r0, #1
3418241e:	4770      	bx	lr
34182420:	2201      	movs	r2, #1
34182422:	4b0d      	ldr	r3, [pc, #52]	@ (34182458 <HAL_RCC_OscConfig+0x564>)
34182424:	f8df 802c 	ldr.w	r8, [pc, #44]	@ 34182454 <HAL_RCC_OscConfig+0x560>
34182428:	601a      	str	r2, [r3, #0]
3418242a:	f7ff f97f 	bl	3418172c <HAL_GetTick>
3418242e:	4607      	mov	r7, r0
34182430:	e005      	b.n	3418243e <HAL_RCC_OscConfig+0x54a>
34182432:	f7ff f97b 	bl	3418172c <HAL_GetTick>
34182436:	1bc0      	subs	r0, r0, r7
34182438:	2801      	cmp	r0, #1
3418243a:	f63f adf4 	bhi.w	34182026 <HAL_RCC_OscConfig+0x132>
3418243e:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182442:	07d9      	lsls	r1, r3, #31
34182444:	d4f5      	bmi.n	34182432 <HAL_RCC_OscConfig+0x53e>
34182446:	e626      	b.n	34182096 <HAL_RCC_OscConfig+0x1a2>
34182448:	9b00      	ldr	r3, [sp, #0]
3418244a:	059b      	lsls	r3, r3, #22
3418244c:	f53f ae57 	bmi.w	341820fe <HAL_RCC_OscConfig+0x20a>
34182450:	e584      	b.n	34181f5c <HAL_RCC_OscConfig+0x68>
34182452:	bf00      	nop
34182454:	56028000 	.word	0x56028000
34182458:	56029000 	.word	0x56029000
3418245c:	f7ff f966 	bl	3418172c <HAL_GetTick>
34182460:	eba0 0009 	sub.w	r0, r0, r9
34182464:	2864      	cmp	r0, #100	@ 0x64
34182466:	f63f adde 	bhi.w	34182026 <HAL_RCC_OscConfig+0x132>
3418246a:	f8da 3004 	ldr.w	r3, [sl, #4]
3418246e:	06d8      	lsls	r0, r3, #27
34182470:	d4f4      	bmi.n	3418245c <HAL_RCC_OscConfig+0x568>
34182472:	e59f      	b.n	34181fb4 <HAL_RCC_OscConfig+0xc0>
34182474:	f248 0210 	movw	r2, #32784	@ 0x8010
34182478:	4293      	cmp	r3, r2
3418247a:	f000 813c 	beq.w	341826f6 <HAL_RCC_OscConfig+0x802>
3418247e:	4aaf      	ldr	r2, [pc, #700]	@ (3418273c <HAL_RCC_OscConfig+0x848>)
34182480:	4293      	cmp	r3, r2
34182482:	f47f ad7b 	bne.w	34181f7c <HAL_RCC_OscConfig+0x88>
34182486:	2110      	movs	r1, #16
34182488:	4bad      	ldr	r3, [pc, #692]	@ (34182740 <HAL_RCC_OscConfig+0x84c>)
3418248a:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
3418248c:	f442 32c0 	orr.w	r2, r2, #98304	@ 0x18000
34182490:	655a      	str	r2, [r3, #84]	@ 0x54
34182492:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
34182496:	e579      	b.n	34181f8c <HAL_RCC_OscConfig+0x98>
34182498:	f8d7 30b4 	ldr.w	r3, [r7, #180]	@ 0xb4
3418249c:	f8d4 1088 	ldr.w	r1, [r4, #136]	@ 0x88
341824a0:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
341824a4:	428b      	cmp	r3, r1
341824a6:	f47f af3b 	bne.w	34182320 <HAL_RCC_OscConfig+0x42c>
341824aa:	f8d4 3094 	ldr.w	r3, [r4, #148]	@ 0x94
341824ae:	f8d7 10b8 	ldr.w	r1, [r7, #184]	@ 0xb8
341824b2:	f8d4 0090 	ldr.w	r0, [r4, #144]	@ 0x90
341824b6:	061b      	lsls	r3, r3, #24
341824b8:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341824bc:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341824c0:	4299      	cmp	r1, r3
341824c2:	f47f af2d 	bne.w	34182320 <HAL_RCC_OscConfig+0x42c>
341824c6:	687b      	ldr	r3, [r7, #4]
341824c8:	0518      	lsls	r0, r3, #20
341824ca:	f100 818d 	bmi.w	341827e8 <HAL_RCC_OscConfig+0x8f4>
341824ce:	f8d7 30b0 	ldr.w	r3, [r7, #176]	@ 0xb0
341824d2:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
341824d6:	687b      	ldr	r3, [r7, #4]
341824d8:	f040 8166 	bne.w	341827a8 <HAL_RCC_OscConfig+0x8b4>
341824dc:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341824e0:	f040 81be 	bne.w	34182860 <HAL_RCC_OscConfig+0x96c>
341824e4:	2a01      	cmp	r2, #1
341824e6:	f43f ae1d 	beq.w	34182124 <HAL_RCC_OscConfig+0x230>
341824ea:	e71b      	b.n	34182324 <HAL_RCC_OscConfig+0x430>
341824ec:	9a00      	ldr	r2, [sp, #0]
341824ee:	0590      	lsls	r0, r2, #22
341824f0:	f53f ada6 	bmi.w	34182040 <HAL_RCC_OscConfig+0x14c>
341824f4:	e761      	b.n	341823ba <HAL_RCC_OscConfig+0x4c6>
341824f6:	9a00      	ldr	r2, [sp, #0]
341824f8:	0550      	lsls	r0, r2, #21
341824fa:	f53f aeed 	bmi.w	341822d8 <HAL_RCC_OscConfig+0x3e4>
341824fe:	e572      	b.n	34181fe6 <HAL_RCC_OscConfig+0xf2>
34182500:	9a00      	ldr	r2, [sp, #0]
34182502:	0511      	lsls	r1, r2, #20
34182504:	f57f ad74 	bpl.w	34181ff0 <HAL_RCC_OscConfig+0xfc>
34182508:	e6e6      	b.n	341822d8 <HAL_RCC_OscConfig+0x3e4>
3418250a:	f011 5f40 	tst.w	r1, #805306368	@ 0x30000000
3418250e:	f47f ae4f 	bne.w	341821b0 <HAL_RCC_OscConfig+0x2bc>
34182512:	e5f6      	b.n	34182102 <HAL_RCC_OscConfig+0x20e>
34182514:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182518:	f1b0 5f80 	cmp.w	r0, #268435456	@ 0x10000000
3418251c:	f47f ae7c 	bne.w	34182218 <HAL_RCC_OscConfig+0x324>
34182520:	e5ef      	b.n	34182102 <HAL_RCC_OscConfig+0x20e>
34182522:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182526:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
3418252a:	f47f aeb3 	bne.w	34182294 <HAL_RCC_OscConfig+0x3a0>
3418252e:	e5e8      	b.n	34182102 <HAL_RCC_OscConfig+0x20e>
34182530:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182534:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34182538:	f47f af01 	bne.w	3418233e <HAL_RCC_OscConfig+0x44a>
3418253c:	e5e1      	b.n	34182102 <HAL_RCC_OscConfig+0x20e>
3418253e:	4a80      	ldr	r2, [pc, #512]	@ (34182740 <HAL_RCC_OscConfig+0x84c>)
34182540:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
34182544:	e5c6      	b.n	341820d4 <HAL_RCC_OscConfig+0x1e0>
34182546:	9b00      	ldr	r3, [sp, #0]
34182548:	0558      	lsls	r0, r3, #21
3418254a:	f53f add8 	bmi.w	341820fe <HAL_RCC_OscConfig+0x20a>
3418254e:	e509      	b.n	34181f64 <HAL_RCC_OscConfig+0x70>
34182550:	9b00      	ldr	r3, [sp, #0]
34182552:	0519      	lsls	r1, r3, #20
34182554:	f57f ad0b 	bpl.w	34181f6e <HAL_RCC_OscConfig+0x7a>
34182558:	e5d1      	b.n	341820fe <HAL_RCC_OscConfig+0x20a>
3418255a:	f8d7 3084 	ldr.w	r3, [r7, #132]	@ 0x84
3418255e:	6b61      	ldr	r1, [r4, #52]	@ 0x34
34182560:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
34182564:	428b      	cmp	r3, r1
34182566:	f47f ae14 	bne.w	34182192 <HAL_RCC_OscConfig+0x29e>
3418256a:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418256c:	f8d7 1088 	ldr.w	r1, [r7, #136]	@ 0x88
34182570:	6be0      	ldr	r0, [r4, #60]	@ 0x3c
34182572:	061b      	lsls	r3, r3, #24
34182574:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182578:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
3418257c:	4299      	cmp	r1, r3
3418257e:	f47f ae08 	bne.w	34182192 <HAL_RCC_OscConfig+0x29e>
34182582:	687b      	ldr	r3, [r7, #4]
34182584:	05d9      	lsls	r1, r3, #23
34182586:	f100 80f0 	bmi.w	3418276a <HAL_RCC_OscConfig+0x876>
3418258a:	f8d7 3080 	ldr.w	r3, [r7, #128]	@ 0x80
3418258e:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
34182592:	687b      	ldr	r3, [r7, #4]
34182594:	f040 80e3 	bne.w	3418275e <HAL_RCC_OscConfig+0x86a>
34182598:	05d8      	lsls	r0, r3, #23
3418259a:	f100 8149 	bmi.w	34182830 <HAL_RCC_OscConfig+0x93c>
3418259e:	2a01      	cmp	r2, #1
341825a0:	f43f adb5 	beq.w	3418210e <HAL_RCC_OscConfig+0x21a>
341825a4:	e5f7      	b.n	34182196 <HAL_RCC_OscConfig+0x2a2>
341825a6:	f8d7 3094 	ldr.w	r3, [r7, #148]	@ 0x94
341825aa:	6d21      	ldr	r1, [r4, #80]	@ 0x50
341825ac:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
341825b0:	428b      	cmp	r3, r1
341825b2:	f47f ae22 	bne.w	341821fa <HAL_RCC_OscConfig+0x306>
341825b6:	6de3      	ldr	r3, [r4, #92]	@ 0x5c
341825b8:	f8d7 1098 	ldr.w	r1, [r7, #152]	@ 0x98
341825bc:	6da0      	ldr	r0, [r4, #88]	@ 0x58
341825be:	061b      	lsls	r3, r3, #24
341825c0:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
341825c4:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
341825c8:	4299      	cmp	r1, r3
341825ca:	f47f ae16 	bne.w	341821fa <HAL_RCC_OscConfig+0x306>
341825ce:	687b      	ldr	r3, [r7, #4]
341825d0:	059b      	lsls	r3, r3, #22
341825d2:	f100 80a4 	bmi.w	3418271e <HAL_RCC_OscConfig+0x82a>
341825d6:	f8d7 3090 	ldr.w	r3, [r7, #144]	@ 0x90
341825da:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
341825de:	687b      	ldr	r3, [r7, #4]
341825e0:	f040 8096 	bne.w	34182710 <HAL_RCC_OscConfig+0x81c>
341825e4:	059f      	lsls	r7, r3, #22
341825e6:	f100 811c 	bmi.w	34182822 <HAL_RCC_OscConfig+0x92e>
341825ea:	2a01      	cmp	r2, #1
341825ec:	f43f ad92 	beq.w	34182114 <HAL_RCC_OscConfig+0x220>
341825f0:	e605      	b.n	341821fe <HAL_RCC_OscConfig+0x30a>
341825f2:	4a53      	ldr	r2, [pc, #332]	@ (34182740 <HAL_RCC_OscConfig+0x84c>)
341825f4:	f8c2 3800 	str.w	r3, [r2, #2048]	@ 0x800
341825f8:	e4c8      	b.n	34181f8c <HAL_RCC_OscConfig+0x98>
341825fa:	9a00      	ldr	r2, [sp, #0]
341825fc:	0597      	lsls	r7, r2, #22
341825fe:	f53f ae6b 	bmi.w	341822d8 <HAL_RCC_OscConfig+0x3e4>
34182602:	e4ec      	b.n	34181fde <HAL_RCC_OscConfig+0xea>
34182604:	f8d7 30a4 	ldr.w	r3, [r7, #164]	@ 0xa4
34182608:	6ee1      	ldr	r1, [r4, #108]	@ 0x6c
3418260a:	f023 437f 	bic.w	r3, r3, #4278190080	@ 0xff000000
3418260e:	428b      	cmp	r3, r1
34182610:	f47f ae31 	bne.w	34182276 <HAL_RCC_OscConfig+0x382>
34182614:	6fa3      	ldr	r3, [r4, #120]	@ 0x78
34182616:	f8d7 10a8 	ldr.w	r1, [r7, #168]	@ 0xa8
3418261a:	6f60      	ldr	r0, [r4, #116]	@ 0x74
3418261c:	061b      	lsls	r3, r3, #24
3418261e:	f001 517c 	and.w	r1, r1, #1056964608	@ 0x3f000000
34182622:	ea43 63c0 	orr.w	r3, r3, r0, lsl #27
34182626:	4299      	cmp	r1, r3
34182628:	f47f ae25 	bne.w	34182276 <HAL_RCC_OscConfig+0x382>
3418262c:	687b      	ldr	r3, [r7, #4]
3418262e:	055b      	lsls	r3, r3, #21
34182630:	f100 80c1 	bmi.w	341827b6 <HAL_RCC_OscConfig+0x8c2>
34182634:	f8d7 30a0 	ldr.w	r3, [r7, #160]	@ 0xa0
34182638:	f013 6f00 	tst.w	r3, #134217728	@ 0x8000000
3418263c:	687b      	ldr	r3, [r7, #4]
3418263e:	f040 80ad 	bne.w	3418279c <HAL_RCC_OscConfig+0x8a8>
34182642:	055f      	lsls	r7, r3, #21
34182644:	f100 80ef 	bmi.w	34182826 <HAL_RCC_OscConfig+0x932>
34182648:	2a01      	cmp	r2, #1
3418264a:	f43f ad67 	beq.w	3418211c <HAL_RCC_OscConfig+0x228>
3418264e:	e614      	b.n	3418227a <HAL_RCC_OscConfig+0x386>
34182650:	2204      	movs	r2, #4
34182652:	4b3c      	ldr	r3, [pc, #240]	@ (34182744 <HAL_RCC_OscConfig+0x850>)
34182654:	f8df 80e8 	ldr.w	r8, [pc, #232]	@ 34182740 <HAL_RCC_OscConfig+0x84c>
34182658:	601a      	str	r2, [r3, #0]
3418265a:	f7ff f867 	bl	3418172c <HAL_GetTick>
3418265e:	4607      	mov	r7, r0
34182660:	f8d8 3004 	ldr.w	r3, [r8, #4]
34182664:	075b      	lsls	r3, r3, #29
34182666:	d40a      	bmi.n	3418267e <HAL_RCC_OscConfig+0x78a>
34182668:	6823      	ldr	r3, [r4, #0]
3418266a:	e4fc      	b.n	34182066 <HAL_RCC_OscConfig+0x172>
3418266c:	6c7b      	ldr	r3, [r7, #68]	@ 0x44
3418266e:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34182670:	f423 13f8 	bic.w	r3, r3, #2031616	@ 0x1f0000
34182674:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
34182678:	647b      	str	r3, [r7, #68]	@ 0x44
3418267a:	6823      	ldr	r3, [r4, #0]
3418267c:	e4f3      	b.n	34182066 <HAL_RCC_OscConfig+0x172>
3418267e:	f7ff f855 	bl	3418172c <HAL_GetTick>
34182682:	1bc3      	subs	r3, r0, r7
34182684:	2b01      	cmp	r3, #1
34182686:	d9eb      	bls.n	34182660 <HAL_RCC_OscConfig+0x76c>
34182688:	e4cd      	b.n	34182026 <HAL_RCC_OscConfig+0x132>
3418268a:	2102      	movs	r1, #2
3418268c:	4b2c      	ldr	r3, [pc, #176]	@ (34182740 <HAL_RCC_OscConfig+0x84c>)
3418268e:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182690:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182694:	641a      	str	r2, [r3, #64]	@ 0x40
34182696:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
34182698:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
3418269c:	641a      	str	r2, [r3, #64]	@ 0x40
3418269e:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341826a2:	e517      	b.n	341820d4 <HAL_RCC_OscConfig+0x1e0>
341826a4:	4b26      	ldr	r3, [pc, #152]	@ (34182740 <HAL_RCC_OscConfig+0x84c>)
341826a6:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341826a8:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
341826ac:	641a      	str	r2, [r3, #64]	@ 0x40
341826ae:	6c1a      	ldr	r2, [r3, #64]	@ 0x40
341826b0:	f442 3280 	orr.w	r2, r2, #65536	@ 0x10000
341826b4:	641a      	str	r2, [r3, #64]	@ 0x40
341826b6:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
341826ba:	e50b      	b.n	341820d4 <HAL_RCC_OscConfig+0x1e0>
341826bc:	2208      	movs	r2, #8
341826be:	4b21      	ldr	r3, [pc, #132]	@ (34182744 <HAL_RCC_OscConfig+0x850>)
341826c0:	f8df a07c 	ldr.w	sl, [pc, #124]	@ 34182740 <HAL_RCC_OscConfig+0x84c>
341826c4:	601a      	str	r2, [r3, #0]
341826c6:	f7ff f831 	bl	3418172c <HAL_GetTick>
341826ca:	4681      	mov	r9, r0
341826cc:	f8da 3004 	ldr.w	r3, [sl, #4]
341826d0:	0718      	lsls	r0, r3, #28
341826d2:	d409      	bmi.n	341826e8 <HAL_RCC_OscConfig+0x7f4>
341826d4:	6823      	ldr	r3, [r4, #0]
341826d6:	e470      	b.n	34181fba <HAL_RCC_OscConfig+0xc6>
341826d8:	f7ff f828 	bl	3418172c <HAL_GetTick>
341826dc:	eba0 030a 	sub.w	r3, r0, sl
341826e0:	2b01      	cmp	r3, #1
341826e2:	f67f ae83 	bls.w	341823ec <HAL_RCC_OscConfig+0x4f8>
341826e6:	e49e      	b.n	34182026 <HAL_RCC_OscConfig+0x132>
341826e8:	f7ff f820 	bl	3418172c <HAL_GetTick>
341826ec:	eba0 0309 	sub.w	r3, r0, r9
341826f0:	2b01      	cmp	r3, #1
341826f2:	d9eb      	bls.n	341826cc <HAL_RCC_OscConfig+0x7d8>
341826f4:	e497      	b.n	34182026 <HAL_RCC_OscConfig+0x132>
341826f6:	2110      	movs	r1, #16
341826f8:	4b11      	ldr	r3, [pc, #68]	@ (34182740 <HAL_RCC_OscConfig+0x84c>)
341826fa:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
341826fc:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
34182700:	655a      	str	r2, [r3, #84]	@ 0x54
34182702:	6d5a      	ldr	r2, [r3, #84]	@ 0x54
34182704:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34182708:	655a      	str	r2, [r3, #84]	@ 0x54
3418270a:	f8c3 1800 	str.w	r1, [r3, #2048]	@ 0x800
3418270e:	e43d      	b.n	34181f8c <HAL_RCC_OscConfig+0x98>
34182710:	0598      	lsls	r0, r3, #22
34182712:	f100 8081 	bmi.w	34182818 <HAL_RCC_OscConfig+0x924>
34182716:	2a03      	cmp	r2, #3
34182718:	f43f acfc 	beq.w	34182114 <HAL_RCC_OscConfig+0x220>
3418271c:	e56f      	b.n	341821fe <HAL_RCC_OscConfig+0x30a>
3418271e:	687b      	ldr	r3, [r7, #4]
34182720:	0599      	lsls	r1, r3, #22
34182722:	f100 808a 	bmi.w	3418283a <HAL_RCC_OscConfig+0x946>
34182726:	2a02      	cmp	r2, #2
34182728:	f47f ad69 	bne.w	341821fe <HAL_RCC_OscConfig+0x30a>
3418272c:	f44f 7300 	mov.w	r3, #512	@ 0x200
34182730:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
34182734:	f7fe fffa 	bl	3418172c <HAL_GetTick>
34182738:	4680      	mov	r8, r0
3418273a:	e00c      	b.n	34182756 <HAL_RCC_OscConfig+0x862>
3418273c:	00018010 	.word	0x00018010
34182740:	56028000 	.word	0x56028000
34182744:	56029000 	.word	0x56029000
34182748:	f7fe fff0 	bl	3418172c <HAL_GetTick>
3418274c:	eba0 0008 	sub.w	r0, r0, r8
34182750:	2801      	cmp	r0, #1
34182752:	f63f acd6 	bhi.w	34182102 <HAL_RCC_OscConfig+0x20e>
34182756:	687b      	ldr	r3, [r7, #4]
34182758:	059a      	lsls	r2, r3, #22
3418275a:	d5f5      	bpl.n	34182748 <HAL_RCC_OscConfig+0x854>
3418275c:	e4da      	b.n	34182114 <HAL_RCC_OscConfig+0x220>
3418275e:	05d9      	lsls	r1, r3, #23
34182760:	d46d      	bmi.n	3418283e <HAL_RCC_OscConfig+0x94a>
34182762:	2a03      	cmp	r2, #3
34182764:	f43f acd3 	beq.w	3418210e <HAL_RCC_OscConfig+0x21a>
34182768:	e515      	b.n	34182196 <HAL_RCC_OscConfig+0x2a2>
3418276a:	687b      	ldr	r3, [r7, #4]
3418276c:	05db      	lsls	r3, r3, #23
3418276e:	d468      	bmi.n	34182842 <HAL_RCC_OscConfig+0x94e>
34182770:	2a02      	cmp	r2, #2
34182772:	f47f ad10 	bne.w	34182196 <HAL_RCC_OscConfig+0x2a2>
34182776:	f44f 7380 	mov.w	r3, #256	@ 0x100
3418277a:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
3418277e:	f7fe ffd5 	bl	3418172c <HAL_GetTick>
34182782:	4680      	mov	r8, r0
34182784:	e006      	b.n	34182794 <HAL_RCC_OscConfig+0x8a0>
34182786:	f7fe ffd1 	bl	3418172c <HAL_GetTick>
3418278a:	eba0 0008 	sub.w	r0, r0, r8
3418278e:	2801      	cmp	r0, #1
34182790:	f63f acb7 	bhi.w	34182102 <HAL_RCC_OscConfig+0x20e>
34182794:	687b      	ldr	r3, [r7, #4]
34182796:	05da      	lsls	r2, r3, #23
34182798:	d5f5      	bpl.n	34182786 <HAL_RCC_OscConfig+0x892>
3418279a:	e4b8      	b.n	3418210e <HAL_RCC_OscConfig+0x21a>
3418279c:	0558      	lsls	r0, r3, #21
3418279e:	d452      	bmi.n	34182846 <HAL_RCC_OscConfig+0x952>
341827a0:	2a03      	cmp	r2, #3
341827a2:	f43f acbb 	beq.w	3418211c <HAL_RCC_OscConfig+0x228>
341827a6:	e568      	b.n	3418227a <HAL_RCC_OscConfig+0x386>
341827a8:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
341827ac:	d14f      	bne.n	3418284e <HAL_RCC_OscConfig+0x95a>
341827ae:	2a03      	cmp	r2, #3
341827b0:	f43f acb8 	beq.w	34182124 <HAL_RCC_OscConfig+0x230>
341827b4:	e5b6      	b.n	34182324 <HAL_RCC_OscConfig+0x430>
341827b6:	687b      	ldr	r3, [r7, #4]
341827b8:	0559      	lsls	r1, r3, #21
341827ba:	d446      	bmi.n	3418284a <HAL_RCC_OscConfig+0x956>
341827bc:	2a02      	cmp	r2, #2
341827be:	f47f ad5c 	bne.w	3418227a <HAL_RCC_OscConfig+0x386>
341827c2:	f44f 6380 	mov.w	r3, #1024	@ 0x400
341827c6:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341827ca:	f7fe ffaf 	bl	3418172c <HAL_GetTick>
341827ce:	4680      	mov	r8, r0
341827d0:	e006      	b.n	341827e0 <HAL_RCC_OscConfig+0x8ec>
341827d2:	f7fe ffab 	bl	3418172c <HAL_GetTick>
341827d6:	eba0 0008 	sub.w	r0, r0, r8
341827da:	2801      	cmp	r0, #1
341827dc:	f63f ac91 	bhi.w	34182102 <HAL_RCC_OscConfig+0x20e>
341827e0:	687b      	ldr	r3, [r7, #4]
341827e2:	055b      	lsls	r3, r3, #21
341827e4:	d5f5      	bpl.n	341827d2 <HAL_RCC_OscConfig+0x8de>
341827e6:	e499      	b.n	3418211c <HAL_RCC_OscConfig+0x228>
341827e8:	687b      	ldr	r3, [r7, #4]
341827ea:	0519      	lsls	r1, r3, #20
341827ec:	d436      	bmi.n	3418285c <HAL_RCC_OscConfig+0x968>
341827ee:	2a02      	cmp	r2, #2
341827f0:	f47f ad98 	bne.w	34182324 <HAL_RCC_OscConfig+0x430>
341827f4:	f44f 6300 	mov.w	r3, #2048	@ 0x800
341827f8:	f8c7 3800 	str.w	r3, [r7, #2048]	@ 0x800
341827fc:	f7fe ff96 	bl	3418172c <HAL_GetTick>
34182800:	4604      	mov	r4, r0
34182802:	e005      	b.n	34182810 <HAL_RCC_OscConfig+0x91c>
34182804:	f7fe ff92 	bl	3418172c <HAL_GetTick>
34182808:	1b00      	subs	r0, r0, r4
3418280a:	2801      	cmp	r0, #1
3418280c:	f63f ac79 	bhi.w	34182102 <HAL_RCC_OscConfig+0x20e>
34182810:	687b      	ldr	r3, [r7, #4]
34182812:	051b      	lsls	r3, r3, #20
34182814:	d5f6      	bpl.n	34182804 <HAL_RCC_OscConfig+0x910>
34182816:	e485      	b.n	34182124 <HAL_RCC_OscConfig+0x230>
34182818:	2303      	movs	r3, #3
3418281a:	429a      	cmp	r2, r3
3418281c:	f43f ac7a 	beq.w	34182114 <HAL_RCC_OscConfig+0x220>
34182820:	e4ed      	b.n	341821fe <HAL_RCC_OscConfig+0x30a>
34182822:	2301      	movs	r3, #1
34182824:	e7f9      	b.n	3418281a <HAL_RCC_OscConfig+0x926>
34182826:	2301      	movs	r3, #1
34182828:	429a      	cmp	r2, r3
3418282a:	f43f ac77 	beq.w	3418211c <HAL_RCC_OscConfig+0x228>
3418282e:	e524      	b.n	3418227a <HAL_RCC_OscConfig+0x386>
34182830:	2301      	movs	r3, #1
34182832:	429a      	cmp	r2, r3
34182834:	f43f ac6b 	beq.w	3418210e <HAL_RCC_OscConfig+0x21a>
34182838:	e4ad      	b.n	34182196 <HAL_RCC_OscConfig+0x2a2>
3418283a:	2302      	movs	r3, #2
3418283c:	e7ed      	b.n	3418281a <HAL_RCC_OscConfig+0x926>
3418283e:	2303      	movs	r3, #3
34182840:	e7f7      	b.n	34182832 <HAL_RCC_OscConfig+0x93e>
34182842:	2302      	movs	r3, #2
34182844:	e7f5      	b.n	34182832 <HAL_RCC_OscConfig+0x93e>
34182846:	2303      	movs	r3, #3
34182848:	e7ee      	b.n	34182828 <HAL_RCC_OscConfig+0x934>
3418284a:	2302      	movs	r3, #2
3418284c:	e7ec      	b.n	34182828 <HAL_RCC_OscConfig+0x934>
3418284e:	2303      	movs	r3, #3
34182850:	429a      	cmp	r2, r3
34182852:	f04f 0000 	mov.w	r0, #0
34182856:	f43f ac55 	beq.w	34182104 <HAL_RCC_OscConfig+0x210>
3418285a:	e563      	b.n	34182324 <HAL_RCC_OscConfig+0x430>
3418285c:	2302      	movs	r3, #2
3418285e:	e7f7      	b.n	34182850 <HAL_RCC_OscConfig+0x95c>
34182860:	2301      	movs	r3, #1
34182862:	e7f5      	b.n	34182850 <HAL_RCC_OscConfig+0x95c>

34182864 <HAL_RCC_GetCpuClockFreq>:
34182864:	4a22      	ldr	r2, [pc, #136]	@ (341828f0 <HAL_RCC_GetCpuClockFreq+0x8c>)
34182866:	6a13      	ldr	r3, [r2, #32]
34182868:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
3418286c:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34182870:	d01e      	beq.n	341828b0 <HAL_RCC_GetCpuClockFreq+0x4c>
34182872:	d805      	bhi.n	34182880 <HAL_RCC_GetCpuClockFreq+0x1c>
34182874:	b1f3      	cbz	r3, 341828b4 <HAL_RCC_GetCpuClockFreq+0x50>
34182876:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182878:	059b      	lsls	r3, r3, #22
3418287a:	d523      	bpl.n	341828c4 <HAL_RCC_GetCpuClockFreq+0x60>
3418287c:	481d      	ldr	r0, [pc, #116]	@ (341828f4 <HAL_RCC_GetCpuClockFreq+0x90>)
3418287e:	4770      	bx	lr
34182880:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34182884:	d11c      	bne.n	341828c0 <HAL_RCC_GetCpuClockFreq+0x5c>
34182886:	f8d2 00c4 	ldr.w	r0, [r2, #196]	@ 0xc4
3418288a:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
3418288e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34182892:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182896:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418289a:	b510      	push	{r4, lr}
3418289c:	f100 0401 	add.w	r4, r0, #1
341828a0:	d01a      	beq.n	341828d8 <HAL_RCC_GetCpuClockFreq+0x74>
341828a2:	d811      	bhi.n	341828c8 <HAL_RCC_GetCpuClockFreq+0x64>
341828a4:	b1fb      	cbz	r3, 341828e6 <HAL_RCC_GetCpuClockFreq+0x82>
341828a6:	f002 fae5 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
341828aa:	fbb0 f0f4 	udiv	r0, r0, r4
341828ae:	bd10      	pop	{r4, pc}
341828b0:	4811      	ldr	r0, [pc, #68]	@ (341828f8 <HAL_RCC_GetCpuClockFreq+0x94>)
341828b2:	4770      	bx	lr
341828b4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341828b6:	4811      	ldr	r0, [pc, #68]	@ (341828fc <HAL_RCC_GetCpuClockFreq+0x98>)
341828b8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341828bc:	40d8      	lsrs	r0, r3
341828be:	4770      	bx	lr
341828c0:	2000      	movs	r0, #0
341828c2:	4770      	bx	lr
341828c4:	480e      	ldr	r0, [pc, #56]	@ (34182900 <HAL_RCC_GetCpuClockFreq+0x9c>)
341828c6:	4770      	bx	lr
341828c8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341828cc:	d109      	bne.n	341828e2 <HAL_RCC_GetCpuClockFreq+0x7e>
341828ce:	f002 fc45 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341828d2:	fbb0 f0f4 	udiv	r0, r0, r4
341828d6:	bd10      	pop	{r4, pc}
341828d8:	f002 fb86 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341828dc:	fbb0 f0f4 	udiv	r0, r0, r4
341828e0:	bd10      	pop	{r4, pc}
341828e2:	2000      	movs	r0, #0
341828e4:	bd10      	pop	{r4, pc}
341828e6:	f002 fa0b 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341828ea:	fbb0 f0f4 	udiv	r0, r0, r4
341828ee:	bd10      	pop	{r4, pc}
341828f0:	56028000 	.word	0x56028000
341828f4:	00f42400 	.word	0x00f42400
341828f8:	02dc6c00 	.word	0x02dc6c00
341828fc:	03d09000 	.word	0x03d09000
34182900:	003d0900 	.word	0x003d0900

34182904 <HAL_RCC_ClockConfig>:
34182904:	2800      	cmp	r0, #0
34182906:	f000 811b 	beq.w	34182b40 <HAL_RCC_ClockConfig+0x23c>
3418290a:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418290e:	6803      	ldr	r3, [r0, #0]
34182910:	4604      	mov	r4, r0
34182912:	f013 0108 	ands.w	r1, r3, #8
34182916:	d00b      	beq.n	34182930 <HAL_RCC_ClockConfig+0x2c>
34182918:	4896      	ldr	r0, [pc, #600]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
3418291a:	6925      	ldr	r5, [r4, #16]
3418291c:	6a42      	ldr	r2, [r0, #36]	@ 0x24
3418291e:	f002 0207 	and.w	r2, r2, #7
34182922:	4295      	cmp	r5, r2
34182924:	d904      	bls.n	34182930 <HAL_RCC_ClockConfig+0x2c>
34182926:	6a42      	ldr	r2, [r0, #36]	@ 0x24
34182928:	f022 0207 	bic.w	r2, r2, #7
3418292c:	432a      	orrs	r2, r5
3418292e:	6242      	str	r2, [r0, #36]	@ 0x24
34182930:	f013 0010 	ands.w	r0, r3, #16
34182934:	d00b      	beq.n	3418294e <HAL_RCC_ClockConfig+0x4a>
34182936:	4d8f      	ldr	r5, [pc, #572]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182938:	6966      	ldr	r6, [r4, #20]
3418293a:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
3418293c:	f002 0270 	and.w	r2, r2, #112	@ 0x70
34182940:	4296      	cmp	r6, r2
34182942:	d904      	bls.n	3418294e <HAL_RCC_ClockConfig+0x4a>
34182944:	6a6a      	ldr	r2, [r5, #36]	@ 0x24
34182946:	f022 0270 	bic.w	r2, r2, #112	@ 0x70
3418294a:	4332      	orrs	r2, r6
3418294c:	626a      	str	r2, [r5, #36]	@ 0x24
3418294e:	f013 0520 	ands.w	r5, r3, #32
34182952:	d00b      	beq.n	3418296c <HAL_RCC_ClockConfig+0x68>
34182954:	4e87      	ldr	r6, [pc, #540]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182956:	69a7      	ldr	r7, [r4, #24]
34182958:	6a72      	ldr	r2, [r6, #36]	@ 0x24
3418295a:	f402 42e0 	and.w	r2, r2, #28672	@ 0x7000
3418295e:	4297      	cmp	r7, r2
34182960:	d904      	bls.n	3418296c <HAL_RCC_ClockConfig+0x68>
34182962:	6a72      	ldr	r2, [r6, #36]	@ 0x24
34182964:	f422 42e0 	bic.w	r2, r2, #28672	@ 0x7000
34182968:	433a      	orrs	r2, r7
3418296a:	6272      	str	r2, [r6, #36]	@ 0x24
3418296c:	f013 0640 	ands.w	r6, r3, #64	@ 0x40
34182970:	d00d      	beq.n	3418298e <HAL_RCC_ClockConfig+0x8a>
34182972:	4f80      	ldr	r7, [pc, #512]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182974:	f8d4 c01c 	ldr.w	ip, [r4, #28]
34182978:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
3418297a:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
3418297e:	4594      	cmp	ip, r2
34182980:	d905      	bls.n	3418298e <HAL_RCC_ClockConfig+0x8a>
34182982:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
34182984:	f422 22e0 	bic.w	r2, r2, #458752	@ 0x70000
34182988:	ea42 020c 	orr.w	r2, r2, ip
3418298c:	627a      	str	r2, [r7, #36]	@ 0x24
3418298e:	075f      	lsls	r7, r3, #29
34182990:	d53e      	bpl.n	34182a10 <HAL_RCC_ClockConfig+0x10c>
34182992:	4f78      	ldr	r7, [pc, #480]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182994:	f8d4 c00c 	ldr.w	ip, [r4, #12]
34182998:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
3418299a:	f402 02e0 	and.w	r2, r2, #7340032	@ 0x700000
3418299e:	4594      	cmp	ip, r2
341829a0:	d905      	bls.n	341829ae <HAL_RCC_ClockConfig+0xaa>
341829a2:	6a7a      	ldr	r2, [r7, #36]	@ 0x24
341829a4:	f422 02e0 	bic.w	r2, r2, #7340032	@ 0x700000
341829a8:	ea42 020c 	orr.w	r2, r2, ip
341829ac:	627a      	str	r2, [r7, #36]	@ 0x24
341829ae:	07df      	lsls	r7, r3, #31
341829b0:	d46c      	bmi.n	34182a8c <HAL_RCC_ClockConfig+0x188>
341829b2:	079b      	lsls	r3, r3, #30
341829b4:	f140 80a2 	bpl.w	34182afc <HAL_RCC_ClockConfig+0x1f8>
341829b8:	68a6      	ldr	r6, [r4, #8]
341829ba:	f1b6 7f00 	cmp.w	r6, #33554432	@ 0x2000000
341829be:	f000 80ac 	beq.w	34182b1a <HAL_RCC_ClockConfig+0x216>
341829c2:	f1b6 7f40 	cmp.w	r6, #50331648	@ 0x3000000
341829c6:	f000 80db 	beq.w	34182b80 <HAL_RCC_ClockConfig+0x27c>
341829ca:	4b6a      	ldr	r3, [pc, #424]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
341829cc:	685b      	ldr	r3, [r3, #4]
341829ce:	2e00      	cmp	r6, #0
341829d0:	f040 80b8 	bne.w	34182b44 <HAL_RCC_ClockConfig+0x240>
341829d4:	0718      	lsls	r0, r3, #28
341829d6:	f140 80a5 	bpl.w	34182b24 <HAL_RCC_ClockConfig+0x220>
341829da:	4d66      	ldr	r5, [pc, #408]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
341829dc:	f241 3788 	movw	r7, #5000	@ 0x1388
341829e0:	6a2b      	ldr	r3, [r5, #32]
341829e2:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
341829e6:	4333      	orrs	r3, r6
341829e8:	622b      	str	r3, [r5, #32]
341829ea:	f7fe fe9f 	bl	3418172c <HAL_GetTick>
341829ee:	4606      	mov	r6, r0
341829f0:	e005      	b.n	341829fe <HAL_RCC_ClockConfig+0xfa>
341829f2:	f7fe fe9b 	bl	3418172c <HAL_GetTick>
341829f6:	1b80      	subs	r0, r0, r6
341829f8:	42b8      	cmp	r0, r7
341829fa:	f200 8099 	bhi.w	34182b30 <HAL_RCC_ClockConfig+0x22c>
341829fe:	6a2b      	ldr	r3, [r5, #32]
34182a00:	68a2      	ldr	r2, [r4, #8]
34182a02:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182a06:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34182a0a:	d1f2      	bne.n	341829f2 <HAL_RCC_ClockConfig+0xee>
34182a0c:	6823      	ldr	r3, [r4, #0]
34182a0e:	e06b      	b.n	34182ae8 <HAL_RCC_ClockConfig+0x1e4>
34182a10:	07da      	lsls	r2, r3, #31
34182a12:	d43b      	bmi.n	34182a8c <HAL_RCC_ClockConfig+0x188>
34182a14:	079b      	lsls	r3, r3, #30
34182a16:	d4cf      	bmi.n	341829b8 <HAL_RCC_ClockConfig+0xb4>
34182a18:	b159      	cbz	r1, 34182a32 <HAL_RCC_ClockConfig+0x12e>
34182a1a:	4a56      	ldr	r2, [pc, #344]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182a1c:	6921      	ldr	r1, [r4, #16]
34182a1e:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a20:	f003 0307 	and.w	r3, r3, #7
34182a24:	4299      	cmp	r1, r3
34182a26:	d204      	bcs.n	34182a32 <HAL_RCC_ClockConfig+0x12e>
34182a28:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a2a:	f023 0307 	bic.w	r3, r3, #7
34182a2e:	430b      	orrs	r3, r1
34182a30:	6253      	str	r3, [r2, #36]	@ 0x24
34182a32:	b158      	cbz	r0, 34182a4c <HAL_RCC_ClockConfig+0x148>
34182a34:	4a4f      	ldr	r2, [pc, #316]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182a36:	6961      	ldr	r1, [r4, #20]
34182a38:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a3a:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34182a3e:	4299      	cmp	r1, r3
34182a40:	d204      	bcs.n	34182a4c <HAL_RCC_ClockConfig+0x148>
34182a42:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a44:	f023 0370 	bic.w	r3, r3, #112	@ 0x70
34182a48:	430b      	orrs	r3, r1
34182a4a:	6253      	str	r3, [r2, #36]	@ 0x24
34182a4c:	b15d      	cbz	r5, 34182a66 <HAL_RCC_ClockConfig+0x162>
34182a4e:	4a49      	ldr	r2, [pc, #292]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182a50:	69a1      	ldr	r1, [r4, #24]
34182a52:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a54:	f403 43e0 	and.w	r3, r3, #28672	@ 0x7000
34182a58:	4299      	cmp	r1, r3
34182a5a:	d204      	bcs.n	34182a66 <HAL_RCC_ClockConfig+0x162>
34182a5c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a5e:	f423 43e0 	bic.w	r3, r3, #28672	@ 0x7000
34182a62:	430b      	orrs	r3, r1
34182a64:	6253      	str	r3, [r2, #36]	@ 0x24
34182a66:	b15e      	cbz	r6, 34182a80 <HAL_RCC_ClockConfig+0x17c>
34182a68:	4a42      	ldr	r2, [pc, #264]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182a6a:	69e1      	ldr	r1, [r4, #28]
34182a6c:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a6e:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
34182a72:	4299      	cmp	r1, r3
34182a74:	d204      	bcs.n	34182a80 <HAL_RCC_ClockConfig+0x17c>
34182a76:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182a78:	f423 23e0 	bic.w	r3, r3, #458752	@ 0x70000
34182a7c:	430b      	orrs	r3, r1
34182a7e:	6253      	str	r3, [r2, #36]	@ 0x24
34182a80:	4b3d      	ldr	r3, [pc, #244]	@ (34182b78 <HAL_RCC_ClockConfig+0x274>)
34182a82:	6818      	ldr	r0, [r3, #0]
34182a84:	e8bd 43f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34182a88:	f7fe be0c 	b.w	341816a4 <HAL_InitTick>
34182a8c:	6866      	ldr	r6, [r4, #4]
34182a8e:	f5b6 3f00 	cmp.w	r6, #131072	@ 0x20000
34182a92:	d050      	beq.n	34182b36 <HAL_RCC_ClockConfig+0x232>
34182a94:	f5b6 3f40 	cmp.w	r6, #196608	@ 0x30000
34182a98:	d057      	beq.n	34182b4a <HAL_RCC_ClockConfig+0x246>
34182a9a:	4b36      	ldr	r3, [pc, #216]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182a9c:	f5b6 3f80 	cmp.w	r6, #65536	@ 0x10000
34182aa0:	685b      	ldr	r3, [r3, #4]
34182aa2:	d042      	beq.n	34182b2a <HAL_RCC_ClockConfig+0x226>
34182aa4:	071f      	lsls	r7, r3, #28
34182aa6:	d53d      	bpl.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182aa8:	4d32      	ldr	r5, [pc, #200]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182aaa:	f241 3788 	movw	r7, #5000	@ 0x1388
34182aae:	6a2b      	ldr	r3, [r5, #32]
34182ab0:	f423 3340 	bic.w	r3, r3, #196608	@ 0x30000
34182ab4:	4333      	orrs	r3, r6
34182ab6:	622b      	str	r3, [r5, #32]
34182ab8:	f7fe fe38 	bl	3418172c <HAL_GetTick>
34182abc:	4606      	mov	r6, r0
34182abe:	e004      	b.n	34182aca <HAL_RCC_ClockConfig+0x1c6>
34182ac0:	f7fe fe34 	bl	3418172c <HAL_GetTick>
34182ac4:	1b80      	subs	r0, r0, r6
34182ac6:	42b8      	cmp	r0, r7
34182ac8:	d832      	bhi.n	34182b30 <HAL_RCC_ClockConfig+0x22c>
34182aca:	6a2b      	ldr	r3, [r5, #32]
34182acc:	6862      	ldr	r2, [r4, #4]
34182ace:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34182ad2:	ebb3 1f02 	cmp.w	r3, r2, lsl #4
34182ad6:	d1f3      	bne.n	34182ac0 <HAL_RCC_ClockConfig+0x1bc>
34182ad8:	f7ff fec4 	bl	34182864 <HAL_RCC_GetCpuClockFreq>
34182adc:	6823      	ldr	r3, [r4, #0]
34182ade:	4a27      	ldr	r2, [pc, #156]	@ (34182b7c <HAL_RCC_ClockConfig+0x278>)
34182ae0:	079e      	lsls	r6, r3, #30
34182ae2:	6010      	str	r0, [r2, #0]
34182ae4:	f53f af68 	bmi.w	341829b8 <HAL_RCC_ClockConfig+0xb4>
34182ae8:	075a      	lsls	r2, r3, #29
34182aea:	f003 0108 	and.w	r1, r3, #8
34182aee:	f003 0010 	and.w	r0, r3, #16
34182af2:	f003 0520 	and.w	r5, r3, #32
34182af6:	f003 0640 	and.w	r6, r3, #64	@ 0x40
34182afa:	d58d      	bpl.n	34182a18 <HAL_RCC_ClockConfig+0x114>
34182afc:	4a1d      	ldr	r2, [pc, #116]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182afe:	68e7      	ldr	r7, [r4, #12]
34182b00:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182b02:	f403 03e0 	and.w	r3, r3, #7340032	@ 0x700000
34182b06:	429f      	cmp	r7, r3
34182b08:	d286      	bcs.n	34182a18 <HAL_RCC_ClockConfig+0x114>
34182b0a:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34182b0c:	f423 03e0 	bic.w	r3, r3, #7340032	@ 0x700000
34182b10:	433b      	orrs	r3, r7
34182b12:	6253      	str	r3, [r2, #36]	@ 0x24
34182b14:	2900      	cmp	r1, #0
34182b16:	d08c      	beq.n	34182a32 <HAL_RCC_ClockConfig+0x12e>
34182b18:	e77f      	b.n	34182a1a <HAL_RCC_ClockConfig+0x116>
34182b1a:	4b16      	ldr	r3, [pc, #88]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182b1c:	685b      	ldr	r3, [r3, #4]
34182b1e:	06dd      	lsls	r5, r3, #27
34182b20:	f53f af5b 	bmi.w	341829da <HAL_RCC_ClockConfig+0xd6>
34182b24:	2001      	movs	r0, #1
34182b26:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34182b2a:	075b      	lsls	r3, r3, #29
34182b2c:	d4bc      	bmi.n	34182aa8 <HAL_RCC_ClockConfig+0x1a4>
34182b2e:	e7f9      	b.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182b30:	2003      	movs	r0, #3
34182b32:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34182b36:	4b0f      	ldr	r3, [pc, #60]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182b38:	685b      	ldr	r3, [r3, #4]
34182b3a:	06da      	lsls	r2, r3, #27
34182b3c:	d4b4      	bmi.n	34182aa8 <HAL_RCC_ClockConfig+0x1a4>
34182b3e:	e7f1      	b.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182b40:	2001      	movs	r0, #1
34182b42:	4770      	bx	lr
34182b44:	0759      	lsls	r1, r3, #29
34182b46:	d5ed      	bpl.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182b48:	e747      	b.n	341829da <HAL_RCC_ClockConfig+0xd6>
34182b4a:	4f0a      	ldr	r7, [pc, #40]	@ (34182b74 <HAL_RCC_ClockConfig+0x270>)
34182b4c:	6a25      	ldr	r5, [r4, #32]
34182b4e:	f8d7 00c4 	ldr.w	r0, [r7, #196]	@ 0xc4
34182b52:	4629      	mov	r1, r5
34182b54:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182b58:	f7ff f888 	bl	34181c6c <RCC_IC_CheckPLLSources>
34182b5c:	2801      	cmp	r0, #1
34182b5e:	d1e1      	bne.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182b60:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34182b62:	3b01      	subs	r3, #1
34182b64:	ea45 4503 	orr.w	r5, r5, r3, lsl #16
34182b68:	f8c7 50c4 	str.w	r5, [r7, #196]	@ 0xc4
34182b6c:	f8c7 0a40 	str.w	r0, [r7, #2624]	@ 0xa40
34182b70:	e79a      	b.n	34182aa8 <HAL_RCC_ClockConfig+0x1a4>
34182b72:	bf00      	nop
34182b74:	56028000 	.word	0x56028000
34182b78:	341d4214 	.word	0x341d4214
34182b7c:	341d4218 	.word	0x341d4218
34182b80:	4d1b      	ldr	r5, [pc, #108]	@ (34182bf0 <HAL_RCC_ClockConfig+0x2ec>)
34182b82:	6aa7      	ldr	r7, [r4, #40]	@ 0x28
34182b84:	f8d5 00c8 	ldr.w	r0, [r5, #200]	@ 0xc8
34182b88:	4639      	mov	r1, r7
34182b8a:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182b8e:	f7ff f86d 	bl	34181c6c <RCC_IC_CheckPLLSources>
34182b92:	2801      	cmp	r0, #1
34182b94:	d1c6      	bne.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182b96:	f8d5 00d8 	ldr.w	r0, [r5, #216]	@ 0xd8
34182b9a:	f8d4 8030 	ldr.w	r8, [r4, #48]	@ 0x30
34182b9e:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182ba2:	4641      	mov	r1, r8
34182ba4:	f7ff f862 	bl	34181c6c <RCC_IC_CheckPLLSources>
34182ba8:	2801      	cmp	r0, #1
34182baa:	d1bb      	bne.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182bac:	f8d5 00ec 	ldr.w	r0, [r5, #236]	@ 0xec
34182bb0:	f8d4 9038 	ldr.w	r9, [r4, #56]	@ 0x38
34182bb4:	f000 5040 	and.w	r0, r0, #805306368	@ 0x30000000
34182bb8:	4649      	mov	r1, r9
34182bba:	f7ff f857 	bl	34181c6c <RCC_IC_CheckPLLSources>
34182bbe:	2801      	cmp	r0, #1
34182bc0:	d1b0      	bne.n	34182b24 <HAL_RCC_ClockConfig+0x220>
34182bc2:	f240 4222 	movw	r2, #1058	@ 0x422
34182bc6:	6ae3      	ldr	r3, [r4, #44]	@ 0x2c
34182bc8:	3b01      	subs	r3, #1
34182bca:	ea47 4703 	orr.w	r7, r7, r3, lsl #16
34182bce:	f8c5 70c8 	str.w	r7, [r5, #200]	@ 0xc8
34182bd2:	6b63      	ldr	r3, [r4, #52]	@ 0x34
34182bd4:	3b01      	subs	r3, #1
34182bd6:	ea48 4303 	orr.w	r3, r8, r3, lsl #16
34182bda:	f8c5 30d8 	str.w	r3, [r5, #216]	@ 0xd8
34182bde:	6be3      	ldr	r3, [r4, #60]	@ 0x3c
34182be0:	3b01      	subs	r3, #1
34182be2:	ea49 4303 	orr.w	r3, r9, r3, lsl #16
34182be6:	f8c5 30ec 	str.w	r3, [r5, #236]	@ 0xec
34182bea:	f8c5 2a40 	str.w	r2, [r5, #2624]	@ 0xa40
34182bee:	e6f4      	b.n	341829da <HAL_RCC_ClockConfig+0xd6>
34182bf0:	56028000 	.word	0x56028000

34182bf4 <HAL_RCC_GetSysClockFreq>:
34182bf4:	4a22      	ldr	r2, [pc, #136]	@ (34182c80 <HAL_RCC_GetSysClockFreq+0x8c>)
34182bf6:	f8d2 10c8 	ldr.w	r1, [r2, #200]	@ 0xc8
34182bfa:	f8d2 00c8 	ldr.w	r0, [r2, #200]	@ 0xc8
34182bfe:	6a13      	ldr	r3, [r2, #32]
34182c00:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182c04:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34182c08:	d01a      	beq.n	34182c40 <HAL_RCC_GetSysClockFreq+0x4c>
34182c0a:	d805      	bhi.n	34182c18 <HAL_RCC_GetSysClockFreq+0x24>
34182c0c:	b1d3      	cbz	r3, 34182c44 <HAL_RCC_GetSysClockFreq+0x50>
34182c0e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34182c10:	059b      	lsls	r3, r3, #22
34182c12:	d51f      	bpl.n	34182c54 <HAL_RCC_GetSysClockFreq+0x60>
34182c14:	481b      	ldr	r0, [pc, #108]	@ (34182c84 <HAL_RCC_GetSysClockFreq+0x90>)
34182c16:	4770      	bx	lr
34182c18:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34182c1c:	d118      	bne.n	34182c50 <HAL_RCC_GetSysClockFreq+0x5c>
34182c1e:	f001 5140 	and.w	r1, r1, #805306368	@ 0x30000000
34182c22:	f3c0 4007 	ubfx	r0, r0, #16, #8
34182c26:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34182c2a:	b510      	push	{r4, lr}
34182c2c:	f100 0401 	add.w	r4, r0, #1
34182c30:	d01a      	beq.n	34182c68 <HAL_RCC_GetSysClockFreq+0x74>
34182c32:	d811      	bhi.n	34182c58 <HAL_RCC_GetSysClockFreq+0x64>
34182c34:	b1f9      	cbz	r1, 34182c76 <HAL_RCC_GetSysClockFreq+0x82>
34182c36:	f002 f91d 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34182c3a:	fbb0 f0f4 	udiv	r0, r0, r4
34182c3e:	bd10      	pop	{r4, pc}
34182c40:	4811      	ldr	r0, [pc, #68]	@ (34182c88 <HAL_RCC_GetSysClockFreq+0x94>)
34182c42:	4770      	bx	lr
34182c44:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34182c46:	4811      	ldr	r0, [pc, #68]	@ (34182c8c <HAL_RCC_GetSysClockFreq+0x98>)
34182c48:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34182c4c:	40d8      	lsrs	r0, r3
34182c4e:	4770      	bx	lr
34182c50:	2000      	movs	r0, #0
34182c52:	4770      	bx	lr
34182c54:	480e      	ldr	r0, [pc, #56]	@ (34182c90 <HAL_RCC_GetSysClockFreq+0x9c>)
34182c56:	4770      	bx	lr
34182c58:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34182c5c:	d109      	bne.n	34182c72 <HAL_RCC_GetSysClockFreq+0x7e>
34182c5e:	f002 fa7d 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34182c62:	fbb0 f0f4 	udiv	r0, r0, r4
34182c66:	bd10      	pop	{r4, pc}
34182c68:	f002 f9be 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34182c6c:	fbb0 f0f4 	udiv	r0, r0, r4
34182c70:	bd10      	pop	{r4, pc}
34182c72:	2000      	movs	r0, #0
34182c74:	bd10      	pop	{r4, pc}
34182c76:	f002 f843 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34182c7a:	fbb0 f0f4 	udiv	r0, r0, r4
34182c7e:	bd10      	pop	{r4, pc}
34182c80:	56028000 	.word	0x56028000
34182c84:	00f42400 	.word	0x00f42400
34182c88:	02dc6c00 	.word	0x02dc6c00
34182c8c:	03d09000 	.word	0x03d09000
34182c90:	003d0900 	.word	0x003d0900
34182c94:	00000000 	.word	0x00000000

34182c98 <HAL_RCC_GetClockConfig>:
34182c98:	227f      	movs	r2, #127	@ 0x7f
34182c9a:	4b25      	ldr	r3, [pc, #148]	@ (34182d30 <HAL_RCC_GetClockConfig+0x98>)
34182c9c:	b410      	push	{r4}
34182c9e:	6002      	str	r2, [r0, #0]
34182ca0:	6a1a      	ldr	r2, [r3, #32]
34182ca2:	ed9f 4b1f 	vldr	d4, [pc, #124]	@ 34182d20 <HAL_RCC_GetClockConfig+0x88>
34182ca6:	ed9f 5b20 	vldr	d5, [pc, #128]	@ 34182d28 <HAL_RCC_GetClockConfig+0x90>
34182caa:	0912      	lsrs	r2, r2, #4
34182cac:	f402 3440 	and.w	r4, r2, #196608	@ 0x30000
34182cb0:	f002 7240 	and.w	r2, r2, #50331648	@ 0x3000000
34182cb4:	e9c0 4201 	strd	r4, r2, [r0, #4]
34182cb8:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34182cba:	f85d 4b04 	ldr.w	r4, [sp], #4
34182cbe:	eea6 2b10 	vdup.32	q3, r2
34182cc2:	ef06 6154 	vand	q3, q3, q2
34182cc6:	ed80 7f03 	vstrw.32	q3, [r0, #12]
34182cca:	f402 22e0 	and.w	r2, r2, #458752	@ 0x70000
34182cce:	61c2      	str	r2, [r0, #28]
34182cd0:	f8d3 20c4 	ldr.w	r2, [r3, #196]	@ 0xc4
34182cd4:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182cd8:	3101      	adds	r1, #1
34182cda:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182cde:	e9c0 2108 	strd	r2, r1, [r0, #32]
34182ce2:	f8d3 20c8 	ldr.w	r2, [r3, #200]	@ 0xc8
34182ce6:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182cea:	3101      	adds	r1, #1
34182cec:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182cf0:	e9c0 210a 	strd	r2, r1, [r0, #40]	@ 0x28
34182cf4:	f8d3 20d8 	ldr.w	r2, [r3, #216]	@ 0xd8
34182cf8:	f3c2 4107 	ubfx	r1, r2, #16, #8
34182cfc:	3101      	adds	r1, #1
34182cfe:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34182d02:	e9c0 210c 	strd	r2, r1, [r0, #48]	@ 0x30
34182d06:	f8d3 30ec 	ldr.w	r3, [r3, #236]	@ 0xec
34182d0a:	f3c3 4207 	ubfx	r2, r3, #16, #8
34182d0e:	3201      	adds	r2, #1
34182d10:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34182d14:	e9c0 320e 	strd	r3, r2, [r0, #56]	@ 0x38
34182d18:	4770      	bx	lr
34182d1a:	bf00      	nop
34182d1c:	f3af 8000 	nop.w
34182d20:	00700000 	.word	0x00700000
34182d24:	00000007 	.word	0x00000007
34182d28:	00000070 	.word	0x00000070
34182d2c:	00007000 	.word	0x00007000
34182d30:	56028000 	.word	0x56028000

34182d34 <HAL_RCCEx_PeriphCLKConfig>:
34182d34:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
34182d38:	e9d0 3200 	ldrd	r3, r2, [r0]
34182d3c:	011e      	lsls	r6, r3, #4
34182d3e:	4604      	mov	r4, r0
34182d40:	f003 6800 	and.w	r8, r3, #134217728	@ 0x8000000
34182d44:	d51c      	bpl.n	34182d80 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34182d46:	4915      	ldr	r1, [pc, #84]	@ (34182d9c <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182d48:	f8d0 0188 	ldr.w	r0, [r0, #392]	@ 0x188
34182d4c:	f8d1 115c 	ldr.w	r1, [r1, #348]	@ 0x15c
34182d50:	f411 7140 	ands.w	r1, r1, #768	@ 0x300
34182d54:	f040 879d 	bne.w	34183c92 <HAL_RCCEx_PeriphCLKConfig+0xf5e>
34182d58:	f5b0 7f80 	cmp.w	r0, #256	@ 0x100
34182d5c:	f001 87b3 	beq.w	34184cc6 <HAL_RCCEx_PeriphCLKConfig+0x1f92>
34182d60:	f400 7640 	and.w	r6, r0, #768	@ 0x300
34182d64:	f5b6 7f40 	cmp.w	r6, #768	@ 0x300
34182d68:	f001 80cc 	beq.w	34183f04 <HAL_RCCEx_PeriphCLKConfig+0x11d0>
34182d6c:	f04f 0800 	mov.w	r8, #0
34182d70:	4d0a      	ldr	r5, [pc, #40]	@ (34182d9c <HAL_RCCEx_PeriphCLKConfig+0x68>)
34182d72:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182d76:	f421 7140 	bic.w	r1, r1, #768	@ 0x300
34182d7a:	4331      	orrs	r1, r6
34182d7c:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182d80:	0759      	lsls	r1, r3, #29
34182d82:	d528      	bpl.n	34182dd6 <HAL_RCCEx_PeriphCLKConfig+0xa2>
34182d84:	f8d4 60b8 	ldr.w	r6, [r4, #184]	@ 0xb8
34182d88:	1ef1      	subs	r1, r6, #3
34182d8a:	2904      	cmp	r1, #4
34182d8c:	d81b      	bhi.n	34182dc6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34182d8e:	e8df f011 	tbh	[pc, r1, lsl #1]
34182d92:	07d3      	.short	0x07d3
34182d94:	07920007 	.word	0x07920007
34182d98:	07bc07a7 	.word	0x07bc07a7
34182d9c:	56028000 	.word	0x56028000
34182da0:	f04f 0c10 	mov.w	ip, #16
34182da4:	4dbe      	ldr	r5, [pc, #760]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182da6:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34182da8:	f8d5 10d4 	ldr.w	r1, [r5, #212]	@ 0xd4
34182dac:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34182dae:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182db2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34182db6:	3f01      	subs	r7, #1
34182db8:	4301      	orrs	r1, r0
34182dba:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34182dbe:	f8c5 10d4 	str.w	r1, [r5, #212]	@ 0xd4
34182dc2:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34182dc6:	4db6      	ldr	r5, [pc, #728]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182dc8:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34182dcc:	f021 0107 	bic.w	r1, r1, #7
34182dd0:	4331      	orrs	r1, r6
34182dd2:	f8c5 115c 	str.w	r1, [r5, #348]	@ 0x15c
34182dd6:	0257      	lsls	r7, r2, #9
34182dd8:	d51e      	bpl.n	34182e18 <HAL_RCCEx_PeriphCLKConfig+0xe4>
34182dda:	f8d4 10ac 	ldr.w	r1, [r4, #172]	@ 0xac
34182dde:	4db1      	ldr	r5, [pc, #708]	@ (341830a4 <HAL_RCCEx_PeriphCLKConfig+0x370>)
34182de0:	42a9      	cmp	r1, r5
34182de2:	f001 813f 	beq.w	34184064 <HAL_RCCEx_PeriphCLKConfig+0x1330>
34182de6:	4db0      	ldr	r5, [pc, #704]	@ (341830a8 <HAL_RCCEx_PeriphCLKConfig+0x374>)
34182de8:	42a9      	cmp	r1, r5
34182dea:	f001 8684 	beq.w	34184af6 <HAL_RCCEx_PeriphCLKConfig+0x1dc2>
34182dee:	4daf      	ldr	r5, [pc, #700]	@ (341830ac <HAL_RCCEx_PeriphCLKConfig+0x378>)
34182df0:	42a9      	cmp	r1, r5
34182df2:	f000 87e8 	beq.w	34183dc6 <HAL_RCCEx_PeriphCLKConfig+0x1092>
34182df6:	4eae      	ldr	r6, [pc, #696]	@ (341830b0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182df8:	b2cf      	uxtb	r7, r1
34182dfa:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182dfe:	59bd      	ldr	r5, [r7, r6]
34182e00:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182e04:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e08:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e0c:	ea25 050c 	bic.w	r5, r5, ip
34182e10:	fa01 f10e 	lsl.w	r1, r1, lr
34182e14:	4329      	orrs	r1, r5
34182e16:	51b9      	str	r1, [r7, r6]
34182e18:	0216      	lsls	r6, r2, #8
34182e1a:	d51e      	bpl.n	34182e5a <HAL_RCCEx_PeriphCLKConfig+0x126>
34182e1c:	f8d4 10b0 	ldr.w	r1, [r4, #176]	@ 0xb0
34182e20:	4da4      	ldr	r5, [pc, #656]	@ (341830b4 <HAL_RCCEx_PeriphCLKConfig+0x380>)
34182e22:	42a9      	cmp	r1, r5
34182e24:	f001 8133 	beq.w	3418408e <HAL_RCCEx_PeriphCLKConfig+0x135a>
34182e28:	4da3      	ldr	r5, [pc, #652]	@ (341830b8 <HAL_RCCEx_PeriphCLKConfig+0x384>)
34182e2a:	42a9      	cmp	r1, r5
34182e2c:	f001 8678 	beq.w	34184b20 <HAL_RCCEx_PeriphCLKConfig+0x1dec>
34182e30:	4da2      	ldr	r5, [pc, #648]	@ (341830bc <HAL_RCCEx_PeriphCLKConfig+0x388>)
34182e32:	42a9      	cmp	r1, r5
34182e34:	f000 87cd 	beq.w	34183dd2 <HAL_RCCEx_PeriphCLKConfig+0x109e>
34182e38:	4e9d      	ldr	r6, [pc, #628]	@ (341830b0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182e3a:	b2cf      	uxtb	r7, r1
34182e3c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182e40:	59bd      	ldr	r5, [r7, r6]
34182e42:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182e46:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e4a:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e4e:	ea25 050c 	bic.w	r5, r5, ip
34182e52:	fa01 f10e 	lsl.w	r1, r1, lr
34182e56:	4329      	orrs	r1, r5
34182e58:	51b9      	str	r1, [r7, r6]
34182e5a:	01d5      	lsls	r5, r2, #7
34182e5c:	d51e      	bpl.n	34182e9c <HAL_RCCEx_PeriphCLKConfig+0x168>
34182e5e:	f8d4 10b4 	ldr.w	r1, [r4, #180]	@ 0xb4
34182e62:	4d97      	ldr	r5, [pc, #604]	@ (341830c0 <HAL_RCCEx_PeriphCLKConfig+0x38c>)
34182e64:	42a9      	cmp	r1, r5
34182e66:	f001 8165 	beq.w	34184134 <HAL_RCCEx_PeriphCLKConfig+0x1400>
34182e6a:	4d96      	ldr	r5, [pc, #600]	@ (341830c4 <HAL_RCCEx_PeriphCLKConfig+0x390>)
34182e6c:	42a9      	cmp	r1, r5
34182e6e:	f001 862d 	beq.w	34184acc <HAL_RCCEx_PeriphCLKConfig+0x1d98>
34182e72:	4d95      	ldr	r5, [pc, #596]	@ (341830c8 <HAL_RCCEx_PeriphCLKConfig+0x394>)
34182e74:	42a9      	cmp	r1, r5
34182e76:	f000 8794 	beq.w	34183da2 <HAL_RCCEx_PeriphCLKConfig+0x106e>
34182e7a:	4e8d      	ldr	r6, [pc, #564]	@ (341830b0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182e7c:	b2cf      	uxtb	r7, r1
34182e7e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182e82:	59bd      	ldr	r5, [r7, r6]
34182e84:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182e88:	fa0c fc0e 	lsl.w	ip, ip, lr
34182e8c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182e90:	ea25 050c 	bic.w	r5, r5, ip
34182e94:	fa01 f10e 	lsl.w	r1, r1, lr
34182e98:	4329      	orrs	r1, r5
34182e9a:	51b9      	str	r1, [r7, r6]
34182e9c:	0518      	lsls	r0, r3, #20
34182e9e:	d512      	bpl.n	34182ec6 <HAL_RCCEx_PeriphCLKConfig+0x192>
34182ea0:	f8d4 50a8 	ldr.w	r5, [r4, #168]	@ 0xa8
34182ea4:	2d20      	cmp	r5, #32
34182ea6:	f001 825b 	beq.w	34184360 <HAL_RCCEx_PeriphCLKConfig+0x162c>
34182eaa:	2d30      	cmp	r5, #48	@ 0x30
34182eac:	f001 84a6 	beq.w	341847fc <HAL_RCCEx_PeriphCLKConfig+0x1ac8>
34182eb0:	2d10      	cmp	r5, #16
34182eb2:	f000 87a0 	beq.w	34183df6 <HAL_RCCEx_PeriphCLKConfig+0x10c2>
34182eb6:	4e7a      	ldr	r6, [pc, #488]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182eb8:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
34182ebc:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
34182ec0:	4329      	orrs	r1, r5
34182ec2:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34182ec6:	0059      	lsls	r1, r3, #1
34182ec8:	d51e      	bpl.n	34182f08 <HAL_RCCEx_PeriphCLKConfig+0x1d4>
34182eca:	f8d4 112c 	ldr.w	r1, [r4, #300]	@ 0x12c
34182ece:	4d7f      	ldr	r5, [pc, #508]	@ (341830cc <HAL_RCCEx_PeriphCLKConfig+0x398>)
34182ed0:	42a9      	cmp	r1, r5
34182ed2:	f001 811a 	beq.w	3418410a <HAL_RCCEx_PeriphCLKConfig+0x13d6>
34182ed6:	4d7e      	ldr	r5, [pc, #504]	@ (341830d0 <HAL_RCCEx_PeriphCLKConfig+0x39c>)
34182ed8:	42a9      	cmp	r1, r5
34182eda:	f001 85e2 	beq.w	34184aa2 <HAL_RCCEx_PeriphCLKConfig+0x1d6e>
34182ede:	4d7d      	ldr	r5, [pc, #500]	@ (341830d4 <HAL_RCCEx_PeriphCLKConfig+0x3a0>)
34182ee0:	42a9      	cmp	r1, r5
34182ee2:	f000 8758 	beq.w	34183d96 <HAL_RCCEx_PeriphCLKConfig+0x1062>
34182ee6:	4e72      	ldr	r6, [pc, #456]	@ (341830b0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182ee8:	b2cf      	uxtb	r7, r1
34182eea:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182eee:	59bd      	ldr	r5, [r7, r6]
34182ef0:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182ef4:	fa0c fc0e 	lsl.w	ip, ip, lr
34182ef8:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182efc:	ea25 050c 	bic.w	r5, r5, ip
34182f00:	fa01 f10e 	lsl.w	r1, r1, lr
34182f04:	4329      	orrs	r1, r5
34182f06:	51b9      	str	r1, [r7, r6]
34182f08:	2b00      	cmp	r3, #0
34182f0a:	da1e      	bge.n	34182f4a <HAL_RCCEx_PeriphCLKConfig+0x216>
34182f0c:	f8d4 1130 	ldr.w	r1, [r4, #304]	@ 0x130
34182f10:	4d71      	ldr	r5, [pc, #452]	@ (341830d8 <HAL_RCCEx_PeriphCLKConfig+0x3a4>)
34182f12:	42a9      	cmp	r1, r5
34182f14:	f001 807c 	beq.w	34184010 <HAL_RCCEx_PeriphCLKConfig+0x12dc>
34182f18:	4d70      	ldr	r5, [pc, #448]	@ (341830dc <HAL_RCCEx_PeriphCLKConfig+0x3a8>)
34182f1a:	42a9      	cmp	r1, r5
34182f1c:	f001 867d 	beq.w	34184c1a <HAL_RCCEx_PeriphCLKConfig+0x1ee6>
34182f20:	4d6f      	ldr	r5, [pc, #444]	@ (341830e0 <HAL_RCCEx_PeriphCLKConfig+0x3ac>)
34182f22:	42a9      	cmp	r1, r5
34182f24:	f000 875b 	beq.w	34183dde <HAL_RCCEx_PeriphCLKConfig+0x10aa>
34182f28:	4e61      	ldr	r6, [pc, #388]	@ (341830b0 <HAL_RCCEx_PeriphCLKConfig+0x37c>)
34182f2a:	b2cf      	uxtb	r7, r1
34182f2c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34182f30:	59bd      	ldr	r5, [r7, r6]
34182f32:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34182f36:	fa0c fc0e 	lsl.w	ip, ip, lr
34182f3a:	f3c1 4107 	ubfx	r1, r1, #16, #8
34182f3e:	ea25 050c 	bic.w	r5, r5, ip
34182f42:	fa01 f10e 	lsl.w	r1, r1, lr
34182f46:	4329      	orrs	r1, r5
34182f48:	51b9      	str	r1, [r7, r6]
34182f4a:	07df      	lsls	r7, r3, #31
34182f4c:	d51a      	bpl.n	34182f84 <HAL_RCCEx_PeriphCLKConfig+0x250>
34182f4e:	f8d4 50bc 	ldr.w	r5, [r4, #188]	@ 0xbc
34182f52:	2d20      	cmp	r5, #32
34182f54:	f001 8230 	beq.w	341843b8 <HAL_RCCEx_PeriphCLKConfig+0x1684>
34182f58:	2d30      	cmp	r5, #48	@ 0x30
34182f5a:	f001 84a3 	beq.w	341848a4 <HAL_RCCEx_PeriphCLKConfig+0x1b70>
34182f5e:	2d10      	cmp	r5, #16
34182f60:	f000 8725 	beq.w	34183dae <HAL_RCCEx_PeriphCLKConfig+0x107a>
34182f64:	f8d4 10c0 	ldr.w	r1, [r4, #192]	@ 0xc0
34182f68:	4e4d      	ldr	r6, [pc, #308]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182f6a:	f101 3cff 	add.w	ip, r1, #4294967295	@ 0xffffffff
34182f6e:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182f72:	f421 417f 	bic.w	r1, r1, #65280	@ 0xff00
34182f76:	f021 0170 	bic.w	r1, r1, #112	@ 0x70
34182f7a:	4329      	orrs	r1, r5
34182f7c:	ea41 210c 	orr.w	r1, r1, ip, lsl #8
34182f80:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182f84:	079e      	lsls	r6, r3, #30
34182f86:	d512      	bpl.n	34182fae <HAL_RCCEx_PeriphCLKConfig+0x27a>
34182f88:	f8d4 50c4 	ldr.w	r5, [r4, #196]	@ 0xc4
34182f8c:	2d02      	cmp	r5, #2
34182f8e:	f001 81bd 	beq.w	3418430c <HAL_RCCEx_PeriphCLKConfig+0x15d8>
34182f92:	2d03      	cmp	r5, #3
34182f94:	f001 8447 	beq.w	34184826 <HAL_RCCEx_PeriphCLKConfig+0x1af2>
34182f98:	2d01      	cmp	r5, #1
34182f9a:	f000 8732 	beq.w	34183e02 <HAL_RCCEx_PeriphCLKConfig+0x10ce>
34182f9e:	4e40      	ldr	r6, [pc, #256]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182fa0:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34182fa4:	f021 0107 	bic.w	r1, r1, #7
34182fa8:	4329      	orrs	r1, r5
34182faa:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
34182fae:	071d      	lsls	r5, r3, #28
34182fb0:	d515      	bpl.n	34182fde <HAL_RCCEx_PeriphCLKConfig+0x2aa>
34182fb2:	f44f 3700 	mov.w	r7, #131072	@ 0x20000
34182fb6:	4d3a      	ldr	r5, [pc, #232]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182fb8:	f8d4 6094 	ldr.w	r6, [r4, #148]	@ 0x94
34182fbc:	f8d5 1108 	ldr.w	r1, [r5, #264]	@ 0x108
34182fc0:	f106 3cff 	add.w	ip, r6, #4294967295	@ 0xffffffff
34182fc4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34182fc8:	f8d4 6090 	ldr.w	r6, [r4, #144]	@ 0x90
34182fcc:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34182fd0:	4331      	orrs	r1, r6
34182fd2:	ea41 410c 	orr.w	r1, r1, ip, lsl #16
34182fd6:	f8c5 1108 	str.w	r1, [r5, #264]	@ 0x108
34182fda:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34182fde:	06d8      	lsls	r0, r3, #27
34182fe0:	d514      	bpl.n	3418300c <HAL_RCCEx_PeriphCLKConfig+0x2d8>
34182fe2:	f8d4 50c8 	ldr.w	r5, [r4, #200]	@ 0xc8
34182fe6:	f5b5 1f00 	cmp.w	r5, #2097152	@ 0x200000
34182fea:	f001 80cd 	beq.w	34184188 <HAL_RCCEx_PeriphCLKConfig+0x1454>
34182fee:	f5b5 1f80 	cmp.w	r5, #1048576	@ 0x100000
34182ff2:	d103      	bne.n	34182ffc <HAL_RCCEx_PeriphCLKConfig+0x2c8>
34182ff4:	2640      	movs	r6, #64	@ 0x40
34182ff6:	492a      	ldr	r1, [pc, #168]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ff8:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34182ffc:	4e28      	ldr	r6, [pc, #160]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34182ffe:	f8d6 1144 	ldr.w	r1, [r6, #324]	@ 0x144
34183002:	f421 1140 	bic.w	r1, r1, #3145728	@ 0x300000
34183006:	4329      	orrs	r1, r5
34183008:	f8c6 1144 	str.w	r1, [r6, #324]	@ 0x144
3418300c:	0699      	lsls	r1, r3, #26
3418300e:	d514      	bpl.n	3418303a <HAL_RCCEx_PeriphCLKConfig+0x306>
34183010:	f8d4 50cc 	ldr.w	r5, [r4, #204]	@ 0xcc
34183014:	f5b5 5f00 	cmp.w	r5, #8192	@ 0x2000
34183018:	f001 80a1 	beq.w	3418415e <HAL_RCCEx_PeriphCLKConfig+0x142a>
3418301c:	f5b5 5f80 	cmp.w	r5, #4096	@ 0x1000
34183020:	d103      	bne.n	3418302a <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34183022:	2640      	movs	r6, #64	@ 0x40
34183024:	491e      	ldr	r1, [pc, #120]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183026:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
3418302a:	4e1d      	ldr	r6, [pc, #116]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
3418302c:	f8d6 1148 	ldr.w	r1, [r6, #328]	@ 0x148
34183030:	f421 5140 	bic.w	r1, r1, #12288	@ 0x3000
34183034:	4329      	orrs	r1, r5
34183036:	f8c6 1148 	str.w	r1, [r6, #328]	@ 0x148
3418303a:	065f      	lsls	r7, r3, #25
3418303c:	d509      	bpl.n	34183052 <HAL_RCCEx_PeriphCLKConfig+0x31e>
3418303e:	4d18      	ldr	r5, [pc, #96]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183040:	f8d4 60d0 	ldr.w	r6, [r4, #208]	@ 0xd0
34183044:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183048:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
3418304c:	4331      	orrs	r1, r6
3418304e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34183052:	061e      	lsls	r6, r3, #24
34183054:	d509      	bpl.n	3418306a <HAL_RCCEx_PeriphCLKConfig+0x336>
34183056:	4d12      	ldr	r5, [pc, #72]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183058:	f8d4 60d4 	ldr.w	r6, [r4, #212]	@ 0xd4
3418305c:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183060:	f421 1180 	bic.w	r1, r1, #1048576	@ 0x100000
34183064:	4331      	orrs	r1, r6
34183066:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
3418306a:	05dd      	lsls	r5, r3, #23
3418306c:	d509      	bpl.n	34183082 <HAL_RCCEx_PeriphCLKConfig+0x34e>
3418306e:	4d0c      	ldr	r5, [pc, #48]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183070:	f8d4 60d8 	ldr.w	r6, [r4, #216]	@ 0xd8
34183074:	f8d5 1148 	ldr.w	r1, [r5, #328]	@ 0x148
34183078:	f021 7180 	bic.w	r1, r1, #16777216	@ 0x1000000
3418307c:	4331      	orrs	r1, r6
3418307e:	f8c5 1148 	str.w	r1, [r5, #328]	@ 0x148
34183082:	0598      	lsls	r0, r3, #22
34183084:	d53b      	bpl.n	341830fe <HAL_RCCEx_PeriphCLKConfig+0x3ca>
34183086:	f8d4 60dc 	ldr.w	r6, [r4, #220]	@ 0xdc
3418308a:	2e02      	cmp	r6, #2
3418308c:	f001 8093 	beq.w	341841b6 <HAL_RCCEx_PeriphCLKConfig+0x1482>
34183090:	2e01      	cmp	r6, #1
34183092:	d127      	bne.n	341830e4 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
34183094:	2540      	movs	r5, #64	@ 0x40
34183096:	4902      	ldr	r1, [pc, #8]	@ (341830a0 <HAL_RCCEx_PeriphCLKConfig+0x36c>)
34183098:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
3418309c:	e022      	b.n	341830e4 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
3418309e:	bf00      	nop
341830a0:	56028000 	.word	0x56028000
341830a4:	03020014 	.word	0x03020014
341830a8:	03030014 	.word	0x03030014
341830ac:	03010014 	.word	0x03010014
341830b0:	56028144 	.word	0x56028144
341830b4:	03020414 	.word	0x03020414
341830b8:	03030414 	.word	0x03030414
341830bc:	03010414 	.word	0x03010414
341830c0:	03020814 	.word	0x03020814
341830c4:	03030814 	.word	0x03030814
341830c8:	03010814 	.word	0x03010814
341830cc:	0302001c 	.word	0x0302001c
341830d0:	0303001c 	.word	0x0303001c
341830d4:	0301001c 	.word	0x0301001c
341830d8:	0302041c 	.word	0x0302041c
341830dc:	0303041c 	.word	0x0303041c
341830e0:	0301041c 	.word	0x0301041c
341830e4:	f8d4 10e0 	ldr.w	r1, [r4, #224]	@ 0xe0
341830e8:	4fb6      	ldr	r7, [pc, #728]	@ (341833c4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341830ea:	1e4d      	subs	r5, r1, #1
341830ec:	f8d7 1148 	ldr.w	r1, [r7, #328]	@ 0x148
341830f0:	f021 01f3 	bic.w	r1, r1, #243	@ 0xf3
341830f4:	4331      	orrs	r1, r6
341830f6:	ea41 1105 	orr.w	r1, r1, r5, lsl #4
341830fa:	f8c7 1148 	str.w	r1, [r7, #328]	@ 0x148
341830fe:	0559      	lsls	r1, r3, #21
34183100:	d512      	bpl.n	34183128 <HAL_RCCEx_PeriphCLKConfig+0x3f4>
34183102:	f8d4 50e4 	ldr.w	r5, [r4, #228]	@ 0xe4
34183106:	2d02      	cmp	r5, #2
34183108:	f001 813f 	beq.w	3418438a <HAL_RCCEx_PeriphCLKConfig+0x1656>
3418310c:	2d01      	cmp	r5, #1
3418310e:	d103      	bne.n	34183118 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
34183110:	2640      	movs	r6, #64	@ 0x40
34183112:	49ac      	ldr	r1, [pc, #688]	@ (341833c4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
34183114:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183118:	4eaa      	ldr	r6, [pc, #680]	@ (341833c4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418311a:	f8d6 114c 	ldr.w	r1, [r6, #332]	@ 0x14c
3418311e:	f021 0103 	bic.w	r1, r1, #3
34183122:	4329      	orrs	r1, r5
34183124:	f8c6 114c 	str.w	r1, [r6, #332]	@ 0x14c
34183128:	04df      	lsls	r7, r3, #19
3418312a:	d51e      	bpl.n	3418316a <HAL_RCCEx_PeriphCLKConfig+0x436>
3418312c:	f8d4 10e8 	ldr.w	r1, [r4, #232]	@ 0xe8
34183130:	4da5      	ldr	r5, [pc, #660]	@ (341833c8 <HAL_RCCEx_PeriphCLKConfig+0x694>)
34183132:	42a9      	cmp	r1, r5
34183134:	f001 806b 	beq.w	3418420e <HAL_RCCEx_PeriphCLKConfig+0x14da>
34183138:	4da4      	ldr	r5, [pc, #656]	@ (341833cc <HAL_RCCEx_PeriphCLKConfig+0x698>)
3418313a:	42a9      	cmp	r1, r5
3418313c:	f001 8487 	beq.w	34184a4e <HAL_RCCEx_PeriphCLKConfig+0x1d1a>
34183140:	4da3      	ldr	r5, [pc, #652]	@ (341833d0 <HAL_RCCEx_PeriphCLKConfig+0x69c>)
34183142:	42a9      	cmp	r1, r5
34183144:	f000 860f 	beq.w	34183d66 <HAL_RCCEx_PeriphCLKConfig+0x1032>
34183148:	4ea2      	ldr	r6, [pc, #648]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418314a:	b2cf      	uxtb	r7, r1
3418314c:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183150:	59bd      	ldr	r5, [r7, r6]
34183152:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183156:	fa0c fc0e 	lsl.w	ip, ip, lr
3418315a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418315e:	ea25 050c 	bic.w	r5, r5, ip
34183162:	fa01 f10e 	lsl.w	r1, r1, lr
34183166:	4329      	orrs	r1, r5
34183168:	51b9      	str	r1, [r7, r6]
3418316a:	049e      	lsls	r6, r3, #18
3418316c:	d51e      	bpl.n	341831ac <HAL_RCCEx_PeriphCLKConfig+0x478>
3418316e:	f8d4 10ec 	ldr.w	r1, [r4, #236]	@ 0xec
34183172:	4d99      	ldr	r5, [pc, #612]	@ (341833d8 <HAL_RCCEx_PeriphCLKConfig+0x6a4>)
34183174:	42a9      	cmp	r1, r5
34183176:	f001 8134 	beq.w	341843e2 <HAL_RCCEx_PeriphCLKConfig+0x16ae>
3418317a:	4d98      	ldr	r5, [pc, #608]	@ (341833dc <HAL_RCCEx_PeriphCLKConfig+0x6a8>)
3418317c:	42a9      	cmp	r1, r5
3418317e:	f001 83a9 	beq.w	341848d4 <HAL_RCCEx_PeriphCLKConfig+0x1ba0>
34183182:	4d97      	ldr	r5, [pc, #604]	@ (341833e0 <HAL_RCCEx_PeriphCLKConfig+0x6ac>)
34183184:	42a9      	cmp	r1, r5
34183186:	f000 8600 	beq.w	34183d8a <HAL_RCCEx_PeriphCLKConfig+0x1056>
3418318a:	4e92      	ldr	r6, [pc, #584]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
3418318c:	b2cf      	uxtb	r7, r1
3418318e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183192:	59bd      	ldr	r5, [r7, r6]
34183194:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183198:	fa0c fc0e 	lsl.w	ip, ip, lr
3418319c:	f3c1 4107 	ubfx	r1, r1, #16, #8
341831a0:	ea25 050c 	bic.w	r5, r5, ip
341831a4:	fa01 f10e 	lsl.w	r1, r1, lr
341831a8:	4329      	orrs	r1, r5
341831aa:	51b9      	str	r1, [r7, r6]
341831ac:	045d      	lsls	r5, r3, #17
341831ae:	d51e      	bpl.n	341831ee <HAL_RCCEx_PeriphCLKConfig+0x4ba>
341831b0:	f8d4 10f0 	ldr.w	r1, [r4, #240]	@ 0xf0
341831b4:	4d8b      	ldr	r5, [pc, #556]	@ (341833e4 <HAL_RCCEx_PeriphCLKConfig+0x6b0>)
341831b6:	42a9      	cmp	r1, r5
341831b8:	f001 803e 	beq.w	34184238 <HAL_RCCEx_PeriphCLKConfig+0x1504>
341831bc:	4d8a      	ldr	r5, [pc, #552]	@ (341833e8 <HAL_RCCEx_PeriphCLKConfig+0x6b4>)
341831be:	42a9      	cmp	r1, r5
341831c0:	f001 845a 	beq.w	34184a78 <HAL_RCCEx_PeriphCLKConfig+0x1d44>
341831c4:	4d89      	ldr	r5, [pc, #548]	@ (341833ec <HAL_RCCEx_PeriphCLKConfig+0x6b8>)
341831c6:	42a9      	cmp	r1, r5
341831c8:	f000 85d9 	beq.w	34183d7e <HAL_RCCEx_PeriphCLKConfig+0x104a>
341831cc:	4e81      	ldr	r6, [pc, #516]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341831ce:	b2cf      	uxtb	r7, r1
341831d0:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341831d4:	59bd      	ldr	r5, [r7, r6]
341831d6:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341831da:	fa0c fc0e 	lsl.w	ip, ip, lr
341831de:	f3c1 4107 	ubfx	r1, r1, #16, #8
341831e2:	ea25 050c 	bic.w	r5, r5, ip
341831e6:	fa01 f10e 	lsl.w	r1, r1, lr
341831ea:	4329      	orrs	r1, r5
341831ec:	51b9      	str	r1, [r7, r6]
341831ee:	0418      	lsls	r0, r3, #16
341831f0:	d51e      	bpl.n	34183230 <HAL_RCCEx_PeriphCLKConfig+0x4fc>
341831f2:	f8d4 10f4 	ldr.w	r1, [r4, #244]	@ 0xf4
341831f6:	4d7e      	ldr	r5, [pc, #504]	@ (341833f0 <HAL_RCCEx_PeriphCLKConfig+0x6bc>)
341831f8:	42a9      	cmp	r1, r5
341831fa:	f001 8072 	beq.w	341842e2 <HAL_RCCEx_PeriphCLKConfig+0x15ae>
341831fe:	4d7d      	ldr	r5, [pc, #500]	@ (341833f4 <HAL_RCCEx_PeriphCLKConfig+0x6c0>)
34183200:	42a9      	cmp	r1, r5
34183202:	f001 82e6 	beq.w	341847d2 <HAL_RCCEx_PeriphCLKConfig+0x1a9e>
34183206:	4d7c      	ldr	r5, [pc, #496]	@ (341833f8 <HAL_RCCEx_PeriphCLKConfig+0x6c4>)
34183208:	42a9      	cmp	r1, r5
3418320a:	f000 85ee 	beq.w	34183dea <HAL_RCCEx_PeriphCLKConfig+0x10b6>
3418320e:	4e71      	ldr	r6, [pc, #452]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183210:	b2cf      	uxtb	r7, r1
34183212:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183216:	59bd      	ldr	r5, [r7, r6]
34183218:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418321c:	fa0c fc0e 	lsl.w	ip, ip, lr
34183220:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183224:	ea25 050c 	bic.w	r5, r5, ip
34183228:	fa01 f10e 	lsl.w	r1, r1, lr
3418322c:	4329      	orrs	r1, r5
3418322e:	51b9      	str	r1, [r7, r6]
34183230:	03d9      	lsls	r1, r3, #15
34183232:	d51e      	bpl.n	34183272 <HAL_RCCEx_PeriphCLKConfig+0x53e>
34183234:	f8d4 10f8 	ldr.w	r1, [r4, #248]	@ 0xf8
34183238:	4d70      	ldr	r5, [pc, #448]	@ (341833fc <HAL_RCCEx_PeriphCLKConfig+0x6c8>)
3418323a:	42a9      	cmp	r1, r5
3418323c:	f000 8750 	beq.w	341840e0 <HAL_RCCEx_PeriphCLKConfig+0x13ac>
34183240:	4d6f      	ldr	r5, [pc, #444]	@ (34183400 <HAL_RCCEx_PeriphCLKConfig+0x6cc>)
34183242:	42a9      	cmp	r1, r5
34183244:	f001 8481 	beq.w	34184b4a <HAL_RCCEx_PeriphCLKConfig+0x1e16>
34183248:	4d6e      	ldr	r5, [pc, #440]	@ (34183404 <HAL_RCCEx_PeriphCLKConfig+0x6d0>)
3418324a:	42a9      	cmp	r1, r5
3418324c:	f000 8591 	beq.w	34183d72 <HAL_RCCEx_PeriphCLKConfig+0x103e>
34183250:	4e60      	ldr	r6, [pc, #384]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183252:	b2cf      	uxtb	r7, r1
34183254:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183258:	59bd      	ldr	r5, [r7, r6]
3418325a:	ea4f 6c11 	mov.w	ip, r1, lsr #24
3418325e:	fa0c fc0e 	lsl.w	ip, ip, lr
34183262:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183266:	ea25 050c 	bic.w	r5, r5, ip
3418326a:	fa01 f10e 	lsl.w	r1, r1, lr
3418326e:	4329      	orrs	r1, r5
34183270:	51b9      	str	r1, [r7, r6]
34183272:	039f      	lsls	r7, r3, #14
34183274:	d51e      	bpl.n	341832b4 <HAL_RCCEx_PeriphCLKConfig+0x580>
34183276:	f8d4 10fc 	ldr.w	r1, [r4, #252]	@ 0xfc
3418327a:	4d63      	ldr	r5, [pc, #396]	@ (34183408 <HAL_RCCEx_PeriphCLKConfig+0x6d4>)
3418327c:	42a9      	cmp	r1, r5
3418327e:	f000 86dc 	beq.w	3418403a <HAL_RCCEx_PeriphCLKConfig+0x1306>
34183282:	4d62      	ldr	r5, [pc, #392]	@ (3418340c <HAL_RCCEx_PeriphCLKConfig+0x6d8>)
34183284:	42a9      	cmp	r1, r5
34183286:	f001 84df 	beq.w	34184c48 <HAL_RCCEx_PeriphCLKConfig+0x1f14>
3418328a:	4d61      	ldr	r5, [pc, #388]	@ (34183410 <HAL_RCCEx_PeriphCLKConfig+0x6dc>)
3418328c:	42a9      	cmp	r1, r5
3418328e:	f000 8594 	beq.w	34183dba <HAL_RCCEx_PeriphCLKConfig+0x1086>
34183292:	4e50      	ldr	r6, [pc, #320]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183294:	b2cf      	uxtb	r7, r1
34183296:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418329a:	59bd      	ldr	r5, [r7, r6]
3418329c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341832a0:	fa0c fc0e 	lsl.w	ip, ip, lr
341832a4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341832a8:	ea25 050c 	bic.w	r5, r5, ip
341832ac:	fa01 f10e 	lsl.w	r1, r1, lr
341832b0:	4329      	orrs	r1, r5
341832b2:	51b9      	str	r1, [r7, r6]
341832b4:	035e      	lsls	r6, r3, #13
341832b6:	d51d      	bpl.n	341832f4 <HAL_RCCEx_PeriphCLKConfig+0x5c0>
341832b8:	f8d4 1100 	ldr.w	r1, [r4, #256]	@ 0x100
341832bc:	4d55      	ldr	r5, [pc, #340]	@ (34183414 <HAL_RCCEx_PeriphCLKConfig+0x6e0>)
341832be:	42a9      	cmp	r1, r5
341832c0:	f000 8790 	beq.w	341841e4 <HAL_RCCEx_PeriphCLKConfig+0x14b0>
341832c4:	4d54      	ldr	r5, [pc, #336]	@ (34183418 <HAL_RCCEx_PeriphCLKConfig+0x6e4>)
341832c6:	42a9      	cmp	r1, r5
341832c8:	d103      	bne.n	341832d2 <HAL_RCCEx_PeriphCLKConfig+0x59e>
341832ca:	2640      	movs	r6, #64	@ 0x40
341832cc:	4d3d      	ldr	r5, [pc, #244]	@ (341833c4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
341832ce:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
341832d2:	4e40      	ldr	r6, [pc, #256]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
341832d4:	b2cf      	uxtb	r7, r1
341832d6:	f3c1 2e04 	ubfx	lr, r1, #8, #5
341832da:	59bd      	ldr	r5, [r7, r6]
341832dc:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341832e0:	fa0c fc0e 	lsl.w	ip, ip, lr
341832e4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341832e8:	ea25 050c 	bic.w	r5, r5, ip
341832ec:	fa01 f10e 	lsl.w	r1, r1, lr
341832f0:	4329      	orrs	r1, r5
341832f2:	51b9      	str	r1, [r7, r6]
341832f4:	031d      	lsls	r5, r3, #12
341832f6:	d51d      	bpl.n	34183334 <HAL_RCCEx_PeriphCLKConfig+0x600>
341832f8:	f8d4 1104 	ldr.w	r1, [r4, #260]	@ 0x104
341832fc:	4d47      	ldr	r5, [pc, #284]	@ (3418341c <HAL_RCCEx_PeriphCLKConfig+0x6e8>)
341832fe:	42a9      	cmp	r1, r5
34183300:	f001 8019 	beq.w	34184336 <HAL_RCCEx_PeriphCLKConfig+0x1602>
34183304:	4d46      	ldr	r5, [pc, #280]	@ (34183420 <HAL_RCCEx_PeriphCLKConfig+0x6ec>)
34183306:	42a9      	cmp	r1, r5
34183308:	d103      	bne.n	34183312 <HAL_RCCEx_PeriphCLKConfig+0x5de>
3418330a:	2640      	movs	r6, #64	@ 0x40
3418330c:	4d2d      	ldr	r5, [pc, #180]	@ (341833c4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418330e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183312:	4e30      	ldr	r6, [pc, #192]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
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
34183334:	02d8      	lsls	r0, r3, #11
34183336:	d51d      	bpl.n	34183374 <HAL_RCCEx_PeriphCLKConfig+0x640>
34183338:	f8d4 1108 	ldr.w	r1, [r4, #264]	@ 0x108
3418333c:	4d39      	ldr	r5, [pc, #228]	@ (34183424 <HAL_RCCEx_PeriphCLKConfig+0x6f0>)
3418333e:	42a9      	cmp	r1, r5
34183340:	f000 878f 	beq.w	34184262 <HAL_RCCEx_PeriphCLKConfig+0x152e>
34183344:	4d38      	ldr	r5, [pc, #224]	@ (34183428 <HAL_RCCEx_PeriphCLKConfig+0x6f4>)
34183346:	42a9      	cmp	r1, r5
34183348:	d103      	bne.n	34183352 <HAL_RCCEx_PeriphCLKConfig+0x61e>
3418334a:	2640      	movs	r6, #64	@ 0x40
3418334c:	4d1d      	ldr	r5, [pc, #116]	@ (341833c4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418334e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183352:	4e20      	ldr	r6, [pc, #128]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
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
34183374:	0299      	lsls	r1, r3, #10
34183376:	d51d      	bpl.n	341833b4 <HAL_RCCEx_PeriphCLKConfig+0x680>
34183378:	f8d4 110c 	ldr.w	r1, [r4, #268]	@ 0x10c
3418337c:	4d2b      	ldr	r5, [pc, #172]	@ (3418342c <HAL_RCCEx_PeriphCLKConfig+0x6f8>)
3418337e:	42a9      	cmp	r1, r5
34183380:	f000 85f4 	beq.w	34183f6c <HAL_RCCEx_PeriphCLKConfig+0x1238>
34183384:	4d2a      	ldr	r5, [pc, #168]	@ (34183430 <HAL_RCCEx_PeriphCLKConfig+0x6fc>)
34183386:	42a9      	cmp	r1, r5
34183388:	d103      	bne.n	34183392 <HAL_RCCEx_PeriphCLKConfig+0x65e>
3418338a:	2640      	movs	r6, #64	@ 0x40
3418338c:	4d0d      	ldr	r5, [pc, #52]	@ (341833c4 <HAL_RCCEx_PeriphCLKConfig+0x690>)
3418338e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183392:	4e10      	ldr	r6, [pc, #64]	@ (341833d4 <HAL_RCCEx_PeriphCLKConfig+0x6a0>)
34183394:	b2cf      	uxtb	r7, r1
34183396:	f3c1 2e04 	ubfx	lr, r1, #8, #5
3418339a:	59bd      	ldr	r5, [r7, r6]
3418339c:	ea4f 6c11 	mov.w	ip, r1, lsr #24
341833a0:	fa0c fc0e 	lsl.w	ip, ip, lr
341833a4:	f3c1 4107 	ubfx	r1, r1, #16, #8
341833a8:	ea25 050c 	bic.w	r5, r5, ip
341833ac:	fa01 f10e 	lsl.w	r1, r1, lr
341833b0:	4329      	orrs	r1, r5
341833b2:	51b9      	str	r1, [r7, r6]
341833b4:	025f      	lsls	r7, r3, #9
341833b6:	d559      	bpl.n	3418346c <HAL_RCCEx_PeriphCLKConfig+0x738>
341833b8:	f8d4 1110 	ldr.w	r1, [r4, #272]	@ 0x110
341833bc:	4d1d      	ldr	r5, [pc, #116]	@ (34183434 <HAL_RCCEx_PeriphCLKConfig+0x700>)
341833be:	42a9      	cmp	r1, r5
341833c0:	e03a      	b.n	34183438 <HAL_RCCEx_PeriphCLKConfig+0x704>
341833c2:	bf00      	nop
341833c4:	56028000 	.word	0x56028000
341833c8:	0702000c 	.word	0x0702000c
341833cc:	0703000c 	.word	0x0703000c
341833d0:	0701000c 	.word	0x0701000c
341833d4:	56028144 	.word	0x56028144
341833d8:	0702040c 	.word	0x0702040c
341833dc:	0703040c 	.word	0x0703040c
341833e0:	0701040c 	.word	0x0701040c
341833e4:	0702080c 	.word	0x0702080c
341833e8:	0703080c 	.word	0x0703080c
341833ec:	0701080c 	.word	0x0701080c
341833f0:	07020c0c 	.word	0x07020c0c
341833f4:	07030c0c 	.word	0x07030c0c
341833f8:	07010c0c 	.word	0x07010c0c
341833fc:	0702100c 	.word	0x0702100c
34183400:	0703100c 	.word	0x0703100c
34183404:	0701100c 	.word	0x0701100c
34183408:	0702140c 	.word	0x0702140c
3418340c:	0703140c 	.word	0x0703140c
34183410:	0701140c 	.word	0x0701140c
34183414:	0702082c 	.word	0x0702082c
34183418:	0701082c 	.word	0x0701082c
3418341c:	07020c2c 	.word	0x07020c2c
34183420:	07010c2c 	.word	0x07010c2c
34183424:	0702102c 	.word	0x0702102c
34183428:	0701102c 	.word	0x0701102c
3418342c:	0702142c 	.word	0x0702142c
34183430:	0701142c 	.word	0x0701142c
34183434:	0702182c 	.word	0x0702182c
34183438:	f001 807b 	beq.w	34184532 <HAL_RCCEx_PeriphCLKConfig+0x17fe>
3418343c:	4dbf      	ldr	r5, [pc, #764]	@ (3418373c <HAL_RCCEx_PeriphCLKConfig+0xa08>)
3418343e:	42a9      	cmp	r1, r5
34183440:	d103      	bne.n	3418344a <HAL_RCCEx_PeriphCLKConfig+0x716>
34183442:	2640      	movs	r6, #64	@ 0x40
34183444:	4dbe      	ldr	r5, [pc, #760]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183446:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
3418344a:	4ebe      	ldr	r6, [pc, #760]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418344c:	b2cf      	uxtb	r7, r1
3418344e:	f3c1 2e04 	ubfx	lr, r1, #8, #5
34183452:	59bd      	ldr	r5, [r7, r6]
34183454:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183458:	fa0c fc0e 	lsl.w	ip, ip, lr
3418345c:	f3c1 4107 	ubfx	r1, r1, #16, #8
34183460:	ea25 050c 	bic.w	r5, r5, ip
34183464:	fa01 f10e 	lsl.w	r1, r1, lr
34183468:	4329      	orrs	r1, r5
3418346a:	51b9      	str	r1, [r7, r6]
3418346c:	021e      	lsls	r6, r3, #8
3418346e:	d515      	bpl.n	3418349c <HAL_RCCEx_PeriphCLKConfig+0x768>
34183470:	f8d4 5114 	ldr.w	r5, [r4, #276]	@ 0x114
34183474:	f5b5 7f00 	cmp.w	r5, #512	@ 0x200
34183478:	f001 80c7 	beq.w	3418460a <HAL_RCCEx_PeriphCLKConfig+0x18d6>
3418347c:	f5b5 7f40 	cmp.w	r5, #768	@ 0x300
34183480:	f001 8291 	beq.w	341849a6 <HAL_RCCEx_PeriphCLKConfig+0x1c72>
34183484:	f5b5 7f80 	cmp.w	r5, #256	@ 0x100
34183488:	f000 84e8 	beq.w	34183e5c <HAL_RCCEx_PeriphCLKConfig+0x1128>
3418348c:	4eac      	ldr	r6, [pc, #688]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
3418348e:	f8d6 1178 	ldr.w	r1, [r6, #376]	@ 0x178
34183492:	f421 61e0 	bic.w	r1, r1, #1792	@ 0x700
34183496:	4329      	orrs	r1, r5
34183498:	f8c6 1178 	str.w	r1, [r6, #376]	@ 0x178
3418349c:	01dd      	lsls	r5, r3, #7
3418349e:	d514      	bpl.n	341834ca <HAL_RCCEx_PeriphCLKConfig+0x796>
341834a0:	f8d4 5118 	ldr.w	r5, [r4, #280]	@ 0x118
341834a4:	f1b5 7f00 	cmp.w	r5, #33554432	@ 0x2000000
341834a8:	f000 86f0 	beq.w	3418428c <HAL_RCCEx_PeriphCLKConfig+0x1558>
341834ac:	f1b5 7f80 	cmp.w	r5, #16777216	@ 0x1000000
341834b0:	d103      	bne.n	341834ba <HAL_RCCEx_PeriphCLKConfig+0x786>
341834b2:	2640      	movs	r6, #64	@ 0x40
341834b4:	49a2      	ldr	r1, [pc, #648]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341834b6:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
341834ba:	4ea1      	ldr	r6, [pc, #644]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341834bc:	f8d6 1150 	ldr.w	r1, [r6, #336]	@ 0x150
341834c0:	f021 7140 	bic.w	r1, r1, #50331648	@ 0x3000000
341834c4:	4329      	orrs	r1, r5
341834c6:	f8c6 1150 	str.w	r1, [r6, #336]	@ 0x150
341834ca:	0198      	lsls	r0, r3, #6
341834cc:	d515      	bpl.n	341834fa <HAL_RCCEx_PeriphCLKConfig+0x7c6>
341834ce:	f8d4 511c 	ldr.w	r5, [r4, #284]	@ 0x11c
341834d2:	f5b5 3f00 	cmp.w	r5, #131072	@ 0x20000
341834d6:	f001 8017 	beq.w	34184508 <HAL_RCCEx_PeriphCLKConfig+0x17d4>
341834da:	f5b5 3f40 	cmp.w	r5, #196608	@ 0x30000
341834de:	f001 8349 	beq.w	34184b74 <HAL_RCCEx_PeriphCLKConfig+0x1e40>
341834e2:	f5b5 3f80 	cmp.w	r5, #65536	@ 0x10000
341834e6:	f000 84ae 	beq.w	34183e46 <HAL_RCCEx_PeriphCLKConfig+0x1112>
341834ea:	4e95      	ldr	r6, [pc, #596]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341834ec:	f8d6 1154 	ldr.w	r1, [r6, #340]	@ 0x154
341834f0:	f421 21e0 	bic.w	r1, r1, #458752	@ 0x70000
341834f4:	4329      	orrs	r1, r5
341834f6:	f8c6 1154 	str.w	r1, [r6, #340]	@ 0x154
341834fa:	0159      	lsls	r1, r3, #5
341834fc:	d512      	bpl.n	34183524 <HAL_RCCEx_PeriphCLKConfig+0x7f0>
341834fe:	f8d4 5120 	ldr.w	r5, [r4, #288]	@ 0x120
34183502:	2d20      	cmp	r5, #32
34183504:	f001 802c 	beq.w	34184560 <HAL_RCCEx_PeriphCLKConfig+0x182c>
34183508:	2d10      	cmp	r5, #16
3418350a:	d103      	bne.n	34183514 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
3418350c:	2640      	movs	r6, #64	@ 0x40
3418350e:	498c      	ldr	r1, [pc, #560]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183510:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183514:	4e8a      	ldr	r6, [pc, #552]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
34183516:	f8d6 115c 	ldr.w	r1, [r6, #348]	@ 0x15c
3418351a:	f021 0130 	bic.w	r1, r1, #48	@ 0x30
3418351e:	4329      	orrs	r1, r5
34183520:	f8c6 115c 	str.w	r1, [r6, #348]	@ 0x15c
34183524:	00df      	lsls	r7, r3, #3
34183526:	d521      	bpl.n	3418356c <HAL_RCCEx_PeriphCLKConfig+0x838>
34183528:	f8d4 1124 	ldr.w	r1, [r4, #292]	@ 0x124
3418352c:	4d86      	ldr	r5, [pc, #536]	@ (34183748 <HAL_RCCEx_PeriphCLKConfig+0xa14>)
3418352e:	42a9      	cmp	r1, r5
34183530:	f001 80d2 	beq.w	341846d8 <HAL_RCCEx_PeriphCLKConfig+0x19a4>
34183534:	4d85      	ldr	r5, [pc, #532]	@ (3418374c <HAL_RCCEx_PeriphCLKConfig+0xa18>)
34183536:	42a9      	cmp	r1, r5
34183538:	f001 81e1 	beq.w	341848fe <HAL_RCCEx_PeriphCLKConfig+0x1bca>
3418353c:	4d84      	ldr	r5, [pc, #528]	@ (34183750 <HAL_RCCEx_PeriphCLKConfig+0xa1c>)
3418353e:	42a9      	cmp	r1, r5
34183540:	f000 8498 	beq.w	34183e74 <HAL_RCCEx_PeriphCLKConfig+0x1140>
34183544:	4e7f      	ldr	r6, [pc, #508]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183546:	fa5f fe81 	uxtb.w	lr, r1
3418354a:	f3c1 2704 	ubfx	r7, r1, #8, #5
3418354e:	f85e 5006 	ldr.w	r5, [lr, r6]
34183552:	ea4f 6c11 	mov.w	ip, r1, lsr #24
34183556:	fa0c fc07 	lsl.w	ip, ip, r7
3418355a:	f3c1 4107 	ubfx	r1, r1, #16, #8
3418355e:	ea25 0c0c 	bic.w	ip, r5, ip
34183562:	40b9      	lsls	r1, r7
34183564:	ea4c 0101 	orr.w	r1, ip, r1
34183568:	f84e 1006 	str.w	r1, [lr, r6]
3418356c:	009e      	lsls	r6, r3, #2
3418356e:	d520      	bpl.n	341835b2 <HAL_RCCEx_PeriphCLKConfig+0x87e>
34183570:	f8d4 3128 	ldr.w	r3, [r4, #296]	@ 0x128
34183574:	4977      	ldr	r1, [pc, #476]	@ (34183754 <HAL_RCCEx_PeriphCLKConfig+0xa20>)
34183576:	428b      	cmp	r3, r1
34183578:	f000 869f 	beq.w	341842ba <HAL_RCCEx_PeriphCLKConfig+0x1586>
3418357c:	4976      	ldr	r1, [pc, #472]	@ (34183758 <HAL_RCCEx_PeriphCLKConfig+0xa24>)
3418357e:	428b      	cmp	r3, r1
34183580:	f001 8113 	beq.w	341847aa <HAL_RCCEx_PeriphCLKConfig+0x1a76>
34183584:	4975      	ldr	r1, [pc, #468]	@ (3418375c <HAL_RCCEx_PeriphCLKConfig+0xa28>)
34183586:	428b      	cmp	r3, r1
34183588:	f000 8441 	beq.w	34183e0e <HAL_RCCEx_PeriphCLKConfig+0x10da>
3418358c:	4e6d      	ldr	r6, [pc, #436]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418358e:	fa5f fc83 	uxtb.w	ip, r3
34183592:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183596:	f85c 1006 	ldr.w	r1, [ip, r6]
3418359a:	0e1d      	lsrs	r5, r3, #24
3418359c:	fa05 f50e 	lsl.w	r5, r5, lr
341835a0:	f3c3 4307 	ubfx	r3, r3, #16, #8
341835a4:	ea21 0105 	bic.w	r1, r1, r5
341835a8:	fa03 f30e 	lsl.w	r3, r3, lr
341835ac:	430b      	orrs	r3, r1
341835ae:	f84c 3006 	str.w	r3, [ip, r6]
341835b2:	07d5      	lsls	r5, r2, #31
341835b4:	d512      	bpl.n	341835dc <HAL_RCCEx_PeriphCLKConfig+0x8a8>
341835b6:	f8d4 114c 	ldr.w	r1, [r4, #332]	@ 0x14c
341835ba:	2902      	cmp	r1, #2
341835bc:	f000 84eb 	beq.w	34183f96 <HAL_RCCEx_PeriphCLKConfig+0x1262>
341835c0:	2903      	cmp	r1, #3
341835c2:	f001 82ec 	beq.w	34184b9e <HAL_RCCEx_PeriphCLKConfig+0x1e6a>
341835c6:	2901      	cmp	r1, #1
341835c8:	f000 8437 	beq.w	34183e3a <HAL_RCCEx_PeriphCLKConfig+0x1106>
341835cc:	4d5c      	ldr	r5, [pc, #368]	@ (34183740 <HAL_RCCEx_PeriphCLKConfig+0xa0c>)
341835ce:	f8d5 3164 	ldr.w	r3, [r5, #356]	@ 0x164
341835d2:	f023 0307 	bic.w	r3, r3, #7
341835d6:	430b      	orrs	r3, r1
341835d8:	f8c5 3164 	str.w	r3, [r5, #356]	@ 0x164
341835dc:	0790      	lsls	r0, r2, #30
341835de:	d520      	bpl.n	34183622 <HAL_RCCEx_PeriphCLKConfig+0x8ee>
341835e0:	f8d4 3134 	ldr.w	r3, [r4, #308]	@ 0x134
341835e4:	495e      	ldr	r1, [pc, #376]	@ (34183760 <HAL_RCCEx_PeriphCLKConfig+0xa2c>)
341835e6:	428b      	cmp	r3, r1
341835e8:	f000 87d1 	beq.w	3418458e <HAL_RCCEx_PeriphCLKConfig+0x185a>
341835ec:	495d      	ldr	r1, [pc, #372]	@ (34183764 <HAL_RCCEx_PeriphCLKConfig+0xa30>)
341835ee:	428b      	cmp	r3, r1
341835f0:	f001 81ee 	beq.w	341849d0 <HAL_RCCEx_PeriphCLKConfig+0x1c9c>
341835f4:	495c      	ldr	r1, [pc, #368]	@ (34183768 <HAL_RCCEx_PeriphCLKConfig+0xa34>)
341835f6:	428b      	cmp	r3, r1
341835f8:	f000 8414 	beq.w	34183e24 <HAL_RCCEx_PeriphCLKConfig+0x10f0>
341835fc:	4e51      	ldr	r6, [pc, #324]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341835fe:	fa5f fc83 	uxtb.w	ip, r3
34183602:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183606:	f85c 1006 	ldr.w	r1, [ip, r6]
3418360a:	0e1d      	lsrs	r5, r3, #24
3418360c:	fa05 f50e 	lsl.w	r5, r5, lr
34183610:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183614:	ea21 0105 	bic.w	r1, r1, r5
34183618:	fa03 f30e 	lsl.w	r3, r3, lr
3418361c:	430b      	orrs	r3, r1
3418361e:	f84c 3006 	str.w	r3, [ip, r6]
34183622:	0751      	lsls	r1, r2, #29
34183624:	d520      	bpl.n	34183668 <HAL_RCCEx_PeriphCLKConfig+0x934>
34183626:	f8d4 3138 	ldr.w	r3, [r4, #312]	@ 0x138
3418362a:	4950      	ldr	r1, [pc, #320]	@ (3418376c <HAL_RCCEx_PeriphCLKConfig+0xa38>)
3418362c:	428b      	cmp	r3, r1
3418362e:	f001 8001 	beq.w	34184634 <HAL_RCCEx_PeriphCLKConfig+0x1900>
34183632:	494f      	ldr	r1, [pc, #316]	@ (34183770 <HAL_RCCEx_PeriphCLKConfig+0xa3c>)
34183634:	428b      	cmp	r3, r1
34183636:	f001 8177 	beq.w	34184928 <HAL_RCCEx_PeriphCLKConfig+0x1bf4>
3418363a:	494e      	ldr	r1, [pc, #312]	@ (34183774 <HAL_RCCEx_PeriphCLKConfig+0xa40>)
3418363c:	428b      	cmp	r3, r1
3418363e:	f000 8413 	beq.w	34183e68 <HAL_RCCEx_PeriphCLKConfig+0x1134>
34183642:	4e40      	ldr	r6, [pc, #256]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183644:	fa5f fc83 	uxtb.w	ip, r3
34183648:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418364c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183650:	0e1d      	lsrs	r5, r3, #24
34183652:	fa05 f50e 	lsl.w	r5, r5, lr
34183656:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418365a:	ea21 0105 	bic.w	r1, r1, r5
3418365e:	fa03 f30e 	lsl.w	r3, r3, lr
34183662:	430b      	orrs	r3, r1
34183664:	f84c 3006 	str.w	r3, [ip, r6]
34183668:	0713      	lsls	r3, r2, #28
3418366a:	d520      	bpl.n	341836ae <HAL_RCCEx_PeriphCLKConfig+0x97a>
3418366c:	f8d4 313c 	ldr.w	r3, [r4, #316]	@ 0x13c
34183670:	4941      	ldr	r1, [pc, #260]	@ (34183778 <HAL_RCCEx_PeriphCLKConfig+0xa44>)
34183672:	428b      	cmp	r3, r1
34183674:	f000 84a3 	beq.w	34183fbe <HAL_RCCEx_PeriphCLKConfig+0x128a>
34183678:	4940      	ldr	r1, [pc, #256]	@ (3418377c <HAL_RCCEx_PeriphCLKConfig+0xa48>)
3418367a:	428b      	cmp	r3, r1
3418367c:	f001 82f9 	beq.w	34184c72 <HAL_RCCEx_PeriphCLKConfig+0x1f3e>
34183680:	493f      	ldr	r1, [pc, #252]	@ (34183780 <HAL_RCCEx_PeriphCLKConfig+0xa4c>)
34183682:	428b      	cmp	r3, r1
34183684:	f000 83c9 	beq.w	34183e1a <HAL_RCCEx_PeriphCLKConfig+0x10e6>
34183688:	4e2e      	ldr	r6, [pc, #184]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
3418368a:	fa5f fc83 	uxtb.w	ip, r3
3418368e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183692:	f85c 1006 	ldr.w	r1, [ip, r6]
34183696:	0e1d      	lsrs	r5, r3, #24
34183698:	fa05 f50e 	lsl.w	r5, r5, lr
3418369c:	f3c3 4307 	ubfx	r3, r3, #16, #8
341836a0:	ea21 0105 	bic.w	r1, r1, r5
341836a4:	fa03 f30e 	lsl.w	r3, r3, lr
341836a8:	430b      	orrs	r3, r1
341836aa:	f84c 3006 	str.w	r3, [ip, r6]
341836ae:	06d7      	lsls	r7, r2, #27
341836b0:	d520      	bpl.n	341836f4 <HAL_RCCEx_PeriphCLKConfig+0x9c0>
341836b2:	f8d4 3140 	ldr.w	r3, [r4, #320]	@ 0x140
341836b6:	4933      	ldr	r1, [pc, #204]	@ (34183784 <HAL_RCCEx_PeriphCLKConfig+0xa50>)
341836b8:	428b      	cmp	r3, r1
341836ba:	f000 8710 	beq.w	341844de <HAL_RCCEx_PeriphCLKConfig+0x17aa>
341836be:	4932      	ldr	r1, [pc, #200]	@ (34183788 <HAL_RCCEx_PeriphCLKConfig+0xa54>)
341836c0:	428b      	cmp	r3, r1
341836c2:	f001 81af 	beq.w	34184a24 <HAL_RCCEx_PeriphCLKConfig+0x1cf0>
341836c6:	4931      	ldr	r1, [pc, #196]	@ (3418378c <HAL_RCCEx_PeriphCLKConfig+0xa58>)
341836c8:	428b      	cmp	r3, r1
341836ca:	f000 83c2 	beq.w	34183e52 <HAL_RCCEx_PeriphCLKConfig+0x111e>
341836ce:	4e1d      	ldr	r6, [pc, #116]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
341836d0:	fa5f fc83 	uxtb.w	ip, r3
341836d4:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341836d8:	f85c 1006 	ldr.w	r1, [ip, r6]
341836dc:	0e1d      	lsrs	r5, r3, #24
341836de:	fa05 f50e 	lsl.w	r5, r5, lr
341836e2:	f3c3 4307 	ubfx	r3, r3, #16, #8
341836e6:	ea21 0105 	bic.w	r1, r1, r5
341836ea:	fa03 f30e 	lsl.w	r3, r3, lr
341836ee:	430b      	orrs	r3, r1
341836f0:	f84c 3006 	str.w	r3, [ip, r6]
341836f4:	0696      	lsls	r6, r2, #26
341836f6:	d551      	bpl.n	3418379c <HAL_RCCEx_PeriphCLKConfig+0xa68>
341836f8:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
341836fc:	4924      	ldr	r1, [pc, #144]	@ (34183790 <HAL_RCCEx_PeriphCLKConfig+0xa5c>)
341836fe:	428b      	cmp	r3, r1
34183700:	f000 8471 	beq.w	34183fe6 <HAL_RCCEx_PeriphCLKConfig+0x12b2>
34183704:	4923      	ldr	r1, [pc, #140]	@ (34183794 <HAL_RCCEx_PeriphCLKConfig+0xa60>)
34183706:	428b      	cmp	r3, r1
34183708:	f001 82c8 	beq.w	34184c9c <HAL_RCCEx_PeriphCLKConfig+0x1f68>
3418370c:	4922      	ldr	r1, [pc, #136]	@ (34183798 <HAL_RCCEx_PeriphCLKConfig+0xa64>)
3418370e:	428b      	cmp	r3, r1
34183710:	f000 838e 	beq.w	34183e30 <HAL_RCCEx_PeriphCLKConfig+0x10fc>
34183714:	4e0b      	ldr	r6, [pc, #44]	@ (34183744 <HAL_RCCEx_PeriphCLKConfig+0xa10>)
34183716:	fa5f fc83 	uxtb.w	ip, r3
3418371a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418371e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183722:	0e1d      	lsrs	r5, r3, #24
34183724:	fa05 f50e 	lsl.w	r5, r5, lr
34183728:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418372c:	ea21 0105 	bic.w	r1, r1, r5
34183730:	fa03 f30e 	lsl.w	r3, r3, lr
34183734:	430b      	orrs	r3, r1
34183736:	f84c 3006 	str.w	r3, [ip, r6]
3418373a:	e02f      	b.n	3418379c <HAL_RCCEx_PeriphCLKConfig+0xa68>
3418373c:	0701182c 	.word	0x0701182c
34183740:	56028000 	.word	0x56028000
34183744:	56028144 	.word	0x56028144
34183748:	07021418 	.word	0x07021418
3418374c:	07031418 	.word	0x07031418
34183750:	07011418 	.word	0x07011418
34183754:	07021818 	.word	0x07021818
34183758:	07031818 	.word	0x07031818
3418375c:	07011818 	.word	0x07011818
34183760:	07020420 	.word	0x07020420
34183764:	07030420 	.word	0x07030420
34183768:	07010420 	.word	0x07010420
3418376c:	07020820 	.word	0x07020820
34183770:	07030820 	.word	0x07030820
34183774:	07010820 	.word	0x07010820
34183778:	07020c20 	.word	0x07020c20
3418377c:	07030c20 	.word	0x07030c20
34183780:	07010c20 	.word	0x07010c20
34183784:	07021020 	.word	0x07021020
34183788:	07031020 	.word	0x07031020
3418378c:	07011020 	.word	0x07011020
34183790:	07021420 	.word	0x07021420
34183794:	07031420 	.word	0x07031420
34183798:	07011420 	.word	0x07011420
3418379c:	0655      	lsls	r5, r2, #25
3418379e:	d520      	bpl.n	341837e2 <HAL_RCCEx_PeriphCLKConfig+0xaae>
341837a0:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
341837a4:	49c4      	ldr	r1, [pc, #784]	@ (34183ab8 <HAL_RCCEx_PeriphCLKConfig+0xd84>)
341837a6:	428b      	cmp	r3, r1
341837a8:	f000 8782 	beq.w	341846b0 <HAL_RCCEx_PeriphCLKConfig+0x197c>
341837ac:	49c3      	ldr	r1, [pc, #780]	@ (34183abc <HAL_RCCEx_PeriphCLKConfig+0xd88>)
341837ae:	428b      	cmp	r3, r1
341837b0:	f000 87a7 	beq.w	34184702 <HAL_RCCEx_PeriphCLKConfig+0x19ce>
341837b4:	49c2      	ldr	r1, [pc, #776]	@ (34183ac0 <HAL_RCCEx_PeriphCLKConfig+0xd8c>)
341837b6:	428b      	cmp	r3, r1
341837b8:	f000 8362 	beq.w	34183e80 <HAL_RCCEx_PeriphCLKConfig+0x114c>
341837bc:	4ec1      	ldr	r6, [pc, #772]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341837be:	fa5f fc83 	uxtb.w	ip, r3
341837c2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341837c6:	f85c 1006 	ldr.w	r1, [ip, r6]
341837ca:	0e1d      	lsrs	r5, r3, #24
341837cc:	fa05 f50e 	lsl.w	r5, r5, lr
341837d0:	f3c3 4307 	ubfx	r3, r3, #16, #8
341837d4:	ea21 0105 	bic.w	r1, r1, r5
341837d8:	fa03 f30e 	lsl.w	r3, r3, lr
341837dc:	430b      	orrs	r3, r1
341837de:	f84c 3006 	str.w	r3, [ip, r6]
341837e2:	05d0      	lsls	r0, r2, #23
341837e4:	d520      	bpl.n	34183828 <HAL_RCCEx_PeriphCLKConfig+0xaf4>
341837e6:	f8d4 3150 	ldr.w	r3, [r4, #336]	@ 0x150
341837ea:	49b7      	ldr	r1, [pc, #732]	@ (34183ac8 <HAL_RCCEx_PeriphCLKConfig+0xd94>)
341837ec:	428b      	cmp	r3, r1
341837ee:	f000 8735 	beq.w	3418465c <HAL_RCCEx_PeriphCLKConfig+0x1928>
341837f2:	49b6      	ldr	r1, [pc, #728]	@ (34183acc <HAL_RCCEx_PeriphCLKConfig+0xd98>)
341837f4:	428b      	cmp	r3, r1
341837f6:	f000 8799 	beq.w	3418472c <HAL_RCCEx_PeriphCLKConfig+0x19f8>
341837fa:	49b5      	ldr	r1, [pc, #724]	@ (34183ad0 <HAL_RCCEx_PeriphCLKConfig+0xd9c>)
341837fc:	428b      	cmp	r3, r1
341837fe:	f000 834f 	beq.w	34183ea0 <HAL_RCCEx_PeriphCLKConfig+0x116c>
34183802:	4eb0      	ldr	r6, [pc, #704]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183804:	fa5f fc83 	uxtb.w	ip, r3
34183808:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418380c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183810:	0e1d      	lsrs	r5, r3, #24
34183812:	fa05 f50e 	lsl.w	r5, r5, lr
34183816:	f3c3 4307 	ubfx	r3, r3, #16, #8
3418381a:	ea21 0105 	bic.w	r1, r1, r5
3418381e:	fa03 f30e 	lsl.w	r3, r3, lr
34183822:	430b      	orrs	r3, r1
34183824:	f84c 3006 	str.w	r3, [ip, r6]
34183828:	0591      	lsls	r1, r2, #22
3418382a:	d520      	bpl.n	3418386e <HAL_RCCEx_PeriphCLKConfig+0xb3a>
3418382c:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
34183830:	49a8      	ldr	r1, [pc, #672]	@ (34183ad4 <HAL_RCCEx_PeriphCLKConfig+0xda0>)
34183832:	428b      	cmp	r3, r1
34183834:	f000 8372 	beq.w	34183f1c <HAL_RCCEx_PeriphCLKConfig+0x11e8>
34183838:	49a7      	ldr	r1, [pc, #668]	@ (34183ad8 <HAL_RCCEx_PeriphCLKConfig+0xda4>)
3418383a:	428b      	cmp	r3, r1
3418383c:	f001 809e 	beq.w	3418497c <HAL_RCCEx_PeriphCLKConfig+0x1c48>
34183840:	49a6      	ldr	r1, [pc, #664]	@ (34183adc <HAL_RCCEx_PeriphCLKConfig+0xda8>)
34183842:	428b      	cmp	r3, r1
34183844:	f000 8340 	beq.w	34183ec8 <HAL_RCCEx_PeriphCLKConfig+0x1194>
34183848:	4e9e      	ldr	r6, [pc, #632]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418384a:	fa5f fc83 	uxtb.w	ip, r3
3418384e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183852:	f85c 1006 	ldr.w	r1, [ip, r6]
34183856:	0e1d      	lsrs	r5, r3, #24
34183858:	fa05 f50e 	lsl.w	r5, r5, lr
3418385c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183860:	ea21 0105 	bic.w	r1, r1, r5
34183864:	fa03 f30e 	lsl.w	r3, r3, lr
34183868:	430b      	orrs	r3, r1
3418386a:	f84c 3006 	str.w	r3, [ip, r6]
3418386e:	0553      	lsls	r3, r2, #21
34183870:	d520      	bpl.n	341838b4 <HAL_RCCEx_PeriphCLKConfig+0xb80>
34183872:	f8d4 3158 	ldr.w	r3, [r4, #344]	@ 0x158
34183876:	499a      	ldr	r1, [pc, #616]	@ (34183ae0 <HAL_RCCEx_PeriphCLKConfig+0xdac>)
34183878:	428b      	cmp	r3, r1
3418387a:	f000 86b1 	beq.w	341845e0 <HAL_RCCEx_PeriphCLKConfig+0x18ac>
3418387e:	4999      	ldr	r1, [pc, #612]	@ (34183ae4 <HAL_RCCEx_PeriphCLKConfig+0xdb0>)
34183880:	428b      	cmp	r3, r1
34183882:	f000 8768 	beq.w	34184756 <HAL_RCCEx_PeriphCLKConfig+0x1a22>
34183886:	4998      	ldr	r1, [pc, #608]	@ (34183ae8 <HAL_RCCEx_PeriphCLKConfig+0xdb4>)
34183888:	428b      	cmp	r3, r1
3418388a:	f000 8313 	beq.w	34183eb4 <HAL_RCCEx_PeriphCLKConfig+0x1180>
3418388e:	4e8d      	ldr	r6, [pc, #564]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183890:	fa5f fc83 	uxtb.w	ip, r3
34183894:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183898:	f85c 1006 	ldr.w	r1, [ip, r6]
3418389c:	0e1d      	lsrs	r5, r3, #24
3418389e:	fa05 f50e 	lsl.w	r5, r5, lr
341838a2:	f3c3 4307 	ubfx	r3, r3, #16, #8
341838a6:	ea21 0105 	bic.w	r1, r1, r5
341838aa:	fa03 f30e 	lsl.w	r3, r3, lr
341838ae:	430b      	orrs	r3, r1
341838b0:	f84c 3006 	str.w	r3, [ip, r6]
341838b4:	0517      	lsls	r7, r2, #20
341838b6:	d520      	bpl.n	341838fa <HAL_RCCEx_PeriphCLKConfig+0xbc6>
341838b8:	f8d4 315c 	ldr.w	r3, [r4, #348]	@ 0x15c
341838bc:	498b      	ldr	r1, [pc, #556]	@ (34183aec <HAL_RCCEx_PeriphCLKConfig+0xdb8>)
341838be:	428b      	cmp	r3, r1
341838c0:	f000 85b9 	beq.w	34184436 <HAL_RCCEx_PeriphCLKConfig+0x1702>
341838c4:	498a      	ldr	r1, [pc, #552]	@ (34183af0 <HAL_RCCEx_PeriphCLKConfig+0xdbc>)
341838c6:	428b      	cmp	r3, r1
341838c8:	f001 817d 	beq.w	34184bc6 <HAL_RCCEx_PeriphCLKConfig+0x1e92>
341838cc:	4989      	ldr	r1, [pc, #548]	@ (34183af4 <HAL_RCCEx_PeriphCLKConfig+0xdc0>)
341838ce:	428b      	cmp	r3, r1
341838d0:	f000 8304 	beq.w	34183edc <HAL_RCCEx_PeriphCLKConfig+0x11a8>
341838d4:	4e7b      	ldr	r6, [pc, #492]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341838d6:	fa5f fc83 	uxtb.w	ip, r3
341838da:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341838de:	f85c 1006 	ldr.w	r1, [ip, r6]
341838e2:	0e1d      	lsrs	r5, r3, #24
341838e4:	fa05 f50e 	lsl.w	r5, r5, lr
341838e8:	f3c3 4307 	ubfx	r3, r3, #16, #8
341838ec:	ea21 0105 	bic.w	r1, r1, r5
341838f0:	fa03 f30e 	lsl.w	r3, r3, lr
341838f4:	430b      	orrs	r3, r1
341838f6:	f84c 3006 	str.w	r3, [ip, r6]
341838fa:	04d6      	lsls	r6, r2, #19
341838fc:	d520      	bpl.n	34183940 <HAL_RCCEx_PeriphCLKConfig+0xc0c>
341838fe:	f8d4 3160 	ldr.w	r3, [r4, #352]	@ 0x160
34183902:	497d      	ldr	r1, [pc, #500]	@ (34183af8 <HAL_RCCEx_PeriphCLKConfig+0xdc4>)
34183904:	428b      	cmp	r3, r1
34183906:	f000 86be 	beq.w	34184686 <HAL_RCCEx_PeriphCLKConfig+0x1952>
3418390a:	497c      	ldr	r1, [pc, #496]	@ (34183afc <HAL_RCCEx_PeriphCLKConfig+0xdc8>)
3418390c:	428b      	cmp	r3, r1
3418390e:	f000 8737 	beq.w	34184780 <HAL_RCCEx_PeriphCLKConfig+0x1a4c>
34183912:	497b      	ldr	r1, [pc, #492]	@ (34183b00 <HAL_RCCEx_PeriphCLKConfig+0xdcc>)
34183914:	428b      	cmp	r3, r1
34183916:	f000 82c8 	beq.w	34183eaa <HAL_RCCEx_PeriphCLKConfig+0x1176>
3418391a:	4e6a      	ldr	r6, [pc, #424]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
3418391c:	fa5f fc83 	uxtb.w	ip, r3
34183920:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183924:	f85c 1006 	ldr.w	r1, [ip, r6]
34183928:	0e1d      	lsrs	r5, r3, #24
3418392a:	fa05 f50e 	lsl.w	r5, r5, lr
3418392e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183932:	ea21 0105 	bic.w	r1, r1, r5
34183936:	fa03 f30e 	lsl.w	r3, r3, lr
3418393a:	430b      	orrs	r3, r1
3418393c:	f84c 3006 	str.w	r3, [ip, r6]
34183940:	0495      	lsls	r5, r2, #18
34183942:	d520      	bpl.n	34183986 <HAL_RCCEx_PeriphCLKConfig+0xc52>
34183944:	f8d4 3164 	ldr.w	r3, [r4, #356]	@ 0x164
34183948:	496e      	ldr	r1, [pc, #440]	@ (34183b04 <HAL_RCCEx_PeriphCLKConfig+0xdd0>)
3418394a:	428b      	cmp	r3, r1
3418394c:	f000 82fa 	beq.w	34183f44 <HAL_RCCEx_PeriphCLKConfig+0x1210>
34183950:	496d      	ldr	r1, [pc, #436]	@ (34183b08 <HAL_RCCEx_PeriphCLKConfig+0xdd4>)
34183952:	428b      	cmp	r3, r1
34183954:	f001 814c 	beq.w	34184bf0 <HAL_RCCEx_PeriphCLKConfig+0x1ebc>
34183958:	496c      	ldr	r1, [pc, #432]	@ (34183b0c <HAL_RCCEx_PeriphCLKConfig+0xdd8>)
3418395a:	428b      	cmp	r3, r1
3418395c:	f000 82b9 	beq.w	34183ed2 <HAL_RCCEx_PeriphCLKConfig+0x119e>
34183960:	4e58      	ldr	r6, [pc, #352]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183962:	fa5f fc83 	uxtb.w	ip, r3
34183966:	f3c3 2e04 	ubfx	lr, r3, #8, #5
3418396a:	f85c 1006 	ldr.w	r1, [ip, r6]
3418396e:	0e1d      	lsrs	r5, r3, #24
34183970:	fa05 f50e 	lsl.w	r5, r5, lr
34183974:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183978:	ea21 0105 	bic.w	r1, r1, r5
3418397c:	fa03 f30e 	lsl.w	r3, r3, lr
34183980:	430b      	orrs	r3, r1
34183982:	f84c 3006 	str.w	r3, [ip, r6]
34183986:	0450      	lsls	r0, r2, #17
34183988:	d520      	bpl.n	341839cc <HAL_RCCEx_PeriphCLKConfig+0xc98>
3418398a:	f8d4 3168 	ldr.w	r3, [r4, #360]	@ 0x168
3418398e:	4960      	ldr	r1, [pc, #384]	@ (34183b10 <HAL_RCCEx_PeriphCLKConfig+0xddc>)
34183990:	428b      	cmp	r3, r1
34183992:	f000 8610 	beq.w	341845b6 <HAL_RCCEx_PeriphCLKConfig+0x1882>
34183996:	495f      	ldr	r1, [pc, #380]	@ (34183b14 <HAL_RCCEx_PeriphCLKConfig+0xde0>)
34183998:	428b      	cmp	r3, r1
3418399a:	f000 87da 	beq.w	34184952 <HAL_RCCEx_PeriphCLKConfig+0x1c1e>
3418399e:	495e      	ldr	r1, [pc, #376]	@ (34183b18 <HAL_RCCEx_PeriphCLKConfig+0xde4>)
341839a0:	428b      	cmp	r3, r1
341839a2:	f000 828c 	beq.w	34183ebe <HAL_RCCEx_PeriphCLKConfig+0x118a>
341839a6:	4e47      	ldr	r6, [pc, #284]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341839a8:	fa5f fc83 	uxtb.w	ip, r3
341839ac:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341839b0:	f85c 1006 	ldr.w	r1, [ip, r6]
341839b4:	0e1d      	lsrs	r5, r3, #24
341839b6:	fa05 f50e 	lsl.w	r5, r5, lr
341839ba:	f3c3 4307 	ubfx	r3, r3, #16, #8
341839be:	ea21 0105 	bic.w	r1, r1, r5
341839c2:	fa03 f30e 	lsl.w	r3, r3, lr
341839c6:	430b      	orrs	r3, r1
341839c8:	f84c 3006 	str.w	r3, [ip, r6]
341839cc:	0411      	lsls	r1, r2, #16
341839ce:	d520      	bpl.n	34183a12 <HAL_RCCEx_PeriphCLKConfig+0xcde>
341839d0:	f8d4 316c 	ldr.w	r3, [r4, #364]	@ 0x16c
341839d4:	4951      	ldr	r1, [pc, #324]	@ (34183b1c <HAL_RCCEx_PeriphCLKConfig+0xde8>)
341839d6:	428b      	cmp	r3, r1
341839d8:	f000 8518 	beq.w	3418440c <HAL_RCCEx_PeriphCLKConfig+0x16d8>
341839dc:	4950      	ldr	r1, [pc, #320]	@ (34183b20 <HAL_RCCEx_PeriphCLKConfig+0xdec>)
341839de:	428b      	cmp	r3, r1
341839e0:	f000 8736 	beq.w	34184850 <HAL_RCCEx_PeriphCLKConfig+0x1b1c>
341839e4:	494f      	ldr	r1, [pc, #316]	@ (34183b24 <HAL_RCCEx_PeriphCLKConfig+0xdf0>)
341839e6:	428b      	cmp	r3, r1
341839e8:	f000 827d 	beq.w	34183ee6 <HAL_RCCEx_PeriphCLKConfig+0x11b2>
341839ec:	4e35      	ldr	r6, [pc, #212]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
341839ee:	fa5f fc83 	uxtb.w	ip, r3
341839f2:	f3c3 2e04 	ubfx	lr, r3, #8, #5
341839f6:	f85c 1006 	ldr.w	r1, [ip, r6]
341839fa:	0e1d      	lsrs	r5, r3, #24
341839fc:	fa05 f50e 	lsl.w	r5, r5, lr
34183a00:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a04:	ea21 0105 	bic.w	r1, r1, r5
34183a08:	fa03 f30e 	lsl.w	r3, r3, lr
34183a0c:	430b      	orrs	r3, r1
34183a0e:	f84c 3006 	str.w	r3, [ip, r6]
34183a12:	03d3      	lsls	r3, r2, #15
34183a14:	d520      	bpl.n	34183a58 <HAL_RCCEx_PeriphCLKConfig+0xd24>
34183a16:	f8d4 3170 	ldr.w	r3, [r4, #368]	@ 0x170
34183a1a:	4943      	ldr	r1, [pc, #268]	@ (34183b28 <HAL_RCCEx_PeriphCLKConfig+0xdf4>)
34183a1c:	428b      	cmp	r3, r1
34183a1e:	f000 834b 	beq.w	341840b8 <HAL_RCCEx_PeriphCLKConfig+0x1384>
34183a22:	4942      	ldr	r1, [pc, #264]	@ (34183b2c <HAL_RCCEx_PeriphCLKConfig+0xdf8>)
34183a24:	428b      	cmp	r3, r1
34183a26:	f000 8728 	beq.w	3418487a <HAL_RCCEx_PeriphCLKConfig+0x1b46>
34183a2a:	4941      	ldr	r1, [pc, #260]	@ (34183b30 <HAL_RCCEx_PeriphCLKConfig+0xdfc>)
34183a2c:	428b      	cmp	r3, r1
34183a2e:	f000 825f 	beq.w	34183ef0 <HAL_RCCEx_PeriphCLKConfig+0x11bc>
34183a32:	4e24      	ldr	r6, [pc, #144]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183a34:	fa5f fc83 	uxtb.w	ip, r3
34183a38:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183a3c:	f85c 1006 	ldr.w	r1, [ip, r6]
34183a40:	0e1d      	lsrs	r5, r3, #24
34183a42:	fa05 f50e 	lsl.w	r5, r5, lr
34183a46:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a4a:	ea21 0105 	bic.w	r1, r1, r5
34183a4e:	fa03 f30e 	lsl.w	r3, r3, lr
34183a52:	430b      	orrs	r3, r1
34183a54:	f84c 3006 	str.w	r3, [ip, r6]
34183a58:	0397      	lsls	r7, r2, #14
34183a5a:	d520      	bpl.n	34183a9e <HAL_RCCEx_PeriphCLKConfig+0xd6a>
34183a5c:	f8d4 3174 	ldr.w	r3, [r4, #372]	@ 0x174
34183a60:	4934      	ldr	r1, [pc, #208]	@ (34183b34 <HAL_RCCEx_PeriphCLKConfig+0xe00>)
34183a62:	428b      	cmp	r3, r1
34183a64:	f000 84fc 	beq.w	34184460 <HAL_RCCEx_PeriphCLKConfig+0x172c>
34183a68:	4933      	ldr	r1, [pc, #204]	@ (34183b38 <HAL_RCCEx_PeriphCLKConfig+0xe04>)
34183a6a:	428b      	cmp	r3, r1
34183a6c:	f000 87c5 	beq.w	341849fa <HAL_RCCEx_PeriphCLKConfig+0x1cc6>
34183a70:	4932      	ldr	r1, [pc, #200]	@ (34183b3c <HAL_RCCEx_PeriphCLKConfig+0xe08>)
34183a72:	428b      	cmp	r3, r1
34183a74:	f000 8241 	beq.w	34183efa <HAL_RCCEx_PeriphCLKConfig+0x11c6>
34183a78:	4e12      	ldr	r6, [pc, #72]	@ (34183ac4 <HAL_RCCEx_PeriphCLKConfig+0xd90>)
34183a7a:	fa5f fc83 	uxtb.w	ip, r3
34183a7e:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183a82:	f85c 1006 	ldr.w	r1, [ip, r6]
34183a86:	0e1d      	lsrs	r5, r3, #24
34183a88:	fa05 f50e 	lsl.w	r5, r5, lr
34183a8c:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183a90:	ea21 0105 	bic.w	r1, r1, r5
34183a94:	fa03 f30e 	lsl.w	r3, r3, lr
34183a98:	430b      	orrs	r3, r1
34183a9a:	f84c 3006 	str.w	r3, [ip, r6]
34183a9e:	0356      	lsls	r6, r2, #13
34183aa0:	d575      	bpl.n	34183b8e <HAL_RCCEx_PeriphCLKConfig+0xe5a>
34183aa2:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34183aa6:	4926      	ldr	r1, [pc, #152]	@ (34183b40 <HAL_RCCEx_PeriphCLKConfig+0xe0c>)
34183aa8:	428b      	cmp	r3, r1
34183aaa:	f000 84ee 	beq.w	3418448a <HAL_RCCEx_PeriphCLKConfig+0x1756>
34183aae:	4925      	ldr	r1, [pc, #148]	@ (34183b44 <HAL_RCCEx_PeriphCLKConfig+0xe10>)
34183ab0:	428b      	cmp	r3, r1
34183ab2:	d14d      	bne.n	34183b50 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
34183ab4:	e048      	b.n	34183b48 <HAL_RCCEx_PeriphCLKConfig+0xe14>
34183ab6:	bf00      	nop
34183ab8:	07021820 	.word	0x07021820
34183abc:	07031820 	.word	0x07031820
34183ac0:	07011820 	.word	0x07011820
34183ac4:	56028144 	.word	0x56028144
34183ac8:	07020030 	.word	0x07020030
34183acc:	07030030 	.word	0x07030030
34183ad0:	07010030 	.word	0x07010030
34183ad4:	07020430 	.word	0x07020430
34183ad8:	07030430 	.word	0x07030430
34183adc:	07010430 	.word	0x07010430
34183ae0:	07020830 	.word	0x07020830
34183ae4:	07030830 	.word	0x07030830
34183ae8:	07010830 	.word	0x07010830
34183aec:	07020c30 	.word	0x07020c30
34183af0:	07030c30 	.word	0x07030c30
34183af4:	07010c30 	.word	0x07010c30
34183af8:	07021030 	.word	0x07021030
34183afc:	07031030 	.word	0x07031030
34183b00:	07011030 	.word	0x07011030
34183b04:	07021430 	.word	0x07021430
34183b08:	07031430 	.word	0x07031430
34183b0c:	07011430 	.word	0x07011430
34183b10:	07021830 	.word	0x07021830
34183b14:	07031830 	.word	0x07031830
34183b18:	07011830 	.word	0x07011830
34183b1c:	07021c30 	.word	0x07021c30
34183b20:	07031c30 	.word	0x07031c30
34183b24:	07011c30 	.word	0x07011c30
34183b28:	07020034 	.word	0x07020034
34183b2c:	07030034 	.word	0x07030034
34183b30:	07010034 	.word	0x07010034
34183b34:	07020434 	.word	0x07020434
34183b38:	07030434 	.word	0x07030434
34183b3c:	07010434 	.word	0x07010434
34183b40:	03020c14 	.word	0x03020c14
34183b44:	03010c14 	.word	0x03010c14
34183b48:	2540      	movs	r5, #64	@ 0x40
34183b4a:	49d0      	ldr	r1, [pc, #832]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b4c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183b50:	4ecf      	ldr	r6, [pc, #828]	@ (34183e90 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183b52:	fa5f fc83 	uxtb.w	ip, r3
34183b56:	f85c 1006 	ldr.w	r1, [ip, r6]
34183b5a:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183b5e:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183b62:	fa05 f50e 	lsl.w	r5, r5, lr
34183b66:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183b6a:	ea21 0105 	bic.w	r1, r1, r5
34183b6e:	fa03 f30e 	lsl.w	r3, r3, lr
34183b72:	430b      	orrs	r3, r1
34183b74:	f84c 3006 	str.w	r3, [ip, r6]
34183b78:	f8d4 3178 	ldr.w	r3, [r4, #376]	@ 0x178
34183b7c:	49c3      	ldr	r1, [pc, #780]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183b7e:	2b00      	cmp	r3, #0
34183b80:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183b82:	bfb4      	ite	lt
34183b84:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183b88:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183b8c:	654b      	str	r3, [r1, #84]	@ 0x54
34183b8e:	02d5      	lsls	r5, r2, #11
34183b90:	d52b      	bpl.n	34183bea <HAL_RCCEx_PeriphCLKConfig+0xeb6>
34183b92:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183b96:	49bf      	ldr	r1, [pc, #764]	@ (34183e94 <HAL_RCCEx_PeriphCLKConfig+0x1160>)
34183b98:	428b      	cmp	r3, r1
34183b9a:	f000 848b 	beq.w	341844b4 <HAL_RCCEx_PeriphCLKConfig+0x1780>
34183b9e:	49be      	ldr	r1, [pc, #760]	@ (34183e98 <HAL_RCCEx_PeriphCLKConfig+0x1164>)
34183ba0:	428b      	cmp	r3, r1
34183ba2:	d103      	bne.n	34183bac <HAL_RCCEx_PeriphCLKConfig+0xe78>
34183ba4:	2540      	movs	r5, #64	@ 0x40
34183ba6:	49b9      	ldr	r1, [pc, #740]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ba8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183bac:	4eb8      	ldr	r6, [pc, #736]	@ (34183e90 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183bae:	fa5f fc83 	uxtb.w	ip, r3
34183bb2:	f85c 1006 	ldr.w	r1, [ip, r6]
34183bb6:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183bba:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183bbe:	fa05 f50e 	lsl.w	r5, r5, lr
34183bc2:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183bc6:	ea21 0105 	bic.w	r1, r1, r5
34183bca:	fa03 f30e 	lsl.w	r3, r3, lr
34183bce:	430b      	orrs	r3, r1
34183bd0:	f84c 3006 	str.w	r3, [ip, r6]
34183bd4:	f8d4 3180 	ldr.w	r3, [r4, #384]	@ 0x180
34183bd8:	49ac      	ldr	r1, [pc, #688]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183bda:	2b00      	cmp	r3, #0
34183bdc:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183bde:	bfb4      	ite	lt
34183be0:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183be4:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183be8:	654b      	str	r3, [r1, #84]	@ 0x54
34183bea:	0310      	lsls	r0, r2, #12
34183bec:	d520      	bpl.n	34183c30 <HAL_RCCEx_PeriphCLKConfig+0xefc>
34183bee:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183bf2:	4ea7      	ldr	r6, [pc, #668]	@ (34183e90 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183bf4:	fa5f fc83 	uxtb.w	ip, r3
34183bf8:	f85c 1006 	ldr.w	r1, [ip, r6]
34183bfc:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183c00:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183c04:	fa05 f50e 	lsl.w	r5, r5, lr
34183c08:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183c0c:	ea21 0105 	bic.w	r1, r1, r5
34183c10:	fa03 f30e 	lsl.w	r3, r3, lr
34183c14:	430b      	orrs	r3, r1
34183c16:	f84c 3006 	str.w	r3, [ip, r6]
34183c1a:	f8d4 317c 	ldr.w	r3, [r4, #380]	@ 0x17c
34183c1e:	499b      	ldr	r1, [pc, #620]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c20:	2b00      	cmp	r3, #0
34183c22:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183c24:	bfb4      	ite	lt
34183c26:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183c2a:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183c2e:	654b      	str	r3, [r1, #84]	@ 0x54
34183c30:	0291      	lsls	r1, r2, #10
34183c32:	d520      	bpl.n	34183c76 <HAL_RCCEx_PeriphCLKConfig+0xf42>
34183c34:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183c38:	4e95      	ldr	r6, [pc, #596]	@ (34183e90 <HAL_RCCEx_PeriphCLKConfig+0x115c>)
34183c3a:	fa5f fc83 	uxtb.w	ip, r3
34183c3e:	f85c 1006 	ldr.w	r1, [ip, r6]
34183c42:	f3c3 2e04 	ubfx	lr, r3, #8, #5
34183c46:	f3c3 6506 	ubfx	r5, r3, #24, #7
34183c4a:	fa05 f50e 	lsl.w	r5, r5, lr
34183c4e:	f3c3 4307 	ubfx	r3, r3, #16, #8
34183c52:	ea21 0105 	bic.w	r1, r1, r5
34183c56:	fa03 f30e 	lsl.w	r3, r3, lr
34183c5a:	430b      	orrs	r3, r1
34183c5c:	f84c 3006 	str.w	r3, [ip, r6]
34183c60:	f8d4 3184 	ldr.w	r3, [r4, #388]	@ 0x184
34183c64:	4989      	ldr	r1, [pc, #548]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c66:	2b00      	cmp	r3, #0
34183c68:	6d4b      	ldr	r3, [r1, #84]	@ 0x54
34183c6a:	bfb4      	ite	lt
34183c6c:	f043 0340 	orrlt.w	r3, r3, #64	@ 0x40
34183c70:	f023 0340 	bicge.w	r3, r3, #64	@ 0x40
34183c74:	654b      	str	r3, [r1, #84]	@ 0x54
34183c76:	0613      	lsls	r3, r2, #24
34183c78:	d508      	bpl.n	34183c8c <HAL_RCCEx_PeriphCLKConfig+0xf58>
34183c7a:	4a84      	ldr	r2, [pc, #528]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183c7c:	f8d4 118c 	ldr.w	r1, [r4, #396]	@ 0x18c
34183c80:	6a53      	ldr	r3, [r2, #36]	@ 0x24
34183c82:	f023 7340 	bic.w	r3, r3, #50331648	@ 0x3000000
34183c86:	ea43 6301 	orr.w	r3, r3, r1, lsl #24
34183c8a:	6253      	str	r3, [r2, #36]	@ 0x24
34183c8c:	4640      	mov	r0, r8
34183c8e:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
34183c92:	f400 7540 	and.w	r5, r0, #768	@ 0x300
34183c96:	428d      	cmp	r5, r1
34183c98:	f43f a85e 	beq.w	34182d58 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183c9c:	497f      	ldr	r1, [pc, #508]	@ (34183e9c <HAL_RCCEx_PeriphCLKConfig+0x1168>)
34183c9e:	6acd      	ldr	r5, [r1, #44]	@ 0x2c
34183ca0:	f045 0501 	orr.w	r5, r5, #1
34183ca4:	62cd      	str	r5, [r1, #44]	@ 0x2c
34183ca6:	6ac9      	ldr	r1, [r1, #44]	@ 0x2c
34183ca8:	07cd      	lsls	r5, r1, #31
34183caa:	f53f a855 	bmi.w	34182d58 <HAL_RCCEx_PeriphCLKConfig+0x24>
34183cae:	f04f 0801 	mov.w	r8, #1
34183cb2:	f7ff b865 	b.w	34182d80 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34183cb6:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34183cba:	4d74      	ldr	r5, [pc, #464]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183cbc:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34183cbe:	f8d5 10e8 	ldr.w	r1, [r5, #232]	@ 0xe8
34183cc2:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34183cc4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183cc8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183ccc:	3f01      	subs	r7, #1
34183cce:	4301      	orrs	r1, r0
34183cd0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183cd4:	f8c5 10e8 	str.w	r1, [r5, #232]	@ 0xe8
34183cd8:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183cdc:	f7ff b873 	b.w	34182dc6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183ce0:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183ce4:	4d69      	ldr	r5, [pc, #420]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183ce6:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183ce8:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34183cec:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183cee:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183cf2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183cf6:	3f01      	subs	r7, #1
34183cf8:	4301      	orrs	r1, r0
34183cfa:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183cfe:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
34183d02:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183d06:	f7ff b85e 	b.w	34182dc6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183d0a:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34183d0e:	4d5f      	ldr	r5, [pc, #380]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d10:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
34183d14:	f8d5 1110 	ldr.w	r1, [r5, #272]	@ 0x110
34183d18:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34183d1c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183d20:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183d24:	3f01      	subs	r7, #1
34183d26:	4301      	orrs	r1, r0
34183d28:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183d2c:	f8c5 1110 	str.w	r1, [r5, #272]	@ 0x110
34183d30:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183d34:	f7ff b847 	b.w	34182dc6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183d38:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
34183d3c:	4d53      	ldr	r5, [pc, #332]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d3e:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34183d42:	f8d5 110c 	ldr.w	r1, [r5, #268]	@ 0x10c
34183d46:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
34183d4a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183d4e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183d52:	3f01      	subs	r7, #1
34183d54:	4301      	orrs	r1, r0
34183d56:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34183d5a:	f8c5 110c 	str.w	r1, [r5, #268]	@ 0x10c
34183d5e:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
34183d62:	f7ff b830 	b.w	34182dc6 <HAL_RCCEx_PeriphCLKConfig+0x92>
34183d66:	2640      	movs	r6, #64	@ 0x40
34183d68:	4d48      	ldr	r5, [pc, #288]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d6a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d6e:	f7ff b9eb 	b.w	34183148 <HAL_RCCEx_PeriphCLKConfig+0x414>
34183d72:	2640      	movs	r6, #64	@ 0x40
34183d74:	4d45      	ldr	r5, [pc, #276]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d76:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d7a:	f7ff ba69 	b.w	34183250 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34183d7e:	2640      	movs	r6, #64	@ 0x40
34183d80:	4d42      	ldr	r5, [pc, #264]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d82:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d86:	f7ff ba21 	b.w	341831cc <HAL_RCCEx_PeriphCLKConfig+0x498>
34183d8a:	2640      	movs	r6, #64	@ 0x40
34183d8c:	4d3f      	ldr	r5, [pc, #252]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d8e:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d92:	f7ff b9fa 	b.w	3418318a <HAL_RCCEx_PeriphCLKConfig+0x456>
34183d96:	2640      	movs	r6, #64	@ 0x40
34183d98:	4d3c      	ldr	r5, [pc, #240]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183d9a:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183d9e:	f7ff b8a2 	b.w	34182ee6 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34183da2:	2640      	movs	r6, #64	@ 0x40
34183da4:	4d39      	ldr	r5, [pc, #228]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183da6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183daa:	f7ff b866 	b.w	34182e7a <HAL_RCCEx_PeriphCLKConfig+0x146>
34183dae:	2640      	movs	r6, #64	@ 0x40
34183db0:	4936      	ldr	r1, [pc, #216]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183db2:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183db6:	f7ff b8d5 	b.w	34182f64 <HAL_RCCEx_PeriphCLKConfig+0x230>
34183dba:	2640      	movs	r6, #64	@ 0x40
34183dbc:	4d33      	ldr	r5, [pc, #204]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dbe:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183dc2:	f7ff ba66 	b.w	34183292 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34183dc6:	2640      	movs	r6, #64	@ 0x40
34183dc8:	4d30      	ldr	r5, [pc, #192]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dca:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183dce:	f7ff b812 	b.w	34182df6 <HAL_RCCEx_PeriphCLKConfig+0xc2>
34183dd2:	2640      	movs	r6, #64	@ 0x40
34183dd4:	4d2d      	ldr	r5, [pc, #180]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dd6:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183dda:	f7ff b82d 	b.w	34182e38 <HAL_RCCEx_PeriphCLKConfig+0x104>
34183dde:	2640      	movs	r6, #64	@ 0x40
34183de0:	4d2a      	ldr	r5, [pc, #168]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183de2:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183de6:	f7ff b89f 	b.w	34182f28 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34183dea:	2640      	movs	r6, #64	@ 0x40
34183dec:	4d27      	ldr	r5, [pc, #156]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dee:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183df2:	f7ff ba0c 	b.w	3418320e <HAL_RCCEx_PeriphCLKConfig+0x4da>
34183df6:	2640      	movs	r6, #64	@ 0x40
34183df8:	4924      	ldr	r1, [pc, #144]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183dfa:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183dfe:	f7ff b85a 	b.w	34182eb6 <HAL_RCCEx_PeriphCLKConfig+0x182>
34183e02:	2640      	movs	r6, #64	@ 0x40
34183e04:	4921      	ldr	r1, [pc, #132]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e06:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e0a:	f7ff b8c8 	b.w	34182f9e <HAL_RCCEx_PeriphCLKConfig+0x26a>
34183e0e:	2540      	movs	r5, #64	@ 0x40
34183e10:	491e      	ldr	r1, [pc, #120]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e12:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e16:	f7ff bbb9 	b.w	3418358c <HAL_RCCEx_PeriphCLKConfig+0x858>
34183e1a:	2540      	movs	r5, #64	@ 0x40
34183e1c:	491b      	ldr	r1, [pc, #108]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e1e:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e22:	e431      	b.n	34183688 <HAL_RCCEx_PeriphCLKConfig+0x954>
34183e24:	2540      	movs	r5, #64	@ 0x40
34183e26:	4919      	ldr	r1, [pc, #100]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e28:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e2c:	f7ff bbe6 	b.w	341835fc <HAL_RCCEx_PeriphCLKConfig+0x8c8>
34183e30:	2540      	movs	r5, #64	@ 0x40
34183e32:	4916      	ldr	r1, [pc, #88]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e34:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e38:	e46c      	b.n	34183714 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34183e3a:	2540      	movs	r5, #64	@ 0x40
34183e3c:	4b13      	ldr	r3, [pc, #76]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e3e:	f8c3 5a48 	str.w	r5, [r3, #2632]	@ 0xa48
34183e42:	f7ff bbc3 	b.w	341835cc <HAL_RCCEx_PeriphCLKConfig+0x898>
34183e46:	2640      	movs	r6, #64	@ 0x40
34183e48:	4910      	ldr	r1, [pc, #64]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e4a:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e4e:	f7ff bb4c 	b.w	341834ea <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34183e52:	2540      	movs	r5, #64	@ 0x40
34183e54:	490d      	ldr	r1, [pc, #52]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e56:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e5a:	e438      	b.n	341836ce <HAL_RCCEx_PeriphCLKConfig+0x99a>
34183e5c:	2640      	movs	r6, #64	@ 0x40
34183e5e:	490b      	ldr	r1, [pc, #44]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e60:	f8c1 6a48 	str.w	r6, [r1, #2632]	@ 0xa48
34183e64:	f7ff bb12 	b.w	3418348c <HAL_RCCEx_PeriphCLKConfig+0x758>
34183e68:	2540      	movs	r5, #64	@ 0x40
34183e6a:	4908      	ldr	r1, [pc, #32]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e6c:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e70:	f7ff bbe7 	b.w	34183642 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34183e74:	2640      	movs	r6, #64	@ 0x40
34183e76:	4d05      	ldr	r5, [pc, #20]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e78:	f8c5 6a48 	str.w	r6, [r5, #2632]	@ 0xa48
34183e7c:	f7ff bb62 	b.w	34183544 <HAL_RCCEx_PeriphCLKConfig+0x810>
34183e80:	2540      	movs	r5, #64	@ 0x40
34183e82:	4902      	ldr	r1, [pc, #8]	@ (34183e8c <HAL_RCCEx_PeriphCLKConfig+0x1158>)
34183e84:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183e88:	e498      	b.n	341837bc <HAL_RCCEx_PeriphCLKConfig+0xa88>
34183e8a:	bf00      	nop
34183e8c:	56028000 	.word	0x56028000
34183e90:	56028144 	.word	0x56028144
34183e94:	03021414 	.word	0x03021414
34183e98:	03011414 	.word	0x03011414
34183e9c:	56024800 	.word	0x56024800
34183ea0:	2540      	movs	r5, #64	@ 0x40
34183ea2:	49cf      	ldr	r1, [pc, #828]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ea4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ea8:	e4ab      	b.n	34183802 <HAL_RCCEx_PeriphCLKConfig+0xace>
34183eaa:	2540      	movs	r5, #64	@ 0x40
34183eac:	49cc      	ldr	r1, [pc, #816]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183eae:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183eb2:	e532      	b.n	3418391a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
34183eb4:	2540      	movs	r5, #64	@ 0x40
34183eb6:	49ca      	ldr	r1, [pc, #808]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183eb8:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ebc:	e4e7      	b.n	3418388e <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34183ebe:	2540      	movs	r5, #64	@ 0x40
34183ec0:	49c7      	ldr	r1, [pc, #796]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ec2:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ec6:	e56e      	b.n	341839a6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
34183ec8:	2540      	movs	r5, #64	@ 0x40
34183eca:	49c5      	ldr	r1, [pc, #788]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ecc:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ed0:	e4ba      	b.n	34183848 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183ed2:	2540      	movs	r5, #64	@ 0x40
34183ed4:	49c2      	ldr	r1, [pc, #776]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ed6:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183eda:	e541      	b.n	34183960 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183edc:	2540      	movs	r5, #64	@ 0x40
34183ede:	49c0      	ldr	r1, [pc, #768]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ee0:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ee4:	e4f6      	b.n	341838d4 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34183ee6:	2540      	movs	r5, #64	@ 0x40
34183ee8:	49bd      	ldr	r1, [pc, #756]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183eea:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183eee:	e57d      	b.n	341839ec <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34183ef0:	2540      	movs	r5, #64	@ 0x40
34183ef2:	49bb      	ldr	r1, [pc, #748]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183ef4:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183ef8:	e59b      	b.n	34183a32 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
34183efa:	2540      	movs	r5, #64	@ 0x40
34183efc:	49b8      	ldr	r1, [pc, #736]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183efe:	f8c1 5a48 	str.w	r5, [r1, #2632]	@ 0xa48
34183f02:	e5b9      	b.n	34183a78 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34183f04:	4db6      	ldr	r5, [pc, #728]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f06:	f420 7040 	bic.w	r0, r0, #768	@ 0x300
34183f0a:	f8d5 115c 	ldr.w	r1, [r5, #348]	@ 0x15c
34183f0e:	f421 317c 	bic.w	r1, r1, #258048	@ 0x3f000
34183f12:	4308      	orrs	r0, r1
34183f14:	f8c5 015c 	str.w	r0, [r5, #348]	@ 0x15c
34183f18:	f7fe bf28 	b.w	34182d6c <HAL_RCCEx_PeriphCLKConfig+0x38>
34183f1c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183f20:	4daf      	ldr	r5, [pc, #700]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f22:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183f24:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183f28:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183f2a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183f2e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183f32:	3e01      	subs	r6, #1
34183f34:	4301      	orrs	r1, r0
34183f36:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183f3a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183f3e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183f42:	e481      	b.n	34183848 <HAL_RCCEx_PeriphCLKConfig+0xb14>
34183f44:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183f48:	4da5      	ldr	r5, [pc, #660]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f4a:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183f4c:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183f50:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183f52:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183f56:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183f5a:	3e01      	subs	r6, #1
34183f5c:	4301      	orrs	r1, r0
34183f5e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183f62:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34183f66:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183f6a:	e4f9      	b.n	34183960 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34183f6c:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34183f70:	4e9b      	ldr	r6, [pc, #620]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f72:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34183f74:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34183f78:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34183f7a:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34183f7e:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34183f82:	3f01      	subs	r7, #1
34183f84:	4305      	orrs	r5, r0
34183f86:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34183f8a:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34183f8e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34183f92:	f7ff b9fe 	b.w	34183392 <HAL_RCCEx_PeriphCLKConfig+0x65e>
34183f96:	2740      	movs	r7, #64	@ 0x40
34183f98:	4d91      	ldr	r5, [pc, #580]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183f9a:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
34183f9c:	f8d5 30dc 	ldr.w	r3, [r5, #220]	@ 0xdc
34183fa0:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34183fa2:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34183fa6:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34183faa:	3e01      	subs	r6, #1
34183fac:	4303      	orrs	r3, r0
34183fae:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34183fb2:	f8c5 30dc 	str.w	r3, [r5, #220]	@ 0xdc
34183fb6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183fba:	f7ff bb07 	b.w	341835cc <HAL_RCCEx_PeriphCLKConfig+0x898>
34183fbe:	2780      	movs	r7, #128	@ 0x80
34183fc0:	4d87      	ldr	r5, [pc, #540]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fc2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34183fc4:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34183fc8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34183fca:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183fce:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183fd2:	3e01      	subs	r6, #1
34183fd4:	4301      	orrs	r1, r0
34183fd6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34183fda:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34183fde:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34183fe2:	f7ff bb51 	b.w	34183688 <HAL_RCCEx_PeriphCLKConfig+0x954>
34183fe6:	f44f 7780 	mov.w	r7, #256	@ 0x100
34183fea:	4d7d      	ldr	r5, [pc, #500]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34183fec:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34183fee:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34183ff2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34183ff4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34183ff8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34183ffc:	3e01      	subs	r6, #1
34183ffe:	4301      	orrs	r1, r0
34184000:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184004:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184008:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418400c:	f7ff bb82 	b.w	34183714 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184010:	f04f 0c08 	mov.w	ip, #8
34184014:	4e72      	ldr	r6, [pc, #456]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184016:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184018:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
3418401c:	6a20      	ldr	r0, [r4, #32]
3418401e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184022:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184026:	3f01      	subs	r7, #1
34184028:	4305      	orrs	r5, r0
3418402a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418402e:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184032:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184036:	f7fe bf77 	b.w	34182f28 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
3418403a:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418403e:	4e68      	ldr	r6, [pc, #416]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184040:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184042:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184046:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184048:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418404c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184050:	3f01      	subs	r7, #1
34184052:	4305      	orrs	r5, r0
34184054:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184058:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418405c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184060:	f7ff b917 	b.w	34183292 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184064:	f04f 0c04 	mov.w	ip, #4
34184068:	4e5d      	ldr	r6, [pc, #372]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418406a:	69e7      	ldr	r7, [r4, #28]
3418406c:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184070:	69a0      	ldr	r0, [r4, #24]
34184072:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184076:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418407a:	3f01      	subs	r7, #1
3418407c:	4305      	orrs	r5, r0
3418407e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184082:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184086:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418408a:	f7fe beb4 	b.w	34182df6 <HAL_RCCEx_PeriphCLKConfig+0xc2>
3418408e:	f04f 0c04 	mov.w	ip, #4
34184092:	4e53      	ldr	r6, [pc, #332]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184094:	69e7      	ldr	r7, [r4, #28]
34184096:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
3418409a:	69a0      	ldr	r0, [r4, #24]
3418409c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341840a0:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341840a4:	3f01      	subs	r7, #1
341840a6:	4305      	orrs	r5, r0
341840a8:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341840ac:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
341840b0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341840b4:	f7fe bec0 	b.w	34182e38 <HAL_RCCEx_PeriphCLKConfig+0x104>
341840b8:	f44f 7780 	mov.w	r7, #256	@ 0x100
341840bc:	4d48      	ldr	r5, [pc, #288]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341840be:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341840c0:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341840c4:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341840c6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341840ca:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341840ce:	3e01      	subs	r6, #1
341840d0:	4301      	orrs	r1, r0
341840d2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341840d6:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341840da:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341840de:	e4a8      	b.n	34183a32 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
341840e0:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341840e4:	4e3e      	ldr	r6, [pc, #248]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341840e6:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341840e8:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341840ec:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341840ee:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341840f2:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341840f6:	3f01      	subs	r7, #1
341840f8:	4305      	orrs	r5, r0
341840fa:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341840fe:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184102:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184106:	f7ff b8a3 	b.w	34183250 <HAL_RCCEx_PeriphCLKConfig+0x51c>
3418410a:	f04f 0c08 	mov.w	ip, #8
3418410e:	4e34      	ldr	r6, [pc, #208]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184110:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184112:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184116:	6a20      	ldr	r0, [r4, #32]
34184118:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418411c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184120:	3f01      	subs	r7, #1
34184122:	4305      	orrs	r5, r0
34184124:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184128:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
3418412c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184130:	f7fe bed9 	b.w	34182ee6 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184134:	f04f 0c04 	mov.w	ip, #4
34184138:	4e29      	ldr	r6, [pc, #164]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418413a:	69e7      	ldr	r7, [r4, #28]
3418413c:	f8d6 50cc 	ldr.w	r5, [r6, #204]	@ 0xcc
34184140:	69a0      	ldr	r0, [r4, #24]
34184142:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184146:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418414a:	3f01      	subs	r7, #1
3418414c:	4305      	orrs	r5, r0
3418414e:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184152:	f8c6 50cc 	str.w	r5, [r6, #204]	@ 0xcc
34184156:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418415a:	f7fe be8e 	b.w	34182e7a <HAL_RCCEx_PeriphCLKConfig+0x146>
3418415e:	f44f 6c00 	mov.w	ip, #2048	@ 0x800
34184162:	4e1f      	ldr	r6, [pc, #124]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
34184164:	6e67      	ldr	r7, [r4, #100]	@ 0x64
34184166:	f8d6 10f0 	ldr.w	r1, [r6, #240]	@ 0xf0
3418416a:	6e20      	ldr	r0, [r4, #96]	@ 0x60
3418416c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184170:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184174:	3f01      	subs	r7, #1
34184176:	4301      	orrs	r1, r0
34184178:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418417c:	f8c6 10f0 	str.w	r1, [r6, #240]	@ 0xf0
34184180:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184184:	f7fe bf51 	b.w	3418302a <HAL_RCCEx_PeriphCLKConfig+0x2f6>
34184188:	f44f 3c80 	mov.w	ip, #65536	@ 0x10000
3418418c:	4e14      	ldr	r6, [pc, #80]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
3418418e:	f8d4 708c 	ldr.w	r7, [r4, #140]	@ 0x8c
34184192:	f8d6 1104 	ldr.w	r1, [r6, #260]	@ 0x104
34184196:	f8d4 0088 	ldr.w	r0, [r4, #136]	@ 0x88
3418419a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418419e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841a2:	3f01      	subs	r7, #1
341841a4:	4301      	orrs	r1, r0
341841a6:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341841aa:	f8c6 1104 	str.w	r1, [r6, #260]	@ 0x104
341841ae:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341841b2:	f7fe bf23 	b.w	34182ffc <HAL_RCCEx_PeriphCLKConfig+0x2c8>
341841b6:	f44f 5c80 	mov.w	ip, #4096	@ 0x1000
341841ba:	4d09      	ldr	r5, [pc, #36]	@ (341841e0 <HAL_RCCEx_PeriphCLKConfig+0x14ac>)
341841bc:	6ee7      	ldr	r7, [r4, #108]	@ 0x6c
341841be:	f8d5 10f4 	ldr.w	r1, [r5, #244]	@ 0xf4
341841c2:	6ea0      	ldr	r0, [r4, #104]	@ 0x68
341841c4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341841c8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341841cc:	3f01      	subs	r7, #1
341841ce:	4301      	orrs	r1, r0
341841d0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341841d4:	f8c5 10f4 	str.w	r1, [r5, #244]	@ 0xf4
341841d8:	f8c5 ca40 	str.w	ip, [r5, #2624]	@ 0xa40
341841dc:	f7fe bf82 	b.w	341830e4 <HAL_RCCEx_PeriphCLKConfig+0x3b0>
341841e0:	56028000 	.word	0x56028000
341841e4:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341841e8:	4edc      	ldr	r6, [pc, #880]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341841ea:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341841ec:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341841f0:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341841f2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341841f6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341841fa:	3f01      	subs	r7, #1
341841fc:	4305      	orrs	r5, r0
341841fe:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184202:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184206:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418420a:	f7ff b862 	b.w	341832d2 <HAL_RCCEx_PeriphCLKConfig+0x59e>
3418420e:	f44f 7c00 	mov.w	ip, #512	@ 0x200
34184212:	4ed2      	ldr	r6, [pc, #840]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184214:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184216:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
3418421a:	6d20      	ldr	r0, [r4, #80]	@ 0x50
3418421c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184220:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184224:	3f01      	subs	r7, #1
34184226:	4305      	orrs	r5, r0
34184228:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418422c:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184230:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184234:	f7fe bf88 	b.w	34183148 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184238:	f44f 7c00 	mov.w	ip, #512	@ 0x200
3418423c:	4ec7      	ldr	r6, [pc, #796]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418423e:	6d67      	ldr	r7, [r4, #84]	@ 0x54
34184240:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
34184244:	6d20      	ldr	r0, [r4, #80]	@ 0x50
34184246:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
3418424a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418424e:	3f01      	subs	r7, #1
34184250:	4305      	orrs	r5, r0
34184252:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184256:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
3418425a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418425e:	f7fe bfb5 	b.w	341831cc <HAL_RCCEx_PeriphCLKConfig+0x498>
34184262:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184266:	4ebd      	ldr	r6, [pc, #756]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184268:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418426a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418426e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184270:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184274:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184278:	3f01      	subs	r7, #1
3418427a:	4305      	orrs	r5, r0
3418427c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184280:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184284:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184288:	f7ff b863 	b.w	34183352 <HAL_RCCEx_PeriphCLKConfig+0x61e>
3418428c:	f44f 4c00 	mov.w	ip, #32768	@ 0x8000
34184290:	4eb2      	ldr	r6, [pc, #712]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184292:	f8d4 7084 	ldr.w	r7, [r4, #132]	@ 0x84
34184296:	f8d6 1100 	ldr.w	r1, [r6, #256]	@ 0x100
3418429a:	f8d4 0080 	ldr.w	r0, [r4, #128]	@ 0x80
3418429e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842a2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842a6:	3f01      	subs	r7, #1
341842a8:	4301      	orrs	r1, r0
341842aa:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341842ae:	f8c6 1100 	str.w	r1, [r6, #256]	@ 0x100
341842b2:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341842b6:	f7ff b900 	b.w	341834ba <HAL_RCCEx_PeriphCLKConfig+0x786>
341842ba:	2740      	movs	r7, #64	@ 0x40
341842bc:	4da7      	ldr	r5, [pc, #668]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842be:	6be6      	ldr	r6, [r4, #60]	@ 0x3c
341842c0:	f8d5 10dc 	ldr.w	r1, [r5, #220]	@ 0xdc
341842c4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341842c6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341842ca:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341842ce:	3e01      	subs	r6, #1
341842d0:	4301      	orrs	r1, r0
341842d2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341842d6:	f8c5 10dc 	str.w	r1, [r5, #220]	@ 0xdc
341842da:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341842de:	f7ff b955 	b.w	3418358c <HAL_RCCEx_PeriphCLKConfig+0x858>
341842e2:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341842e6:	4e9d      	ldr	r6, [pc, #628]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341842e8:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341842ea:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341842ee:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341842f0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341842f4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341842f8:	3f01      	subs	r7, #1
341842fa:	4305      	orrs	r5, r0
341842fc:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184300:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184304:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184308:	f7fe bf81 	b.w	3418320e <HAL_RCCEx_PeriphCLKConfig+0x4da>
3418430c:	f04f 0c40 	mov.w	ip, #64	@ 0x40
34184310:	4e92      	ldr	r6, [pc, #584]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184312:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184314:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184318:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
3418431a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418431e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184322:	3f01      	subs	r7, #1
34184324:	4301      	orrs	r1, r0
34184326:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418432a:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
3418432e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184332:	f7fe be34 	b.w	34182f9e <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184336:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
3418433a:	4e88      	ldr	r6, [pc, #544]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418433c:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418433e:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184342:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184344:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184348:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
3418434c:	3f01      	subs	r7, #1
3418434e:	4305      	orrs	r5, r0
34184350:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184354:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184358:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418435c:	f7fe bfd9 	b.w	34183312 <HAL_RCCEx_PeriphCLKConfig+0x5de>
34184360:	f04f 0c04 	mov.w	ip, #4
34184364:	4e7d      	ldr	r6, [pc, #500]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184366:	69e7      	ldr	r7, [r4, #28]
34184368:	f8d6 10cc 	ldr.w	r1, [r6, #204]	@ 0xcc
3418436c:	69a0      	ldr	r0, [r4, #24]
3418436e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184372:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184376:	3f01      	subs	r7, #1
34184378:	4301      	orrs	r1, r0
3418437a:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418437e:	f8c6 10cc 	str.w	r1, [r6, #204]	@ 0xcc
34184382:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184386:	f7fe bd96 	b.w	34182eb6 <HAL_RCCEx_PeriphCLKConfig+0x182>
3418438a:	f44f 2c80 	mov.w	ip, #262144	@ 0x40000
3418438e:	4e73      	ldr	r6, [pc, #460]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184390:	f8d4 709c 	ldr.w	r7, [r4, #156]	@ 0x9c
34184394:	f8d6 110c 	ldr.w	r1, [r6, #268]	@ 0x10c
34184398:	f8d4 0098 	ldr.w	r0, [r4, #152]	@ 0x98
3418439c:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843a0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843a4:	3f01      	subs	r7, #1
341843a6:	4301      	orrs	r1, r0
341843a8:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341843ac:	f8c6 110c 	str.w	r1, [r6, #268]	@ 0x10c
341843b0:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341843b4:	f7fe beb0 	b.w	34183118 <HAL_RCCEx_PeriphCLKConfig+0x3e4>
341843b8:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341843bc:	4e67      	ldr	r6, [pc, #412]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843be:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341843c0:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
341843c4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341843c6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341843ca:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341843ce:	3f01      	subs	r7, #1
341843d0:	4301      	orrs	r1, r0
341843d2:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341843d6:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
341843da:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341843de:	f7fe bdc1 	b.w	34182f64 <HAL_RCCEx_PeriphCLKConfig+0x230>
341843e2:	f44f 7c00 	mov.w	ip, #512	@ 0x200
341843e6:	4e5d      	ldr	r6, [pc, #372]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341843e8:	6d67      	ldr	r7, [r4, #84]	@ 0x54
341843ea:	f8d6 50e8 	ldr.w	r5, [r6, #232]	@ 0xe8
341843ee:	6d20      	ldr	r0, [r4, #80]	@ 0x50
341843f0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341843f4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341843f8:	3f01      	subs	r7, #1
341843fa:	4305      	orrs	r5, r0
341843fc:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184400:	f8c6 50e8 	str.w	r5, [r6, #232]	@ 0xe8
34184404:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184408:	f7fe bebf 	b.w	3418318a <HAL_RCCEx_PeriphCLKConfig+0x456>
3418440c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184410:	4d52      	ldr	r5, [pc, #328]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184412:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184414:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184418:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418441a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418441e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184422:	3e01      	subs	r6, #1
34184424:	4301      	orrs	r1, r0
34184426:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418442a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418442e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184432:	f7ff badb 	b.w	341839ec <HAL_RCCEx_PeriphCLKConfig+0xcb8>
34184436:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418443a:	4d48      	ldr	r5, [pc, #288]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418443c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418443e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184442:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184444:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184448:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418444c:	3e01      	subs	r6, #1
3418444e:	4301      	orrs	r1, r0
34184450:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184454:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184458:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418445c:	f7ff ba3a 	b.w	341838d4 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184460:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184464:	4d3d      	ldr	r5, [pc, #244]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184466:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184468:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418446c:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418446e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184472:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184476:	3e01      	subs	r6, #1
34184478:	4301      	orrs	r1, r0
3418447a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418447e:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184482:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184486:	f7ff baf7 	b.w	34183a78 <HAL_RCCEx_PeriphCLKConfig+0xd44>
3418448a:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
3418448e:	4d33      	ldr	r5, [pc, #204]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184490:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
34184492:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
34184496:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184498:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418449c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844a0:	3e01      	subs	r6, #1
341844a2:	4301      	orrs	r1, r0
341844a4:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844a8:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
341844ac:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844b0:	f7ff bb4e 	b.w	34183b50 <HAL_RCCEx_PeriphCLKConfig+0xe1c>
341844b4:	f44f 4780 	mov.w	r7, #16384	@ 0x4000
341844b8:	4d28      	ldr	r5, [pc, #160]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341844ba:	6fe6      	ldr	r6, [r4, #124]	@ 0x7c
341844bc:	f8d5 10fc 	ldr.w	r1, [r5, #252]	@ 0xfc
341844c0:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341844c2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844c6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844ca:	3e01      	subs	r6, #1
341844cc:	4301      	orrs	r1, r0
341844ce:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844d2:	f8c5 10fc 	str.w	r1, [r5, #252]	@ 0xfc
341844d6:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341844da:	f7ff bb67 	b.w	34183bac <HAL_RCCEx_PeriphCLKConfig+0xe78>
341844de:	f44f 7780 	mov.w	r7, #256	@ 0x100
341844e2:	4d1e      	ldr	r5, [pc, #120]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
341844e4:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341844e6:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341844ea:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341844ec:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341844f0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341844f4:	3e01      	subs	r6, #1
341844f6:	4301      	orrs	r1, r0
341844f8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341844fc:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184500:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184504:	f7ff b8e3 	b.w	341836ce <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184508:	f04f 0c40 	mov.w	ip, #64	@ 0x40
3418450c:	4e13      	ldr	r6, [pc, #76]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
3418450e:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
34184510:	f8d6 10dc 	ldr.w	r1, [r6, #220]	@ 0xdc
34184514:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
34184516:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418451a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418451e:	3f01      	subs	r7, #1
34184520:	4301      	orrs	r1, r0
34184522:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184526:	f8c6 10dc 	str.w	r1, [r6, #220]	@ 0xdc
3418452a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418452e:	f7fe bfdc 	b.w	341834ea <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184532:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184536:	4e09      	ldr	r6, [pc, #36]	@ (3418455c <HAL_RCCEx_PeriphCLKConfig+0x1828>)
34184538:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
3418453a:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
3418453e:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184540:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184544:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184548:	3f01      	subs	r7, #1
3418454a:	4305      	orrs	r5, r0
3418454c:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184550:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184554:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184558:	f7fe bf77 	b.w	3418344a <HAL_RCCEx_PeriphCLKConfig+0x716>
3418455c:	56028000 	.word	0x56028000
34184560:	f44f 2c00 	mov.w	ip, #524288	@ 0x80000
34184564:	4eda      	ldr	r6, [pc, #872]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184566:	f8d4 70a4 	ldr.w	r7, [r4, #164]	@ 0xa4
3418456a:	f8d6 1110 	ldr.w	r1, [r6, #272]	@ 0x110
3418456e:	f8d4 00a0 	ldr.w	r0, [r4, #160]	@ 0xa0
34184572:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184576:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418457a:	3f01      	subs	r7, #1
3418457c:	4301      	orrs	r1, r0
3418457e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184582:	f8c6 1110 	str.w	r1, [r6, #272]	@ 0x110
34184586:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418458a:	f7fe bfc3 	b.w	34183514 <HAL_RCCEx_PeriphCLKConfig+0x7e0>
3418458e:	2780      	movs	r7, #128	@ 0x80
34184590:	4dcf      	ldr	r5, [pc, #828]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184592:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184594:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
34184598:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418459a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418459e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845a2:	3e01      	subs	r6, #1
341845a4:	4301      	orrs	r1, r0
341845a6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845aa:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341845ae:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341845b2:	f7ff b823 	b.w	341835fc <HAL_RCCEx_PeriphCLKConfig+0x8c8>
341845b6:	f44f 7780 	mov.w	r7, #256	@ 0x100
341845ba:	4dc5      	ldr	r5, [pc, #788]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845bc:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341845be:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341845c2:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341845c4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845c8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845cc:	3e01      	subs	r6, #1
341845ce:	4301      	orrs	r1, r0
341845d0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845d4:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341845d8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341845dc:	f7ff b9e3 	b.w	341839a6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
341845e0:	f44f 7780 	mov.w	r7, #256	@ 0x100
341845e4:	4dba      	ldr	r5, [pc, #744]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341845e6:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341845e8:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341845ec:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341845ee:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341845f2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341845f6:	3e01      	subs	r6, #1
341845f8:	4301      	orrs	r1, r0
341845fa:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341845fe:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184602:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184606:	f7ff b942 	b.w	3418388e <HAL_RCCEx_PeriphCLKConfig+0xb5a>
3418460a:	f44f 7c80 	mov.w	ip, #256	@ 0x100
3418460e:	4eb0      	ldr	r6, [pc, #704]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184610:	6ce7      	ldr	r7, [r4, #76]	@ 0x4c
34184612:	f8d6 10e4 	ldr.w	r1, [r6, #228]	@ 0xe4
34184616:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184618:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418461c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184620:	3f01      	subs	r7, #1
34184622:	4301      	orrs	r1, r0
34184624:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184628:	f8c6 10e4 	str.w	r1, [r6, #228]	@ 0xe4
3418462c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184630:	f7fe bf2c 	b.w	3418348c <HAL_RCCEx_PeriphCLKConfig+0x758>
34184634:	2780      	movs	r7, #128	@ 0x80
34184636:	4da6      	ldr	r5, [pc, #664]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184638:	6c66      	ldr	r6, [r4, #68]	@ 0x44
3418463a:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
3418463e:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184640:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184644:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184648:	3e01      	subs	r6, #1
3418464a:	4301      	orrs	r1, r0
3418464c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184650:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
34184654:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184658:	f7fe bff3 	b.w	34183642 <HAL_RCCEx_PeriphCLKConfig+0x90e>
3418465c:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184660:	4d9b      	ldr	r5, [pc, #620]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184662:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184664:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184668:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
3418466a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418466e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184672:	3e01      	subs	r6, #1
34184674:	4301      	orrs	r1, r0
34184676:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418467a:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418467e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184682:	f7ff b8be 	b.w	34183802 <HAL_RCCEx_PeriphCLKConfig+0xace>
34184686:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418468a:	4d91      	ldr	r5, [pc, #580]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418468c:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418468e:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184692:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184694:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184698:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418469c:	3e01      	subs	r6, #1
3418469e:	4301      	orrs	r1, r0
341846a0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341846a4:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341846a8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341846ac:	f7ff b935 	b.w	3418391a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341846b0:	2780      	movs	r7, #128	@ 0x80
341846b2:	4d87      	ldr	r5, [pc, #540]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846b4:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341846b6:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341846ba:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341846bc:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341846c0:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341846c4:	3e01      	subs	r6, #1
341846c6:	4301      	orrs	r1, r0
341846c8:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341846cc:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341846d0:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341846d4:	f7ff b872 	b.w	341837bc <HAL_RCCEx_PeriphCLKConfig+0xa88>
341846d8:	f04f 0c40 	mov.w	ip, #64	@ 0x40
341846dc:	4e7c      	ldr	r6, [pc, #496]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341846de:	6be7      	ldr	r7, [r4, #60]	@ 0x3c
341846e0:	f8d6 50dc 	ldr.w	r5, [r6, #220]	@ 0xdc
341846e4:	6ba0      	ldr	r0, [r4, #56]	@ 0x38
341846e6:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341846ea:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341846ee:	3f01      	subs	r7, #1
341846f0:	4305      	orrs	r5, r0
341846f2:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341846f6:	f8c6 50dc 	str.w	r5, [r6, #220]	@ 0xdc
341846fa:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341846fe:	f7fe bf21 	b.w	34183544 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184702:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184706:	4d72      	ldr	r5, [pc, #456]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184708:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
3418470a:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
3418470e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184710:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184714:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184718:	3e01      	subs	r6, #1
3418471a:	4301      	orrs	r1, r0
3418471c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184720:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184724:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184728:	f7ff b848 	b.w	341837bc <HAL_RCCEx_PeriphCLKConfig+0xa88>
3418472c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184730:	4d67      	ldr	r5, [pc, #412]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184732:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184734:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184738:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418473a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418473e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184742:	3e01      	subs	r6, #1
34184744:	4301      	orrs	r1, r0
34184746:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418474a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418474e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184752:	f7ff b856 	b.w	34183802 <HAL_RCCEx_PeriphCLKConfig+0xace>
34184756:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418475a:	4d5d      	ldr	r5, [pc, #372]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418475c:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418475e:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184762:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184764:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184768:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418476c:	3e01      	subs	r6, #1
3418476e:	4301      	orrs	r1, r0
34184770:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184774:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184778:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418477c:	f7ff b887 	b.w	3418388e <HAL_RCCEx_PeriphCLKConfig+0xb5a>
34184780:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184784:	4d52      	ldr	r5, [pc, #328]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184786:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184788:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418478c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418478e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184792:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184796:	3e01      	subs	r6, #1
34184798:	4301      	orrs	r1, r0
3418479a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418479e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
341847a2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847a6:	f7ff b8b8 	b.w	3418391a <HAL_RCCEx_PeriphCLKConfig+0xbe6>
341847aa:	2780      	movs	r7, #128	@ 0x80
341847ac:	4d48      	ldr	r5, [pc, #288]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341847ae:	6c66      	ldr	r6, [r4, #68]	@ 0x44
341847b0:	f8d5 10e0 	ldr.w	r1, [r5, #224]	@ 0xe0
341847b4:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341847b6:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341847ba:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341847be:	3e01      	subs	r6, #1
341847c0:	4301      	orrs	r1, r0
341847c2:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341847c6:	f8c5 10e0 	str.w	r1, [r5, #224]	@ 0xe0
341847ca:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341847ce:	f7fe bedd 	b.w	3418358c <HAL_RCCEx_PeriphCLKConfig+0x858>
341847d2:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341847d6:	4e3e      	ldr	r6, [pc, #248]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341847d8:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341847da:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341847de:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341847e0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341847e4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341847e8:	3f01      	subs	r7, #1
341847ea:	4305      	orrs	r5, r0
341847ec:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341847f0:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341847f4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341847f8:	f7fe bd09 	b.w	3418320e <HAL_RCCEx_PeriphCLKConfig+0x4da>
341847fc:	f04f 0c08 	mov.w	ip, #8
34184800:	4e33      	ldr	r6, [pc, #204]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184802:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184804:	f8d6 10d0 	ldr.w	r1, [r6, #208]	@ 0xd0
34184808:	6a20      	ldr	r0, [r4, #32]
3418480a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418480e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184812:	3f01      	subs	r7, #1
34184814:	4301      	orrs	r1, r0
34184816:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
3418481a:	f8c6 10d0 	str.w	r1, [r6, #208]	@ 0xd0
3418481e:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184822:	f7fe bb48 	b.w	34182eb6 <HAL_RCCEx_PeriphCLKConfig+0x182>
34184826:	f04f 0c80 	mov.w	ip, #128	@ 0x80
3418482a:	4e29      	ldr	r6, [pc, #164]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
3418482c:	6c67      	ldr	r7, [r4, #68]	@ 0x44
3418482e:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184832:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184834:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184838:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418483c:	3f01      	subs	r7, #1
3418483e:	4301      	orrs	r1, r0
34184840:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184844:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184848:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
3418484c:	f7fe bba7 	b.w	34182f9e <HAL_RCCEx_PeriphCLKConfig+0x26a>
34184850:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184854:	4d1e      	ldr	r5, [pc, #120]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184856:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184858:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418485c:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418485e:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184862:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184866:	3e01      	subs	r6, #1
34184868:	4301      	orrs	r1, r0
3418486a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418486e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184872:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184876:	f7ff b8b9 	b.w	341839ec <HAL_RCCEx_PeriphCLKConfig+0xcb8>
3418487a:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
3418487e:	4d14      	ldr	r5, [pc, #80]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
34184880:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184882:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184886:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184888:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418488c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184890:	3e01      	subs	r6, #1
34184892:	4301      	orrs	r1, r0
34184894:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184898:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418489c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341848a0:	f7ff b8c7 	b.w	34183a32 <HAL_RCCEx_PeriphCLKConfig+0xcfe>
341848a4:	f04f 0c80 	mov.w	ip, #128	@ 0x80
341848a8:	4e09      	ldr	r6, [pc, #36]	@ (341848d0 <HAL_RCCEx_PeriphCLKConfig+0x1b9c>)
341848aa:	6c67      	ldr	r7, [r4, #68]	@ 0x44
341848ac:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
341848b0:	6c20      	ldr	r0, [r4, #64]	@ 0x40
341848b2:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341848b6:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341848ba:	3f01      	subs	r7, #1
341848bc:	4301      	orrs	r1, r0
341848be:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341848c2:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
341848c6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848ca:	f7fe bb4b 	b.w	34182f64 <HAL_RCCEx_PeriphCLKConfig+0x230>
341848ce:	bf00      	nop
341848d0:	56028000 	.word	0x56028000
341848d4:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
341848d8:	4eda      	ldr	r6, [pc, #872]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341848da:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
341848dc:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
341848e0:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
341848e2:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
341848e6:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
341848ea:	3f01      	subs	r7, #1
341848ec:	4305      	orrs	r5, r0
341848ee:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
341848f2:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
341848f6:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341848fa:	f7fe bc46 	b.w	3418318a <HAL_RCCEx_PeriphCLKConfig+0x456>
341848fe:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184902:	4ed0      	ldr	r6, [pc, #832]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184904:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184906:	f8d6 50e0 	ldr.w	r5, [r6, #224]	@ 0xe0
3418490a:	6c20      	ldr	r0, [r4, #64]	@ 0x40
3418490c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184910:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184914:	3f01      	subs	r7, #1
34184916:	4305      	orrs	r5, r0
34184918:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
3418491c:	f8c6 50e0 	str.w	r5, [r6, #224]	@ 0xe0
34184920:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184924:	f7fe be0e 	b.w	34183544 <HAL_RCCEx_PeriphCLKConfig+0x810>
34184928:	f44f 7780 	mov.w	r7, #256	@ 0x100
3418492c:	4dc5      	ldr	r5, [pc, #788]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
3418492e:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184930:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184934:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184936:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418493a:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
3418493e:	3e01      	subs	r6, #1
34184940:	4301      	orrs	r1, r0
34184942:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184946:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
3418494a:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
3418494e:	f7fe be78 	b.w	34183642 <HAL_RCCEx_PeriphCLKConfig+0x90e>
34184952:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184956:	4dbb      	ldr	r5, [pc, #748]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184958:	6f66      	ldr	r6, [r4, #116]	@ 0x74
3418495a:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
3418495e:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184960:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184964:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184968:	3e01      	subs	r6, #1
3418496a:	4301      	orrs	r1, r0
3418496c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184970:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184974:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184978:	f7ff b815 	b.w	341839a6 <HAL_RCCEx_PeriphCLKConfig+0xc72>
3418497c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184980:	4db0      	ldr	r5, [pc, #704]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184982:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184984:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184988:	6f20      	ldr	r0, [r4, #112]	@ 0x70
3418498a:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
3418498e:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184992:	3e01      	subs	r6, #1
34184994:	4301      	orrs	r1, r0
34184996:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
3418499a:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
3418499e:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341849a2:	f7fe bf51 	b.w	34183848 <HAL_RCCEx_PeriphCLKConfig+0xb14>
341849a6:	f44f 5c00 	mov.w	ip, #8192	@ 0x2000
341849aa:	4ea6      	ldr	r6, [pc, #664]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849ac:	6f67      	ldr	r7, [r4, #116]	@ 0x74
341849ae:	f8d6 10f8 	ldr.w	r1, [r6, #248]	@ 0xf8
341849b2:	6f20      	ldr	r0, [r4, #112]	@ 0x70
341849b4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849b8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849bc:	3f01      	subs	r7, #1
341849be:	4301      	orrs	r1, r0
341849c0:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
341849c4:	f8c6 10f8 	str.w	r1, [r6, #248]	@ 0xf8
341849c8:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
341849cc:	f7fe bd5e 	b.w	3418348c <HAL_RCCEx_PeriphCLKConfig+0x758>
341849d0:	f44f 7780 	mov.w	r7, #256	@ 0x100
341849d4:	4d9b      	ldr	r5, [pc, #620]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
341849d6:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
341849d8:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
341849dc:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
341849de:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
341849e2:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
341849e6:	3e01      	subs	r6, #1
341849e8:	4301      	orrs	r1, r0
341849ea:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
341849ee:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
341849f2:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
341849f6:	f7fe be01 	b.w	341835fc <HAL_RCCEx_PeriphCLKConfig+0x8c8>
341849fa:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
341849fe:	4d91      	ldr	r5, [pc, #580]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a00:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184a02:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184a06:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184a08:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a0c:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a10:	3e01      	subs	r6, #1
34184a12:	4301      	orrs	r1, r0
34184a14:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a18:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184a1c:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a20:	f7ff b82a 	b.w	34183a78 <HAL_RCCEx_PeriphCLKConfig+0xd44>
34184a24:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184a28:	4d86      	ldr	r5, [pc, #536]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a2a:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184a2c:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184a30:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184a32:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184a36:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184a3a:	3e01      	subs	r6, #1
34184a3c:	4301      	orrs	r1, r0
34184a3e:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184a42:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184a46:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184a4a:	f7fe be40 	b.w	341836ce <HAL_RCCEx_PeriphCLKConfig+0x99a>
34184a4e:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a52:	4e7c      	ldr	r6, [pc, #496]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a54:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a56:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a5a:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a5c:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a60:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a64:	3f01      	subs	r7, #1
34184a66:	4305      	orrs	r5, r0
34184a68:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a6c:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184a70:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a74:	f7fe bb68 	b.w	34183148 <HAL_RCCEx_PeriphCLKConfig+0x414>
34184a78:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184a7c:	4e71      	ldr	r6, [pc, #452]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184a7e:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184a80:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184a84:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184a86:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184a8a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184a8e:	3f01      	subs	r7, #1
34184a90:	4305      	orrs	r5, r0
34184a92:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184a96:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184a9a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184a9e:	f7fe bb95 	b.w	341831cc <HAL_RCCEx_PeriphCLKConfig+0x498>
34184aa2:	f04f 0c10 	mov.w	ip, #16
34184aa6:	4e67      	ldr	r6, [pc, #412]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184aa8:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34184aaa:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34184aae:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34184ab0:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184ab4:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184ab8:	3f01      	subs	r7, #1
34184aba:	4305      	orrs	r5, r0
34184abc:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184ac0:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34184ac4:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184ac8:	f7fe ba0d 	b.w	34182ee6 <HAL_RCCEx_PeriphCLKConfig+0x1b2>
34184acc:	f04f 0c08 	mov.w	ip, #8
34184ad0:	4e5c      	ldr	r6, [pc, #368]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ad2:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184ad4:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184ad8:	6a20      	ldr	r0, [r4, #32]
34184ada:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184ade:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184ae2:	3f01      	subs	r7, #1
34184ae4:	4305      	orrs	r5, r0
34184ae6:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184aea:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184aee:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184af2:	f7fe b9c2 	b.w	34182e7a <HAL_RCCEx_PeriphCLKConfig+0x146>
34184af6:	f04f 0c08 	mov.w	ip, #8
34184afa:	4e52      	ldr	r6, [pc, #328]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184afc:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184afe:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184b02:	6a20      	ldr	r0, [r4, #32]
34184b04:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b08:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b0c:	3f01      	subs	r7, #1
34184b0e:	4305      	orrs	r5, r0
34184b10:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b14:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184b18:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b1c:	f7fe b96b 	b.w	34182df6 <HAL_RCCEx_PeriphCLKConfig+0xc2>
34184b20:	f04f 0c08 	mov.w	ip, #8
34184b24:	4e47      	ldr	r6, [pc, #284]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b26:	6a67      	ldr	r7, [r4, #36]	@ 0x24
34184b28:	f8d6 50d0 	ldr.w	r5, [r6, #208]	@ 0xd0
34184b2c:	6a20      	ldr	r0, [r4, #32]
34184b2e:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b32:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b36:	3f01      	subs	r7, #1
34184b38:	4305      	orrs	r5, r0
34184b3a:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b3e:	f8c6 50d0 	str.w	r5, [r6, #208]	@ 0xd0
34184b42:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b46:	f7fe b977 	b.w	34182e38 <HAL_RCCEx_PeriphCLKConfig+0x104>
34184b4a:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184b4e:	4e3d      	ldr	r6, [pc, #244]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b50:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184b52:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184b56:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184b58:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184b5c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184b60:	3f01      	subs	r7, #1
34184b62:	4305      	orrs	r5, r0
34184b64:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184b68:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184b6c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b70:	f7fe bb6e 	b.w	34183250 <HAL_RCCEx_PeriphCLKConfig+0x51c>
34184b74:	f04f 0c80 	mov.w	ip, #128	@ 0x80
34184b78:	4e32      	ldr	r6, [pc, #200]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184b7a:	6c67      	ldr	r7, [r4, #68]	@ 0x44
34184b7c:	f8d6 10e0 	ldr.w	r1, [r6, #224]	@ 0xe0
34184b80:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184b82:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184b86:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184b8a:	3f01      	subs	r7, #1
34184b8c:	4301      	orrs	r1, r0
34184b8e:	ea41 4107 	orr.w	r1, r1, r7, lsl #16
34184b92:	f8c6 10e0 	str.w	r1, [r6, #224]	@ 0xe0
34184b96:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184b9a:	f7fe bca6 	b.w	341834ea <HAL_RCCEx_PeriphCLKConfig+0x7b6>
34184b9e:	2780      	movs	r7, #128	@ 0x80
34184ba0:	4d28      	ldr	r5, [pc, #160]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184ba2:	6c66      	ldr	r6, [r4, #68]	@ 0x44
34184ba4:	f8d5 30e0 	ldr.w	r3, [r5, #224]	@ 0xe0
34184ba8:	6c20      	ldr	r0, [r4, #64]	@ 0x40
34184baa:	f023 5343 	bic.w	r3, r3, #817889280	@ 0x30c00000
34184bae:	f423 137c 	bic.w	r3, r3, #4128768	@ 0x3f0000
34184bb2:	3e01      	subs	r6, #1
34184bb4:	4303      	orrs	r3, r0
34184bb6:	ea43 4306 	orr.w	r3, r3, r6, lsl #16
34184bba:	f8c5 30e0 	str.w	r3, [r5, #224]	@ 0xe0
34184bbe:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184bc2:	f7fe bd03 	b.w	341835cc <HAL_RCCEx_PeriphCLKConfig+0x898>
34184bc6:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184bca:	4d1e      	ldr	r5, [pc, #120]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184bcc:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184bce:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184bd2:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184bd4:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184bd8:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184bdc:	3e01      	subs	r6, #1
34184bde:	4301      	orrs	r1, r0
34184be0:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184be4:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184be8:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184bec:	f7fe be72 	b.w	341838d4 <HAL_RCCEx_PeriphCLKConfig+0xba0>
34184bf0:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184bf4:	4d13      	ldr	r5, [pc, #76]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184bf6:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184bf8:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184bfc:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184bfe:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c02:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c06:	3e01      	subs	r6, #1
34184c08:	4301      	orrs	r1, r0
34184c0a:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c0e:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184c12:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c16:	f7fe bea3 	b.w	34183960 <HAL_RCCEx_PeriphCLKConfig+0xc2c>
34184c1a:	f04f 0c10 	mov.w	ip, #16
34184c1e:	4e09      	ldr	r6, [pc, #36]	@ (34184c44 <HAL_RCCEx_PeriphCLKConfig+0x1f10>)
34184c20:	6ae7      	ldr	r7, [r4, #44]	@ 0x2c
34184c22:	f8d6 50d4 	ldr.w	r5, [r6, #212]	@ 0xd4
34184c26:	6aa0      	ldr	r0, [r4, #40]	@ 0x28
34184c28:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c2c:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c30:	3f01      	subs	r7, #1
34184c32:	4305      	orrs	r5, r0
34184c34:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c38:	f8c6 50d4 	str.w	r5, [r6, #212]	@ 0xd4
34184c3c:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c40:	f7fe b972 	b.w	34182f28 <HAL_RCCEx_PeriphCLKConfig+0x1f4>
34184c44:	56028000 	.word	0x56028000
34184c48:	f44f 4c80 	mov.w	ip, #16384	@ 0x4000
34184c4c:	4e2b      	ldr	r6, [pc, #172]	@ (34184cfc <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184c4e:	6fe7      	ldr	r7, [r4, #124]	@ 0x7c
34184c50:	f8d6 50fc 	ldr.w	r5, [r6, #252]	@ 0xfc
34184c54:	6fa0      	ldr	r0, [r4, #120]	@ 0x78
34184c56:	f025 5543 	bic.w	r5, r5, #817889280	@ 0x30c00000
34184c5a:	f425 157c 	bic.w	r5, r5, #4128768	@ 0x3f0000
34184c5e:	3f01      	subs	r7, #1
34184c60:	4305      	orrs	r5, r0
34184c62:	ea45 4507 	orr.w	r5, r5, r7, lsl #16
34184c66:	f8c6 50fc 	str.w	r5, [r6, #252]	@ 0xfc
34184c6a:	f8c6 ca40 	str.w	ip, [r6, #2624]	@ 0xa40
34184c6e:	f7fe bb10 	b.w	34183292 <HAL_RCCEx_PeriphCLKConfig+0x55e>
34184c72:	f44f 7780 	mov.w	r7, #256	@ 0x100
34184c76:	4d21      	ldr	r5, [pc, #132]	@ (34184cfc <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184c78:	6ce6      	ldr	r6, [r4, #76]	@ 0x4c
34184c7a:	f8d5 10e4 	ldr.w	r1, [r5, #228]	@ 0xe4
34184c7e:	6ca0      	ldr	r0, [r4, #72]	@ 0x48
34184c80:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184c84:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184c88:	3e01      	subs	r6, #1
34184c8a:	4301      	orrs	r1, r0
34184c8c:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184c90:	f8c5 10e4 	str.w	r1, [r5, #228]	@ 0xe4
34184c94:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184c98:	f7fe bcf6 	b.w	34183688 <HAL_RCCEx_PeriphCLKConfig+0x954>
34184c9c:	f44f 5700 	mov.w	r7, #8192	@ 0x2000
34184ca0:	4d16      	ldr	r5, [pc, #88]	@ (34184cfc <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184ca2:	6f66      	ldr	r6, [r4, #116]	@ 0x74
34184ca4:	f8d5 10f8 	ldr.w	r1, [r5, #248]	@ 0xf8
34184ca8:	6f20      	ldr	r0, [r4, #112]	@ 0x70
34184caa:	f021 5143 	bic.w	r1, r1, #817889280	@ 0x30c00000
34184cae:	f421 117c 	bic.w	r1, r1, #4128768	@ 0x3f0000
34184cb2:	3e01      	subs	r6, #1
34184cb4:	4301      	orrs	r1, r0
34184cb6:	ea41 4106 	orr.w	r1, r1, r6, lsl #16
34184cba:	f8c5 10f8 	str.w	r1, [r5, #248]	@ 0xf8
34184cbe:	f8c5 7a40 	str.w	r7, [r5, #2624]	@ 0xa40
34184cc2:	f7fe bd27 	b.w	34183714 <HAL_RCCEx_PeriphCLKConfig+0x9e0>
34184cc6:	f7fc fd31 	bl	3418172c <HAL_GetTick>
34184cca:	4605      	mov	r5, r0
34184ccc:	4e0b      	ldr	r6, [pc, #44]	@ (34184cfc <HAL_RCCEx_PeriphCLKConfig+0x1fc8>)
34184cce:	6873      	ldr	r3, [r6, #4]
34184cd0:	0798      	lsls	r0, r3, #30
34184cd2:	d505      	bpl.n	34184ce0 <HAL_RCCEx_PeriphCLKConfig+0x1fac>
34184cd4:	e9d4 3200 	ldrd	r3, r2, [r4]
34184cd8:	f8d4 0188 	ldr.w	r0, [r4, #392]	@ 0x188
34184cdc:	f7fe b840 	b.w	34182d60 <HAL_RCCEx_PeriphCLKConfig+0x2c>
34184ce0:	f7fc fd24 	bl	3418172c <HAL_GetTick>
34184ce4:	f241 3388 	movw	r3, #5000	@ 0x1388
34184ce8:	1b40      	subs	r0, r0, r5
34184cea:	4298      	cmp	r0, r3
34184cec:	d9ef      	bls.n	34184cce <HAL_RCCEx_PeriphCLKConfig+0x1f9a>
34184cee:	f04f 0801 	mov.w	r8, #1
34184cf2:	e9d4 3200 	ldrd	r3, r2, [r4]
34184cf6:	f7fe b843 	b.w	34182d80 <HAL_RCCEx_PeriphCLKConfig+0x4c>
34184cfa:	bf00      	nop
34184cfc:	56028000 	.word	0x56028000

34184d00 <HAL_RCCEx_GetPLL1CLKFreq>:
34184d00:	4a55      	ldr	r2, [pc, #340]	@ (34184e58 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184d02:	6853      	ldr	r3, [r2, #4]
34184d04:	f413 7380 	ands.w	r3, r3, #256	@ 0x100
34184d08:	d019      	beq.n	34184d3e <HAL_RCCEx_GetPLL1CLKFreq+0x3e>
34184d0a:	f8d2 0088 	ldr.w	r0, [r2, #136]	@ 0x88
34184d0e:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184d12:	d02d      	beq.n	34184d70 <HAL_RCCEx_GetPLL1CLKFreq+0x70>
34184d14:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
34184d18:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184d1c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184d20:	d02d      	beq.n	34184d7e <HAL_RCCEx_GetPLL1CLKFreq+0x7e>
34184d22:	d837      	bhi.n	34184d94 <HAL_RCCEx_GetPLL1CLKFreq+0x94>
34184d24:	2b00      	cmp	r3, #0
34184d26:	f000 8085 	beq.w	34184e34 <HAL_RCCEx_GetPLL1CLKFreq+0x134>
34184d2a:	6850      	ldr	r0, [r2, #4]
34184d2c:	f010 0004 	ands.w	r0, r0, #4
34184d30:	d024      	beq.n	34184d7c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d32:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184d34:	059a      	lsls	r2, r3, #22
34184d36:	f140 808c 	bpl.w	34184e52 <HAL_RCCEx_GetPLL1CLKFreq+0x152>
34184d3a:	4948      	ldr	r1, [pc, #288]	@ (34184e5c <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184d3c:	e02e      	b.n	34184d9c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184d3e:	f8d2 0080 	ldr.w	r0, [r2, #128]	@ 0x80
34184d42:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184d46:	d012      	beq.n	34184d6e <HAL_RCCEx_GetPLL1CLKFreq+0x6e>
34184d48:	f8d2 1080 	ldr.w	r1, [r2, #128]	@ 0x80
34184d4c:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184d50:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184d54:	d00d      	beq.n	34184d72 <HAL_RCCEx_GetPLL1CLKFreq+0x72>
34184d56:	d818      	bhi.n	34184d8a <HAL_RCCEx_GetPLL1CLKFreq+0x8a>
34184d58:	2900      	cmp	r1, #0
34184d5a:	d061      	beq.n	34184e20 <HAL_RCCEx_GetPLL1CLKFreq+0x120>
34184d5c:	6850      	ldr	r0, [r2, #4]
34184d5e:	f010 0004 	ands.w	r0, r0, #4
34184d62:	d00b      	beq.n	34184d7c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d64:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184d66:	059b      	lsls	r3, r3, #22
34184d68:	d471      	bmi.n	34184e4e <HAL_RCCEx_GetPLL1CLKFreq+0x14e>
34184d6a:	483d      	ldr	r0, [pc, #244]	@ (34184e60 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184d6c:	4770      	bx	lr
34184d6e:	4770      	bx	lr
34184d70:	4770      	bx	lr
34184d72:	6850      	ldr	r0, [r2, #4]
34184d74:	f010 0010 	ands.w	r0, r0, #16
34184d78:	d068      	beq.n	34184e4c <HAL_RCCEx_GetPLL1CLKFreq+0x14c>
34184d7a:	483a      	ldr	r0, [pc, #232]	@ (34184e64 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184d7c:	4770      	bx	lr
34184d7e:	6850      	ldr	r0, [r2, #4]
34184d80:	f010 0010 	ands.w	r0, r0, #16
34184d84:	d0fa      	beq.n	34184d7c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184d86:	4937      	ldr	r1, [pc, #220]	@ (34184e64 <HAL_RCCEx_GetPLL1CLKFreq+0x164>)
34184d88:	e008      	b.n	34184d9c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184d8a:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184d8e:	d15b      	bne.n	34184e48 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184d90:	4835      	ldr	r0, [pc, #212]	@ (34184e68 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184d92:	4770      	bx	lr
34184d94:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184d98:	d156      	bne.n	34184e48 <HAL_RCCEx_GetPLL1CLKFreq+0x148>
34184d9a:	4933      	ldr	r1, [pc, #204]	@ (34184e68 <HAL_RCCEx_GetPLL1CLKFreq+0x168>)
34184d9c:	4b2e      	ldr	r3, [pc, #184]	@ (34184e58 <HAL_RCCEx_GetPLL1CLKFreq+0x158>)
34184d9e:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184da2:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184da6:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184daa:	4660      	mov	r0, ip
34184dac:	d0e6      	beq.n	34184d7c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184dae:	f8d3 2080 	ldr.w	r2, [r3, #128]	@ 0x80
34184db2:	f8d3 0084 	ldr.w	r0, [r3, #132]	@ 0x84
34184db6:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184dba:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184dbe:	ee07 0a10 	vmov	s14, r0
34184dc2:	ee07 2a90 	vmov	s15, r2
34184dc6:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184dca:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34184e6c <HAL_RCCEx_GetPLL1CLKFreq+0x16c>
34184dce:	ee07 1a10 	vmov	s14, r1
34184dd2:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184dd6:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184dda:	eee5 7a24 	vfma.f32	s15, s10, s9
34184dde:	ee06 ca90 	vmov	s13, ip
34184de2:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
34184de6:	ee67 7a27 	vmul.f32	s15, s14, s15
34184dea:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184dee:	ee06 2a10 	vmov	s12, r2
34184df2:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184df6:	f8d3 3088 	ldr.w	r3, [r3, #136]	@ 0x88
34184dfa:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184dfe:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184e02:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184e06:	ee06 3a10 	vmov	s12, r3
34184e0a:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184e0e:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184e12:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184e16:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184e1a:	ee17 0a90 	vmov	r0, s15
34184e1e:	4770      	bx	lr
34184e20:	6850      	ldr	r0, [r2, #4]
34184e22:	f010 0008 	ands.w	r0, r0, #8
34184e26:	d0a9      	beq.n	34184d7c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184e28:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184e2a:	4811      	ldr	r0, [pc, #68]	@ (34184e70 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184e2c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184e30:	40d8      	lsrs	r0, r3
34184e32:	4770      	bx	lr
34184e34:	6850      	ldr	r0, [r2, #4]
34184e36:	f010 0008 	ands.w	r0, r0, #8
34184e3a:	d09f      	beq.n	34184d7c <HAL_RCCEx_GetPLL1CLKFreq+0x7c>
34184e3c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184e3e:	490c      	ldr	r1, [pc, #48]	@ (34184e70 <HAL_RCCEx_GetPLL1CLKFreq+0x170>)
34184e40:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184e44:	40d9      	lsrs	r1, r3
34184e46:	e7a9      	b.n	34184d9c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184e48:	2000      	movs	r0, #0
34184e4a:	4770      	bx	lr
34184e4c:	4770      	bx	lr
34184e4e:	4803      	ldr	r0, [pc, #12]	@ (34184e5c <HAL_RCCEx_GetPLL1CLKFreq+0x15c>)
34184e50:	4770      	bx	lr
34184e52:	4903      	ldr	r1, [pc, #12]	@ (34184e60 <HAL_RCCEx_GetPLL1CLKFreq+0x160>)
34184e54:	e7a2      	b.n	34184d9c <HAL_RCCEx_GetPLL1CLKFreq+0x9c>
34184e56:	bf00      	nop
34184e58:	56028000 	.word	0x56028000
34184e5c:	00f42400 	.word	0x00f42400
34184e60:	003d0900 	.word	0x003d0900
34184e64:	02dc6c00 	.word	0x02dc6c00
34184e68:	00bb8000 	.word	0x00bb8000
34184e6c:	33800000 	.word	0x33800000
34184e70:	03d09000 	.word	0x03d09000

34184e74 <HAL_RCCEx_GetPLL2CLKFreq>:
34184e74:	4a55      	ldr	r2, [pc, #340]	@ (34184fcc <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184e76:	6853      	ldr	r3, [r2, #4]
34184e78:	f413 7300 	ands.w	r3, r3, #512	@ 0x200
34184e7c:	d019      	beq.n	34184eb2 <HAL_RCCEx_GetPLL2CLKFreq+0x3e>
34184e7e:	f8d2 0098 	ldr.w	r0, [r2, #152]	@ 0x98
34184e82:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184e86:	d02d      	beq.n	34184ee4 <HAL_RCCEx_GetPLL2CLKFreq+0x70>
34184e88:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34184e8c:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34184e90:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34184e94:	d02d      	beq.n	34184ef2 <HAL_RCCEx_GetPLL2CLKFreq+0x7e>
34184e96:	d837      	bhi.n	34184f08 <HAL_RCCEx_GetPLL2CLKFreq+0x94>
34184e98:	2b00      	cmp	r3, #0
34184e9a:	f000 8085 	beq.w	34184fa8 <HAL_RCCEx_GetPLL2CLKFreq+0x134>
34184e9e:	6850      	ldr	r0, [r2, #4]
34184ea0:	f010 0004 	ands.w	r0, r0, #4
34184ea4:	d024      	beq.n	34184ef0 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184ea6:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184ea8:	059a      	lsls	r2, r3, #22
34184eaa:	f140 808c 	bpl.w	34184fc6 <HAL_RCCEx_GetPLL2CLKFreq+0x152>
34184eae:	4948      	ldr	r1, [pc, #288]	@ (34184fd0 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184eb0:	e02e      	b.n	34184f10 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184eb2:	f8d2 0090 	ldr.w	r0, [r2, #144]	@ 0x90
34184eb6:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
34184eba:	d012      	beq.n	34184ee2 <HAL_RCCEx_GetPLL2CLKFreq+0x6e>
34184ebc:	f8d2 1090 	ldr.w	r1, [r2, #144]	@ 0x90
34184ec0:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34184ec4:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
34184ec8:	d00d      	beq.n	34184ee6 <HAL_RCCEx_GetPLL2CLKFreq+0x72>
34184eca:	d818      	bhi.n	34184efe <HAL_RCCEx_GetPLL2CLKFreq+0x8a>
34184ecc:	2900      	cmp	r1, #0
34184ece:	d061      	beq.n	34184f94 <HAL_RCCEx_GetPLL2CLKFreq+0x120>
34184ed0:	6850      	ldr	r0, [r2, #4]
34184ed2:	f010 0004 	ands.w	r0, r0, #4
34184ed6:	d00b      	beq.n	34184ef0 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184ed8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34184eda:	059b      	lsls	r3, r3, #22
34184edc:	d471      	bmi.n	34184fc2 <HAL_RCCEx_GetPLL2CLKFreq+0x14e>
34184ede:	483d      	ldr	r0, [pc, #244]	@ (34184fd4 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184ee0:	4770      	bx	lr
34184ee2:	4770      	bx	lr
34184ee4:	4770      	bx	lr
34184ee6:	6850      	ldr	r0, [r2, #4]
34184ee8:	f010 0010 	ands.w	r0, r0, #16
34184eec:	d068      	beq.n	34184fc0 <HAL_RCCEx_GetPLL2CLKFreq+0x14c>
34184eee:	483a      	ldr	r0, [pc, #232]	@ (34184fd8 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184ef0:	4770      	bx	lr
34184ef2:	6850      	ldr	r0, [r2, #4]
34184ef4:	f010 0010 	ands.w	r0, r0, #16
34184ef8:	d0fa      	beq.n	34184ef0 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184efa:	4937      	ldr	r1, [pc, #220]	@ (34184fd8 <HAL_RCCEx_GetPLL2CLKFreq+0x164>)
34184efc:	e008      	b.n	34184f10 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184efe:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34184f02:	d15b      	bne.n	34184fbc <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184f04:	4835      	ldr	r0, [pc, #212]	@ (34184fdc <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184f06:	4770      	bx	lr
34184f08:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34184f0c:	d156      	bne.n	34184fbc <HAL_RCCEx_GetPLL2CLKFreq+0x148>
34184f0e:	4933      	ldr	r1, [pc, #204]	@ (34184fdc <HAL_RCCEx_GetPLL2CLKFreq+0x168>)
34184f10:	4b2e      	ldr	r3, [pc, #184]	@ (34184fcc <HAL_RCCEx_GetPLL2CLKFreq+0x158>)
34184f12:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184f16:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34184f1a:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34184f1e:	4660      	mov	r0, ip
34184f20:	d0e6      	beq.n	34184ef0 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184f22:	f8d3 2090 	ldr.w	r2, [r3, #144]	@ 0x90
34184f26:	f8d3 0094 	ldr.w	r0, [r3, #148]	@ 0x94
34184f2a:	f3c2 220b 	ubfx	r2, r2, #8, #12
34184f2e:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
34184f32:	ee07 0a10 	vmov	s14, r0
34184f36:	ee07 2a90 	vmov	s15, r2
34184f3a:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34184f3e:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34184fe0 <HAL_RCCEx_GetPLL2CLKFreq+0x16c>
34184f42:	ee07 1a10 	vmov	s14, r1
34184f46:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34184f4a:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34184f4e:	eee5 7a24 	vfma.f32	s15, s10, s9
34184f52:	ee06 ca90 	vmov	s13, ip
34184f56:	f8d3 2098 	ldr.w	r2, [r3, #152]	@ 0x98
34184f5a:	ee67 7a27 	vmul.f32	s15, s14, s15
34184f5e:	f3c2 62c2 	ubfx	r2, r2, #27, #3
34184f62:	ee06 2a10 	vmov	s12, r2
34184f66:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34184f6a:	f8d3 3098 	ldr.w	r3, [r3, #152]	@ 0x98
34184f6e:	eef8 5ac6 	vcvt.f32.s32	s11, s12
34184f72:	f3c3 6302 	ubfx	r3, r3, #24, #3
34184f76:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34184f7a:	ee06 3a10 	vmov	s12, r3
34184f7e:	ee85 7a25 	vdiv.f32	s14, s10, s11
34184f82:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
34184f86:	eec7 7a06 	vdiv.f32	s15, s14, s12
34184f8a:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34184f8e:	ee17 0a90 	vmov	r0, s15
34184f92:	4770      	bx	lr
34184f94:	6850      	ldr	r0, [r2, #4]
34184f96:	f010 0008 	ands.w	r0, r0, #8
34184f9a:	d0a9      	beq.n	34184ef0 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184f9c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184f9e:	4811      	ldr	r0, [pc, #68]	@ (34184fe4 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184fa0:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184fa4:	40d8      	lsrs	r0, r3
34184fa6:	4770      	bx	lr
34184fa8:	6850      	ldr	r0, [r2, #4]
34184faa:	f010 0008 	ands.w	r0, r0, #8
34184fae:	d09f      	beq.n	34184ef0 <HAL_RCCEx_GetPLL2CLKFreq+0x7c>
34184fb0:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34184fb2:	490c      	ldr	r1, [pc, #48]	@ (34184fe4 <HAL_RCCEx_GetPLL2CLKFreq+0x170>)
34184fb4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34184fb8:	40d9      	lsrs	r1, r3
34184fba:	e7a9      	b.n	34184f10 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184fbc:	2000      	movs	r0, #0
34184fbe:	4770      	bx	lr
34184fc0:	4770      	bx	lr
34184fc2:	4803      	ldr	r0, [pc, #12]	@ (34184fd0 <HAL_RCCEx_GetPLL2CLKFreq+0x15c>)
34184fc4:	4770      	bx	lr
34184fc6:	4903      	ldr	r1, [pc, #12]	@ (34184fd4 <HAL_RCCEx_GetPLL2CLKFreq+0x160>)
34184fc8:	e7a2      	b.n	34184f10 <HAL_RCCEx_GetPLL2CLKFreq+0x9c>
34184fca:	bf00      	nop
34184fcc:	56028000 	.word	0x56028000
34184fd0:	00f42400 	.word	0x00f42400
34184fd4:	003d0900 	.word	0x003d0900
34184fd8:	02dc6c00 	.word	0x02dc6c00
34184fdc:	00bb8000 	.word	0x00bb8000
34184fe0:	33800000 	.word	0x33800000
34184fe4:	03d09000 	.word	0x03d09000

34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>:
34184fe8:	4a55      	ldr	r2, [pc, #340]	@ (34185140 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34184fea:	6853      	ldr	r3, [r2, #4]
34184fec:	f413 6380 	ands.w	r3, r3, #1024	@ 0x400
34184ff0:	d019      	beq.n	34185026 <HAL_RCCEx_GetPLL3CLKFreq+0x3e>
34184ff2:	f8d2 00a8 	ldr.w	r0, [r2, #168]	@ 0xa8
34184ff6:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
34184ffa:	d02d      	beq.n	34185058 <HAL_RCCEx_GetPLL3CLKFreq+0x70>
34184ffc:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
34185000:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185004:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185008:	d02d      	beq.n	34185066 <HAL_RCCEx_GetPLL3CLKFreq+0x7e>
3418500a:	d837      	bhi.n	3418507c <HAL_RCCEx_GetPLL3CLKFreq+0x94>
3418500c:	2b00      	cmp	r3, #0
3418500e:	f000 8085 	beq.w	3418511c <HAL_RCCEx_GetPLL3CLKFreq+0x134>
34185012:	6850      	ldr	r0, [r2, #4]
34185014:	f010 0004 	ands.w	r0, r0, #4
34185018:	d024      	beq.n	34185064 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418501a:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418501c:	059a      	lsls	r2, r3, #22
3418501e:	f140 808c 	bpl.w	3418513a <HAL_RCCEx_GetPLL3CLKFreq+0x152>
34185022:	4948      	ldr	r1, [pc, #288]	@ (34185144 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185024:	e02e      	b.n	34185084 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185026:	f8d2 00a0 	ldr.w	r0, [r2, #160]	@ 0xa0
3418502a:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
3418502e:	d012      	beq.n	34185056 <HAL_RCCEx_GetPLL3CLKFreq+0x6e>
34185030:	f8d2 10a0 	ldr.w	r1, [r2, #160]	@ 0xa0
34185034:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
34185038:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
3418503c:	d00d      	beq.n	3418505a <HAL_RCCEx_GetPLL3CLKFreq+0x72>
3418503e:	d818      	bhi.n	34185072 <HAL_RCCEx_GetPLL3CLKFreq+0x8a>
34185040:	2900      	cmp	r1, #0
34185042:	d061      	beq.n	34185108 <HAL_RCCEx_GetPLL3CLKFreq+0x120>
34185044:	6850      	ldr	r0, [r2, #4]
34185046:	f010 0004 	ands.w	r0, r0, #4
3418504a:	d00b      	beq.n	34185064 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418504c:	6c53      	ldr	r3, [r2, #68]	@ 0x44
3418504e:	059b      	lsls	r3, r3, #22
34185050:	d471      	bmi.n	34185136 <HAL_RCCEx_GetPLL3CLKFreq+0x14e>
34185052:	483d      	ldr	r0, [pc, #244]	@ (34185148 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
34185054:	4770      	bx	lr
34185056:	4770      	bx	lr
34185058:	4770      	bx	lr
3418505a:	6850      	ldr	r0, [r2, #4]
3418505c:	f010 0010 	ands.w	r0, r0, #16
34185060:	d068      	beq.n	34185134 <HAL_RCCEx_GetPLL3CLKFreq+0x14c>
34185062:	483a      	ldr	r0, [pc, #232]	@ (3418514c <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34185064:	4770      	bx	lr
34185066:	6850      	ldr	r0, [r2, #4]
34185068:	f010 0010 	ands.w	r0, r0, #16
3418506c:	d0fa      	beq.n	34185064 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
3418506e:	4937      	ldr	r1, [pc, #220]	@ (3418514c <HAL_RCCEx_GetPLL3CLKFreq+0x164>)
34185070:	e008      	b.n	34185084 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185072:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
34185076:	d15b      	bne.n	34185130 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34185078:	4835      	ldr	r0, [pc, #212]	@ (34185150 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
3418507a:	4770      	bx	lr
3418507c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185080:	d156      	bne.n	34185130 <HAL_RCCEx_GetPLL3CLKFreq+0x148>
34185082:	4933      	ldr	r1, [pc, #204]	@ (34185150 <HAL_RCCEx_GetPLL3CLKFreq+0x168>)
34185084:	4b2e      	ldr	r3, [pc, #184]	@ (34185140 <HAL_RCCEx_GetPLL3CLKFreq+0x158>)
34185086:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
3418508a:	f3c2 5c05 	ubfx	ip, r2, #20, #6
3418508e:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185092:	4660      	mov	r0, ip
34185094:	d0e6      	beq.n	34185064 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185096:	f8d3 20a0 	ldr.w	r2, [r3, #160]	@ 0xa0
3418509a:	f8d3 00a4 	ldr.w	r0, [r3, #164]	@ 0xa4
3418509e:	f3c2 220b 	ubfx	r2, r2, #8, #12
341850a2:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
341850a6:	ee07 0a10 	vmov	s14, r0
341850aa:	ee07 2a90 	vmov	s15, r2
341850ae:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
341850b2:	eddf 4a28 	vldr	s9, [pc, #160]	@ 34185154 <HAL_RCCEx_GetPLL3CLKFreq+0x16c>
341850b6:	ee07 1a10 	vmov	s14, r1
341850ba:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341850be:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341850c2:	eee5 7a24 	vfma.f32	s15, s10, s9
341850c6:	ee06 ca90 	vmov	s13, ip
341850ca:	f8d3 20a8 	ldr.w	r2, [r3, #168]	@ 0xa8
341850ce:	ee67 7a27 	vmul.f32	s15, s14, s15
341850d2:	f3c2 62c2 	ubfx	r2, r2, #27, #3
341850d6:	ee06 2a10 	vmov	s12, r2
341850da:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341850de:	f8d3 30a8 	ldr.w	r3, [r3, #168]	@ 0xa8
341850e2:	eef8 5ac6 	vcvt.f32.s32	s11, s12
341850e6:	f3c3 6302 	ubfx	r3, r3, #24, #3
341850ea:	ee87 5aa6 	vdiv.f32	s10, s15, s13
341850ee:	ee06 3a10 	vmov	s12, r3
341850f2:	ee85 7a25 	vdiv.f32	s14, s10, s11
341850f6:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341850fa:	eec7 7a06 	vdiv.f32	s15, s14, s12
341850fe:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185102:	ee17 0a90 	vmov	r0, s15
34185106:	4770      	bx	lr
34185108:	6850      	ldr	r0, [r2, #4]
3418510a:	f010 0008 	ands.w	r0, r0, #8
3418510e:	d0a9      	beq.n	34185064 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185110:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185112:	4811      	ldr	r0, [pc, #68]	@ (34185158 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185114:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185118:	40d8      	lsrs	r0, r3
3418511a:	4770      	bx	lr
3418511c:	6850      	ldr	r0, [r2, #4]
3418511e:	f010 0008 	ands.w	r0, r0, #8
34185122:	d09f      	beq.n	34185064 <HAL_RCCEx_GetPLL3CLKFreq+0x7c>
34185124:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185126:	490c      	ldr	r1, [pc, #48]	@ (34185158 <HAL_RCCEx_GetPLL3CLKFreq+0x170>)
34185128:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418512c:	40d9      	lsrs	r1, r3
3418512e:	e7a9      	b.n	34185084 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
34185130:	2000      	movs	r0, #0
34185132:	4770      	bx	lr
34185134:	4770      	bx	lr
34185136:	4803      	ldr	r0, [pc, #12]	@ (34185144 <HAL_RCCEx_GetPLL3CLKFreq+0x15c>)
34185138:	4770      	bx	lr
3418513a:	4903      	ldr	r1, [pc, #12]	@ (34185148 <HAL_RCCEx_GetPLL3CLKFreq+0x160>)
3418513c:	e7a2      	b.n	34185084 <HAL_RCCEx_GetPLL3CLKFreq+0x9c>
3418513e:	bf00      	nop
34185140:	56028000 	.word	0x56028000
34185144:	00f42400 	.word	0x00f42400
34185148:	003d0900 	.word	0x003d0900
3418514c:	02dc6c00 	.word	0x02dc6c00
34185150:	00bb8000 	.word	0x00bb8000
34185154:	33800000 	.word	0x33800000
34185158:	03d09000 	.word	0x03d09000

3418515c <HAL_RCCEx_GetPLL4CLKFreq>:
3418515c:	4a55      	ldr	r2, [pc, #340]	@ (341852b4 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
3418515e:	6853      	ldr	r3, [r2, #4]
34185160:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34185164:	d019      	beq.n	3418519a <HAL_RCCEx_GetPLL4CLKFreq+0x3e>
34185166:	f8d2 00b8 	ldr.w	r0, [r2, #184]	@ 0xb8
3418516a:	f010 4080 	ands.w	r0, r0, #1073741824	@ 0x40000000
3418516e:	d02d      	beq.n	341851cc <HAL_RCCEx_GetPLL4CLKFreq+0x70>
34185170:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
34185174:	f003 43e0 	and.w	r3, r3, #1879048192	@ 0x70000000
34185178:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418517c:	d02d      	beq.n	341851da <HAL_RCCEx_GetPLL4CLKFreq+0x7e>
3418517e:	d837      	bhi.n	341851f0 <HAL_RCCEx_GetPLL4CLKFreq+0x94>
34185180:	2b00      	cmp	r3, #0
34185182:	f000 8085 	beq.w	34185290 <HAL_RCCEx_GetPLL4CLKFreq+0x134>
34185186:	6850      	ldr	r0, [r2, #4]
34185188:	f010 0004 	ands.w	r0, r0, #4
3418518c:	d024      	beq.n	341851d8 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
3418518e:	6c53      	ldr	r3, [r2, #68]	@ 0x44
34185190:	059a      	lsls	r2, r3, #22
34185192:	f140 808c 	bpl.w	341852ae <HAL_RCCEx_GetPLL4CLKFreq+0x152>
34185196:	4948      	ldr	r1, [pc, #288]	@ (341852b8 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
34185198:	e02e      	b.n	341851f8 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
3418519a:	f8d2 00b0 	ldr.w	r0, [r2, #176]	@ 0xb0
3418519e:	f010 6000 	ands.w	r0, r0, #134217728	@ 0x8000000
341851a2:	d012      	beq.n	341851ca <HAL_RCCEx_GetPLL4CLKFreq+0x6e>
341851a4:	f8d2 10b0 	ldr.w	r1, [r2, #176]	@ 0xb0
341851a8:	f001 41e0 	and.w	r1, r1, #1879048192	@ 0x70000000
341851ac:	f1b1 5f00 	cmp.w	r1, #536870912	@ 0x20000000
341851b0:	d00d      	beq.n	341851ce <HAL_RCCEx_GetPLL4CLKFreq+0x72>
341851b2:	d818      	bhi.n	341851e6 <HAL_RCCEx_GetPLL4CLKFreq+0x8a>
341851b4:	2900      	cmp	r1, #0
341851b6:	d061      	beq.n	3418527c <HAL_RCCEx_GetPLL4CLKFreq+0x120>
341851b8:	6850      	ldr	r0, [r2, #4]
341851ba:	f010 0004 	ands.w	r0, r0, #4
341851be:	d00b      	beq.n	341851d8 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341851c0:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341851c2:	059b      	lsls	r3, r3, #22
341851c4:	d471      	bmi.n	341852aa <HAL_RCCEx_GetPLL4CLKFreq+0x14e>
341851c6:	483d      	ldr	r0, [pc, #244]	@ (341852bc <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
341851c8:	4770      	bx	lr
341851ca:	4770      	bx	lr
341851cc:	4770      	bx	lr
341851ce:	6850      	ldr	r0, [r2, #4]
341851d0:	f010 0010 	ands.w	r0, r0, #16
341851d4:	d068      	beq.n	341852a8 <HAL_RCCEx_GetPLL4CLKFreq+0x14c>
341851d6:	483a      	ldr	r0, [pc, #232]	@ (341852c0 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
341851d8:	4770      	bx	lr
341851da:	6850      	ldr	r0, [r2, #4]
341851dc:	f010 0010 	ands.w	r0, r0, #16
341851e0:	d0fa      	beq.n	341851d8 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
341851e2:	4937      	ldr	r1, [pc, #220]	@ (341852c0 <HAL_RCCEx_GetPLL4CLKFreq+0x164>)
341851e4:	e008      	b.n	341851f8 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341851e6:	f1b1 5f40 	cmp.w	r1, #805306368	@ 0x30000000
341851ea:	d15b      	bne.n	341852a4 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
341851ec:	4835      	ldr	r0, [pc, #212]	@ (341852c4 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
341851ee:	4770      	bx	lr
341851f0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341851f4:	d156      	bne.n	341852a4 <HAL_RCCEx_GetPLL4CLKFreq+0x148>
341851f6:	4933      	ldr	r1, [pc, #204]	@ (341852c4 <HAL_RCCEx_GetPLL4CLKFreq+0x168>)
341851f8:	4b2e      	ldr	r3, [pc, #184]	@ (341852b4 <HAL_RCCEx_GetPLL4CLKFreq+0x158>)
341851fa:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
341851fe:	f3c2 5c05 	ubfx	ip, r2, #20, #6
34185202:	f012 7f7c 	tst.w	r2, #66060288	@ 0x3f00000
34185206:	4660      	mov	r0, ip
34185208:	d0e6      	beq.n	341851d8 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
3418520a:	f8d3 20b0 	ldr.w	r2, [r3, #176]	@ 0xb0
3418520e:	f8d3 00b4 	ldr.w	r0, [r3, #180]	@ 0xb4
34185212:	f3c2 220b 	ubfx	r2, r2, #8, #12
34185216:	f020 407f 	bic.w	r0, r0, #4278190080	@ 0xff000000
3418521a:	ee07 0a10 	vmov	s14, r0
3418521e:	ee07 2a90 	vmov	s15, r2
34185222:	eeb8 5ac7 	vcvt.f32.s32	s10, s14
34185226:	eddf 4a28 	vldr	s9, [pc, #160]	@ 341852c8 <HAL_RCCEx_GetPLL4CLKFreq+0x16c>
3418522a:	ee07 1a10 	vmov	s14, r1
3418522e:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34185232:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
34185236:	eee5 7a24 	vfma.f32	s15, s10, s9
3418523a:	ee06 ca90 	vmov	s13, ip
3418523e:	f8d3 20b8 	ldr.w	r2, [r3, #184]	@ 0xb8
34185242:	ee67 7a27 	vmul.f32	s15, s14, s15
34185246:	f3c2 62c2 	ubfx	r2, r2, #27, #3
3418524a:	ee06 2a10 	vmov	s12, r2
3418524e:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34185252:	f8d3 30b8 	ldr.w	r3, [r3, #184]	@ 0xb8
34185256:	eef8 5ac6 	vcvt.f32.s32	s11, s12
3418525a:	f3c3 6302 	ubfx	r3, r3, #24, #3
3418525e:	ee87 5aa6 	vdiv.f32	s10, s15, s13
34185262:	ee06 3a10 	vmov	s12, r3
34185266:	ee85 7a25 	vdiv.f32	s14, s10, s11
3418526a:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
3418526e:	eec7 7a06 	vdiv.f32	s15, s14, s12
34185272:	eefc 7ae7 	vcvt.u32.f32	s15, s15
34185276:	ee17 0a90 	vmov	r0, s15
3418527a:	4770      	bx	lr
3418527c:	6850      	ldr	r0, [r2, #4]
3418527e:	f010 0008 	ands.w	r0, r0, #8
34185282:	d0a9      	beq.n	341851d8 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185284:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34185286:	4811      	ldr	r0, [pc, #68]	@ (341852cc <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
34185288:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418528c:	40d8      	lsrs	r0, r3
3418528e:	4770      	bx	lr
34185290:	6850      	ldr	r0, [r2, #4]
34185292:	f010 0008 	ands.w	r0, r0, #8
34185296:	d09f      	beq.n	341851d8 <HAL_RCCEx_GetPLL4CLKFreq+0x7c>
34185298:	6c93      	ldr	r3, [r2, #72]	@ 0x48
3418529a:	490c      	ldr	r1, [pc, #48]	@ (341852cc <HAL_RCCEx_GetPLL4CLKFreq+0x170>)
3418529c:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341852a0:	40d9      	lsrs	r1, r3
341852a2:	e7a9      	b.n	341851f8 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341852a4:	2000      	movs	r0, #0
341852a6:	4770      	bx	lr
341852a8:	4770      	bx	lr
341852aa:	4803      	ldr	r0, [pc, #12]	@ (341852b8 <HAL_RCCEx_GetPLL4CLKFreq+0x15c>)
341852ac:	4770      	bx	lr
341852ae:	4903      	ldr	r1, [pc, #12]	@ (341852bc <HAL_RCCEx_GetPLL4CLKFreq+0x160>)
341852b0:	e7a2      	b.n	341851f8 <HAL_RCCEx_GetPLL4CLKFreq+0x9c>
341852b2:	bf00      	nop
341852b4:	56028000 	.word	0x56028000
341852b8:	00f42400 	.word	0x00f42400
341852bc:	003d0900 	.word	0x003d0900
341852c0:	02dc6c00 	.word	0x02dc6c00
341852c4:	00bb8000 	.word	0x00bb8000
341852c8:	33800000 	.word	0x33800000
341852cc:	03d09000 	.word	0x03d09000

341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>:
341852d0:	4b43      	ldr	r3, [pc, #268]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341852d2:	f8d3 0248 	ldr.w	r0, [r3, #584]	@ 0x248
341852d6:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341852da:	d00d      	beq.n	341852f8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x28>
341852dc:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
341852e0:	b510      	push	{r4, lr}
341852e2:	f003 0307 	and.w	r3, r3, #7
341852e6:	3b01      	subs	r3, #1
341852e8:	2b06      	cmp	r3, #6
341852ea:	d86c      	bhi.n	341853c6 <RCCEx_GetCLKPCLKFreq.constprop.0+0xf6>
341852ec:	e8df f003 	tbb	[pc, r3]
341852f0:	291e1710 	.word	0x291e1710
341852f4:	3f34      	.short	0x3f34
341852f6:	05          	.byte	0x05
341852f7:	00          	.byte	0x00
341852f8:	4770      	bx	lr
341852fa:	4b39      	ldr	r3, [pc, #228]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341852fc:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185300:	f410 2000 	ands.w	r0, r0, #524288	@ 0x80000
34185304:	d00a      	beq.n	3418531c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185306:	f8d3 0110 	ldr.w	r0, [r3, #272]	@ 0x110
3418530a:	f8d3 3110 	ldr.w	r3, [r3, #272]	@ 0x110
3418530e:	e038      	b.n	34185382 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185310:	4b33      	ldr	r3, [pc, #204]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185312:	6858      	ldr	r0, [r3, #4]
34185314:	f010 0004 	ands.w	r0, r0, #4
34185318:	d000      	beq.n	3418531c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418531a:	4832      	ldr	r0, [pc, #200]	@ (341853e4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x114>)
3418531c:	bd10      	pop	{r4, pc}
3418531e:	4b30      	ldr	r3, [pc, #192]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185320:	6858      	ldr	r0, [r3, #4]
34185322:	f010 0010 	ands.w	r0, r0, #16
34185326:	d0f9      	beq.n	3418531c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185328:	482f      	ldr	r0, [pc, #188]	@ (341853e8 <RCCEx_GetCLKPCLKFreq.constprop.0+0x118>)
3418532a:	bd10      	pop	{r4, pc}
3418532c:	4b2c      	ldr	r3, [pc, #176]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418532e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185332:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
34185336:	d0f1      	beq.n	3418531c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185338:	f8d3 010c 	ldr.w	r0, [r3, #268]	@ 0x10c
3418533c:	f8d3 310c 	ldr.w	r3, [r3, #268]	@ 0x10c
34185340:	e01f      	b.n	34185382 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185342:	4b27      	ldr	r3, [pc, #156]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185344:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185348:	f010 0010 	ands.w	r0, r0, #16
3418534c:	d0e6      	beq.n	3418531c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418534e:	f8d3 00d4 	ldr.w	r0, [r3, #212]	@ 0xd4
34185352:	f8d3 30d4 	ldr.w	r3, [r3, #212]	@ 0xd4
34185356:	e014      	b.n	34185382 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
34185358:	4b21      	ldr	r3, [pc, #132]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
3418535a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418535e:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
34185362:	d0db      	beq.n	3418531c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
34185364:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34185368:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
3418536c:	e009      	b.n	34185382 <RCCEx_GetCLKPCLKFreq.constprop.0+0xb2>
3418536e:	4b1c      	ldr	r3, [pc, #112]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
34185370:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185374:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185378:	d0d0      	beq.n	3418531c <RCCEx_GetCLKPCLKFreq.constprop.0+0x4c>
3418537a:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
3418537e:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185382:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185386:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418538a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418538e:	f100 0401 	add.w	r4, r0, #1
34185392:	d00e      	beq.n	341853b2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xe2>
34185394:	d805      	bhi.n	341853a2 <RCCEx_GetCLKPCLKFreq.constprop.0+0xd2>
34185396:	b18b      	cbz	r3, 341853bc <RCCEx_GetCLKPCLKFreq.constprop.0+0xec>
34185398:	f7ff fd6c 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
3418539c:	fbb0 f0f4 	udiv	r0, r0, r4
341853a0:	bd10      	pop	{r4, pc}
341853a2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341853a6:	d113      	bne.n	341853d0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x100>
341853a8:	f7ff fed8 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341853ac:	fbb0 f0f4 	udiv	r0, r0, r4
341853b0:	bd10      	pop	{r4, pc}
341853b2:	f7ff fe19 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341853b6:	fbb0 f0f4 	udiv	r0, r0, r4
341853ba:	bd10      	pop	{r4, pc}
341853bc:	f7ff fca0 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341853c0:	fbb0 f0f4 	udiv	r0, r0, r4
341853c4:	bd10      	pop	{r4, pc}
341853c6:	4a06      	ldr	r2, [pc, #24]	@ (341853e0 <RCCEx_GetCLKPCLKFreq.constprop.0+0x110>)
341853c8:	6853      	ldr	r3, [r2, #4]
341853ca:	f013 0308 	ands.w	r3, r3, #8
341853ce:	d101      	bne.n	341853d4 <RCCEx_GetCLKPCLKFreq.constprop.0+0x104>
341853d0:	2000      	movs	r0, #0
341853d2:	bd10      	pop	{r4, pc}
341853d4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341853d6:	4805      	ldr	r0, [pc, #20]	@ (341853ec <RCCEx_GetCLKPCLKFreq.constprop.0+0x11c>)
341853d8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341853dc:	40d8      	lsrs	r0, r3
341853de:	bd10      	pop	{r4, pc}
341853e0:	56028000 	.word	0x56028000
341853e4:	003d0900 	.word	0x003d0900
341853e8:	02dc6c00 	.word	0x02dc6c00
341853ec:	03d09000 	.word	0x03d09000

341853f0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>:
341853f0:	4b35      	ldr	r3, [pc, #212]	@ (341854c8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
341853f2:	b510      	push	{r4, lr}
341853f4:	f8d3 3164 	ldr.w	r3, [r3, #356]	@ 0x164
341853f8:	f003 0307 	and.w	r3, r3, #7
341853fc:	2b06      	cmp	r3, #6
341853fe:	d860      	bhi.n	341854c2 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
34185400:	e8df f003 	tbb	[pc, r3]
34185404:	30161206 	.word	0x30161206
34185408:	423b      	.short	0x423b
3418540a:	04          	.byte	0x04
3418540b:	00          	.byte	0x00
3418540c:	482f      	ldr	r0, [pc, #188]	@ (341854cc <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xdc>)
3418540e:	bd10      	pop	{r4, pc}
34185410:	f7fd fbf0 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185414:	4b2c      	ldr	r3, [pc, #176]	@ (341854c8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185416:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185418:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418541a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418541e:	f003 0307 	and.w	r3, r3, #7
34185422:	40d0      	lsrs	r0, r2
34185424:	40d8      	lsrs	r0, r3
34185426:	bd10      	pop	{r4, pc}
34185428:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418542c:	f7ff bf50 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185430:	4b25      	ldr	r3, [pc, #148]	@ (341854c8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185432:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185436:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
3418543a:	d0e8      	beq.n	3418540e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
3418543c:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185440:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185444:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185448:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418544c:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185450:	f100 0401 	add.w	r4, r0, #1
34185454:	d030      	beq.n	341854b8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xc8>
34185456:	d827      	bhi.n	341854a8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xb8>
34185458:	b30b      	cbz	r3, 3418549e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xae>
3418545a:	f7ff fd0b 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
3418545e:	fbb0 f0f4 	udiv	r0, r0, r4
34185462:	bd10      	pop	{r4, pc}
34185464:	4b18      	ldr	r3, [pc, #96]	@ (341854c8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
34185466:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418546a:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
3418546e:	d0ce      	beq.n	3418540e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185470:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185474:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185478:	e7e4      	b.n	34185444 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x54>
3418547a:	4b13      	ldr	r3, [pc, #76]	@ (341854c8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
3418547c:	6858      	ldr	r0, [r3, #4]
3418547e:	f010 0004 	ands.w	r0, r0, #4
34185482:	d0c4      	beq.n	3418540e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185484:	4812      	ldr	r0, [pc, #72]	@ (341854d0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe0>)
34185486:	bd10      	pop	{r4, pc}
34185488:	4b0f      	ldr	r3, [pc, #60]	@ (341854c8 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd8>)
3418548a:	6858      	ldr	r0, [r3, #4]
3418548c:	f010 0008 	ands.w	r0, r0, #8
34185490:	d0bd      	beq.n	3418540e <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0x1e>
34185492:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185494:	480f      	ldr	r0, [pc, #60]	@ (341854d4 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xe4>)
34185496:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418549a:	40d8      	lsrs	r0, r3
3418549c:	bd10      	pop	{r4, pc}
3418549e:	f7ff fc2f 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341854a2:	fbb0 f0f4 	udiv	r0, r0, r4
341854a6:	bd10      	pop	{r4, pc}
341854a8:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341854ac:	d109      	bne.n	341854c2 <RCCEx_GetSPDIFRXCLKFreq.constprop.0+0xd2>
341854ae:	f7ff fe55 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341854b2:	fbb0 f0f4 	udiv	r0, r0, r4
341854b6:	bd10      	pop	{r4, pc}
341854b8:	f7ff fd96 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341854bc:	fbb0 f0f4 	udiv	r0, r0, r4
341854c0:	bd10      	pop	{r4, pc}
341854c2:	2000      	movs	r0, #0
341854c4:	bd10      	pop	{r4, pc}
341854c6:	bf00      	nop
341854c8:	56028000 	.word	0x56028000
341854cc:	00bb8000 	.word	0x00bb8000
341854d0:	003d0900 	.word	0x003d0900
341854d4:	03d09000 	.word	0x03d09000

341854d8 <RCCEx_GetXSPICLKFreq>:
341854d8:	2303      	movs	r3, #3
341854da:	4a3e      	ldr	r2, [pc, #248]	@ (341855d4 <RCCEx_GetXSPICLKFreq+0xfc>)
341854dc:	b510      	push	{r4, lr}
341854de:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
341854e2:	f3c0 2204 	ubfx	r2, r0, #8, #5
341854e6:	4093      	lsls	r3, r2
341854e8:	4023      	ands	r3, r4
341854ea:	493b      	ldr	r1, [pc, #236]	@ (341855d8 <RCCEx_GetXSPICLKFreq+0x100>)
341854ec:	40d3      	lsrs	r3, r2
341854ee:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341854f2:	4288      	cmp	r0, r1
341854f4:	d02b      	beq.n	3418554e <RCCEx_GetXSPICLKFreq+0x76>
341854f6:	d815      	bhi.n	34185524 <RCCEx_GetXSPICLKFreq+0x4c>
341854f8:	4b38      	ldr	r3, [pc, #224]	@ (341855dc <RCCEx_GetXSPICLKFreq+0x104>)
341854fa:	4298      	cmp	r0, r3
341854fc:	d039      	beq.n	34185572 <RCCEx_GetXSPICLKFreq+0x9a>
341854fe:	d831      	bhi.n	34185564 <RCCEx_GetXSPICLKFreq+0x8c>
34185500:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185504:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185508:	429a      	cmp	r2, r3
3418550a:	d003      	beq.n	34185514 <RCCEx_GetXSPICLKFreq+0x3c>
3418550c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185510:	4298      	cmp	r0, r3
34185512:	d112      	bne.n	3418553a <RCCEx_GetXSPICLKFreq+0x62>
34185514:	f7fd fb6e 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185518:	4b2e      	ldr	r3, [pc, #184]	@ (341855d4 <RCCEx_GetXSPICLKFreq+0xfc>)
3418551a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418551c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34185520:	40d8      	lsrs	r0, r3
34185522:	bd10      	pop	{r4, pc}
34185524:	4b2e      	ldr	r3, [pc, #184]	@ (341855e0 <RCCEx_GetXSPICLKFreq+0x108>)
34185526:	4298      	cmp	r0, r3
34185528:	d027      	beq.n	3418557a <RCCEx_GetXSPICLKFreq+0xa2>
3418552a:	d908      	bls.n	3418553e <RCCEx_GetXSPICLKFreq+0x66>
3418552c:	4b2d      	ldr	r3, [pc, #180]	@ (341855e4 <RCCEx_GetXSPICLKFreq+0x10c>)
3418552e:	4298      	cmp	r0, r3
34185530:	d023      	beq.n	3418557a <RCCEx_GetXSPICLKFreq+0xa2>
34185532:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185536:	4298      	cmp	r0, r3
34185538:	d01f      	beq.n	3418557a <RCCEx_GetXSPICLKFreq+0xa2>
3418553a:	2000      	movs	r0, #0
3418553c:	bd10      	pop	{r4, pc}
3418553e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34185542:	4298      	cmp	r0, r3
34185544:	d003      	beq.n	3418554e <RCCEx_GetXSPICLKFreq+0x76>
34185546:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418554a:	4298      	cmp	r0, r3
3418554c:	d1f5      	bne.n	3418553a <RCCEx_GetXSPICLKFreq+0x62>
3418554e:	4b21      	ldr	r3, [pc, #132]	@ (341855d4 <RCCEx_GetXSPICLKFreq+0xfc>)
34185550:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185554:	f010 0004 	ands.w	r0, r0, #4
34185558:	d0e3      	beq.n	34185522 <RCCEx_GetXSPICLKFreq+0x4a>
3418555a:	f8d3 00cc 	ldr.w	r0, [r3, #204]	@ 0xcc
3418555e:	f8d3 30cc 	ldr.w	r3, [r3, #204]	@ 0xcc
34185562:	e014      	b.n	3418558e <RCCEx_GetXSPICLKFreq+0xb6>
34185564:	4b20      	ldr	r3, [pc, #128]	@ (341855e8 <RCCEx_GetXSPICLKFreq+0x110>)
34185566:	4298      	cmp	r0, r3
34185568:	d003      	beq.n	34185572 <RCCEx_GetXSPICLKFreq+0x9a>
3418556a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418556e:	4298      	cmp	r0, r3
34185570:	d1e3      	bne.n	3418553a <RCCEx_GetXSPICLKFreq+0x62>
34185572:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185576:	f7ff beab 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418557a:	4b16      	ldr	r3, [pc, #88]	@ (341855d4 <RCCEx_GetXSPICLKFreq+0xfc>)
3418557c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185580:	f010 0008 	ands.w	r0, r0, #8
34185584:	d0cd      	beq.n	34185522 <RCCEx_GetXSPICLKFreq+0x4a>
34185586:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
3418558a:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
3418558e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185592:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185596:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418559a:	f100 0401 	add.w	r4, r0, #1
3418559e:	d013      	beq.n	341855c8 <RCCEx_GetXSPICLKFreq+0xf0>
341855a0:	d805      	bhi.n	341855ae <RCCEx_GetXSPICLKFreq+0xd6>
341855a2:	b163      	cbz	r3, 341855be <RCCEx_GetXSPICLKFreq+0xe6>
341855a4:	f7ff fc66 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
341855a8:	fbb0 f0f4 	udiv	r0, r0, r4
341855ac:	bd10      	pop	{r4, pc}
341855ae:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341855b2:	d1c2      	bne.n	3418553a <RCCEx_GetXSPICLKFreq+0x62>
341855b4:	f7ff fdd2 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341855b8:	fbb0 f0f4 	udiv	r0, r0, r4
341855bc:	bd10      	pop	{r4, pc}
341855be:	f7ff fb9f 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341855c2:	fbb0 f0f4 	udiv	r0, r0, r4
341855c6:	bd10      	pop	{r4, pc}
341855c8:	f7ff fd0e 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341855cc:	fbb0 f0f4 	udiv	r0, r0, r4
341855d0:	bd10      	pop	{r4, pc}
341855d2:	bf00      	nop
341855d4:	56028000 	.word	0x56028000
341855d8:	03020014 	.word	0x03020014
341855dc:	03010014 	.word	0x03010014
341855e0:	03030014 	.word	0x03030014
341855e4:	03030414 	.word	0x03030414
341855e8:	03010414 	.word	0x03010414

341855ec <RCCEx_GetOTGPHYCLKFreq>:
341855ec:	2303      	movs	r3, #3
341855ee:	4a36      	ldr	r2, [pc, #216]	@ (341856c8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
341855f0:	b510      	push	{r4, lr}
341855f2:	f8d2 4158 	ldr.w	r4, [r2, #344]	@ 0x158
341855f6:	f3c0 2204 	ubfx	r2, r0, #8, #5
341855fa:	4093      	lsls	r3, r2
341855fc:	4023      	ands	r3, r4
341855fe:	4933      	ldr	r1, [pc, #204]	@ (341856cc <RCCEx_GetOTGPHYCLKFreq+0xe0>)
34185600:	40d3      	lsrs	r3, r2
34185602:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185606:	4288      	cmp	r0, r1
34185608:	d020      	beq.n	3418564c <RCCEx_GetOTGPHYCLKFreq+0x60>
3418560a:	d812      	bhi.n	34185632 <RCCEx_GetOTGPHYCLKFreq+0x46>
3418560c:	4b30      	ldr	r3, [pc, #192]	@ (341856d0 <RCCEx_GetOTGPHYCLKFreq+0xe4>)
3418560e:	4298      	cmp	r0, r3
34185610:	d043      	beq.n	3418569a <RCCEx_GetOTGPHYCLKFreq+0xae>
34185612:	d83f      	bhi.n	34185694 <RCCEx_GetOTGPHYCLKFreq+0xa8>
34185614:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185618:	4298      	cmp	r0, r3
3418561a:	d003      	beq.n	34185624 <RCCEx_GetOTGPHYCLKFreq+0x38>
3418561c:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185620:	4298      	cmp	r0, r3
34185622:	d111      	bne.n	34185648 <RCCEx_GetOTGPHYCLKFreq+0x5c>
34185624:	4b28      	ldr	r3, [pc, #160]	@ (341856c8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185626:	6858      	ldr	r0, [r3, #4]
34185628:	f010 0010 	ands.w	r0, r0, #16
3418562c:	d000      	beq.n	34185630 <RCCEx_GetOTGPHYCLKFreq+0x44>
3418562e:	4829      	ldr	r0, [pc, #164]	@ (341856d4 <RCCEx_GetOTGPHYCLKFreq+0xe8>)
34185630:	bd10      	pop	{r4, pc}
34185632:	4b29      	ldr	r3, [pc, #164]	@ (341856d8 <RCCEx_GetOTGPHYCLKFreq+0xec>)
34185634:	4298      	cmp	r0, r3
34185636:	d023      	beq.n	34185680 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185638:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
3418563c:	4298      	cmp	r0, r3
3418563e:	d01f      	beq.n	34185680 <RCCEx_GetOTGPHYCLKFreq+0x94>
34185640:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185644:	4298      	cmp	r0, r3
34185646:	d001      	beq.n	3418564c <RCCEx_GetOTGPHYCLKFreq+0x60>
34185648:	2000      	movs	r0, #0
3418564a:	bd10      	pop	{r4, pc}
3418564c:	4b1e      	ldr	r3, [pc, #120]	@ (341856c8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
3418564e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185652:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34185656:	d0eb      	beq.n	34185630 <RCCEx_GetOTGPHYCLKFreq+0x44>
34185658:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
3418565c:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
34185660:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185664:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185668:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418566c:	f100 0401 	add.w	r4, r0, #1
34185670:	d024      	beq.n	341856bc <RCCEx_GetOTGPHYCLKFreq+0xd0>
34185672:	d81b      	bhi.n	341856ac <RCCEx_GetOTGPHYCLKFreq+0xc0>
34185674:	b1ab      	cbz	r3, 341856a2 <RCCEx_GetOTGPHYCLKFreq+0xb6>
34185676:	f7ff fbfd 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
3418567a:	fbb0 f0f4 	udiv	r0, r0, r4
3418567e:	bd10      	pop	{r4, pc}
34185680:	4b11      	ldr	r3, [pc, #68]	@ (341856c8 <RCCEx_GetOTGPHYCLKFreq+0xdc>)
34185682:	6858      	ldr	r0, [r3, #4]
34185684:	f010 0010 	ands.w	r0, r0, #16
34185688:	d0d2      	beq.n	34185630 <RCCEx_GetOTGPHYCLKFreq+0x44>
3418568a:	6d5b      	ldr	r3, [r3, #84]	@ 0x54
3418568c:	065b      	lsls	r3, r3, #25
3418568e:	d4ce      	bmi.n	3418562e <RCCEx_GetOTGPHYCLKFreq+0x42>
34185690:	4812      	ldr	r0, [pc, #72]	@ (341856dc <RCCEx_GetOTGPHYCLKFreq+0xf0>)
34185692:	bd10      	pop	{r4, pc}
34185694:	4b12      	ldr	r3, [pc, #72]	@ (341856e0 <RCCEx_GetOTGPHYCLKFreq+0xf4>)
34185696:	4298      	cmp	r0, r3
34185698:	d1d6      	bne.n	34185648 <RCCEx_GetOTGPHYCLKFreq+0x5c>
3418569a:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418569e:	f7ff be17 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
341856a2:	f7ff fb2d 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341856a6:	fbb0 f0f4 	udiv	r0, r0, r4
341856aa:	bd10      	pop	{r4, pc}
341856ac:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341856b0:	d1ca      	bne.n	34185648 <RCCEx_GetOTGPHYCLKFreq+0x5c>
341856b2:	f7ff fd53 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341856b6:	fbb0 f0f4 	udiv	r0, r0, r4
341856ba:	bd10      	pop	{r4, pc}
341856bc:	f7ff fc94 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341856c0:	fbb0 f0f4 	udiv	r0, r0, r4
341856c4:	bd10      	pop	{r4, pc}
341856c6:	bf00      	nop
341856c8:	56028000 	.word	0x56028000
341856cc:	03020c14 	.word	0x03020c14
341856d0:	03010c14 	.word	0x03010c14
341856d4:	016e3600 	.word	0x016e3600
341856d8:	03030c14 	.word	0x03030c14
341856dc:	02dc6c00 	.word	0x02dc6c00
341856e0:	03011414 	.word	0x03011414

341856e4 <RCCEx_GetUSARTCLKFreq>:
341856e4:	2307      	movs	r3, #7
341856e6:	4a86      	ldr	r2, [pc, #536]	@ (34185900 <RCCEx_GetUSARTCLKFreq+0x21c>)
341856e8:	b510      	push	{r4, lr}
341856ea:	b2c4      	uxtb	r4, r0
341856ec:	58a4      	ldr	r4, [r4, r2]
341856ee:	f3c0 2204 	ubfx	r2, r0, #8, #5
341856f2:	4093      	lsls	r3, r2
341856f4:	4023      	ands	r3, r4
341856f6:	4983      	ldr	r1, [pc, #524]	@ (34185904 <RCCEx_GetUSARTCLKFreq+0x220>)
341856f8:	40d3      	lsrs	r3, r2
341856fa:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
341856fe:	4288      	cmp	r0, r1
34185700:	d063      	beq.n	341857ca <RCCEx_GetUSARTCLKFreq+0xe6>
34185702:	d91a      	bls.n	3418573a <RCCEx_GetUSARTCLKFreq+0x56>
34185704:	4b80      	ldr	r3, [pc, #512]	@ (34185908 <RCCEx_GetUSARTCLKFreq+0x224>)
34185706:	4298      	cmp	r0, r3
34185708:	f000 8094 	beq.w	34185834 <RCCEx_GetUSARTCLKFreq+0x150>
3418570c:	d834      	bhi.n	34185778 <RCCEx_GetUSARTCLKFreq+0x94>
3418570e:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185712:	4298      	cmp	r0, r3
34185714:	d06e      	beq.n	341857f4 <RCCEx_GetUSARTCLKFreq+0x110>
34185716:	d863      	bhi.n	341857e0 <RCCEx_GetUSARTCLKFreq+0xfc>
34185718:	f5a3 437b 	sub.w	r3, r3, #64256	@ 0xfb00
3418571c:	3bfc      	subs	r3, #252	@ 0xfc
3418571e:	4298      	cmp	r0, r3
34185720:	f000 80a4 	beq.w	3418586c <RCCEx_GetUSARTCLKFreq+0x188>
34185724:	f200 809a 	bhi.w	3418585c <RCCEx_GetUSARTCLKFreq+0x178>
34185728:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418572c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185730:	4298      	cmp	r0, r3
34185732:	f000 809b 	beq.w	3418586c <RCCEx_GetUSARTCLKFreq+0x188>
34185736:	2000      	movs	r0, #0
34185738:	bd10      	pop	{r4, pc}
3418573a:	4b74      	ldr	r3, [pc, #464]	@ (3418590c <RCCEx_GetUSARTCLKFreq+0x228>)
3418573c:	4298      	cmp	r0, r3
3418573e:	f000 8081 	beq.w	34185844 <RCCEx_GetUSARTCLKFreq+0x160>
34185742:	d833      	bhi.n	341857ac <RCCEx_GetUSARTCLKFreq+0xc8>
34185744:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185748:	4298      	cmp	r0, r3
3418574a:	d07b      	beq.n	34185844 <RCCEx_GetUSARTCLKFreq+0x160>
3418574c:	f200 80a9 	bhi.w	341858a2 <RCCEx_GetUSARTCLKFreq+0x1be>
34185750:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
34185754:	4298      	cmp	r0, r3
34185756:	d075      	beq.n	34185844 <RCCEx_GetUSARTCLKFreq+0x160>
34185758:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418575c:	4298      	cmp	r0, r3
3418575e:	d1ea      	bne.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
34185760:	f7fd fa48 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185764:	4b6a      	ldr	r3, [pc, #424]	@ (34185910 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185766:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185768:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418576a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418576e:	f003 0307 	and.w	r3, r3, #7
34185772:	40d0      	lsrs	r0, r2
34185774:	40d8      	lsrs	r0, r3
34185776:	bd10      	pop	{r4, pc}
34185778:	4b66      	ldr	r3, [pc, #408]	@ (34185914 <RCCEx_GetUSARTCLKFreq+0x230>)
3418577a:	4298      	cmp	r0, r3
3418577c:	d00b      	beq.n	34185796 <RCCEx_GetUSARTCLKFreq+0xb2>
3418577e:	d94e      	bls.n	3418581e <RCCEx_GetUSARTCLKFreq+0x13a>
34185780:	4b65      	ldr	r3, [pc, #404]	@ (34185918 <RCCEx_GetUSARTCLKFreq+0x234>)
34185782:	4298      	cmp	r0, r3
34185784:	d007      	beq.n	34185796 <RCCEx_GetUSARTCLKFreq+0xb2>
34185786:	f200 80ac 	bhi.w	341858e2 <RCCEx_GetUSARTCLKFreq+0x1fe>
3418578a:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
3418578e:	f020 0004 	bic.w	r0, r0, #4
34185792:	4298      	cmp	r0, r3
34185794:	d1cf      	bne.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
34185796:	4b5e      	ldr	r3, [pc, #376]	@ (34185910 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185798:	6858      	ldr	r0, [r3, #4]
3418579a:	f010 0008 	ands.w	r0, r0, #8
3418579e:	d0cb      	beq.n	34185738 <RCCEx_GetUSARTCLKFreq+0x54>
341857a0:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341857a2:	485e      	ldr	r0, [pc, #376]	@ (3418591c <RCCEx_GetUSARTCLKFreq+0x238>)
341857a4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341857a8:	40d8      	lsrs	r0, r3
341857aa:	bd10      	pop	{r4, pc}
341857ac:	4b5c      	ldr	r3, [pc, #368]	@ (34185920 <RCCEx_GetUSARTCLKFreq+0x23c>)
341857ae:	4298      	cmp	r0, r3
341857b0:	d031      	beq.n	34185816 <RCCEx_GetUSARTCLKFreq+0x132>
341857b2:	d925      	bls.n	34185800 <RCCEx_GetUSARTCLKFreq+0x11c>
341857b4:	4b5b      	ldr	r3, [pc, #364]	@ (34185924 <RCCEx_GetUSARTCLKFreq+0x240>)
341857b6:	4298      	cmp	r0, r3
341857b8:	d007      	beq.n	341857ca <RCCEx_GetUSARTCLKFreq+0xe6>
341857ba:	f200 8085 	bhi.w	341858c8 <RCCEx_GetUSARTCLKFreq+0x1e4>
341857be:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
341857c2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341857c6:	4298      	cmp	r0, r3
341857c8:	d1b5      	bne.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341857ca:	4b51      	ldr	r3, [pc, #324]	@ (34185910 <RCCEx_GetUSARTCLKFreq+0x22c>)
341857cc:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341857d0:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
341857d4:	d0b0      	beq.n	34185738 <RCCEx_GetUSARTCLKFreq+0x54>
341857d6:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341857da:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341857de:	e050      	b.n	34185882 <RCCEx_GetUSARTCLKFreq+0x19e>
341857e0:	4b51      	ldr	r3, [pc, #324]	@ (34185928 <RCCEx_GetUSARTCLKFreq+0x244>)
341857e2:	4298      	cmp	r0, r3
341857e4:	d006      	beq.n	341857f4 <RCCEx_GetUSARTCLKFreq+0x110>
341857e6:	d874      	bhi.n	341858d2 <RCCEx_GetUSARTCLKFreq+0x1ee>
341857e8:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341857ec:	f020 0004 	bic.w	r0, r0, #4
341857f0:	4298      	cmp	r0, r3
341857f2:	d1a0      	bne.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341857f4:	4b46      	ldr	r3, [pc, #280]	@ (34185910 <RCCEx_GetUSARTCLKFreq+0x22c>)
341857f6:	6858      	ldr	r0, [r3, #4]
341857f8:	f3c0 0040 	ubfx	r0, r0, #1, #1
341857fc:	03c0      	lsls	r0, r0, #15
341857fe:	bd10      	pop	{r4, pc}
34185800:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185804:	4298      	cmp	r0, r3
34185806:	d006      	beq.n	34185816 <RCCEx_GetUSARTCLKFreq+0x132>
34185808:	d870      	bhi.n	341858ec <RCCEx_GetUSARTCLKFreq+0x208>
3418580a:	f2a3 4304 	subw	r3, r3, #1028	@ 0x404
3418580e:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185812:	4298      	cmp	r0, r3
34185814:	d18f      	bne.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
34185816:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
3418581a:	f7ff bd59 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418581e:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34185822:	4298      	cmp	r0, r3
34185824:	d006      	beq.n	34185834 <RCCEx_GetUSARTCLKFreq+0x150>
34185826:	d858      	bhi.n	341858da <RCCEx_GetUSARTCLKFreq+0x1f6>
34185828:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
3418582c:	f020 0004 	bic.w	r0, r0, #4
34185830:	4298      	cmp	r0, r3
34185832:	d180      	bne.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
34185834:	4b36      	ldr	r3, [pc, #216]	@ (34185910 <RCCEx_GetUSARTCLKFreq+0x22c>)
34185836:	6858      	ldr	r0, [r3, #4]
34185838:	f010 0004 	ands.w	r0, r0, #4
3418583c:	f43f af7c 	beq.w	34185738 <RCCEx_GetUSARTCLKFreq+0x54>
34185840:	483a      	ldr	r0, [pc, #232]	@ (3418592c <RCCEx_GetUSARTCLKFreq+0x248>)
34185842:	bd10      	pop	{r4, pc}
34185844:	f7fd f9d6 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185848:	4b31      	ldr	r3, [pc, #196]	@ (34185910 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418584a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418584c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418584e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185852:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185856:	40d0      	lsrs	r0, r2
34185858:	40d8      	lsrs	r0, r3
3418585a:	bd10      	pop	{r4, pc}
3418585c:	4b34      	ldr	r3, [pc, #208]	@ (34185930 <RCCEx_GetUSARTCLKFreq+0x24c>)
3418585e:	4298      	cmp	r0, r3
34185860:	d004      	beq.n	3418586c <RCCEx_GetUSARTCLKFreq+0x188>
34185862:	f503 6340 	add.w	r3, r3, #3072	@ 0xc00
34185866:	4298      	cmp	r0, r3
34185868:	f47f af65 	bne.w	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
3418586c:	4b28      	ldr	r3, [pc, #160]	@ (34185910 <RCCEx_GetUSARTCLKFreq+0x22c>)
3418586e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185872:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185876:	f43f af5f 	beq.w	34185738 <RCCEx_GetUSARTCLKFreq+0x54>
3418587a:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
3418587e:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
34185882:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185886:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418588a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418588e:	f100 0401 	add.w	r4, r0, #1
34185892:	d02f      	beq.n	341858f4 <RCCEx_GetUSARTCLKFreq+0x210>
34185894:	d80f      	bhi.n	341858b6 <RCCEx_GetUSARTCLKFreq+0x1d2>
34185896:	b14b      	cbz	r3, 341858ac <RCCEx_GetUSARTCLKFreq+0x1c8>
34185898:	f7ff faec 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
3418589c:	fbb0 f0f4 	udiv	r0, r0, r4
341858a0:	bd10      	pop	{r4, pc}
341858a2:	4b24      	ldr	r3, [pc, #144]	@ (34185934 <RCCEx_GetUSARTCLKFreq+0x250>)
341858a4:	4298      	cmp	r0, r3
341858a6:	f43f af5b 	beq.w	34185760 <RCCEx_GetUSARTCLKFreq+0x7c>
341858aa:	e744      	b.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341858ac:	f7ff fa28 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341858b0:	fbb0 f0f4 	udiv	r0, r0, r4
341858b4:	bd10      	pop	{r4, pc}
341858b6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341858ba:	f47f af3c 	bne.w	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341858be:	f7ff fc4d 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341858c2:	fbb0 f0f4 	udiv	r0, r0, r4
341858c6:	bd10      	pop	{r4, pc}
341858c8:	4b1b      	ldr	r3, [pc, #108]	@ (34185938 <RCCEx_GetUSARTCLKFreq+0x254>)
341858ca:	4298      	cmp	r0, r3
341858cc:	f43f af7d 	beq.w	341857ca <RCCEx_GetUSARTCLKFreq+0xe6>
341858d0:	e731      	b.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341858d2:	4b1a      	ldr	r3, [pc, #104]	@ (3418593c <RCCEx_GetUSARTCLKFreq+0x258>)
341858d4:	4298      	cmp	r0, r3
341858d6:	d08d      	beq.n	341857f4 <RCCEx_GetUSARTCLKFreq+0x110>
341858d8:	e72d      	b.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341858da:	4b19      	ldr	r3, [pc, #100]	@ (34185940 <RCCEx_GetUSARTCLKFreq+0x25c>)
341858dc:	4298      	cmp	r0, r3
341858de:	d0a9      	beq.n	34185834 <RCCEx_GetUSARTCLKFreq+0x150>
341858e0:	e729      	b.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341858e2:	4b18      	ldr	r3, [pc, #96]	@ (34185944 <RCCEx_GetUSARTCLKFreq+0x260>)
341858e4:	4298      	cmp	r0, r3
341858e6:	f43f af56 	beq.w	34185796 <RCCEx_GetUSARTCLKFreq+0xb2>
341858ea:	e724      	b.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341858ec:	4b16      	ldr	r3, [pc, #88]	@ (34185948 <RCCEx_GetUSARTCLKFreq+0x264>)
341858ee:	4298      	cmp	r0, r3
341858f0:	d091      	beq.n	34185816 <RCCEx_GetUSARTCLKFreq+0x132>
341858f2:	e720      	b.n	34185736 <RCCEx_GetUSARTCLKFreq+0x52>
341858f4:	f7ff fb78 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341858f8:	fbb0 f0f4 	udiv	r0, r0, r4
341858fc:	bd10      	pop	{r4, pc}
341858fe:	bf00      	nop
34185900:	56028144 	.word	0x56028144
34185904:	07021430 	.word	0x07021430
34185908:	07050030 	.word	0x07050030
3418590c:	07001430 	.word	0x07001430
34185910:	56028000 	.word	0x56028000
34185914:	07060030 	.word	0x07060030
34185918:	07060830 	.word	0x07060830
3418591c:	03d09000 	.word	0x03d09000
34185920:	07011430 	.word	0x07011430
34185924:	07020434 	.word	0x07020434
34185928:	07040830 	.word	0x07040830
3418592c:	003d0900 	.word	0x003d0900
34185930:	07030830 	.word	0x07030830
34185934:	07000830 	.word	0x07000830
34185938:	07020830 	.word	0x07020830
3418593c:	07041430 	.word	0x07041430
34185940:	07051430 	.word	0x07051430
34185944:	07061430 	.word	0x07061430
34185948:	07010830 	.word	0x07010830

3418594c <RCCEx_GetUARTCLKFreq>:
3418594c:	2307      	movs	r3, #7
3418594e:	4a88      	ldr	r2, [pc, #544]	@ (34185b70 <RCCEx_GetUARTCLKFreq+0x224>)
34185950:	b510      	push	{r4, lr}
34185952:	b2c4      	uxtb	r4, r0
34185954:	58a4      	ldr	r4, [r4, r2]
34185956:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418595a:	4093      	lsls	r3, r2
3418595c:	4023      	ands	r3, r4
3418595e:	4985      	ldr	r1, [pc, #532]	@ (34185b74 <RCCEx_GetUARTCLKFreq+0x228>)
34185960:	40d3      	lsrs	r3, r2
34185962:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185966:	4288      	cmp	r0, r1
34185968:	d073      	beq.n	34185a52 <RCCEx_GetUARTCLKFreq+0x106>
3418596a:	d926      	bls.n	341859ba <RCCEx_GetUARTCLKFreq+0x6e>
3418596c:	4b82      	ldr	r3, [pc, #520]	@ (34185b78 <RCCEx_GetUARTCLKFreq+0x22c>)
3418596e:	4298      	cmp	r0, r3
34185970:	f000 80b5 	beq.w	34185ade <RCCEx_GetUARTCLKFreq+0x192>
34185974:	d83f      	bhi.n	341859f6 <RCCEx_GetUARTCLKFreq+0xaa>
34185976:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
3418597a:	4298      	cmp	r0, r3
3418597c:	f000 80c2 	beq.w	34185b04 <RCCEx_GetUARTCLKFreq+0x1b8>
34185980:	f200 80b4 	bhi.w	34185aec <RCCEx_GetUARTCLKFreq+0x1a0>
34185984:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185988:	3b04      	subs	r3, #4
3418598a:	4298      	cmp	r0, r3
3418598c:	d00a      	beq.n	341859a4 <RCCEx_GetUARTCLKFreq+0x58>
3418598e:	f200 80bf 	bhi.w	34185b10 <RCCEx_GetUARTCLKFreq+0x1c4>
34185992:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185996:	4298      	cmp	r0, r3
34185998:	d004      	beq.n	341859a4 <RCCEx_GetUARTCLKFreq+0x58>
3418599a:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
3418599e:	4298      	cmp	r0, r3
341859a0:	f040 80bc 	bne.w	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
341859a4:	4b75      	ldr	r3, [pc, #468]	@ (34185b7c <RCCEx_GetUARTCLKFreq+0x230>)
341859a6:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341859aa:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
341859ae:	d021      	beq.n	341859f4 <RCCEx_GetUARTCLKFreq+0xa8>
341859b0:	f8d3 00f8 	ldr.w	r0, [r3, #248]	@ 0xf8
341859b4:	f8d3 30f8 	ldr.w	r3, [r3, #248]	@ 0xf8
341859b8:	e055      	b.n	34185a66 <RCCEx_GetUARTCLKFreq+0x11a>
341859ba:	4b71      	ldr	r3, [pc, #452]	@ (34185b80 <RCCEx_GetUARTCLKFreq+0x234>)
341859bc:	4298      	cmp	r0, r3
341859be:	d00e      	beq.n	341859de <RCCEx_GetUARTCLKFreq+0x92>
341859c0:	d836      	bhi.n	34185a30 <RCCEx_GetUARTCLKFreq+0xe4>
341859c2:	4b70      	ldr	r3, [pc, #448]	@ (34185b84 <RCCEx_GetUARTCLKFreq+0x238>)
341859c4:	4298      	cmp	r0, r3
341859c6:	d05f      	beq.n	34185a88 <RCCEx_GetUARTCLKFreq+0x13c>
341859c8:	f603 73fc 	addw	r3, r3, #4092	@ 0xffc
341859cc:	f420 6200 	bic.w	r2, r0, #2048	@ 0x800
341859d0:	429a      	cmp	r2, r3
341859d2:	d004      	beq.n	341859de <RCCEx_GetUARTCLKFreq+0x92>
341859d4:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
341859d8:	4298      	cmp	r0, r3
341859da:	f040 809f 	bne.w	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
341859de:	f7fd f909 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
341859e2:	4b66      	ldr	r3, [pc, #408]	@ (34185b7c <RCCEx_GetUARTCLKFreq+0x230>)
341859e4:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
341859e6:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341859e8:	f3c2 5202 	ubfx	r2, r2, #20, #3
341859ec:	f003 0307 	and.w	r3, r3, #7
341859f0:	40d0      	lsrs	r0, r2
341859f2:	40d8      	lsrs	r0, r3
341859f4:	bd10      	pop	{r4, pc}
341859f6:	4b64      	ldr	r3, [pc, #400]	@ (34185b88 <RCCEx_GetUARTCLKFreq+0x23c>)
341859f8:	4298      	cmp	r0, r3
341859fa:	d00e      	beq.n	34185a1a <RCCEx_GetUARTCLKFreq+0xce>
341859fc:	d961      	bls.n	34185ac2 <RCCEx_GetUARTCLKFreq+0x176>
341859fe:	4b63      	ldr	r3, [pc, #396]	@ (34185b8c <RCCEx_GetUARTCLKFreq+0x240>)
34185a00:	4298      	cmp	r0, r3
34185a02:	d00a      	beq.n	34185a1a <RCCEx_GetUARTCLKFreq+0xce>
34185a04:	f200 8099 	bhi.w	34185b3a <RCCEx_GetUARTCLKFreq+0x1ee>
34185a08:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185a0c:	4298      	cmp	r0, r3
34185a0e:	d004      	beq.n	34185a1a <RCCEx_GetUARTCLKFreq+0xce>
34185a10:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185a14:	4298      	cmp	r0, r3
34185a16:	f040 8081 	bne.w	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185a1a:	4b58      	ldr	r3, [pc, #352]	@ (34185b7c <RCCEx_GetUARTCLKFreq+0x230>)
34185a1c:	6858      	ldr	r0, [r3, #4]
34185a1e:	f010 0008 	ands.w	r0, r0, #8
34185a22:	d0e7      	beq.n	341859f4 <RCCEx_GetUARTCLKFreq+0xa8>
34185a24:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185a26:	485a      	ldr	r0, [pc, #360]	@ (34185b90 <RCCEx_GetUARTCLKFreq+0x244>)
34185a28:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185a2c:	40d8      	lsrs	r0, r3
34185a2e:	bd10      	pop	{r4, pc}
34185a30:	4b58      	ldr	r3, [pc, #352]	@ (34185b94 <RCCEx_GetUARTCLKFreq+0x248>)
34185a32:	4298      	cmp	r0, r3
34185a34:	d041      	beq.n	34185aba <RCCEx_GetUARTCLKFreq+0x16e>
34185a36:	d933      	bls.n	34185aa0 <RCCEx_GetUARTCLKFreq+0x154>
34185a38:	4b57      	ldr	r3, [pc, #348]	@ (34185b98 <RCCEx_GetUARTCLKFreq+0x24c>)
34185a3a:	4298      	cmp	r0, r3
34185a3c:	d009      	beq.n	34185a52 <RCCEx_GetUARTCLKFreq+0x106>
34185a3e:	f200 8085 	bhi.w	34185b4c <RCCEx_GetUARTCLKFreq+0x200>
34185a42:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185a46:	4298      	cmp	r0, r3
34185a48:	d003      	beq.n	34185a52 <RCCEx_GetUARTCLKFreq+0x106>
34185a4a:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185a4e:	4298      	cmp	r0, r3
34185a50:	d164      	bne.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185a52:	4b4a      	ldr	r3, [pc, #296]	@ (34185b7c <RCCEx_GetUARTCLKFreq+0x230>)
34185a54:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185a58:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185a5c:	d0ca      	beq.n	341859f4 <RCCEx_GetUARTCLKFreq+0xa8>
34185a5e:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34185a62:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34185a66:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185a6a:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185a6e:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185a72:	f100 0401 	add.w	r4, r0, #1
34185a76:	d076      	beq.n	34185b66 <RCCEx_GetUARTCLKFreq+0x21a>
34185a78:	d857      	bhi.n	34185b2a <RCCEx_GetUARTCLKFreq+0x1de>
34185a7a:	2b00      	cmp	r3, #0
34185a7c:	d050      	beq.n	34185b20 <RCCEx_GetUARTCLKFreq+0x1d4>
34185a7e:	f7ff f9f9 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34185a82:	fbb0 f0f4 	udiv	r0, r0, r4
34185a86:	bd10      	pop	{r4, pc}
34185a88:	f7fd f8b4 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185a8c:	4b3b      	ldr	r3, [pc, #236]	@ (34185b7c <RCCEx_GetUARTCLKFreq+0x230>)
34185a8e:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185a90:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185a92:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185a96:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185a9a:	40d0      	lsrs	r0, r2
34185a9c:	40d8      	lsrs	r0, r3
34185a9e:	bd10      	pop	{r4, pc}
34185aa0:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185aa4:	4298      	cmp	r0, r3
34185aa6:	d008      	beq.n	34185aba <RCCEx_GetUARTCLKFreq+0x16e>
34185aa8:	d84c      	bhi.n	34185b44 <RCCEx_GetUARTCLKFreq+0x1f8>
34185aaa:	f6a3 73fc 	subw	r3, r3, #4092	@ 0xffc
34185aae:	4298      	cmp	r0, r3
34185ab0:	d003      	beq.n	34185aba <RCCEx_GetUARTCLKFreq+0x16e>
34185ab2:	f603 33fc 	addw	r3, r3, #3068	@ 0xbfc
34185ab6:	4298      	cmp	r0, r3
34185ab8:	d130      	bne.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185aba:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185abe:	f7ff bc07 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185ac2:	f5a3 4368 	sub.w	r3, r3, #59392	@ 0xe800
34185ac6:	3b04      	subs	r3, #4
34185ac8:	4298      	cmp	r0, r3
34185aca:	d008      	beq.n	34185ade <RCCEx_GetUARTCLKFreq+0x192>
34185acc:	d847      	bhi.n	34185b5e <RCCEx_GetUARTCLKFreq+0x212>
34185ace:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185ad2:	4298      	cmp	r0, r3
34185ad4:	d003      	beq.n	34185ade <RCCEx_GetUARTCLKFreq+0x192>
34185ad6:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185ada:	4298      	cmp	r0, r3
34185adc:	d11e      	bne.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185ade:	4b27      	ldr	r3, [pc, #156]	@ (34185b7c <RCCEx_GetUARTCLKFreq+0x230>)
34185ae0:	6858      	ldr	r0, [r3, #4]
34185ae2:	f010 0004 	ands.w	r0, r0, #4
34185ae6:	d085      	beq.n	341859f4 <RCCEx_GetUARTCLKFreq+0xa8>
34185ae8:	482c      	ldr	r0, [pc, #176]	@ (34185b9c <RCCEx_GetUARTCLKFreq+0x250>)
34185aea:	bd10      	pop	{r4, pc}
34185aec:	4b2c      	ldr	r3, [pc, #176]	@ (34185ba0 <RCCEx_GetUARTCLKFreq+0x254>)
34185aee:	4298      	cmp	r0, r3
34185af0:	d008      	beq.n	34185b04 <RCCEx_GetUARTCLKFreq+0x1b8>
34185af2:	d830      	bhi.n	34185b56 <RCCEx_GetUARTCLKFreq+0x20a>
34185af4:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185af8:	4298      	cmp	r0, r3
34185afa:	d003      	beq.n	34185b04 <RCCEx_GetUARTCLKFreq+0x1b8>
34185afc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185b00:	4298      	cmp	r0, r3
34185b02:	d10b      	bne.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b04:	4b1d      	ldr	r3, [pc, #116]	@ (34185b7c <RCCEx_GetUARTCLKFreq+0x230>)
34185b06:	6858      	ldr	r0, [r3, #4]
34185b08:	f3c0 0040 	ubfx	r0, r0, #1, #1
34185b0c:	03c0      	lsls	r0, r0, #15
34185b0e:	bd10      	pop	{r4, pc}
34185b10:	4b24      	ldr	r3, [pc, #144]	@ (34185ba4 <RCCEx_GetUARTCLKFreq+0x258>)
34185b12:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185b16:	4298      	cmp	r0, r3
34185b18:	f43f af44 	beq.w	341859a4 <RCCEx_GetUARTCLKFreq+0x58>
34185b1c:	2000      	movs	r0, #0
34185b1e:	bd10      	pop	{r4, pc}
34185b20:	f7ff f8ee 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34185b24:	fbb0 f0f4 	udiv	r0, r0, r4
34185b28:	bd10      	pop	{r4, pc}
34185b2a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185b2e:	d1f5      	bne.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b30:	f7ff fb14 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34185b34:	fbb0 f0f4 	udiv	r0, r0, r4
34185b38:	bd10      	pop	{r4, pc}
34185b3a:	4b1b      	ldr	r3, [pc, #108]	@ (34185ba8 <RCCEx_GetUARTCLKFreq+0x25c>)
34185b3c:	4298      	cmp	r0, r3
34185b3e:	f43f af6c 	beq.w	34185a1a <RCCEx_GetUARTCLKFreq+0xce>
34185b42:	e7eb      	b.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b44:	4b19      	ldr	r3, [pc, #100]	@ (34185bac <RCCEx_GetUARTCLKFreq+0x260>)
34185b46:	4298      	cmp	r0, r3
34185b48:	d0b7      	beq.n	34185aba <RCCEx_GetUARTCLKFreq+0x16e>
34185b4a:	e7e7      	b.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b4c:	4b18      	ldr	r3, [pc, #96]	@ (34185bb0 <RCCEx_GetUARTCLKFreq+0x264>)
34185b4e:	4298      	cmp	r0, r3
34185b50:	f43f af7f 	beq.w	34185a52 <RCCEx_GetUARTCLKFreq+0x106>
34185b54:	e7e2      	b.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b56:	4b17      	ldr	r3, [pc, #92]	@ (34185bb4 <RCCEx_GetUARTCLKFreq+0x268>)
34185b58:	4298      	cmp	r0, r3
34185b5a:	d0d3      	beq.n	34185b04 <RCCEx_GetUARTCLKFreq+0x1b8>
34185b5c:	e7de      	b.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b5e:	4b16      	ldr	r3, [pc, #88]	@ (34185bb8 <RCCEx_GetUARTCLKFreq+0x26c>)
34185b60:	4298      	cmp	r0, r3
34185b62:	d0bc      	beq.n	34185ade <RCCEx_GetUARTCLKFreq+0x192>
34185b64:	e7da      	b.n	34185b1c <RCCEx_GetUARTCLKFreq+0x1d0>
34185b66:	f7ff fa3f 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34185b6a:	fbb0 f0f4 	udiv	r0, r0, r4
34185b6e:	bd10      	pop	{r4, pc}
34185b70:	56028144 	.word	0x56028144
34185b74:	07021c30 	.word	0x07021c30
34185b78:	07050034 	.word	0x07050034
34185b7c:	56028000 	.word	0x56028000
34185b80:	07001c30 	.word	0x07001c30
34185b84:	07000034 	.word	0x07000034
34185b88:	07060034 	.word	0x07060034
34185b8c:	07061830 	.word	0x07061830
34185b90:	03d09000 	.word	0x03d09000
34185b94:	07011c30 	.word	0x07011c30
34185b98:	07021030 	.word	0x07021030
34185b9c:	003d0900 	.word	0x003d0900
34185ba0:	07041830 	.word	0x07041830
34185ba4:	07031830 	.word	0x07031830
34185ba8:	07061c30 	.word	0x07061c30
34185bac:	07011830 	.word	0x07011830
34185bb0:	07021830 	.word	0x07021830
34185bb4:	07041c30 	.word	0x07041c30
34185bb8:	07051c30 	.word	0x07051c30

34185bbc <RCCEx_GetSPICLKFreq>:
34185bbc:	b538      	push	{r3, r4, r5, lr}
34185bbe:	2307      	movs	r3, #7
34185bc0:	4ca1      	ldr	r4, [pc, #644]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185bc2:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185bc6:	f8d4 5164 	ldr.w	r5, [r4, #356]	@ 0x164
34185bca:	4093      	lsls	r3, r2
34185bcc:	402b      	ands	r3, r5
34185bce:	499f      	ldr	r1, [pc, #636]	@ (34185e4c <RCCEx_GetSPICLKFreq+0x290>)
34185bd0:	40d3      	lsrs	r3, r2
34185bd2:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185bd6:	4288      	cmp	r0, r1
34185bd8:	d060      	beq.n	34185c9c <RCCEx_GetSPICLKFreq+0xe0>
34185bda:	d81f      	bhi.n	34185c1c <RCCEx_GetSPICLKFreq+0x60>
34185bdc:	4b9c      	ldr	r3, [pc, #624]	@ (34185e50 <RCCEx_GetSPICLKFreq+0x294>)
34185bde:	4298      	cmp	r0, r3
34185be0:	f000 80a2 	beq.w	34185d28 <RCCEx_GetSPICLKFreq+0x16c>
34185be4:	d97d      	bls.n	34185ce2 <RCCEx_GetSPICLKFreq+0x126>
34185be6:	4b9b      	ldr	r3, [pc, #620]	@ (34185e54 <RCCEx_GetSPICLKFreq+0x298>)
34185be8:	4298      	cmp	r0, r3
34185bea:	f000 80bd 	beq.w	34185d68 <RCCEx_GetSPICLKFreq+0x1ac>
34185bee:	d860      	bhi.n	34185cb2 <RCCEx_GetSPICLKFreq+0xf6>
34185bf0:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
34185bf4:	4298      	cmp	r0, r3
34185bf6:	d00d      	beq.n	34185c14 <RCCEx_GetSPICLKFreq+0x58>
34185bf8:	f240 8101 	bls.w	34185dfe <RCCEx_GetSPICLKFreq+0x242>
34185bfc:	4b96      	ldr	r3, [pc, #600]	@ (34185e58 <RCCEx_GetSPICLKFreq+0x29c>)
34185bfe:	4298      	cmp	r0, r3
34185c00:	d008      	beq.n	34185c14 <RCCEx_GetSPICLKFreq+0x58>
34185c02:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185c06:	4298      	cmp	r0, r3
34185c08:	f000 80ae 	beq.w	34185d68 <RCCEx_GetSPICLKFreq+0x1ac>
34185c0c:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185c10:	4298      	cmp	r0, r3
34185c12:	d137      	bne.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185c14:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
34185c18:	f7ff bb5a 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185c1c:	4b8f      	ldr	r3, [pc, #572]	@ (34185e5c <RCCEx_GetSPICLKFreq+0x2a0>)
34185c1e:	4298      	cmp	r0, r3
34185c20:	f000 8097 	beq.w	34185d52 <RCCEx_GetSPICLKFreq+0x196>
34185c24:	d81e      	bhi.n	34185c64 <RCCEx_GetSPICLKFreq+0xa8>
34185c26:	f5a3 33fa 	sub.w	r3, r3, #128000	@ 0x1f400
34185c2a:	4298      	cmp	r0, r3
34185c2c:	d036      	beq.n	34185c9c <RCCEx_GetSPICLKFreq+0xe0>
34185c2e:	d92b      	bls.n	34185c88 <RCCEx_GetSPICLKFreq+0xcc>
34185c30:	4b8b      	ldr	r3, [pc, #556]	@ (34185e60 <RCCEx_GetSPICLKFreq+0x2a4>)
34185c32:	4298      	cmp	r0, r3
34185c34:	d00f      	beq.n	34185c56 <RCCEx_GetSPICLKFreq+0x9a>
34185c36:	f200 80d5 	bhi.w	34185de4 <RCCEx_GetSPICLKFreq+0x228>
34185c3a:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185c3e:	4298      	cmp	r0, r3
34185c40:	d009      	beq.n	34185c56 <RCCEx_GetSPICLKFreq+0x9a>
34185c42:	f200 80fc 	bhi.w	34185e3e <RCCEx_GetSPICLKFreq+0x282>
34185c46:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185c4a:	4298      	cmp	r0, r3
34185c4c:	d003      	beq.n	34185c56 <RCCEx_GetSPICLKFreq+0x9a>
34185c4e:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185c52:	4298      	cmp	r0, r3
34185c54:	d116      	bne.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185c56:	4b7c      	ldr	r3, [pc, #496]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185c58:	6858      	ldr	r0, [r3, #4]
34185c5a:	f010 0004 	ands.w	r0, r0, #4
34185c5e:	d000      	beq.n	34185c62 <RCCEx_GetSPICLKFreq+0xa6>
34185c60:	4880      	ldr	r0, [pc, #512]	@ (34185e64 <RCCEx_GetSPICLKFreq+0x2a8>)
34185c62:	bd38      	pop	{r3, r4, r5, pc}
34185c64:	4b80      	ldr	r3, [pc, #512]	@ (34185e68 <RCCEx_GetSPICLKFreq+0x2ac>)
34185c66:	4298      	cmp	r0, r3
34185c68:	d034      	beq.n	34185cd4 <RCCEx_GetSPICLKFreq+0x118>
34185c6a:	d830      	bhi.n	34185cce <RCCEx_GetSPICLKFreq+0x112>
34185c6c:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185c70:	4298      	cmp	r0, r3
34185c72:	f000 80ac 	beq.w	34185dce <RCCEx_GetSPICLKFreq+0x212>
34185c76:	d962      	bls.n	34185d3e <RCCEx_GetSPICLKFreq+0x182>
34185c78:	4b7c      	ldr	r3, [pc, #496]	@ (34185e6c <RCCEx_GetSPICLKFreq+0x2b0>)
34185c7a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185c7e:	4298      	cmp	r0, r3
34185c80:	f000 80a5 	beq.w	34185dce <RCCEx_GetSPICLKFreq+0x212>
34185c84:	2000      	movs	r0, #0
34185c86:	bd38      	pop	{r3, r4, r5, pc}
34185c88:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185c8c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185c90:	429a      	cmp	r2, r3
34185c92:	d03f      	beq.n	34185d14 <RCCEx_GetSPICLKFreq+0x158>
34185c94:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185c98:	4298      	cmp	r0, r3
34185c9a:	d1f3      	bne.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185c9c:	4b6a      	ldr	r3, [pc, #424]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185c9e:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185ca2:	f410 7080 	ands.w	r0, r0, #256	@ 0x100
34185ca6:	d0dc      	beq.n	34185c62 <RCCEx_GetSPICLKFreq+0xa6>
34185ca8:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
34185cac:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
34185cb0:	e065      	b.n	34185d7e <RCCEx_GetSPICLKFreq+0x1c2>
34185cb2:	4b6f      	ldr	r3, [pc, #444]	@ (34185e70 <RCCEx_GetSPICLKFreq+0x2b4>)
34185cb4:	4298      	cmp	r0, r3
34185cb6:	d0f1      	beq.n	34185c9c <RCCEx_GetSPICLKFreq+0xe0>
34185cb8:	f200 808b 	bhi.w	34185dd2 <RCCEx_GetSPICLKFreq+0x216>
34185cbc:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185cc0:	4298      	cmp	r0, r3
34185cc2:	d051      	beq.n	34185d68 <RCCEx_GetSPICLKFreq+0x1ac>
34185cc4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185cc8:	4298      	cmp	r0, r3
34185cca:	d0e7      	beq.n	34185c9c <RCCEx_GetSPICLKFreq+0xe0>
34185ccc:	e7da      	b.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185cce:	4b69      	ldr	r3, [pc, #420]	@ (34185e74 <RCCEx_GetSPICLKFreq+0x2b8>)
34185cd0:	4298      	cmp	r0, r3
34185cd2:	d177      	bne.n	34185dc4 <RCCEx_GetSPICLKFreq+0x208>
34185cd4:	4b5c      	ldr	r3, [pc, #368]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185cd6:	6858      	ldr	r0, [r3, #4]
34185cd8:	f010 0010 	ands.w	r0, r0, #16
34185cdc:	d0c1      	beq.n	34185c62 <RCCEx_GetSPICLKFreq+0xa6>
34185cde:	4866      	ldr	r0, [pc, #408]	@ (34185e78 <RCCEx_GetSPICLKFreq+0x2bc>)
34185ce0:	bd38      	pop	{r3, r4, r5, pc}
34185ce2:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34185ce6:	4298      	cmp	r0, r3
34185ce8:	d008      	beq.n	34185cfc <RCCEx_GetSPICLKFreq+0x140>
34185cea:	d859      	bhi.n	34185da0 <RCCEx_GetSPICLKFreq+0x1e4>
34185cec:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185cf0:	4298      	cmp	r0, r3
34185cf2:	d05b      	beq.n	34185dac <RCCEx_GetSPICLKFreq+0x1f0>
34185cf4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185cf8:	4298      	cmp	r0, r3
34185cfa:	d1c3      	bne.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185cfc:	f7fc ff7a 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185d00:	4b51      	ldr	r3, [pc, #324]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185d02:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185d04:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185d06:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185d0a:	f003 0307 	and.w	r3, r3, #7
34185d0e:	40d0      	lsrs	r0, r2
34185d10:	40d8      	lsrs	r0, r3
34185d12:	bd38      	pop	{r3, r4, r5, pc}
34185d14:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34185d18:	f410 5000 	ands.w	r0, r0, #8192	@ 0x2000
34185d1c:	d0a1      	beq.n	34185c62 <RCCEx_GetSPICLKFreq+0xa6>
34185d1e:	f8d4 00f8 	ldr.w	r0, [r4, #248]	@ 0xf8
34185d22:	f8d4 30f8 	ldr.w	r3, [r4, #248]	@ 0xf8
34185d26:	e02a      	b.n	34185d7e <RCCEx_GetSPICLKFreq+0x1c2>
34185d28:	f7fc ff64 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185d2c:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34185d2e:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34185d30:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185d34:	40d0      	lsrs	r0, r2
34185d36:	f3c3 3302 	ubfx	r3, r3, #12, #3
34185d3a:	40d8      	lsrs	r0, r3
34185d3c:	bd38      	pop	{r3, r4, r5, pc}
34185d3e:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
34185d42:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34185d46:	429a      	cmp	r2, r3
34185d48:	d003      	beq.n	34185d52 <RCCEx_GetSPICLKFreq+0x196>
34185d4a:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34185d4e:	4298      	cmp	r0, r3
34185d50:	d198      	bne.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185d52:	4b3d      	ldr	r3, [pc, #244]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185d54:	6858      	ldr	r0, [r3, #4]
34185d56:	f010 0008 	ands.w	r0, r0, #8
34185d5a:	d082      	beq.n	34185c62 <RCCEx_GetSPICLKFreq+0xa6>
34185d5c:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185d5e:	4847      	ldr	r0, [pc, #284]	@ (34185e7c <RCCEx_GetSPICLKFreq+0x2c0>)
34185d60:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185d64:	40d8      	lsrs	r0, r3
34185d66:	bd38      	pop	{r3, r4, r5, pc}
34185d68:	4b37      	ldr	r3, [pc, #220]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185d6a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185d6e:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185d72:	f43f af76 	beq.w	34185c62 <RCCEx_GetSPICLKFreq+0xa6>
34185d76:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185d7a:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185d7e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185d82:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185d86:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185d8a:	f100 0401 	add.w	r4, r0, #1
34185d8e:	d04c      	beq.n	34185e2a <RCCEx_GetSPICLKFreq+0x26e>
34185d90:	d842      	bhi.n	34185e18 <RCCEx_GetSPICLKFreq+0x25c>
34185d92:	2b00      	cmp	r3, #0
34185d94:	d04e      	beq.n	34185e34 <RCCEx_GetSPICLKFreq+0x278>
34185d96:	f7ff f86d 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34185d9a:	fbb0 f0f4 	udiv	r0, r0, r4
34185d9e:	bd38      	pop	{r3, r4, r5, pc}
34185da0:	4b37      	ldr	r3, [pc, #220]	@ (34185e80 <RCCEx_GetSPICLKFreq+0x2c4>)
34185da2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34185da6:	4298      	cmp	r0, r3
34185da8:	f47f af6c 	bne.w	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185dac:	f7fc ff22 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185db0:	4b25      	ldr	r3, [pc, #148]	@ (34185e48 <RCCEx_GetSPICLKFreq+0x28c>)
34185db2:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185db4:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185db6:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185dba:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185dbe:	40d0      	lsrs	r0, r2
34185dc0:	40d8      	lsrs	r0, r3
34185dc2:	bd38      	pop	{r3, r4, r5, pc}
34185dc4:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185dc8:	4298      	cmp	r0, r3
34185dca:	f47f af5b 	bne.w	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185dce:	482d      	ldr	r0, [pc, #180]	@ (34185e84 <RCCEx_GetSPICLKFreq+0x2c8>)
34185dd0:	bd38      	pop	{r3, r4, r5, pc}
34185dd2:	4b2d      	ldr	r3, [pc, #180]	@ (34185e88 <RCCEx_GetSPICLKFreq+0x2cc>)
34185dd4:	4298      	cmp	r0, r3
34185dd6:	d0c7      	beq.n	34185d68 <RCCEx_GetSPICLKFreq+0x1ac>
34185dd8:	f503 436c 	add.w	r3, r3, #60416	@ 0xec00
34185ddc:	4298      	cmp	r0, r3
34185dde:	f43f af5d 	beq.w	34185c9c <RCCEx_GetSPICLKFreq+0xe0>
34185de2:	e74f      	b.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185de4:	4b29      	ldr	r3, [pc, #164]	@ (34185e8c <RCCEx_GetSPICLKFreq+0x2d0>)
34185de6:	4298      	cmp	r0, r3
34185de8:	d0b3      	beq.n	34185d52 <RCCEx_GetSPICLKFreq+0x196>
34185dea:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185dee:	4298      	cmp	r0, r3
34185df0:	d0af      	beq.n	34185d52 <RCCEx_GetSPICLKFreq+0x196>
34185df2:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
34185df6:	4298      	cmp	r0, r3
34185df8:	f43f af2d 	beq.w	34185c56 <RCCEx_GetSPICLKFreq+0x9a>
34185dfc:	e742      	b.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185dfe:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
34185e02:	4298      	cmp	r0, r3
34185e04:	f43f af06 	beq.w	34185c14 <RCCEx_GetSPICLKFreq+0x58>
34185e08:	f5a3 6380 	sub.w	r3, r3, #1024	@ 0x400
34185e0c:	f420 6000 	bic.w	r0, r0, #2048	@ 0x800
34185e10:	4298      	cmp	r0, r3
34185e12:	f47f af37 	bne.w	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185e16:	e6fd      	b.n	34185c14 <RCCEx_GetSPICLKFreq+0x58>
34185e18:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185e1c:	f47f af32 	bne.w	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185e20:	f7ff f99c 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34185e24:	fbb0 f0f4 	udiv	r0, r0, r4
34185e28:	bd38      	pop	{r3, r4, r5, pc}
34185e2a:	f7ff f8dd 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34185e2e:	fbb0 f0f4 	udiv	r0, r0, r4
34185e32:	bd38      	pop	{r3, r4, r5, pc}
34185e34:	f7fe ff64 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34185e38:	fbb0 f0f4 	udiv	r0, r0, r4
34185e3c:	bd38      	pop	{r3, r4, r5, pc}
34185e3e:	4b14      	ldr	r3, [pc, #80]	@ (34185e90 <RCCEx_GetSPICLKFreq+0x2d4>)
34185e40:	4298      	cmp	r0, r3
34185e42:	f43f af08 	beq.w	34185c56 <RCCEx_GetSPICLKFreq+0x9a>
34185e46:	e71d      	b.n	34185c84 <RCCEx_GetSPICLKFreq+0xc8>
34185e48:	56028000 	.word	0x56028000
34185e4c:	07030820 	.word	0x07030820
34185e50:	07001820 	.word	0x07001820
34185e54:	07020820 	.word	0x07020820
34185e58:	07011820 	.word	0x07011820
34185e5c:	07050c20 	.word	0x07050c20
34185e60:	07041420 	.word	0x07041420
34185e64:	003d0900 	.word	0x003d0900
34185e68:	07061020 	.word	0x07061020
34185e6c:	07060820 	.word	0x07060820
34185e70:	07021420 	.word	0x07021420
34185e74:	07061420 	.word	0x07061420
34185e78:	02dc6c00 	.word	0x02dc6c00
34185e7c:	03d09000 	.word	0x03d09000
34185e80:	07001020 	.word	0x07001020
34185e84:	00bb8000 	.word	0x00bb8000
34185e88:	07021820 	.word	0x07021820
34185e8c:	07050420 	.word	0x07050420
34185e90:	07041020 	.word	0x07041020

34185e94 <RCCEx_GetSAICLKFreq>:
34185e94:	2307      	movs	r3, #7
34185e96:	4a55      	ldr	r2, [pc, #340]	@ (34185fec <RCCEx_GetSAICLKFreq+0x158>)
34185e98:	b510      	push	{r4, lr}
34185e9a:	f8d2 415c 	ldr.w	r4, [r2, #348]	@ 0x15c
34185e9e:	f3c0 2204 	ubfx	r2, r0, #8, #5
34185ea2:	4093      	lsls	r3, r2
34185ea4:	4023      	ands	r3, r4
34185ea6:	4952      	ldr	r1, [pc, #328]	@ (34185ff0 <RCCEx_GetSAICLKFreq+0x15c>)
34185ea8:	40d3      	lsrs	r3, r2
34185eaa:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34185eae:	4288      	cmp	r0, r1
34185eb0:	d03a      	beq.n	34185f28 <RCCEx_GetSAICLKFreq+0x94>
34185eb2:	d81c      	bhi.n	34185eee <RCCEx_GetSAICLKFreq+0x5a>
34185eb4:	4b4f      	ldr	r3, [pc, #316]	@ (34185ff4 <RCCEx_GetSAICLKFreq+0x160>)
34185eb6:	4298      	cmp	r0, r3
34185eb8:	d04f      	beq.n	34185f5a <RCCEx_GetSAICLKFreq+0xc6>
34185eba:	d843      	bhi.n	34185f44 <RCCEx_GetSAICLKFreq+0xb0>
34185ebc:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185ec0:	4298      	cmp	r0, r3
34185ec2:	d03b      	beq.n	34185f3c <RCCEx_GetSAICLKFreq+0xa8>
34185ec4:	d837      	bhi.n	34185f36 <RCCEx_GetSAICLKFreq+0xa2>
34185ec6:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185eca:	4298      	cmp	r0, r3
34185ecc:	d003      	beq.n	34185ed6 <RCCEx_GetSAICLKFreq+0x42>
34185ece:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185ed2:	4298      	cmp	r0, r3
34185ed4:	d15b      	bne.n	34185f8e <RCCEx_GetSAICLKFreq+0xfa>
34185ed6:	f7fc fe8d 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34185eda:	4b44      	ldr	r3, [pc, #272]	@ (34185fec <RCCEx_GetSAICLKFreq+0x158>)
34185edc:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34185ede:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34185ee0:	f3c2 5202 	ubfx	r2, r2, #20, #3
34185ee4:	f3c3 1302 	ubfx	r3, r3, #4, #3
34185ee8:	40d0      	lsrs	r0, r2
34185eea:	40d8      	lsrs	r0, r3
34185eec:	bd10      	pop	{r4, pc}
34185eee:	4b42      	ldr	r3, [pc, #264]	@ (34185ff8 <RCCEx_GetSAICLKFreq+0x164>)
34185ef0:	4298      	cmp	r0, r3
34185ef2:	d00b      	beq.n	34185f0c <RCCEx_GetSAICLKFreq+0x78>
34185ef4:	d90c      	bls.n	34185f10 <RCCEx_GetSAICLKFreq+0x7c>
34185ef6:	4b41      	ldr	r3, [pc, #260]	@ (34185ffc <RCCEx_GetSAICLKFreq+0x168>)
34185ef8:	4298      	cmp	r0, r3
34185efa:	d055      	beq.n	34185fa8 <RCCEx_GetSAICLKFreq+0x114>
34185efc:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f00:	4298      	cmp	r0, r3
34185f02:	d051      	beq.n	34185fa8 <RCCEx_GetSAICLKFreq+0x114>
34185f04:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f08:	4298      	cmp	r0, r3
34185f0a:	d140      	bne.n	34185f8e <RCCEx_GetSAICLKFreq+0xfa>
34185f0c:	483c      	ldr	r0, [pc, #240]	@ (34186000 <RCCEx_GetSAICLKFreq+0x16c>)
34185f0e:	bd10      	pop	{r4, pc}
34185f10:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f14:	4298      	cmp	r0, r3
34185f16:	d04b      	beq.n	34185fb0 <RCCEx_GetSAICLKFreq+0x11c>
34185f18:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f1c:	4298      	cmp	r0, r3
34185f1e:	d047      	beq.n	34185fb0 <RCCEx_GetSAICLKFreq+0x11c>
34185f20:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f24:	4298      	cmp	r0, r3
34185f26:	d132      	bne.n	34185f8e <RCCEx_GetSAICLKFreq+0xfa>
34185f28:	4b30      	ldr	r3, [pc, #192]	@ (34185fec <RCCEx_GetSAICLKFreq+0x158>)
34185f2a:	6858      	ldr	r0, [r3, #4]
34185f2c:	f010 0004 	ands.w	r0, r0, #4
34185f30:	d0dc      	beq.n	34185eec <RCCEx_GetSAICLKFreq+0x58>
34185f32:	4834      	ldr	r0, [pc, #208]	@ (34186004 <RCCEx_GetSAICLKFreq+0x170>)
34185f34:	bd10      	pop	{r4, pc}
34185f36:	4b34      	ldr	r3, [pc, #208]	@ (34186008 <RCCEx_GetSAICLKFreq+0x174>)
34185f38:	4298      	cmp	r0, r3
34185f3a:	d128      	bne.n	34185f8e <RCCEx_GetSAICLKFreq+0xfa>
34185f3c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185f40:	f7ff b9c6 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
34185f44:	4b31      	ldr	r3, [pc, #196]	@ (3418600c <RCCEx_GetSAICLKFreq+0x178>)
34185f46:	4298      	cmp	r0, r3
34185f48:	d023      	beq.n	34185f92 <RCCEx_GetSAICLKFreq+0xfe>
34185f4a:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34185f4e:	4298      	cmp	r0, r3
34185f50:	d01f      	beq.n	34185f92 <RCCEx_GetSAICLKFreq+0xfe>
34185f52:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34185f56:	4298      	cmp	r0, r3
34185f58:	d119      	bne.n	34185f8e <RCCEx_GetSAICLKFreq+0xfa>
34185f5a:	4b24      	ldr	r3, [pc, #144]	@ (34185fec <RCCEx_GetSAICLKFreq+0x158>)
34185f5c:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185f60:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
34185f64:	d0c2      	beq.n	34185eec <RCCEx_GetSAICLKFreq+0x58>
34185f66:	f8d3 00dc 	ldr.w	r0, [r3, #220]	@ 0xdc
34185f6a:	f8d3 30dc 	ldr.w	r3, [r3, #220]	@ 0xdc
34185f6e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34185f72:	f3c0 4007 	ubfx	r0, r0, #16, #8
34185f76:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34185f7a:	f100 0401 	add.w	r4, r0, #1
34185f7e:	d02f      	beq.n	34185fe0 <RCCEx_GetSAICLKFreq+0x14c>
34185f80:	d826      	bhi.n	34185fd0 <RCCEx_GetSAICLKFreq+0x13c>
34185f82:	b303      	cbz	r3, 34185fc6 <RCCEx_GetSAICLKFreq+0x132>
34185f84:	f7fe ff76 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34185f88:	fbb0 f0f4 	udiv	r0, r0, r4
34185f8c:	bd10      	pop	{r4, pc}
34185f8e:	2000      	movs	r0, #0
34185f90:	bd10      	pop	{r4, pc}
34185f92:	4b16      	ldr	r3, [pc, #88]	@ (34185fec <RCCEx_GetSAICLKFreq+0x158>)
34185f94:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
34185f98:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
34185f9c:	d0a6      	beq.n	34185eec <RCCEx_GetSAICLKFreq+0x58>
34185f9e:	f8d3 00e0 	ldr.w	r0, [r3, #224]	@ 0xe0
34185fa2:	f8d3 30e0 	ldr.w	r3, [r3, #224]	@ 0xe0
34185fa6:	e7e2      	b.n	34185f6e <RCCEx_GetSAICLKFreq+0xda>
34185fa8:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34185fac:	f7ff ba20 	b.w	341853f0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34185fb0:	4b0e      	ldr	r3, [pc, #56]	@ (34185fec <RCCEx_GetSAICLKFreq+0x158>)
34185fb2:	6858      	ldr	r0, [r3, #4]
34185fb4:	f010 0008 	ands.w	r0, r0, #8
34185fb8:	d098      	beq.n	34185eec <RCCEx_GetSAICLKFreq+0x58>
34185fba:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34185fbc:	4814      	ldr	r0, [pc, #80]	@ (34186010 <RCCEx_GetSAICLKFreq+0x17c>)
34185fbe:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34185fc2:	40d8      	lsrs	r0, r3
34185fc4:	bd10      	pop	{r4, pc}
34185fc6:	f7fe fe9b 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34185fca:	fbb0 f0f4 	udiv	r0, r0, r4
34185fce:	bd10      	pop	{r4, pc}
34185fd0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34185fd4:	d1db      	bne.n	34185f8e <RCCEx_GetSAICLKFreq+0xfa>
34185fd6:	f7ff f8c1 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34185fda:	fbb0 f0f4 	udiv	r0, r0, r4
34185fde:	bd10      	pop	{r4, pc}
34185fe0:	f7ff f802 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34185fe4:	fbb0 f0f4 	udiv	r0, r0, r4
34185fe8:	bd10      	pop	{r4, pc}
34185fea:	bf00      	nop
34185fec:	56028000 	.word	0x56028000
34185ff0:	07041418 	.word	0x07041418
34185ff4:	07021418 	.word	0x07021418
34185ff8:	07061418 	.word	0x07061418
34185ffc:	07071418 	.word	0x07071418
34186000:	00bb8000 	.word	0x00bb8000
34186004:	003d0900 	.word	0x003d0900
34186008:	07011818 	.word	0x07011818
3418600c:	07031418 	.word	0x07031418
34186010:	03d09000 	.word	0x03d09000

34186014 <RCCEx_GetI3CCLKFreq>:
34186014:	b538      	push	{r3, r4, r5, lr}
34186016:	2307      	movs	r3, #7
34186018:	4a46      	ldr	r2, [pc, #280]	@ (34186134 <RCCEx_GetI3CCLKFreq+0x120>)
3418601a:	f3c0 2104 	ubfx	r1, r0, #8, #5
3418601e:	f8d2 5150 	ldr.w	r5, [r2, #336]	@ 0x150
34186022:	408b      	lsls	r3, r1
34186024:	402b      	ands	r3, r5
34186026:	4c44      	ldr	r4, [pc, #272]	@ (34186138 <RCCEx_GetI3CCLKFreq+0x124>)
34186028:	40cb      	lsrs	r3, r1
3418602a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418602e:	42a0      	cmp	r0, r4
34186030:	d062      	beq.n	341860f8 <RCCEx_GetI3CCLKFreq+0xe4>
34186032:	d81b      	bhi.n	3418606c <RCCEx_GetI3CCLKFreq+0x58>
34186034:	4b41      	ldr	r3, [pc, #260]	@ (3418613c <RCCEx_GetI3CCLKFreq+0x128>)
34186036:	4298      	cmp	r0, r3
34186038:	d05a      	beq.n	341860f0 <RCCEx_GetI3CCLKFreq+0xdc>
3418603a:	d831      	bhi.n	341860a0 <RCCEx_GetI3CCLKFreq+0x8c>
3418603c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186040:	4298      	cmp	r0, r3
34186042:	d007      	beq.n	34186054 <RCCEx_GetI3CCLKFreq+0x40>
34186044:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
34186048:	4298      	cmp	r0, r3
3418604a:	d051      	beq.n	341860f0 <RCCEx_GetI3CCLKFreq+0xdc>
3418604c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186050:	4298      	cmp	r0, r3
34186052:	d114      	bne.n	3418607e <RCCEx_GetI3CCLKFreq+0x6a>
34186054:	f7fc fdce 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186058:	4b36      	ldr	r3, [pc, #216]	@ (34186134 <RCCEx_GetI3CCLKFreq+0x120>)
3418605a:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418605c:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418605e:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186062:	f003 0307 	and.w	r3, r3, #7
34186066:	40d0      	lsrs	r0, r2
34186068:	40d8      	lsrs	r0, r3
3418606a:	bd38      	pop	{r3, r4, r5, pc}
3418606c:	4b34      	ldr	r3, [pc, #208]	@ (34186140 <RCCEx_GetI3CCLKFreq+0x12c>)
3418606e:	4298      	cmp	r0, r3
34186070:	d00f      	beq.n	34186092 <RCCEx_GetI3CCLKFreq+0x7e>
34186072:	d906      	bls.n	34186082 <RCCEx_GetI3CCLKFreq+0x6e>
34186074:	4b33      	ldr	r3, [pc, #204]	@ (34186144 <RCCEx_GetI3CCLKFreq+0x130>)
34186076:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418607a:	4298      	cmp	r0, r3
3418607c:	d02e      	beq.n	341860dc <RCCEx_GetI3CCLKFreq+0xc8>
3418607e:	2000      	movs	r0, #0
34186080:	bd38      	pop	{r3, r4, r5, pc}
34186082:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186086:	4298      	cmp	r0, r3
34186088:	d036      	beq.n	341860f8 <RCCEx_GetI3CCLKFreq+0xe4>
3418608a:	f503 437c 	add.w	r3, r3, #64512	@ 0xfc00
3418608e:	4298      	cmp	r0, r3
34186090:	d1f5      	bne.n	3418607e <RCCEx_GetI3CCLKFreq+0x6a>
34186092:	4b28      	ldr	r3, [pc, #160]	@ (34186134 <RCCEx_GetI3CCLKFreq+0x120>)
34186094:	6858      	ldr	r0, [r3, #4]
34186096:	f010 0004 	ands.w	r0, r0, #4
3418609a:	bf18      	it	ne
3418609c:	482a      	ldrne	r0, [pc, #168]	@ (34186148 <RCCEx_GetI3CCLKFreq+0x134>)
3418609e:	bd38      	pop	{r3, r4, r5, pc}
341860a0:	4b2a      	ldr	r3, [pc, #168]	@ (3418614c <RCCEx_GetI3CCLKFreq+0x138>)
341860a2:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341860a6:	4298      	cmp	r0, r3
341860a8:	d1e9      	bne.n	3418607e <RCCEx_GetI3CCLKFreq+0x6a>
341860aa:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
341860ae:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
341860b2:	d0da      	beq.n	3418606a <RCCEx_GetI3CCLKFreq+0x56>
341860b4:	f8d2 00e8 	ldr.w	r0, [r2, #232]	@ 0xe8
341860b8:	f8d2 30e8 	ldr.w	r3, [r2, #232]	@ 0xe8
341860bc:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341860c0:	f3c0 4007 	ubfx	r0, r0, #16, #8
341860c4:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341860c8:	f100 0401 	add.w	r4, r0, #1
341860cc:	d02c      	beq.n	34186128 <RCCEx_GetI3CCLKFreq+0x114>
341860ce:	d823      	bhi.n	34186118 <RCCEx_GetI3CCLKFreq+0x104>
341860d0:	b1eb      	cbz	r3, 3418610e <RCCEx_GetI3CCLKFreq+0xfa>
341860d2:	f7fe fecf 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
341860d6:	fbb0 f0f4 	udiv	r0, r0, r4
341860da:	bd38      	pop	{r3, r4, r5, pc}
341860dc:	6850      	ldr	r0, [r2, #4]
341860de:	f010 0008 	ands.w	r0, r0, #8
341860e2:	d0c2      	beq.n	3418606a <RCCEx_GetI3CCLKFreq+0x56>
341860e4:	6c93      	ldr	r3, [r2, #72]	@ 0x48
341860e6:	481a      	ldr	r0, [pc, #104]	@ (34186150 <RCCEx_GetI3CCLKFreq+0x13c>)
341860e8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341860ec:	40d8      	lsrs	r0, r3
341860ee:	bd38      	pop	{r3, r4, r5, pc}
341860f0:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341860f4:	f7ff b8ec 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
341860f8:	4b0e      	ldr	r3, [pc, #56]	@ (34186134 <RCCEx_GetI3CCLKFreq+0x120>)
341860fa:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341860fe:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186102:	d0b2      	beq.n	3418606a <RCCEx_GetI3CCLKFreq+0x56>
34186104:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186108:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
3418610c:	e7d6      	b.n	341860bc <RCCEx_GetI3CCLKFreq+0xa8>
3418610e:	f7fe fdf7 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34186112:	fbb0 f0f4 	udiv	r0, r0, r4
34186116:	bd38      	pop	{r3, r4, r5, pc}
34186118:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418611c:	d1af      	bne.n	3418607e <RCCEx_GetI3CCLKFreq+0x6a>
3418611e:	f7ff f81d 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34186122:	fbb0 f0f4 	udiv	r0, r0, r4
34186126:	bd38      	pop	{r3, r4, r5, pc}
34186128:	f7fe ff5e 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
3418612c:	fbb0 f0f4 	udiv	r0, r0, r4
34186130:	bd38      	pop	{r3, r4, r5, pc}
34186132:	bf00      	nop
34186134:	56028000 	.word	0x56028000
34186138:	0703100c 	.word	0x0703100c
3418613c:	0701140c 	.word	0x0701140c
34186140:	0704140c 	.word	0x0704140c
34186144:	0705100c 	.word	0x0705100c
34186148:	003d0900 	.word	0x003d0900
3418614c:	0702100c 	.word	0x0702100c
34186150:	03d09000 	.word	0x03d09000

34186154 <RCCEx_GetSDMMCCLKFreq>:
34186154:	b538      	push	{r3, r4, r5, lr}
34186156:	2303      	movs	r3, #3
34186158:	4c33      	ldr	r4, [pc, #204]	@ (34186228 <RCCEx_GetSDMMCCLKFreq+0xd4>)
3418615a:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418615e:	f8d4 5160 	ldr.w	r5, [r4, #352]	@ 0x160
34186162:	4093      	lsls	r3, r2
34186164:	402b      	ands	r3, r5
34186166:	4931      	ldr	r1, [pc, #196]	@ (3418622c <RCCEx_GetSDMMCCLKFreq+0xd8>)
34186168:	40d3      	lsrs	r3, r2
3418616a:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
3418616e:	4288      	cmp	r0, r1
34186170:	d015      	beq.n	3418619e <RCCEx_GetSDMMCCLKFreq+0x4a>
34186172:	d80b      	bhi.n	3418618c <RCCEx_GetSDMMCCLKFreq+0x38>
34186174:	4b2e      	ldr	r3, [pc, #184]	@ (34186230 <RCCEx_GetSDMMCCLKFreq+0xdc>)
34186176:	4298      	cmp	r0, r3
34186178:	d026      	beq.n	341861c8 <RCCEx_GetSDMMCCLKFreq+0x74>
3418617a:	d822      	bhi.n	341861c2 <RCCEx_GetSDMMCCLKFreq+0x6e>
3418617c:	f5a3 3380 	sub.w	r3, r3, #65536	@ 0x10000
34186180:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186184:	4298      	cmp	r0, r3
34186186:	d015      	beq.n	341861b4 <RCCEx_GetSDMMCCLKFreq+0x60>
34186188:	2000      	movs	r0, #0
3418618a:	bd38      	pop	{r3, r4, r5, pc}
3418618c:	4b29      	ldr	r3, [pc, #164]	@ (34186234 <RCCEx_GetSDMMCCLKFreq+0xe0>)
3418618e:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186192:	429a      	cmp	r2, r3
34186194:	d01c      	beq.n	341861d0 <RCCEx_GetSDMMCCLKFreq+0x7c>
34186196:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
3418619a:	4298      	cmp	r0, r3
3418619c:	d1f4      	bne.n	34186188 <RCCEx_GetSDMMCCLKFreq+0x34>
3418619e:	4b22      	ldr	r3, [pc, #136]	@ (34186228 <RCCEx_GetSDMMCCLKFreq+0xd4>)
341861a0:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341861a4:	f010 0008 	ands.w	r0, r0, #8
341861a8:	d0ef      	beq.n	3418618a <RCCEx_GetSDMMCCLKFreq+0x36>
341861aa:	f8d3 00d0 	ldr.w	r0, [r3, #208]	@ 0xd0
341861ae:	f8d3 30d0 	ldr.w	r3, [r3, #208]	@ 0xd0
341861b2:	e016      	b.n	341861e2 <RCCEx_GetSDMMCCLKFreq+0x8e>
341861b4:	f7fc fd1e 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
341861b8:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341861ba:	f3c3 5302 	ubfx	r3, r3, #20, #3
341861be:	40d8      	lsrs	r0, r3
341861c0:	bd38      	pop	{r3, r4, r5, pc}
341861c2:	4b1d      	ldr	r3, [pc, #116]	@ (34186238 <RCCEx_GetSDMMCCLKFreq+0xe4>)
341861c4:	4298      	cmp	r0, r3
341861c6:	d1df      	bne.n	34186188 <RCCEx_GetSDMMCCLKFreq+0x34>
341861c8:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341861cc:	f7ff b880 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
341861d0:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341861d4:	f010 0010 	ands.w	r0, r0, #16
341861d8:	d0d7      	beq.n	3418618a <RCCEx_GetSDMMCCLKFreq+0x36>
341861da:	f8d4 00d4 	ldr.w	r0, [r4, #212]	@ 0xd4
341861de:	f8d4 30d4 	ldr.w	r3, [r4, #212]	@ 0xd4
341861e2:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341861e6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341861ea:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341861ee:	f100 0401 	add.w	r4, r0, #1
341861f2:	d013      	beq.n	3418621c <RCCEx_GetSDMMCCLKFreq+0xc8>
341861f4:	d805      	bhi.n	34186202 <RCCEx_GetSDMMCCLKFreq+0xae>
341861f6:	b163      	cbz	r3, 34186212 <RCCEx_GetSDMMCCLKFreq+0xbe>
341861f8:	f7fe fe3c 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
341861fc:	fbb0 f0f4 	udiv	r0, r0, r4
34186200:	bd38      	pop	{r3, r4, r5, pc}
34186202:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186206:	d1bf      	bne.n	34186188 <RCCEx_GetSDMMCCLKFreq+0x34>
34186208:	f7fe ffa8 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
3418620c:	fbb0 f0f4 	udiv	r0, r0, r4
34186210:	bd38      	pop	{r3, r4, r5, pc}
34186212:	f7fe fd75 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34186216:	fbb0 f0f4 	udiv	r0, r0, r4
3418621a:	bd38      	pop	{r3, r4, r5, pc}
3418621c:	f7fe fee4 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34186220:	fbb0 f0f4 	udiv	r0, r0, r4
34186224:	bd38      	pop	{r3, r4, r5, pc}
34186226:	bf00      	nop
34186228:	56028000 	.word	0x56028000
3418622c:	0302001c 	.word	0x0302001c
34186230:	0301001c 	.word	0x0301001c
34186234:	0303001c 	.word	0x0303001c
34186238:	0301041c 	.word	0x0301041c

3418623c <RCCEx_GetI2CCLKFreq>:
3418623c:	2307      	movs	r3, #7
3418623e:	4a5f      	ldr	r2, [pc, #380]	@ (341863bc <RCCEx_GetI2CCLKFreq+0x180>)
34186240:	b510      	push	{r4, lr}
34186242:	f8d2 4150 	ldr.w	r4, [r2, #336]	@ 0x150
34186246:	f3c0 2204 	ubfx	r2, r0, #8, #5
3418624a:	4093      	lsls	r3, r2
3418624c:	4023      	ands	r3, r4
3418624e:	495c      	ldr	r1, [pc, #368]	@ (341863c0 <RCCEx_GetI2CCLKFreq+0x184>)
34186250:	40d3      	lsrs	r3, r2
34186252:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186256:	4288      	cmp	r0, r1
34186258:	d026      	beq.n	341862a8 <RCCEx_GetI2CCLKFreq+0x6c>
3418625a:	d814      	bhi.n	34186286 <RCCEx_GetI2CCLKFreq+0x4a>
3418625c:	4b59      	ldr	r3, [pc, #356]	@ (341863c4 <RCCEx_GetI2CCLKFreq+0x188>)
3418625e:	4298      	cmp	r0, r3
34186260:	d06f      	beq.n	34186342 <RCCEx_GetI2CCLKFreq+0x106>
34186262:	d843      	bhi.n	341862ec <RCCEx_GetI2CCLKFreq+0xb0>
34186264:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186268:	4298      	cmp	r0, r3
3418626a:	d07a      	beq.n	34186362 <RCCEx_GetI2CCLKFreq+0x126>
3418626c:	d864      	bhi.n	34186338 <RCCEx_GetI2CCLKFreq+0xfc>
3418626e:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186272:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186276:	429a      	cmp	r2, r3
34186278:	d073      	beq.n	34186362 <RCCEx_GetI2CCLKFreq+0x126>
3418627a:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
3418627e:	4298      	cmp	r0, r3
34186280:	d06f      	beq.n	34186362 <RCCEx_GetI2CCLKFreq+0x126>
34186282:	2000      	movs	r0, #0
34186284:	bd10      	pop	{r4, pc}
34186286:	4b50      	ldr	r3, [pc, #320]	@ (341863c8 <RCCEx_GetI2CCLKFreq+0x18c>)
34186288:	4298      	cmp	r0, r3
3418628a:	d063      	beq.n	34186354 <RCCEx_GetI2CCLKFreq+0x118>
3418628c:	d817      	bhi.n	341862be <RCCEx_GetI2CCLKFreq+0x82>
3418628e:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186292:	4298      	cmp	r0, r3
34186294:	d008      	beq.n	341862a8 <RCCEx_GetI2CCLKFreq+0x6c>
34186296:	d858      	bhi.n	3418634a <RCCEx_GetI2CCLKFreq+0x10e>
34186298:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418629c:	4298      	cmp	r0, r3
3418629e:	d003      	beq.n	341862a8 <RCCEx_GetI2CCLKFreq+0x6c>
341862a0:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341862a4:	4298      	cmp	r0, r3
341862a6:	d1ec      	bne.n	34186282 <RCCEx_GetI2CCLKFreq+0x46>
341862a8:	4b44      	ldr	r3, [pc, #272]	@ (341863bc <RCCEx_GetI2CCLKFreq+0x180>)
341862aa:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
341862ae:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
341862b2:	d0e7      	beq.n	34186284 <RCCEx_GetI2CCLKFreq+0x48>
341862b4:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
341862b8:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
341862bc:	e02c      	b.n	34186318 <RCCEx_GetI2CCLKFreq+0xdc>
341862be:	4b43      	ldr	r3, [pc, #268]	@ (341863cc <RCCEx_GetI2CCLKFreq+0x190>)
341862c0:	4298      	cmp	r0, r3
341862c2:	d008      	beq.n	341862d6 <RCCEx_GetI2CCLKFreq+0x9a>
341862c4:	d859      	bhi.n	3418637a <RCCEx_GetI2CCLKFreq+0x13e>
341862c6:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
341862ca:	4298      	cmp	r0, r3
341862cc:	d042      	beq.n	34186354 <RCCEx_GetI2CCLKFreq+0x118>
341862ce:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
341862d2:	4298      	cmp	r0, r3
341862d4:	d1d5      	bne.n	34186282 <RCCEx_GetI2CCLKFreq+0x46>
341862d6:	4b39      	ldr	r3, [pc, #228]	@ (341863bc <RCCEx_GetI2CCLKFreq+0x180>)
341862d8:	6858      	ldr	r0, [r3, #4]
341862da:	f010 0008 	ands.w	r0, r0, #8
341862de:	d0d1      	beq.n	34186284 <RCCEx_GetI2CCLKFreq+0x48>
341862e0:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341862e2:	483b      	ldr	r0, [pc, #236]	@ (341863d0 <RCCEx_GetI2CCLKFreq+0x194>)
341862e4:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341862e8:	40d8      	lsrs	r0, r3
341862ea:	bd10      	pop	{r4, pc}
341862ec:	4b39      	ldr	r3, [pc, #228]	@ (341863d4 <RCCEx_GetI2CCLKFreq+0x198>)
341862ee:	4298      	cmp	r0, r3
341862f0:	d008      	beq.n	34186304 <RCCEx_GetI2CCLKFreq+0xc8>
341862f2:	d849      	bhi.n	34186388 <RCCEx_GetI2CCLKFreq+0x14c>
341862f4:	f5a3 4378 	sub.w	r3, r3, #63488	@ 0xf800
341862f8:	4298      	cmp	r0, r3
341862fa:	d022      	beq.n	34186342 <RCCEx_GetI2CCLKFreq+0x106>
341862fc:	f503 4374 	add.w	r3, r3, #62464	@ 0xf400
34186300:	4298      	cmp	r0, r3
34186302:	d1be      	bne.n	34186282 <RCCEx_GetI2CCLKFreq+0x46>
34186304:	4b2d      	ldr	r3, [pc, #180]	@ (341863bc <RCCEx_GetI2CCLKFreq+0x180>)
34186306:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418630a:	f410 7000 	ands.w	r0, r0, #512	@ 0x200
3418630e:	d0b9      	beq.n	34186284 <RCCEx_GetI2CCLKFreq+0x48>
34186310:	f8d3 00e8 	ldr.w	r0, [r3, #232]	@ 0xe8
34186314:	f8d3 30e8 	ldr.w	r3, [r3, #232]	@ 0xe8
34186318:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418631c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186320:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186324:	f100 0401 	add.w	r4, r0, #1
34186328:	d043      	beq.n	341863b2 <RCCEx_GetI2CCLKFreq+0x176>
3418632a:	d839      	bhi.n	341863a0 <RCCEx_GetI2CCLKFreq+0x164>
3418632c:	b39b      	cbz	r3, 34186396 <RCCEx_GetI2CCLKFreq+0x15a>
3418632e:	f7fe fda1 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34186332:	fbb0 f0f4 	udiv	r0, r0, r4
34186336:	bd10      	pop	{r4, pc}
34186338:	4b27      	ldr	r3, [pc, #156]	@ (341863d8 <RCCEx_GetI2CCLKFreq+0x19c>)
3418633a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418633e:	4298      	cmp	r0, r3
34186340:	d19f      	bne.n	34186282 <RCCEx_GetI2CCLKFreq+0x46>
34186342:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186346:	f7fe bfc3 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
3418634a:	4b24      	ldr	r3, [pc, #144]	@ (341863dc <RCCEx_GetI2CCLKFreq+0x1a0>)
3418634c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186350:	4298      	cmp	r0, r3
34186352:	d196      	bne.n	34186282 <RCCEx_GetI2CCLKFreq+0x46>
34186354:	4b19      	ldr	r3, [pc, #100]	@ (341863bc <RCCEx_GetI2CCLKFreq+0x180>)
34186356:	6858      	ldr	r0, [r3, #4]
34186358:	f010 0004 	ands.w	r0, r0, #4
3418635c:	bf18      	it	ne
3418635e:	4820      	ldrne	r0, [pc, #128]	@ (341863e0 <RCCEx_GetI2CCLKFreq+0x1a4>)
34186360:	bd10      	pop	{r4, pc}
34186362:	f7fc fc47 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186366:	4b15      	ldr	r3, [pc, #84]	@ (341863bc <RCCEx_GetI2CCLKFreq+0x180>)
34186368:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
3418636a:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418636c:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186370:	f003 0307 	and.w	r3, r3, #7
34186374:	40d0      	lsrs	r0, r2
34186376:	40d8      	lsrs	r0, r3
34186378:	bd10      	pop	{r4, pc}
3418637a:	4b1a      	ldr	r3, [pc, #104]	@ (341863e4 <RCCEx_GetI2CCLKFreq+0x1a8>)
3418637c:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
34186380:	4298      	cmp	r0, r3
34186382:	f47f af7e 	bne.w	34186282 <RCCEx_GetI2CCLKFreq+0x46>
34186386:	e7a6      	b.n	341862d6 <RCCEx_GetI2CCLKFreq+0x9a>
34186388:	4b17      	ldr	r3, [pc, #92]	@ (341863e8 <RCCEx_GetI2CCLKFreq+0x1ac>)
3418638a:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
3418638e:	4298      	cmp	r0, r3
34186390:	f47f af77 	bne.w	34186282 <RCCEx_GetI2CCLKFreq+0x46>
34186394:	e7b6      	b.n	34186304 <RCCEx_GetI2CCLKFreq+0xc8>
34186396:	f7fe fcb3 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418639a:	fbb0 f0f4 	udiv	r0, r0, r4
3418639e:	bd10      	pop	{r4, pc}
341863a0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341863a4:	f47f af6d 	bne.w	34186282 <RCCEx_GetI2CCLKFreq+0x46>
341863a8:	f7fe fed8 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341863ac:	fbb0 f0f4 	udiv	r0, r0, r4
341863b0:	bd10      	pop	{r4, pc}
341863b2:	f7fe fe19 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341863b6:	fbb0 f0f4 	udiv	r0, r0, r4
341863ba:	bd10      	pop	{r4, pc}
341863bc:	56028000 	.word	0x56028000
341863c0:	0703000c 	.word	0x0703000c
341863c4:	0701080c 	.word	0x0701080c
341863c8:	0704080c 	.word	0x0704080c
341863cc:	0705040c 	.word	0x0705040c
341863d0:	03d09000 	.word	0x03d09000
341863d4:	0702040c 	.word	0x0702040c
341863d8:	0701000c 	.word	0x0701000c
341863dc:	0704000c 	.word	0x0704000c
341863e0:	003d0900 	.word	0x003d0900
341863e4:	0705080c 	.word	0x0705080c
341863e8:	0702080c 	.word	0x0702080c

341863ec <RCCEx_GetLPTIMCLKFreq>:
341863ec:	b538      	push	{r3, r4, r5, lr}
341863ee:	2307      	movs	r3, #7
341863f0:	4c73      	ldr	r4, [pc, #460]	@ (341865c0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
341863f2:	f3c0 2204 	ubfx	r2, r0, #8, #5
341863f6:	f8d4 5170 	ldr.w	r5, [r4, #368]	@ 0x170
341863fa:	4093      	lsls	r3, r2
341863fc:	402b      	ands	r3, r5
341863fe:	4971      	ldr	r1, [pc, #452]	@ (341865c4 <RCCEx_GetLPTIMCLKFreq+0x1d8>)
34186400:	40d3      	lsrs	r3, r2
34186402:	ea40 4003 	orr.w	r0, r0, r3, lsl #16
34186406:	4288      	cmp	r0, r1
34186408:	d02e      	beq.n	34186468 <RCCEx_GetLPTIMCLKFreq+0x7c>
3418640a:	d812      	bhi.n	34186432 <RCCEx_GetLPTIMCLKFreq+0x46>
3418640c:	4b6e      	ldr	r3, [pc, #440]	@ (341865c8 <RCCEx_GetLPTIMCLKFreq+0x1dc>)
3418640e:	4298      	cmp	r0, r3
34186410:	d076      	beq.n	34186500 <RCCEx_GetLPTIMCLKFreq+0x114>
34186412:	d846      	bhi.n	341864a2 <RCCEx_GetLPTIMCLKFreq+0xb6>
34186414:	f5a3 6340 	sub.w	r3, r3, #3072	@ 0xc00
34186418:	4298      	cmp	r0, r3
3418641a:	d17d      	bne.n	34186518 <RCCEx_GetLPTIMCLKFreq+0x12c>
3418641c:	f7fc fbea 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186420:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186422:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186424:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186428:	40d0      	lsrs	r0, r2
3418642a:	f003 0307 	and.w	r3, r3, #7
3418642e:	40d8      	lsrs	r0, r3
34186430:	bd38      	pop	{r3, r4, r5, pc}
34186432:	4b66      	ldr	r3, [pc, #408]	@ (341865cc <RCCEx_GetLPTIMCLKFreq+0x1e0>)
34186434:	4298      	cmp	r0, r3
34186436:	f000 809a 	beq.w	3418656e <RCCEx_GetLPTIMCLKFreq+0x182>
3418643a:	d846      	bhi.n	341864ca <RCCEx_GetLPTIMCLKFreq+0xde>
3418643c:	f5a3 437c 	sub.w	r3, r3, #64512	@ 0xfc00
34186440:	4298      	cmp	r0, r3
34186442:	f000 808e 	beq.w	34186562 <RCCEx_GetLPTIMCLKFreq+0x176>
34186446:	f200 8081 	bhi.w	3418654c <RCCEx_GetLPTIMCLKFreq+0x160>
3418644a:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
3418644e:	4298      	cmp	r0, r3
34186450:	f000 8087 	beq.w	34186562 <RCCEx_GetLPTIMCLKFreq+0x176>
34186454:	f200 809c 	bhi.w	34186590 <RCCEx_GetLPTIMCLKFreq+0x1a4>
34186458:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
3418645c:	4298      	cmp	r0, r3
3418645e:	d003      	beq.n	34186468 <RCCEx_GetLPTIMCLKFreq+0x7c>
34186460:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186464:	4298      	cmp	r0, r3
34186466:	d13f      	bne.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186468:	4b55      	ldr	r3, [pc, #340]	@ (341865c0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
3418646a:	f8d3 0240 	ldr.w	r0, [r3, #576]	@ 0x240
3418646e:	f410 4080 	ands.w	r0, r0, #16384	@ 0x4000
34186472:	d0dd      	beq.n	34186430 <RCCEx_GetLPTIMCLKFreq+0x44>
34186474:	f8d3 00fc 	ldr.w	r0, [r3, #252]	@ 0xfc
34186478:	f8d3 30fc 	ldr.w	r3, [r3, #252]	@ 0xfc
3418647c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186480:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186484:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186488:	f100 0401 	add.w	r4, r0, #1
3418648c:	f000 8092 	beq.w	341865b4 <RCCEx_GetLPTIMCLKFreq+0x1c8>
34186490:	d876      	bhi.n	34186580 <RCCEx_GetLPTIMCLKFreq+0x194>
34186492:	2b00      	cmp	r3, #0
34186494:	f000 8089 	beq.w	341865aa <RCCEx_GetLPTIMCLKFreq+0x1be>
34186498:	f7fe fcec 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
3418649c:	fbb0 f0f4 	udiv	r0, r0, r4
341864a0:	bd38      	pop	{r3, r4, r5, pc}
341864a2:	4b4b      	ldr	r3, [pc, #300]	@ (341865d0 <RCCEx_GetLPTIMCLKFreq+0x1e4>)
341864a4:	4298      	cmp	r0, r3
341864a6:	d00c      	beq.n	341864c2 <RCCEx_GetLPTIMCLKFreq+0xd6>
341864a8:	d920      	bls.n	341864ec <RCCEx_GetLPTIMCLKFreq+0x100>
341864aa:	4b4a      	ldr	r3, [pc, #296]	@ (341865d4 <RCCEx_GetLPTIMCLKFreq+0x1e8>)
341864ac:	4298      	cmp	r0, r3
341864ae:	d0db      	beq.n	34186468 <RCCEx_GetLPTIMCLKFreq+0x7c>
341864b0:	d872      	bhi.n	34186598 <RCCEx_GetLPTIMCLKFreq+0x1ac>
341864b2:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341864b6:	4298      	cmp	r0, r3
341864b8:	d003      	beq.n	341864c2 <RCCEx_GetLPTIMCLKFreq+0xd6>
341864ba:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
341864be:	4298      	cmp	r0, r3
341864c0:	d112      	bne.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
341864c2:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
341864c6:	f7fe bf03 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
341864ca:	4b43      	ldr	r3, [pc, #268]	@ (341865d8 <RCCEx_GetLPTIMCLKFreq+0x1ec>)
341864cc:	4298      	cmp	r0, r3
341864ce:	d035      	beq.n	3418653c <RCCEx_GetLPTIMCLKFreq+0x150>
341864d0:	d82b      	bhi.n	3418652a <RCCEx_GetLPTIMCLKFreq+0x13e>
341864d2:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
341864d6:	4298      	cmp	r0, r3
341864d8:	d049      	beq.n	3418656e <RCCEx_GetLPTIMCLKFreq+0x182>
341864da:	d862      	bhi.n	341865a2 <RCCEx_GetLPTIMCLKFreq+0x1b6>
341864dc:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341864e0:	f420 6080 	bic.w	r0, r0, #1024	@ 0x400
341864e4:	4298      	cmp	r0, r3
341864e6:	d042      	beq.n	3418656e <RCCEx_GetLPTIMCLKFreq+0x182>
341864e8:	2000      	movs	r0, #0
341864ea:	bd38      	pop	{r3, r4, r5, pc}
341864ec:	f5a3 6300 	sub.w	r3, r3, #2048	@ 0x800
341864f0:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
341864f4:	429a      	cmp	r2, r3
341864f6:	d0e4      	beq.n	341864c2 <RCCEx_GetLPTIMCLKFreq+0xd6>
341864f8:	f5a3 4370 	sub.w	r3, r3, #61440	@ 0xf000
341864fc:	4298      	cmp	r0, r3
341864fe:	d1f3      	bne.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186500:	f7fc fb78 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186504:	4b2e      	ldr	r3, [pc, #184]	@ (341865c0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186506:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186508:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
3418650a:	f3c2 5202 	ubfx	r2, r2, #20, #3
3418650e:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186512:	40d0      	lsrs	r0, r2
34186514:	40d8      	lsrs	r0, r3
34186516:	bd38      	pop	{r3, r4, r5, pc}
34186518:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
3418651c:	4298      	cmp	r0, r3
3418651e:	d0ef      	beq.n	34186500 <RCCEx_GetLPTIMCLKFreq+0x114>
34186520:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34186524:	4298      	cmp	r0, r3
34186526:	d0eb      	beq.n	34186500 <RCCEx_GetLPTIMCLKFreq+0x114>
34186528:	e7de      	b.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418652a:	4b2c      	ldr	r3, [pc, #176]	@ (341865dc <RCCEx_GetLPTIMCLKFreq+0x1f0>)
3418652c:	f420 6280 	bic.w	r2, r0, #1024	@ 0x400
34186530:	429a      	cmp	r2, r3
34186532:	d003      	beq.n	3418653c <RCCEx_GetLPTIMCLKFreq+0x150>
34186534:	f503 6300 	add.w	r3, r3, #2048	@ 0x800
34186538:	4298      	cmp	r0, r3
3418653a:	d1d5      	bne.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
3418653c:	f7fc fb5a 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186540:	4b1f      	ldr	r3, [pc, #124]	@ (341865c0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186542:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186544:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186548:	40d8      	lsrs	r0, r3
3418654a:	bd38      	pop	{r3, r4, r5, pc}
3418654c:	4b24      	ldr	r3, [pc, #144]	@ (341865e0 <RCCEx_GetLPTIMCLKFreq+0x1f4>)
3418654e:	4298      	cmp	r0, r3
34186550:	d007      	beq.n	34186562 <RCCEx_GetLPTIMCLKFreq+0x176>
34186552:	f503 4370 	add.w	r3, r3, #61440	@ 0xf000
34186556:	4298      	cmp	r0, r3
34186558:	d009      	beq.n	3418656e <RCCEx_GetLPTIMCLKFreq+0x182>
3418655a:	f5a3 4374 	sub.w	r3, r3, #62464	@ 0xf400
3418655e:	4298      	cmp	r0, r3
34186560:	d1c2      	bne.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186562:	4b17      	ldr	r3, [pc, #92]	@ (341865c0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186564:	6858      	ldr	r0, [r3, #4]
34186566:	f3c0 0040 	ubfx	r0, r0, #1, #1
3418656a:	03c0      	lsls	r0, r0, #15
3418656c:	bd38      	pop	{r3, r4, r5, pc}
3418656e:	4b14      	ldr	r3, [pc, #80]	@ (341865c0 <RCCEx_GetLPTIMCLKFreq+0x1d4>)
34186570:	685b      	ldr	r3, [r3, #4]
34186572:	f013 0f01 	tst.w	r3, #1
34186576:	bf14      	ite	ne
34186578:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
3418657c:	2000      	moveq	r0, #0
3418657e:	bd38      	pop	{r3, r4, r5, pc}
34186580:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34186584:	d1b0      	bne.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186586:	f7fe fde9 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
3418658a:	fbb0 f0f4 	udiv	r0, r0, r4
3418658e:	bd38      	pop	{r3, r4, r5, pc}
34186590:	4b14      	ldr	r3, [pc, #80]	@ (341865e4 <RCCEx_GetLPTIMCLKFreq+0x1f8>)
34186592:	4298      	cmp	r0, r3
34186594:	d0e5      	beq.n	34186562 <RCCEx_GetLPTIMCLKFreq+0x176>
34186596:	e7a7      	b.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
34186598:	4b13      	ldr	r3, [pc, #76]	@ (341865e8 <RCCEx_GetLPTIMCLKFreq+0x1fc>)
3418659a:	4298      	cmp	r0, r3
3418659c:	f43f af64 	beq.w	34186468 <RCCEx_GetLPTIMCLKFreq+0x7c>
341865a0:	e7a2      	b.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
341865a2:	4b12      	ldr	r3, [pc, #72]	@ (341865ec <RCCEx_GetLPTIMCLKFreq+0x200>)
341865a4:	4298      	cmp	r0, r3
341865a6:	d0c9      	beq.n	3418653c <RCCEx_GetLPTIMCLKFreq+0x150>
341865a8:	e79e      	b.n	341864e8 <RCCEx_GetLPTIMCLKFreq+0xfc>
341865aa:	f7fe fba9 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341865ae:	fbb0 f0f4 	udiv	r0, r0, r4
341865b2:	bd38      	pop	{r3, r4, r5, pc}
341865b4:	f7fe fd18 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341865b8:	fbb0 f0f4 	udiv	r0, r0, r4
341865bc:	bd38      	pop	{r3, r4, r5, pc}
341865be:	bf00      	nop
341865c0:	56028000 	.word	0x56028000
341865c4:	0702102c 	.word	0x0702102c
341865c8:	0700142c 	.word	0x0700142c
341865cc:	07040c2c 	.word	0x07040c2c
341865d0:	0701102c 	.word	0x0701102c
341865d4:	0702082c 	.word	0x0702082c
341865d8:	07050c2c 	.word	0x07050c2c
341865dc:	0705102c 	.word	0x0705102c
341865e0:	0703182c 	.word	0x0703182c
341865e4:	07030c2c 	.word	0x07030c2c
341865e8:	07020c2c 	.word	0x07020c2c
341865ec:	0705082c 	.word	0x0705082c

341865f0 <HAL_RCCEx_GetPeriphCLKFreq>:
341865f0:	f100 4360 	add.w	r3, r0, #3758096384	@ 0xe0000000
341865f4:	430b      	orrs	r3, r1
341865f6:	f000 840d 	beq.w	34186e14 <HAL_RCCEx_GetPeriphCLKFreq+0x824>
341865fa:	4bc2      	ldr	r3, [pc, #776]	@ (34186904 <HAL_RCCEx_GetPeriphCLKFreq+0x314>)
341865fc:	4298      	cmp	r0, r3
341865fe:	f171 0300 	sbcs.w	r3, r1, #0
34186602:	d333      	bcc.n	3418666c <HAL_RCCEx_GetPeriphCLKFreq+0x7c>
34186604:	2300      	movs	r3, #0
34186606:	f44f 5280 	mov.w	r2, #4096	@ 0x1000
3418660a:	4291      	cmp	r1, r2
3418660c:	bf08      	it	eq
3418660e:	4298      	cmpeq	r0, r3
34186610:	f000 8357 	beq.w	34186cc2 <HAL_RCCEx_GetPeriphCLKFreq+0x6d2>
34186614:	4283      	cmp	r3, r0
34186616:	418a      	sbcs	r2, r1
34186618:	d374      	bcc.n	34186704 <HAL_RCCEx_GetPeriphCLKFreq+0x114>
3418661a:	2210      	movs	r2, #16
3418661c:	4291      	cmp	r1, r2
3418661e:	bf08      	it	eq
34186620:	4298      	cmpeq	r0, r3
34186622:	f000 83f4 	beq.w	34186e0e <HAL_RCCEx_GetPeriphCLKFreq+0x81e>
34186626:	4283      	cmp	r3, r0
34186628:	418a      	sbcs	r2, r1
3418662a:	f080 80d2 	bcs.w	341867d2 <HAL_RCCEx_GetPeriphCLKFreq+0x1e2>
3418662e:	f44f 7200 	mov.w	r2, #512	@ 0x200
34186632:	4291      	cmp	r1, r2
34186634:	bf08      	it	eq
34186636:	4298      	cmpeq	r0, r3
34186638:	f000 83f7 	beq.w	34186e2a <HAL_RCCEx_GetPeriphCLKFreq+0x83a>
3418663c:	4283      	cmp	r3, r0
3418663e:	418a      	sbcs	r2, r1
34186640:	f0c0 81b6 	bcc.w	341869b0 <HAL_RCCEx_GetPeriphCLKFreq+0x3c0>
34186644:	2940      	cmp	r1, #64	@ 0x40
34186646:	bf08      	it	eq
34186648:	4298      	cmpeq	r0, r3
3418664a:	f000 814d 	beq.w	341868e8 <HAL_RCCEx_GetPeriphCLKFreq+0x2f8>
3418664e:	f5b1 7f80 	cmp.w	r1, #256	@ 0x100
34186652:	bf08      	it	eq
34186654:	4298      	cmpeq	r0, r3
34186656:	f000 8376 	beq.w	34186d46 <HAL_RCCEx_GetPeriphCLKFreq+0x756>
3418665a:	2300      	movs	r3, #0
3418665c:	2920      	cmp	r1, #32
3418665e:	bf08      	it	eq
34186660:	4298      	cmpeq	r0, r3
34186662:	f040 83e9 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186666:	48a8      	ldr	r0, [pc, #672]	@ (34186908 <HAL_RCCEx_GetPeriphCLKFreq+0x318>)
34186668:	f7ff baa8 	b.w	34185bbc <RCCEx_GetSPICLKFreq>
3418666c:	f5a0 3380 	sub.w	r3, r0, #65536	@ 0x10000
34186670:	430b      	orrs	r3, r1
34186672:	f000 8399 	beq.w	34186da8 <HAL_RCCEx_GetPeriphCLKFreq+0x7b8>
34186676:	f1b0 1f01 	cmp.w	r0, #65537	@ 0x10001
3418667a:	f171 0300 	sbcs.w	r3, r1, #0
3418667e:	b510      	push	{r4, lr}
34186680:	d26b      	bcs.n	3418675a <HAL_RCCEx_GetPeriphCLKFreq+0x16a>
34186682:	f5a0 7300 	sub.w	r3, r0, #512	@ 0x200
34186686:	430b      	orrs	r3, r1
34186688:	f000 8391 	beq.w	34186dae <HAL_RCCEx_GetPeriphCLKFreq+0x7be>
3418668c:	f240 2301 	movw	r3, #513	@ 0x201
34186690:	4298      	cmp	r0, r3
34186692:	f171 0300 	sbcs.w	r3, r1, #0
34186696:	f0c0 808a 	bcc.w	341867ae <HAL_RCCEx_GetPeriphCLKFreq+0x1be>
3418669a:	f5a0 5300 	sub.w	r3, r0, #8192	@ 0x2000
3418669e:	430b      	orrs	r3, r1
341866a0:	f000 8349 	beq.w	34186d36 <HAL_RCCEx_GetPeriphCLKFreq+0x746>
341866a4:	f242 0301 	movw	r3, #8193	@ 0x2001
341866a8:	4298      	cmp	r0, r3
341866aa:	f171 0300 	sbcs.w	r3, r1, #0
341866ae:	f080 815d 	bcs.w	3418696c <HAL_RCCEx_GetPeriphCLKFreq+0x37c>
341866b2:	f5a0 6300 	sub.w	r3, r0, #2048	@ 0x800
341866b6:	430b      	orrs	r3, r1
341866b8:	f000 8144 	beq.w	34186944 <HAL_RCCEx_GetPeriphCLKFreq+0x354>
341866bc:	f5a0 5380 	sub.w	r3, r0, #4096	@ 0x1000
341866c0:	430b      	orrs	r3, r1
341866c2:	f000 8333 	beq.w	34186d2c <HAL_RCCEx_GetPeriphCLKFreq+0x73c>
341866c6:	f5a0 6080 	sub.w	r0, r0, #1024	@ 0x400
341866ca:	4308      	orrs	r0, r1
341866cc:	bf18      	it	ne
341866ce:	2000      	movne	r0, #0
341866d0:	d117      	bne.n	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341866d2:	4c8e      	ldr	r4, [pc, #568]	@ (3418690c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
341866d4:	f8d4 314c 	ldr.w	r3, [r4, #332]	@ 0x14c
341866d8:	f003 0303 	and.w	r3, r3, #3
341866dc:	2b02      	cmp	r3, #2
341866de:	f000 84ba 	beq.w	34187056 <HAL_RCCEx_GetPeriphCLKFreq+0xa66>
341866e2:	2b03      	cmp	r3, #3
341866e4:	f000 8496 	beq.w	34187014 <HAL_RCCEx_GetPeriphCLKFreq+0xa24>
341866e8:	2b01      	cmp	r3, #1
341866ea:	f000 80d9 	beq.w	341868a0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
341866ee:	f7fc fa81 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
341866f2:	6a62      	ldr	r2, [r4, #36]	@ 0x24
341866f4:	6a63      	ldr	r3, [r4, #36]	@ 0x24
341866f6:	f3c2 5202 	ubfx	r2, r2, #20, #3
341866fa:	40d0      	lsrs	r0, r2
341866fc:	f003 0307 	and.w	r3, r3, #7
34186700:	40d8      	lsrs	r0, r3
34186702:	bd10      	pop	{r4, pc}
34186704:	f44f 2200 	mov.w	r2, #524288	@ 0x80000
34186708:	4291      	cmp	r1, r2
3418670a:	bf08      	it	eq
3418670c:	4298      	cmpeq	r0, r3
3418670e:	f000 836b 	beq.w	34186de8 <HAL_RCCEx_GetPeriphCLKFreq+0x7f8>
34186712:	4283      	cmp	r3, r0
34186714:	418a      	sbcs	r2, r1
34186716:	d379      	bcc.n	3418680c <HAL_RCCEx_GetPeriphCLKFreq+0x21c>
34186718:	f44f 3280 	mov.w	r2, #65536	@ 0x10000
3418671c:	4291      	cmp	r1, r2
3418671e:	bf08      	it	eq
34186720:	4298      	cmpeq	r0, r3
34186722:	f000 830d 	beq.w	34186d40 <HAL_RCCEx_GetPeriphCLKFreq+0x750>
34186726:	4283      	cmp	r3, r0
34186728:	418a      	sbcs	r2, r1
3418672a:	f0c0 815d 	bcc.w	341869e8 <HAL_RCCEx_GetPeriphCLKFreq+0x3f8>
3418672e:	f5b1 4f80 	cmp.w	r1, #16384	@ 0x4000
34186732:	bf08      	it	eq
34186734:	4298      	cmpeq	r0, r3
34186736:	f000 80da 	beq.w	341868ee <HAL_RCCEx_GetPeriphCLKFreq+0x2fe>
3418673a:	f5b1 4f00 	cmp.w	r1, #32768	@ 0x8000
3418673e:	bf08      	it	eq
34186740:	4298      	cmpeq	r0, r3
34186742:	f000 836a 	beq.w	34186e1a <HAL_RCCEx_GetPeriphCLKFreq+0x82a>
34186746:	2300      	movs	r3, #0
34186748:	f5b1 5f00 	cmp.w	r1, #8192	@ 0x2000
3418674c:	bf08      	it	eq
3418674e:	4298      	cmpeq	r0, r3
34186750:	f040 8372 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186754:	486e      	ldr	r0, [pc, #440]	@ (34186910 <HAL_RCCEx_GetPeriphCLKFreq+0x320>)
34186756:	f7fe bfc5 	b.w	341856e4 <RCCEx_GetUSARTCLKFreq>
3418675a:	f5a0 0300 	sub.w	r3, r0, #8388608	@ 0x800000
3418675e:	430b      	orrs	r3, r1
34186760:	f000 8301 	beq.w	34186d66 <HAL_RCCEx_GetPeriphCLKFreq+0x776>
34186764:	4b6b      	ldr	r3, [pc, #428]	@ (34186914 <HAL_RCCEx_GetPeriphCLKFreq+0x324>)
34186766:	4298      	cmp	r0, r3
34186768:	f171 0300 	sbcs.w	r3, r1, #0
3418676c:	d26e      	bcs.n	3418684c <HAL_RCCEx_GetPeriphCLKFreq+0x25c>
3418676e:	f5a0 1380 	sub.w	r3, r0, #1048576	@ 0x100000
34186772:	430b      	orrs	r3, r1
34186774:	f000 82a0 	beq.w	34186cb8 <HAL_RCCEx_GetPeriphCLKFreq+0x6c8>
34186778:	4b67      	ldr	r3, [pc, #412]	@ (34186918 <HAL_RCCEx_GetPeriphCLKFreq+0x328>)
3418677a:	4298      	cmp	r0, r3
3418677c:	f171 0300 	sbcs.w	r3, r1, #0
34186780:	f080 8105 	bcs.w	3418698e <HAL_RCCEx_GetPeriphCLKFreq+0x39e>
34186784:	f5a0 2380 	sub.w	r3, r0, #262144	@ 0x40000
34186788:	430b      	orrs	r3, r1
3418678a:	f000 80b3 	beq.w	341868f4 <HAL_RCCEx_GetPeriphCLKFreq+0x304>
3418678e:	f5a0 2300 	sub.w	r3, r0, #524288	@ 0x80000
34186792:	430b      	orrs	r3, r1
34186794:	f000 825f 	beq.w	34186c56 <HAL_RCCEx_GetPeriphCLKFreq+0x666>
34186798:	f5a0 3000 	sub.w	r0, r0, #131072	@ 0x20000
3418679c:	4308      	orrs	r0, r1
3418679e:	bf18      	it	ne
341867a0:	2000      	movne	r0, #0
341867a2:	d1ae      	bne.n	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341867a4:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341867a8:	485c      	ldr	r0, [pc, #368]	@ (3418691c <HAL_RCCEx_GetPeriphCLKFreq+0x32c>)
341867aa:	f7ff bc33 	b.w	34186014 <RCCEx_GetI3CCLKFreq>
341867ae:	1e43      	subs	r3, r0, #1
341867b0:	f141 32ff 	adc.w	r2, r1, #4294967295	@ 0xffffffff
341867b4:	2b20      	cmp	r3, #32
341867b6:	f172 0200 	sbcs.w	r2, r2, #0
341867ba:	f080 8630 	bcs.w	3418741e <HAL_RCCEx_GetPeriphCLKFreq+0xe2e>
341867be:	3801      	subs	r0, #1
341867c0:	f141 31ff 	adc.w	r1, r1, #4294967295	@ 0xffffffff
341867c4:	2b20      	cmp	r3, #32
341867c6:	f171 0100 	sbcs.w	r1, r1, #0
341867ca:	f0c0 811c 	bcc.w	34186a06 <HAL_RCCEx_GetPeriphCLKFreq+0x416>
341867ce:	2000      	movs	r0, #0
341867d0:	bd10      	pop	{r4, pc}
341867d2:	2202      	movs	r2, #2
341867d4:	4291      	cmp	r1, r2
341867d6:	bf08      	it	eq
341867d8:	4298      	cmpeq	r0, r3
341867da:	f000 82a4 	beq.w	34186d26 <HAL_RCCEx_GetPeriphCLKFreq+0x736>
341867de:	4283      	cmp	r3, r0
341867e0:	418a      	sbcs	r2, r1
341867e2:	f0c0 80f4 	bcc.w	341869ce <HAL_RCCEx_GetPeriphCLKFreq+0x3de>
341867e6:	4299      	cmp	r1, r3
341867e8:	bf08      	it	eq
341867ea:	f1b0 4f00 	cmpeq.w	r0, #2147483648	@ 0x80000000
341867ee:	f000 8086 	beq.w	341868fe <HAL_RCCEx_GetPeriphCLKFreq+0x30e>
341867f2:	2901      	cmp	r1, #1
341867f4:	bf08      	it	eq
341867f6:	4298      	cmpeq	r0, r3
341867f8:	f000 82b0 	beq.w	34186d5c <HAL_RCCEx_GetPeriphCLKFreq+0x76c>
341867fc:	f100 4040 	add.w	r0, r0, #3221225472	@ 0xc0000000
34186800:	4308      	orrs	r0, r1
34186802:	f040 8319 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186806:	4846      	ldr	r0, [pc, #280]	@ (34186920 <HAL_RCCEx_GetPeriphCLKFreq+0x330>)
34186808:	f7ff bca4 	b.w	34186154 <RCCEx_GetSDMMCCLKFreq>
3418680c:	f44f 0280 	mov.w	r2, #4194304	@ 0x400000
34186810:	4291      	cmp	r1, r2
34186812:	bf08      	it	eq
34186814:	4298      	cmpeq	r0, r3
34186816:	f000 82f7 	beq.w	34186e08 <HAL_RCCEx_GetPeriphCLKFreq+0x818>
3418681a:	4283      	cmp	r3, r0
3418681c:	418a      	sbcs	r2, r1
3418681e:	d354      	bcc.n	341868ca <HAL_RCCEx_GetPeriphCLKFreq+0x2da>
34186820:	f5b1 1f80 	cmp.w	r1, #1048576	@ 0x100000
34186824:	bf08      	it	eq
34186826:	4298      	cmpeq	r0, r3
34186828:	d00d      	beq.n	34186846 <HAL_RCCEx_GetPeriphCLKFreq+0x256>
3418682a:	f5b1 1f00 	cmp.w	r1, #2097152	@ 0x200000
3418682e:	bf08      	it	eq
34186830:	4298      	cmpeq	r0, r3
34186832:	f040 8301 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186836:	4a35      	ldr	r2, [pc, #212]	@ (3418690c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
34186838:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
3418683c:	f3c3 6300 	ubfx	r3, r3, #24, #1
34186840:	2b00      	cmp	r3, #0
34186842:	f040 82d7 	bne.w	34186df4 <HAL_RCCEx_GetPeriphCLKFreq+0x804>
34186846:	4837      	ldr	r0, [pc, #220]	@ (34186924 <HAL_RCCEx_GetPeriphCLKFreq+0x334>)
34186848:	f7fe bed0 	b.w	341855ec <RCCEx_GetOTGPHYCLKFreq>
3418684c:	f100 437c 	add.w	r3, r0, #4227858432	@ 0xfc000000
34186850:	430b      	orrs	r3, r1
34186852:	f000 823c 	beq.w	34186cce <HAL_RCCEx_GetPeriphCLKFreq+0x6de>
34186856:	4b34      	ldr	r3, [pc, #208]	@ (34186928 <HAL_RCCEx_GetPeriphCLKFreq+0x338>)
34186858:	4298      	cmp	r0, r3
3418685a:	f171 0300 	sbcs.w	r3, r1, #0
3418685e:	d223      	bcs.n	341868a8 <HAL_RCCEx_GetPeriphCLKFreq+0x2b8>
34186860:	f100 437f 	add.w	r3, r0, #4278190080	@ 0xff000000
34186864:	430b      	orrs	r3, r1
34186866:	f000 81fb 	beq.w	34186c60 <HAL_RCCEx_GetPeriphCLKFreq+0x670>
3418686a:	f100 407e 	add.w	r0, r0, #4261412864	@ 0xfe000000
3418686e:	4308      	orrs	r0, r1
34186870:	bf18      	it	ne
34186872:	2000      	movne	r0, #0
34186874:	f47f af45 	bne.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186878:	4c24      	ldr	r4, [pc, #144]	@ (3418690c <HAL_RCCEx_GetPeriphCLKFreq+0x31c>)
3418687a:	f8d4 3154 	ldr.w	r3, [r4, #340]	@ 0x154
3418687e:	f403 23e0 	and.w	r3, r3, #458752	@ 0x70000
34186882:	f5b3 2f80 	cmp.w	r3, #262144	@ 0x40000
34186886:	f000 8579 	beq.w	3418737c <HAL_RCCEx_GetPeriphCLKFreq+0xd8c>
3418688a:	f200 82fd 	bhi.w	34186e88 <HAL_RCCEx_GetPeriphCLKFreq+0x898>
3418688e:	f5b3 3f00 	cmp.w	r3, #131072	@ 0x20000
34186892:	f000 8539 	beq.w	34187308 <HAL_RCCEx_GetPeriphCLKFreq+0xd18>
34186896:	f200 84be 	bhi.w	34187216 <HAL_RCCEx_GetPeriphCLKFreq+0xc26>
3418689a:	2b00      	cmp	r3, #0
3418689c:	f000 857b 	beq.w	34187396 <HAL_RCCEx_GetPeriphCLKFreq+0xda6>
341868a0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868a4:	f7fe bd14 	b.w	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
341868a8:	f100 4378 	add.w	r3, r0, #4160749568	@ 0xf8000000
341868ac:	430b      	orrs	r3, r1
341868ae:	f000 8223 	beq.w	34186cf8 <HAL_RCCEx_GetPeriphCLKFreq+0x708>
341868b2:	f100 4070 	add.w	r0, r0, #4026531840	@ 0xf0000000
341868b6:	4308      	orrs	r0, r1
341868b8:	bf18      	it	ne
341868ba:	2000      	movne	r0, #0
341868bc:	f47f af21 	bne.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341868c0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868c4:	4819      	ldr	r0, [pc, #100]	@ (3418692c <HAL_RCCEx_GetPeriphCLKFreq+0x33c>)
341868c6:	f7ff bae5 	b.w	34185e94 <RCCEx_GetSAICLKFreq>
341868ca:	f5b1 0f00 	cmp.w	r1, #8388608	@ 0x800000
341868ce:	bf08      	it	eq
341868d0:	4298      	cmpeq	r0, r3
341868d2:	f000 81f9 	beq.w	34186cc8 <HAL_RCCEx_GetPeriphCLKFreq+0x6d8>
341868d6:	f1b1 7f80 	cmp.w	r1, #16777216	@ 0x1000000
341868da:	bf08      	it	eq
341868dc:	4298      	cmpeq	r0, r3
341868de:	f040 82ab 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341868e2:	4813      	ldr	r0, [pc, #76]	@ (34186930 <HAL_RCCEx_GetPeriphCLKFreq+0x340>)
341868e4:	f7fe bdf8 	b.w	341854d8 <RCCEx_GetXSPICLKFreq>
341868e8:	4812      	ldr	r0, [pc, #72]	@ (34186934 <HAL_RCCEx_GetPeriphCLKFreq+0x344>)
341868ea:	f7ff b967 	b.w	34185bbc <RCCEx_GetSPICLKFreq>
341868ee:	4812      	ldr	r0, [pc, #72]	@ (34186938 <HAL_RCCEx_GetPeriphCLKFreq+0x348>)
341868f0:	f7ff b82c 	b.w	3418594c <RCCEx_GetUARTCLKFreq>
341868f4:	4811      	ldr	r0, [pc, #68]	@ (3418693c <HAL_RCCEx_GetPeriphCLKFreq+0x34c>)
341868f6:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341868fa:	f7ff bd77 	b.w	341863ec <RCCEx_GetLPTIMCLKFreq>
341868fe:	4810      	ldr	r0, [pc, #64]	@ (34186940 <HAL_RCCEx_GetPeriphCLKFreq+0x350>)
34186900:	f7ff bc28 	b.w	34186154 <RCCEx_GetSDMMCCLKFreq>
34186904:	20000001 	.word	0x20000001
34186908:	07001420 	.word	0x07001420
3418690c:	56028000 	.word	0x56028000
34186910:	07001430 	.word	0x07001430
34186914:	00800001 	.word	0x00800001
34186918:	00100001 	.word	0x00100001
3418691c:	0700140c 	.word	0x0700140c
34186920:	0300001c 	.word	0x0300001c
34186924:	03001414 	.word	0x03001414
34186928:	04000001 	.word	0x04000001
3418692c:	07001418 	.word	0x07001418
34186930:	03000814 	.word	0x03000814
34186934:	07001820 	.word	0x07001820
34186938:	07001830 	.word	0x07001830
3418693c:	0700082c 	.word	0x0700082c
34186940:	0300041c 	.word	0x0300041c
34186944:	4bd3      	ldr	r3, [pc, #844]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186946:	f8d3 314c 	ldr.w	r3, [r3, #332]	@ 0x14c
3418694a:	f003 0330 	and.w	r3, r3, #48	@ 0x30
3418694e:	2b20      	cmp	r3, #32
34186950:	f000 83be 	beq.w	341870d0 <HAL_RCCEx_GetPeriphCLKFreq+0xae0>
34186954:	f200 82bf 	bhi.w	34186ed6 <HAL_RCCEx_GetPeriphCLKFreq+0x8e6>
34186958:	2b00      	cmp	r3, #0
3418695a:	d1a1      	bne.n	341868a0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
3418695c:	f7fc f94a 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186960:	4bcc      	ldr	r3, [pc, #816]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186962:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186964:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186968:	40d8      	lsrs	r0, r3
3418696a:	bd10      	pop	{r4, pc}
3418696c:	f5a0 4380 	sub.w	r3, r0, #16384	@ 0x4000
34186970:	430b      	orrs	r3, r1
34186972:	f000 81eb 	beq.w	34186d4c <HAL_RCCEx_GetPeriphCLKFreq+0x75c>
34186976:	f5a0 4000 	sub.w	r0, r0, #32768	@ 0x8000
3418697a:	4308      	orrs	r0, r1
3418697c:	bf18      	it	ne
3418697e:	2000      	movne	r0, #0
34186980:	f47f aebf 	bne.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186984:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186988:	48c3      	ldr	r0, [pc, #780]	@ (34186c98 <HAL_RCCEx_GetPeriphCLKFreq+0x6a8>)
3418698a:	f7ff bc57 	b.w	3418623c <RCCEx_GetI2CCLKFreq>
3418698e:	f5a0 1300 	sub.w	r3, r0, #2097152	@ 0x200000
34186992:	430b      	orrs	r3, r1
34186994:	f000 8244 	beq.w	34186e20 <HAL_RCCEx_GetPeriphCLKFreq+0x830>
34186998:	f5a0 0080 	sub.w	r0, r0, #4194304	@ 0x400000
3418699c:	4308      	orrs	r0, r1
3418699e:	bf18      	it	ne
341869a0:	2000      	movne	r0, #0
341869a2:	f47f aeae 	bne.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
341869a6:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
341869aa:	48bc      	ldr	r0, [pc, #752]	@ (34186c9c <HAL_RCCEx_GetPeriphCLKFreq+0x6ac>)
341869ac:	f7ff bd1e 	b.w	341863ec <RCCEx_GetLPTIMCLKFreq>
341869b0:	f5b1 6f80 	cmp.w	r1, #1024	@ 0x400
341869b4:	bf08      	it	eq
341869b6:	4298      	cmpeq	r0, r3
341869b8:	f000 81cd 	beq.w	34186d56 <HAL_RCCEx_GetPeriphCLKFreq+0x766>
341869bc:	f5b1 6f00 	cmp.w	r1, #2048	@ 0x800
341869c0:	bf08      	it	eq
341869c2:	4298      	cmpeq	r0, r3
341869c4:	f040 8238 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341869c8:	48b5      	ldr	r0, [pc, #724]	@ (34186ca0 <HAL_RCCEx_GetPeriphCLKFreq+0x6b0>)
341869ca:	f7fe bfbf 	b.w	3418594c <RCCEx_GetUARTCLKFreq>
341869ce:	2904      	cmp	r1, #4
341869d0:	bf08      	it	eq
341869d2:	4298      	cmpeq	r0, r3
341869d4:	f000 81c4 	beq.w	34186d60 <HAL_RCCEx_GetPeriphCLKFreq+0x770>
341869d8:	2908      	cmp	r1, #8
341869da:	bf08      	it	eq
341869dc:	4298      	cmpeq	r0, r3
341869de:	f040 822b 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
341869e2:	48b0      	ldr	r0, [pc, #704]	@ (34186ca4 <HAL_RCCEx_GetPeriphCLKFreq+0x6b4>)
341869e4:	f7ff b8ea 	b.w	34185bbc <RCCEx_GetSPICLKFreq>
341869e8:	f5b1 3f00 	cmp.w	r1, #131072	@ 0x20000
341869ec:	bf08      	it	eq
341869ee:	4298      	cmpeq	r0, r3
341869f0:	f000 821e 	beq.w	34186e30 <HAL_RCCEx_GetPeriphCLKFreq+0x840>
341869f4:	f5b1 2f80 	cmp.w	r1, #262144	@ 0x40000
341869f8:	bf08      	it	eq
341869fa:	4298      	cmpeq	r0, r3
341869fc:	f040 821c 	bne.w	34186e38 <HAL_RCCEx_GetPeriphCLKFreq+0x848>
34186a00:	48a9      	ldr	r0, [pc, #676]	@ (34186ca8 <HAL_RCCEx_GetPeriphCLKFreq+0x6b8>)
34186a02:	f7fe bdf3 	b.w	341855ec <RCCEx_GetOTGPHYCLKFreq>
34186a06:	2b1f      	cmp	r3, #31
34186a08:	f63f aee1 	bhi.w	341867ce <HAL_RCCEx_GetPeriphCLKFreq+0x1de>
34186a0c:	a201      	add	r2, pc, #4	@ (adr r2, 34186a14 <HAL_RCCEx_GetPeriphCLKFreq+0x424>)
34186a0e:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34186a12:	bf00      	nop
34186a14:	34186c1d 	.word	0x34186c1d
34186a18:	34186b2f 	.word	0x34186b2f
34186a1c:	341867cf 	.word	0x341867cf
34186a20:	341868a1 	.word	0x341868a1
34186a24:	341867cf 	.word	0x341867cf
34186a28:	341867cf 	.word	0x341867cf
34186a2c:	341867cf 	.word	0x341867cf
34186a30:	34186af1 	.word	0x34186af1
34186a34:	341867cf 	.word	0x341867cf
34186a38:	341867cf 	.word	0x341867cf
34186a3c:	341867cf 	.word	0x341867cf
34186a40:	341867cf 	.word	0x341867cf
34186a44:	341867cf 	.word	0x341867cf
34186a48:	341867cf 	.word	0x341867cf
34186a4c:	341867cf 	.word	0x341867cf
34186a50:	34186abf 	.word	0x34186abf
34186a54:	341867cf 	.word	0x341867cf
34186a58:	341867cf 	.word	0x341867cf
34186a5c:	341867cf 	.word	0x341867cf
34186a60:	341867cf 	.word	0x341867cf
34186a64:	341867cf 	.word	0x341867cf
34186a68:	341867cf 	.word	0x341867cf
34186a6c:	341867cf 	.word	0x341867cf
34186a70:	341867cf 	.word	0x341867cf
34186a74:	341867cf 	.word	0x341867cf
34186a78:	341867cf 	.word	0x341867cf
34186a7c:	341867cf 	.word	0x341867cf
34186a80:	341867cf 	.word	0x341867cf
34186a84:	341867cf 	.word	0x341867cf
34186a88:	341867cf 	.word	0x341867cf
34186a8c:	341867cf 	.word	0x341867cf
34186a90:	34186a95 	.word	0x34186a95
34186a94:	4c7f      	ldr	r4, [pc, #508]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186a96:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34186a9a:	f403 5340 	and.w	r3, r3, #12288	@ 0x3000
34186a9e:	f5b3 5f00 	cmp.w	r3, #8192	@ 0x2000
34186aa2:	f000 8334 	beq.w	3418710e <HAL_RCCEx_GetPeriphCLKFreq+0xb1e>
34186aa6:	f200 8247 	bhi.w	34186f38 <HAL_RCCEx_GetPeriphCLKFreq+0x948>
34186aaa:	2b00      	cmp	r3, #0
34186aac:	f47f aef8 	bne.w	341868a0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186ab0:	f7fc f8a0 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186ab4:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186ab6:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186aba:	40d8      	lsrs	r0, r3
34186abc:	bd10      	pop	{r4, pc}
34186abe:	4c75      	ldr	r4, [pc, #468]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186ac0:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34186ac4:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
34186ac8:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
34186acc:	f000 833d 	beq.w	3418714a <HAL_RCCEx_GetPeriphCLKFreq+0xb5a>
34186ad0:	f200 823d 	bhi.w	34186f4e <HAL_RCCEx_GetPeriphCLKFreq+0x95e>
34186ad4:	2b00      	cmp	r3, #0
34186ad6:	f47f aee3 	bne.w	341868a0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186ada:	f7fc f88b 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186ade:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34186ae0:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186ae2:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186ae6:	40d0      	lsrs	r0, r2
34186ae8:	f3c3 4302 	ubfx	r3, r3, #16, #3
34186aec:	40d8      	lsrs	r0, r3
34186aee:	bd10      	pop	{r4, pc}
34186af0:	4a68      	ldr	r2, [pc, #416]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186af2:	f8d2 0240 	ldr.w	r0, [r2, #576]	@ 0x240
34186af6:	f410 3000 	ands.w	r0, r0, #131072	@ 0x20000
34186afa:	f43f ae02 	beq.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34186afe:	f8d2 3108 	ldr.w	r3, [r2, #264]	@ 0x108
34186b02:	f8d2 2108 	ldr.w	r2, [r2, #264]	@ 0x108
34186b06:	f3c3 4307 	ubfx	r3, r3, #16, #8
34186b0a:	f002 5240 	and.w	r2, r2, #805306368	@ 0x30000000
34186b0e:	f1b2 5f00 	cmp.w	r2, #536870912	@ 0x20000000
34186b12:	f103 0401 	add.w	r4, r3, #1
34186b16:	f000 8465 	beq.w	341873e4 <HAL_RCCEx_GetPeriphCLKFreq+0xdf4>
34186b1a:	f200 8352 	bhi.w	341871c2 <HAL_RCCEx_GetPeriphCLKFreq+0xbd2>
34186b1e:	2a00      	cmp	r2, #0
34186b20:	f000 844d 	beq.w	341873be <HAL_RCCEx_GetPeriphCLKFreq+0xdce>
34186b24:	f7fe f9a6 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34186b28:	fbb0 f0f4 	udiv	r0, r0, r4
34186b2c:	bd10      	pop	{r4, pc}
34186b2e:	4b59      	ldr	r3, [pc, #356]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b30:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34186b34:	f003 0307 	and.w	r3, r3, #7
34186b38:	3b01      	subs	r3, #1
34186b3a:	2b06      	cmp	r3, #6
34186b3c:	f200 85c3 	bhi.w	341876c6 <HAL_RCCEx_GetPeriphCLKFreq+0x10d6>
34186b40:	a201      	add	r2, pc, #4	@ (adr r2, 34186b48 <HAL_RCCEx_GetPeriphCLKFreq+0x558>)
34186b42:	f852 f023 	ldr.w	pc, [r2, r3, lsl #2]
34186b46:	bf00      	nop
34186b48:	341868a1 	.word	0x341868a1
34186b4c:	34186b91 	.word	0x34186b91
34186b50:	34186bcf 	.word	0x34186bcf
34186b54:	34186b81 	.word	0x34186b81
34186b58:	34186b69 	.word	0x34186b69
34186b5c:	34186b65 	.word	0x34186b65
34186b60:	34186c0d 	.word	0x34186c0d
34186b64:	4851      	ldr	r0, [pc, #324]	@ (34186cac <HAL_RCCEx_GetPeriphCLKFreq+0x6bc>)
34186b66:	bd10      	pop	{r4, pc}
34186b68:	4a4a      	ldr	r2, [pc, #296]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b6a:	6853      	ldr	r3, [r2, #4]
34186b6c:	f013 0308 	ands.w	r3, r3, #8
34186b70:	f000 845d 	beq.w	3418742e <HAL_RCCEx_GetPeriphCLKFreq+0xe3e>
34186b74:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186b76:	484e      	ldr	r0, [pc, #312]	@ (34186cb0 <HAL_RCCEx_GetPeriphCLKFreq+0x6c0>)
34186b78:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186b7c:	40d8      	lsrs	r0, r3
34186b7e:	bd10      	pop	{r4, pc}
34186b80:	4b44      	ldr	r3, [pc, #272]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b82:	685b      	ldr	r3, [r3, #4]
34186b84:	f013 0304 	ands.w	r3, r3, #4
34186b88:	f040 8457 	bne.w	3418743a <HAL_RCCEx_GetPeriphCLKFreq+0xe4a>
34186b8c:	4618      	mov	r0, r3
34186b8e:	bd10      	pop	{r4, pc}
34186b90:	4a40      	ldr	r2, [pc, #256]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186b92:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186b96:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34186b9a:	f000 843c 	beq.w	34187416 <HAL_RCCEx_GetPeriphCLKFreq+0xe26>
34186b9e:	f8d2 00dc 	ldr.w	r0, [r2, #220]	@ 0xdc
34186ba2:	f8d2 30dc 	ldr.w	r3, [r2, #220]	@ 0xdc
34186ba6:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186baa:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186bae:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186bb2:	f100 0401 	add.w	r4, r0, #1
34186bb6:	f000 855c 	beq.w	34187672 <HAL_RCCEx_GetPeriphCLKFreq+0x1082>
34186bba:	f200 8513 	bhi.w	341875e4 <HAL_RCCEx_GetPeriphCLKFreq+0xff4>
34186bbe:	2b00      	cmp	r3, #0
34186bc0:	f000 855c 	beq.w	3418767c <HAL_RCCEx_GetPeriphCLKFreq+0x108c>
34186bc4:	f7fe f956 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34186bc8:	fbb0 f0f4 	udiv	r0, r0, r4
34186bcc:	bd10      	pop	{r4, pc}
34186bce:	4a31      	ldr	r2, [pc, #196]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186bd0:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186bd4:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34186bd8:	f000 841f 	beq.w	3418741a <HAL_RCCEx_GetPeriphCLKFreq+0xe2a>
34186bdc:	f8d2 00e0 	ldr.w	r0, [r2, #224]	@ 0xe0
34186be0:	f8d2 30e0 	ldr.w	r3, [r2, #224]	@ 0xe0
34186be4:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186be8:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186bec:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186bf0:	f100 0401 	add.w	r4, r0, #1
34186bf4:	f000 8521 	beq.w	3418763a <HAL_RCCEx_GetPeriphCLKFreq+0x104a>
34186bf8:	f200 8504 	bhi.w	34187604 <HAL_RCCEx_GetPeriphCLKFreq+0x1014>
34186bfc:	2b00      	cmp	r3, #0
34186bfe:	f000 8551 	beq.w	341876a4 <HAL_RCCEx_GetPeriphCLKFreq+0x10b4>
34186c02:	f7fe f937 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34186c06:	fbb0 f0f4 	udiv	r0, r0, r4
34186c0a:	bd10      	pop	{r4, pc}
34186c0c:	f7fb fff2 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186c10:	4b20      	ldr	r3, [pc, #128]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c12:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186c14:	f3c3 6301 	ubfx	r3, r3, #24, #2
34186c18:	40d8      	lsrs	r0, r3
34186c1a:	bd10      	pop	{r4, pc}
34186c1c:	4c1d      	ldr	r4, [pc, #116]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c1e:	f8d4 3144 	ldr.w	r3, [r4, #324]	@ 0x144
34186c22:	f003 0370 	and.w	r3, r3, #112	@ 0x70
34186c26:	2b40      	cmp	r3, #64	@ 0x40
34186c28:	f000 8367 	beq.w	341872fa <HAL_RCCEx_GetPeriphCLKFreq+0xd0a>
34186c2c:	f200 8118 	bhi.w	34186e60 <HAL_RCCEx_GetPeriphCLKFreq+0x870>
34186c30:	2b20      	cmp	r3, #32
34186c32:	f000 83b7 	beq.w	341873a4 <HAL_RCCEx_GetPeriphCLKFreq+0xdb4>
34186c36:	f200 82cd 	bhi.w	341871d4 <HAL_RCCEx_GetPeriphCLKFreq+0xbe4>
34186c3a:	2b00      	cmp	r3, #0
34186c3c:	f000 838b 	beq.w	34187356 <HAL_RCCEx_GetPeriphCLKFreq+0xd66>
34186c40:	f7fe fb46 	bl	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186c44:	4b13      	ldr	r3, [pc, #76]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c46:	f8d3 3144 	ldr.w	r3, [r3, #324]	@ 0x144
34186c4a:	f3c3 2307 	ubfx	r3, r3, #8, #8
34186c4e:	3301      	adds	r3, #1
34186c50:	fbb0 f0f3 	udiv	r0, r0, r3
34186c54:	bd10      	pop	{r4, pc}
34186c56:	4817      	ldr	r0, [pc, #92]	@ (34186cb4 <HAL_RCCEx_GetPeriphCLKFreq+0x6c4>)
34186c58:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186c5c:	f7ff bbc6 	b.w	341863ec <RCCEx_GetLPTIMCLKFreq>
34186c60:	4b0c      	ldr	r3, [pc, #48]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c62:	f8d3 3150 	ldr.w	r3, [r3, #336]	@ 0x150
34186c66:	f003 7340 	and.w	r3, r3, #50331648	@ 0x3000000
34186c6a:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34186c6e:	f000 8210 	beq.w	34187092 <HAL_RCCEx_GetPeriphCLKFreq+0xaa2>
34186c72:	f200 8120 	bhi.w	34186eb6 <HAL_RCCEx_GetPeriphCLKFreq+0x8c6>
34186c76:	2b00      	cmp	r3, #0
34186c78:	f47f ae12 	bne.w	341868a0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186c7c:	f7fb ffba 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186c80:	4b04      	ldr	r3, [pc, #16]	@ (34186c94 <HAL_RCCEx_GetPeriphCLKFreq+0x6a4>)
34186c82:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186c84:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186c86:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186c8a:	f3c3 4302 	ubfx	r3, r3, #16, #3
34186c8e:	40d0      	lsrs	r0, r2
34186c90:	40d8      	lsrs	r0, r3
34186c92:	bd10      	pop	{r4, pc}
34186c94:	56028000 	.word	0x56028000
34186c98:	07000c0c 	.word	0x07000c0c
34186c9c:	0700182c 	.word	0x0700182c
34186ca0:	07000c30 	.word	0x07000c30
34186ca4:	07000c20 	.word	0x07000c20
34186ca8:	03000c14 	.word	0x03000c14
34186cac:	00bb8000 	.word	0x00bb8000
34186cb0:	03d09000 	.word	0x03d09000
34186cb4:	07000c2c 	.word	0x07000c2c
34186cb8:	48c0      	ldr	r0, [pc, #768]	@ (34186fbc <HAL_RCCEx_GetPeriphCLKFreq+0x9cc>)
34186cba:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186cbe:	f7ff bb95 	b.w	341863ec <RCCEx_GetLPTIMCLKFreq>
34186cc2:	48bf      	ldr	r0, [pc, #764]	@ (34186fc0 <HAL_RCCEx_GetPeriphCLKFreq+0x9d0>)
34186cc4:	f7fe be42 	b.w	3418594c <RCCEx_GetUARTCLKFreq>
34186cc8:	48be      	ldr	r0, [pc, #760]	@ (34186fc4 <HAL_RCCEx_GetPeriphCLKFreq+0x9d4>)
34186cca:	f7fe bc05 	b.w	341854d8 <RCCEx_GetXSPICLKFreq>
34186cce:	4abe      	ldr	r2, [pc, #760]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186cd0:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34186cd4:	f003 0330 	and.w	r3, r3, #48	@ 0x30
34186cd8:	2b20      	cmp	r3, #32
34186cda:	f000 8254 	beq.w	34187186 <HAL_RCCEx_GetPeriphCLKFreq+0xb96>
34186cde:	f200 811c 	bhi.w	34186f1a <HAL_RCCEx_GetPeriphCLKFreq+0x92a>
34186ce2:	2b00      	cmp	r3, #0
34186ce4:	f47f addc 	bne.w	341868a0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186ce8:	f7fb ff84 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186cec:	4bb6      	ldr	r3, [pc, #728]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186cee:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186cf0:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186cf4:	40d8      	lsrs	r0, r3
34186cf6:	bd10      	pop	{r4, pc}
34186cf8:	4bb3      	ldr	r3, [pc, #716]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186cfa:	f8d3 315c 	ldr.w	r3, [r3, #348]	@ 0x15c
34186cfe:	f403 7340 	and.w	r3, r3, #768	@ 0x300
34186d02:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186d06:	f000 819d 	beq.w	34187044 <HAL_RCCEx_GetPeriphCLKFreq+0xa54>
34186d0a:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186d0e:	f000 818a 	beq.w	34187026 <HAL_RCCEx_GetPeriphCLKFreq+0xa36>
34186d12:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186d16:	f040 8184 	bne.w	34187022 <HAL_RCCEx_GetPeriphCLKFreq+0xa32>
34186d1a:	4bab      	ldr	r3, [pc, #684]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d1c:	6858      	ldr	r0, [r3, #4]
34186d1e:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186d22:	03c0      	lsls	r0, r0, #15
34186d24:	bd10      	pop	{r4, pc}
34186d26:	48a9      	ldr	r0, [pc, #676]	@ (34186fcc <HAL_RCCEx_GetPeriphCLKFreq+0x9dc>)
34186d28:	f7fe bf48 	b.w	34185bbc <RCCEx_GetSPICLKFreq>
34186d2c:	48a8      	ldr	r0, [pc, #672]	@ (34186fd0 <HAL_RCCEx_GetPeriphCLKFreq+0x9e0>)
34186d2e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d32:	f7ff ba83 	b.w	3418623c <RCCEx_GetI2CCLKFreq>
34186d36:	48a7      	ldr	r0, [pc, #668]	@ (34186fd4 <HAL_RCCEx_GetPeriphCLKFreq+0x9e4>)
34186d38:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d3c:	f7ff ba7e 	b.w	3418623c <RCCEx_GetI2CCLKFreq>
34186d40:	48a5      	ldr	r0, [pc, #660]	@ (34186fd8 <HAL_RCCEx_GetPeriphCLKFreq+0x9e8>)
34186d42:	f7fe be03 	b.w	3418594c <RCCEx_GetUARTCLKFreq>
34186d46:	48a5      	ldr	r0, [pc, #660]	@ (34186fdc <HAL_RCCEx_GetPeriphCLKFreq+0x9ec>)
34186d48:	f7fe bccc 	b.w	341856e4 <RCCEx_GetUSARTCLKFreq>
34186d4c:	48a4      	ldr	r0, [pc, #656]	@ (34186fe0 <HAL_RCCEx_GetPeriphCLKFreq+0x9f0>)
34186d4e:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186d52:	f7ff ba73 	b.w	3418623c <RCCEx_GetI2CCLKFreq>
34186d56:	48a3      	ldr	r0, [pc, #652]	@ (34186fe4 <HAL_RCCEx_GetPeriphCLKFreq+0x9f4>)
34186d58:	f7fe bcc4 	b.w	341856e4 <RCCEx_GetUSARTCLKFreq>
34186d5c:	f7fe bb48 	b.w	341853f0 <RCCEx_GetSPDIFRXCLKFreq.constprop.0>
34186d60:	48a1      	ldr	r0, [pc, #644]	@ (34186fe8 <HAL_RCCEx_GetPeriphCLKFreq+0x9f8>)
34186d62:	f7fe bf2b 	b.w	34185bbc <RCCEx_GetSPICLKFreq>
34186d66:	4a98      	ldr	r2, [pc, #608]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d68:	f8d2 3178 	ldr.w	r3, [r2, #376]	@ 0x178
34186d6c:	f403 63e0 	and.w	r3, r3, #1792	@ 0x700
34186d70:	f5b3 7f40 	cmp.w	r3, #768	@ 0x300
34186d74:	f000 8273 	beq.w	3418725e <HAL_RCCEx_GetPeriphCLKFreq+0xc6e>
34186d78:	d860      	bhi.n	34186e3c <HAL_RCCEx_GetPeriphCLKFreq+0x84c>
34186d7a:	f5b3 7f80 	cmp.w	r3, #256	@ 0x100
34186d7e:	f43f ad8f 	beq.w	341868a0 <HAL_RCCEx_GetPeriphCLKFreq+0x2b0>
34186d82:	f5b3 7f00 	cmp.w	r3, #512	@ 0x200
34186d86:	f000 829a 	beq.w	341872be <HAL_RCCEx_GetPeriphCLKFreq+0xcce>
34186d8a:	2b00      	cmp	r3, #0
34186d8c:	f040 8351 	bne.w	34187432 <HAL_RCCEx_GetPeriphCLKFreq+0xe42>
34186d90:	f7fb ff30 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186d94:	4b8c      	ldr	r3, [pc, #560]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186d96:	6a5a      	ldr	r2, [r3, #36]	@ 0x24
34186d98:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
34186d9a:	f3c2 5202 	ubfx	r2, r2, #20, #3
34186d9e:	f3c3 3302 	ubfx	r3, r3, #12, #3
34186da2:	40d0      	lsrs	r0, r2
34186da4:	40d8      	lsrs	r0, r3
34186da6:	bd10      	pop	{r4, pc}
34186da8:	4890      	ldr	r0, [pc, #576]	@ (34186fec <HAL_RCCEx_GetPeriphCLKFreq+0x9fc>)
34186daa:	f7ff b933 	b.w	34186014 <RCCEx_GetI3CCLKFreq>
34186dae:	4c86      	ldr	r4, [pc, #536]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186db0:	f8d4 3148 	ldr.w	r3, [r4, #328]	@ 0x148
34186db4:	f003 0303 	and.w	r3, r3, #3
34186db8:	2b02      	cmp	r3, #2
34186dba:	f000 80dd 	beq.w	34186f78 <HAL_RCCEx_GetPeriphCLKFreq+0x988>
34186dbe:	2b03      	cmp	r3, #3
34186dc0:	f000 80d4 	beq.w	34186f6c <HAL_RCCEx_GetPeriphCLKFreq+0x97c>
34186dc4:	2b01      	cmp	r3, #1
34186dc6:	f000 80f5 	beq.w	34186fb4 <HAL_RCCEx_GetPeriphCLKFreq+0x9c4>
34186dca:	f7fb ff13 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34186dce:	6a63      	ldr	r3, [r4, #36]	@ 0x24
34186dd0:	f3c3 5302 	ubfx	r3, r3, #20, #3
34186dd4:	40d8      	lsrs	r0, r3
34186dd6:	4b7c      	ldr	r3, [pc, #496]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186dd8:	f8d3 3148 	ldr.w	r3, [r3, #328]	@ 0x148
34186ddc:	f3c3 1303 	ubfx	r3, r3, #4, #4
34186de0:	3301      	adds	r3, #1
34186de2:	fbb0 f0f3 	udiv	r0, r0, r3
34186de6:	bd10      	pop	{r4, pc}
34186de8:	4a77      	ldr	r2, [pc, #476]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186dea:	f8d2 3158 	ldr.w	r3, [r2, #344]	@ 0x158
34186dee:	03d9      	lsls	r1, r3, #15
34186df0:	f57f ae06 	bpl.w	34186a00 <HAL_RCCEx_GetPeriphCLKFreq+0x410>
34186df4:	6850      	ldr	r0, [r2, #4]
34186df6:	f010 0010 	ands.w	r0, r0, #16
34186dfa:	d01c      	beq.n	34186e36 <HAL_RCCEx_GetPeriphCLKFreq+0x846>
34186dfc:	6d53      	ldr	r3, [r2, #84]	@ 0x54
34186dfe:	065b      	lsls	r3, r3, #25
34186e00:	f100 822b 	bmi.w	3418725a <HAL_RCCEx_GetPeriphCLKFreq+0xc6a>
34186e04:	487a      	ldr	r0, [pc, #488]	@ (34186ff0 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186e06:	4770      	bx	lr
34186e08:	487a      	ldr	r0, [pc, #488]	@ (34186ff4 <HAL_RCCEx_GetPeriphCLKFreq+0xa04>)
34186e0a:	f7fe bb65 	b.w	341854d8 <RCCEx_GetXSPICLKFreq>
34186e0e:	487a      	ldr	r0, [pc, #488]	@ (34186ff8 <HAL_RCCEx_GetPeriphCLKFreq+0xa08>)
34186e10:	f7fe bed4 	b.w	34185bbc <RCCEx_GetSPICLKFreq>
34186e14:	4879      	ldr	r0, [pc, #484]	@ (34186ffc <HAL_RCCEx_GetPeriphCLKFreq+0xa0c>)
34186e16:	f7ff b83d 	b.w	34185e94 <RCCEx_GetSAICLKFreq>
34186e1a:	4879      	ldr	r0, [pc, #484]	@ (34187000 <HAL_RCCEx_GetPeriphCLKFreq+0xa10>)
34186e1c:	f7fe bd96 	b.w	3418594c <RCCEx_GetUARTCLKFreq>
34186e20:	4878      	ldr	r0, [pc, #480]	@ (34187004 <HAL_RCCEx_GetPeriphCLKFreq+0xa14>)
34186e22:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34186e26:	f7ff bae1 	b.w	341863ec <RCCEx_GetLPTIMCLKFreq>
34186e2a:	4877      	ldr	r0, [pc, #476]	@ (34187008 <HAL_RCCEx_GetPeriphCLKFreq+0xa18>)
34186e2c:	f7fe bc5a 	b.w	341856e4 <RCCEx_GetUSARTCLKFreq>
34186e30:	4876      	ldr	r0, [pc, #472]	@ (3418700c <HAL_RCCEx_GetPeriphCLKFreq+0xa1c>)
34186e32:	f7fe bc57 	b.w	341856e4 <RCCEx_GetUSARTCLKFreq>
34186e36:	4770      	bx	lr
34186e38:	2000      	movs	r0, #0
34186e3a:	4770      	bx	lr
34186e3c:	f5b3 6fa0 	cmp.w	r3, #1280	@ 0x500
34186e40:	f000 8236 	beq.w	341872b0 <HAL_RCCEx_GetPeriphCLKFreq+0xcc0>
34186e44:	f5b3 6fc0 	cmp.w	r3, #1536	@ 0x600
34186e48:	f000 8227 	beq.w	3418729a <HAL_RCCEx_GetPeriphCLKFreq+0xcaa>
34186e4c:	f5b3 6f80 	cmp.w	r3, #1024	@ 0x400
34186e50:	f040 82eb 	bne.w	3418742a <HAL_RCCEx_GetPeriphCLKFreq+0xe3a>
34186e54:	4b5c      	ldr	r3, [pc, #368]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186e56:	6858      	ldr	r0, [r3, #4]
34186e58:	f3c0 0040 	ubfx	r0, r0, #1, #1
34186e5c:	03c0      	lsls	r0, r0, #15
34186e5e:	bd10      	pop	{r4, pc}
34186e60:	2b60      	cmp	r3, #96	@ 0x60
34186e62:	f000 8276 	beq.w	34187352 <HAL_RCCEx_GetPeriphCLKFreq+0xd62>
34186e66:	2b70      	cmp	r3, #112	@ 0x70
34186e68:	f000 826c 	beq.w	34187344 <HAL_RCCEx_GetPeriphCLKFreq+0xd54>
34186e6c:	2b50      	cmp	r3, #80	@ 0x50
34186e6e:	f040 82ce 	bne.w	3418740e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
34186e72:	6860      	ldr	r0, [r4, #4]
34186e74:	f010 0008 	ands.w	r0, r0, #8
34186e78:	f43f aee4 	beq.w	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186e7c:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186e7e:	4864      	ldr	r0, [pc, #400]	@ (34187010 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186e80:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186e84:	40d8      	lsrs	r0, r3
34186e86:	e6dd      	b.n	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34186e88:	f5b3 2fc0 	cmp.w	r3, #393216	@ 0x60000
34186e8c:	f000 8295 	beq.w	341873ba <HAL_RCCEx_GetPeriphCLKFreq+0xdca>
34186e90:	f5b3 2fe0 	cmp.w	r3, #458752	@ 0x70000
34186e94:	f000 8278 	beq.w	34187388 <HAL_RCCEx_GetPeriphCLKFreq+0xd98>
34186e98:	f5b3 2fa0 	cmp.w	r3, #327680	@ 0x50000
34186e9c:	f040 82d7 	bne.w	3418744e <HAL_RCCEx_GetPeriphCLKFreq+0xe5e>
34186ea0:	6863      	ldr	r3, [r4, #4]
34186ea2:	f013 0308 	ands.w	r3, r3, #8
34186ea6:	f000 82d0 	beq.w	3418744a <HAL_RCCEx_GetPeriphCLKFreq+0xe5a>
34186eaa:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186eac:	4858      	ldr	r0, [pc, #352]	@ (34187010 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186eae:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186eb2:	40d8      	lsrs	r0, r3
34186eb4:	bd10      	pop	{r4, pc}
34186eb6:	f1b3 7f40 	cmp.w	r3, #50331648	@ 0x3000000
34186eba:	f040 8291 	bne.w	341873e0 <HAL_RCCEx_GetPeriphCLKFreq+0xdf0>
34186ebe:	4a42      	ldr	r2, [pc, #264]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186ec0:	6853      	ldr	r3, [r2, #4]
34186ec2:	f013 0308 	ands.w	r3, r3, #8
34186ec6:	f000 8289 	beq.w	341873dc <HAL_RCCEx_GetPeriphCLKFreq+0xdec>
34186eca:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186ecc:	4850      	ldr	r0, [pc, #320]	@ (34187010 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186ece:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186ed2:	40d8      	lsrs	r0, r3
34186ed4:	bd10      	pop	{r4, pc}
34186ed6:	2b30      	cmp	r3, #48	@ 0x30
34186ed8:	f040 8293 	bne.w	34187402 <HAL_RCCEx_GetPeriphCLKFreq+0xe12>
34186edc:	4a3a      	ldr	r2, [pc, #232]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186ede:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34186ee2:	f013 0308 	ands.w	r3, r3, #8
34186ee6:	f000 828a 	beq.w	341873fe <HAL_RCCEx_GetPeriphCLKFreq+0xe0e>
34186eea:	f8d2 00d0 	ldr.w	r0, [r2, #208]	@ 0xd0
34186eee:	f8d2 30d0 	ldr.w	r3, [r2, #208]	@ 0xd0
34186ef2:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186ef6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186efa:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186efe:	f100 0401 	add.w	r4, r0, #1
34186f02:	f000 832d 	beq.w	34187560 <HAL_RCCEx_GetPeriphCLKFreq+0xf70>
34186f06:	f200 82d3 	bhi.w	341874b0 <HAL_RCCEx_GetPeriphCLKFreq+0xec0>
34186f0a:	2b00      	cmp	r3, #0
34186f0c:	f000 8348 	beq.w	341875a0 <HAL_RCCEx_GetPeriphCLKFreq+0xfb0>
34186f10:	f7fd ffb0 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34186f14:	fbb0 f0f4 	udiv	r0, r0, r4
34186f18:	bd10      	pop	{r4, pc}
34186f1a:	2b30      	cmp	r3, #48	@ 0x30
34186f1c:	f040 8269 	bne.w	341873f2 <HAL_RCCEx_GetPeriphCLKFreq+0xe02>
34186f20:	4a29      	ldr	r2, [pc, #164]	@ (34186fc8 <HAL_RCCEx_GetPeriphCLKFreq+0x9d8>)
34186f22:	6853      	ldr	r3, [r2, #4]
34186f24:	f013 0308 	ands.w	r3, r3, #8
34186f28:	f000 8261 	beq.w	341873ee <HAL_RCCEx_GetPeriphCLKFreq+0xdfe>
34186f2c:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34186f2e:	4838      	ldr	r0, [pc, #224]	@ (34187010 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186f30:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186f34:	40d8      	lsrs	r0, r3
34186f36:	bd10      	pop	{r4, pc}
34186f38:	f5b3 5f40 	cmp.w	r3, #12288	@ 0x3000
34186f3c:	f040 825d 	bne.w	341873fa <HAL_RCCEx_GetPeriphCLKFreq+0xe0a>
34186f40:	6863      	ldr	r3, [r4, #4]
34186f42:	f013 0310 	ands.w	r3, r3, #16
34186f46:	f040 8256 	bne.w	341873f6 <HAL_RCCEx_GetPeriphCLKFreq+0xe06>
34186f4a:	4618      	mov	r0, r3
34186f4c:	bd10      	pop	{r4, pc}
34186f4e:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
34186f52:	f040 8241 	bne.w	341873d8 <HAL_RCCEx_GetPeriphCLKFreq+0xde8>
34186f56:	6863      	ldr	r3, [r4, #4]
34186f58:	f013 0308 	ands.w	r3, r3, #8
34186f5c:	f000 823a 	beq.w	341873d4 <HAL_RCCEx_GetPeriphCLKFreq+0xde4>
34186f60:	6ca3      	ldr	r3, [r4, #72]	@ 0x48
34186f62:	482b      	ldr	r0, [pc, #172]	@ (34187010 <HAL_RCCEx_GetPeriphCLKFreq+0xa20>)
34186f64:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34186f68:	40d8      	lsrs	r0, r3
34186f6a:	bd10      	pop	{r4, pc}
34186f6c:	6860      	ldr	r0, [r4, #4]
34186f6e:	f010 0010 	ands.w	r0, r0, #16
34186f72:	bf18      	it	ne
34186f74:	481e      	ldrne	r0, [pc, #120]	@ (34186ff0 <HAL_RCCEx_GetPeriphCLKFreq+0xa00>)
34186f76:	e72e      	b.n	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186f78:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
34186f7c:	f410 5080 	ands.w	r0, r0, #4096	@ 0x1000
34186f80:	f43f af29 	beq.w	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186f84:	f8d4 00f4 	ldr.w	r0, [r4, #244]	@ 0xf4
34186f88:	f8d4 30f4 	ldr.w	r3, [r4, #244]	@ 0xf4
34186f8c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34186f90:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34186f94:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34186f98:	f100 0401 	add.w	r4, r0, #1
34186f9c:	f000 82b8 	beq.w	34187510 <HAL_RCCEx_GetPeriphCLKFreq+0xf20>
34186fa0:	f200 8259 	bhi.w	34187456 <HAL_RCCEx_GetPeriphCLKFreq+0xe66>
34186fa4:	2b00      	cmp	r3, #0
34186fa6:	f000 82ae 	beq.w	34187506 <HAL_RCCEx_GetPeriphCLKFreq+0xf16>
34186faa:	f7fd ff63 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34186fae:	fbb0 f0f4 	udiv	r0, r0, r4
34186fb2:	e710      	b.n	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186fb4:	f7fe f98c 	bl	341852d0 <RCCEx_GetCLKPCLKFreq.constprop.0>
34186fb8:	e70d      	b.n	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34186fba:	bf00      	nop
34186fbc:	0700102c 	.word	0x0700102c
34186fc0:	07001030 	.word	0x07001030
34186fc4:	03000414 	.word	0x03000414
34186fc8:	56028000 	.word	0x56028000
34186fcc:	07000420 	.word	0x07000420
34186fd0:	0700000c 	.word	0x0700000c
34186fd4:	0700040c 	.word	0x0700040c
34186fd8:	07000034 	.word	0x07000034
34186fdc:	07000030 	.word	0x07000030
34186fe0:	0700080c 	.word	0x0700080c
34186fe4:	07000830 	.word	0x07000830
34186fe8:	07000820 	.word	0x07000820
34186fec:	0700100c 	.word	0x0700100c
34186ff0:	02dc6c00 	.word	0x02dc6c00
34186ff4:	03000014 	.word	0x03000014
34186ff8:	07001020 	.word	0x07001020
34186ffc:	07001818 	.word	0x07001818
34187000:	07001c30 	.word	0x07001c30
34187004:	0700142c 	.word	0x0700142c
34187008:	07000430 	.word	0x07000430
3418700c:	07000434 	.word	0x07000434
34187010:	03d09000 	.word	0x03d09000
34187014:	6860      	ldr	r0, [r4, #4]
34187016:	f010 0010 	ands.w	r0, r0, #16
3418701a:	f43f ab72 	beq.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
3418701e:	48d1      	ldr	r0, [pc, #836]	@ (34187364 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187020:	bd10      	pop	{r4, pc}
34187022:	2000      	movs	r0, #0
34187024:	bd10      	pop	{r4, pc}
34187026:	4ad0      	ldr	r2, [pc, #832]	@ (34187368 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187028:	6850      	ldr	r0, [r2, #4]
3418702a:	f010 0010 	ands.w	r0, r0, #16
3418702e:	f43f ab68 	beq.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187032:	f8d2 315c 	ldr.w	r3, [r2, #348]	@ 0x15c
34187036:	48cb      	ldr	r0, [pc, #812]	@ (34187364 <HAL_RCCEx_GetPeriphCLKFreq+0xd74>)
34187038:	f3c3 3305 	ubfx	r3, r3, #12, #6
3418703c:	3301      	adds	r3, #1
3418703e:	fbb0 f0f3 	udiv	r0, r0, r3
34187042:	bd10      	pop	{r4, pc}
34187044:	4bc8      	ldr	r3, [pc, #800]	@ (34187368 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187046:	685b      	ldr	r3, [r3, #4]
34187048:	f013 0f01 	tst.w	r3, #1
3418704c:	bf14      	ite	ne
3418704e:	f44f 40fa 	movne.w	r0, #32000	@ 0x7d00
34187052:	2000      	moveq	r0, #0
34187054:	bd10      	pop	{r4, pc}
34187056:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
3418705a:	f410 2080 	ands.w	r0, r0, #262144	@ 0x40000
3418705e:	f43f ab50 	beq.w	34186702 <HAL_RCCEx_GetPeriphCLKFreq+0x112>
34187062:	f8d4 010c 	ldr.w	r0, [r4, #268]	@ 0x10c
34187066:	f8d4 310c 	ldr.w	r3, [r4, #268]	@ 0x10c
3418706a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418706e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187072:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187076:	f100 0401 	add.w	r4, r0, #1
3418707a:	f000 823f 	beq.w	341874fc <HAL_RCCEx_GetPeriphCLKFreq+0xf0c>
3418707e:	f200 81f3 	bhi.w	34187468 <HAL_RCCEx_GetPeriphCLKFreq+0xe78>
34187082:	2b00      	cmp	r3, #0
34187084:	f000 8249 	beq.w	3418751a <HAL_RCCEx_GetPeriphCLKFreq+0xf2a>
34187088:	f7fd fef4 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
3418708c:	fbb0 f0f4 	udiv	r0, r0, r4
34187090:	bd10      	pop	{r4, pc}
34187092:	4ab5      	ldr	r2, [pc, #724]	@ (34187368 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
34187094:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187098:	f413 4300 	ands.w	r3, r3, #32768	@ 0x8000
3418709c:	f000 8196 	beq.w	341873cc <HAL_RCCEx_GetPeriphCLKFreq+0xddc>
341870a0:	f8d2 0100 	ldr.w	r0, [r2, #256]	@ 0x100
341870a4:	f8d2 3100 	ldr.w	r3, [r2, #256]	@ 0x100
341870a8:	f3c0 4007 	ubfx	r0, r0, #16, #8
341870ac:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341870b0:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341870b4:	f100 0401 	add.w	r4, r0, #1
341870b8:	f000 8239 	beq.w	3418752e <HAL_RCCEx_GetPeriphCLKFreq+0xf3e>
341870bc:	f200 81dd 	bhi.w	3418747a <HAL_RCCEx_GetPeriphCLKFreq+0xe8a>
341870c0:	2b00      	cmp	r3, #0
341870c2:	f000 8243 	beq.w	3418754c <HAL_RCCEx_GetPeriphCLKFreq+0xf5c>
341870c6:	f7fd fed5 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
341870ca:	fbb0 f0f4 	udiv	r0, r0, r4
341870ce:	bd10      	pop	{r4, pc}
341870d0:	4aa5      	ldr	r2, [pc, #660]	@ (34187368 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341870d2:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341870d6:	f013 0304 	ands.w	r3, r3, #4
341870da:	f000 8179 	beq.w	341873d0 <HAL_RCCEx_GetPeriphCLKFreq+0xde0>
341870de:	f8d2 00cc 	ldr.w	r0, [r2, #204]	@ 0xcc
341870e2:	f8d2 30cc 	ldr.w	r3, [r2, #204]	@ 0xcc
341870e6:	f3c0 4007 	ubfx	r0, r0, #16, #8
341870ea:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341870ee:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341870f2:	f100 0401 	add.w	r4, r0, #1
341870f6:	f000 821f 	beq.w	34187538 <HAL_RCCEx_GetPeriphCLKFreq+0xf48>
341870fa:	f200 81f4 	bhi.w	341874e6 <HAL_RCCEx_GetPeriphCLKFreq+0xef6>
341870fe:	2b00      	cmp	r3, #0
34187100:	f000 8253 	beq.w	341875aa <HAL_RCCEx_GetPeriphCLKFreq+0xfba>
34187104:	f7fd feb6 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34187108:	fbb0 f0f4 	udiv	r0, r0, r4
3418710c:	bd10      	pop	{r4, pc}
3418710e:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187112:	f413 6300 	ands.w	r3, r3, #2048	@ 0x800
34187116:	f000 8176 	beq.w	34187406 <HAL_RCCEx_GetPeriphCLKFreq+0xe16>
3418711a:	f8d4 00f0 	ldr.w	r0, [r4, #240]	@ 0xf0
3418711e:	f8d4 30f0 	ldr.w	r3, [r4, #240]	@ 0xf0
34187122:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187126:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418712a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418712e:	f100 0401 	add.w	r4, r0, #1
34187132:	f000 81f7 	beq.w	34187524 <HAL_RCCEx_GetPeriphCLKFreq+0xf34>
34187136:	f200 81a9 	bhi.w	3418748c <HAL_RCCEx_GetPeriphCLKFreq+0xe9c>
3418713a:	2b00      	cmp	r3, #0
3418713c:	f000 820b 	beq.w	34187556 <HAL_RCCEx_GetPeriphCLKFreq+0xf66>
34187140:	f7fd fe98 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34187144:	fbb0 f0f4 	udiv	r0, r0, r4
34187148:	bd10      	pop	{r4, pc}
3418714a:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418714e:	f413 3380 	ands.w	r3, r3, #65536	@ 0x10000
34187152:	f000 8139 	beq.w	341873c8 <HAL_RCCEx_GetPeriphCLKFreq+0xdd8>
34187156:	f8d4 0104 	ldr.w	r0, [r4, #260]	@ 0x104
3418715a:	f8d4 3104 	ldr.w	r3, [r4, #260]	@ 0x104
3418715e:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187162:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187166:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418716a:	f100 0401 	add.w	r4, r0, #1
3418716e:	f000 820d 	beq.w	3418758c <HAL_RCCEx_GetPeriphCLKFreq+0xf9c>
34187172:	f200 8194 	bhi.w	3418749e <HAL_RCCEx_GetPeriphCLKFreq+0xeae>
34187176:	2b00      	cmp	r3, #0
34187178:	f000 820d 	beq.w	34187596 <HAL_RCCEx_GetPeriphCLKFreq+0xfa6>
3418717c:	f7fd fe7a 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34187180:	fbb0 f0f4 	udiv	r0, r0, r4
34187184:	bd10      	pop	{r4, pc}
34187186:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
3418718a:	f413 2300 	ands.w	r3, r3, #524288	@ 0x80000
3418718e:	f000 813c 	beq.w	3418740a <HAL_RCCEx_GetPeriphCLKFreq+0xe1a>
34187192:	f8d2 0110 	ldr.w	r0, [r2, #272]	@ 0x110
34187196:	f8d2 3110 	ldr.w	r3, [r2, #272]	@ 0x110
3418719a:	f3c0 4007 	ubfx	r0, r0, #16, #8
3418719e:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341871a2:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341871a6:	f100 0401 	add.w	r4, r0, #1
341871aa:	f000 81de 	beq.w	3418756a <HAL_RCCEx_GetPeriphCLKFreq+0xf7a>
341871ae:	f200 8191 	bhi.w	341874d4 <HAL_RCCEx_GetPeriphCLKFreq+0xee4>
341871b2:	2b00      	cmp	r3, #0
341871b4:	f000 81c5 	beq.w	34187542 <HAL_RCCEx_GetPeriphCLKFreq+0xf52>
341871b8:	f7fd fe5c 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
341871bc:	fbb0 f0f4 	udiv	r0, r0, r4
341871c0:	bd10      	pop	{r4, pc}
341871c2:	f1b2 5f40 	cmp.w	r2, #805306368	@ 0x30000000
341871c6:	f040 8144 	bne.w	34187452 <HAL_RCCEx_GetPeriphCLKFreq+0xe62>
341871ca:	f7fd ffc7 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341871ce:	fbb0 f0f4 	udiv	r0, r0, r4
341871d2:	bd10      	pop	{r4, pc}
341871d4:	2b30      	cmp	r3, #48	@ 0x30
341871d6:	f040 811a 	bne.w	3418740e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341871da:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341871de:	f010 0080 	ands.w	r0, r0, #128	@ 0x80
341871e2:	f43f ad2f 	beq.w	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341871e6:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
341871ea:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
341871ee:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341871f2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341871f6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341871fa:	f100 0401 	add.w	r4, r0, #1
341871fe:	f000 81bf 	beq.w	34187580 <HAL_RCCEx_GetPeriphCLKFreq+0xf90>
34187202:	f200 815e 	bhi.w	341874c2 <HAL_RCCEx_GetPeriphCLKFreq+0xed2>
34187206:	2b00      	cmp	r3, #0
34187208:	f000 81b4 	beq.w	34187574 <HAL_RCCEx_GetPeriphCLKFreq+0xf84>
3418720c:	f7fd fe32 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34187210:	fbb0 f0f4 	udiv	r0, r0, r4
34187214:	e516      	b.n	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187216:	f5b3 3f40 	cmp.w	r3, #196608	@ 0x30000
3418721a:	f040 816d 	bne.w	341874f8 <HAL_RCCEx_GetPeriphCLKFreq+0xf08>
3418721e:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
34187222:	f013 0380 	ands.w	r3, r3, #128	@ 0x80
34187226:	f000 810c 	beq.w	34187442 <HAL_RCCEx_GetPeriphCLKFreq+0xe52>
3418722a:	f8d4 00e0 	ldr.w	r0, [r4, #224]	@ 0xe0
3418722e:	f8d4 30e0 	ldr.w	r3, [r4, #224]	@ 0xe0
34187232:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187236:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418723a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418723e:	f100 0401 	add.w	r4, r0, #1
34187242:	f000 820c 	beq.w	3418765e <HAL_RCCEx_GetPeriphCLKFreq+0x106e>
34187246:	f200 81bd 	bhi.w	341875c4 <HAL_RCCEx_GetPeriphCLKFreq+0xfd4>
3418724a:	2b00      	cmp	r3, #0
3418724c:	f000 81e4 	beq.w	34187618 <HAL_RCCEx_GetPeriphCLKFreq+0x1028>
34187250:	f7fd fe10 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34187254:	fbb0 f0f4 	udiv	r0, r0, r4
34187258:	bd10      	pop	{r4, pc}
3418725a:	4844      	ldr	r0, [pc, #272]	@ (3418736c <HAL_RCCEx_GetPeriphCLKFreq+0xd7c>)
3418725c:	4770      	bx	lr
3418725e:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
34187262:	f413 5300 	ands.w	r3, r3, #8192	@ 0x2000
34187266:	f000 80dc 	beq.w	34187422 <HAL_RCCEx_GetPeriphCLKFreq+0xe32>
3418726a:	f8d2 00f8 	ldr.w	r0, [r2, #248]	@ 0xf8
3418726e:	f8d2 30f8 	ldr.w	r3, [r2, #248]	@ 0xf8
34187272:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187276:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
3418727a:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
3418727e:	f100 0401 	add.w	r4, r0, #1
34187282:	f000 81e3 	beq.w	3418764c <HAL_RCCEx_GetPeriphCLKFreq+0x105c>
34187286:	f200 81a5 	bhi.w	341875d4 <HAL_RCCEx_GetPeriphCLKFreq+0xfe4>
3418728a:	2b00      	cmp	r3, #0
3418728c:	f000 8200 	beq.w	34187690 <HAL_RCCEx_GetPeriphCLKFreq+0x10a0>
34187290:	f7fd fdf0 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
34187294:	fbb0 f0f4 	udiv	r0, r0, r4
34187298:	bd10      	pop	{r4, pc}
3418729a:	6853      	ldr	r3, [r2, #4]
3418729c:	0718      	lsls	r0, r3, #28
3418729e:	f140 80c2 	bpl.w	34187426 <HAL_RCCEx_GetPeriphCLKFreq+0xe36>
341872a2:	4b31      	ldr	r3, [pc, #196]	@ (34187368 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341872a4:	4832      	ldr	r0, [pc, #200]	@ (34187370 <HAL_RCCEx_GetPeriphCLKFreq+0xd80>)
341872a6:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
341872a8:	f3c3 13c1 	ubfx	r3, r3, #7, #2
341872ac:	40d8      	lsrs	r0, r3
341872ae:	bd10      	pop	{r4, pc}
341872b0:	6853      	ldr	r3, [r2, #4]
341872b2:	f013 0304 	ands.w	r3, r3, #4
341872b6:	f040 80be 	bne.w	34187436 <HAL_RCCEx_GetPeriphCLKFreq+0xe46>
341872ba:	4618      	mov	r0, r3
341872bc:	bd10      	pop	{r4, pc}
341872be:	f8d2 3240 	ldr.w	r3, [r2, #576]	@ 0x240
341872c2:	05dc      	lsls	r4, r3, #23
341872c4:	f140 80a5 	bpl.w	34187412 <HAL_RCCEx_GetPeriphCLKFreq+0xe22>
341872c8:	4b27      	ldr	r3, [pc, #156]	@ (34187368 <HAL_RCCEx_GetPeriphCLKFreq+0xd78>)
341872ca:	f8d3 00e4 	ldr.w	r0, [r3, #228]	@ 0xe4
341872ce:	f8d3 30e4 	ldr.w	r3, [r3, #228]	@ 0xe4
341872d2:	f3c0 4007 	ubfx	r0, r0, #16, #8
341872d6:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341872da:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341872de:	f100 0401 	add.w	r4, r0, #1
341872e2:	f000 81c1 	beq.w	34187668 <HAL_RCCEx_GetPeriphCLKFreq+0x1078>
341872e6:	f200 8185 	bhi.w	341875f4 <HAL_RCCEx_GetPeriphCLKFreq+0x1004>
341872ea:	2b00      	cmp	r3, #0
341872ec:	f000 81d5 	beq.w	3418769a <HAL_RCCEx_GetPeriphCLKFreq+0x10aa>
341872f0:	f7fd fdc0 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
341872f4:	fbb0 f0f4 	udiv	r0, r0, r4
341872f8:	bd10      	pop	{r4, pc}
341872fa:	6860      	ldr	r0, [r4, #4]
341872fc:	f010 0004 	ands.w	r0, r0, #4
34187300:	f43f aca0 	beq.w	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187304:	481b      	ldr	r0, [pc, #108]	@ (34187374 <HAL_RCCEx_GetPeriphCLKFreq+0xd84>)
34187306:	e49d      	b.n	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187308:	f8d4 3240 	ldr.w	r3, [r4, #576]	@ 0x240
3418730c:	f013 0340 	ands.w	r3, r3, #64	@ 0x40
34187310:	f000 8095 	beq.w	3418743e <HAL_RCCEx_GetPeriphCLKFreq+0xe4e>
34187314:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
34187318:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
3418731c:	f3c0 4007 	ubfx	r0, r0, #16, #8
34187320:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
34187324:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
34187328:	f100 0401 	add.w	r4, r0, #1
3418732c:	f000 8180 	beq.w	34187630 <HAL_RCCEx_GetPeriphCLKFreq+0x1040>
34187330:	f200 8140 	bhi.w	341875b4 <HAL_RCCEx_GetPeriphCLKFreq+0xfc4>
34187334:	2b00      	cmp	r3, #0
34187336:	f000 8176 	beq.w	34187626 <HAL_RCCEx_GetPeriphCLKFreq+0x1036>
3418733a:	f7fd fd9b 	bl	34184e74 <HAL_RCCEx_GetPLL2CLKFreq>
3418733e:	fbb0 f0f4 	udiv	r0, r0, r4
34187342:	bd10      	pop	{r4, pc}
34187344:	f7fb fc56 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
34187348:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418734a:	f3c3 6301 	ubfx	r3, r3, #24, #2
3418734e:	40d8      	lsrs	r0, r3
34187350:	e478      	b.n	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187352:	4809      	ldr	r0, [pc, #36]	@ (34187378 <HAL_RCCEx_GetPeriphCLKFreq+0xd88>)
34187354:	e476      	b.n	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187356:	f7fb fc4d 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
3418735a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418735c:	f3c3 5302 	ubfx	r3, r3, #20, #3
34187360:	40d8      	lsrs	r0, r3
34187362:	e46f      	b.n	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187364:	02dc6c00 	.word	0x02dc6c00
34187368:	56028000 	.word	0x56028000
3418736c:	016e3600 	.word	0x016e3600
34187370:	03d09000 	.word	0x03d09000
34187374:	003d0900 	.word	0x003d0900
34187378:	00bb8000 	.word	0x00bb8000
3418737c:	6863      	ldr	r3, [r4, #4]
3418737e:	f013 0304 	ands.w	r3, r3, #4
34187382:	d160      	bne.n	34187446 <HAL_RCCEx_GetPeriphCLKFreq+0xe56>
34187384:	4618      	mov	r0, r3
34187386:	bd10      	pop	{r4, pc}
34187388:	f7fb fc34 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
3418738c:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418738e:	f3c3 6301 	ubfx	r3, r3, #24, #2
34187392:	40d8      	lsrs	r0, r3
34187394:	bd10      	pop	{r4, pc}
34187396:	f7fb fc2d 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
3418739a:	6a63      	ldr	r3, [r4, #36]	@ 0x24
3418739c:	f3c3 5302 	ubfx	r3, r3, #20, #3
341873a0:	40d8      	lsrs	r0, r3
341873a2:	bd10      	pop	{r4, pc}
341873a4:	f8d4 0240 	ldr.w	r0, [r4, #576]	@ 0x240
341873a8:	f010 0040 	ands.w	r0, r0, #64	@ 0x40
341873ac:	f43f ac4a 	beq.w	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341873b0:	f8d4 00dc 	ldr.w	r0, [r4, #220]	@ 0xdc
341873b4:	f8d4 30dc 	ldr.w	r3, [r4, #220]	@ 0xdc
341873b8:	e719      	b.n	341871ee <HAL_RCCEx_GetPeriphCLKFreq+0xbfe>
341873ba:	48c7      	ldr	r0, [pc, #796]	@ (341876d8 <HAL_RCCEx_GetPeriphCLKFreq+0x10e8>)
341873bc:	bd10      	pop	{r4, pc}
341873be:	f7fd fc9f 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341873c2:	fbb0 f0f4 	udiv	r0, r0, r4
341873c6:	bd10      	pop	{r4, pc}
341873c8:	4618      	mov	r0, r3
341873ca:	bd10      	pop	{r4, pc}
341873cc:	4618      	mov	r0, r3
341873ce:	bd10      	pop	{r4, pc}
341873d0:	4618      	mov	r0, r3
341873d2:	bd10      	pop	{r4, pc}
341873d4:	4618      	mov	r0, r3
341873d6:	bd10      	pop	{r4, pc}
341873d8:	2000      	movs	r0, #0
341873da:	bd10      	pop	{r4, pc}
341873dc:	4618      	mov	r0, r3
341873de:	bd10      	pop	{r4, pc}
341873e0:	2000      	movs	r0, #0
341873e2:	bd10      	pop	{r4, pc}
341873e4:	f7fd fe00 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
341873e8:	fbb0 f0f4 	udiv	r0, r0, r4
341873ec:	bd10      	pop	{r4, pc}
341873ee:	4618      	mov	r0, r3
341873f0:	bd10      	pop	{r4, pc}
341873f2:	2000      	movs	r0, #0
341873f4:	bd10      	pop	{r4, pc}
341873f6:	48b9      	ldr	r0, [pc, #740]	@ (341876dc <HAL_RCCEx_GetPeriphCLKFreq+0x10ec>)
341873f8:	bd10      	pop	{r4, pc}
341873fa:	2000      	movs	r0, #0
341873fc:	bd10      	pop	{r4, pc}
341873fe:	4618      	mov	r0, r3
34187400:	bd10      	pop	{r4, pc}
34187402:	2000      	movs	r0, #0
34187404:	bd10      	pop	{r4, pc}
34187406:	4618      	mov	r0, r3
34187408:	bd10      	pop	{r4, pc}
3418740a:	4618      	mov	r0, r3
3418740c:	bd10      	pop	{r4, pc}
3418740e:	2000      	movs	r0, #0
34187410:	e418      	b.n	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187412:	2000      	movs	r0, #0
34187414:	bd10      	pop	{r4, pc}
34187416:	4618      	mov	r0, r3
34187418:	bd10      	pop	{r4, pc}
3418741a:	4618      	mov	r0, r3
3418741c:	bd10      	pop	{r4, pc}
3418741e:	2000      	movs	r0, #0
34187420:	bd10      	pop	{r4, pc}
34187422:	4618      	mov	r0, r3
34187424:	bd10      	pop	{r4, pc}
34187426:	2000      	movs	r0, #0
34187428:	bd10      	pop	{r4, pc}
3418742a:	2000      	movs	r0, #0
3418742c:	bd10      	pop	{r4, pc}
3418742e:	4618      	mov	r0, r3
34187430:	bd10      	pop	{r4, pc}
34187432:	2000      	movs	r0, #0
34187434:	bd10      	pop	{r4, pc}
34187436:	48aa      	ldr	r0, [pc, #680]	@ (341876e0 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187438:	bd10      	pop	{r4, pc}
3418743a:	48a9      	ldr	r0, [pc, #676]	@ (341876e0 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
3418743c:	bd10      	pop	{r4, pc}
3418743e:	4618      	mov	r0, r3
34187440:	bd10      	pop	{r4, pc}
34187442:	4618      	mov	r0, r3
34187444:	bd10      	pop	{r4, pc}
34187446:	48a6      	ldr	r0, [pc, #664]	@ (341876e0 <HAL_RCCEx_GetPeriphCLKFreq+0x10f0>)
34187448:	bd10      	pop	{r4, pc}
3418744a:	4618      	mov	r0, r3
3418744c:	bd10      	pop	{r4, pc}
3418744e:	2000      	movs	r0, #0
34187450:	bd10      	pop	{r4, pc}
34187452:	2000      	movs	r0, #0
34187454:	bd10      	pop	{r4, pc}
34187456:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418745a:	f040 8114 	bne.w	34187686 <HAL_RCCEx_GetPeriphCLKFreq+0x1096>
3418745e:	f7fd fe7d 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34187462:	fbb0 f0f4 	udiv	r0, r0, r4
34187466:	e4b6      	b.n	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187468:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418746c:	f040 810e 	bne.w	3418768c <HAL_RCCEx_GetPeriphCLKFreq+0x109c>
34187470:	f7fd fe74 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34187474:	fbb0 f0f4 	udiv	r0, r0, r4
34187478:	bd10      	pop	{r4, pc}
3418747a:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
3418747e:	f040 80ea 	bne.w	34187656 <HAL_RCCEx_GetPeriphCLKFreq+0x1066>
34187482:	f7fd fe6b 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34187486:	fbb0 f0f4 	udiv	r0, r0, r4
3418748a:	bd10      	pop	{r4, pc}
3418748c:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187490:	f040 80c0 	bne.w	34187614 <HAL_RCCEx_GetPeriphCLKFreq+0x1024>
34187494:	f7fd fe62 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
34187498:	fbb0 f0f4 	udiv	r0, r0, r4
3418749c:	bd10      	pop	{r4, pc}
3418749e:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874a2:	f040 80da 	bne.w	3418765a <HAL_RCCEx_GetPeriphCLKFreq+0x106a>
341874a6:	f7fd fe59 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341874aa:	fbb0 f0f4 	udiv	r0, r0, r4
341874ae:	bd10      	pop	{r4, pc}
341874b0:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874b4:	f040 80c8 	bne.w	34187648 <HAL_RCCEx_GetPeriphCLKFreq+0x1058>
341874b8:	f7fd fe50 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341874bc:	fbb0 f0f4 	udiv	r0, r0, r4
341874c0:	bd10      	pop	{r4, pc}
341874c2:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874c6:	d1a2      	bne.n	3418740e <HAL_RCCEx_GetPeriphCLKFreq+0xe1e>
341874c8:	f7fd fe48 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341874cc:	fbb0 f0f4 	udiv	r0, r0, r4
341874d0:	f7ff bbb8 	b.w	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
341874d4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874d8:	f040 80a3 	bne.w	34187622 <HAL_RCCEx_GetPeriphCLKFreq+0x1032>
341874dc:	f7fd fe3e 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341874e0:	fbb0 f0f4 	udiv	r0, r0, r4
341874e4:	bd10      	pop	{r4, pc}
341874e6:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341874ea:	f040 80ab 	bne.w	34187644 <HAL_RCCEx_GetPeriphCLKFreq+0x1054>
341874ee:	f7fd fe35 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341874f2:	fbb0 f0f4 	udiv	r0, r0, r4
341874f6:	bd10      	pop	{r4, pc}
341874f8:	2000      	movs	r0, #0
341874fa:	bd10      	pop	{r4, pc}
341874fc:	f7fd fd74 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187500:	fbb0 f0f4 	udiv	r0, r0, r4
34187504:	bd10      	pop	{r4, pc}
34187506:	f7fd fbfb 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418750a:	fbb0 f0f4 	udiv	r0, r0, r4
3418750e:	e462      	b.n	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
34187510:	f7fd fd6a 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187514:	fbb0 f0f4 	udiv	r0, r0, r4
34187518:	e45d      	b.n	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
3418751a:	f7fd fbf1 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418751e:	fbb0 f0f4 	udiv	r0, r0, r4
34187522:	bd10      	pop	{r4, pc}
34187524:	f7fd fd60 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187528:	fbb0 f0f4 	udiv	r0, r0, r4
3418752c:	bd10      	pop	{r4, pc}
3418752e:	f7fd fd5b 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187532:	fbb0 f0f4 	udiv	r0, r0, r4
34187536:	bd10      	pop	{r4, pc}
34187538:	f7fd fd56 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
3418753c:	fbb0 f0f4 	udiv	r0, r0, r4
34187540:	bd10      	pop	{r4, pc}
34187542:	f7fd fbdd 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34187546:	fbb0 f0f4 	udiv	r0, r0, r4
3418754a:	bd10      	pop	{r4, pc}
3418754c:	f7fd fbd8 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34187550:	fbb0 f0f4 	udiv	r0, r0, r4
34187554:	bd10      	pop	{r4, pc}
34187556:	f7fd fbd3 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418755a:	fbb0 f0f4 	udiv	r0, r0, r4
3418755e:	bd10      	pop	{r4, pc}
34187560:	f7fd fd42 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187564:	fbb0 f0f4 	udiv	r0, r0, r4
34187568:	bd10      	pop	{r4, pc}
3418756a:	f7fd fd3d 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
3418756e:	fbb0 f0f4 	udiv	r0, r0, r4
34187572:	bd10      	pop	{r4, pc}
34187574:	f7fd fbc4 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34187578:	fbb0 f0f4 	udiv	r0, r0, r4
3418757c:	f7ff bb62 	b.w	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
34187580:	f7fd fd32 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187584:	fbb0 f0f4 	udiv	r0, r0, r4
34187588:	f7ff bb5c 	b.w	34186c44 <HAL_RCCEx_GetPeriphCLKFreq+0x654>
3418758c:	f7fd fd2c 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187590:	fbb0 f0f4 	udiv	r0, r0, r4
34187594:	bd10      	pop	{r4, pc}
34187596:	f7fd fbb3 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418759a:	fbb0 f0f4 	udiv	r0, r0, r4
3418759e:	bd10      	pop	{r4, pc}
341875a0:	f7fd fbae 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341875a4:	fbb0 f0f4 	udiv	r0, r0, r4
341875a8:	bd10      	pop	{r4, pc}
341875aa:	f7fd fba9 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341875ae:	fbb0 f0f4 	udiv	r0, r0, r4
341875b2:	bd10      	pop	{r4, pc}
341875b4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341875b8:	d17f      	bne.n	341876ba <HAL_RCCEx_GetPeriphCLKFreq+0x10ca>
341875ba:	f7fd fdcf 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341875be:	fbb0 f0f4 	udiv	r0, r0, r4
341875c2:	bd10      	pop	{r4, pc}
341875c4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341875c8:	d173      	bne.n	341876b2 <HAL_RCCEx_GetPeriphCLKFreq+0x10c2>
341875ca:	f7fd fdc7 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341875ce:	fbb0 f0f4 	udiv	r0, r0, r4
341875d2:	bd10      	pop	{r4, pc}
341875d4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341875d8:	d171      	bne.n	341876be <HAL_RCCEx_GetPeriphCLKFreq+0x10ce>
341875da:	f7fd fdbf 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341875de:	fbb0 f0f4 	udiv	r0, r0, r4
341875e2:	bd10      	pop	{r4, pc}
341875e4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341875e8:	d165      	bne.n	341876b6 <HAL_RCCEx_GetPeriphCLKFreq+0x10c6>
341875ea:	f7fd fdb7 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341875ee:	fbb0 f0f4 	udiv	r0, r0, r4
341875f2:	bd10      	pop	{r4, pc}
341875f4:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
341875f8:	d159      	bne.n	341876ae <HAL_RCCEx_GetPeriphCLKFreq+0x10be>
341875fa:	f7fd fdaf 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
341875fe:	fbb0 f0f4 	udiv	r0, r0, r4
34187602:	bd10      	pop	{r4, pc}
34187604:	f1b3 5f40 	cmp.w	r3, #805306368	@ 0x30000000
34187608:	d15b      	bne.n	341876c2 <HAL_RCCEx_GetPeriphCLKFreq+0x10d2>
3418760a:	f7fd fda7 	bl	3418515c <HAL_RCCEx_GetPLL4CLKFreq>
3418760e:	fbb0 f0f4 	udiv	r0, r0, r4
34187612:	bd10      	pop	{r4, pc}
34187614:	2000      	movs	r0, #0
34187616:	bd10      	pop	{r4, pc}
34187618:	f7fd fb72 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418761c:	fbb0 f0f4 	udiv	r0, r0, r4
34187620:	bd10      	pop	{r4, pc}
34187622:	2000      	movs	r0, #0
34187624:	bd10      	pop	{r4, pc}
34187626:	f7fd fb6b 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418762a:	fbb0 f0f4 	udiv	r0, r0, r4
3418762e:	bd10      	pop	{r4, pc}
34187630:	f7fd fcda 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187634:	fbb0 f0f4 	udiv	r0, r0, r4
34187638:	bd10      	pop	{r4, pc}
3418763a:	f7fd fcd5 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
3418763e:	fbb0 f0f4 	udiv	r0, r0, r4
34187642:	bd10      	pop	{r4, pc}
34187644:	2000      	movs	r0, #0
34187646:	bd10      	pop	{r4, pc}
34187648:	2000      	movs	r0, #0
3418764a:	bd10      	pop	{r4, pc}
3418764c:	f7fd fccc 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187650:	fbb0 f0f4 	udiv	r0, r0, r4
34187654:	bd10      	pop	{r4, pc}
34187656:	2000      	movs	r0, #0
34187658:	bd10      	pop	{r4, pc}
3418765a:	2000      	movs	r0, #0
3418765c:	bd10      	pop	{r4, pc}
3418765e:	f7fd fcc3 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187662:	fbb0 f0f4 	udiv	r0, r0, r4
34187666:	bd10      	pop	{r4, pc}
34187668:	f7fd fcbe 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
3418766c:	fbb0 f0f4 	udiv	r0, r0, r4
34187670:	bd10      	pop	{r4, pc}
34187672:	f7fd fcb9 	bl	34184fe8 <HAL_RCCEx_GetPLL3CLKFreq>
34187676:	fbb0 f0f4 	udiv	r0, r0, r4
3418767a:	bd10      	pop	{r4, pc}
3418767c:	f7fd fb40 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34187680:	fbb0 f0f4 	udiv	r0, r0, r4
34187684:	bd10      	pop	{r4, pc}
34187686:	2000      	movs	r0, #0
34187688:	f7ff bba5 	b.w	34186dd6 <HAL_RCCEx_GetPeriphCLKFreq+0x7e6>
3418768c:	2000      	movs	r0, #0
3418768e:	bd10      	pop	{r4, pc}
34187690:	f7fd fb36 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
34187694:	fbb0 f0f4 	udiv	r0, r0, r4
34187698:	bd10      	pop	{r4, pc}
3418769a:	f7fd fb31 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
3418769e:	fbb0 f0f4 	udiv	r0, r0, r4
341876a2:	bd10      	pop	{r4, pc}
341876a4:	f7fd fb2c 	bl	34184d00 <HAL_RCCEx_GetPLL1CLKFreq>
341876a8:	fbb0 f0f4 	udiv	r0, r0, r4
341876ac:	bd10      	pop	{r4, pc}
341876ae:	2000      	movs	r0, #0
341876b0:	bd10      	pop	{r4, pc}
341876b2:	2000      	movs	r0, #0
341876b4:	bd10      	pop	{r4, pc}
341876b6:	2000      	movs	r0, #0
341876b8:	bd10      	pop	{r4, pc}
341876ba:	2000      	movs	r0, #0
341876bc:	bd10      	pop	{r4, pc}
341876be:	2000      	movs	r0, #0
341876c0:	bd10      	pop	{r4, pc}
341876c2:	2000      	movs	r0, #0
341876c4:	bd10      	pop	{r4, pc}
341876c6:	f7fb fa95 	bl	34182bf4 <HAL_RCC_GetSysClockFreq>
341876ca:	4b06      	ldr	r3, [pc, #24]	@ (341876e4 <HAL_RCCEx_GetPeriphCLKFreq+0x10f4>)
341876cc:	6a5b      	ldr	r3, [r3, #36]	@ 0x24
341876ce:	f3c3 5302 	ubfx	r3, r3, #20, #3
341876d2:	40d8      	lsrs	r0, r3
341876d4:	bd10      	pop	{r4, pc}
341876d6:	bf00      	nop
341876d8:	00bb8000 	.word	0x00bb8000
341876dc:	02dc6c00 	.word	0x02dc6c00
341876e0:	003d0900 	.word	0x003d0900
341876e4:	56028000 	.word	0x56028000

341876e8 <HAL_UART_Transmit>:
341876e8:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
341876ec:	4698      	mov	r8, r3
341876ee:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
341876f2:	2b20      	cmp	r3, #32
341876f4:	d16d      	bne.n	341877d2 <HAL_UART_Transmit+0xea>
341876f6:	460f      	mov	r7, r1
341876f8:	b109      	cbz	r1, 341876fe <HAL_UART_Transmit+0x16>
341876fa:	4616      	mov	r6, r2
341876fc:	b912      	cbnz	r2, 34187704 <HAL_UART_Transmit+0x1c>
341876fe:	2001      	movs	r0, #1
34187700:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187704:	2321      	movs	r3, #33	@ 0x21
34187706:	f04f 0900 	mov.w	r9, #0
3418770a:	4604      	mov	r4, r0
3418770c:	f8c0 9090 	str.w	r9, [r0, #144]	@ 0x90
34187710:	f8c0 3088 	str.w	r3, [r0, #136]	@ 0x88
34187714:	f7fa f80a 	bl	3418172c <HAL_GetTick>
34187718:	68a3      	ldr	r3, [r4, #8]
3418771a:	f8a4 6054 	strh.w	r6, [r4, #84]	@ 0x54
3418771e:	f5b3 5f80 	cmp.w	r3, #4096	@ 0x1000
34187722:	f8a4 6056 	strh.w	r6, [r4, #86]	@ 0x56
34187726:	4605      	mov	r5, r0
34187728:	464e      	mov	r6, r9
3418772a:	d055      	beq.n	341877d8 <HAL_UART_Transmit+0xf0>
3418772c:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187730:	6823      	ldr	r3, [r4, #0]
34187732:	b292      	uxth	r2, r2
34187734:	b342      	cbz	r2, 34187788 <HAL_UART_Transmit+0xa0>
34187736:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
3418773a:	d03d      	beq.n	341877b8 <HAL_UART_Transmit+0xd0>
3418773c:	f1b8 0f00 	cmp.w	r8, #0
34187740:	d057      	beq.n	341877f2 <HAL_UART_Transmit+0x10a>
34187742:	69da      	ldr	r2, [r3, #28]
34187744:	0612      	lsls	r2, r2, #24
34187746:	d409      	bmi.n	3418775c <HAL_UART_Transmit+0x74>
34187748:	f7f9 fff0 	bl	3418172c <HAL_GetTick>
3418774c:	1b40      	subs	r0, r0, r5
3418774e:	4580      	cmp	r8, r0
34187750:	d354      	bcc.n	341877fc <HAL_UART_Transmit+0x114>
34187752:	6823      	ldr	r3, [r4, #0]
34187754:	681a      	ldr	r2, [r3, #0]
34187756:	69da      	ldr	r2, [r3, #28]
34187758:	0612      	lsls	r2, r2, #24
3418775a:	d5f5      	bpl.n	34187748 <HAL_UART_Transmit+0x60>
3418775c:	2f00      	cmp	r7, #0
3418775e:	d032      	beq.n	341877c6 <HAL_UART_Transmit+0xde>
34187760:	f817 2b01 	ldrb.w	r2, [r7], #1
34187764:	629a      	str	r2, [r3, #40]	@ 0x28
34187766:	f8d4 2088 	ldr.w	r2, [r4, #136]	@ 0x88
3418776a:	f002 0221 	and.w	r2, r2, #33	@ 0x21
3418776e:	2a21      	cmp	r2, #33	@ 0x21
34187770:	d1c5      	bne.n	341876fe <HAL_UART_Transmit+0x16>
34187772:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187776:	3a01      	subs	r2, #1
34187778:	b292      	uxth	r2, r2
3418777a:	f8a4 2056 	strh.w	r2, [r4, #86]	@ 0x56
3418777e:	f8b4 2056 	ldrh.w	r2, [r4, #86]	@ 0x56
34187782:	b292      	uxth	r2, r2
34187784:	2a00      	cmp	r2, #0
34187786:	d1d6      	bne.n	34187736 <HAL_UART_Transmit+0x4e>
34187788:	f1b8 3fff 	cmp.w	r8, #4294967295	@ 0xffffffff
3418778c:	d02a      	beq.n	341877e4 <HAL_UART_Transmit+0xfc>
3418778e:	f1b8 0f00 	cmp.w	r8, #0
34187792:	d039      	beq.n	34187808 <HAL_UART_Transmit+0x120>
34187794:	69db      	ldr	r3, [r3, #28]
34187796:	0659      	lsls	r1, r3, #25
34187798:	d409      	bmi.n	341877ae <HAL_UART_Transmit+0xc6>
3418779a:	f7f9 ffc7 	bl	3418172c <HAL_GetTick>
3418779e:	1b43      	subs	r3, r0, r5
341877a0:	4598      	cmp	r8, r3
341877a2:	d32b      	bcc.n	341877fc <HAL_UART_Transmit+0x114>
341877a4:	6823      	ldr	r3, [r4, #0]
341877a6:	681a      	ldr	r2, [r3, #0]
341877a8:	69db      	ldr	r3, [r3, #28]
341877aa:	0659      	lsls	r1, r3, #25
341877ac:	d5f5      	bpl.n	3418779a <HAL_UART_Transmit+0xb2>
341877ae:	2320      	movs	r3, #32
341877b0:	2000      	movs	r0, #0
341877b2:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
341877b6:	e7a3      	b.n	34187700 <HAL_UART_Transmit+0x18>
341877b8:	69da      	ldr	r2, [r3, #28]
341877ba:	0610      	lsls	r0, r2, #24
341877bc:	d4ce      	bmi.n	3418775c <HAL_UART_Transmit+0x74>
341877be:	69da      	ldr	r2, [r3, #28]
341877c0:	0610      	lsls	r0, r2, #24
341877c2:	d5f9      	bpl.n	341877b8 <HAL_UART_Transmit+0xd0>
341877c4:	e7ca      	b.n	3418775c <HAL_UART_Transmit+0x74>
341877c6:	f836 2b02 	ldrh.w	r2, [r6], #2
341877ca:	f3c2 0208 	ubfx	r2, r2, #0, #9
341877ce:	629a      	str	r2, [r3, #40]	@ 0x28
341877d0:	e7c9      	b.n	34187766 <HAL_UART_Transmit+0x7e>
341877d2:	2002      	movs	r0, #2
341877d4:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
341877d8:	6923      	ldr	r3, [r4, #16]
341877da:	2b00      	cmp	r3, #0
341877dc:	d1a6      	bne.n	3418772c <HAL_UART_Transmit+0x44>
341877de:	463e      	mov	r6, r7
341877e0:	461f      	mov	r7, r3
341877e2:	e7a3      	b.n	3418772c <HAL_UART_Transmit+0x44>
341877e4:	69da      	ldr	r2, [r3, #28]
341877e6:	0652      	lsls	r2, r2, #25
341877e8:	d4e1      	bmi.n	341877ae <HAL_UART_Transmit+0xc6>
341877ea:	69da      	ldr	r2, [r3, #28]
341877ec:	0652      	lsls	r2, r2, #25
341877ee:	d4de      	bmi.n	341877ae <HAL_UART_Transmit+0xc6>
341877f0:	e7f8      	b.n	341877e4 <HAL_UART_Transmit+0xfc>
341877f2:	69da      	ldr	r2, [r3, #28]
341877f4:	0611      	lsls	r1, r2, #24
341877f6:	d4b1      	bmi.n	3418775c <HAL_UART_Transmit+0x74>
341877f8:	f7f9 ff98 	bl	3418172c <HAL_GetTick>
341877fc:	2320      	movs	r3, #32
341877fe:	2003      	movs	r0, #3
34187800:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187804:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34187808:	69db      	ldr	r3, [r3, #28]
3418780a:	065b      	lsls	r3, r3, #25
3418780c:	d5f4      	bpl.n	341877f8 <HAL_UART_Transmit+0x110>
3418780e:	e7ce      	b.n	341877ae <HAL_UART_Transmit+0xc6>

34187810 <UART_AdvFeatureConfig>:
34187810:	6a83      	ldr	r3, [r0, #40]	@ 0x28
34187812:	b410      	push	{r4}
34187814:	071a      	lsls	r2, r3, #28
34187816:	d506      	bpl.n	34187826 <UART_AdvFeatureConfig+0x16>
34187818:	6801      	ldr	r1, [r0, #0]
3418781a:	6b84      	ldr	r4, [r0, #56]	@ 0x38
3418781c:	684a      	ldr	r2, [r1, #4]
3418781e:	f422 4200 	bic.w	r2, r2, #32768	@ 0x8000
34187822:	4322      	orrs	r2, r4
34187824:	604a      	str	r2, [r1, #4]
34187826:	07dc      	lsls	r4, r3, #31
34187828:	d506      	bpl.n	34187838 <UART_AdvFeatureConfig+0x28>
3418782a:	6801      	ldr	r1, [r0, #0]
3418782c:	6ac4      	ldr	r4, [r0, #44]	@ 0x2c
3418782e:	684a      	ldr	r2, [r1, #4]
34187830:	f422 3200 	bic.w	r2, r2, #131072	@ 0x20000
34187834:	4322      	orrs	r2, r4
34187836:	604a      	str	r2, [r1, #4]
34187838:	0799      	lsls	r1, r3, #30
3418783a:	d506      	bpl.n	3418784a <UART_AdvFeatureConfig+0x3a>
3418783c:	6801      	ldr	r1, [r0, #0]
3418783e:	6b04      	ldr	r4, [r0, #48]	@ 0x30
34187840:	684a      	ldr	r2, [r1, #4]
34187842:	f422 3280 	bic.w	r2, r2, #65536	@ 0x10000
34187846:	4322      	orrs	r2, r4
34187848:	604a      	str	r2, [r1, #4]
3418784a:	075a      	lsls	r2, r3, #29
3418784c:	d506      	bpl.n	3418785c <UART_AdvFeatureConfig+0x4c>
3418784e:	6801      	ldr	r1, [r0, #0]
34187850:	6b44      	ldr	r4, [r0, #52]	@ 0x34
34187852:	684a      	ldr	r2, [r1, #4]
34187854:	f422 2280 	bic.w	r2, r2, #262144	@ 0x40000
34187858:	4322      	orrs	r2, r4
3418785a:	604a      	str	r2, [r1, #4]
3418785c:	06dc      	lsls	r4, r3, #27
3418785e:	d506      	bpl.n	3418786e <UART_AdvFeatureConfig+0x5e>
34187860:	6801      	ldr	r1, [r0, #0]
34187862:	6bc4      	ldr	r4, [r0, #60]	@ 0x3c
34187864:	688a      	ldr	r2, [r1, #8]
34187866:	f422 5280 	bic.w	r2, r2, #4096	@ 0x1000
3418786a:	4322      	orrs	r2, r4
3418786c:	608a      	str	r2, [r1, #8]
3418786e:	0699      	lsls	r1, r3, #26
34187870:	d506      	bpl.n	34187880 <UART_AdvFeatureConfig+0x70>
34187872:	6801      	ldr	r1, [r0, #0]
34187874:	6c04      	ldr	r4, [r0, #64]	@ 0x40
34187876:	688a      	ldr	r2, [r1, #8]
34187878:	f422 5200 	bic.w	r2, r2, #8192	@ 0x2000
3418787c:	4322      	orrs	r2, r4
3418787e:	608a      	str	r2, [r1, #8]
34187880:	065a      	lsls	r2, r3, #25
34187882:	d50a      	bpl.n	3418789a <UART_AdvFeatureConfig+0x8a>
34187884:	6801      	ldr	r1, [r0, #0]
34187886:	6c44      	ldr	r4, [r0, #68]	@ 0x44
34187888:	684a      	ldr	r2, [r1, #4]
3418788a:	f5b4 1f80 	cmp.w	r4, #1048576	@ 0x100000
3418788e:	f422 1280 	bic.w	r2, r2, #1048576	@ 0x100000
34187892:	ea42 0204 	orr.w	r2, r2, r4
34187896:	604a      	str	r2, [r1, #4]
34187898:	d00b      	beq.n	341878b2 <UART_AdvFeatureConfig+0xa2>
3418789a:	061b      	lsls	r3, r3, #24
3418789c:	d506      	bpl.n	341878ac <UART_AdvFeatureConfig+0x9c>
3418789e:	6802      	ldr	r2, [r0, #0]
341878a0:	6cc1      	ldr	r1, [r0, #76]	@ 0x4c
341878a2:	6853      	ldr	r3, [r2, #4]
341878a4:	f423 2300 	bic.w	r3, r3, #524288	@ 0x80000
341878a8:	430b      	orrs	r3, r1
341878aa:	6053      	str	r3, [r2, #4]
341878ac:	f85d 4b04 	ldr.w	r4, [sp], #4
341878b0:	4770      	bx	lr
341878b2:	684a      	ldr	r2, [r1, #4]
341878b4:	6c84      	ldr	r4, [r0, #72]	@ 0x48
341878b6:	f422 02c0 	bic.w	r2, r2, #6291456	@ 0x600000
341878ba:	4322      	orrs	r2, r4
341878bc:	604a      	str	r2, [r1, #4]
341878be:	e7ec      	b.n	3418789a <UART_AdvFeatureConfig+0x8a>

341878c0 <UART_CheckIdleState>:
341878c0:	b538      	push	{r3, r4, r5, lr}
341878c2:	2300      	movs	r3, #0
341878c4:	4604      	mov	r4, r0
341878c6:	f8c0 3090 	str.w	r3, [r0, #144]	@ 0x90
341878ca:	f7f9 ff2f 	bl	3418172c <HAL_GetTick>
341878ce:	6821      	ldr	r1, [r4, #0]
341878d0:	4605      	mov	r5, r0
341878d2:	680b      	ldr	r3, [r1, #0]
341878d4:	071b      	lsls	r3, r3, #28
341878d6:	d40f      	bmi.n	341878f8 <UART_CheckIdleState+0x38>
341878d8:	680b      	ldr	r3, [r1, #0]
341878da:	075a      	lsls	r2, r3, #29
341878dc:	d431      	bmi.n	34187942 <UART_CheckIdleState+0x82>
341878de:	2300      	movs	r3, #0
341878e0:	2220      	movs	r2, #32
341878e2:	4618      	mov	r0, r3
341878e4:	f8c4 2088 	str.w	r2, [r4, #136]	@ 0x88
341878e8:	f8c4 208c 	str.w	r2, [r4, #140]	@ 0x8c
341878ec:	66e3      	str	r3, [r4, #108]	@ 0x6c
341878ee:	6723      	str	r3, [r4, #112]	@ 0x70
341878f0:	2300      	movs	r3, #0
341878f2:	f884 3084 	strb.w	r3, [r4, #132]	@ 0x84
341878f6:	bd38      	pop	{r3, r4, r5, pc}
341878f8:	69cb      	ldr	r3, [r1, #28]
341878fa:	0298      	lsls	r0, r3, #10
341878fc:	d4ec      	bmi.n	341878d8 <UART_CheckIdleState+0x18>
341878fe:	e00b      	b.n	34187918 <UART_CheckIdleState+0x58>
34187900:	681a      	ldr	r2, [r3, #0]
34187902:	0752      	lsls	r2, r2, #29
34187904:	d505      	bpl.n	34187912 <UART_CheckIdleState+0x52>
34187906:	69da      	ldr	r2, [r3, #28]
34187908:	0710      	lsls	r0, r2, #28
3418790a:	d44b      	bmi.n	341879a4 <UART_CheckIdleState+0xe4>
3418790c:	69da      	ldr	r2, [r3, #28]
3418790e:	0512      	lsls	r2, r2, #20
34187910:	d476      	bmi.n	34187a00 <UART_CheckIdleState+0x140>
34187912:	69db      	ldr	r3, [r3, #28]
34187914:	0298      	lsls	r0, r3, #10
34187916:	d4df      	bmi.n	341878d8 <UART_CheckIdleState+0x18>
34187918:	f7f9 ff08 	bl	3418172c <HAL_GetTick>
3418791c:	6823      	ldr	r3, [r4, #0]
3418791e:	1b42      	subs	r2, r0, r5
34187920:	f1b2 7f00 	cmp.w	r2, #33554432	@ 0x2000000
34187924:	4619      	mov	r1, r3
34187926:	d3eb      	bcc.n	34187900 <UART_CheckIdleState+0x40>
34187928:	e853 2f00 	ldrex	r2, [r3]
3418792c:	f022 0280 	bic.w	r2, r2, #128	@ 0x80
34187930:	e843 2100 	strex	r1, r2, [r3]
34187934:	2900      	cmp	r1, #0
34187936:	d1f7      	bne.n	34187928 <UART_CheckIdleState+0x68>
34187938:	2320      	movs	r3, #32
3418793a:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
3418793e:	2003      	movs	r0, #3
34187940:	e7d6      	b.n	341878f0 <UART_CheckIdleState+0x30>
34187942:	69cb      	ldr	r3, [r1, #28]
34187944:	025b      	lsls	r3, r3, #9
34187946:	d4ca      	bmi.n	341878de <UART_CheckIdleState+0x1e>
34187948:	e00d      	b.n	34187966 <UART_CheckIdleState+0xa6>
3418794a:	681a      	ldr	r2, [r3, #0]
3418794c:	0750      	lsls	r0, r2, #29
3418794e:	d507      	bpl.n	34187960 <UART_CheckIdleState+0xa0>
34187950:	69da      	ldr	r2, [r3, #28]
34187952:	0711      	lsls	r1, r2, #28
34187954:	f100 8082 	bmi.w	34187a5c <UART_CheckIdleState+0x19c>
34187958:	69da      	ldr	r2, [r3, #28]
3418795a:	0512      	lsls	r2, r2, #20
3418795c:	f100 80ac 	bmi.w	34187ab8 <UART_CheckIdleState+0x1f8>
34187960:	69db      	ldr	r3, [r3, #28]
34187962:	025b      	lsls	r3, r3, #9
34187964:	d4bb      	bmi.n	341878de <UART_CheckIdleState+0x1e>
34187966:	f7f9 fee1 	bl	3418172c <HAL_GetTick>
3418796a:	1b43      	subs	r3, r0, r5
3418796c:	f1b3 7f00 	cmp.w	r3, #33554432	@ 0x2000000
34187970:	6823      	ldr	r3, [r4, #0]
34187972:	d3ea      	bcc.n	3418794a <UART_CheckIdleState+0x8a>
34187974:	e853 2f00 	ldrex	r2, [r3]
34187978:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
3418797c:	e843 2100 	strex	r1, r2, [r3]
34187980:	2900      	cmp	r1, #0
34187982:	d1f7      	bne.n	34187974 <UART_CheckIdleState+0xb4>
34187984:	f103 0208 	add.w	r2, r3, #8
34187988:	e852 2f00 	ldrex	r2, [r2]
3418798c:	f022 0201 	bic.w	r2, r2, #1
34187990:	f103 0008 	add.w	r0, r3, #8
34187994:	e840 2100 	strex	r1, r2, [r0]
34187998:	2900      	cmp	r1, #0
3418799a:	d1f3      	bne.n	34187984 <UART_CheckIdleState+0xc4>
3418799c:	2320      	movs	r3, #32
3418799e:	f8c4 308c 	str.w	r3, [r4, #140]	@ 0x8c
341879a2:	e7cc      	b.n	3418793e <UART_CheckIdleState+0x7e>
341879a4:	2208      	movs	r2, #8
341879a6:	621a      	str	r2, [r3, #32]
341879a8:	e853 2f00 	ldrex	r2, [r3]
341879ac:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
341879b0:	e843 2100 	strex	r1, r2, [r3]
341879b4:	2900      	cmp	r1, #0
341879b6:	d1f7      	bne.n	341879a8 <UART_CheckIdleState+0xe8>
341879b8:	4856      	ldr	r0, [pc, #344]	@ (34187b14 <UART_CheckIdleState+0x254>)
341879ba:	f103 0208 	add.w	r2, r3, #8
341879be:	e852 2f00 	ldrex	r2, [r2]
341879c2:	4002      	ands	r2, r0
341879c4:	f103 0508 	add.w	r5, r3, #8
341879c8:	e845 2100 	strex	r1, r2, [r5]
341879cc:	2900      	cmp	r1, #0
341879ce:	d1f4      	bne.n	341879ba <UART_CheckIdleState+0xfa>
341879d0:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
341879d2:	2a01      	cmp	r2, #1
341879d4:	d00b      	beq.n	341879ee <UART_CheckIdleState+0x12e>
341879d6:	2200      	movs	r2, #0
341879d8:	2020      	movs	r0, #32
341879da:	2108      	movs	r1, #8
341879dc:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
341879e0:	6762      	str	r2, [r4, #116]	@ 0x74
341879e2:	66e2      	str	r2, [r4, #108]	@ 0x6c
341879e4:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
341879e8:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
341879ec:	e79c      	b.n	34187928 <UART_CheckIdleState+0x68>
341879ee:	e853 2f00 	ldrex	r2, [r3]
341879f2:	f022 0210 	bic.w	r2, r2, #16
341879f6:	e843 2100 	strex	r1, r2, [r3]
341879fa:	2900      	cmp	r1, #0
341879fc:	d1f7      	bne.n	341879ee <UART_CheckIdleState+0x12e>
341879fe:	e7ea      	b.n	341879d6 <UART_CheckIdleState+0x116>
34187a00:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34187a04:	621a      	str	r2, [r3, #32]
34187a06:	e853 2f00 	ldrex	r2, [r3]
34187a0a:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187a0e:	e843 2100 	strex	r1, r2, [r3]
34187a12:	2900      	cmp	r1, #0
34187a14:	d1f7      	bne.n	34187a06 <UART_CheckIdleState+0x146>
34187a16:	483f      	ldr	r0, [pc, #252]	@ (34187b14 <UART_CheckIdleState+0x254>)
34187a18:	f103 0208 	add.w	r2, r3, #8
34187a1c:	e852 2f00 	ldrex	r2, [r2]
34187a20:	4002      	ands	r2, r0
34187a22:	f103 0508 	add.w	r5, r3, #8
34187a26:	e845 2100 	strex	r1, r2, [r5]
34187a2a:	2900      	cmp	r1, #0
34187a2c:	d1f4      	bne.n	34187a18 <UART_CheckIdleState+0x158>
34187a2e:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187a30:	2a01      	cmp	r2, #1
34187a32:	d00a      	beq.n	34187a4a <UART_CheckIdleState+0x18a>
34187a34:	2200      	movs	r2, #0
34187a36:	2120      	movs	r1, #32
34187a38:	6762      	str	r2, [r4, #116]	@ 0x74
34187a3a:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34187a3e:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187a42:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187a44:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187a48:	e76e      	b.n	34187928 <UART_CheckIdleState+0x68>
34187a4a:	e853 2f00 	ldrex	r2, [r3]
34187a4e:	f022 0210 	bic.w	r2, r2, #16
34187a52:	e843 2100 	strex	r1, r2, [r3]
34187a56:	2900      	cmp	r1, #0
34187a58:	d1f7      	bne.n	34187a4a <UART_CheckIdleState+0x18a>
34187a5a:	e7eb      	b.n	34187a34 <UART_CheckIdleState+0x174>
34187a5c:	2208      	movs	r2, #8
34187a5e:	621a      	str	r2, [r3, #32]
34187a60:	e853 2f00 	ldrex	r2, [r3]
34187a64:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187a68:	e843 2100 	strex	r1, r2, [r3]
34187a6c:	2900      	cmp	r1, #0
34187a6e:	d1f7      	bne.n	34187a60 <UART_CheckIdleState+0x1a0>
34187a70:	4828      	ldr	r0, [pc, #160]	@ (34187b14 <UART_CheckIdleState+0x254>)
34187a72:	f103 0208 	add.w	r2, r3, #8
34187a76:	e852 2f00 	ldrex	r2, [r2]
34187a7a:	4002      	ands	r2, r0
34187a7c:	f103 0508 	add.w	r5, r3, #8
34187a80:	e845 2100 	strex	r1, r2, [r5]
34187a84:	2900      	cmp	r1, #0
34187a86:	d1f4      	bne.n	34187a72 <UART_CheckIdleState+0x1b2>
34187a88:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187a8a:	2a01      	cmp	r2, #1
34187a8c:	d00b      	beq.n	34187aa6 <UART_CheckIdleState+0x1e6>
34187a8e:	2200      	movs	r2, #0
34187a90:	2020      	movs	r0, #32
34187a92:	2108      	movs	r1, #8
34187a94:	f8c4 008c 	str.w	r0, [r4, #140]	@ 0x8c
34187a98:	6762      	str	r2, [r4, #116]	@ 0x74
34187a9a:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187a9c:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187aa0:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187aa4:	e766      	b.n	34187974 <UART_CheckIdleState+0xb4>
34187aa6:	e853 2f00 	ldrex	r2, [r3]
34187aaa:	f022 0210 	bic.w	r2, r2, #16
34187aae:	e843 2100 	strex	r1, r2, [r3]
34187ab2:	2900      	cmp	r1, #0
34187ab4:	d1f7      	bne.n	34187aa6 <UART_CheckIdleState+0x1e6>
34187ab6:	e7ea      	b.n	34187a8e <UART_CheckIdleState+0x1ce>
34187ab8:	f44f 6200 	mov.w	r2, #2048	@ 0x800
34187abc:	621a      	str	r2, [r3, #32]
34187abe:	e853 2f00 	ldrex	r2, [r3]
34187ac2:	f422 7290 	bic.w	r2, r2, #288	@ 0x120
34187ac6:	e843 2100 	strex	r1, r2, [r3]
34187aca:	2900      	cmp	r1, #0
34187acc:	d1f7      	bne.n	34187abe <UART_CheckIdleState+0x1fe>
34187ace:	4811      	ldr	r0, [pc, #68]	@ (34187b14 <UART_CheckIdleState+0x254>)
34187ad0:	f103 0208 	add.w	r2, r3, #8
34187ad4:	e852 2f00 	ldrex	r2, [r2]
34187ad8:	4002      	ands	r2, r0
34187ada:	f103 0508 	add.w	r5, r3, #8
34187ade:	e845 2100 	strex	r1, r2, [r5]
34187ae2:	2900      	cmp	r1, #0
34187ae4:	d1f4      	bne.n	34187ad0 <UART_CheckIdleState+0x210>
34187ae6:	6ee2      	ldr	r2, [r4, #108]	@ 0x6c
34187ae8:	2a01      	cmp	r2, #1
34187aea:	d00a      	beq.n	34187b02 <UART_CheckIdleState+0x242>
34187aec:	2200      	movs	r2, #0
34187aee:	2120      	movs	r1, #32
34187af0:	6762      	str	r2, [r4, #116]	@ 0x74
34187af2:	f8c4 108c 	str.w	r1, [r4, #140]	@ 0x8c
34187af6:	f884 2084 	strb.w	r2, [r4, #132]	@ 0x84
34187afa:	66e2      	str	r2, [r4, #108]	@ 0x6c
34187afc:	f8c4 1090 	str.w	r1, [r4, #144]	@ 0x90
34187b00:	e738      	b.n	34187974 <UART_CheckIdleState+0xb4>
34187b02:	e853 2f00 	ldrex	r2, [r3]
34187b06:	f022 0210 	bic.w	r2, r2, #16
34187b0a:	e843 2100 	strex	r1, r2, [r3]
34187b0e:	2900      	cmp	r1, #0
34187b10:	d1f7      	bne.n	34187b02 <UART_CheckIdleState+0x242>
34187b12:	e7eb      	b.n	34187aec <UART_CheckIdleState+0x22c>
34187b14:	effffffe 	.word	0xeffffffe

34187b18 <HAL_UART_Init>:
34187b18:	2800      	cmp	r0, #0
34187b1a:	f000 80e2 	beq.w	34187ce2 <HAL_UART_Init+0x1ca>
34187b1e:	f8d0 3088 	ldr.w	r3, [r0, #136]	@ 0x88
34187b22:	b570      	push	{r4, r5, r6, lr}
34187b24:	4604      	mov	r4, r0
34187b26:	2b00      	cmp	r3, #0
34187b28:	d061      	beq.n	34187bee <HAL_UART_Init+0xd6>
34187b2a:	2324      	movs	r3, #36	@ 0x24
34187b2c:	6825      	ldr	r5, [r4, #0]
34187b2e:	f8c4 3088 	str.w	r3, [r4, #136]	@ 0x88
34187b32:	682b      	ldr	r3, [r5, #0]
34187b34:	6aa2      	ldr	r2, [r4, #40]	@ 0x28
34187b36:	f023 0301 	bic.w	r3, r3, #1
34187b3a:	602b      	str	r3, [r5, #0]
34187b3c:	2a00      	cmp	r2, #0
34187b3e:	d152      	bne.n	34187be6 <HAL_UART_Init+0xce>
34187b40:	6926      	ldr	r6, [r4, #16]
34187b42:	68a3      	ldr	r3, [r4, #8]
34187b44:	6961      	ldr	r1, [r4, #20]
34187b46:	4333      	orrs	r3, r6
34187b48:	6828      	ldr	r0, [r5, #0]
34187b4a:	69e2      	ldr	r2, [r4, #28]
34187b4c:	430b      	orrs	r3, r1
34187b4e:	499a      	ldr	r1, [pc, #616]	@ (34187db8 <HAL_UART_Init+0x2a0>)
34187b50:	4313      	orrs	r3, r2
34187b52:	4001      	ands	r1, r0
34187b54:	430b      	orrs	r3, r1
34187b56:	602b      	str	r3, [r5, #0]
34187b58:	686b      	ldr	r3, [r5, #4]
34187b5a:	68e0      	ldr	r0, [r4, #12]
34187b5c:	4997      	ldr	r1, [pc, #604]	@ (34187dbc <HAL_UART_Init+0x2a4>)
34187b5e:	f423 5340 	bic.w	r3, r3, #12288	@ 0x3000
34187b62:	4303      	orrs	r3, r0
34187b64:	428d      	cmp	r5, r1
34187b66:	606b      	str	r3, [r5, #4]
34187b68:	6a66      	ldr	r6, [r4, #36]	@ 0x24
34187b6a:	69a3      	ldr	r3, [r4, #24]
34187b6c:	f000 8113 	beq.w	34187d96 <HAL_UART_Init+0x27e>
34187b70:	f101 4170 	add.w	r1, r1, #4026531840	@ 0xf0000000
34187b74:	428d      	cmp	r5, r1
34187b76:	f000 80b9 	beq.w	34187cec <HAL_UART_Init+0x1d4>
34187b7a:	68a9      	ldr	r1, [r5, #8]
34187b7c:	6a20      	ldr	r0, [r4, #32]
34187b7e:	f021 416e 	bic.w	r1, r1, #3992977408	@ 0xee000000
34187b82:	f421 6130 	bic.w	r1, r1, #2816	@ 0xb00
34187b86:	4303      	orrs	r3, r0
34187b88:	430b      	orrs	r3, r1
34187b8a:	60ab      	str	r3, [r5, #8]
34187b8c:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187b8e:	498c      	ldr	r1, [pc, #560]	@ (34187dc0 <HAL_UART_Init+0x2a8>)
34187b90:	f023 030f 	bic.w	r3, r3, #15
34187b94:	4333      	orrs	r3, r6
34187b96:	428d      	cmp	r5, r1
34187b98:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187b9a:	d02d      	beq.n	34187bf8 <HAL_UART_Init+0xe0>
34187b9c:	4b89      	ldr	r3, [pc, #548]	@ (34187dc4 <HAL_UART_Init+0x2ac>)
34187b9e:	429d      	cmp	r5, r3
34187ba0:	d065      	beq.n	34187c6e <HAL_UART_Init+0x156>
34187ba2:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187ba6:	429d      	cmp	r5, r3
34187ba8:	f000 8098 	beq.w	34187cdc <HAL_UART_Init+0x1c4>
34187bac:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187bb0:	429d      	cmp	r5, r3
34187bb2:	f000 8088 	beq.w	34187cc6 <HAL_UART_Init+0x1ae>
34187bb6:	f1b5 2f50 	cmp.w	r5, #1342197760	@ 0x50005000
34187bba:	f000 8094 	beq.w	34187ce6 <HAL_UART_Init+0x1ce>
34187bbe:	4b82      	ldr	r3, [pc, #520]	@ (34187dc8 <HAL_UART_Init+0x2b0>)
34187bc0:	429d      	cmp	r5, r3
34187bc2:	f000 80da 	beq.w	34187d7a <HAL_UART_Init+0x262>
34187bc6:	4b81      	ldr	r3, [pc, #516]	@ (34187dcc <HAL_UART_Init+0x2b4>)
34187bc8:	429d      	cmp	r5, r3
34187bca:	f000 80cc 	beq.w	34187d66 <HAL_UART_Init+0x24e>
34187bce:	f503 6380 	add.w	r3, r3, #1024	@ 0x400
34187bd2:	429d      	cmp	r5, r3
34187bd4:	f000 80d4 	beq.w	34187d80 <HAL_UART_Init+0x268>
34187bd8:	4b7d      	ldr	r3, [pc, #500]	@ (34187dd0 <HAL_UART_Init+0x2b8>)
34187bda:	429d      	cmp	r5, r3
34187bdc:	f040 80d3 	bne.w	34187d86 <HAL_UART_Init+0x26e>
34187be0:	f44f 3180 	mov.w	r1, #65536	@ 0x10000
34187be4:	e00a      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187be6:	4620      	mov	r0, r4
34187be8:	f7ff fe12 	bl	34187810 <UART_AdvFeatureConfig>
34187bec:	e7a8      	b.n	34187b40 <HAL_UART_Init+0x28>
34187bee:	f880 3084 	strb.w	r3, [r0, #132]	@ 0x84
34187bf2:	f000 f9dd 	bl	34187fb0 <HAL_UART_MspInit>
34187bf6:	e798      	b.n	34187b2a <HAL_UART_Init+0x12>
34187bf8:	f44f 7180 	mov.w	r1, #256	@ 0x100
34187bfc:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187c00:	f04f 0000 	mov.w	r0, #0
34187c04:	d03a      	beq.n	34187c7c <HAL_UART_Init+0x164>
34187c06:	f7fe fcf3 	bl	341865f0 <HAL_RCCEx_GetPeriphCLKFreq>
34187c0a:	b1c8      	cbz	r0, 34187c40 <HAL_UART_Init+0x128>
34187c0c:	4a71      	ldr	r2, [pc, #452]	@ (34187dd4 <HAL_UART_Init+0x2bc>)
34187c0e:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187c10:	6863      	ldr	r3, [r4, #4]
34187c12:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187c16:	f64f 72ef 	movw	r2, #65519	@ 0xffef
34187c1a:	fbb0 f0f1 	udiv	r0, r0, r1
34187c1e:	eb00 0053 	add.w	r0, r0, r3, lsr #1
34187c22:	fbb0 f0f3 	udiv	r0, r0, r3
34187c26:	f1a0 0310 	sub.w	r3, r0, #16
34187c2a:	4293      	cmp	r3, r2
34187c2c:	d84e      	bhi.n	34187ccc <HAL_UART_Init+0x1b4>
34187c2e:	2200      	movs	r2, #0
34187c30:	f04f 1101 	mov.w	r1, #65537	@ 0x10001
34187c34:	6823      	ldr	r3, [r4, #0]
34187c36:	60d8      	str	r0, [r3, #12]
34187c38:	6762      	str	r2, [r4, #116]	@ 0x74
34187c3a:	66a1      	str	r1, [r4, #104]	@ 0x68
34187c3c:	67a2      	str	r2, [r4, #120]	@ 0x78
34187c3e:	e005      	b.n	34187c4c <HAL_UART_Init+0x134>
34187c40:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187c44:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187c48:	6823      	ldr	r3, [r4, #0]
34187c4a:	66a2      	str	r2, [r4, #104]	@ 0x68
34187c4c:	685a      	ldr	r2, [r3, #4]
34187c4e:	4620      	mov	r0, r4
34187c50:	e8bd 4070 	ldmia.w	sp!, {r4, r5, r6, lr}
34187c54:	f422 4290 	bic.w	r2, r2, #18432	@ 0x4800
34187c58:	605a      	str	r2, [r3, #4]
34187c5a:	689a      	ldr	r2, [r3, #8]
34187c5c:	f022 022a 	bic.w	r2, r2, #42	@ 0x2a
34187c60:	609a      	str	r2, [r3, #8]
34187c62:	681a      	ldr	r2, [r3, #0]
34187c64:	f042 0201 	orr.w	r2, r2, #1
34187c68:	601a      	str	r2, [r3, #0]
34187c6a:	f7ff be29 	b.w	341878c0 <UART_CheckIdleState>
34187c6e:	f5b2 4f00 	cmp.w	r2, #32768	@ 0x8000
34187c72:	f44f 7100 	mov.w	r1, #512	@ 0x200
34187c76:	f04f 0000 	mov.w	r0, #0
34187c7a:	d1c4      	bne.n	34187c06 <HAL_UART_Init+0xee>
34187c7c:	f7fe fcb8 	bl	341865f0 <HAL_RCCEx_GetPeriphCLKFreq>
34187c80:	2800      	cmp	r0, #0
34187c82:	d0dd      	beq.n	34187c40 <HAL_UART_Init+0x128>
34187c84:	4a53      	ldr	r2, [pc, #332]	@ (34187dd4 <HAL_UART_Init+0x2bc>)
34187c86:	6a61      	ldr	r1, [r4, #36]	@ 0x24
34187c88:	6863      	ldr	r3, [r4, #4]
34187c8a:	f832 1011 	ldrh.w	r1, [r2, r1, lsl #1]
34187c8e:	085a      	lsrs	r2, r3, #1
34187c90:	fbb0 f0f1 	udiv	r0, r0, r1
34187c94:	eb02 0240 	add.w	r2, r2, r0, lsl #1
34187c98:	fbb2 f2f3 	udiv	r2, r2, r3
34187c9c:	f64f 71ef 	movw	r1, #65519	@ 0xffef
34187ca0:	f1a2 0310 	sub.w	r3, r2, #16
34187ca4:	428b      	cmp	r3, r1
34187ca6:	d811      	bhi.n	34187ccc <HAL_UART_Init+0x1b4>
34187ca8:	2000      	movs	r0, #0
34187caa:	f04f 1501 	mov.w	r5, #65537	@ 0x10001
34187cae:	f022 010f 	bic.w	r1, r2, #15
34187cb2:	6823      	ldr	r3, [r4, #0]
34187cb4:	b289      	uxth	r1, r1
34187cb6:	f3c2 0242 	ubfx	r2, r2, #1, #3
34187cba:	430a      	orrs	r2, r1
34187cbc:	60da      	str	r2, [r3, #12]
34187cbe:	6760      	str	r0, [r4, #116]	@ 0x74
34187cc0:	66a5      	str	r5, [r4, #104]	@ 0x68
34187cc2:	67a0      	str	r0, [r4, #120]	@ 0x78
34187cc4:	e7c2      	b.n	34187c4c <HAL_UART_Init+0x134>
34187cc6:	f44f 6100 	mov.w	r1, #2048	@ 0x800
34187cca:	e797      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187ccc:	2300      	movs	r3, #0
34187cce:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187cd2:	2001      	movs	r0, #1
34187cd4:	6763      	str	r3, [r4, #116]	@ 0x74
34187cd6:	66a2      	str	r2, [r4, #104]	@ 0x68
34187cd8:	67a3      	str	r3, [r4, #120]	@ 0x78
34187cda:	bd70      	pop	{r4, r5, r6, pc}
34187cdc:	f44f 6180 	mov.w	r1, #1024	@ 0x400
34187ce0:	e78c      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187ce2:	2001      	movs	r0, #1
34187ce4:	4770      	bx	lr
34187ce6:	f44f 5180 	mov.w	r1, #4096	@ 0x1000
34187cea:	e787      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187cec:	2000      	movs	r0, #0
34187cee:	2100      	movs	r1, #0
34187cf0:	68aa      	ldr	r2, [r5, #8]
34187cf2:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187cf6:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187cfa:	431a      	orrs	r2, r3
34187cfc:	60aa      	str	r2, [r5, #8]
34187cfe:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187d00:	f023 030f 	bic.w	r3, r3, #15
34187d04:	4333      	orrs	r3, r6
34187d06:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187d08:	f7fe fc72 	bl	341865f0 <HAL_RCCEx_GetPeriphCLKFreq>
34187d0c:	b370      	cbz	r0, 34187d6c <HAL_UART_Init+0x254>
34187d0e:	4b31      	ldr	r3, [pc, #196]	@ (34187dd4 <HAL_UART_Init+0x2bc>)
34187d10:	6a62      	ldr	r2, [r4, #36]	@ 0x24
34187d12:	6865      	ldr	r5, [r4, #4]
34187d14:	f833 2012 	ldrh.w	r2, [r3, r2, lsl #1]
34187d18:	eb05 0345 	add.w	r3, r5, r5, lsl #1
34187d1c:	fbb0 f1f2 	udiv	r1, r0, r2
34187d20:	4299      	cmp	r1, r3
34187d22:	d3d3      	bcc.n	34187ccc <HAL_UART_Init+0x1b4>
34187d24:	ebb1 3f05 	cmp.w	r1, r5, lsl #12
34187d28:	d8d0      	bhi.n	34187ccc <HAL_UART_Init+0x1b4>
34187d2a:	2300      	movs	r3, #0
34187d2c:	4619      	mov	r1, r3
34187d2e:	f7f8 fd2f 	bl	34180790 <__aeabi_uldivmod>
34187d32:	0869      	lsrs	r1, r5, #1
34187d34:	4603      	mov	r3, r0
34187d36:	f44f 7680 	mov.w	r6, #256	@ 0x100
34187d3a:	4608      	mov	r0, r1
34187d3c:	2100      	movs	r1, #0
34187d3e:	462a      	mov	r2, r5
34187d40:	fbe3 0106 	umlal	r0, r1, r3, r6
34187d44:	2300      	movs	r3, #0
34187d46:	f7f8 fd23 	bl	34180790 <__aeabi_uldivmod>
34187d4a:	4b23      	ldr	r3, [pc, #140]	@ (34187dd8 <HAL_UART_Init+0x2c0>)
34187d4c:	f5a0 7240 	sub.w	r2, r0, #768	@ 0x300
34187d50:	429a      	cmp	r2, r3
34187d52:	d8bb      	bhi.n	34187ccc <HAL_UART_Init+0x1b4>
34187d54:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187d58:	2100      	movs	r1, #0
34187d5a:	6823      	ldr	r3, [r4, #0]
34187d5c:	60d8      	str	r0, [r3, #12]
34187d5e:	e9c4 111d 	strd	r1, r1, [r4, #116]	@ 0x74
34187d62:	66a2      	str	r2, [r4, #104]	@ 0x68
34187d64:	e772      	b.n	34187c4c <HAL_UART_Init+0x134>
34187d66:	f44f 4180 	mov.w	r1, #16384	@ 0x4000
34187d6a:	e747      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187d6c:	f04f 1201 	mov.w	r2, #65537	@ 0x10001
34187d70:	e9c4 001d 	strd	r0, r0, [r4, #116]	@ 0x74
34187d74:	6823      	ldr	r3, [r4, #0]
34187d76:	66a2      	str	r2, [r4, #104]	@ 0x68
34187d78:	e768      	b.n	34187c4c <HAL_UART_Init+0x134>
34187d7a:	f44f 5100 	mov.w	r1, #8192	@ 0x2000
34187d7e:	e73d      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187d80:	f44f 4100 	mov.w	r1, #32768	@ 0x8000
34187d84:	e73a      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187d86:	f501 6140 	add.w	r1, r1, #3072	@ 0xc00
34187d8a:	1a69      	subs	r1, r5, r1
34187d8c:	fab1 f181 	clz	r1, r1
34187d90:	0949      	lsrs	r1, r1, #5
34187d92:	0449      	lsls	r1, r1, #17
34187d94:	e732      	b.n	34187bfc <HAL_UART_Init+0xe4>
34187d96:	68aa      	ldr	r2, [r5, #8]
34187d98:	f44f 0000 	mov.w	r0, #8388608	@ 0x800000
34187d9c:	f022 426e 	bic.w	r2, r2, #3992977408	@ 0xee000000
34187da0:	f422 6230 	bic.w	r2, r2, #2816	@ 0xb00
34187da4:	431a      	orrs	r2, r3
34187da6:	60aa      	str	r2, [r5, #8]
34187da8:	6aeb      	ldr	r3, [r5, #44]	@ 0x2c
34187daa:	2100      	movs	r1, #0
34187dac:	f023 030f 	bic.w	r3, r3, #15
34187db0:	4333      	orrs	r3, r6
34187db2:	62eb      	str	r3, [r5, #44]	@ 0x2c
34187db4:	e7a8      	b.n	34187d08 <HAL_UART_Init+0x1f0>
34187db6:	bf00      	nop
34187db8:	cfff69f3 	.word	0xcfff69f3
34187dbc:	56000c00 	.word	0x56000c00
34187dc0:	52001000 	.word	0x52001000
34187dc4:	50004400 	.word	0x50004400
34187dc8:	52001400 	.word	0x52001400
34187dcc:	50007800 	.word	0x50007800
34187dd0:	52001800 	.word	0x52001800
34187dd4:	3418c010 	.word	0x3418c010
34187dd8:	000ffcff 	.word	0x000ffcff

34187ddc <HAL_UARTEx_DisableFifoMode>:
34187ddc:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187de0:	2a01      	cmp	r2, #1
34187de2:	d017      	beq.n	34187e14 <HAL_UARTEx_DisableFifoMode+0x38>
34187de4:	4603      	mov	r3, r0
34187de6:	2024      	movs	r0, #36	@ 0x24
34187de8:	2100      	movs	r1, #0
34187dea:	b430      	push	{r4, r5}
34187dec:	2520      	movs	r5, #32
34187dee:	681a      	ldr	r2, [r3, #0]
34187df0:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187df4:	6814      	ldr	r4, [r2, #0]
34187df6:	6810      	ldr	r0, [r2, #0]
34187df8:	f024 5400 	bic.w	r4, r4, #536870912	@ 0x20000000
34187dfc:	f020 0001 	bic.w	r0, r0, #1
34187e00:	6010      	str	r0, [r2, #0]
34187e02:	6659      	str	r1, [r3, #100]	@ 0x64
34187e04:	6014      	str	r4, [r2, #0]
34187e06:	f883 1084 	strb.w	r1, [r3, #132]	@ 0x84
34187e0a:	4608      	mov	r0, r1
34187e0c:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187e10:	bc30      	pop	{r4, r5}
34187e12:	4770      	bx	lr
34187e14:	2002      	movs	r0, #2
34187e16:	4770      	bx	lr

34187e18 <HAL_UARTEx_SetTxFifoThreshold>:
34187e18:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187e1c:	2a01      	cmp	r2, #1
34187e1e:	d038      	beq.n	34187e92 <HAL_UARTEx_SetTxFifoThreshold+0x7a>
34187e20:	4603      	mov	r3, r0
34187e22:	2024      	movs	r0, #36	@ 0x24
34187e24:	681a      	ldr	r2, [r3, #0]
34187e26:	b570      	push	{r4, r5, r6, lr}
34187e28:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187e2c:	6814      	ldr	r4, [r2, #0]
34187e2e:	6810      	ldr	r0, [r2, #0]
34187e30:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187e32:	f020 0001 	bic.w	r0, r0, #1
34187e36:	6010      	str	r0, [r2, #0]
34187e38:	6890      	ldr	r0, [r2, #8]
34187e3a:	f020 4060 	bic.w	r0, r0, #3758096384	@ 0xe0000000
34187e3e:	4301      	orrs	r1, r0
34187e40:	6091      	str	r1, [r2, #8]
34187e42:	b31d      	cbz	r5, 34187e8c <HAL_UARTEx_SetTxFifoThreshold+0x74>
34187e44:	6891      	ldr	r1, [r2, #8]
34187e46:	6890      	ldr	r0, [r2, #8]
34187e48:	4e13      	ldr	r6, [pc, #76]	@ (34187e98 <HAL_UARTEx_SetTxFifoThreshold+0x80>)
34187e4a:	4d14      	ldr	r5, [pc, #80]	@ (34187e9c <HAL_UARTEx_SetTxFifoThreshold+0x84>)
34187e4c:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187e50:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187e54:	f816 000e 	ldrb.w	r0, [r6, lr]
34187e58:	f816 100c 	ldrb.w	r1, [r6, ip]
34187e5c:	f815 600e 	ldrb.w	r6, [r5, lr]
34187e60:	f815 500c 	ldrb.w	r5, [r5, ip]
34187e64:	0100      	lsls	r0, r0, #4
34187e66:	0109      	lsls	r1, r1, #4
34187e68:	fbb0 f0f6 	udiv	r0, r0, r6
34187e6c:	fbb1 f1f5 	udiv	r1, r1, r5
34187e70:	f04f 0c00 	mov.w	ip, #0
34187e74:	2520      	movs	r5, #32
34187e76:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187e7a:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187e7e:	6014      	str	r4, [r2, #0]
34187e80:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187e84:	4660      	mov	r0, ip
34187e86:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187e8a:	bd70      	pop	{r4, r5, r6, pc}
34187e8c:	2101      	movs	r1, #1
34187e8e:	4608      	mov	r0, r1
34187e90:	e7ee      	b.n	34187e70 <HAL_UARTEx_SetTxFifoThreshold+0x58>
34187e92:	2002      	movs	r0, #2
34187e94:	4770      	bx	lr
34187e96:	bf00      	nop
34187e98:	3418c030 	.word	0x3418c030
34187e9c:	3418c028 	.word	0x3418c028

34187ea0 <HAL_UARTEx_SetRxFifoThreshold>:
34187ea0:	f890 2084 	ldrb.w	r2, [r0, #132]	@ 0x84
34187ea4:	2a01      	cmp	r2, #1
34187ea6:	d038      	beq.n	34187f1a <HAL_UARTEx_SetRxFifoThreshold+0x7a>
34187ea8:	4603      	mov	r3, r0
34187eaa:	2024      	movs	r0, #36	@ 0x24
34187eac:	681a      	ldr	r2, [r3, #0]
34187eae:	b570      	push	{r4, r5, r6, lr}
34187eb0:	f8c3 0088 	str.w	r0, [r3, #136]	@ 0x88
34187eb4:	6814      	ldr	r4, [r2, #0]
34187eb6:	6810      	ldr	r0, [r2, #0]
34187eb8:	6e5d      	ldr	r5, [r3, #100]	@ 0x64
34187eba:	f020 0001 	bic.w	r0, r0, #1
34187ebe:	6010      	str	r0, [r2, #0]
34187ec0:	6890      	ldr	r0, [r2, #8]
34187ec2:	f020 6060 	bic.w	r0, r0, #234881024	@ 0xe000000
34187ec6:	4301      	orrs	r1, r0
34187ec8:	6091      	str	r1, [r2, #8]
34187eca:	b31d      	cbz	r5, 34187f14 <HAL_UARTEx_SetRxFifoThreshold+0x74>
34187ecc:	6891      	ldr	r1, [r2, #8]
34187ece:	6890      	ldr	r0, [r2, #8]
34187ed0:	4e13      	ldr	r6, [pc, #76]	@ (34187f20 <HAL_UARTEx_SetRxFifoThreshold+0x80>)
34187ed2:	4d14      	ldr	r5, [pc, #80]	@ (34187f24 <HAL_UARTEx_SetRxFifoThreshold+0x84>)
34187ed4:	ea4f 7e50 	mov.w	lr, r0, lsr #29
34187ed8:	f3c1 6c42 	ubfx	ip, r1, #25, #3
34187edc:	f816 000e 	ldrb.w	r0, [r6, lr]
34187ee0:	f816 100c 	ldrb.w	r1, [r6, ip]
34187ee4:	f815 600e 	ldrb.w	r6, [r5, lr]
34187ee8:	f815 500c 	ldrb.w	r5, [r5, ip]
34187eec:	0100      	lsls	r0, r0, #4
34187eee:	0109      	lsls	r1, r1, #4
34187ef0:	fbb0 f0f6 	udiv	r0, r0, r6
34187ef4:	fbb1 f1f5 	udiv	r1, r1, r5
34187ef8:	f04f 0c00 	mov.w	ip, #0
34187efc:	2520      	movs	r5, #32
34187efe:	f8a3 006a 	strh.w	r0, [r3, #106]	@ 0x6a
34187f02:	f8a3 1068 	strh.w	r1, [r3, #104]	@ 0x68
34187f06:	6014      	str	r4, [r2, #0]
34187f08:	f883 c084 	strb.w	ip, [r3, #132]	@ 0x84
34187f0c:	4660      	mov	r0, ip
34187f0e:	f8c3 5088 	str.w	r5, [r3, #136]	@ 0x88
34187f12:	bd70      	pop	{r4, r5, r6, pc}
34187f14:	2101      	movs	r1, #1
34187f16:	4608      	mov	r0, r1
34187f18:	e7ee      	b.n	34187ef8 <HAL_UARTEx_SetRxFifoThreshold+0x58>
34187f1a:	2002      	movs	r0, #2
34187f1c:	4770      	bx	lr
34187f1e:	bf00      	nop
34187f20:	3418c030 	.word	0x3418c030
34187f24:	3418c028 	.word	0x3418c028

34187f28 <BSP_LED_Init>:
34187f28:	2140      	movs	r1, #64	@ 0x40
34187f2a:	b5f0      	push	{r4, r5, r6, r7, lr}
34187f2c:	4a14      	ldr	r2, [pc, #80]	@ (34187f80 <BSP_LED_Init+0x58>)
34187f2e:	b089      	sub	sp, #36	@ 0x24
34187f30:	f8c2 1a5c 	str.w	r1, [r2, #2652]	@ 0xa5c
34187f34:	4603      	mov	r3, r0
34187f36:	f8d2 225c 	ldr.w	r2, [r2, #604]	@ 0x25c
34187f3a:	b9d0      	cbnz	r0, 34187f72 <BSP_LED_Init+0x4a>
34187f3c:	9200      	str	r2, [sp, #0]
34187f3e:	9a00      	ldr	r2, [sp, #0]
34187f40:	2701      	movs	r7, #1
34187f42:	2400      	movs	r4, #0
34187f44:	2203      	movs	r2, #3
34187f46:	480f      	ldr	r0, [pc, #60]	@ (34187f84 <BSP_LED_Init+0x5c>)
34187f48:	490f      	ldr	r1, [pc, #60]	@ (34187f88 <BSP_LED_Init+0x60>)
34187f4a:	f850 5023 	ldr.w	r5, [r0, r3, lsl #2]
34187f4e:	f831 6013 	ldrh.w	r6, [r1, r3, lsl #1]
34187f52:	4628      	mov	r0, r5
34187f54:	a903      	add	r1, sp, #12
34187f56:	e9cd 4205 	strd	r4, r2, [sp, #20]
34187f5a:	e9cd 6703 	strd	r6, r7, [sp, #12]
34187f5e:	f7f9 fc51 	bl	34181804 <HAL_GPIO_Init>
34187f62:	4628      	mov	r0, r5
34187f64:	463a      	mov	r2, r7
34187f66:	4631      	mov	r1, r6
34187f68:	f7f9 fe46 	bl	34181bf8 <HAL_GPIO_WritePin>
34187f6c:	4620      	mov	r0, r4
34187f6e:	b009      	add	sp, #36	@ 0x24
34187f70:	bdf0      	pop	{r4, r5, r6, r7, pc}
34187f72:	2801      	cmp	r0, #1
34187f74:	bf0b      	itete	eq
34187f76:	9201      	streq	r2, [sp, #4]
34187f78:	9202      	strne	r2, [sp, #8]
34187f7a:	9a01      	ldreq	r2, [sp, #4]
34187f7c:	9a02      	ldrne	r2, [sp, #8]
34187f7e:	e7df      	b.n	34187f40 <BSP_LED_Init+0x18>
34187f80:	56028000 	.word	0x56028000
34187f84:	3418c038 	.word	0x3418c038
34187f88:	3418c044 	.word	0x3418c044

34187f8c <BSP_LED_On>:
34187f8c:	b508      	push	{r3, lr}
34187f8e:	4905      	ldr	r1, [pc, #20]	@ (34187fa4 <BSP_LED_On+0x18>)
34187f90:	4b05      	ldr	r3, [pc, #20]	@ (34187fa8 <BSP_LED_On+0x1c>)
34187f92:	f831 1010 	ldrh.w	r1, [r1, r0, lsl #1]
34187f96:	2200      	movs	r2, #0
34187f98:	f853 0020 	ldr.w	r0, [r3, r0, lsl #2]
34187f9c:	f7f9 fe2c 	bl	34181bf8 <HAL_GPIO_WritePin>
34187fa0:	2000      	movs	r0, #0
34187fa2:	bd08      	pop	{r3, pc}
34187fa4:	3418c044 	.word	0x3418c044
34187fa8:	3418c038 	.word	0x3418c038

34187fac <HAL_MspInit>:
34187fac:	4770      	bx	lr
34187fae:	bf00      	nop

34187fb0 <HAL_UART_MspInit>:
34187fb0:	b570      	push	{r4, r5, r6, lr}
34187fb2:	2100      	movs	r1, #0
34187fb4:	4604      	mov	r4, r0
34187fb6:	b0ec      	sub	sp, #432	@ 0x1b0
34187fb8:	f44f 72c8 	mov.w	r2, #400	@ 0x190
34187fbc:	a808      	add	r0, sp, #32
34187fbe:	e9cd 1102 	strd	r1, r1, [sp, #8]
34187fc2:	e9cd 1104 	strd	r1, r1, [sp, #16]
34187fc6:	9106      	str	r1, [sp, #24]
34187fc8:	f002 f91e 	bl	3418a208 <memset>
34187fcc:	4b1c      	ldr	r3, [pc, #112]	@ (34188040 <HAL_UART_MspInit+0x90>)
34187fce:	6822      	ldr	r2, [r4, #0]
34187fd0:	429a      	cmp	r2, r3
34187fd2:	d001      	beq.n	34187fd8 <HAL_UART_MspInit+0x28>
34187fd4:	b06c      	add	sp, #432	@ 0x1b0
34187fd6:	bd70      	pop	{r4, r5, r6, pc}
34187fd8:	2200      	movs	r2, #0
34187fda:	f44f 7380 	mov.w	r3, #256	@ 0x100
34187fde:	4919      	ldr	r1, [pc, #100]	@ (34188044 <HAL_UART_MspInit+0x94>)
34187fe0:	a808      	add	r0, sp, #32
34187fe2:	e9cd 2308 	strd	r2, r3, [sp, #32]
34187fe6:	915c      	str	r1, [sp, #368]	@ 0x170
34187fe8:	f7fa fea4 	bl	34182d34 <HAL_RCCEx_PeriphCLKConfig>
34187fec:	b9d8      	cbnz	r0, 34188026 <HAL_UART_MspInit+0x76>
34187fee:	2410      	movs	r4, #16
34187ff0:	ed9f 6b0f 	vldr	d6, [pc, #60]	@ 34188030 <HAL_UART_MspInit+0x80>
34187ff4:	ed9f 7b10 	vldr	d7, [pc, #64]	@ 34188038 <HAL_UART_MspInit+0x88>
34187ff8:	2507      	movs	r5, #7
34187ffa:	4b13      	ldr	r3, [pc, #76]	@ (34188048 <HAL_UART_MspInit+0x98>)
34187ffc:	a902      	add	r1, sp, #8
34187ffe:	f8c3 4a6c 	str.w	r4, [r3, #2668]	@ 0xa6c
34188002:	f8d3 626c 	ldr.w	r6, [r3, #620]	@ 0x26c
34188006:	4811      	ldr	r0, [pc, #68]	@ (3418804c <HAL_UART_MspInit+0x9c>)
34188008:	9601      	str	r6, [sp, #4]
3418800a:	9e01      	ldr	r6, [sp, #4]
3418800c:	f8c3 4a5c 	str.w	r4, [r3, #2652]	@ 0xa5c
34188010:	f8d3 325c 	ldr.w	r3, [r3, #604]	@ 0x25c
34188014:	ed81 7f00 	vstrw.32	q3, [r1, #0]
34188018:	9300      	str	r3, [sp, #0]
3418801a:	9b00      	ldr	r3, [sp, #0]
3418801c:	9506      	str	r5, [sp, #24]
3418801e:	f7f9 fbf1 	bl	34181804 <HAL_GPIO_Init>
34188022:	b06c      	add	sp, #432	@ 0x1b0
34188024:	bd70      	pop	{r4, r5, r6, pc}
34188026:	f7f8 ff37 	bl	34180e98 <Error_Handler>
3418802a:	e7e0      	b.n	34187fee <HAL_UART_MspInit+0x3e>
3418802c:	f3af 8000 	nop.w
34188030:	00000060 	.word	0x00000060
34188034:	00000002 	.word	0x00000002
34188038:	00000001 	.word	0x00000001
3418803c:	00000003 	.word	0x00000003
34188040:	52001000 	.word	0x52001000
34188044:	07000030 	.word	0x07000030
34188048:	56028000 	.word	0x56028000
3418804c:	56021000 	.word	0x56021000

34188050 <NMI_Handler>:
34188050:	e7fe      	b.n	34188050 <NMI_Handler>
34188052:	bf00      	nop

34188054 <HardFault_Handler>:
34188054:	e7fe      	b.n	34188054 <HardFault_Handler>
34188056:	bf00      	nop

34188058 <MemManage_Handler>:
34188058:	e7fe      	b.n	34188058 <MemManage_Handler>
3418805a:	bf00      	nop

3418805c <BusFault_Handler>:
3418805c:	e7fe      	b.n	3418805c <BusFault_Handler>
3418805e:	bf00      	nop

34188060 <UsageFault_Handler>:
34188060:	e7fe      	b.n	34188060 <UsageFault_Handler>
34188062:	bf00      	nop

34188064 <SecureFault_Handler>:
34188064:	e7fe      	b.n	34188064 <SecureFault_Handler>
34188066:	bf00      	nop

34188068 <SVC_Handler>:
34188068:	4770      	bx	lr
3418806a:	bf00      	nop

3418806c <DebugMon_Handler>:
3418806c:	4770      	bx	lr
3418806e:	bf00      	nop

34188070 <PendSV_Handler>:
34188070:	4770      	bx	lr
34188072:	bf00      	nop

34188074 <SysTick_Handler>:
34188074:	f7f9 bb4e 	b.w	34181714 <HAL_IncTick>

34188078 <_getpid>:
34188078:	2001      	movs	r0, #1
3418807a:	4770      	bx	lr

3418807c <_kill>:
3418807c:	b508      	push	{r3, lr}
3418807e:	f002 f915 	bl	3418a2ac <__errno>
34188082:	2216      	movs	r2, #22
34188084:	4603      	mov	r3, r0
34188086:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418808a:	601a      	str	r2, [r3, #0]
3418808c:	bd08      	pop	{r3, pc}
3418808e:	bf00      	nop

34188090 <_exit>:
34188090:	b508      	push	{r3, lr}
34188092:	f002 f90b 	bl	3418a2ac <__errno>
34188096:	2316      	movs	r3, #22
34188098:	6003      	str	r3, [r0, #0]
3418809a:	e7fe      	b.n	3418809a <_exit+0xa>

3418809c <_read>:
3418809c:	b570      	push	{r4, r5, r6, lr}
3418809e:	1e16      	subs	r6, r2, #0
341880a0:	dd07      	ble.n	341880b2 <_read+0x16>
341880a2:	460c      	mov	r4, r1
341880a4:	198d      	adds	r5, r1, r6
341880a6:	f3af 8000 	nop.w
341880aa:	f804 0b01 	strb.w	r0, [r4], #1
341880ae:	42a5      	cmp	r5, r4
341880b0:	d1f9      	bne.n	341880a6 <_read+0xa>
341880b2:	4630      	mov	r0, r6
341880b4:	bd70      	pop	{r4, r5, r6, pc}
341880b6:	bf00      	nop

341880b8 <_write>:
341880b8:	b570      	push	{r4, r5, r6, lr}
341880ba:	1e16      	subs	r6, r2, #0
341880bc:	dd07      	ble.n	341880ce <_write+0x16>
341880be:	460c      	mov	r4, r1
341880c0:	198d      	adds	r5, r1, r6
341880c2:	f814 0b01 	ldrb.w	r0, [r4], #1
341880c6:	f7f8 fed7 	bl	34180e78 <__io_putchar>
341880ca:	42a5      	cmp	r5, r4
341880cc:	d1f9      	bne.n	341880c2 <_write+0xa>
341880ce:	4630      	mov	r0, r6
341880d0:	bd70      	pop	{r4, r5, r6, pc}
341880d2:	bf00      	nop

341880d4 <_close>:
341880d4:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
341880d8:	4770      	bx	lr
341880da:	bf00      	nop

341880dc <_fstat>:
341880dc:	f44f 5300 	mov.w	r3, #8192	@ 0x2000
341880e0:	2000      	movs	r0, #0
341880e2:	604b      	str	r3, [r1, #4]
341880e4:	4770      	bx	lr
341880e6:	bf00      	nop

341880e8 <_isatty>:
341880e8:	2001      	movs	r0, #1
341880ea:	4770      	bx	lr

341880ec <_lseek>:
341880ec:	2000      	movs	r0, #0
341880ee:	4770      	bx	lr

341880f0 <_sbrk>:
341880f0:	490d      	ldr	r1, [pc, #52]	@ (34188128 <_sbrk+0x38>)
341880f2:	4603      	mov	r3, r0
341880f4:	b510      	push	{r4, lr}
341880f6:	4a0d      	ldr	r2, [pc, #52]	@ (3418812c <_sbrk+0x3c>)
341880f8:	4c0d      	ldr	r4, [pc, #52]	@ (34188130 <_sbrk+0x40>)
341880fa:	6808      	ldr	r0, [r1, #0]
341880fc:	1b12      	subs	r2, r2, r4
341880fe:	b120      	cbz	r0, 3418810a <_sbrk+0x1a>
34188100:	4403      	add	r3, r0
34188102:	4293      	cmp	r3, r2
34188104:	d807      	bhi.n	34188116 <_sbrk+0x26>
34188106:	600b      	str	r3, [r1, #0]
34188108:	bd10      	pop	{r4, pc}
3418810a:	4c0a      	ldr	r4, [pc, #40]	@ (34188134 <_sbrk+0x44>)
3418810c:	4620      	mov	r0, r4
3418810e:	4403      	add	r3, r0
34188110:	4293      	cmp	r3, r2
34188112:	600c      	str	r4, [r1, #0]
34188114:	d9f7      	bls.n	34188106 <_sbrk+0x16>
34188116:	f002 f8c9 	bl	3418a2ac <__errno>
3418811a:	220c      	movs	r2, #12
3418811c:	4603      	mov	r3, r0
3418811e:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34188122:	601a      	str	r2, [r3, #0]
34188124:	bd10      	pop	{r4, pc}
34188126:	bf00      	nop
34188128:	341d86e0 	.word	0x341d86e0
3418812c:	34200000 	.word	0x34200000
34188130:	00002000 	.word	0x00002000
34188134:	341d8830 	.word	0x341d8830

34188138 <SystemInit>:
34188138:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
3418813c:	4b54      	ldr	r3, [pc, #336]	@ (34188290 <SystemInit+0x158>)
3418813e:	4c55      	ldr	r4, [pc, #340]	@ (34188294 <SystemInit+0x15c>)
34188140:	2200      	movs	r2, #0
34188142:	609c      	str	r4, [r3, #8]
34188144:	2001      	movs	r0, #1
34188146:	f04f 0e04 	mov.w	lr, #4
3418814a:	2705      	movs	r7, #5
3418814c:	2606      	movs	r6, #6
3418814e:	2407      	movs	r4, #7
34188150:	f04f 0902 	mov.w	r9, #2
34188154:	f04f 0803 	mov.w	r8, #3
34188158:	f240 2587 	movw	r5, #647	@ 0x287
3418815c:	494e      	ldr	r1, [pc, #312]	@ (34188298 <SystemInit+0x160>)
3418815e:	f501 5c80 	add.w	ip, r1, #4096	@ 0x1000
34188162:	f8c1 0a18 	str.w	r0, [r1, #2584]	@ 0xa18
34188166:	f8cc 0218 	str.w	r0, [ip, #536]	@ 0x218
3418816a:	f8cc 0258 	str.w	r0, [ip, #600]	@ 0x258
3418816e:	f8c3 20d8 	str.w	r2, [r3, #216]	@ 0xd8
34188172:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188176:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418817a:	f8c3 00d8 	str.w	r0, [r3, #216]	@ 0xd8
3418817e:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
34188182:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188186:	f8c3 90d8 	str.w	r9, [r3, #216]	@ 0xd8
3418818a:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418818e:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
34188192:	f8c3 80d8 	str.w	r8, [r3, #216]	@ 0xd8
34188196:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
3418819a:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
3418819e:	f8c3 e0d8 	str.w	lr, [r3, #216]	@ 0xd8
341881a2:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881a6:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881aa:	f8c3 70d8 	str.w	r7, [r3, #216]	@ 0xd8
341881ae:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881b2:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881b6:	f8c3 60d8 	str.w	r6, [r3, #216]	@ 0xd8
341881ba:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881be:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881c2:	f8c3 40d8 	str.w	r4, [r3, #216]	@ 0xd8
341881c6:	f8c3 20dc 	str.w	r2, [r3, #220]	@ 0xdc
341881ca:	f8c3 20e0 	str.w	r2, [r3, #224]	@ 0xe0
341881ce:	f8c1 0a78 	str.w	r0, [r1, #2680]	@ 0xa78
341881d2:	4c32      	ldr	r4, [pc, #200]	@ (3418829c <SystemInit+0x164>)
341881d4:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
341881d8:	689a      	ldr	r2, [r3, #8]
341881da:	f44f 5640 	mov.w	r6, #12288	@ 0x3000
341881de:	6122      	str	r2, [r4, #16]
341881e0:	4a2f      	ldr	r2, [pc, #188]	@ (341882a0 <SystemInit+0x168>)
341881e2:	2740      	movs	r7, #64	@ 0x40
341881e4:	f8d2 e034 	ldr.w	lr, [r2, #52]	@ 0x34
341881e8:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
341881ec:	f8c2 e034 	str.w	lr, [r2, #52]	@ 0x34
341881f0:	f8d2 e038 	ldr.w	lr, [r2, #56]	@ 0x38
341881f4:	f44e 7e80 	orr.w	lr, lr, #256	@ 0x100
341881f8:	f8c2 e038 	str.w	lr, [r2, #56]	@ 0x38
341881fc:	f8d2 e03c 	ldr.w	lr, [r2, #60]	@ 0x3c
34188200:	f44e 7e40 	orr.w	lr, lr, #768	@ 0x300
34188204:	f8c2 e03c 	str.w	lr, [r2, #60]	@ 0x3c
34188208:	6565      	str	r5, [r4, #84]	@ 0x54
3418820a:	65e5      	str	r5, [r4, #92]	@ 0x5c
3418820c:	6465      	str	r5, [r4, #68]	@ 0x44
3418820e:	64e5      	str	r5, [r4, #76]	@ 0x4c
34188210:	6665      	str	r5, [r4, #100]	@ 0x64
34188212:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
34188214:	f445 5580 	orr.w	r5, r5, #4096	@ 0x1000
34188218:	63d5      	str	r5, [r2, #60]	@ 0x3c
3418821a:	6bd5      	ldr	r5, [r2, #60]	@ 0x3c
3418821c:	f045 0510 	orr.w	r5, r5, #16
34188220:	63d5      	str	r5, [r2, #60]	@ 0x3c
34188222:	6bd2      	ldr	r2, [r2, #60]	@ 0x3c
34188224:	f8d1 2274 	ldr.w	r2, [r1, #628]	@ 0x274
34188228:	f442 4200 	orr.w	r2, r2, #32768	@ 0x8000
3418822c:	f8c1 2274 	str.w	r2, [r1, #628]	@ 0x274
34188230:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188234:	f042 0210 	orr.w	r2, r2, #16
34188238:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
3418823c:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188240:	f8d1 2278 	ldr.w	r2, [r1, #632]	@ 0x278
34188244:	f022 0210 	bic.w	r2, r2, #16
34188248:	f8c1 2278 	str.w	r2, [r1, #632]	@ 0x278
3418824c:	f8c1 6a20 	str.w	r6, [r1, #2592]	@ 0xa20
34188250:	f8cc 6220 	str.w	r6, [ip, #544]	@ 0x220
34188254:	f8c1 0a24 	str.w	r0, [r1, #2596]	@ 0xa24
34188258:	f8cc 0224 	str.w	r0, [ip, #548]	@ 0x224
3418825c:	f8cc 0264 	str.w	r0, [ip, #612]	@ 0x264
34188260:	f8cc 725c 	str.w	r7, [ip, #604]	@ 0x25c
34188264:	6922      	ldr	r2, [r4, #16]
34188266:	f8cc 0278 	str.w	r0, [ip, #632]	@ 0x278
3418826a:	f8d3 2088 	ldr.w	r2, [r3, #136]	@ 0x88
3418826e:	f101 410a 	add.w	r1, r1, #2315255808	@ 0x8a000000
34188272:	f442 0270 	orr.w	r2, r2, #15728640	@ 0xf00000
34188276:	f501 41da 	add.w	r1, r1, #27904	@ 0x6d00
3418827a:	f8c3 2088 	str.w	r2, [r3, #136]	@ 0x88
3418827e:	f8d1 3088 	ldr.w	r3, [r1, #136]	@ 0x88
34188282:	f443 0370 	orr.w	r3, r3, #15728640	@ 0xf00000
34188286:	f8c1 3088 	str.w	r3, [r1, #136]	@ 0x88
3418828a:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418828e:	bf00      	nop
34188290:	e000ed00 	.word	0xe000ed00
34188294:	34180400 	.word	0x34180400
34188298:	56028000 	.word	0x56028000
3418829c:	56008000 	.word	0x56008000
341882a0:	56024800 	.word	0x56024800

341882a4 <SystemCoreClockUpdate>:
341882a4:	4a71      	ldr	r2, [pc, #452]	@ (3418846c <SystemCoreClockUpdate+0x1c8>)
341882a6:	6a13      	ldr	r3, [r2, #32]
341882a8:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
341882ac:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341882b0:	d03a      	beq.n	34188328 <SystemCoreClockUpdate+0x84>
341882b2:	d808      	bhi.n	341882c6 <SystemCoreClockUpdate+0x22>
341882b4:	2b00      	cmp	r3, #0
341882b6:	d03b      	beq.n	34188330 <SystemCoreClockUpdate+0x8c>
341882b8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341882ba:	0598      	lsls	r0, r3, #22
341882bc:	d444      	bmi.n	34188348 <SystemCoreClockUpdate+0xa4>
341882be:	4b6c      	ldr	r3, [pc, #432]	@ (34188470 <SystemCoreClockUpdate+0x1cc>)
341882c0:	4a6c      	ldr	r2, [pc, #432]	@ (34188474 <SystemCoreClockUpdate+0x1d0>)
341882c2:	6013      	str	r3, [r2, #0]
341882c4:	4770      	bx	lr
341882c6:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341882ca:	d139      	bne.n	34188340 <SystemCoreClockUpdate+0x9c>
341882cc:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341882d0:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341882d4:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341882d8:	d03a      	beq.n	34188350 <SystemCoreClockUpdate+0xac>
341882da:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341882de:	f000 8089 	beq.w	341883f4 <SystemCoreClockUpdate+0x150>
341882e2:	2b00      	cmp	r3, #0
341882e4:	d17b      	bne.n	341883de <SystemCoreClockUpdate+0x13a>
341882e6:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
341882ea:	0119      	lsls	r1, r3, #4
341882ec:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341882f0:	f140 808c 	bpl.w	3418840c <SystemCoreClockUpdate+0x168>
341882f4:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341882f8:	f000 809f 	beq.w	3418843a <SystemCoreClockUpdate+0x196>
341882fc:	f200 8092 	bhi.w	34188424 <SystemCoreClockUpdate+0x180>
34188300:	2800      	cmp	r0, #0
34188302:	f000 8088 	beq.w	34188416 <SystemCoreClockUpdate+0x172>
34188306:	4b59      	ldr	r3, [pc, #356]	@ (3418846c <SystemCoreClockUpdate+0x1c8>)
34188308:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
3418830a:	059b      	lsls	r3, r3, #22
3418830c:	f100 80a3 	bmi.w	34188456 <SystemCoreClockUpdate+0x1b2>
34188310:	4b57      	ldr	r3, [pc, #348]	@ (34188470 <SystemCoreClockUpdate+0x1cc>)
34188312:	4a56      	ldr	r2, [pc, #344]	@ (3418846c <SystemCoreClockUpdate+0x1c8>)
34188314:	f8d2 20c4 	ldr.w	r2, [r2, #196]	@ 0xc4
34188318:	f3c2 4207 	ubfx	r2, r2, #16, #8
3418831c:	3201      	adds	r2, #1
3418831e:	fbb3 f3f2 	udiv	r3, r3, r2
34188322:	4a54      	ldr	r2, [pc, #336]	@ (34188474 <SystemCoreClockUpdate+0x1d0>)
34188324:	6013      	str	r3, [r2, #0]
34188326:	4770      	bx	lr
34188328:	4b53      	ldr	r3, [pc, #332]	@ (34188478 <SystemCoreClockUpdate+0x1d4>)
3418832a:	4a52      	ldr	r2, [pc, #328]	@ (34188474 <SystemCoreClockUpdate+0x1d0>)
3418832c:	6013      	str	r3, [r2, #0]
3418832e:	4770      	bx	lr
34188330:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188332:	4b52      	ldr	r3, [pc, #328]	@ (3418847c <SystemCoreClockUpdate+0x1d8>)
34188334:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188338:	40d3      	lsrs	r3, r2
3418833a:	4a4e      	ldr	r2, [pc, #312]	@ (34188474 <SystemCoreClockUpdate+0x1d0>)
3418833c:	6013      	str	r3, [r2, #0]
3418833e:	4770      	bx	lr
34188340:	2300      	movs	r3, #0
34188342:	4a4c      	ldr	r2, [pc, #304]	@ (34188474 <SystemCoreClockUpdate+0x1d0>)
34188344:	6013      	str	r3, [r2, #0]
34188346:	4770      	bx	lr
34188348:	4b4d      	ldr	r3, [pc, #308]	@ (34188480 <SystemCoreClockUpdate+0x1dc>)
3418834a:	4a4a      	ldr	r2, [pc, #296]	@ (34188474 <SystemCoreClockUpdate+0x1d0>)
3418834c:	6013      	str	r3, [r2, #0]
3418834e:	4770      	bx	lr
34188350:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
34188354:	0119      	lsls	r1, r3, #4
34188356:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
3418835a:	d4cb      	bmi.n	341882f4 <SystemCoreClockUpdate+0x50>
3418835c:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188360:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
34188364:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188368:	f3c3 230b 	ubfx	r3, r3, #8, #12
3418836c:	ee07 3a90 	vmov	s15, r3
34188370:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
34188374:	ee06 3a90 	vmov	s13, r3
34188378:	f3c2 63c2 	ubfx	r3, r2, #27, #3
3418837c:	ee06 3a10 	vmov	s12, r3
34188380:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
34188384:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188388:	ee05 ca90 	vmov	s11, ip
3418838c:	ee07 3a10 	vmov	s14, r3
34188390:	d05e      	beq.n	34188450 <SystemCoreClockUpdate+0x1ac>
34188392:	d84c      	bhi.n	3418842e <SystemCoreClockUpdate+0x18a>
34188394:	2800      	cmp	r0, #0
34188396:	d052      	beq.n	3418843e <SystemCoreClockUpdate+0x19a>
34188398:	4b34      	ldr	r3, [pc, #208]	@ (3418846c <SystemCoreClockUpdate+0x1c8>)
3418839a:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
3418839c:	059a      	lsls	r2, r3, #22
3418839e:	d561      	bpl.n	34188464 <SystemCoreClockUpdate+0x1c0>
341883a0:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188480 <SystemCoreClockUpdate+0x1dc>
341883a4:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
341883a8:	eef8 6ae6 	vcvt.f32.s32	s13, s13
341883ac:	eef8 7ae7 	vcvt.f32.s32	s15, s15
341883b0:	eddf 4a34 	vldr	s9, [pc, #208]	@ 34188484 <SystemCoreClockUpdate+0x1e0>
341883b4:	eee6 7aa4 	vfma.f32	s15, s13, s9
341883b8:	eef8 5ae5 	vcvt.f32.s32	s11, s11
341883bc:	ee67 7a85 	vmul.f32	s15, s15, s10
341883c0:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341883c4:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341883c8:	eec7 6aa5 	vdiv.f32	s13, s15, s11
341883cc:	ee26 7a07 	vmul.f32	s14, s12, s14
341883d0:	eec6 7a87 	vdiv.f32	s15, s13, s14
341883d4:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341883d8:	ee17 3a90 	vmov	r3, s15
341883dc:	e799      	b.n	34188312 <SystemCoreClockUpdate+0x6e>
341883de:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341883e2:	0119      	lsls	r1, r3, #4
341883e4:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341883e8:	d484      	bmi.n	341882f4 <SystemCoreClockUpdate+0x50>
341883ea:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
341883ee:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
341883f2:	e7b7      	b.n	34188364 <SystemCoreClockUpdate+0xc0>
341883f4:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
341883f8:	0119      	lsls	r1, r3, #4
341883fa:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341883fe:	f53f af79 	bmi.w	341882f4 <SystemCoreClockUpdate+0x50>
34188402:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
34188406:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
3418840a:	e7ab      	b.n	34188364 <SystemCoreClockUpdate+0xc0>
3418840c:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
34188410:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
34188414:	e7a6      	b.n	34188364 <SystemCoreClockUpdate+0xc0>
34188416:	4a15      	ldr	r2, [pc, #84]	@ (3418846c <SystemCoreClockUpdate+0x1c8>)
34188418:	4b18      	ldr	r3, [pc, #96]	@ (3418847c <SystemCoreClockUpdate+0x1d8>)
3418841a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
3418841c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188420:	40d3      	lsrs	r3, r2
34188422:	e776      	b.n	34188312 <SystemCoreClockUpdate+0x6e>
34188424:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188428:	d11a      	bne.n	34188460 <SystemCoreClockUpdate+0x1bc>
3418842a:	4b17      	ldr	r3, [pc, #92]	@ (34188488 <SystemCoreClockUpdate+0x1e4>)
3418842c:	e771      	b.n	34188312 <SystemCoreClockUpdate+0x6e>
3418842e:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188432:	d112      	bne.n	3418845a <SystemCoreClockUpdate+0x1b6>
34188434:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188488 <SystemCoreClockUpdate+0x1e4>
34188438:	e7b4      	b.n	341883a4 <SystemCoreClockUpdate+0x100>
3418843a:	4b0f      	ldr	r3, [pc, #60]	@ (34188478 <SystemCoreClockUpdate+0x1d4>)
3418843c:	e769      	b.n	34188312 <SystemCoreClockUpdate+0x6e>
3418843e:	4a0b      	ldr	r2, [pc, #44]	@ (3418846c <SystemCoreClockUpdate+0x1c8>)
34188440:	4b0e      	ldr	r3, [pc, #56]	@ (3418847c <SystemCoreClockUpdate+0x1d8>)
34188442:	6c92      	ldr	r2, [r2, #72]	@ 0x48
34188444:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188448:	40d3      	lsrs	r3, r2
3418844a:	ee05 3a10 	vmov	s10, r3
3418844e:	e7a9      	b.n	341883a4 <SystemCoreClockUpdate+0x100>
34188450:	ed9f 5a09 	vldr	s10, [pc, #36]	@ 34188478 <SystemCoreClockUpdate+0x1d4>
34188454:	e7a6      	b.n	341883a4 <SystemCoreClockUpdate+0x100>
34188456:	4b0a      	ldr	r3, [pc, #40]	@ (34188480 <SystemCoreClockUpdate+0x1dc>)
34188458:	e75b      	b.n	34188312 <SystemCoreClockUpdate+0x6e>
3418845a:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 3418848c <SystemCoreClockUpdate+0x1e8>
3418845e:	e7a3      	b.n	341883a8 <SystemCoreClockUpdate+0x104>
34188460:	2300      	movs	r3, #0
34188462:	e756      	b.n	34188312 <SystemCoreClockUpdate+0x6e>
34188464:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188470 <SystemCoreClockUpdate+0x1cc>
34188468:	e79c      	b.n	341883a4 <SystemCoreClockUpdate+0x100>
3418846a:	bf00      	nop
3418846c:	56028000 	.word	0x56028000
34188470:	003d0900 	.word	0x003d0900
34188474:	341d4218 	.word	0x341d4218
34188478:	02dc6c00 	.word	0x02dc6c00
3418847c:	03d09000 	.word	0x03d09000
34188480:	00f42400 	.word	0x00f42400
34188484:	33800000 	.word	0x33800000
34188488:	00bb8000 	.word	0x00bb8000
3418848c:	00000000 	.word	0x00000000

34188490 <__acle_se_SECURE_SystemCoreClockUpdate>:
34188490:	ed6d cf81 	vstr	FPCXTNS, [sp, #-4]!
34188494:	4a6f      	ldr	r2, [pc, #444]	@ (34188654 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188496:	6a13      	ldr	r3, [r2, #32]
34188498:	f403 1340 	and.w	r3, r3, #3145728	@ 0x300000
3418849c:	f5b3 1f00 	cmp.w	r3, #2097152	@ 0x200000
341884a0:	d036      	beq.n	34188510 <__acle_se_SECURE_SystemCoreClockUpdate+0x80>
341884a2:	d806      	bhi.n	341884b2 <__acle_se_SECURE_SystemCoreClockUpdate+0x22>
341884a4:	2b00      	cmp	r3, #0
341884a6:	d03d      	beq.n	34188524 <__acle_se_SECURE_SystemCoreClockUpdate+0x94>
341884a8:	6c53      	ldr	r3, [r2, #68]	@ 0x44
341884aa:	0598      	lsls	r0, r3, #22
341884ac:	d442      	bmi.n	34188534 <__acle_se_SECURE_SystemCoreClockUpdate+0xa4>
341884ae:	486a      	ldr	r0, [pc, #424]	@ (34188658 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
341884b0:	e02f      	b.n	34188512 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
341884b2:	f5b3 1f40 	cmp.w	r3, #3145728	@ 0x300000
341884b6:	d13b      	bne.n	34188530 <__acle_se_SECURE_SystemCoreClockUpdate+0xa0>
341884b8:	f8d2 30c4 	ldr.w	r3, [r2, #196]	@ 0xc4
341884bc:	f003 5340 	and.w	r3, r3, #805306368	@ 0x30000000
341884c0:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
341884c4:	d038      	beq.n	34188538 <__acle_se_SECURE_SystemCoreClockUpdate+0xa8>
341884c6:	f1b3 5f00 	cmp.w	r3, #536870912	@ 0x20000000
341884ca:	f000 8087 	beq.w	341885dc <__acle_se_SECURE_SystemCoreClockUpdate+0x14c>
341884ce:	2b00      	cmp	r3, #0
341884d0:	d179      	bne.n	341885c6 <__acle_se_SECURE_SystemCoreClockUpdate+0x136>
341884d2:	f8d2 3080 	ldr.w	r3, [r2, #128]	@ 0x80
341884d6:	0119      	lsls	r1, r3, #4
341884d8:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341884dc:	f140 808a 	bpl.w	341885f4 <__acle_se_SECURE_SystemCoreClockUpdate+0x164>
341884e0:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
341884e4:	f000 809d 	beq.w	34188622 <__acle_se_SECURE_SystemCoreClockUpdate+0x192>
341884e8:	f200 8090 	bhi.w	3418860c <__acle_se_SECURE_SystemCoreClockUpdate+0x17c>
341884ec:	2800      	cmp	r0, #0
341884ee:	f000 8086 	beq.w	341885fe <__acle_se_SECURE_SystemCoreClockUpdate+0x16e>
341884f2:	4b58      	ldr	r3, [pc, #352]	@ (34188654 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
341884f4:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
341884f6:	059b      	lsls	r3, r3, #22
341884f8:	f100 80a1 	bmi.w	3418863e <__acle_se_SECURE_SystemCoreClockUpdate+0x1ae>
341884fc:	4856      	ldr	r0, [pc, #344]	@ (34188658 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>)
341884fe:	4b55      	ldr	r3, [pc, #340]	@ (34188654 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188500:	f8d3 30c4 	ldr.w	r3, [r3, #196]	@ 0xc4
34188504:	f3c3 4307 	ubfx	r3, r3, #16, #8
34188508:	3301      	adds	r3, #1
3418850a:	fbb0 f0f3 	udiv	r0, r0, r3
3418850e:	e000      	b.n	34188512 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188510:	4852      	ldr	r0, [pc, #328]	@ (3418865c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188512:	4b53      	ldr	r3, [pc, #332]	@ (34188660 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d0>)
34188514:	6018      	str	r0, [r3, #0]
34188516:	ec9f 0a10 	vscclrm	{s0-s15, VPR}
3418851a:	e89f 900e 	clrm	{r1, r2, r3, ip, APSR}
3418851e:	ecfd cf81 	vldr	FPCXTNS, [sp], #4
34188522:	4774      	bxns	lr
34188524:	6c93      	ldr	r3, [r2, #72]	@ 0x48
34188526:	484f      	ldr	r0, [pc, #316]	@ (34188664 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188528:	f3c3 13c1 	ubfx	r3, r3, #7, #2
3418852c:	40d8      	lsrs	r0, r3
3418852e:	e7f0      	b.n	34188512 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188530:	2000      	movs	r0, #0
34188532:	e7ee      	b.n	34188512 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188534:	484c      	ldr	r0, [pc, #304]	@ (34188668 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188536:	e7ec      	b.n	34188512 <__acle_se_SECURE_SystemCoreClockUpdate+0x82>
34188538:	f8d2 3090 	ldr.w	r3, [r2, #144]	@ 0x90
3418853c:	0119      	lsls	r1, r3, #4
3418853e:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
34188542:	d4cd      	bmi.n	341884e0 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
34188544:	f8d2 1094 	ldr.w	r1, [r2, #148]	@ 0x94
34188548:	f8d2 2098 	ldr.w	r2, [r2, #152]	@ 0x98
3418854c:	f3c3 5c05 	ubfx	ip, r3, #20, #6
34188550:	f3c3 230b 	ubfx	r3, r3, #8, #12
34188554:	ee07 3a90 	vmov	s15, r3
34188558:	f021 437f 	bic.w	r3, r1, #4278190080	@ 0xff000000
3418855c:	ee06 3a90 	vmov	s13, r3
34188560:	f3c2 63c2 	ubfx	r3, r2, #27, #3
34188564:	ee06 3a10 	vmov	s12, r3
34188568:	f1b0 5f00 	cmp.w	r0, #536870912	@ 0x20000000
3418856c:	f3c2 6302 	ubfx	r3, r2, #24, #3
34188570:	ee05 ca90 	vmov	s11, ip
34188574:	ee07 3a10 	vmov	s14, r3
34188578:	d05e      	beq.n	34188638 <__acle_se_SECURE_SystemCoreClockUpdate+0x1a8>
3418857a:	d84c      	bhi.n	34188616 <__acle_se_SECURE_SystemCoreClockUpdate+0x186>
3418857c:	2800      	cmp	r0, #0
3418857e:	d052      	beq.n	34188626 <__acle_se_SECURE_SystemCoreClockUpdate+0x196>
34188580:	4b34      	ldr	r3, [pc, #208]	@ (34188654 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188582:	6c5b      	ldr	r3, [r3, #68]	@ 0x44
34188584:	059a      	lsls	r2, r3, #22
34188586:	d561      	bpl.n	3418864c <__acle_se_SECURE_SystemCoreClockUpdate+0x1bc>
34188588:	ed9f 5a37 	vldr	s10, [pc, #220]	@ 34188668 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>
3418858c:	eeb8 5ac5 	vcvt.f32.s32	s10, s10
34188590:	eef8 6ae6 	vcvt.f32.s32	s13, s13
34188594:	eef8 7ae7 	vcvt.f32.s32	s15, s15
34188598:	eddf 4a34 	vldr	s9, [pc, #208]	@ 3418866c <__acle_se_SECURE_SystemCoreClockUpdate+0x1dc>
3418859c:	eee6 7aa4 	vfma.f32	s15, s13, s9
341885a0:	eef8 5ae5 	vcvt.f32.s32	s11, s11
341885a4:	ee67 7a85 	vmul.f32	s15, s15, s10
341885a8:	eeb8 6ac6 	vcvt.f32.s32	s12, s12
341885ac:	eeb8 7ac7 	vcvt.f32.s32	s14, s14
341885b0:	eec7 6aa5 	vdiv.f32	s13, s15, s11
341885b4:	ee26 7a07 	vmul.f32	s14, s12, s14
341885b8:	eec6 7a87 	vdiv.f32	s15, s13, s14
341885bc:	eefc 7ae7 	vcvt.u32.f32	s15, s15
341885c0:	ee17 0a90 	vmov	r0, s15
341885c4:	e79b      	b.n	341884fe <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
341885c6:	f8d2 30b0 	ldr.w	r3, [r2, #176]	@ 0xb0
341885ca:	0119      	lsls	r1, r3, #4
341885cc:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341885d0:	d486      	bmi.n	341884e0 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
341885d2:	f8d2 10b4 	ldr.w	r1, [r2, #180]	@ 0xb4
341885d6:	f8d2 20b8 	ldr.w	r2, [r2, #184]	@ 0xb8
341885da:	e7b7      	b.n	3418854c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341885dc:	f8d2 30a0 	ldr.w	r3, [r2, #160]	@ 0xa0
341885e0:	0119      	lsls	r1, r3, #4
341885e2:	f003 40e0 	and.w	r0, r3, #1879048192	@ 0x70000000
341885e6:	f53f af7b 	bmi.w	341884e0 <__acle_se_SECURE_SystemCoreClockUpdate+0x50>
341885ea:	f8d2 10a4 	ldr.w	r1, [r2, #164]	@ 0xa4
341885ee:	f8d2 20a8 	ldr.w	r2, [r2, #168]	@ 0xa8
341885f2:	e7ab      	b.n	3418854c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341885f4:	f8d2 1084 	ldr.w	r1, [r2, #132]	@ 0x84
341885f8:	f8d2 2088 	ldr.w	r2, [r2, #136]	@ 0x88
341885fc:	e7a6      	b.n	3418854c <__acle_se_SECURE_SystemCoreClockUpdate+0xbc>
341885fe:	4b15      	ldr	r3, [pc, #84]	@ (34188654 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188600:	4818      	ldr	r0, [pc, #96]	@ (34188664 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
34188602:	6c9b      	ldr	r3, [r3, #72]	@ 0x48
34188604:	f3c3 13c1 	ubfx	r3, r3, #7, #2
34188608:	40d8      	lsrs	r0, r3
3418860a:	e778      	b.n	341884fe <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418860c:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
34188610:	d11a      	bne.n	34188648 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b8>
34188612:	4817      	ldr	r0, [pc, #92]	@ (34188670 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>)
34188614:	e773      	b.n	341884fe <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188616:	f1b0 5f40 	cmp.w	r0, #805306368	@ 0x30000000
3418861a:	d112      	bne.n	34188642 <__acle_se_SECURE_SystemCoreClockUpdate+0x1b2>
3418861c:	ed9f 5a14 	vldr	s10, [pc, #80]	@ 34188670 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e0>
34188620:	e7b4      	b.n	3418858c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188622:	480e      	ldr	r0, [pc, #56]	@ (3418865c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>)
34188624:	e76b      	b.n	341884fe <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188626:	4a0b      	ldr	r2, [pc, #44]	@ (34188654 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c4>)
34188628:	4b0e      	ldr	r3, [pc, #56]	@ (34188664 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d4>)
3418862a:	6c92      	ldr	r2, [r2, #72]	@ 0x48
3418862c:	f3c2 12c1 	ubfx	r2, r2, #7, #2
34188630:	40d3      	lsrs	r3, r2
34188632:	ee05 3a10 	vmov	s10, r3
34188636:	e7a9      	b.n	3418858c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188638:	ed9f 5a08 	vldr	s10, [pc, #32]	@ 3418865c <__acle_se_SECURE_SystemCoreClockUpdate+0x1cc>
3418863c:	e7a6      	b.n	3418858c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
3418863e:	480a      	ldr	r0, [pc, #40]	@ (34188668 <__acle_se_SECURE_SystemCoreClockUpdate+0x1d8>)
34188640:	e75d      	b.n	341884fe <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
34188642:	ed9f 5a0c 	vldr	s10, [pc, #48]	@ 34188674 <__acle_se_SECURE_SystemCoreClockUpdate+0x1e4>
34188646:	e7a3      	b.n	34188590 <__acle_se_SECURE_SystemCoreClockUpdate+0x100>
34188648:	2000      	movs	r0, #0
3418864a:	e758      	b.n	341884fe <__acle_se_SECURE_SystemCoreClockUpdate+0x6e>
3418864c:	ed9f 5a02 	vldr	s10, [pc, #8]	@ 34188658 <__acle_se_SECURE_SystemCoreClockUpdate+0x1c8>
34188650:	e79c      	b.n	3418858c <__acle_se_SECURE_SystemCoreClockUpdate+0xfc>
34188652:	bf00      	nop
34188654:	56028000 	.word	0x56028000
34188658:	003d0900 	.word	0x003d0900
3418865c:	02dc6c00 	.word	0x02dc6c00
34188660:	341d4218 	.word	0x341d4218
34188664:	03d09000 	.word	0x03d09000
34188668:	00f42400 	.word	0x00f42400
3418866c:	33800000 	.word	0x33800000
34188670:	00bb8000 	.word	0x00bb8000
34188674:	00000000 	.word	0x00000000

34188678 <Reset_Handler>:
34188678:	480f      	ldr	r0, [pc, #60]	@ (341886b8 <LoopForever+0x4>)
3418867a:	f380 880a 	msr	MSPLIM, r0
3418867e:	480f      	ldr	r0, [pc, #60]	@ (341886bc <LoopForever+0x8>)
34188680:	4685      	mov	sp, r0
34188682:	f7ff fd59 	bl	34188138 <SystemInit>
34188686:	480e      	ldr	r0, [pc, #56]	@ (341886c0 <LoopForever+0xc>)
34188688:	490e      	ldr	r1, [pc, #56]	@ (341886c4 <LoopForever+0x10>)
3418868a:	4a0f      	ldr	r2, [pc, #60]	@ (341886c8 <LoopForever+0x14>)
3418868c:	2300      	movs	r3, #0
3418868e:	e002      	b.n	34188696 <LoopCopyDataInit>

34188690 <CopyDataInit>:
34188690:	58d4      	ldr	r4, [r2, r3]
34188692:	50c4      	str	r4, [r0, r3]
34188694:	3304      	adds	r3, #4

34188696 <LoopCopyDataInit>:
34188696:	18c4      	adds	r4, r0, r3
34188698:	428c      	cmp	r4, r1
3418869a:	d3f9      	bcc.n	34188690 <CopyDataInit>
3418869c:	4a0b      	ldr	r2, [pc, #44]	@ (341886cc <LoopForever+0x18>)
3418869e:	4c0c      	ldr	r4, [pc, #48]	@ (341886d0 <LoopForever+0x1c>)
341886a0:	2300      	movs	r3, #0
341886a2:	e001      	b.n	341886a8 <LoopFillZerobss>

341886a4 <FillZerobss>:
341886a4:	6013      	str	r3, [r2, #0]
341886a6:	3204      	adds	r2, #4

341886a8 <LoopFillZerobss>:
341886a8:	42a2      	cmp	r2, r4
341886aa:	d3fb      	bcc.n	341886a4 <FillZerobss>
341886ac:	f001 fe04 	bl	3418a2b8 <__libc_init_array>
341886b0:	f7f8 fc92 	bl	34180fd8 <main>

341886b4 <LoopForever>:
341886b4:	e7fe      	b.n	341886b4 <LoopForever>
341886b6:	0000      	.short	0x0000
341886b8:	341fe000 	.word	0x341fe000
341886bc:	34200000 	.word	0x34200000
341886c0:	341c0000 	.word	0x341c0000
341886c4:	341d43e4 	.word	0x341d43e4
341886c8:	3418c404 	.word	0x3418c404
341886cc:	341d43e8 	.word	0x341d43e8
341886d0:	341d8830 	.word	0x341d8830

341886d4 <ADC1_2_IRQHandler>:
341886d4:	e7fe      	b.n	341886d4 <ADC1_2_IRQHandler>
	...

341886d8 <arm_svm_rbf_init_f16>:
341886d8:	60c3      	str	r3, [r0, #12]
341886da:	9b00      	ldr	r3, [sp, #0]
341886dc:	ed80 0904 	vstr.16	s0, [r0, #8]
341886e0:	6103      	str	r3, [r0, #16]
341886e2:	9b01      	ldr	r3, [sp, #4]
341886e4:	edc0 090c 	vstr.16	s1, [r0, #24]
341886e8:	e9c0 1200 	strd	r1, r2, [r0]
341886ec:	6143      	str	r3, [r0, #20]
341886ee:	4770      	bx	lr

341886f0 <arm_svm_rbf_init_f32>:
341886f0:	60c3      	str	r3, [r0, #12]
341886f2:	9b00      	ldr	r3, [sp, #0]
341886f4:	ed80 0a02 	vstr	s0, [r0, #8]
341886f8:	6103      	str	r3, [r0, #16]
341886fa:	9b01      	ldr	r3, [sp, #4]
341886fc:	edc0 0a06 	vstr	s1, [r0, #24]
34188700:	e9c0 1200 	strd	r1, r2, [r0]
34188704:	6143      	str	r3, [r0, #20]
34188706:	4770      	bx	lr

34188708 <arm_svm_rbf_predict_f16>:
34188708:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418870c:	e9d0 e400 	ldrd	lr, r4, [r0]
34188710:	ed2d 8b10 	vpush	{d8-d15}
34188714:	f240 0300 	movw	r3, #0
34188718:	edd0 7904 	vldr.16	s15, [r0, #8]
3418871c:	b0b7      	sub	sp, #220	@ 0xdc
3418871e:	f1be 0f03 	cmp.w	lr, #3
34188722:	468a      	mov	sl, r1
34188724:	e9d0 1c03 	ldrd	r1, ip, [r0, #12]
34188728:	4605      	mov	r5, r0
3418872a:	eeaa 3b30 	vdup.16	q5, r3
3418872e:	edcd 7961 	vstr.16	s15, [sp, #194]	@ 0xc2
34188732:	9231      	str	r2, [sp, #196]	@ 0xc4
34188734:	912f      	str	r1, [sp, #188]	@ 0xbc
34188736:	f240 8393 	bls.w	34188e60 <arm_svm_rbf_predict_f16+0x758>
3418873a:	edd0 790c 	vldr.16	s15, [r0, #24]
3418873e:	f643 138c 	movw	r3, #14732	@ 0x398c
34188742:	eef1 7967 	vneg.f16	s15, s15
34188746:	edcd 792b 	vstr.16	s15, [sp, #86]	@ 0x56
3418874a:	eea6 3b30 	vdup.16	q3, r3
3418874e:	4bc5      	ldr	r3, [pc, #788]	@ (34188a64 <arm_svm_rbf_predict_f16+0x35c>)
34188750:	ed8d 7e98 	vstrh.16	q3, [sp, #48]
34188754:	edd3 7904 	vldr.16	s15, [r3, #8]
34188758:	ee17 6990 	vmov.f16	r6, s15
3418875c:	eea6 6b30 	vdup.16	q3, r6
34188760:	ed8d 7eac 	vstrh.16	q3, [sp, #88]
34188764:	edd3 7906 	vldr.16	s15, [r3, #12]
34188768:	edcd 7908 	vstr.16	s15, [sp, #16]
3418876c:	edd3 7905 	vldr.16	s15, [r3, #10]
34188770:	edcd 793c 	vstr.16	s15, [sp, #120]	@ 0x78
34188774:	edd3 7907 	vldr.16	s15, [r3, #14]
34188778:	4689      	mov	r9, r1
3418877a:	f8bd 1010 	ldrh.w	r1, [sp, #16]
3418877e:	edcd 7944 	vstr.16	s15, [sp, #136]	@ 0x88
34188782:	eea6 1b30 	vdup.16	q3, r1
34188786:	ed8d 7eb4 	vstrh.16	q3, [sp, #104]
3418878a:	edd3 7900 	vldr.16	s15, [r3]
3418878e:	2204      	movs	r2, #4
34188790:	edcd 7923 	vstr.16	s15, [sp, #70]	@ 0x46
34188794:	edd3 7902 	vldr.16	s15, [r3, #4]
34188798:	f012 e801 	vctp.16	r2
3418879c:	edcd 7924 	vstr.16	s15, [sp, #72]	@ 0x48
341887a0:	edd3 7901 	vldr.16	s15, [r3, #2]
341887a4:	eefd 2a10 	vmrs	r2, p0
341887a8:	edcd 7925 	vstr.16	s15, [sp, #74]	@ 0x4a
341887ac:	edd3 7903 	vldr.16	s15, [r3, #6]
341887b0:	ea4f 0bd4 	mov.w	fp, r4, lsr #3
341887b4:	f004 0007 	and.w	r0, r4, #7
341887b8:	0063      	lsls	r3, r4, #1
341887ba:	f010 e801 	vctp.16	r0
341887be:	9010      	str	r0, [sp, #64]	@ 0x40
341887c0:	eb04 018b 	add.w	r1, r4, fp, lsl #2
341887c4:	ea4f 100b 	mov.w	r0, fp, lsl #4
341887c8:	9308      	str	r3, [sp, #32]
341887ca:	00e3      	lsls	r3, r4, #3
341887cc:	f8ad 20c0 	strh.w	r2, [sp, #192]	@ 0xc0
341887d0:	9028      	str	r0, [sp, #160]	@ 0xa0
341887d2:	eb04 0244 	add.w	r2, r4, r4, lsl #1
341887d6:	eb01 008b 	add.w	r0, r1, fp, lsl #2
341887da:	9304      	str	r3, [sp, #16]
341887dc:	0089      	lsls	r1, r1, #2
341887de:	00a3      	lsls	r3, r4, #2
341887e0:	9127      	str	r1, [sp, #156]	@ 0x9c
341887e2:	9313      	str	r3, [sp, #76]	@ 0x4c
341887e4:	0041      	lsls	r1, r0, #1
341887e6:	0053      	lsls	r3, r2, #1
341887e8:	ea4f 100b 	mov.w	r0, fp, lsl #4
341887ec:	9314      	str	r3, [sp, #80]	@ 0x50
341887ee:	eb00 0342 	add.w	r3, r0, r2, lsl #1
341887f2:	9329      	str	r3, [sp, #164]	@ 0xa4
341887f4:	eb0a 130b 	add.w	r3, sl, fp, lsl #4
341887f8:	edcd 792a 	vstr.16	s15, [sp, #84]	@ 0x54
341887fc:	9126      	str	r1, [sp, #152]	@ 0x98
341887fe:	932e      	str	r3, [sp, #184]	@ 0xb8
34188800:	f8bd 3078 	ldrh.w	r3, [sp, #120]	@ 0x78
34188804:	4677      	mov	r7, lr
34188806:	eea6 3b30 	vdup.16	q3, r3
3418880a:	f8bd 3088 	ldrh.w	r3, [sp, #136]	@ 0x88
3418880e:	ed8d 7ebc 	vstrh.16	q3, [sp, #120]
34188812:	eea6 3b30 	vdup.16	q3, r3
34188816:	4666      	mov	r6, ip
34188818:	eefd 8a10 	vmrs	r8, p0
3418881c:	ed8d 7ec4 	vstrh.16	q3, [sp, #136]
34188820:	ed8d be80 	vstrh.16	q5, [sp, #0]
34188824:	ed8d bed4 	vstrh.16	q5, [sp, #168]
34188828:	ec51 0b1a 	vmov	r0, r1, d10
3418882c:	ec53 2b1b 	vmov	r2, r3, d11
34188830:	e9cd e432 	strd	lr, r4, [sp, #200]	@ 0xc8
34188834:	f8cd c0d0 	str.w	ip, [sp, #208]	@ 0xd0
34188838:	9535      	str	r5, [sp, #212]	@ 0xd4
3418883a:	9c08      	ldr	r4, [sp, #32]
3418883c:	ec41 0b12 	vmov	d2, r0, r1
34188840:	ec43 2b13 	vmov	d3, r2, r3
34188844:	eb04 0c06 	add.w	ip, r4, r6
34188848:	9c13      	ldr	r4, [sp, #76]	@ 0x4c
3418884a:	4652      	mov	r2, sl
3418884c:	1935      	adds	r5, r6, r4
3418884e:	9c14      	ldr	r4, [sp, #80]	@ 0x50
34188850:	4633      	mov	r3, r6
34188852:	1934      	adds	r4, r6, r4
34188854:	f1bb 0f00 	cmp.w	fp, #0
34188858:	f000 80fc 	beq.w	34188a54 <arm_svm_rbf_predict_f16+0x34c>
3418885c:	f04b e001 	dls	lr, fp
34188860:	ef22 0152 	vmov	q0, q1
34188864:	ef22 8152 	vmov	q4, q1
34188868:	ef22 c152 	vmov	q6, q1
3418886c:	ecb2 7e88 	vldrh.u16	q3, [r2], #16
34188870:	ecb3 5e88 	vldrh.u16	q2, [r3], #16
34188874:	ef36 4d44 	vsub.f16	q2, q3, q2
34188878:	ef14 cc54 	vfma.f16	q6, q2, q2
3418887c:	ecbc 5e88 	vldrh.u16	q2, [ip], #16
34188880:	ef36 4d44 	vsub.f16	q2, q3, q2
34188884:	ef14 8c54 	vfma.f16	q4, q2, q2
34188888:	ecb5 5e88 	vldrh.u16	q2, [r5], #16
3418888c:	ef36 4d44 	vsub.f16	q2, q3, q2
34188890:	ef14 0c54 	vfma.f16	q0, q2, q2
34188894:	ecb4 5e88 	vldrh.u16	q2, [r4], #16
34188898:	ef36 6d44 	vsub.f16	q3, q3, q2
3418889c:	ef16 2c56 	vfma.f16	q1, q3, q3
341888a0:	f00f c01d 	le	lr, 3418886c <arm_svm_rbf_predict_f16+0x164>
341888a4:	9b29      	ldr	r3, [sp, #164]	@ 0xa4
341888a6:	9a2e      	ldr	r2, [sp, #184]	@ 0xb8
341888a8:	18f4      	adds	r4, r6, r3
341888aa:	9b27      	ldr	r3, [sp, #156]	@ 0x9c
341888ac:	18f5      	adds	r5, r6, r3
341888ae:	9b26      	ldr	r3, [sp, #152]	@ 0x98
341888b0:	eb06 0c03 	add.w	ip, r6, r3
341888b4:	9b28      	ldr	r3, [sp, #160]	@ 0xa0
341888b6:	18f3      	adds	r3, r6, r3
341888b8:	9910      	ldr	r1, [sp, #64]	@ 0x40
341888ba:	b329      	cbz	r1, 34188908 <arm_svm_rbf_predict_f16+0x200>
341888bc:	eeed 8a10 	vmsr	p0, r8
341888c0:	fe71 0f4d 	vpst
341888c4:	ed92 7e80 	vldrht.u16	q3, [r2, #0]
341888c8:	fe71 0f4d 	vpst
341888cc:	ed93 5e80 	vldrht.u16	q2, [r3, #0]
341888d0:	ef36 4d44 	vsub.f16	q2, q3, q2
341888d4:	ef14 cc54 	vfma.f16	q6, q2, q2
341888d8:	fe71 0f4d 	vpst
341888dc:	ed9c 5e80 	vldrht.u16	q2, [ip, #0]
341888e0:	ef36 4d44 	vsub.f16	q2, q3, q2
341888e4:	ef14 8c54 	vfma.f16	q4, q2, q2
341888e8:	fe71 0f4d 	vpst
341888ec:	ed95 5e80 	vldrht.u16	q2, [r5, #0]
341888f0:	ef36 4d44 	vsub.f16	q2, q3, q2
341888f4:	ef14 0c54 	vfma.f16	q0, q2, q2
341888f8:	fe71 0f4d 	vpst
341888fc:	ed94 5e80 	vldrht.u16	q2, [r4, #0]
34188900:	ef36 6d44 	vsub.f16	q3, q3, q2
34188904:	ef16 2c56 	vfma.f16	q1, q3, q3
34188908:	ffb4 40cc 	vrev32.16	q2, q6
3418890c:	ef14 cd4c 	vadd.f16	q6, q2, q6
34188910:	ffb4 40c8 	vrev32.16	q2, q4
34188914:	ef14 4d48 	vadd.f16	q2, q2, q4
34188918:	ffb8 804c 	vrev64.32	q4, q6
3418891c:	ef18 8d4c 	vadd.f16	q4, q4, q6
34188920:	ee99 2b30 	vmov.u16	r2, d9[0]
34188924:	eeb0 ca48 	vmov.f32	s24, s16
34188928:	ee08 2910 	vmov.f16	s16, r2
3418892c:	ee3c c908 	vadd.f16	s24, s24, s16
34188930:	ffb4 80c0 	vrev32.16	q4, q0
34188934:	ef18 0d40 	vadd.f16	q0, q4, q0
34188938:	ffb8 8044 	vrev64.32	q4, q2
3418893c:	ee1c 2910 	vmov.f16	r2, s24
34188940:	ef18 4d44 	vadd.f16	q2, q4, q2
34188944:	ee06 2b30 	vmov.16	d6[0], r2
34188948:	ee95 2b30 	vmov.u16	r2, d5[0]
3418894c:	eeb0 8a44 	vmov.f32	s16, s8
34188950:	ee05 2990 	vmov.f16	s11, r2
34188954:	ee38 8925 	vadd.f16	s16, s16, s11
34188958:	ffb4 40c2 	vrev32.16	q2, q1
3418895c:	ef14 4d42 	vadd.f16	q2, q2, q1
34188960:	ffb8 2040 	vrev64.32	q1, q0
34188964:	ee18 2910 	vmov.f16	r2, s16
34188968:	ef12 2d40 	vadd.f16	q1, q1, q0
3418896c:	ee06 2b70 	vmov.16	d6[1], r2
34188970:	ee93 2b30 	vmov.u16	r2, d3[0]
34188974:	eef0 1a42 	vmov.f32	s3, s4
34188978:	ee03 2990 	vmov.f16	s7, r2
3418897c:	ee71 19a3 	vadd.f16	s3, s3, s7
34188980:	ffb8 2044 	vrev64.32	q1, q2
34188984:	ee11 2990 	vmov.f16	r2, s3
34188988:	ef12 4d44 	vadd.f16	q2, q1, q2
3418898c:	ee26 2b30 	vmov.16	d6[2], r2
34188990:	ee95 2b30 	vmov.u16	r2, d5[0]
34188994:	eef0 3a44 	vmov.f32	s7, s8
34188998:	ee05 2990 	vmov.f16	s11, r2
3418899c:	ee73 39a5 	vadd.f16	s7, s7, s11
341889a0:	ee13 2990 	vmov.f16	r2, s7
341889a4:	ee26 2b70 	vmov.16	d6[3], r2
341889a8:	f8bd 2056 	ldrh.w	r2, [sp, #86]	@ 0x56
341889ac:	ed9d 1e98 	vldrh.u16	q0, [sp, #48]
341889b0:	fe37 6e62 	vmul.f16	q3, q3, r2
341889b4:	f643 52c5 	movw	r2, #15813	@ 0x3dc5
341889b8:	fe37 2e62 	vmul.f16	q1, q3, r2
341889bc:	ffb7 2742 	vcvt.s16.f16	q1, q1
341889c0:	ffb7 4642 	vcvt.f16.s16	q2, q1
341889c4:	9b04      	ldr	r3, [sp, #16]
341889c6:	ef34 6c50 	vfms.f16	q3, q2, q0
341889ca:	441e      	add	r6, r3
341889cc:	f64f 73f2 	movw	r3, #65522	@ 0xfff2
341889d0:	ed9d 5eac 	vldrh.u16	q2, [sp, #88]
341889d4:	ed9d 9eb4 	vldrh.u16	q4, [sp, #104]
341889d8:	fe13 1fc3 	vcmp.s16	lt, q1, r3
341889dc:	f8bd 3046 	ldrh.w	r3, [sp, #70]	@ 0x46
341889e0:	ff16 0d56 	vmul.f16	q0, q3, q3
341889e4:	fe37 5e43 	vfmas.f16	q2, q3, r3
341889e8:	f8bd 3048 	ldrh.w	r3, [sp, #72]	@ 0x48
341889ec:	ed9d fec4 	vldrh.u16	q7, [sp, #136]
341889f0:	fe37 9e43 	vfmas.f16	q4, q3, r3
341889f4:	ef18 4c50 	vfma.f16	q2, q4, q0
341889f8:	ed9d 9ebc 	vldrh.u16	q4, [sp, #120]
341889fc:	f8bd 304a 	ldrh.w	r3, [sp, #74]	@ 0x4a
34188a00:	ef9a 2752 	vqshl.s16	q1, q1, #10
34188a04:	fe37 9e43 	vfmas.f16	q4, q3, r3
34188a08:	f8bd 3054 	ldrh.w	r3, [sp, #84]	@ 0x54
34188a0c:	ecb9 de84 	vldrh.u16	q6, [r9], #8
34188a10:	fe37 fe43 	vfmas.f16	q7, q3, r3
34188a14:	ef1e 8c50 	vfma.f16	q4, q7, q0
34188a18:	ff10 0d50 	vmul.f16	q0, q0, q0
34188a1c:	ef18 4c50 	vfma.f16	q2, q4, q0
34188a20:	f240 0300 	movw	r3, #0
34188a24:	ef14 4052 	vqadd.s16	q2, q2, q1
34188a28:	fe71 0f4d 	vpst
34188a2c:	eea4 3b30 	vdupt.16	q2, r3
34188a30:	f8bd 30c0 	ldrh.w	r3, [sp, #192]	@ 0xc0
34188a34:	3f04      	subs	r7, #4
34188a36:	eeed 3a10 	vmsr	p0, r3
34188a3a:	2f03      	cmp	r7, #3
34188a3c:	fe71 0f4d 	vpst
34188a40:	ef1c ac54 	vfmat.f16	q5, q6, q2
34188a44:	d910      	bls.n	34188a68 <arm_svm_rbf_predict_f16+0x360>
34188a46:	ed9d 7ed4 	vldrh.u16	q3, [sp, #168]
34188a4a:	ec51 0b16 	vmov	r0, r1, d6
34188a4e:	ec53 2b17 	vmov	r2, r3, d7
34188a52:	e6f2      	b.n	3418883a <arm_svm_rbf_predict_f16+0x132>
34188a54:	ef22 0152 	vmov	q0, q1
34188a58:	ef22 8152 	vmov	q4, q1
34188a5c:	ef22 c152 	vmov	q6, q1
34188a60:	e72a      	b.n	341888b8 <arm_svm_rbf_predict_f16+0x1b0>
34188a62:	bf00      	nop
34188a64:	3418c070 	.word	0x3418c070
34188a68:	9804      	ldr	r0, [sp, #16]
34188a6a:	9a2f      	ldr	r2, [sp, #188]	@ 0xbc
34188a6c:	e9dd e432 	ldrd	lr, r4, [sp, #200]	@ 0xc8
34188a70:	f1ae 0304 	sub.w	r3, lr, #4
34188a74:	089b      	lsrs	r3, r3, #2
34188a76:	e9dd c534 	ldrd	ip, r5, [sp, #208]	@ 0xd0
34188a7a:	3208      	adds	r2, #8
34188a7c:	eb0c 0100 	add.w	r1, ip, r0
34188a80:	fb03 1c00 	mla	ip, r3, r0, r1
34188a84:	eb02 03c3 	add.w	r3, r2, r3, lsl #3
34188a88:	932f      	str	r3, [sp, #188]	@ 0xbc
34188a8a:	f00e 0603 	and.w	r6, lr, #3
34188a8e:	2e01      	cmp	r6, #1
34188a90:	f240 80f9 	bls.w	34188c86 <arm_svm_rbf_predict_f16+0x57e>
34188a94:	f240 0300 	movw	r3, #0
34188a98:	eea0 3b30 	vdup.16	q0, r3
34188a9c:	08e0      	lsrs	r0, r4, #3
34188a9e:	ef20 2150 	vmov	q1, q0
34188aa2:	ea4f 0844 	mov.w	r8, r4, lsl #1
34188aa6:	eb0c 0744 	add.w	r7, ip, r4, lsl #1
34188aaa:	f000 81db 	beq.w	34188e64 <arm_svm_rbf_predict_f16+0x75c>
34188aae:	4651      	mov	r1, sl
34188ab0:	463a      	mov	r2, r7
34188ab2:	4663      	mov	r3, ip
34188ab4:	f040 e001 	dls	lr, r0
34188ab8:	ecb1 7e88 	vldrh.u16	q3, [r1], #16
34188abc:	ecb3 5e88 	vldrh.u16	q2, [r3], #16
34188ac0:	ecb2 9e88 	vldrh.u16	q4, [r2], #16
34188ac4:	ef36 4d44 	vsub.f16	q2, q3, q2
34188ac8:	ef36 6d48 	vsub.f16	q3, q3, q4
34188acc:	ef14 0c54 	vfma.f16	q0, q2, q2
34188ad0:	ef16 2c56 	vfma.f16	q1, q3, q3
34188ad4:	f00f c011 	le	lr, 34188ab8 <arm_svm_rbf_predict_f16+0x3b0>
34188ad8:	1e43      	subs	r3, r0, #1
34188ada:	011b      	lsls	r3, r3, #4
34188adc:	f103 0210 	add.w	r2, r3, #16
34188ae0:	4494      	add	ip, r2
34188ae2:	18b9      	adds	r1, r7, r2
34188ae4:	f10a 0210 	add.w	r2, sl, #16
34188ae8:	441a      	add	r2, r3
34188aea:	f014 0307 	ands.w	r3, r4, #7
34188aee:	d015      	beq.n	34188b1c <arm_svm_rbf_predict_f16+0x414>
34188af0:	f013 e801 	vctp.16	r3
34188af4:	fe71 0f4d 	vpst
34188af8:	ed92 7e80 	vldrht.u16	q3, [r2, #0]
34188afc:	fe71 0f4d 	vpst
34188b00:	ed9c 5e80 	vldrht.u16	q2, [ip, #0]
34188b04:	ef36 4d44 	vsub.f16	q2, q3, q2
34188b08:	ef14 0c54 	vfma.f16	q0, q2, q2
34188b0c:	fe71 0f4d 	vpst
34188b10:	ed91 5e80 	vldrht.u16	q2, [r1, #0]
34188b14:	ef36 6d44 	vsub.f16	q3, q3, q2
34188b18:	ef16 2c56 	vfma.f16	q1, q3, q3
34188b1c:	ffb4 80c0 	vrev32.16	q4, q0
34188b20:	4bd2      	ldr	r3, [pc, #840]	@ (34188e6c <arm_svm_rbf_predict_f16+0x764>)
34188b22:	ef18 8d40 	vadd.f16	q4, q4, q0
34188b26:	edd3 1900 	vldr.16	s3, [r3]
34188b2a:	edcd 1920 	vstr.16	s3, [sp, #64]	@ 0x40
34188b2e:	edd3 1902 	vldr.16	s3, [r3, #4]
34188b32:	edcd 1918 	vstr.16	s3, [sp, #48]	@ 0x30
34188b36:	edd3 1901 	vldr.16	s3, [r3, #2]
34188b3a:	edd5 590c 	vldr.16	s11, [r5, #24]
34188b3e:	edcd 1924 	vstr.16	s3, [sp, #72]	@ 0x48
34188b42:	edd3 1903 	vldr.16	s3, [r3, #6]
34188b46:	eef1 5965 	vneg.f16	s11, s11
34188b4a:	edcd 192a 	vstr.16	s3, [sp, #84]	@ 0x54
34188b4e:	ffb8 0048 	vrev64.32	q0, q4
34188b52:	ee15 2990 	vmov.f16	r2, s11
34188b56:	ef10 0d48 	vadd.f16	q0, q0, q4
34188b5a:	edd3 5904 	vldr.16	s11, [r3, #8]
34188b5e:	eb07 0c08 	add.w	ip, r7, r8
34188b62:	edcd 5908 	vstr.16	s11, [sp, #16]
34188b66:	ee91 8b30 	vmov.u16	r8, d1[0]
34188b6a:	edd3 5906 	vldr.16	s11, [r3, #12]
34188b6e:	eeb0 8a40 	vmov.f32	s16, s0
34188b72:	edcd 5910 	vstr.16	s11, [sp, #32]
34188b76:	ee01 8990 	vmov.f16	s3, r8
34188b7a:	edd3 5905 	vldr.16	s11, [r3, #10]
34188b7e:	ee38 8921 	vadd.f16	s16, s16, s3
34188b82:	edcd 5923 	vstr.16	s11, [sp, #70]	@ 0x46
34188b86:	edd3 5907 	vldr.16	s11, [r3, #14]
34188b8a:	f8bd 1010 	ldrh.w	r1, [sp, #16]
34188b8e:	edcd 5925 	vstr.16	s11, [sp, #74]	@ 0x4a
34188b92:	eea4 1b30 	vdup.16	q2, r1
34188b96:	ee18 1910 	vmov.f16	r1, s16
34188b9a:	ee06 1b30 	vmov.16	d6[0], r1
34188b9e:	f8bd 1020 	ldrh.w	r1, [sp, #32]
34188ba2:	f643 1e8c 	movw	lr, #14732	@ 0x398c
34188ba6:	eea8 1b30 	vdup.16	q4, r1
34188baa:	f8bd 1046 	ldrh.w	r1, [sp, #70]	@ 0x46
34188bae:	eea0 eb30 	vdup.16	q0, lr
34188bb2:	eeae 1b30 	vdup.16	q7, r1
34188bb6:	f8bd 104a 	ldrh.w	r1, [sp, #74]	@ 0x4a
34188bba:	ed8d 9e90 	vstrh.16	q4, [sp, #32]
34188bbe:	eeac 1b30 	vdup.16	q6, r1
34188bc2:	992f      	ldr	r1, [sp, #188]	@ 0xbc
34188bc4:	ffb4 80c2 	vrev32.16	q4, q1
34188bc8:	468e      	mov	lr, r1
34188bca:	ef18 8d42 	vadd.f16	q4, q4, q1
34188bce:	ed9e 3e80 	vldrh.u16	q1, [lr, #0]
34188bd2:	ed8d 3e88 	vstrh.16	q1, [sp, #16]
34188bd6:	ffb8 2048 	vrev64.32	q1, q4
34188bda:	ef12 2d48 	vadd.f16	q1, q1, q4
34188bde:	ee93 eb30 	vmov.u16	lr, d3[0]
34188be2:	eeb0 8a42 	vmov.f32	s16, s4
34188be6:	ee03 e990 	vmov.f16	s7, lr
34188bea:	ee38 8923 	vadd.f16	s16, s16, s7
34188bee:	3104      	adds	r1, #4
34188bf0:	912f      	str	r1, [sp, #188]	@ 0xbc
34188bf2:	ee18 1910 	vmov.f16	r1, s16
34188bf6:	ee06 1b70 	vmov.16	d6[1], r1
34188bfa:	f643 57c5 	movw	r7, #15813	@ 0x3dc5
34188bfe:	fe37 6e62 	vmul.f16	q3, q3, r2
34188c02:	fe37 2e67 	vmul.f16	q1, q3, r7
34188c06:	ffb7 2742 	vcvt.s16.f16	q1, q1
34188c0a:	ffb7 8642 	vcvt.f16.s16	q4, q1
34188c0e:	ef38 6c50 	vfms.f16	q3, q4, q0
34188c12:	ed9d 1e90 	vldrh.u16	q0, [sp, #32]
34188c16:	ef2e 815e 	vmov	q4, q7
34188c1a:	f8bd 2040 	ldrh.w	r2, [sp, #64]	@ 0x40
34188c1e:	2302      	movs	r3, #2
34188c20:	fe37 5e42 	vfmas.f16	q2, q3, r2
34188c24:	f8bd 2030 	ldrh.w	r2, [sp, #48]	@ 0x30
34188c28:	f013 e801 	vctp.16	r3
34188c2c:	fe37 1e42 	vfmas.f16	q0, q3, r2
34188c30:	f8bd 2048 	ldrh.w	r2, [sp, #72]	@ 0x48
34188c34:	f64f 70f2 	movw	r0, #65522	@ 0xfff2
34188c38:	fe37 9e42 	vfmas.f16	q4, q3, r2
34188c3c:	f8bd 2054 	ldrh.w	r2, [sp, #84]	@ 0x54
34188c40:	eefd 3a10 	vmrs	r3, p0
34188c44:	fe37 de42 	vfmas.f16	q6, q3, r2
34188c48:	ff16 6d56 	vmul.f16	q3, q3, q3
34188c4c:	ef10 4c56 	vfma.f16	q2, q0, q3
34188c50:	ef1c 8c56 	vfma.f16	q4, q6, q3
34188c54:	ff16 6d56 	vmul.f16	q3, q3, q3
34188c58:	fe13 1fc0 	vcmp.s16	lt, q1, r0
34188c5c:	ef18 4c56 	vfma.f16	q2, q4, q3
34188c60:	ef9a 2752 	vqshl.s16	q1, q1, #10
34188c64:	f240 0900 	movw	r9, #0
34188c68:	ef14 6052 	vqadd.s16	q3, q2, q1
34188c6c:	ed9d 5e88 	vldrh.u16	q2, [sp, #16]
34188c70:	fe71 0f4d 	vpst
34188c74:	eea6 9b30 	vdupt.16	q3, r9
34188c78:	eeed 3a10 	vmsr	p0, r3
34188c7c:	fe71 0f4d 	vpst
34188c80:	ef14 ac56 	vfmat.f16	q5, q2, q3
34188c84:	3e02      	subs	r6, #2
34188c86:	2e00      	cmp	r6, #0
34188c88:	f000 80c5 	beq.w	34188e16 <arm_svm_rbf_predict_f16+0x70e>
34188c8c:	f240 0300 	movw	r3, #0
34188c90:	08e1      	lsrs	r1, r4, #3
34188c92:	eea2 3b30 	vdup.16	q1, r3
34188c96:	d014      	beq.n	34188cc2 <arm_svm_rbf_predict_f16+0x5ba>
34188c98:	4652      	mov	r2, sl
34188c9a:	4663      	mov	r3, ip
34188c9c:	f041 e001 	dls	lr, r1
34188ca0:	ecb2 7e88 	vldrh.u16	q3, [r2], #16
34188ca4:	ecb3 5e88 	vldrh.u16	q2, [r3], #16
34188ca8:	ef36 6d44 	vsub.f16	q3, q3, q2
34188cac:	ef16 2c56 	vfma.f16	q1, q3, q3
34188cb0:	f00f c00b 	le	lr, 34188ca0 <arm_svm_rbf_predict_f16+0x598>
34188cb4:	1e4b      	subs	r3, r1, #1
34188cb6:	011b      	lsls	r3, r3, #4
34188cb8:	f10a 0a10 	add.w	sl, sl, #16
34188cbc:	449a      	add	sl, r3
34188cbe:	3310      	adds	r3, #16
34188cc0:	449c      	add	ip, r3
34188cc2:	f014 0407 	ands.w	r4, r4, #7
34188cc6:	d00d      	beq.n	34188ce4 <arm_svm_rbf_predict_f16+0x5dc>
34188cc8:	f014 e801 	vctp.16	r4
34188ccc:	fe71 0f4d 	vpst
34188cd0:	ed9a 7e80 	vldrht.u16	q3, [sl, #0]
34188cd4:	fe71 0f4d 	vpst
34188cd8:	ed9c 5e80 	vldrht.u16	q2, [ip, #0]
34188cdc:	ef36 6d44 	vsub.f16	q3, q3, q2
34188ce0:	ef16 2c56 	vfma.f16	q1, q3, q3
34188ce4:	edd5 590c 	vldr.16	s11, [r5, #24]
34188ce8:	ffb4 00c2 	vrev32.16	q0, q1
34188cec:	eef1 5965 	vneg.f16	s11, s11
34188cf0:	4b5e      	ldr	r3, [pc, #376]	@ (34188e6c <arm_svm_rbf_predict_f16+0x764>)
34188cf2:	ef10 0d42 	vadd.f16	q0, q0, q1
34188cf6:	ee15 2990 	vmov.f16	r2, s11
34188cfa:	edd3 3902 	vldr.16	s7, [r3, #4]
34188cfe:	edd3 5904 	vldr.16	s11, [r3, #8]
34188d02:	edcd 3918 	vstr.16	s7, [sp, #48]	@ 0x30
34188d06:	edcd 5908 	vstr.16	s11, [sp, #16]
34188d0a:	edd3 3901 	vldr.16	s7, [r3, #2]
34188d0e:	edd3 5906 	vldr.16	s11, [r3, #12]
34188d12:	edcd 3924 	vstr.16	s7, [sp, #72]	@ 0x48
34188d16:	edcd 5910 	vstr.16	s11, [sp, #32]
34188d1a:	edd3 3903 	vldr.16	s7, [r3, #6]
34188d1e:	edd3 5905 	vldr.16	s11, [r3, #10]
34188d22:	ed93 8900 	vldr.16	s16, [r3]
34188d26:	edcd 5923 	vstr.16	s11, [sp, #70]	@ 0x46
34188d2a:	edcd 392a 	vstr.16	s7, [sp, #84]	@ 0x54
34188d2e:	edd3 5907 	vldr.16	s11, [r3, #14]
34188d32:	ffb8 2040 	vrev64.32	q1, q0
34188d36:	edcd 5925 	vstr.16	s11, [sp, #74]	@ 0x4a
34188d3a:	ef12 2d40 	vadd.f16	q1, q1, q0
34188d3e:	ed8d 8920 	vstr.16	s16, [sp, #64]	@ 0x40
34188d42:	9f2f      	ldr	r7, [sp, #188]	@ 0xbc
34188d44:	f8bd 1010 	ldrh.w	r1, [sp, #16]
34188d48:	ed97 1e80 	vldrh.u16	q0, [r7, #0]
34188d4c:	ee93 7b30 	vmov.u16	r7, d3[0]
34188d50:	ed8d 1e88 	vstrh.16	q0, [sp, #16]
34188d54:	ee03 7990 	vmov.f16	s7, r7
34188d58:	eef0 1a42 	vmov.f32	s3, s4
34188d5c:	ee71 19a3 	vadd.f16	s3, s3, s7
34188d60:	ee11 7990 	vmov.f16	r7, s3
34188d64:	ee06 7b30 	vmov.16	d6[0], r7
34188d68:	f643 54c5 	movw	r4, #15813	@ 0x3dc5
34188d6c:	fe37 6e62 	vmul.f16	q3, q3, r2
34188d70:	fe37 2e64 	vmul.f16	q1, q3, r4
34188d74:	f8bd 2020 	ldrh.w	r2, [sp, #32]
34188d78:	ffb7 2742 	vcvt.s16.f16	q1, q1
34188d7c:	eea8 2b30 	vdup.16	q4, r2
34188d80:	f643 168c 	movw	r6, #14732	@ 0x398c
34188d84:	ed8d 9e90 	vstrh.16	q4, [sp, #32]
34188d88:	eeae 6b30 	vdup.16	q7, r6
34188d8c:	ffb7 8642 	vcvt.f16.s16	q4, q1
34188d90:	eea4 1b30 	vdup.16	q2, r1
34188d94:	ef38 6c5e 	vfms.f16	q3, q4, q7
34188d98:	f8bd 2046 	ldrh.w	r2, [sp, #70]	@ 0x46
34188d9c:	ed9d 9e90 	vldrh.u16	q4, [sp, #32]
34188da0:	eea0 2b30 	vdup.16	q0, r2
34188da4:	f8bd 204a 	ldrh.w	r2, [sp, #74]	@ 0x4a
34188da8:	2301      	movs	r3, #1
34188daa:	eeac 2b30 	vdup.16	q6, r2
34188dae:	f8bd 2040 	ldrh.w	r2, [sp, #64]	@ 0x40
34188db2:	f013 e801 	vctp.16	r3
34188db6:	fe37 5e42 	vfmas.f16	q2, q3, r2
34188dba:	f8bd 2030 	ldrh.w	r2, [sp, #48]	@ 0x30
34188dbe:	f64f 70f2 	movw	r0, #65522	@ 0xfff2
34188dc2:	fe37 9e42 	vfmas.f16	q4, q3, r2
34188dc6:	f8bd 2048 	ldrh.w	r2, [sp, #72]	@ 0x48
34188dca:	eefd 3a10 	vmrs	r3, p0
34188dce:	fe37 1e42 	vfmas.f16	q0, q3, r2
34188dd2:	f8bd 2054 	ldrh.w	r2, [sp, #84]	@ 0x54
34188dd6:	fe13 1fc0 	vcmp.s16	lt, q1, r0
34188dda:	fe37 de42 	vfmas.f16	q6, q3, r2
34188dde:	ff16 6d56 	vmul.f16	q3, q3, q3
34188de2:	ef18 4c56 	vfma.f16	q2, q4, q3
34188de6:	ef1c 0c56 	vfma.f16	q0, q6, q3
34188dea:	ff16 6d56 	vmul.f16	q3, q3, q3
34188dee:	ef9a 2752 	vqshl.s16	q1, q1, #10
34188df2:	ef10 4c56 	vfma.f16	q2, q0, q3
34188df6:	f240 0100 	movw	r1, #0
34188dfa:	ef14 6052 	vqadd.s16	q3, q2, q1
34188dfe:	ed9d 5e88 	vldrh.u16	q2, [sp, #16]
34188e02:	fe71 0f4d 	vpst
34188e06:	eea6 1b30 	vdupt.16	q3, r1
34188e0a:	eeed 3a10 	vmsr	p0, r3
34188e0e:	fe71 0f4d 	vpst
34188e12:	ef14 ac56 	vfmat.f16	q5, q2, q3
34188e16:	ffb4 60ca 	vrev32.16	q3, q5
34188e1a:	ef16 6d4a 	vadd.f16	q3, q3, q5
34188e1e:	ffb8 4046 	vrev64.32	q2, q3
34188e22:	ef14 4d46 	vadd.f16	q2, q2, q3
34188e26:	ee95 2b30 	vmov.u16	r2, d5[0]
34188e2a:	ee07 2910 	vmov.f16	s14, r2
34188e2e:	ee74 7907 	vadd.f16	s15, s8, s14
34188e32:	ed9d 7961 	vldr.16	s14, [sp, #194]	@ 0xc2
34188e36:	ee77 7987 	vadd.f16	s15, s15, s14
34188e3a:	eef2 7a67 	vcvtb.f32.f16	s15, s15
34188e3e:	eef5 7ac0 	vcmpe.f32	s15, #0.0
34188e42:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34188e46:	bfcc      	ite	gt
34188e48:	2201      	movgt	r2, #1
34188e4a:	2200      	movle	r2, #0
34188e4c:	696b      	ldr	r3, [r5, #20]
34188e4e:	f853 3022 	ldr.w	r3, [r3, r2, lsl #2]
34188e52:	9a31      	ldr	r2, [sp, #196]	@ 0xc4
34188e54:	6013      	str	r3, [r2, #0]
34188e56:	b037      	add	sp, #220	@ 0xdc
34188e58:	ecbd 8b10 	vpop	{d8-d15}
34188e5c:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34188e60:	4676      	mov	r6, lr
34188e62:	e614      	b.n	34188a8e <arm_svm_rbf_predict_f16+0x386>
34188e64:	4652      	mov	r2, sl
34188e66:	4639      	mov	r1, r7
34188e68:	e63f      	b.n	34188aea <arm_svm_rbf_predict_f16+0x3e2>
34188e6a:	bf00      	nop
34188e6c:	3418c070 	.word	0x3418c070

34188e70 <arm_svm_rbf_predict_f32>:
34188e70:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34188e74:	ed2d 8b10 	vpush	{d8-d15}
34188e78:	f04f 0800 	mov.w	r8, #0
34188e7c:	f8d0 e000 	ldr.w	lr, [r0]
34188e80:	6904      	ldr	r4, [r0, #16]
34188e82:	68c5      	ldr	r5, [r0, #12]
34188e84:	b0b1      	sub	sp, #196	@ 0xc4
34188e86:	f1be 0f03 	cmp.w	lr, #3
34188e8a:	922b      	str	r2, [sp, #172]	@ 0xac
34188e8c:	468a      	mov	sl, r1
34188e8e:	eea2 8b10 	vdup.32	q1, r8
34188e92:	edd0 7a02 	vldr	s15, [r0, #8]
34188e96:	6842      	ldr	r2, [r0, #4]
34188e98:	9429      	str	r4, [sp, #164]	@ 0xa4
34188e9a:	952a      	str	r5, [sp, #168]	@ 0xa8
34188e9c:	f240 835b 	bls.w	34189556 <arm_svm_rbf_predict_f32+0x6e6>
34188ea0:	ed90 7a06 	vldr	s14, [r0, #24]
34188ea4:	eeb1 7a47 	vneg.f32	s14, s14
34188ea8:	4bb8      	ldr	r3, [pc, #736]	@ (3418918c <arm_svm_rbf_predict_f32+0x31c>)
34188eaa:	ed8d 7a13 	vstr	s14, [sp, #76]	@ 0x4c
34188eae:	ed93 7a04 	vldr	s14, [r3, #16]
34188eb2:	ed8d 7a14 	vstr	s14, [sp, #80]	@ 0x50
34188eb6:	ed93 7a06 	vldr	s14, [r3, #24]
34188eba:	ed8d 7a18 	vstr	s14, [sp, #96]	@ 0x60
34188ebe:	ed93 7a05 	vldr	s14, [r3, #20]
34188ec2:	ed8d 7a1c 	vstr	s14, [sp, #112]	@ 0x70
34188ec6:	ed93 7a07 	vldr	s14, [r3, #28]
34188eca:	ed8d 7a20 	vstr	s14, [sp, #128]	@ 0x80
34188ece:	ed93 7a00 	vldr	s14, [r3]
34188ed2:	ed8d 7a0d 	vstr	s14, [sp, #52]	@ 0x34
34188ed6:	ed93 7a02 	vldr	s14, [r3, #8]
34188eda:	ed8d 7a0e 	vstr	s14, [sp, #56]	@ 0x38
34188ede:	ed93 7a01 	vldr	s14, [r3, #4]
34188ee2:	49ab      	ldr	r1, [pc, #684]	@ (34189190 <arm_svm_rbf_predict_f32+0x320>)
34188ee4:	0897      	lsrs	r7, r2, #2
34188ee6:	eea4 1b10 	vdup.32	q2, r1
34188eea:	f002 0103 	and.w	r1, r2, #3
34188eee:	f021 e801 	vctp.32	r1
34188ef2:	9104      	str	r1, [sp, #16]
34188ef4:	eb02 0147 	add.w	r1, r2, r7, lsl #1
34188ef8:	eb01 0c47 	add.w	ip, r1, r7, lsl #1
34188efc:	00c9      	lsls	r1, r1, #3
34188efe:	9126      	str	r1, [sp, #152]	@ 0x98
34188f00:	ea4f 018c 	mov.w	r1, ip, lsl #2
34188f04:	9125      	str	r1, [sp, #148]	@ 0x94
34188f06:	0091      	lsls	r1, r2, #2
34188f08:	ed8d 7a0f 	vstr	s14, [sp, #60]	@ 0x3c
34188f0c:	942c      	str	r4, [sp, #176]	@ 0xb0
34188f0e:	ed93 7a03 	vldr	s14, [r3, #12]
34188f12:	013c      	lsls	r4, r7, #4
34188f14:	eb02 0342 	add.w	r3, r2, r2, lsl #1
34188f18:	9100      	str	r1, [sp, #0]
34188f1a:	00d1      	lsls	r1, r2, #3
34188f1c:	9111      	str	r1, [sp, #68]	@ 0x44
34188f1e:	0099      	lsls	r1, r3, #2
34188f20:	eb04 0383 	add.w	r3, r4, r3, lsl #2
34188f24:	9324      	str	r3, [sp, #144]	@ 0x90
34188f26:	eb0a 1307 	add.w	r3, sl, r7, lsl #4
34188f2a:	9328      	str	r3, [sp, #160]	@ 0xa0
34188f2c:	9b14      	ldr	r3, [sp, #80]	@ 0x50
34188f2e:	ed8d 5f08 	vstrw.32	q2, [sp, #32]
34188f32:	eea4 3b10 	vdup.32	q2, r3
34188f36:	9b18      	ldr	r3, [sp, #96]	@ 0x60
34188f38:	ed8d 5f14 	vstrw.32	q2, [sp, #80]
34188f3c:	eea4 3b10 	vdup.32	q2, r3
34188f40:	9427      	str	r4, [sp, #156]	@ 0x9c
34188f42:	ed8d 7a10 	vstr	s14, [sp, #64]	@ 0x40
34188f46:	9112      	str	r1, [sp, #72]	@ 0x48
34188f48:	ed8d 5f18 	vstrw.32	q2, [sp, #96]
34188f4c:	9b1c      	ldr	r3, [sp, #112]	@ 0x70
34188f4e:	46a9      	mov	r9, r5
34188f50:	eea4 3b10 	vdup.32	q2, r3
34188f54:	9b20      	ldr	r3, [sp, #128]	@ 0x80
34188f56:	ed8d 5f1c 	vstrw.32	q2, [sp, #112]
34188f5a:	eea4 3b10 	vdup.32	q2, r3
34188f5e:	ef22 a152 	vmov	q5, q1
34188f62:	4675      	mov	r5, lr
34188f64:	eefd 6a10 	vmrs	r6, p0
34188f68:	ed8d 5f20 	vstrw.32	q2, [sp, #128]
34188f6c:	edcd 7a2f 	vstr	s15, [sp, #188]	@ 0xbc
34188f70:	e9cd e22d 	strd	lr, r2, [sp, #180]	@ 0xb4
34188f74:	9c2c      	ldr	r4, [sp, #176]	@ 0xb0
34188f76:	ea4f 1b02 	mov.w	fp, r2, lsl #4
34188f7a:	902c      	str	r0, [sp, #176]	@ 0xb0
34188f7c:	9b00      	ldr	r3, [sp, #0]
34188f7e:	46d4      	mov	ip, sl
34188f80:	1919      	adds	r1, r3, r4
34188f82:	9b11      	ldr	r3, [sp, #68]	@ 0x44
34188f84:	18e2      	adds	r2, r4, r3
34188f86:	9b12      	ldr	r3, [sp, #72]	@ 0x48
34188f88:	18e3      	adds	r3, r4, r3
34188f8a:	2f00      	cmp	r7, #0
34188f8c:	f000 80f5 	beq.w	3418917a <arm_svm_rbf_predict_f32+0x30a>
34188f90:	4620      	mov	r0, r4
34188f92:	f047 e001 	dls	lr, r7
34188f96:	ef22 0152 	vmov	q0, q1
34188f9a:	ef22 8152 	vmov	q4, q1
34188f9e:	ef22 c152 	vmov	q6, q1
34188fa2:	ecbc 7f04 	vldrw.u32	q3, [ip], #16
34188fa6:	ecb0 5f04 	vldrw.u32	q2, [r0], #16
34188faa:	ef26 4d44 	vsub.f32	q2, q3, q2
34188fae:	ef04 2c54 	vfma.f32	q1, q2, q2
34188fb2:	ecb1 5f04 	vldrw.u32	q2, [r1], #16
34188fb6:	ef26 4d44 	vsub.f32	q2, q3, q2
34188fba:	ef04 cc54 	vfma.f32	q6, q2, q2
34188fbe:	ecb2 5f04 	vldrw.u32	q2, [r2], #16
34188fc2:	ef26 4d44 	vsub.f32	q2, q3, q2
34188fc6:	ef04 8c54 	vfma.f32	q4, q2, q2
34188fca:	ecb3 5f04 	vldrw.u32	q2, [r3], #16
34188fce:	ef26 6d44 	vsub.f32	q3, q3, q2
34188fd2:	ef06 0c56 	vfma.f32	q0, q3, q3
34188fd6:	f00f c01d 	le	lr, 34188fa2 <arm_svm_rbf_predict_f32+0x132>
34188fda:	9b24      	ldr	r3, [sp, #144]	@ 0x90
34188fdc:	9a26      	ldr	r2, [sp, #152]	@ 0x98
34188fde:	9925      	ldr	r1, [sp, #148]	@ 0x94
34188fe0:	9827      	ldr	r0, [sp, #156]	@ 0x9c
34188fe2:	f8dd c0a0 	ldr.w	ip, [sp, #160]	@ 0xa0
34188fe6:	18e3      	adds	r3, r4, r3
34188fe8:	18a2      	adds	r2, r4, r2
34188fea:	1861      	adds	r1, r4, r1
34188fec:	eb04 0e00 	add.w	lr, r4, r0
34188ff0:	9804      	ldr	r0, [sp, #16]
34188ff2:	b328      	cbz	r0, 34189040 <arm_svm_rbf_predict_f32+0x1d0>
34188ff4:	eeed 6a10 	vmsr	p0, r6
34188ff8:	fe71 0f4d 	vpst
34188ffc:	ed9c 7f00 	vldrwt.u32	q3, [ip, #0]
34189000:	fe71 0f4d 	vpst
34189004:	ed9e 5f00 	vldrwt.u32	q2, [lr, #0]
34189008:	ef26 4d44 	vsub.f32	q2, q3, q2
3418900c:	ef04 2c54 	vfma.f32	q1, q2, q2
34189010:	fe71 0f4d 	vpst
34189014:	ed91 5f00 	vldrwt.u32	q2, [r1, #0]
34189018:	ef26 4d44 	vsub.f32	q2, q3, q2
3418901c:	ef04 cc54 	vfma.f32	q6, q2, q2
34189020:	fe71 0f4d 	vpst
34189024:	ed92 5f00 	vldrwt.u32	q2, [r2, #0]
34189028:	ef26 4d44 	vsub.f32	q2, q3, q2
3418902c:	ef04 8c54 	vfma.f32	q4, q2, q2
34189030:	fe71 0f4d 	vpst
34189034:	ed93 5f00 	vldrwt.u32	q2, [r3, #0]
34189038:	ef26 6d44 	vsub.f32	q3, q3, q2
3418903c:	ef06 0c56 	vfma.f32	q0, q3, q3
34189040:	ee32 3b10 	vmov.32	r3, d2[1]
34189044:	ee05 3a90 	vmov	s11, r3
34189048:	ee13 3b10 	vmov.32	r3, d3[0]
3418904c:	ee33 2b10 	vmov.32	r2, d3[1]
34189050:	ee05 3a10 	vmov	s10, r3
34189054:	ee72 5a25 	vadd.f32	s11, s4, s11
34189058:	ee75 5a85 	vadd.f32	s11, s11, s10
3418905c:	ee05 2a10 	vmov	s10, r2
34189060:	ee75 5a85 	vadd.f32	s11, s11, s10
34189064:	ee15 3a90 	vmov	r3, s11
34189068:	ee06 3b10 	vmov.32	d6[0], r3
3418906c:	ee3c 3b10 	vmov.32	r3, d12[1]
34189070:	ee1d 2b10 	vmov.32	r2, d13[0]
34189074:	ee05 3a90 	vmov	s11, r3
34189078:	ee05 2a10 	vmov	s10, r2
3418907c:	ee3d 3b10 	vmov.32	r3, d13[1]
34189080:	ee7c 5a25 	vadd.f32	s11, s24, s11
34189084:	ee75 5a85 	vadd.f32	s11, s11, s10
34189088:	ee05 3a10 	vmov	s10, r3
3418908c:	ee75 5a85 	vadd.f32	s11, s11, s10
34189090:	ee15 3a90 	vmov	r3, s11
34189094:	ee26 3b10 	vmov.32	d6[1], r3
34189098:	ee38 3b10 	vmov.32	r3, d8[1]
3418909c:	ee05 3a90 	vmov	s11, r3
341890a0:	ee19 3b10 	vmov.32	r3, d9[0]
341890a4:	ee39 2b10 	vmov.32	r2, d9[1]
341890a8:	ee05 3a10 	vmov	s10, r3
341890ac:	ee78 5a25 	vadd.f32	s11, s16, s11
341890b0:	ee75 5a85 	vadd.f32	s11, s11, s10
341890b4:	ee05 2a10 	vmov	s10, r2
341890b8:	ee75 5a85 	vadd.f32	s11, s11, s10
341890bc:	ee15 3a90 	vmov	r3, s11
341890c0:	ee07 3b10 	vmov.32	d7[0], r3
341890c4:	ee30 3b10 	vmov.32	r3, d0[1]
341890c8:	ef26 4156 	vmov	q2, q3
341890cc:	ee07 3a90 	vmov	s15, r3
341890d0:	ee11 3b10 	vmov.32	r3, d1[0]
341890d4:	ee70 7a27 	vadd.f32	s15, s0, s15
341890d8:	ee07 3a10 	vmov	s14, r3
341890dc:	ee31 2b10 	vmov.32	r2, d1[1]
341890e0:	ee77 7a87 	vadd.f32	s15, s15, s14
341890e4:	ee07 2a10 	vmov	s14, r2
341890e8:	ee77 7a87 	vadd.f32	s15, s15, s14
341890ec:	ee17 3a90 	vmov	r3, s15
341890f0:	ee25 3b10 	vmov.32	d5[1], r3
341890f4:	9b13      	ldr	r3, [sp, #76]	@ 0x4c
341890f6:	ed9d 1f08 	vldrw.u32	q0, [sp, #32]
341890fa:	ee35 6e63 	vmul.f32	q3, q2, r3
341890fe:	4b25      	ldr	r3, [pc, #148]	@ (34189194 <arm_svm_rbf_predict_f32+0x324>)
34189100:	ed9d 9f18 	vldrw.u32	q4, [sp, #96]
34189104:	ee37 2e63 	vmul.f32	q1, q3, r3
34189108:	ffbb 2742 	vcvt.s32.f32	q1, q1
3418910c:	ffbb 4642 	vcvt.f32.s32	q2, q1
34189110:	f06f 037d 	mvn.w	r3, #125	@ 0x7d
34189114:	ef24 6c50 	vfms.f32	q3, q2, q0
34189118:	ed9d 5f14 	vldrw.u32	q2, [sp, #80]
3418911c:	fe23 1fc3 	vcmp.s32	lt, q1, r3
34189120:	9b0d      	ldr	r3, [sp, #52]	@ 0x34
34189122:	ff06 0d56 	vmul.f32	q0, q3, q3
34189126:	ee37 5e43 	vfmas.f32	q2, q3, r3
3418912a:	9b0e      	ldr	r3, [sp, #56]	@ 0x38
3418912c:	ed9d ff20 	vldrw.u32	q7, [sp, #128]
34189130:	ee37 9e43 	vfmas.f32	q4, q3, r3
34189134:	ef08 4c50 	vfma.f32	q2, q4, q0
34189138:	ed9d 9f1c 	vldrw.u32	q4, [sp, #112]
3418913c:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418913e:	efb7 2752 	vqshl.s32	q1, q1, #23
34189142:	ee37 9e43 	vfmas.f32	q4, q3, r3
34189146:	9b10      	ldr	r3, [sp, #64]	@ 0x40
34189148:	ecb9 df04 	vldrw.u32	q6, [r9], #16
3418914c:	ee37 fe43 	vfmas.f32	q7, q3, r3
34189150:	ef0e 8c50 	vfma.f32	q4, q7, q0
34189154:	ff00 0d50 	vmul.f32	q0, q0, q0
34189158:	ef08 4c50 	vfma.f32	q2, q4, q0
3418915c:	ef24 4052 	vqadd.s32	q2, q2, q1
34189160:	fe71 0f4d 	vpst
34189164:	eea4 8b10 	vdupt.32	q2, r8
34189168:	3d04      	subs	r5, #4
3418916a:	2d03      	cmp	r5, #3
3418916c:	ef0c ac54 	vfma.f32	q5, q6, q2
34189170:	445c      	add	r4, fp
34189172:	d911      	bls.n	34189198 <arm_svm_rbf_predict_f32+0x328>
34189174:	eea2 8b10 	vdup.32	q1, r8
34189178:	e700      	b.n	34188f7c <arm_svm_rbf_predict_f32+0x10c>
3418917a:	46a6      	mov	lr, r4
3418917c:	ef22 0152 	vmov	q0, q1
34189180:	ef22 8152 	vmov	q4, q1
34189184:	ef22 c152 	vmov	q6, q1
34189188:	e732      	b.n	34188ff0 <arm_svm_rbf_predict_f32+0x180>
3418918a:	bf00      	nop
3418918c:	3418c050 	.word	0x3418c050
34189190:	3f317218 	.word	0x3f317218
34189194:	3fb8aa3b 	.word	0x3fb8aa3b
34189198:	eddd 7a2f 	vldr	s15, [sp, #188]	@ 0xbc
3418919c:	e9dd e22d 	ldrd	lr, r2, [sp, #180]	@ 0xb4
341891a0:	9c29      	ldr	r4, [sp, #164]	@ 0xa4
341891a2:	f1ae 0304 	sub.w	r3, lr, #4
341891a6:	089b      	lsrs	r3, r3, #2
341891a8:	445c      	add	r4, fp
341891aa:	fb03 440b 	mla	r4, r3, fp, r4
341891ae:	992a      	ldr	r1, [sp, #168]	@ 0xa8
341891b0:	982c      	ldr	r0, [sp, #176]	@ 0xb0
341891b2:	3110      	adds	r1, #16
341891b4:	eb01 1303 	add.w	r3, r1, r3, lsl #4
341891b8:	932a      	str	r3, [sp, #168]	@ 0xa8
341891ba:	9429      	str	r4, [sp, #164]	@ 0xa4
341891bc:	f00e 0303 	and.w	r3, lr, #3
341891c0:	2b01      	cmp	r3, #1
341891c2:	f240 80ec 	bls.w	3418939e <arm_svm_rbf_predict_f32+0x52e>
341891c6:	2100      	movs	r1, #0
341891c8:	eea2 1b10 	vdup.32	q1, r1
341891cc:	9929      	ldr	r1, [sp, #164]	@ 0xa4
341891ce:	0896      	lsrs	r6, r2, #2
341891d0:	ef22 0152 	vmov	q0, q1
341891d4:	ea4f 0c82 	mov.w	ip, r2, lsl #2
341891d8:	eb01 0782 	add.w	r7, r1, r2, lsl #2
341891dc:	f000 81bf 	beq.w	3418955e <arm_svm_rbf_predict_f32+0x6ee>
341891e0:	4655      	mov	r5, sl
341891e2:	463c      	mov	r4, r7
341891e4:	f046 e001 	dls	lr, r6
341891e8:	eeb0 8a67 	vmov.f32	s16, s15
341891ec:	ecb5 7f04 	vldrw.u32	q3, [r5], #16
341891f0:	ecb1 5f04 	vldrw.u32	q2, [r1], #16
341891f4:	ecb4 df04 	vldrw.u32	q6, [r4], #16
341891f8:	ef26 4d44 	vsub.f32	q2, q3, q2
341891fc:	ef26 6d4c 	vsub.f32	q3, q3, q6
34189200:	ef04 2c54 	vfma.f32	q1, q2, q2
34189204:	ef06 0c56 	vfma.f32	q0, q3, q3
34189208:	f00f c011 	le	lr, 341891ec <arm_svm_rbf_predict_f32+0x37c>
3418920c:	eef0 7a48 	vmov.f32	s15, s16
34189210:	1e71      	subs	r1, r6, #1
34189212:	9d29      	ldr	r5, [sp, #164]	@ 0xa4
34189214:	0109      	lsls	r1, r1, #4
34189216:	f101 0410 	add.w	r4, r1, #16
3418921a:	4425      	add	r5, r4
3418921c:	9529      	str	r5, [sp, #164]	@ 0xa4
3418921e:	193d      	adds	r5, r7, r4
34189220:	f10a 0410 	add.w	r4, sl, #16
34189224:	440c      	add	r4, r1
34189226:	f012 0103 	ands.w	r1, r2, #3
3418922a:	d016      	beq.n	3418925a <arm_svm_rbf_predict_f32+0x3ea>
3418922c:	f021 e801 	vctp.32	r1
34189230:	9929      	ldr	r1, [sp, #164]	@ 0xa4
34189232:	fe71 0f4d 	vpst
34189236:	ed94 5f00 	vldrwt.u32	q2, [r4, #0]
3418923a:	fe71 0f4d 	vpst
3418923e:	ed91 9f00 	vldrwt.u32	q4, [r1, #0]
34189242:	ef24 8d48 	vsub.f32	q4, q2, q4
34189246:	ef08 2c58 	vfma.f32	q1, q4, q4
3418924a:	fe71 0f4d 	vpst
3418924e:	ed95 9f00 	vldrwt.u32	q4, [r5, #0]
34189252:	ef24 4d48 	vsub.f32	q2, q2, q4
34189256:	ef04 0c54 	vfma.f32	q0, q2, q2
3418925a:	eb07 010c 	add.w	r1, r7, ip
3418925e:	9129      	str	r1, [sp, #164]	@ 0xa4
34189260:	ee33 1b10 	vmov.32	r1, d3[1]
34189264:	ee32 9b10 	vmov.32	r9, d2[1]
34189268:	ee13 8b10 	vmov.32	r8, d3[0]
3418926c:	ee03 1a10 	vmov	s6, r1
34189270:	ee31 1b10 	vmov.32	r1, d1[1]
34189274:	ee03 1a90 	vmov	s7, r1
34189278:	49ba      	ldr	r1, [pc, #744]	@ (34189564 <arm_svm_rbf_predict_f32+0x6f4>)
3418927a:	ed90 6a06 	vldr	s12, [r0, #24]
3418927e:	edd1 2a04 	vldr	s5, [r1, #16]
34189282:	ee30 4b10 	vmov.32	r4, d0[1]
34189286:	edcd 2a04 	vstr	s5, [sp, #16]
3418928a:	eeb1 6a46 	vneg.f32	s12, s12
3418928e:	ee02 9a90 	vmov	s5, r9
34189292:	ee11 5b10 	vmov.32	r5, d1[0]
34189296:	ee72 6a22 	vadd.f32	s13, s4, s5
3418929a:	ee16 9a10 	vmov	r9, s12
3418929e:	ee02 4a90 	vmov	s5, r4
341892a2:	ee06 8a10 	vmov	s12, r8
341892a6:	ee30 7a22 	vadd.f32	s14, s0, s5
341892aa:	ee76 6a86 	vadd.f32	s13, s13, s12
341892ae:	ee06 5a10 	vmov	s12, r5
341892b2:	ee37 7a06 	vadd.f32	s14, s14, s12
341892b6:	ed91 6a02 	vldr	s12, [r1, #8]
341892ba:	ed8d 6a0d 	vstr	s12, [sp, #52]	@ 0x34
341892be:	ed91 6a01 	vldr	s12, [r1, #4]
341892c2:	698c      	ldr	r4, [r1, #24]
341892c4:	ee76 6a83 	vadd.f32	s13, s13, s6
341892c8:	eea8 4b10 	vdup.32	q4, r4
341892cc:	9c2a      	ldr	r4, [sp, #168]	@ 0xa8
341892ce:	f8d1 8014 	ldr.w	r8, [r1, #20]
341892d2:	f8d1 c01c 	ldr.w	ip, [r1, #28]
341892d6:	f8d1 b000 	ldr.w	fp, [r1]
341892da:	68cd      	ldr	r5, [r1, #12]
341892dc:	ed8d 6a0e 	vstr	s12, [sp, #56]	@ 0x38
341892e0:	4621      	mov	r1, r4
341892e2:	3408      	adds	r4, #8
341892e4:	ed91 1f00 	vldrw.u32	q0, [r1, #0]
341892e8:	ee37 7a23 	vadd.f32	s14, s14, s7
341892ec:	942a      	str	r4, [sp, #168]	@ 0xa8
341892ee:	ee16 4a90 	vmov	r4, s13
341892f2:	ee04 4b10 	vmov.32	d4[0], r4
341892f6:	ee17 4a10 	vmov	r4, s14
341892fa:	ee24 4b10 	vmov.32	d4[1], r4
341892fe:	ed8d 1f00 	vstrw.32	q0, [sp, #0]
34189302:	ee35 4e69 	vmul.f32	q2, q2, r9
34189306:	eea0 8b10 	vdup.32	q0, r8
3418930a:	4f97      	ldr	r7, [pc, #604]	@ (34189568 <arm_svm_rbf_predict_f32+0x6f8>)
3418930c:	9c04      	ldr	r4, [sp, #16]
3418930e:	ed8d 1f04 	vstrw.32	q0, [sp, #16]
34189312:	ee35 0e67 	vmul.f32	q0, q2, r7
34189316:	eeae cb10 	vdup.32	q7, ip
3418931a:	ffbb 0740 	vcvt.s32.f32	q0, q0
3418931e:	f8df e24c 	ldr.w	lr, [pc, #588]	@ 3418956c <arm_svm_rbf_predict_f32+0x6fc>
34189322:	ed8d ff08 	vstrw.32	q7, [sp, #32]
34189326:	eeac eb10 	vdup.32	q6, lr
3418932a:	ffbb e640 	vcvt.f32.s32	q7, q0
3418932e:	ef2e 4c5c 	vfms.f32	q2, q7, q6
34189332:	eea2 4b10 	vdup.32	q1, r4
34189336:	9c0d      	ldr	r4, [sp, #52]	@ 0x34
34189338:	ed9d df04 	vldrw.u32	q6, [sp, #16]
3418933c:	ee35 9e44 	vfmas.f32	q4, q2, r4
34189340:	ed9d ff08 	vldrw.u32	q7, [sp, #32]
34189344:	ee16 4a10 	vmov	r4, s12
34189348:	2102      	movs	r1, #2
3418934a:	ee35 de44 	vfmas.f32	q6, q2, r4
3418934e:	ee35 3e4b 	vfmas.f32	q1, q2, fp
34189352:	ee35 fe45 	vfmas.f32	q7, q2, r5
34189356:	ff04 4d54 	vmul.f32	q2, q2, q2
3418935a:	f021 e801 	vctp.32	r1
3418935e:	ef08 2c54 	vfma.f32	q1, q4, q2
34189362:	ef0e cc54 	vfma.f32	q6, q7, q2
34189366:	f06f 067d 	mvn.w	r6, #125	@ 0x7d
3418936a:	ff04 4d54 	vmul.f32	q2, q2, q2
3418936e:	eefd 1a10 	vmrs	r1, p0
34189372:	ef0c 2c54 	vfma.f32	q1, q6, q2
34189376:	fe21 1fc6 	vcmp.s32	lt, q0, r6
3418937a:	efb7 0750 	vqshl.s32	q0, q0, #23
3418937e:	2400      	movs	r4, #0
34189380:	ef22 4050 	vqadd.s32	q2, q1, q0
34189384:	ed9d 3f00 	vldrw.u32	q1, [sp, #0]
34189388:	fe71 0f4d 	vpst
3418938c:	eea4 4b10 	vdupt.32	q2, r4
34189390:	eeed 1a10 	vmsr	p0, r1
34189394:	fe71 0f4d 	vpst
34189398:	ef02 ac54 	vfmat.f32	q5, q1, q2
3418939c:	3b02      	subs	r3, #2
3418939e:	2b00      	cmp	r3, #0
341893a0:	f000 80b4 	beq.w	3418950c <arm_svm_rbf_predict_f32+0x69c>
341893a4:	2300      	movs	r3, #0
341893a6:	0894      	lsrs	r4, r2, #2
341893a8:	eea4 3b10 	vdup.32	q2, r3
341893ac:	d01a      	beq.n	341893e4 <arm_svm_rbf_predict_f32+0x574>
341893ae:	4651      	mov	r1, sl
341893b0:	f044 e001 	dls	lr, r4
341893b4:	eef0 1a67 	vmov.f32	s3, s15
341893b8:	9b29      	ldr	r3, [sp, #164]	@ 0xa4
341893ba:	ecb1 7f04 	vldrw.u32	q3, [r1], #16
341893be:	ecb3 3f04 	vldrw.u32	q1, [r3], #16
341893c2:	ef26 6d42 	vsub.f32	q3, q3, q1
341893c6:	ef06 4c56 	vfma.f32	q2, q3, q3
341893ca:	f00f c00b 	le	lr, 341893ba <arm_svm_rbf_predict_f32+0x54a>
341893ce:	eef0 7a61 	vmov.f32	s15, s3
341893d2:	1e63      	subs	r3, r4, #1
341893d4:	9929      	ldr	r1, [sp, #164]	@ 0xa4
341893d6:	011b      	lsls	r3, r3, #4
341893d8:	f10a 0a10 	add.w	sl, sl, #16
341893dc:	449a      	add	sl, r3
341893de:	3310      	adds	r3, #16
341893e0:	4419      	add	r1, r3
341893e2:	9129      	str	r1, [sp, #164]	@ 0xa4
341893e4:	f012 0203 	ands.w	r2, r2, #3
341893e8:	d00e      	beq.n	34189408 <arm_svm_rbf_predict_f32+0x598>
341893ea:	f022 e801 	vctp.32	r2
341893ee:	9b29      	ldr	r3, [sp, #164]	@ 0xa4
341893f0:	fe71 0f4d 	vpst
341893f4:	ed9a 3f00 	vldrwt.u32	q1, [sl, #0]
341893f8:	fe71 0f4d 	vpst
341893fc:	ed93 1f00 	vldrwt.u32	q0, [r3, #0]
34189400:	ef22 2d40 	vsub.f32	q1, q1, q0
34189404:	ef02 4c52 	vfma.f32	q2, q1, q1
34189408:	ee34 2b10 	vmov.32	r2, d4[1]
3418940c:	ee15 3b10 	vmov.32	r3, d5[0]
34189410:	eeb0 7a44 	vmov.f32	s14, s8
34189414:	ee03 2a10 	vmov	s6, r2
34189418:	ee03 3a90 	vmov	s7, r3
3418941c:	ee37 7a03 	vadd.f32	s14, s14, s6
34189420:	ee35 3b10 	vmov.32	r3, d5[1]
34189424:	ee06 3a10 	vmov	s12, r3
34189428:	ee37 7a23 	vadd.f32	s14, s14, s7
3418942c:	edd0 6a06 	vldr	s13, [r0, #24]
34189430:	ee37 7a06 	vadd.f32	s14, s14, s12
34189434:	eef1 6a66 	vneg.f32	s13, s13
34189438:	ee17 2a10 	vmov	r2, s14
3418943c:	992a      	ldr	r1, [sp, #168]	@ 0xa8
3418943e:	ee04 2b10 	vmov.32	d4[0], r2
34189442:	ed91 1f00 	vldrw.u32	q0, [r1, #0]
34189446:	ee16 1a90 	vmov	r1, s13
3418944a:	ee35 4e61 	vmul.f32	q2, q2, r1
3418944e:	4b45      	ldr	r3, [pc, #276]	@ (34189564 <arm_svm_rbf_predict_f32+0x6f4>)
34189450:	f8df 9114 	ldr.w	r9, [pc, #276]	@ 34189568 <arm_svm_rbf_predict_f32+0x6f8>
34189454:	695f      	ldr	r7, [r3, #20]
34189456:	ed8d 1f00 	vstrw.32	q0, [sp, #0]
3418945a:	eeae 7b10 	vdup.32	q7, r7
3418945e:	ee35 0e69 	vmul.f32	q0, q2, r9
34189462:	69de      	ldr	r6, [r3, #28]
34189464:	f8df 8104 	ldr.w	r8, [pc, #260]	@ 3418956c <arm_svm_rbf_predict_f32+0x6fc>
34189468:	ffbb 0740 	vcvt.s32.f32	q0, q0
3418946c:	eea8 8b10 	vdup.32	q4, r8
34189470:	ed8d ff04 	vstrw.32	q7, [sp, #16]
34189474:	eeae 6b10 	vdup.32	q7, r6
34189478:	edd3 6a03 	vldr	s13, [r3, #12]
3418947c:	ef28 c158 	vmov	q6, q4
34189480:	ed8d ff08 	vstrw.32	q7, [sp, #32]
34189484:	ffbb e640 	vcvt.f32.s32	q7, q0
34189488:	f8d3 e010 	ldr.w	lr, [r3, #16]
3418948c:	f8d3 c018 	ldr.w	ip, [r3, #24]
34189490:	ef2e 4c5c 	vfms.f32	q2, q7, q6
34189494:	ee16 2a90 	vmov	r2, s13
34189498:	eea2 eb10 	vdup.32	q1, lr
3418949c:	eea8 cb10 	vdup.32	q4, ip
341894a0:	ed9d df04 	vldrw.u32	q6, [sp, #16]
341894a4:	ed9d ff08 	vldrw.u32	q7, [sp, #32]
341894a8:	681d      	ldr	r5, [r3, #0]
341894aa:	689c      	ldr	r4, [r3, #8]
341894ac:	f8d3 b004 	ldr.w	fp, [r3, #4]
341894b0:	ee35 fe42 	vfmas.f32	q7, q2, r2
341894b4:	2301      	movs	r3, #1
341894b6:	ee35 3e45 	vfmas.f32	q1, q2, r5
341894ba:	ee35 9e44 	vfmas.f32	q4, q2, r4
341894be:	ee35 de4b 	vfmas.f32	q6, q2, fp
341894c2:	ff04 4d54 	vmul.f32	q2, q2, q2
341894c6:	f023 e801 	vctp.32	r3
341894ca:	ef08 2c54 	vfma.f32	q1, q4, q2
341894ce:	ef0e cc54 	vfma.f32	q6, q7, q2
341894d2:	f06f 0a7d 	mvn.w	sl, #125	@ 0x7d
341894d6:	ff04 4d54 	vmul.f32	q2, q2, q2
341894da:	eefd 3a10 	vmrs	r3, p0
341894de:	ef0c 2c54 	vfma.f32	q1, q6, q2
341894e2:	fe21 1fca 	vcmp.s32	lt, q0, sl
341894e6:	efb7 0750 	vqshl.s32	q0, q0, #23
341894ea:	2200      	movs	r2, #0
341894ec:	ef22 4050 	vqadd.s32	q2, q1, q0
341894f0:	ed9d 3f00 	vldrw.u32	q1, [sp, #0]
341894f4:	fe71 0f4d 	vpst
341894f8:	eea4 2b10 	vdupt.32	q2, r2
341894fc:	eeed 3a10 	vmsr	p0, r3
34189500:	edcd 6a0d 	vstr	s13, [sp, #52]	@ 0x34
34189504:	fe71 0f4d 	vpst
34189508:	ef02 ac54 	vfmat.f32	q5, q1, q2
3418950c:	ee3a 4b10 	vmov.32	r4, d10[1]
34189510:	ee06 4a90 	vmov	s13, r4
34189514:	ee1b 1b10 	vmov.32	r1, d11[0]
34189518:	ee3a 7a26 	vadd.f32	s14, s20, s13
3418951c:	ee3b 3b10 	vmov.32	r3, d11[1]
34189520:	ee77 7a27 	vadd.f32	s15, s14, s15
34189524:	ee07 1a10 	vmov	s14, r1
34189528:	ee77 7a87 	vadd.f32	s15, s15, s14
3418952c:	ee07 3a10 	vmov	s14, r3
34189530:	ee77 7a27 	vadd.f32	s15, s14, s15
34189534:	eef5 7ac0 	vcmpe.f32	s15, #0.0
34189538:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418953c:	bfcc      	ite	gt
3418953e:	2301      	movgt	r3, #1
34189540:	2300      	movle	r3, #0
34189542:	6942      	ldr	r2, [r0, #20]
34189544:	f852 3023 	ldr.w	r3, [r2, r3, lsl #2]
34189548:	9a2b      	ldr	r2, [sp, #172]	@ 0xac
3418954a:	6013      	str	r3, [r2, #0]
3418954c:	b031      	add	sp, #196	@ 0xc4
3418954e:	ecbd 8b10 	vpop	{d8-d15}
34189552:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
34189556:	ef22 a152 	vmov	q5, q1
3418955a:	4673      	mov	r3, lr
3418955c:	e630      	b.n	341891c0 <arm_svm_rbf_predict_f32+0x350>
3418955e:	4654      	mov	r4, sl
34189560:	463d      	mov	r5, r7
34189562:	e660      	b.n	34189226 <arm_svm_rbf_predict_f32+0x3b6>
34189564:	3418c050 	.word	0x3418c050
34189568:	3fb8aa3b 	.word	0x3fb8aa3b
3418956c:	3f317218 	.word	0x3f317218

34189570 <__cvt>:
34189570:	b5f0      	push	{r4, r5, r6, r7, lr}
34189572:	ed2d 8b02 	vpush	{d8}
34189576:	eeb0 8b40 	vmov.f64	d8, d0
3418957a:	b085      	sub	sp, #20
3418957c:	4617      	mov	r7, r2
3418957e:	460c      	mov	r4, r1
34189580:	9d0d      	ldr	r5, [sp, #52]	@ 0x34
34189582:	ee18 2a90 	vmov	r2, s17
34189586:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189588:	f025 0520 	bic.w	r5, r5, #32
3418958c:	2a00      	cmp	r2, #0
3418958e:	bfb6      	itet	lt
34189590:	222d      	movlt	r2, #45	@ 0x2d
34189592:	2200      	movge	r2, #0
34189594:	eeb1 8b40 	vneglt.f64	d8, d0
34189598:	2d46      	cmp	r5, #70	@ 0x46
3418959a:	701a      	strb	r2, [r3, #0]
3418959c:	d004      	beq.n	341895a8 <__cvt+0x38>
3418959e:	2d45      	cmp	r5, #69	@ 0x45
341895a0:	d100      	bne.n	341895a4 <__cvt+0x34>
341895a2:	3401      	adds	r4, #1
341895a4:	2102      	movs	r1, #2
341895a6:	e000      	b.n	341895aa <__cvt+0x3a>
341895a8:	2103      	movs	r1, #3
341895aa:	ab03      	add	r3, sp, #12
341895ac:	eeb0 0b48 	vmov.f64	d0, d8
341895b0:	4622      	mov	r2, r4
341895b2:	9301      	str	r3, [sp, #4]
341895b4:	ab02      	add	r3, sp, #8
341895b6:	9300      	str	r3, [sp, #0]
341895b8:	4633      	mov	r3, r6
341895ba:	f000 ff4d 	bl	3418a458 <_dtoa_r>
341895be:	2d47      	cmp	r5, #71	@ 0x47
341895c0:	d114      	bne.n	341895ec <__cvt+0x7c>
341895c2:	07fb      	lsls	r3, r7, #31
341895c4:	d50a      	bpl.n	341895dc <__cvt+0x6c>
341895c6:	1902      	adds	r2, r0, r4
341895c8:	eeb5 8b40 	vcmp.f64	d8, #0.0
341895cc:	2130      	movs	r1, #48	@ 0x30
341895ce:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341895d2:	bf08      	it	eq
341895d4:	9203      	streq	r2, [sp, #12]
341895d6:	9b03      	ldr	r3, [sp, #12]
341895d8:	4293      	cmp	r3, r2
341895da:	d319      	bcc.n	34189610 <__cvt+0xa0>
341895dc:	9b03      	ldr	r3, [sp, #12]
341895de:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
341895e0:	1a1b      	subs	r3, r3, r0
341895e2:	6013      	str	r3, [r2, #0]
341895e4:	b005      	add	sp, #20
341895e6:	ecbd 8b02 	vpop	{d8}
341895ea:	bdf0      	pop	{r4, r5, r6, r7, pc}
341895ec:	2d46      	cmp	r5, #70	@ 0x46
341895ee:	eb00 0204 	add.w	r2, r0, r4
341895f2:	d1e9      	bne.n	341895c8 <__cvt+0x58>
341895f4:	7803      	ldrb	r3, [r0, #0]
341895f6:	2b30      	cmp	r3, #48	@ 0x30
341895f8:	d107      	bne.n	3418960a <__cvt+0x9a>
341895fa:	eeb5 8b40 	vcmp.f64	d8, #0.0
341895fe:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189602:	bf1c      	itt	ne
34189604:	f1c4 0401 	rsbne	r4, r4, #1
34189608:	6034      	strne	r4, [r6, #0]
3418960a:	6833      	ldr	r3, [r6, #0]
3418960c:	441a      	add	r2, r3
3418960e:	e7db      	b.n	341895c8 <__cvt+0x58>
34189610:	1c5c      	adds	r4, r3, #1
34189612:	9403      	str	r4, [sp, #12]
34189614:	7019      	strb	r1, [r3, #0]
34189616:	e7de      	b.n	341895d6 <__cvt+0x66>

34189618 <__exponent>:
34189618:	b5f7      	push	{r0, r1, r2, r4, r5, r6, r7, lr}
3418961a:	2900      	cmp	r1, #0
3418961c:	7002      	strb	r2, [r0, #0]
3418961e:	bfba      	itte	lt
34189620:	4249      	neglt	r1, r1
34189622:	232d      	movlt	r3, #45	@ 0x2d
34189624:	232b      	movge	r3, #43	@ 0x2b
34189626:	2909      	cmp	r1, #9
34189628:	7043      	strb	r3, [r0, #1]
3418962a:	dd28      	ble.n	3418967e <__exponent+0x66>
3418962c:	f10d 0407 	add.w	r4, sp, #7
34189630:	270a      	movs	r7, #10
34189632:	4625      	mov	r5, r4
34189634:	4622      	mov	r2, r4
34189636:	3c01      	subs	r4, #1
34189638:	fbb1 f6f7 	udiv	r6, r1, r7
3418963c:	fb07 1316 	mls	r3, r7, r6, r1
34189640:	3330      	adds	r3, #48	@ 0x30
34189642:	f802 3c01 	strb.w	r3, [r2, #-1]
34189646:	460b      	mov	r3, r1
34189648:	4631      	mov	r1, r6
3418964a:	2b63      	cmp	r3, #99	@ 0x63
3418964c:	dcf2      	bgt.n	34189634 <__exponent+0x1c>
3418964e:	3130      	adds	r1, #48	@ 0x30
34189650:	1e93      	subs	r3, r2, #2
34189652:	f804 1c01 	strb.w	r1, [r4, #-1]
34189656:	1c41      	adds	r1, r0, #1
34189658:	461c      	mov	r4, r3
3418965a:	42ab      	cmp	r3, r5
3418965c:	d30a      	bcc.n	34189674 <__exponent+0x5c>
3418965e:	f10d 0309 	add.w	r3, sp, #9
34189662:	1a9b      	subs	r3, r3, r2
34189664:	1c82      	adds	r2, r0, #2
34189666:	42a5      	cmp	r5, r4
34189668:	bf38      	it	cc
3418966a:	2300      	movcc	r3, #0
3418966c:	4413      	add	r3, r2
3418966e:	1a18      	subs	r0, r3, r0
34189670:	b003      	add	sp, #12
34189672:	bdf0      	pop	{r4, r5, r6, r7, pc}
34189674:	f813 6b01 	ldrb.w	r6, [r3], #1
34189678:	f801 6f01 	strb.w	r6, [r1, #1]!
3418967c:	e7ed      	b.n	3418965a <__exponent+0x42>
3418967e:	2330      	movs	r3, #48	@ 0x30
34189680:	3130      	adds	r1, #48	@ 0x30
34189682:	7083      	strb	r3, [r0, #2]
34189684:	1d03      	adds	r3, r0, #4
34189686:	70c1      	strb	r1, [r0, #3]
34189688:	e7f1      	b.n	3418966e <__exponent+0x56>
3418968a:	0000      	movs	r0, r0
3418968c:	0000      	movs	r0, r0
	...

34189690 <_printf_float>:
34189690:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
34189694:	b08d      	sub	sp, #52	@ 0x34
34189696:	460c      	mov	r4, r1
34189698:	4616      	mov	r6, r2
3418969a:	461f      	mov	r7, r3
3418969c:	f8dd 8058 	ldr.w	r8, [sp, #88]	@ 0x58
341896a0:	4605      	mov	r5, r0
341896a2:	f000 fdb9 	bl	3418a218 <_localeconv_r>
341896a6:	f8d0 b000 	ldr.w	fp, [r0]
341896aa:	4658      	mov	r0, fp
341896ac:	f7f7 fa30 	bl	34180b10 <strlen>
341896b0:	2300      	movs	r3, #0
341896b2:	f894 9018 	ldrb.w	r9, [r4, #24]
341896b6:	930a      	str	r3, [sp, #40]	@ 0x28
341896b8:	f8d8 3000 	ldr.w	r3, [r8]
341896bc:	6822      	ldr	r2, [r4, #0]
341896be:	3307      	adds	r3, #7
341896c0:	9005      	str	r0, [sp, #20]
341896c2:	f023 0307 	bic.w	r3, r3, #7
341896c6:	ecb3 0b02 	vldmia	r3!, {d0}
341896ca:	ed9f 7b99 	vldr	d7, [pc, #612]	@ 34189930 <_printf_float+0x2a0>
341896ce:	eeb0 6bc0 	vabs.f64	d6, d0
341896d2:	f8c8 3000 	str.w	r3, [r8]
341896d6:	ed84 0b12 	vstr	d0, [r4, #72]	@ 0x48
341896da:	eeb4 6b47 	vcmp.f64	d6, d7
341896de:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341896e2:	dd24      	ble.n	3418972e <_printf_float+0x9e>
341896e4:	eeb5 0bc0 	vcmpe.f64	d0, #0.0
341896e8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
341896ec:	d502      	bpl.n	341896f4 <_printf_float+0x64>
341896ee:	232d      	movs	r3, #45	@ 0x2d
341896f0:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
341896f4:	4990      	ldr	r1, [pc, #576]	@ (34189938 <_printf_float+0x2a8>)
341896f6:	4b91      	ldr	r3, [pc, #580]	@ (3418993c <_printf_float+0x2ac>)
341896f8:	f1b9 0f47 	cmp.w	r9, #71	@ 0x47
341896fc:	bf8c      	ite	hi
341896fe:	4688      	movhi	r8, r1
34189700:	4698      	movls	r8, r3
34189702:	f022 0204 	bic.w	r2, r2, #4
34189706:	2303      	movs	r3, #3
34189708:	f04f 0a00 	mov.w	sl, #0
3418970c:	6022      	str	r2, [r4, #0]
3418970e:	6123      	str	r3, [r4, #16]
34189710:	4633      	mov	r3, r6
34189712:	aa0b      	add	r2, sp, #44	@ 0x2c
34189714:	4621      	mov	r1, r4
34189716:	4628      	mov	r0, r5
34189718:	9700      	str	r7, [sp, #0]
3418971a:	f000 f9d3 	bl	34189ac4 <_printf_common>
3418971e:	3001      	adds	r0, #1
34189720:	f040 8089 	bne.w	34189836 <_printf_float+0x1a6>
34189724:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189728:	b00d      	add	sp, #52	@ 0x34
3418972a:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418972e:	eeb4 0b40 	vcmp.f64	d0, d0
34189732:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189736:	d709      	bvc.n	3418974c <_printf_float+0xbc>
34189738:	ee10 3a90 	vmov	r3, s1
3418973c:	4980      	ldr	r1, [pc, #512]	@ (34189940 <_printf_float+0x2b0>)
3418973e:	2b00      	cmp	r3, #0
34189740:	bfbc      	itt	lt
34189742:	232d      	movlt	r3, #45	@ 0x2d
34189744:	f884 3043 	strblt.w	r3, [r4, #67]	@ 0x43
34189748:	4b7e      	ldr	r3, [pc, #504]	@ (34189944 <_printf_float+0x2b4>)
3418974a:	e7d5      	b.n	341896f8 <_printf_float+0x68>
3418974c:	6863      	ldr	r3, [r4, #4]
3418974e:	f009 0adf 	and.w	sl, r9, #223	@ 0xdf
34189752:	1c59      	adds	r1, r3, #1
34189754:	d139      	bne.n	341897ca <_printf_float+0x13a>
34189756:	2306      	movs	r3, #6
34189758:	6063      	str	r3, [r4, #4]
3418975a:	f442 6280 	orr.w	r2, r2, #1024	@ 0x400
3418975e:	2300      	movs	r3, #0
34189760:	4628      	mov	r0, r5
34189762:	6022      	str	r2, [r4, #0]
34189764:	9303      	str	r3, [sp, #12]
34189766:	ab0a      	add	r3, sp, #40	@ 0x28
34189768:	e9cd 9301 	strd	r9, r3, [sp, #4]
3418976c:	ab09      	add	r3, sp, #36	@ 0x24
3418976e:	9300      	str	r3, [sp, #0]
34189770:	f10d 0323 	add.w	r3, sp, #35	@ 0x23
34189774:	6861      	ldr	r1, [r4, #4]
34189776:	f7ff fefb 	bl	34189570 <__cvt>
3418977a:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
3418977e:	4680      	mov	r8, r0
34189780:	9909      	ldr	r1, [sp, #36]	@ 0x24
34189782:	d129      	bne.n	341897d8 <_printf_float+0x148>
34189784:	1cc8      	adds	r0, r1, #3
34189786:	db02      	blt.n	3418978e <_printf_float+0xfe>
34189788:	6863      	ldr	r3, [r4, #4]
3418978a:	428b      	cmp	r3, r1
3418978c:	da41      	bge.n	34189812 <_printf_float+0x182>
3418978e:	f1a9 0902 	sub.w	r9, r9, #2
34189792:	fa5f f989 	uxtb.w	r9, r9
34189796:	3901      	subs	r1, #1
34189798:	464a      	mov	r2, r9
3418979a:	f104 0050 	add.w	r0, r4, #80	@ 0x50
3418979e:	9109      	str	r1, [sp, #36]	@ 0x24
341897a0:	f7ff ff3a 	bl	34189618 <__exponent>
341897a4:	9a0a      	ldr	r2, [sp, #40]	@ 0x28
341897a6:	4682      	mov	sl, r0
341897a8:	1813      	adds	r3, r2, r0
341897aa:	2a01      	cmp	r2, #1
341897ac:	6123      	str	r3, [r4, #16]
341897ae:	dc02      	bgt.n	341897b6 <_printf_float+0x126>
341897b0:	6822      	ldr	r2, [r4, #0]
341897b2:	07d2      	lsls	r2, r2, #31
341897b4:	d501      	bpl.n	341897ba <_printf_float+0x12a>
341897b6:	3301      	adds	r3, #1
341897b8:	6123      	str	r3, [r4, #16]
341897ba:	f89d 3023 	ldrb.w	r3, [sp, #35]	@ 0x23
341897be:	2b00      	cmp	r3, #0
341897c0:	d0a6      	beq.n	34189710 <_printf_float+0x80>
341897c2:	232d      	movs	r3, #45	@ 0x2d
341897c4:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
341897c8:	e7a2      	b.n	34189710 <_printf_float+0x80>
341897ca:	f1ba 0f47 	cmp.w	sl, #71	@ 0x47
341897ce:	d1c4      	bne.n	3418975a <_printf_float+0xca>
341897d0:	2b00      	cmp	r3, #0
341897d2:	d1c2      	bne.n	3418975a <_printf_float+0xca>
341897d4:	2301      	movs	r3, #1
341897d6:	e7bf      	b.n	34189758 <_printf_float+0xc8>
341897d8:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
341897dc:	d9db      	bls.n	34189796 <_printf_float+0x106>
341897de:	f1b9 0f66 	cmp.w	r9, #102	@ 0x66
341897e2:	d118      	bne.n	34189816 <_printf_float+0x186>
341897e4:	2900      	cmp	r1, #0
341897e6:	6863      	ldr	r3, [r4, #4]
341897e8:	dd0b      	ble.n	34189802 <_printf_float+0x172>
341897ea:	6121      	str	r1, [r4, #16]
341897ec:	b913      	cbnz	r3, 341897f4 <_printf_float+0x164>
341897ee:	6822      	ldr	r2, [r4, #0]
341897f0:	07d0      	lsls	r0, r2, #31
341897f2:	d502      	bpl.n	341897fa <_printf_float+0x16a>
341897f4:	3301      	adds	r3, #1
341897f6:	440b      	add	r3, r1
341897f8:	6123      	str	r3, [r4, #16]
341897fa:	f04f 0a00 	mov.w	sl, #0
341897fe:	65a1      	str	r1, [r4, #88]	@ 0x58
34189800:	e7db      	b.n	341897ba <_printf_float+0x12a>
34189802:	b913      	cbnz	r3, 3418980a <_printf_float+0x17a>
34189804:	6822      	ldr	r2, [r4, #0]
34189806:	07d2      	lsls	r2, r2, #31
34189808:	d501      	bpl.n	3418980e <_printf_float+0x17e>
3418980a:	3302      	adds	r3, #2
3418980c:	e7f4      	b.n	341897f8 <_printf_float+0x168>
3418980e:	2301      	movs	r3, #1
34189810:	e7f2      	b.n	341897f8 <_printf_float+0x168>
34189812:	f04f 0967 	mov.w	r9, #103	@ 0x67
34189816:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
34189818:	428b      	cmp	r3, r1
3418981a:	dc05      	bgt.n	34189828 <_printf_float+0x198>
3418981c:	6823      	ldr	r3, [r4, #0]
3418981e:	6121      	str	r1, [r4, #16]
34189820:	07d8      	lsls	r0, r3, #31
34189822:	d5ea      	bpl.n	341897fa <_printf_float+0x16a>
34189824:	1c4b      	adds	r3, r1, #1
34189826:	e7e7      	b.n	341897f8 <_printf_float+0x168>
34189828:	2900      	cmp	r1, #0
3418982a:	bfd4      	ite	le
3418982c:	f1c1 0202 	rsble	r2, r1, #2
34189830:	2201      	movgt	r2, #1
34189832:	4413      	add	r3, r2
34189834:	e7e0      	b.n	341897f8 <_printf_float+0x168>
34189836:	6823      	ldr	r3, [r4, #0]
34189838:	055a      	lsls	r2, r3, #21
3418983a:	d407      	bmi.n	3418984c <_printf_float+0x1bc>
3418983c:	6923      	ldr	r3, [r4, #16]
3418983e:	4642      	mov	r2, r8
34189840:	4631      	mov	r1, r6
34189842:	4628      	mov	r0, r5
34189844:	47b8      	blx	r7
34189846:	3001      	adds	r0, #1
34189848:	d12a      	bne.n	341898a0 <_printf_float+0x210>
3418984a:	e76b      	b.n	34189724 <_printf_float+0x94>
3418984c:	f1b9 0f65 	cmp.w	r9, #101	@ 0x65
34189850:	f240 80e2 	bls.w	34189a18 <_printf_float+0x388>
34189854:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
34189858:	eeb5 7b40 	vcmp.f64	d7, #0.0
3418985c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189860:	d133      	bne.n	341898ca <_printf_float+0x23a>
34189862:	2301      	movs	r3, #1
34189864:	4a38      	ldr	r2, [pc, #224]	@ (34189948 <_printf_float+0x2b8>)
34189866:	4631      	mov	r1, r6
34189868:	4628      	mov	r0, r5
3418986a:	47b8      	blx	r7
3418986c:	3001      	adds	r0, #1
3418986e:	f43f af59 	beq.w	34189724 <_printf_float+0x94>
34189872:	e9dd 3809 	ldrd	r3, r8, [sp, #36]	@ 0x24
34189876:	4543      	cmp	r3, r8
34189878:	db02      	blt.n	34189880 <_printf_float+0x1f0>
3418987a:	6823      	ldr	r3, [r4, #0]
3418987c:	07d8      	lsls	r0, r3, #31
3418987e:	d50f      	bpl.n	341898a0 <_printf_float+0x210>
34189880:	9b05      	ldr	r3, [sp, #20]
34189882:	465a      	mov	r2, fp
34189884:	4631      	mov	r1, r6
34189886:	4628      	mov	r0, r5
34189888:	47b8      	blx	r7
3418988a:	3001      	adds	r0, #1
3418988c:	f43f af4a 	beq.w	34189724 <_printf_float+0x94>
34189890:	f04f 0900 	mov.w	r9, #0
34189894:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
34189898:	f104 0a1a 	add.w	sl, r4, #26
3418989c:	45c8      	cmp	r8, r9
3418989e:	dc09      	bgt.n	341898b4 <_printf_float+0x224>
341898a0:	6823      	ldr	r3, [r4, #0]
341898a2:	079b      	lsls	r3, r3, #30
341898a4:	f100 8109 	bmi.w	34189aba <_printf_float+0x42a>
341898a8:	68e0      	ldr	r0, [r4, #12]
341898aa:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
341898ac:	4298      	cmp	r0, r3
341898ae:	bfb8      	it	lt
341898b0:	4618      	movlt	r0, r3
341898b2:	e739      	b.n	34189728 <_printf_float+0x98>
341898b4:	2301      	movs	r3, #1
341898b6:	4652      	mov	r2, sl
341898b8:	4631      	mov	r1, r6
341898ba:	4628      	mov	r0, r5
341898bc:	47b8      	blx	r7
341898be:	3001      	adds	r0, #1
341898c0:	f43f af30 	beq.w	34189724 <_printf_float+0x94>
341898c4:	f109 0901 	add.w	r9, r9, #1
341898c8:	e7e8      	b.n	3418989c <_printf_float+0x20c>
341898ca:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341898cc:	2b00      	cmp	r3, #0
341898ce:	dc3d      	bgt.n	3418994c <_printf_float+0x2bc>
341898d0:	2301      	movs	r3, #1
341898d2:	4a1d      	ldr	r2, [pc, #116]	@ (34189948 <_printf_float+0x2b8>)
341898d4:	4631      	mov	r1, r6
341898d6:	4628      	mov	r0, r5
341898d8:	47b8      	blx	r7
341898da:	3001      	adds	r0, #1
341898dc:	f43f af22 	beq.w	34189724 <_printf_float+0x94>
341898e0:	e9dd 3909 	ldrd	r3, r9, [sp, #36]	@ 0x24
341898e4:	ea59 0303 	orrs.w	r3, r9, r3
341898e8:	d102      	bne.n	341898f0 <_printf_float+0x260>
341898ea:	6823      	ldr	r3, [r4, #0]
341898ec:	07d9      	lsls	r1, r3, #31
341898ee:	d5d7      	bpl.n	341898a0 <_printf_float+0x210>
341898f0:	9b05      	ldr	r3, [sp, #20]
341898f2:	465a      	mov	r2, fp
341898f4:	4631      	mov	r1, r6
341898f6:	4628      	mov	r0, r5
341898f8:	47b8      	blx	r7
341898fa:	3001      	adds	r0, #1
341898fc:	f43f af12 	beq.w	34189724 <_printf_float+0x94>
34189900:	f04f 0a00 	mov.w	sl, #0
34189904:	f104 0b1a 	add.w	fp, r4, #26
34189908:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418990a:	425b      	negs	r3, r3
3418990c:	4553      	cmp	r3, sl
3418990e:	dc01      	bgt.n	34189914 <_printf_float+0x284>
34189910:	464b      	mov	r3, r9
34189912:	e794      	b.n	3418983e <_printf_float+0x1ae>
34189914:	2301      	movs	r3, #1
34189916:	465a      	mov	r2, fp
34189918:	4631      	mov	r1, r6
3418991a:	4628      	mov	r0, r5
3418991c:	47b8      	blx	r7
3418991e:	3001      	adds	r0, #1
34189920:	f43f af00 	beq.w	34189724 <_printf_float+0x94>
34189924:	f10a 0a01 	add.w	sl, sl, #1
34189928:	e7ee      	b.n	34189908 <_printf_float+0x278>
3418992a:	bf00      	nop
3418992c:	f3af 8000 	nop.w
34189930:	ffffffff 	.word	0xffffffff
34189934:	7fefffff 	.word	0x7fefffff
34189938:	3418c084 	.word	0x3418c084
3418993c:	3418c080 	.word	0x3418c080
34189940:	3418c08c 	.word	0x3418c08c
34189944:	3418c088 	.word	0x3418c088
34189948:	3418c090 	.word	0x3418c090
3418994c:	6da3      	ldr	r3, [r4, #88]	@ 0x58
3418994e:	f8dd a028 	ldr.w	sl, [sp, #40]	@ 0x28
34189952:	4553      	cmp	r3, sl
34189954:	bfa8      	it	ge
34189956:	4653      	movge	r3, sl
34189958:	2b00      	cmp	r3, #0
3418995a:	4699      	mov	r9, r3
3418995c:	dc37      	bgt.n	341899ce <_printf_float+0x33e>
3418995e:	2300      	movs	r3, #0
34189960:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
34189964:	f104 021a 	add.w	r2, r4, #26
34189968:	9307      	str	r3, [sp, #28]
3418996a:	6da3      	ldr	r3, [r4, #88]	@ 0x58
3418996c:	9907      	ldr	r1, [sp, #28]
3418996e:	9306      	str	r3, [sp, #24]
34189970:	eba3 0309 	sub.w	r3, r3, r9
34189974:	428b      	cmp	r3, r1
34189976:	dc31      	bgt.n	341899dc <_printf_float+0x34c>
34189978:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418997a:	459a      	cmp	sl, r3
3418997c:	dc3b      	bgt.n	341899f6 <_printf_float+0x366>
3418997e:	6823      	ldr	r3, [r4, #0]
34189980:	07da      	lsls	r2, r3, #31
34189982:	d438      	bmi.n	341899f6 <_printf_float+0x366>
34189984:	9b09      	ldr	r3, [sp, #36]	@ 0x24
34189986:	ebaa 0903 	sub.w	r9, sl, r3
3418998a:	9b06      	ldr	r3, [sp, #24]
3418998c:	ebaa 0303 	sub.w	r3, sl, r3
34189990:	4599      	cmp	r9, r3
34189992:	bfa8      	it	ge
34189994:	4699      	movge	r9, r3
34189996:	f1b9 0f00 	cmp.w	r9, #0
3418999a:	dc34      	bgt.n	34189a06 <_printf_float+0x376>
3418999c:	f04f 0800 	mov.w	r8, #0
341899a0:	ea29 79e9 	bic.w	r9, r9, r9, asr #31
341899a4:	f104 0b1a 	add.w	fp, r4, #26
341899a8:	9b09      	ldr	r3, [sp, #36]	@ 0x24
341899aa:	ebaa 0303 	sub.w	r3, sl, r3
341899ae:	eba3 0309 	sub.w	r3, r3, r9
341899b2:	4543      	cmp	r3, r8
341899b4:	f77f af74 	ble.w	341898a0 <_printf_float+0x210>
341899b8:	2301      	movs	r3, #1
341899ba:	465a      	mov	r2, fp
341899bc:	4631      	mov	r1, r6
341899be:	4628      	mov	r0, r5
341899c0:	47b8      	blx	r7
341899c2:	3001      	adds	r0, #1
341899c4:	f43f aeae 	beq.w	34189724 <_printf_float+0x94>
341899c8:	f108 0801 	add.w	r8, r8, #1
341899cc:	e7ec      	b.n	341899a8 <_printf_float+0x318>
341899ce:	4642      	mov	r2, r8
341899d0:	4631      	mov	r1, r6
341899d2:	4628      	mov	r0, r5
341899d4:	47b8      	blx	r7
341899d6:	3001      	adds	r0, #1
341899d8:	d1c1      	bne.n	3418995e <_printf_float+0x2ce>
341899da:	e6a3      	b.n	34189724 <_printf_float+0x94>
341899dc:	2301      	movs	r3, #1
341899de:	4631      	mov	r1, r6
341899e0:	4628      	mov	r0, r5
341899e2:	9206      	str	r2, [sp, #24]
341899e4:	47b8      	blx	r7
341899e6:	3001      	adds	r0, #1
341899e8:	f43f ae9c 	beq.w	34189724 <_printf_float+0x94>
341899ec:	9b07      	ldr	r3, [sp, #28]
341899ee:	9a06      	ldr	r2, [sp, #24]
341899f0:	3301      	adds	r3, #1
341899f2:	9307      	str	r3, [sp, #28]
341899f4:	e7b9      	b.n	3418996a <_printf_float+0x2da>
341899f6:	9b05      	ldr	r3, [sp, #20]
341899f8:	465a      	mov	r2, fp
341899fa:	4631      	mov	r1, r6
341899fc:	4628      	mov	r0, r5
341899fe:	47b8      	blx	r7
34189a00:	3001      	adds	r0, #1
34189a02:	d1bf      	bne.n	34189984 <_printf_float+0x2f4>
34189a04:	e68e      	b.n	34189724 <_printf_float+0x94>
34189a06:	9a06      	ldr	r2, [sp, #24]
34189a08:	464b      	mov	r3, r9
34189a0a:	4631      	mov	r1, r6
34189a0c:	4628      	mov	r0, r5
34189a0e:	4442      	add	r2, r8
34189a10:	47b8      	blx	r7
34189a12:	3001      	adds	r0, #1
34189a14:	d1c2      	bne.n	3418999c <_printf_float+0x30c>
34189a16:	e685      	b.n	34189724 <_printf_float+0x94>
34189a18:	f8dd 9028 	ldr.w	r9, [sp, #40]	@ 0x28
34189a1c:	f1b9 0f01 	cmp.w	r9, #1
34189a20:	dc01      	bgt.n	34189a26 <_printf_float+0x396>
34189a22:	07db      	lsls	r3, r3, #31
34189a24:	d536      	bpl.n	34189a94 <_printf_float+0x404>
34189a26:	2301      	movs	r3, #1
34189a28:	4642      	mov	r2, r8
34189a2a:	4631      	mov	r1, r6
34189a2c:	4628      	mov	r0, r5
34189a2e:	47b8      	blx	r7
34189a30:	3001      	adds	r0, #1
34189a32:	f43f ae77 	beq.w	34189724 <_printf_float+0x94>
34189a36:	9b05      	ldr	r3, [sp, #20]
34189a38:	465a      	mov	r2, fp
34189a3a:	4631      	mov	r1, r6
34189a3c:	4628      	mov	r0, r5
34189a3e:	47b8      	blx	r7
34189a40:	3001      	adds	r0, #1
34189a42:	f43f ae6f 	beq.w	34189724 <_printf_float+0x94>
34189a46:	f109 39ff 	add.w	r9, r9, #4294967295	@ 0xffffffff
34189a4a:	ed94 7b12 	vldr	d7, [r4, #72]	@ 0x48
34189a4e:	eeb5 7b40 	vcmp.f64	d7, #0.0
34189a52:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
34189a56:	d018      	beq.n	34189a8a <_printf_float+0x3fa>
34189a58:	464b      	mov	r3, r9
34189a5a:	f108 0201 	add.w	r2, r8, #1
34189a5e:	4631      	mov	r1, r6
34189a60:	4628      	mov	r0, r5
34189a62:	47b8      	blx	r7
34189a64:	3001      	adds	r0, #1
34189a66:	d10c      	bne.n	34189a82 <_printf_float+0x3f2>
34189a68:	e65c      	b.n	34189724 <_printf_float+0x94>
34189a6a:	2301      	movs	r3, #1
34189a6c:	465a      	mov	r2, fp
34189a6e:	4631      	mov	r1, r6
34189a70:	4628      	mov	r0, r5
34189a72:	47b8      	blx	r7
34189a74:	3001      	adds	r0, #1
34189a76:	f43f ae55 	beq.w	34189724 <_printf_float+0x94>
34189a7a:	f108 0801 	add.w	r8, r8, #1
34189a7e:	45c8      	cmp	r8, r9
34189a80:	dbf3      	blt.n	34189a6a <_printf_float+0x3da>
34189a82:	4653      	mov	r3, sl
34189a84:	f104 0250 	add.w	r2, r4, #80	@ 0x50
34189a88:	e6da      	b.n	34189840 <_printf_float+0x1b0>
34189a8a:	f04f 0800 	mov.w	r8, #0
34189a8e:	f104 0b1a 	add.w	fp, r4, #26
34189a92:	e7f4      	b.n	34189a7e <_printf_float+0x3ee>
34189a94:	2301      	movs	r3, #1
34189a96:	4642      	mov	r2, r8
34189a98:	e7e1      	b.n	34189a5e <_printf_float+0x3ce>
34189a9a:	2301      	movs	r3, #1
34189a9c:	464a      	mov	r2, r9
34189a9e:	4631      	mov	r1, r6
34189aa0:	4628      	mov	r0, r5
34189aa2:	47b8      	blx	r7
34189aa4:	3001      	adds	r0, #1
34189aa6:	f43f ae3d 	beq.w	34189724 <_printf_float+0x94>
34189aaa:	f108 0801 	add.w	r8, r8, #1
34189aae:	68e3      	ldr	r3, [r4, #12]
34189ab0:	990b      	ldr	r1, [sp, #44]	@ 0x2c
34189ab2:	1a5b      	subs	r3, r3, r1
34189ab4:	4543      	cmp	r3, r8
34189ab6:	dcf0      	bgt.n	34189a9a <_printf_float+0x40a>
34189ab8:	e6f6      	b.n	341898a8 <_printf_float+0x218>
34189aba:	f04f 0800 	mov.w	r8, #0
34189abe:	f104 0919 	add.w	r9, r4, #25
34189ac2:	e7f4      	b.n	34189aae <_printf_float+0x41e>

34189ac4 <_printf_common>:
34189ac4:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
34189ac8:	4616      	mov	r6, r2
34189aca:	4698      	mov	r8, r3
34189acc:	688a      	ldr	r2, [r1, #8]
34189ace:	4607      	mov	r7, r0
34189ad0:	690b      	ldr	r3, [r1, #16]
34189ad2:	460c      	mov	r4, r1
34189ad4:	f8dd 9020 	ldr.w	r9, [sp, #32]
34189ad8:	4293      	cmp	r3, r2
34189ada:	bfb8      	it	lt
34189adc:	4613      	movlt	r3, r2
34189ade:	6033      	str	r3, [r6, #0]
34189ae0:	f891 2043 	ldrb.w	r2, [r1, #67]	@ 0x43
34189ae4:	b10a      	cbz	r2, 34189aea <_printf_common+0x26>
34189ae6:	3301      	adds	r3, #1
34189ae8:	6033      	str	r3, [r6, #0]
34189aea:	6823      	ldr	r3, [r4, #0]
34189aec:	0699      	lsls	r1, r3, #26
34189aee:	bf42      	ittt	mi
34189af0:	6833      	ldrmi	r3, [r6, #0]
34189af2:	3302      	addmi	r3, #2
34189af4:	6033      	strmi	r3, [r6, #0]
34189af6:	6825      	ldr	r5, [r4, #0]
34189af8:	f015 0506 	ands.w	r5, r5, #6
34189afc:	d106      	bne.n	34189b0c <_printf_common+0x48>
34189afe:	f104 0a19 	add.w	sl, r4, #25
34189b02:	68e3      	ldr	r3, [r4, #12]
34189b04:	6832      	ldr	r2, [r6, #0]
34189b06:	1a9b      	subs	r3, r3, r2
34189b08:	42ab      	cmp	r3, r5
34189b0a:	dc2b      	bgt.n	34189b64 <_printf_common+0xa0>
34189b0c:	f894 3043 	ldrb.w	r3, [r4, #67]	@ 0x43
34189b10:	6822      	ldr	r2, [r4, #0]
34189b12:	3b00      	subs	r3, #0
34189b14:	bf18      	it	ne
34189b16:	2301      	movne	r3, #1
34189b18:	0692      	lsls	r2, r2, #26
34189b1a:	d430      	bmi.n	34189b7e <_printf_common+0xba>
34189b1c:	f104 0243 	add.w	r2, r4, #67	@ 0x43
34189b20:	4641      	mov	r1, r8
34189b22:	4638      	mov	r0, r7
34189b24:	47c8      	blx	r9
34189b26:	3001      	adds	r0, #1
34189b28:	d023      	beq.n	34189b72 <_printf_common+0xae>
34189b2a:	6823      	ldr	r3, [r4, #0]
34189b2c:	341a      	adds	r4, #26
34189b2e:	f854 2c0a 	ldr.w	r2, [r4, #-10]
34189b32:	f003 0306 	and.w	r3, r3, #6
34189b36:	2b04      	cmp	r3, #4
34189b38:	bf0a      	itet	eq
34189b3a:	f854 5c0e 	ldreq.w	r5, [r4, #-14]
34189b3e:	2500      	movne	r5, #0
34189b40:	6833      	ldreq	r3, [r6, #0]
34189b42:	f04f 0600 	mov.w	r6, #0
34189b46:	bf08      	it	eq
34189b48:	1aed      	subeq	r5, r5, r3
34189b4a:	f854 3c12 	ldr.w	r3, [r4, #-18]
34189b4e:	bf08      	it	eq
34189b50:	ea25 75e5 	biceq.w	r5, r5, r5, asr #31
34189b54:	4293      	cmp	r3, r2
34189b56:	bfc4      	itt	gt
34189b58:	1a9b      	subgt	r3, r3, r2
34189b5a:	18ed      	addgt	r5, r5, r3
34189b5c:	42b5      	cmp	r5, r6
34189b5e:	d11a      	bne.n	34189b96 <_printf_common+0xd2>
34189b60:	2000      	movs	r0, #0
34189b62:	e008      	b.n	34189b76 <_printf_common+0xb2>
34189b64:	2301      	movs	r3, #1
34189b66:	4652      	mov	r2, sl
34189b68:	4641      	mov	r1, r8
34189b6a:	4638      	mov	r0, r7
34189b6c:	47c8      	blx	r9
34189b6e:	3001      	adds	r0, #1
34189b70:	d103      	bne.n	34189b7a <_printf_common+0xb6>
34189b72:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189b76:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
34189b7a:	3501      	adds	r5, #1
34189b7c:	e7c1      	b.n	34189b02 <_printf_common+0x3e>
34189b7e:	18e1      	adds	r1, r4, r3
34189b80:	1c5a      	adds	r2, r3, #1
34189b82:	2030      	movs	r0, #48	@ 0x30
34189b84:	3302      	adds	r3, #2
34189b86:	4422      	add	r2, r4
34189b88:	f881 0043 	strb.w	r0, [r1, #67]	@ 0x43
34189b8c:	f894 1045 	ldrb.w	r1, [r4, #69]	@ 0x45
34189b90:	f882 1043 	strb.w	r1, [r2, #67]	@ 0x43
34189b94:	e7c2      	b.n	34189b1c <_printf_common+0x58>
34189b96:	2301      	movs	r3, #1
34189b98:	4622      	mov	r2, r4
34189b9a:	4641      	mov	r1, r8
34189b9c:	4638      	mov	r0, r7
34189b9e:	47c8      	blx	r9
34189ba0:	3001      	adds	r0, #1
34189ba2:	d0e6      	beq.n	34189b72 <_printf_common+0xae>
34189ba4:	3601      	adds	r6, #1
34189ba6:	e7d9      	b.n	34189b5c <_printf_common+0x98>

34189ba8 <_printf_i>:
34189ba8:	e92d 43f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, lr}
34189bac:	7e0d      	ldrb	r5, [r1, #24]
34189bae:	b085      	sub	sp, #20
34189bb0:	4690      	mov	r8, r2
34189bb2:	4607      	mov	r7, r0
34189bb4:	2d78      	cmp	r5, #120	@ 0x78
34189bb6:	460c      	mov	r4, r1
34189bb8:	4699      	mov	r9, r3
34189bba:	9e0c      	ldr	r6, [sp, #48]	@ 0x30
34189bbc:	f101 0243 	add.w	r2, r1, #67	@ 0x43
34189bc0:	d807      	bhi.n	34189bd2 <_printf_i+0x2a>
34189bc2:	2d62      	cmp	r5, #98	@ 0x62
34189bc4:	d80a      	bhi.n	34189bdc <_printf_i+0x34>
34189bc6:	2d00      	cmp	r5, #0
34189bc8:	f000 80d7 	beq.w	34189d7a <_printf_i+0x1d2>
34189bcc:	2d58      	cmp	r5, #88	@ 0x58
34189bce:	f000 80bc 	beq.w	34189d4a <_printf_i+0x1a2>
34189bd2:	f104 0642 	add.w	r6, r4, #66	@ 0x42
34189bd6:	f884 5042 	strb.w	r5, [r4, #66]	@ 0x42
34189bda:	e03b      	b.n	34189c54 <_printf_i+0xac>
34189bdc:	f1a5 0363 	sub.w	r3, r5, #99	@ 0x63
34189be0:	2b15      	cmp	r3, #21
34189be2:	d8f6      	bhi.n	34189bd2 <_printf_i+0x2a>
34189be4:	a101      	add	r1, pc, #4	@ (adr r1, 34189bec <_printf_i+0x44>)
34189be6:	f851 f023 	ldr.w	pc, [r1, r3, lsl #2]
34189bea:	bf00      	nop
34189bec:	34189c45 	.word	0x34189c45
34189bf0:	34189c59 	.word	0x34189c59
34189bf4:	34189bd3 	.word	0x34189bd3
34189bf8:	34189bd3 	.word	0x34189bd3
34189bfc:	34189bd3 	.word	0x34189bd3
34189c00:	34189bd3 	.word	0x34189bd3
34189c04:	34189c59 	.word	0x34189c59
34189c08:	34189bd3 	.word	0x34189bd3
34189c0c:	34189bd3 	.word	0x34189bd3
34189c10:	34189bd3 	.word	0x34189bd3
34189c14:	34189bd3 	.word	0x34189bd3
34189c18:	34189d61 	.word	0x34189d61
34189c1c:	34189c83 	.word	0x34189c83
34189c20:	34189d13 	.word	0x34189d13
34189c24:	34189bd3 	.word	0x34189bd3
34189c28:	34189bd3 	.word	0x34189bd3
34189c2c:	34189d83 	.word	0x34189d83
34189c30:	34189bd3 	.word	0x34189bd3
34189c34:	34189c83 	.word	0x34189c83
34189c38:	34189bd3 	.word	0x34189bd3
34189c3c:	34189bd3 	.word	0x34189bd3
34189c40:	34189d1b 	.word	0x34189d1b
34189c44:	6833      	ldr	r3, [r6, #0]
34189c46:	1d1a      	adds	r2, r3, #4
34189c48:	681b      	ldr	r3, [r3, #0]
34189c4a:	6032      	str	r2, [r6, #0]
34189c4c:	f104 0642 	add.w	r6, r4, #66	@ 0x42
34189c50:	f884 3042 	strb.w	r3, [r4, #66]	@ 0x42
34189c54:	2301      	movs	r3, #1
34189c56:	e0a1      	b.n	34189d9c <_printf_i+0x1f4>
34189c58:	6833      	ldr	r3, [r6, #0]
34189c5a:	6820      	ldr	r0, [r4, #0]
34189c5c:	1d19      	adds	r1, r3, #4
34189c5e:	6031      	str	r1, [r6, #0]
34189c60:	0606      	lsls	r6, r0, #24
34189c62:	d501      	bpl.n	34189c68 <_printf_i+0xc0>
34189c64:	681d      	ldr	r5, [r3, #0]
34189c66:	e003      	b.n	34189c70 <_printf_i+0xc8>
34189c68:	0645      	lsls	r5, r0, #25
34189c6a:	d5fb      	bpl.n	34189c64 <_printf_i+0xbc>
34189c6c:	f9b3 5000 	ldrsh.w	r5, [r3]
34189c70:	2d00      	cmp	r5, #0
34189c72:	da03      	bge.n	34189c7c <_printf_i+0xd4>
34189c74:	232d      	movs	r3, #45	@ 0x2d
34189c76:	426d      	negs	r5, r5
34189c78:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189c7c:	485b      	ldr	r0, [pc, #364]	@ (34189dec <_printf_i+0x244>)
34189c7e:	230a      	movs	r3, #10
34189c80:	e011      	b.n	34189ca6 <_printf_i+0xfe>
34189c82:	6821      	ldr	r1, [r4, #0]
34189c84:	6833      	ldr	r3, [r6, #0]
34189c86:	0608      	lsls	r0, r1, #24
34189c88:	f853 5b04 	ldr.w	r5, [r3], #4
34189c8c:	d402      	bmi.n	34189c94 <_printf_i+0xec>
34189c8e:	0649      	lsls	r1, r1, #25
34189c90:	bf48      	it	mi
34189c92:	b2ad      	uxthmi	r5, r5
34189c94:	6033      	str	r3, [r6, #0]
34189c96:	7e23      	ldrb	r3, [r4, #24]
34189c98:	4854      	ldr	r0, [pc, #336]	@ (34189dec <_printf_i+0x244>)
34189c9a:	2b6f      	cmp	r3, #111	@ 0x6f
34189c9c:	d15c      	bne.n	34189d58 <_printf_i+0x1b0>
34189c9e:	2308      	movs	r3, #8
34189ca0:	2100      	movs	r1, #0
34189ca2:	f884 1043 	strb.w	r1, [r4, #67]	@ 0x43
34189ca6:	6866      	ldr	r6, [r4, #4]
34189ca8:	2e00      	cmp	r6, #0
34189caa:	60a6      	str	r6, [r4, #8]
34189cac:	db05      	blt.n	34189cba <_printf_i+0x112>
34189cae:	6821      	ldr	r1, [r4, #0]
34189cb0:	432e      	orrs	r6, r5
34189cb2:	f021 0104 	bic.w	r1, r1, #4
34189cb6:	6021      	str	r1, [r4, #0]
34189cb8:	d050      	beq.n	34189d5c <_printf_i+0x1b4>
34189cba:	4616      	mov	r6, r2
34189cbc:	fbb5 f1f3 	udiv	r1, r5, r3
34189cc0:	fb03 5c11 	mls	ip, r3, r1, r5
34189cc4:	f810 c00c 	ldrb.w	ip, [r0, ip]
34189cc8:	f806 cd01 	strb.w	ip, [r6, #-1]!
34189ccc:	46ac      	mov	ip, r5
34189cce:	460d      	mov	r5, r1
34189cd0:	4563      	cmp	r3, ip
34189cd2:	d9f3      	bls.n	34189cbc <_printf_i+0x114>
34189cd4:	2b08      	cmp	r3, #8
34189cd6:	d10b      	bne.n	34189cf0 <_printf_i+0x148>
34189cd8:	6823      	ldr	r3, [r4, #0]
34189cda:	07db      	lsls	r3, r3, #31
34189cdc:	d508      	bpl.n	34189cf0 <_printf_i+0x148>
34189cde:	6923      	ldr	r3, [r4, #16]
34189ce0:	6861      	ldr	r1, [r4, #4]
34189ce2:	4299      	cmp	r1, r3
34189ce4:	bfde      	ittt	le
34189ce6:	2330      	movle	r3, #48	@ 0x30
34189ce8:	f806 3c01 	strble.w	r3, [r6, #-1]
34189cec:	f106 36ff 	addle.w	r6, r6, #4294967295	@ 0xffffffff
34189cf0:	1b92      	subs	r2, r2, r6
34189cf2:	6122      	str	r2, [r4, #16]
34189cf4:	4643      	mov	r3, r8
34189cf6:	aa03      	add	r2, sp, #12
34189cf8:	4621      	mov	r1, r4
34189cfa:	4638      	mov	r0, r7
34189cfc:	f8cd 9000 	str.w	r9, [sp]
34189d00:	f7ff fee0 	bl	34189ac4 <_printf_common>
34189d04:	3001      	adds	r0, #1
34189d06:	d14e      	bne.n	34189da6 <_printf_i+0x1fe>
34189d08:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
34189d0c:	b005      	add	sp, #20
34189d0e:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
34189d12:	6823      	ldr	r3, [r4, #0]
34189d14:	f043 0320 	orr.w	r3, r3, #32
34189d18:	6023      	str	r3, [r4, #0]
34189d1a:	2578      	movs	r5, #120	@ 0x78
34189d1c:	4834      	ldr	r0, [pc, #208]	@ (34189df0 <_printf_i+0x248>)
34189d1e:	6823      	ldr	r3, [r4, #0]
34189d20:	f884 5045 	strb.w	r5, [r4, #69]	@ 0x45
34189d24:	f013 0f80 	tst.w	r3, #128	@ 0x80
34189d28:	6831      	ldr	r1, [r6, #0]
34189d2a:	f851 5b04 	ldr.w	r5, [r1], #4
34189d2e:	d103      	bne.n	34189d38 <_printf_i+0x190>
34189d30:	f013 0f40 	tst.w	r3, #64	@ 0x40
34189d34:	bf18      	it	ne
34189d36:	b2ad      	uxthne	r5, r5
34189d38:	6031      	str	r1, [r6, #0]
34189d3a:	07d9      	lsls	r1, r3, #31
34189d3c:	bf44      	itt	mi
34189d3e:	f043 0320 	orrmi.w	r3, r3, #32
34189d42:	6023      	strmi	r3, [r4, #0]
34189d44:	b11d      	cbz	r5, 34189d4e <_printf_i+0x1a6>
34189d46:	2310      	movs	r3, #16
34189d48:	e7aa      	b.n	34189ca0 <_printf_i+0xf8>
34189d4a:	4828      	ldr	r0, [pc, #160]	@ (34189dec <_printf_i+0x244>)
34189d4c:	e7e7      	b.n	34189d1e <_printf_i+0x176>
34189d4e:	6823      	ldr	r3, [r4, #0]
34189d50:	f023 0320 	bic.w	r3, r3, #32
34189d54:	6023      	str	r3, [r4, #0]
34189d56:	e7f6      	b.n	34189d46 <_printf_i+0x19e>
34189d58:	230a      	movs	r3, #10
34189d5a:	e7a1      	b.n	34189ca0 <_printf_i+0xf8>
34189d5c:	4616      	mov	r6, r2
34189d5e:	e7b9      	b.n	34189cd4 <_printf_i+0x12c>
34189d60:	6833      	ldr	r3, [r6, #0]
34189d62:	6825      	ldr	r5, [r4, #0]
34189d64:	1d18      	adds	r0, r3, #4
34189d66:	6961      	ldr	r1, [r4, #20]
34189d68:	6030      	str	r0, [r6, #0]
34189d6a:	062e      	lsls	r6, r5, #24
34189d6c:	681b      	ldr	r3, [r3, #0]
34189d6e:	d501      	bpl.n	34189d74 <_printf_i+0x1cc>
34189d70:	6019      	str	r1, [r3, #0]
34189d72:	e002      	b.n	34189d7a <_printf_i+0x1d2>
34189d74:	0668      	lsls	r0, r5, #25
34189d76:	d5fb      	bpl.n	34189d70 <_printf_i+0x1c8>
34189d78:	8019      	strh	r1, [r3, #0]
34189d7a:	2300      	movs	r3, #0
34189d7c:	4616      	mov	r6, r2
34189d7e:	6123      	str	r3, [r4, #16]
34189d80:	e7b8      	b.n	34189cf4 <_printf_i+0x14c>
34189d82:	6833      	ldr	r3, [r6, #0]
34189d84:	2100      	movs	r1, #0
34189d86:	1d1a      	adds	r2, r3, #4
34189d88:	6032      	str	r2, [r6, #0]
34189d8a:	681e      	ldr	r6, [r3, #0]
34189d8c:	6862      	ldr	r2, [r4, #4]
34189d8e:	4630      	mov	r0, r6
34189d90:	f000 fab9 	bl	3418a306 <memchr>
34189d94:	b108      	cbz	r0, 34189d9a <_printf_i+0x1f2>
34189d96:	1b80      	subs	r0, r0, r6
34189d98:	6060      	str	r0, [r4, #4]
34189d9a:	6863      	ldr	r3, [r4, #4]
34189d9c:	6123      	str	r3, [r4, #16]
34189d9e:	2300      	movs	r3, #0
34189da0:	f884 3043 	strb.w	r3, [r4, #67]	@ 0x43
34189da4:	e7a6      	b.n	34189cf4 <_printf_i+0x14c>
34189da6:	6923      	ldr	r3, [r4, #16]
34189da8:	4632      	mov	r2, r6
34189daa:	4641      	mov	r1, r8
34189dac:	4638      	mov	r0, r7
34189dae:	47c8      	blx	r9
34189db0:	3001      	adds	r0, #1
34189db2:	d0a9      	beq.n	34189d08 <_printf_i+0x160>
34189db4:	6823      	ldr	r3, [r4, #0]
34189db6:	079b      	lsls	r3, r3, #30
34189db8:	d413      	bmi.n	34189de2 <_printf_i+0x23a>
34189dba:	68e0      	ldr	r0, [r4, #12]
34189dbc:	9b03      	ldr	r3, [sp, #12]
34189dbe:	4298      	cmp	r0, r3
34189dc0:	bfb8      	it	lt
34189dc2:	4618      	movlt	r0, r3
34189dc4:	e7a2      	b.n	34189d0c <_printf_i+0x164>
34189dc6:	2301      	movs	r3, #1
34189dc8:	4632      	mov	r2, r6
34189dca:	4641      	mov	r1, r8
34189dcc:	4638      	mov	r0, r7
34189dce:	47c8      	blx	r9
34189dd0:	3001      	adds	r0, #1
34189dd2:	d099      	beq.n	34189d08 <_printf_i+0x160>
34189dd4:	3501      	adds	r5, #1
34189dd6:	68e3      	ldr	r3, [r4, #12]
34189dd8:	9903      	ldr	r1, [sp, #12]
34189dda:	1a5b      	subs	r3, r3, r1
34189ddc:	42ab      	cmp	r3, r5
34189dde:	dcf2      	bgt.n	34189dc6 <_printf_i+0x21e>
34189de0:	e7eb      	b.n	34189dba <_printf_i+0x212>
34189de2:	2500      	movs	r5, #0
34189de4:	f104 0619 	add.w	r6, r4, #25
34189de8:	e7f5      	b.n	34189dd6 <_printf_i+0x22e>
34189dea:	bf00      	nop
34189dec:	3418c092 	.word	0x3418c092
34189df0:	3418c0a3 	.word	0x3418c0a3

34189df4 <std>:
34189df4:	2300      	movs	r3, #0
34189df6:	b510      	push	{r4, lr}
34189df8:	4604      	mov	r4, r0
34189dfa:	6083      	str	r3, [r0, #8]
34189dfc:	8181      	strh	r1, [r0, #12]
34189dfe:	4619      	mov	r1, r3
34189e00:	6643      	str	r3, [r0, #100]	@ 0x64
34189e02:	81c2      	strh	r2, [r0, #14]
34189e04:	2208      	movs	r2, #8
34189e06:	6183      	str	r3, [r0, #24]
34189e08:	e9c0 3300 	strd	r3, r3, [r0]
34189e0c:	e9c0 3304 	strd	r3, r3, [r0, #16]
34189e10:	305c      	adds	r0, #92	@ 0x5c
34189e12:	f000 f9f9 	bl	3418a208 <memset>
34189e16:	4b0d      	ldr	r3, [pc, #52]	@ (34189e4c <std+0x58>)
34189e18:	6224      	str	r4, [r4, #32]
34189e1a:	6263      	str	r3, [r4, #36]	@ 0x24
34189e1c:	4b0c      	ldr	r3, [pc, #48]	@ (34189e50 <std+0x5c>)
34189e1e:	62a3      	str	r3, [r4, #40]	@ 0x28
34189e20:	4b0c      	ldr	r3, [pc, #48]	@ (34189e54 <std+0x60>)
34189e22:	62e3      	str	r3, [r4, #44]	@ 0x2c
34189e24:	4b0c      	ldr	r3, [pc, #48]	@ (34189e58 <std+0x64>)
34189e26:	6323      	str	r3, [r4, #48]	@ 0x30
34189e28:	4b0c      	ldr	r3, [pc, #48]	@ (34189e5c <std+0x68>)
34189e2a:	429c      	cmp	r4, r3
34189e2c:	d006      	beq.n	34189e3c <std+0x48>
34189e2e:	f103 0268 	add.w	r2, r3, #104	@ 0x68
34189e32:	4294      	cmp	r4, r2
34189e34:	d002      	beq.n	34189e3c <std+0x48>
34189e36:	33d0      	adds	r3, #208	@ 0xd0
34189e38:	429c      	cmp	r4, r3
34189e3a:	d105      	bne.n	34189e48 <std+0x54>
34189e3c:	f104 0058 	add.w	r0, r4, #88	@ 0x58
34189e40:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189e44:	f000 ba5c 	b.w	3418a300 <__retarget_lock_init_recursive>
34189e48:	bd10      	pop	{r4, pc}
34189e4a:	bf00      	nop
34189e4c:	3418a05d 	.word	0x3418a05d
34189e50:	3418a07f 	.word	0x3418a07f
34189e54:	3418a0b7 	.word	0x3418a0b7
34189e58:	3418a0dd 	.word	0x3418a0dd
34189e5c:	341d86e4 	.word	0x341d86e4

34189e60 <stdio_exit_handler>:
34189e60:	4a02      	ldr	r2, [pc, #8]	@ (34189e6c <stdio_exit_handler+0xc>)
34189e62:	4903      	ldr	r1, [pc, #12]	@ (34189e70 <stdio_exit_handler+0x10>)
34189e64:	4803      	ldr	r0, [pc, #12]	@ (34189e74 <stdio_exit_handler+0x14>)
34189e66:	f000 b86b 	b.w	34189f40 <_fwalk_sglue>
34189e6a:	bf00      	nop
34189e6c:	341d421c 	.word	0x341d421c
34189e70:	3418bb81 	.word	0x3418bb81
34189e74:	341d422c 	.word	0x341d422c

34189e78 <cleanup_stdio>:
34189e78:	6841      	ldr	r1, [r0, #4]
34189e7a:	4b0c      	ldr	r3, [pc, #48]	@ (34189eac <cleanup_stdio+0x34>)
34189e7c:	4299      	cmp	r1, r3
34189e7e:	b510      	push	{r4, lr}
34189e80:	4604      	mov	r4, r0
34189e82:	d001      	beq.n	34189e88 <cleanup_stdio+0x10>
34189e84:	f001 fe7c 	bl	3418bb80 <_fflush_r>
34189e88:	68a1      	ldr	r1, [r4, #8]
34189e8a:	4b09      	ldr	r3, [pc, #36]	@ (34189eb0 <cleanup_stdio+0x38>)
34189e8c:	4299      	cmp	r1, r3
34189e8e:	d002      	beq.n	34189e96 <cleanup_stdio+0x1e>
34189e90:	4620      	mov	r0, r4
34189e92:	f001 fe75 	bl	3418bb80 <_fflush_r>
34189e96:	68e1      	ldr	r1, [r4, #12]
34189e98:	4b06      	ldr	r3, [pc, #24]	@ (34189eb4 <cleanup_stdio+0x3c>)
34189e9a:	4299      	cmp	r1, r3
34189e9c:	d004      	beq.n	34189ea8 <cleanup_stdio+0x30>
34189e9e:	4620      	mov	r0, r4
34189ea0:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189ea4:	f001 be6c 	b.w	3418bb80 <_fflush_r>
34189ea8:	bd10      	pop	{r4, pc}
34189eaa:	bf00      	nop
34189eac:	341d86e4 	.word	0x341d86e4
34189eb0:	341d874c 	.word	0x341d874c
34189eb4:	341d87b4 	.word	0x341d87b4

34189eb8 <global_stdio_init.part.0>:
34189eb8:	4b0c      	ldr	r3, [pc, #48]	@ (34189eec <global_stdio_init.part.0+0x34>)
34189eba:	2104      	movs	r1, #4
34189ebc:	4a0c      	ldr	r2, [pc, #48]	@ (34189ef0 <global_stdio_init.part.0+0x38>)
34189ebe:	480d      	ldr	r0, [pc, #52]	@ (34189ef4 <global_stdio_init.part.0+0x3c>)
34189ec0:	b510      	push	{r4, lr}
34189ec2:	601a      	str	r2, [r3, #0]
34189ec4:	2200      	movs	r2, #0
34189ec6:	f7ff ff95 	bl	34189df4 <std>
34189eca:	4b0a      	ldr	r3, [pc, #40]	@ (34189ef4 <global_stdio_init.part.0+0x3c>)
34189ecc:	2201      	movs	r2, #1
34189ece:	2109      	movs	r1, #9
34189ed0:	461c      	mov	r4, r3
34189ed2:	f103 0068 	add.w	r0, r3, #104	@ 0x68
34189ed6:	f7ff ff8d 	bl	34189df4 <std>
34189eda:	2202      	movs	r2, #2
34189edc:	f104 00d0 	add.w	r0, r4, #208	@ 0xd0
34189ee0:	2112      	movs	r1, #18
34189ee2:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189ee6:	f7ff bf85 	b.w	34189df4 <std>
34189eea:	bf00      	nop
34189eec:	341d881c 	.word	0x341d881c
34189ef0:	34189e61 	.word	0x34189e61
34189ef4:	341d86e4 	.word	0x341d86e4

34189ef8 <__sfp_lock_acquire>:
34189ef8:	4801      	ldr	r0, [pc, #4]	@ (34189f00 <__sfp_lock_acquire+0x8>)
34189efa:	f000 ba02 	b.w	3418a302 <__retarget_lock_acquire_recursive>
34189efe:	bf00      	nop
34189f00:	341d8825 	.word	0x341d8825

34189f04 <__sfp_lock_release>:
34189f04:	4801      	ldr	r0, [pc, #4]	@ (34189f0c <__sfp_lock_release+0x8>)
34189f06:	f000 b9fd 	b.w	3418a304 <__retarget_lock_release_recursive>
34189f0a:	bf00      	nop
34189f0c:	341d8825 	.word	0x341d8825

34189f10 <__sinit>:
34189f10:	b510      	push	{r4, lr}
34189f12:	4604      	mov	r4, r0
34189f14:	f7ff fff0 	bl	34189ef8 <__sfp_lock_acquire>
34189f18:	6a23      	ldr	r3, [r4, #32]
34189f1a:	b11b      	cbz	r3, 34189f24 <__sinit+0x14>
34189f1c:	e8bd 4010 	ldmia.w	sp!, {r4, lr}
34189f20:	f7ff bff0 	b.w	34189f04 <__sfp_lock_release>
34189f24:	4b04      	ldr	r3, [pc, #16]	@ (34189f38 <__sinit+0x28>)
34189f26:	6223      	str	r3, [r4, #32]
34189f28:	4b04      	ldr	r3, [pc, #16]	@ (34189f3c <__sinit+0x2c>)
34189f2a:	681b      	ldr	r3, [r3, #0]
34189f2c:	2b00      	cmp	r3, #0
34189f2e:	d1f5      	bne.n	34189f1c <__sinit+0xc>
34189f30:	f7ff ffc2 	bl	34189eb8 <global_stdio_init.part.0>
34189f34:	e7f2      	b.n	34189f1c <__sinit+0xc>
34189f36:	bf00      	nop
34189f38:	34189e79 	.word	0x34189e79
34189f3c:	341d881c 	.word	0x341d881c

34189f40 <_fwalk_sglue>:
34189f40:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
34189f44:	4607      	mov	r7, r0
34189f46:	4688      	mov	r8, r1
34189f48:	4614      	mov	r4, r2
34189f4a:	2600      	movs	r6, #0
34189f4c:	e9d4 9501 	ldrd	r9, r5, [r4, #4]
34189f50:	f1b9 0901 	subs.w	r9, r9, #1
34189f54:	d505      	bpl.n	34189f62 <_fwalk_sglue+0x22>
34189f56:	6824      	ldr	r4, [r4, #0]
34189f58:	2c00      	cmp	r4, #0
34189f5a:	d1f7      	bne.n	34189f4c <_fwalk_sglue+0xc>
34189f5c:	4630      	mov	r0, r6
34189f5e:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
34189f62:	89ab      	ldrh	r3, [r5, #12]
34189f64:	2b01      	cmp	r3, #1
34189f66:	d907      	bls.n	34189f78 <_fwalk_sglue+0x38>
34189f68:	f9b5 300e 	ldrsh.w	r3, [r5, #14]
34189f6c:	3301      	adds	r3, #1
34189f6e:	d003      	beq.n	34189f78 <_fwalk_sglue+0x38>
34189f70:	4629      	mov	r1, r5
34189f72:	4638      	mov	r0, r7
34189f74:	47c0      	blx	r8
34189f76:	4306      	orrs	r6, r0
34189f78:	3568      	adds	r5, #104	@ 0x68
34189f7a:	e7e9      	b.n	34189f50 <_fwalk_sglue+0x10>

34189f7c <iprintf>:
34189f7c:	b40f      	push	{r0, r1, r2, r3}
34189f7e:	b507      	push	{r0, r1, r2, lr}
34189f80:	4906      	ldr	r1, [pc, #24]	@ (34189f9c <iprintf+0x20>)
34189f82:	ab04      	add	r3, sp, #16
34189f84:	6808      	ldr	r0, [r1, #0]
34189f86:	f853 2b04 	ldr.w	r2, [r3], #4
34189f8a:	6881      	ldr	r1, [r0, #8]
34189f8c:	9301      	str	r3, [sp, #4]
34189f8e:	f001 fc63 	bl	3418b858 <_vfiprintf_r>
34189f92:	b003      	add	sp, #12
34189f94:	f85d eb04 	ldr.w	lr, [sp], #4
34189f98:	b004      	add	sp, #16
34189f9a:	4770      	bx	lr
34189f9c:	341d4228 	.word	0x341d4228

34189fa0 <_puts_r>:
34189fa0:	6a03      	ldr	r3, [r0, #32]
34189fa2:	b570      	push	{r4, r5, r6, lr}
34189fa4:	4605      	mov	r5, r0
34189fa6:	460e      	mov	r6, r1
34189fa8:	6884      	ldr	r4, [r0, #8]
34189faa:	b90b      	cbnz	r3, 34189fb0 <_puts_r+0x10>
34189fac:	f7ff ffb0 	bl	34189f10 <__sinit>
34189fb0:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189fb2:	07db      	lsls	r3, r3, #31
34189fb4:	d405      	bmi.n	34189fc2 <_puts_r+0x22>
34189fb6:	89a3      	ldrh	r3, [r4, #12]
34189fb8:	0598      	lsls	r0, r3, #22
34189fba:	d402      	bmi.n	34189fc2 <_puts_r+0x22>
34189fbc:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189fbe:	f000 f9a0 	bl	3418a302 <__retarget_lock_acquire_recursive>
34189fc2:	89a3      	ldrh	r3, [r4, #12]
34189fc4:	0719      	lsls	r1, r3, #28
34189fc6:	d502      	bpl.n	34189fce <_puts_r+0x2e>
34189fc8:	6923      	ldr	r3, [r4, #16]
34189fca:	2b00      	cmp	r3, #0
34189fcc:	d135      	bne.n	3418a03a <_puts_r+0x9a>
34189fce:	4621      	mov	r1, r4
34189fd0:	4628      	mov	r0, r5
34189fd2:	f000 f8c5 	bl	3418a160 <__swsetup_r>
34189fd6:	b380      	cbz	r0, 3418a03a <_puts_r+0x9a>
34189fd8:	f04f 35ff 	mov.w	r5, #4294967295	@ 0xffffffff
34189fdc:	6e63      	ldr	r3, [r4, #100]	@ 0x64
34189fde:	07da      	lsls	r2, r3, #31
34189fe0:	d405      	bmi.n	34189fee <_puts_r+0x4e>
34189fe2:	89a3      	ldrh	r3, [r4, #12]
34189fe4:	059b      	lsls	r3, r3, #22
34189fe6:	d402      	bmi.n	34189fee <_puts_r+0x4e>
34189fe8:	6da0      	ldr	r0, [r4, #88]	@ 0x58
34189fea:	f000 f98b 	bl	3418a304 <__retarget_lock_release_recursive>
34189fee:	4628      	mov	r0, r5
34189ff0:	bd70      	pop	{r4, r5, r6, pc}
34189ff2:	2b00      	cmp	r3, #0
34189ff4:	da04      	bge.n	3418a000 <_puts_r+0x60>
34189ff6:	69a2      	ldr	r2, [r4, #24]
34189ff8:	4293      	cmp	r3, r2
34189ffa:	db17      	blt.n	3418a02c <_puts_r+0x8c>
34189ffc:	290a      	cmp	r1, #10
34189ffe:	d015      	beq.n	3418a02c <_puts_r+0x8c>
3418a000:	6823      	ldr	r3, [r4, #0]
3418a002:	1c5a      	adds	r2, r3, #1
3418a004:	6022      	str	r2, [r4, #0]
3418a006:	7019      	strb	r1, [r3, #0]
3418a008:	68a3      	ldr	r3, [r4, #8]
3418a00a:	f816 1f01 	ldrb.w	r1, [r6, #1]!
3418a00e:	3b01      	subs	r3, #1
3418a010:	60a3      	str	r3, [r4, #8]
3418a012:	2900      	cmp	r1, #0
3418a014:	d1ed      	bne.n	34189ff2 <_puts_r+0x52>
3418a016:	2b00      	cmp	r3, #0
3418a018:	da11      	bge.n	3418a03e <_puts_r+0x9e>
3418a01a:	4622      	mov	r2, r4
3418a01c:	210a      	movs	r1, #10
3418a01e:	4628      	mov	r0, r5
3418a020:	f000 f860 	bl	3418a0e4 <__swbuf_r>
3418a024:	3001      	adds	r0, #1
3418a026:	d0d7      	beq.n	34189fd8 <_puts_r+0x38>
3418a028:	250a      	movs	r5, #10
3418a02a:	e7d7      	b.n	34189fdc <_puts_r+0x3c>
3418a02c:	4622      	mov	r2, r4
3418a02e:	4628      	mov	r0, r5
3418a030:	f000 f858 	bl	3418a0e4 <__swbuf_r>
3418a034:	3001      	adds	r0, #1
3418a036:	d1e7      	bne.n	3418a008 <_puts_r+0x68>
3418a038:	e7ce      	b.n	34189fd8 <_puts_r+0x38>
3418a03a:	3e01      	subs	r6, #1
3418a03c:	e7e4      	b.n	3418a008 <_puts_r+0x68>
3418a03e:	6823      	ldr	r3, [r4, #0]
3418a040:	1c5a      	adds	r2, r3, #1
3418a042:	6022      	str	r2, [r4, #0]
3418a044:	220a      	movs	r2, #10
3418a046:	701a      	strb	r2, [r3, #0]
3418a048:	e7ee      	b.n	3418a028 <_puts_r+0x88>
	...

3418a04c <puts>:
3418a04c:	4b02      	ldr	r3, [pc, #8]	@ (3418a058 <puts+0xc>)
3418a04e:	4601      	mov	r1, r0
3418a050:	6818      	ldr	r0, [r3, #0]
3418a052:	f7ff bfa5 	b.w	34189fa0 <_puts_r>
3418a056:	bf00      	nop
3418a058:	341d4228 	.word	0x341d4228

3418a05c <__sread>:
3418a05c:	b510      	push	{r4, lr}
3418a05e:	460c      	mov	r4, r1
3418a060:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a064:	f000 f8fe 	bl	3418a264 <_read_r>
3418a068:	2800      	cmp	r0, #0
3418a06a:	bfab      	itete	ge
3418a06c:	6d63      	ldrge	r3, [r4, #84]	@ 0x54
3418a06e:	89a3      	ldrhlt	r3, [r4, #12]
3418a070:	181b      	addge	r3, r3, r0
3418a072:	f423 5380 	biclt.w	r3, r3, #4096	@ 0x1000
3418a076:	bfac      	ite	ge
3418a078:	6563      	strge	r3, [r4, #84]	@ 0x54
3418a07a:	81a3      	strhlt	r3, [r4, #12]
3418a07c:	bd10      	pop	{r4, pc}

3418a07e <__swrite>:
3418a07e:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418a082:	461f      	mov	r7, r3
3418a084:	898b      	ldrh	r3, [r1, #12]
3418a086:	4605      	mov	r5, r0
3418a088:	460c      	mov	r4, r1
3418a08a:	05db      	lsls	r3, r3, #23
3418a08c:	4616      	mov	r6, r2
3418a08e:	d505      	bpl.n	3418a09c <__swrite+0x1e>
3418a090:	2302      	movs	r3, #2
3418a092:	2200      	movs	r2, #0
3418a094:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a098:	f000 f8d2 	bl	3418a240 <_lseek_r>
3418a09c:	89a3      	ldrh	r3, [r4, #12]
3418a09e:	4632      	mov	r2, r6
3418a0a0:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418a0a4:	4628      	mov	r0, r5
3418a0a6:	f423 5380 	bic.w	r3, r3, #4096	@ 0x1000
3418a0aa:	81a3      	strh	r3, [r4, #12]
3418a0ac:	463b      	mov	r3, r7
3418a0ae:	e8bd 41f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, lr}
3418a0b2:	f000 b8e9 	b.w	3418a288 <_write_r>

3418a0b6 <__sseek>:
3418a0b6:	b510      	push	{r4, lr}
3418a0b8:	460c      	mov	r4, r1
3418a0ba:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a0be:	f000 f8bf 	bl	3418a240 <_lseek_r>
3418a0c2:	1c42      	adds	r2, r0, #1
3418a0c4:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a0c8:	bf15      	itete	ne
3418a0ca:	6560      	strne	r0, [r4, #84]	@ 0x54
3418a0cc:	f423 5380 	biceq.w	r3, r3, #4096	@ 0x1000
3418a0d0:	f443 5380 	orrne.w	r3, r3, #4096	@ 0x1000
3418a0d4:	81a3      	strheq	r3, [r4, #12]
3418a0d6:	bf18      	it	ne
3418a0d8:	81a3      	strhne	r3, [r4, #12]
3418a0da:	bd10      	pop	{r4, pc}

3418a0dc <__sclose>:
3418a0dc:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418a0e0:	f000 b89e 	b.w	3418a220 <_close_r>

3418a0e4 <__swbuf_r>:
3418a0e4:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418a0e6:	460e      	mov	r6, r1
3418a0e8:	4614      	mov	r4, r2
3418a0ea:	4605      	mov	r5, r0
3418a0ec:	b118      	cbz	r0, 3418a0f6 <__swbuf_r+0x12>
3418a0ee:	6a03      	ldr	r3, [r0, #32]
3418a0f0:	b90b      	cbnz	r3, 3418a0f6 <__swbuf_r+0x12>
3418a0f2:	f7ff ff0d 	bl	34189f10 <__sinit>
3418a0f6:	69a3      	ldr	r3, [r4, #24]
3418a0f8:	60a3      	str	r3, [r4, #8]
3418a0fa:	89a3      	ldrh	r3, [r4, #12]
3418a0fc:	071a      	lsls	r2, r3, #28
3418a0fe:	d501      	bpl.n	3418a104 <__swbuf_r+0x20>
3418a100:	6923      	ldr	r3, [r4, #16]
3418a102:	b943      	cbnz	r3, 3418a116 <__swbuf_r+0x32>
3418a104:	4621      	mov	r1, r4
3418a106:	4628      	mov	r0, r5
3418a108:	f000 f82a 	bl	3418a160 <__swsetup_r>
3418a10c:	b118      	cbz	r0, 3418a116 <__swbuf_r+0x32>
3418a10e:	f04f 37ff 	mov.w	r7, #4294967295	@ 0xffffffff
3418a112:	4638      	mov	r0, r7
3418a114:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
3418a116:	6823      	ldr	r3, [r4, #0]
3418a118:	b2f6      	uxtb	r6, r6
3418a11a:	6922      	ldr	r2, [r4, #16]
3418a11c:	4637      	mov	r7, r6
3418a11e:	1a98      	subs	r0, r3, r2
3418a120:	6963      	ldr	r3, [r4, #20]
3418a122:	4283      	cmp	r3, r0
3418a124:	dc05      	bgt.n	3418a132 <__swbuf_r+0x4e>
3418a126:	4621      	mov	r1, r4
3418a128:	4628      	mov	r0, r5
3418a12a:	f001 fd29 	bl	3418bb80 <_fflush_r>
3418a12e:	2800      	cmp	r0, #0
3418a130:	d1ed      	bne.n	3418a10e <__swbuf_r+0x2a>
3418a132:	68a3      	ldr	r3, [r4, #8]
3418a134:	3b01      	subs	r3, #1
3418a136:	60a3      	str	r3, [r4, #8]
3418a138:	6823      	ldr	r3, [r4, #0]
3418a13a:	1c5a      	adds	r2, r3, #1
3418a13c:	6022      	str	r2, [r4, #0]
3418a13e:	701e      	strb	r6, [r3, #0]
3418a140:	1c43      	adds	r3, r0, #1
3418a142:	6962      	ldr	r2, [r4, #20]
3418a144:	429a      	cmp	r2, r3
3418a146:	d004      	beq.n	3418a152 <__swbuf_r+0x6e>
3418a148:	89a3      	ldrh	r3, [r4, #12]
3418a14a:	07db      	lsls	r3, r3, #31
3418a14c:	d5e1      	bpl.n	3418a112 <__swbuf_r+0x2e>
3418a14e:	2e0a      	cmp	r6, #10
3418a150:	d1df      	bne.n	3418a112 <__swbuf_r+0x2e>
3418a152:	4621      	mov	r1, r4
3418a154:	4628      	mov	r0, r5
3418a156:	f001 fd13 	bl	3418bb80 <_fflush_r>
3418a15a:	2800      	cmp	r0, #0
3418a15c:	d0d9      	beq.n	3418a112 <__swbuf_r+0x2e>
3418a15e:	e7d6      	b.n	3418a10e <__swbuf_r+0x2a>

3418a160 <__swsetup_r>:
3418a160:	b538      	push	{r3, r4, r5, lr}
3418a162:	4b28      	ldr	r3, [pc, #160]	@ (3418a204 <__swsetup_r+0xa4>)
3418a164:	4605      	mov	r5, r0
3418a166:	460c      	mov	r4, r1
3418a168:	6818      	ldr	r0, [r3, #0]
3418a16a:	b118      	cbz	r0, 3418a174 <__swsetup_r+0x14>
3418a16c:	6a03      	ldr	r3, [r0, #32]
3418a16e:	b90b      	cbnz	r3, 3418a174 <__swsetup_r+0x14>
3418a170:	f7ff fece 	bl	34189f10 <__sinit>
3418a174:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a178:	071a      	lsls	r2, r3, #28
3418a17a:	d421      	bmi.n	3418a1c0 <__swsetup_r+0x60>
3418a17c:	06d8      	lsls	r0, r3, #27
3418a17e:	d407      	bmi.n	3418a190 <__swsetup_r+0x30>
3418a180:	2209      	movs	r2, #9
3418a182:	602a      	str	r2, [r5, #0]
3418a184:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418a188:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418a18c:	81a3      	strh	r3, [r4, #12]
3418a18e:	e030      	b.n	3418a1f2 <__swsetup_r+0x92>
3418a190:	0759      	lsls	r1, r3, #29
3418a192:	d512      	bpl.n	3418a1ba <__swsetup_r+0x5a>
3418a194:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418a196:	b141      	cbz	r1, 3418a1aa <__swsetup_r+0x4a>
3418a198:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418a19c:	4299      	cmp	r1, r3
3418a19e:	d002      	beq.n	3418a1a6 <__swsetup_r+0x46>
3418a1a0:	4628      	mov	r0, r5
3418a1a2:	f000 fea3 	bl	3418aeec <_free_r>
3418a1a6:	2300      	movs	r3, #0
3418a1a8:	6363      	str	r3, [r4, #52]	@ 0x34
3418a1aa:	2200      	movs	r2, #0
3418a1ac:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a1b0:	6062      	str	r2, [r4, #4]
3418a1b2:	f023 0324 	bic.w	r3, r3, #36	@ 0x24
3418a1b6:	6922      	ldr	r2, [r4, #16]
3418a1b8:	6022      	str	r2, [r4, #0]
3418a1ba:	f043 0308 	orr.w	r3, r3, #8
3418a1be:	81a3      	strh	r3, [r4, #12]
3418a1c0:	6922      	ldr	r2, [r4, #16]
3418a1c2:	b93a      	cbnz	r2, 3418a1d4 <__swsetup_r+0x74>
3418a1c4:	059a      	lsls	r2, r3, #22
3418a1c6:	d501      	bpl.n	3418a1cc <__swsetup_r+0x6c>
3418a1c8:	0618      	lsls	r0, r3, #24
3418a1ca:	d503      	bpl.n	3418a1d4 <__swsetup_r+0x74>
3418a1cc:	4621      	mov	r1, r4
3418a1ce:	4628      	mov	r0, r5
3418a1d0:	f001 fd22 	bl	3418bc18 <__smakebuf_r>
3418a1d4:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418a1d8:	f013 0201 	ands.w	r2, r3, #1
3418a1dc:	d00a      	beq.n	3418a1f4 <__swsetup_r+0x94>
3418a1de:	2200      	movs	r2, #0
3418a1e0:	60a2      	str	r2, [r4, #8]
3418a1e2:	6962      	ldr	r2, [r4, #20]
3418a1e4:	4252      	negs	r2, r2
3418a1e6:	61a2      	str	r2, [r4, #24]
3418a1e8:	6922      	ldr	r2, [r4, #16]
3418a1ea:	b942      	cbnz	r2, 3418a1fe <__swsetup_r+0x9e>
3418a1ec:	f013 0080 	ands.w	r0, r3, #128	@ 0x80
3418a1f0:	d1c8      	bne.n	3418a184 <__swsetup_r+0x24>
3418a1f2:	bd38      	pop	{r3, r4, r5, pc}
3418a1f4:	0799      	lsls	r1, r3, #30
3418a1f6:	bf58      	it	pl
3418a1f8:	6962      	ldrpl	r2, [r4, #20]
3418a1fa:	60a2      	str	r2, [r4, #8]
3418a1fc:	e7f4      	b.n	3418a1e8 <__swsetup_r+0x88>
3418a1fe:	2000      	movs	r0, #0
3418a200:	e7f7      	b.n	3418a1f2 <__swsetup_r+0x92>
3418a202:	bf00      	nop
3418a204:	341d4228 	.word	0x341d4228

3418a208 <memset>:
3418a208:	4402      	add	r2, r0
3418a20a:	4603      	mov	r3, r0
3418a20c:	4293      	cmp	r3, r2
3418a20e:	d100      	bne.n	3418a212 <memset+0xa>
3418a210:	4770      	bx	lr
3418a212:	f803 1b01 	strb.w	r1, [r3], #1
3418a216:	e7f9      	b.n	3418a20c <memset+0x4>

3418a218 <_localeconv_r>:
3418a218:	4800      	ldr	r0, [pc, #0]	@ (3418a21c <_localeconv_r+0x4>)
3418a21a:	4770      	bx	lr
3418a21c:	341d4368 	.word	0x341d4368

3418a220 <_close_r>:
3418a220:	b538      	push	{r3, r4, r5, lr}
3418a222:	2300      	movs	r3, #0
3418a224:	4d05      	ldr	r5, [pc, #20]	@ (3418a23c <_close_r+0x1c>)
3418a226:	4604      	mov	r4, r0
3418a228:	4608      	mov	r0, r1
3418a22a:	602b      	str	r3, [r5, #0]
3418a22c:	f7fd ff52 	bl	341880d4 <_close>
3418a230:	1c43      	adds	r3, r0, #1
3418a232:	d102      	bne.n	3418a23a <_close_r+0x1a>
3418a234:	682b      	ldr	r3, [r5, #0]
3418a236:	b103      	cbz	r3, 3418a23a <_close_r+0x1a>
3418a238:	6023      	str	r3, [r4, #0]
3418a23a:	bd38      	pop	{r3, r4, r5, pc}
3418a23c:	341d8820 	.word	0x341d8820

3418a240 <_lseek_r>:
3418a240:	b538      	push	{r3, r4, r5, lr}
3418a242:	4604      	mov	r4, r0
3418a244:	4d06      	ldr	r5, [pc, #24]	@ (3418a260 <_lseek_r+0x20>)
3418a246:	4608      	mov	r0, r1
3418a248:	4611      	mov	r1, r2
3418a24a:	2200      	movs	r2, #0
3418a24c:	602a      	str	r2, [r5, #0]
3418a24e:	461a      	mov	r2, r3
3418a250:	f7fd ff4c 	bl	341880ec <_lseek>
3418a254:	1c43      	adds	r3, r0, #1
3418a256:	d102      	bne.n	3418a25e <_lseek_r+0x1e>
3418a258:	682b      	ldr	r3, [r5, #0]
3418a25a:	b103      	cbz	r3, 3418a25e <_lseek_r+0x1e>
3418a25c:	6023      	str	r3, [r4, #0]
3418a25e:	bd38      	pop	{r3, r4, r5, pc}
3418a260:	341d8820 	.word	0x341d8820

3418a264 <_read_r>:
3418a264:	b538      	push	{r3, r4, r5, lr}
3418a266:	4604      	mov	r4, r0
3418a268:	4d06      	ldr	r5, [pc, #24]	@ (3418a284 <_read_r+0x20>)
3418a26a:	4608      	mov	r0, r1
3418a26c:	4611      	mov	r1, r2
3418a26e:	2200      	movs	r2, #0
3418a270:	602a      	str	r2, [r5, #0]
3418a272:	461a      	mov	r2, r3
3418a274:	f7fd ff12 	bl	3418809c <_read>
3418a278:	1c43      	adds	r3, r0, #1
3418a27a:	d102      	bne.n	3418a282 <_read_r+0x1e>
3418a27c:	682b      	ldr	r3, [r5, #0]
3418a27e:	b103      	cbz	r3, 3418a282 <_read_r+0x1e>
3418a280:	6023      	str	r3, [r4, #0]
3418a282:	bd38      	pop	{r3, r4, r5, pc}
3418a284:	341d8820 	.word	0x341d8820

3418a288 <_write_r>:
3418a288:	b538      	push	{r3, r4, r5, lr}
3418a28a:	4604      	mov	r4, r0
3418a28c:	4d06      	ldr	r5, [pc, #24]	@ (3418a2a8 <_write_r+0x20>)
3418a28e:	4608      	mov	r0, r1
3418a290:	4611      	mov	r1, r2
3418a292:	2200      	movs	r2, #0
3418a294:	602a      	str	r2, [r5, #0]
3418a296:	461a      	mov	r2, r3
3418a298:	f7fd ff0e 	bl	341880b8 <_write>
3418a29c:	1c43      	adds	r3, r0, #1
3418a29e:	d102      	bne.n	3418a2a6 <_write_r+0x1e>
3418a2a0:	682b      	ldr	r3, [r5, #0]
3418a2a2:	b103      	cbz	r3, 3418a2a6 <_write_r+0x1e>
3418a2a4:	6023      	str	r3, [r4, #0]
3418a2a6:	bd38      	pop	{r3, r4, r5, pc}
3418a2a8:	341d8820 	.word	0x341d8820

3418a2ac <__errno>:
3418a2ac:	4b01      	ldr	r3, [pc, #4]	@ (3418a2b4 <__errno+0x8>)
3418a2ae:	6818      	ldr	r0, [r3, #0]
3418a2b0:	4770      	bx	lr
3418a2b2:	bf00      	nop
3418a2b4:	341d4228 	.word	0x341d4228

3418a2b8 <__libc_init_array>:
3418a2b8:	b570      	push	{r4, r5, r6, lr}
3418a2ba:	4b0d      	ldr	r3, [pc, #52]	@ (3418a2f0 <__libc_init_array+0x38>)
3418a2bc:	2600      	movs	r6, #0
3418a2be:	4d0d      	ldr	r5, [pc, #52]	@ (3418a2f4 <__libc_init_array+0x3c>)
3418a2c0:	1b5b      	subs	r3, r3, r5
3418a2c2:	109c      	asrs	r4, r3, #2
3418a2c4:	42a6      	cmp	r6, r4
3418a2c6:	d109      	bne.n	3418a2dc <__libc_init_array+0x24>
3418a2c8:	4d0b      	ldr	r5, [pc, #44]	@ (3418a2f8 <__libc_init_array+0x40>)
3418a2ca:	f001 fdc1 	bl	3418be50 <_init>
3418a2ce:	4b0b      	ldr	r3, [pc, #44]	@ (3418a2fc <__libc_init_array+0x44>)
3418a2d0:	2600      	movs	r6, #0
3418a2d2:	1b5b      	subs	r3, r3, r5
3418a2d4:	109c      	asrs	r4, r3, #2
3418a2d6:	42a6      	cmp	r6, r4
3418a2d8:	d105      	bne.n	3418a2e6 <__libc_init_array+0x2e>
3418a2da:	bd70      	pop	{r4, r5, r6, pc}
3418a2dc:	f855 3b04 	ldr.w	r3, [r5], #4
3418a2e0:	3601      	adds	r6, #1
3418a2e2:	4798      	blx	r3
3418a2e4:	e7ee      	b.n	3418a2c4 <__libc_init_array+0xc>
3418a2e6:	f855 3b04 	ldr.w	r3, [r5], #4
3418a2ea:	3601      	adds	r6, #1
3418a2ec:	4798      	blx	r3
3418a2ee:	e7f2      	b.n	3418a2d6 <__libc_init_array+0x1e>
3418a2f0:	3418c3fc 	.word	0x3418c3fc
3418a2f4:	3418c3fc 	.word	0x3418c3fc
3418a2f8:	3418c3fc 	.word	0x3418c3fc
3418a2fc:	3418c400 	.word	0x3418c400

3418a300 <__retarget_lock_init_recursive>:
3418a300:	4770      	bx	lr

3418a302 <__retarget_lock_acquire_recursive>:
3418a302:	4770      	bx	lr

3418a304 <__retarget_lock_release_recursive>:
3418a304:	4770      	bx	lr

3418a306 <memchr>:
3418a306:	b2c9      	uxtb	r1, r1
3418a308:	4603      	mov	r3, r0
3418a30a:	4402      	add	r2, r0
3418a30c:	b510      	push	{r4, lr}
3418a30e:	4293      	cmp	r3, r2
3418a310:	4618      	mov	r0, r3
3418a312:	d101      	bne.n	3418a318 <memchr+0x12>
3418a314:	2000      	movs	r0, #0
3418a316:	e003      	b.n	3418a320 <memchr+0x1a>
3418a318:	7804      	ldrb	r4, [r0, #0]
3418a31a:	3301      	adds	r3, #1
3418a31c:	428c      	cmp	r4, r1
3418a31e:	d1f6      	bne.n	3418a30e <memchr+0x8>
3418a320:	bd10      	pop	{r4, pc}

3418a322 <memcpy>:
3418a322:	440a      	add	r2, r1
3418a324:	1e43      	subs	r3, r0, #1
3418a326:	4291      	cmp	r1, r2
3418a328:	d100      	bne.n	3418a32c <memcpy+0xa>
3418a32a:	4770      	bx	lr
3418a32c:	b510      	push	{r4, lr}
3418a32e:	f811 4b01 	ldrb.w	r4, [r1], #1
3418a332:	4291      	cmp	r1, r2
3418a334:	f803 4f01 	strb.w	r4, [r3, #1]!
3418a338:	d1f9      	bne.n	3418a32e <memcpy+0xc>
3418a33a:	bd10      	pop	{r4, pc}

3418a33c <quorem>:
3418a33c:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418a340:	6903      	ldr	r3, [r0, #16]
3418a342:	4607      	mov	r7, r0
3418a344:	690c      	ldr	r4, [r1, #16]
3418a346:	42a3      	cmp	r3, r4
3418a348:	f2c0 8083 	blt.w	3418a452 <quorem+0x116>
3418a34c:	3c01      	subs	r4, #1
3418a34e:	f100 0514 	add.w	r5, r0, #20
3418a352:	f101 0814 	add.w	r8, r1, #20
3418a356:	00a3      	lsls	r3, r4, #2
3418a358:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418a35c:	eb08 0984 	add.w	r9, r8, r4, lsl #2
3418a360:	9300      	str	r3, [sp, #0]
3418a362:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418a366:	9301      	str	r3, [sp, #4]
3418a368:	f858 3024 	ldr.w	r3, [r8, r4, lsl #2]
3418a36c:	3301      	adds	r3, #1
3418a36e:	429a      	cmp	r2, r3
3418a370:	fbb2 f6f3 	udiv	r6, r2, r3
3418a374:	d331      	bcc.n	3418a3da <quorem+0x9e>
3418a376:	f04f 0a00 	mov.w	sl, #0
3418a37a:	46c4      	mov	ip, r8
3418a37c:	46ae      	mov	lr, r5
3418a37e:	46d3      	mov	fp, sl
3418a380:	f85c 3b04 	ldr.w	r3, [ip], #4
3418a384:	b298      	uxth	r0, r3
3418a386:	45e1      	cmp	r9, ip
3418a388:	ea4f 4313 	mov.w	r3, r3, lsr #16
3418a38c:	fb06 a000 	mla	r0, r6, r0, sl
3418a390:	ea4f 4210 	mov.w	r2, r0, lsr #16
3418a394:	b280      	uxth	r0, r0
3418a396:	fb06 2303 	mla	r3, r6, r3, r2
3418a39a:	f8de 2000 	ldr.w	r2, [lr]
3418a39e:	b292      	uxth	r2, r2
3418a3a0:	ea4f 4a13 	mov.w	sl, r3, lsr #16
3418a3a4:	eba2 0200 	sub.w	r2, r2, r0
3418a3a8:	b29b      	uxth	r3, r3
3418a3aa:	f8de 0000 	ldr.w	r0, [lr]
3418a3ae:	445a      	add	r2, fp
3418a3b0:	ebc3 4322 	rsb	r3, r3, r2, asr #16
3418a3b4:	b292      	uxth	r2, r2
3418a3b6:	eb03 4310 	add.w	r3, r3, r0, lsr #16
3418a3ba:	ea42 4203 	orr.w	r2, r2, r3, lsl #16
3418a3be:	ea4f 4b23 	mov.w	fp, r3, asr #16
3418a3c2:	f84e 2b04 	str.w	r2, [lr], #4
3418a3c6:	d2db      	bcs.n	3418a380 <quorem+0x44>
3418a3c8:	9b00      	ldr	r3, [sp, #0]
3418a3ca:	58eb      	ldr	r3, [r5, r3]
3418a3cc:	b92b      	cbnz	r3, 3418a3da <quorem+0x9e>
3418a3ce:	9b01      	ldr	r3, [sp, #4]
3418a3d0:	3b04      	subs	r3, #4
3418a3d2:	429d      	cmp	r5, r3
3418a3d4:	461a      	mov	r2, r3
3418a3d6:	d330      	bcc.n	3418a43a <quorem+0xfe>
3418a3d8:	613c      	str	r4, [r7, #16]
3418a3da:	4638      	mov	r0, r7
3418a3dc:	f001 f902 	bl	3418b5e4 <__mcmp>
3418a3e0:	2800      	cmp	r0, #0
3418a3e2:	db26      	blt.n	3418a432 <quorem+0xf6>
3418a3e4:	4629      	mov	r1, r5
3418a3e6:	2000      	movs	r0, #0
3418a3e8:	f858 2b04 	ldr.w	r2, [r8], #4
3418a3ec:	f8d1 c000 	ldr.w	ip, [r1]
3418a3f0:	fa1f fe82 	uxth.w	lr, r2
3418a3f4:	45c1      	cmp	r9, r8
3418a3f6:	fa1f f38c 	uxth.w	r3, ip
3418a3fa:	ea4f 4212 	mov.w	r2, r2, lsr #16
3418a3fe:	eba3 030e 	sub.w	r3, r3, lr
3418a402:	4403      	add	r3, r0
3418a404:	ebc2 4223 	rsb	r2, r2, r3, asr #16
3418a408:	b29b      	uxth	r3, r3
3418a40a:	eb02 421c 	add.w	r2, r2, ip, lsr #16
3418a40e:	ea43 4302 	orr.w	r3, r3, r2, lsl #16
3418a412:	ea4f 4022 	mov.w	r0, r2, asr #16
3418a416:	f841 3b04 	str.w	r3, [r1], #4
3418a41a:	d2e5      	bcs.n	3418a3e8 <quorem+0xac>
3418a41c:	f855 2024 	ldr.w	r2, [r5, r4, lsl #2]
3418a420:	eb05 0384 	add.w	r3, r5, r4, lsl #2
3418a424:	b922      	cbnz	r2, 3418a430 <quorem+0xf4>
3418a426:	3b04      	subs	r3, #4
3418a428:	429d      	cmp	r5, r3
3418a42a:	461a      	mov	r2, r3
3418a42c:	d30b      	bcc.n	3418a446 <quorem+0x10a>
3418a42e:	613c      	str	r4, [r7, #16]
3418a430:	3601      	adds	r6, #1
3418a432:	4630      	mov	r0, r6
3418a434:	b003      	add	sp, #12
3418a436:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418a43a:	6812      	ldr	r2, [r2, #0]
3418a43c:	3b04      	subs	r3, #4
3418a43e:	2a00      	cmp	r2, #0
3418a440:	d1ca      	bne.n	3418a3d8 <quorem+0x9c>
3418a442:	3c01      	subs	r4, #1
3418a444:	e7c5      	b.n	3418a3d2 <quorem+0x96>
3418a446:	6812      	ldr	r2, [r2, #0]
3418a448:	3b04      	subs	r3, #4
3418a44a:	2a00      	cmp	r2, #0
3418a44c:	d1ef      	bne.n	3418a42e <quorem+0xf2>
3418a44e:	3c01      	subs	r4, #1
3418a450:	e7ea      	b.n	3418a428 <quorem+0xec>
3418a452:	2000      	movs	r0, #0
3418a454:	e7ee      	b.n	3418a434 <quorem+0xf8>
	...

3418a458 <_dtoa_r>:
3418a458:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418a45c:	ed2d 8b02 	vpush	{d8}
3418a460:	b091      	sub	sp, #68	@ 0x44
3418a462:	4681      	mov	r9, r0
3418a464:	9207      	str	r2, [sp, #28]
3418a466:	69c2      	ldr	r2, [r0, #28]
3418a468:	9e1c      	ldr	r6, [sp, #112]	@ 0x70
3418a46a:	9105      	str	r1, [sp, #20]
3418a46c:	930d      	str	r3, [sp, #52]	@ 0x34
3418a46e:	ec55 4b10 	vmov	r4, r5, d0
3418a472:	ed8d 0b08 	vstr	d0, [sp, #32]
3418a476:	b982      	cbnz	r2, 3418a49a <_dtoa_r+0x42>
3418a478:	2010      	movs	r0, #16
3418a47a:	f000 fd81 	bl	3418af80 <malloc>
3418a47e:	4602      	mov	r2, r0
3418a480:	f8c9 001c 	str.w	r0, [r9, #28]
3418a484:	b920      	cbnz	r0, 3418a490 <_dtoa_r+0x38>
3418a486:	4b9e      	ldr	r3, [pc, #632]	@ (3418a700 <_dtoa_r+0x2a8>)
3418a488:	21ef      	movs	r1, #239	@ 0xef
3418a48a:	489e      	ldr	r0, [pc, #632]	@ (3418a704 <_dtoa_r+0x2ac>)
3418a48c:	f001 fc30 	bl	3418bcf0 <__assert_func>
3418a490:	2300      	movs	r3, #0
3418a492:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418a496:	6003      	str	r3, [r0, #0]
3418a498:	60c3      	str	r3, [r0, #12]
3418a49a:	6811      	ldr	r1, [r2, #0]
3418a49c:	b159      	cbz	r1, 3418a4b6 <_dtoa_r+0x5e>
3418a49e:	6852      	ldr	r2, [r2, #4]
3418a4a0:	2301      	movs	r3, #1
3418a4a2:	4648      	mov	r0, r9
3418a4a4:	4093      	lsls	r3, r2
3418a4a6:	604a      	str	r2, [r1, #4]
3418a4a8:	608b      	str	r3, [r1, #8]
3418a4aa:	f000 fe5d 	bl	3418b168 <_Bfree>
3418a4ae:	f8d9 301c 	ldr.w	r3, [r9, #28]
3418a4b2:	2200      	movs	r2, #0
3418a4b4:	601a      	str	r2, [r3, #0]
3418a4b6:	1e2f      	subs	r7, r5, #0
3418a4b8:	bfb7      	itett	lt
3418a4ba:	2301      	movlt	r3, #1
3418a4bc:	2300      	movge	r3, #0
3418a4be:	f027 4700 	biclt.w	r7, r7, #2147483648	@ 0x80000000
3418a4c2:	6033      	strlt	r3, [r6, #0]
3418a4c4:	bfa8      	it	ge
3418a4c6:	6033      	strge	r3, [r6, #0]
3418a4c8:	4b8f      	ldr	r3, [pc, #572]	@ (3418a708 <_dtoa_r+0x2b0>)
3418a4ca:	bfb8      	it	lt
3418a4cc:	9709      	strlt	r7, [sp, #36]	@ 0x24
3418a4ce:	43bb      	bics	r3, r7
3418a4d0:	d110      	bne.n	3418a4f4 <_dtoa_r+0x9c>
3418a4d2:	f3c7 0713 	ubfx	r7, r7, #0, #20
3418a4d6:	f242 730f 	movw	r3, #9999	@ 0x270f
3418a4da:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a4dc:	4327      	orrs	r7, r4
3418a4de:	6013      	str	r3, [r2, #0]
3418a4e0:	f000 84d3 	beq.w	3418ae8a <_dtoa_r+0xa32>
3418a4e4:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a4e6:	4f89      	ldr	r7, [pc, #548]	@ (3418a70c <_dtoa_r+0x2b4>)
3418a4e8:	2b00      	cmp	r3, #0
3418a4ea:	f000 84d5 	beq.w	3418ae98 <_dtoa_r+0xa40>
3418a4ee:	1cfb      	adds	r3, r7, #3
3418a4f0:	f000 bcd0 	b.w	3418ae94 <_dtoa_r+0xa3c>
3418a4f4:	ed9d 8b08 	vldr	d8, [sp, #32]
3418a4f8:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418a4fc:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a500:	d10a      	bne.n	3418a518 <_dtoa_r+0xc0>
3418a502:	2301      	movs	r3, #1
3418a504:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a506:	6013      	str	r3, [r2, #0]
3418a508:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a50a:	b113      	cbz	r3, 3418a512 <_dtoa_r+0xba>
3418a50c:	4b80      	ldr	r3, [pc, #512]	@ (3418a710 <_dtoa_r+0x2b8>)
3418a50e:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418a510:	6013      	str	r3, [r2, #0]
3418a512:	4f80      	ldr	r7, [pc, #512]	@ (3418a714 <_dtoa_r+0x2bc>)
3418a514:	f000 bcc0 	b.w	3418ae98 <_dtoa_r+0xa40>
3418a518:	aa0e      	add	r2, sp, #56	@ 0x38
3418a51a:	eeb0 0b48 	vmov.f64	d0, d8
3418a51e:	a90f      	add	r1, sp, #60	@ 0x3c
3418a520:	4648      	mov	r0, r9
3418a522:	f001 f917 	bl	3418b754 <__d2b>
3418a526:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418a528:	0d3b      	lsrs	r3, r7, #20
3418a52a:	9001      	str	r0, [sp, #4]
3418a52c:	d046      	beq.n	3418a5bc <_dtoa_r+0x164>
3418a52e:	ee18 1a90 	vmov	r1, s17
3418a532:	eeb0 7b48 	vmov.f64	d7, d8
3418a536:	f2a3 33ff 	subw	r3, r3, #1023	@ 0x3ff
3418a53a:	2000      	movs	r0, #0
3418a53c:	f3c1 0113 	ubfx	r1, r1, #0, #20
3418a540:	f041 517f 	orr.w	r1, r1, #1069547520	@ 0x3fc00000
3418a544:	f441 1140 	orr.w	r1, r1, #3145728	@ 0x300000
3418a548:	eeb7 6b08 	vmov.f64	d6, #120	@ 0x3fc00000  1.5
3418a54c:	ee07 1a90 	vmov	s15, r1
3418a550:	900b      	str	r0, [sp, #44]	@ 0x2c
3418a552:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a556:	ed9f 5b64 	vldr	d5, [pc, #400]	@ 3418a6e8 <_dtoa_r+0x290>
3418a55a:	ed9f 6b65 	vldr	d6, [pc, #404]	@ 3418a6f0 <_dtoa_r+0x298>
3418a55e:	eea7 6b05 	vfma.f64	d6, d7, d5
3418a562:	ee07 3a90 	vmov	s15, r3
3418a566:	eeb8 4be7 	vcvt.f64.s32	d4, s15
3418a56a:	ed9f 5b63 	vldr	d5, [pc, #396]	@ 3418a6f8 <_dtoa_r+0x2a0>
3418a56e:	eeb0 7b46 	vmov.f64	d7, d6
3418a572:	eea4 7b05 	vfma.f64	d7, d4, d5
3418a576:	eeb5 7bc0 	vcmpe.f64	d7, #0.0
3418a57a:	eefd 6bc7 	vcvt.s32.f64	s13, d7
3418a57e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a582:	ee16 8a90 	vmov	r8, s13
3418a586:	d508      	bpl.n	3418a59a <_dtoa_r+0x142>
3418a588:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a58c:	eeb4 6b47 	vcmp.f64	d6, d7
3418a590:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a594:	bf18      	it	ne
3418a596:	f108 38ff 	addne.w	r8, r8, #4294967295	@ 0xffffffff
3418a59a:	f1b8 0f16 	cmp.w	r8, #22
3418a59e:	d82d      	bhi.n	3418a5fc <_dtoa_r+0x1a4>
3418a5a0:	495d      	ldr	r1, [pc, #372]	@ (3418a718 <_dtoa_r+0x2c0>)
3418a5a2:	eb01 01c8 	add.w	r1, r1, r8, lsl #3
3418a5a6:	ed91 7b00 	vldr	d7, [r1]
3418a5aa:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a5ae:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a5b2:	d501      	bpl.n	3418a5b8 <_dtoa_r+0x160>
3418a5b4:	f108 38ff 	add.w	r8, r8, #4294967295	@ 0xffffffff
3418a5b8:	2100      	movs	r1, #0
3418a5ba:	e020      	b.n	3418a5fe <_dtoa_r+0x1a6>
3418a5bc:	9b0f      	ldr	r3, [sp, #60]	@ 0x3c
3418a5be:	2001      	movs	r0, #1
3418a5c0:	4413      	add	r3, r2
3418a5c2:	f203 4132 	addw	r1, r3, #1074	@ 0x432
3418a5c6:	2920      	cmp	r1, #32
3418a5c8:	bfc9      	itett	gt
3418a5ca:	f1c1 0140 	rsbgt	r1, r1, #64	@ 0x40
3418a5ce:	f1c1 0120 	rsble	r1, r1, #32
3418a5d2:	408f      	lslgt	r7, r1
3418a5d4:	f203 4112 	addwgt	r1, r3, #1042	@ 0x412
3418a5d8:	bfd8      	it	le
3418a5da:	fa04 f101 	lslle.w	r1, r4, r1
3418a5de:	f103 33ff 	add.w	r3, r3, #4294967295	@ 0xffffffff
3418a5e2:	bfc4      	itt	gt
3418a5e4:	fa24 f101 	lsrgt.w	r1, r4, r1
3418a5e8:	4339      	orrgt	r1, r7
3418a5ea:	ee07 1a90 	vmov	s15, r1
3418a5ee:	eeb8 7b67 	vcvt.f64.u32	d7, s15
3418a5f2:	ee17 1a90 	vmov	r1, s15
3418a5f6:	f1a1 71f8 	sub.w	r1, r1, #32505856	@ 0x1f00000
3418a5fa:	e7a5      	b.n	3418a548 <_dtoa_r+0xf0>
3418a5fc:	2101      	movs	r1, #1
3418a5fe:	1ad2      	subs	r2, r2, r3
3418a600:	910c      	str	r1, [sp, #48]	@ 0x30
3418a602:	1e53      	subs	r3, r2, #1
3418a604:	9304      	str	r3, [sp, #16]
3418a606:	bf49      	itett	mi
3418a608:	f1c2 0301 	rsbmi	r3, r2, #1
3418a60c:	2300      	movpl	r3, #0
3418a60e:	9302      	strmi	r3, [sp, #8]
3418a610:	2300      	movmi	r3, #0
3418a612:	bf54      	ite	pl
3418a614:	9302      	strpl	r3, [sp, #8]
3418a616:	9304      	strmi	r3, [sp, #16]
3418a618:	f1b8 0f00 	cmp.w	r8, #0
3418a61c:	db16      	blt.n	3418a64c <_dtoa_r+0x1f4>
3418a61e:	9b04      	ldr	r3, [sp, #16]
3418a620:	f8cd 8028 	str.w	r8, [sp, #40]	@ 0x28
3418a624:	4443      	add	r3, r8
3418a626:	9304      	str	r3, [sp, #16]
3418a628:	2300      	movs	r3, #0
3418a62a:	9a05      	ldr	r2, [sp, #20]
3418a62c:	2a09      	cmp	r2, #9
3418a62e:	d843      	bhi.n	3418a6b8 <_dtoa_r+0x260>
3418a630:	2a05      	cmp	r2, #5
3418a632:	bfc5      	ittet	gt
3418a634:	3a04      	subgt	r2, #4
3418a636:	2400      	movgt	r4, #0
3418a638:	2401      	movle	r4, #1
3418a63a:	9205      	strgt	r2, [sp, #20]
3418a63c:	9a05      	ldr	r2, [sp, #20]
3418a63e:	3a02      	subs	r2, #2
3418a640:	2a03      	cmp	r2, #3
3418a642:	d844      	bhi.n	3418a6ce <_dtoa_r+0x276>
3418a644:	e8df f002 	tbb	[pc, r2]
3418a648:	0b173634 	.word	0x0b173634
3418a64c:	9b02      	ldr	r3, [sp, #8]
3418a64e:	2200      	movs	r2, #0
3418a650:	eba3 0308 	sub.w	r3, r3, r8
3418a654:	920a      	str	r2, [sp, #40]	@ 0x28
3418a656:	9302      	str	r3, [sp, #8]
3418a658:	f1c8 0300 	rsb	r3, r8, #0
3418a65c:	e7e5      	b.n	3418a62a <_dtoa_r+0x1d2>
3418a65e:	2201      	movs	r2, #1
3418a660:	9206      	str	r2, [sp, #24]
3418a662:	9a07      	ldr	r2, [sp, #28]
3418a664:	eb08 0b02 	add.w	fp, r8, r2
3418a668:	f10b 0a01 	add.w	sl, fp, #1
3418a66c:	4652      	mov	r2, sl
3418a66e:	2a01      	cmp	r2, #1
3418a670:	bfb8      	it	lt
3418a672:	2201      	movlt	r2, #1
3418a674:	e006      	b.n	3418a684 <_dtoa_r+0x22c>
3418a676:	2201      	movs	r2, #1
3418a678:	9206      	str	r2, [sp, #24]
3418a67a:	9a07      	ldr	r2, [sp, #28]
3418a67c:	2a00      	cmp	r2, #0
3418a67e:	dd29      	ble.n	3418a6d4 <_dtoa_r+0x27c>
3418a680:	4693      	mov	fp, r2
3418a682:	4692      	mov	sl, r2
3418a684:	f8d9 501c 	ldr.w	r5, [r9, #28]
3418a688:	2100      	movs	r1, #0
3418a68a:	2004      	movs	r0, #4
3418a68c:	f100 0614 	add.w	r6, r0, #20
3418a690:	4296      	cmp	r6, r2
3418a692:	d926      	bls.n	3418a6e2 <_dtoa_r+0x28a>
3418a694:	4648      	mov	r0, r9
3418a696:	6069      	str	r1, [r5, #4]
3418a698:	9303      	str	r3, [sp, #12]
3418a69a:	f000 fd27 	bl	3418b0ec <_Balloc>
3418a69e:	9b03      	ldr	r3, [sp, #12]
3418a6a0:	4607      	mov	r7, r0
3418a6a2:	2800      	cmp	r0, #0
3418a6a4:	d13c      	bne.n	3418a720 <_dtoa_r+0x2c8>
3418a6a6:	4b1d      	ldr	r3, [pc, #116]	@ (3418a71c <_dtoa_r+0x2c4>)
3418a6a8:	4602      	mov	r2, r0
3418a6aa:	f240 11af 	movw	r1, #431	@ 0x1af
3418a6ae:	e6ec      	b.n	3418a48a <_dtoa_r+0x32>
3418a6b0:	2200      	movs	r2, #0
3418a6b2:	e7e1      	b.n	3418a678 <_dtoa_r+0x220>
3418a6b4:	2200      	movs	r2, #0
3418a6b6:	e7d3      	b.n	3418a660 <_dtoa_r+0x208>
3418a6b8:	2401      	movs	r4, #1
3418a6ba:	2200      	movs	r2, #0
3418a6bc:	e9cd 2405 	strd	r2, r4, [sp, #20]
3418a6c0:	f04f 3bff 	mov.w	fp, #4294967295	@ 0xffffffff
3418a6c4:	2100      	movs	r1, #0
3418a6c6:	2212      	movs	r2, #18
3418a6c8:	46da      	mov	sl, fp
3418a6ca:	9107      	str	r1, [sp, #28]
3418a6cc:	e7da      	b.n	3418a684 <_dtoa_r+0x22c>
3418a6ce:	2201      	movs	r2, #1
3418a6d0:	9206      	str	r2, [sp, #24]
3418a6d2:	e7f5      	b.n	3418a6c0 <_dtoa_r+0x268>
3418a6d4:	f04f 0b01 	mov.w	fp, #1
3418a6d8:	46da      	mov	sl, fp
3418a6da:	465a      	mov	r2, fp
3418a6dc:	f8cd b01c 	str.w	fp, [sp, #28]
3418a6e0:	e7d0      	b.n	3418a684 <_dtoa_r+0x22c>
3418a6e2:	3101      	adds	r1, #1
3418a6e4:	0040      	lsls	r0, r0, #1
3418a6e6:	e7d1      	b.n	3418a68c <_dtoa_r+0x234>
3418a6e8:	636f4361 	.word	0x636f4361
3418a6ec:	3fd287a7 	.word	0x3fd287a7
3418a6f0:	8b60c8b3 	.word	0x8b60c8b3
3418a6f4:	3fc68a28 	.word	0x3fc68a28
3418a6f8:	509f79fb 	.word	0x509f79fb
3418a6fc:	3fd34413 	.word	0x3fd34413
3418a700:	3418c0c1 	.word	0x3418c0c1
3418a704:	3418c0d8 	.word	0x3418c0d8
3418a708:	7ff00000 	.word	0x7ff00000
3418a70c:	3418c0bd 	.word	0x3418c0bd
3418a710:	3418c091 	.word	0x3418c091
3418a714:	3418c090 	.word	0x3418c090
3418a718:	3418c228 	.word	0x3418c228
3418a71c:	3418c130 	.word	0x3418c130
3418a720:	f8d9 201c 	ldr.w	r2, [r9, #28]
3418a724:	f1ba 0f0e 	cmp.w	sl, #14
3418a728:	6010      	str	r0, [r2, #0]
3418a72a:	d860      	bhi.n	3418a7ee <_dtoa_r+0x396>
3418a72c:	2c00      	cmp	r4, #0
3418a72e:	d05e      	beq.n	3418a7ee <_dtoa_r+0x396>
3418a730:	f1b8 0f00 	cmp.w	r8, #0
3418a734:	f340 80a5 	ble.w	3418a882 <_dtoa_r+0x42a>
3418a738:	f008 010f 	and.w	r1, r8, #15
3418a73c:	4abd      	ldr	r2, [pc, #756]	@ (3418aa34 <_dtoa_r+0x5dc>)
3418a73e:	f418 7f80 	tst.w	r8, #256	@ 0x100
3418a742:	eb02 02c1 	add.w	r2, r2, r1, lsl #3
3418a746:	ea4f 1128 	mov.w	r1, r8, asr #4
3418a74a:	ed92 6b00 	vldr	d6, [r2]
3418a74e:	f000 808a 	beq.w	3418a866 <_dtoa_r+0x40e>
3418a752:	4ab9      	ldr	r2, [pc, #740]	@ (3418aa38 <_dtoa_r+0x5e0>)
3418a754:	f001 010f 	and.w	r1, r1, #15
3418a758:	ed92 7b08 	vldr	d7, [r2, #32]
3418a75c:	2203      	movs	r2, #3
3418a75e:	ee88 5b07 	vdiv.f64	d5, d8, d7
3418a762:	48b5      	ldr	r0, [pc, #724]	@ (3418aa38 <_dtoa_r+0x5e0>)
3418a764:	2900      	cmp	r1, #0
3418a766:	f040 8082 	bne.w	3418a86e <_dtoa_r+0x416>
3418a76a:	ee85 7b06 	vdiv.f64	d7, d5, d6
3418a76e:	990c      	ldr	r1, [sp, #48]	@ 0x30
3418a770:	2900      	cmp	r1, #0
3418a772:	f000 80ac 	beq.w	3418a8ce <_dtoa_r+0x476>
3418a776:	eeb7 6b00 	vmov.f64	d6, #112	@ 0x3f800000  1.0
3418a77a:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a77e:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a782:	f140 80a4 	bpl.w	3418a8ce <_dtoa_r+0x476>
3418a786:	f1ba 0f00 	cmp.w	sl, #0
3418a78a:	f000 80a0 	beq.w	3418a8ce <_dtoa_r+0x476>
3418a78e:	f1bb 0f00 	cmp.w	fp, #0
3418a792:	dd2c      	ble.n	3418a7ee <_dtoa_r+0x396>
3418a794:	eeb2 6b04 	vmov.f64	d6, #36	@ 0x41200000  10.0
3418a798:	f108 31ff 	add.w	r1, r8, #4294967295	@ 0xffffffff
3418a79c:	3201      	adds	r2, #1
3418a79e:	465e      	mov	r6, fp
3418a7a0:	9103      	str	r1, [sp, #12]
3418a7a2:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a7a6:	ee06 2a90 	vmov	s13, r2
3418a7aa:	eeb1 5b0c 	vmov.f64	d5, #28	@ 0x40e00000  7.0
3418a7ae:	eeb8 6be6 	vcvt.f64.s32	d6, s13
3418a7b2:	eea6 5b07 	vfma.f64	d5, d6, d7
3418a7b6:	ee15 2a90 	vmov	r2, s11
3418a7ba:	ec51 0b15 	vmov	r0, r1, d5
3418a7be:	f1a2 7150 	sub.w	r1, r2, #54525952	@ 0x3400000
3418a7c2:	ec41 0b16 	vmov	d6, r0, r1
3418a7c6:	2e00      	cmp	r6, #0
3418a7c8:	f040 8085 	bne.w	3418a8d6 <_dtoa_r+0x47e>
3418a7cc:	eeb1 5b04 	vmov.f64	d5, #20	@ 0x40a00000  5.0
3418a7d0:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a7d4:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a7d8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a7dc:	f300 8263 	bgt.w	3418aca6 <_dtoa_r+0x84e>
3418a7e0:	eeb1 6b46 	vneg.f64	d6, d6
3418a7e4:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a7e8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a7ec:	d41f      	bmi.n	3418a82e <_dtoa_r+0x3d6>
3418a7ee:	9a0f      	ldr	r2, [sp, #60]	@ 0x3c
3418a7f0:	2a00      	cmp	r2, #0
3418a7f2:	f2c0 8123 	blt.w	3418aa3c <_dtoa_r+0x5e4>
3418a7f6:	f1b8 0f0e 	cmp.w	r8, #14
3418a7fa:	f300 811f 	bgt.w	3418aa3c <_dtoa_r+0x5e4>
3418a7fe:	4b8d      	ldr	r3, [pc, #564]	@ (3418aa34 <_dtoa_r+0x5dc>)
3418a800:	eb03 03c8 	add.w	r3, r3, r8, lsl #3
3418a804:	ed93 7b00 	vldr	d7, [r3]
3418a808:	9b07      	ldr	r3, [sp, #28]
3418a80a:	2b00      	cmp	r3, #0
3418a80c:	f280 80c5 	bge.w	3418a99a <_dtoa_r+0x542>
3418a810:	f1ba 0f00 	cmp.w	sl, #0
3418a814:	f300 80c1 	bgt.w	3418a99a <_dtoa_r+0x542>
3418a818:	d109      	bne.n	3418a82e <_dtoa_r+0x3d6>
3418a81a:	eeb1 6b04 	vmov.f64	d6, #20	@ 0x40a00000  5.0
3418a81e:	ee27 7b06 	vmul.f64	d7, d7, d6
3418a822:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a826:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a82a:	f200 8239 	bhi.w	3418aca0 <_dtoa_r+0x848>
3418a82e:	2600      	movs	r6, #0
3418a830:	4634      	mov	r4, r6
3418a832:	9b07      	ldr	r3, [sp, #28]
3418a834:	463d      	mov	r5, r7
3418a836:	43db      	mvns	r3, r3
3418a838:	9303      	str	r3, [sp, #12]
3418a83a:	46a0      	mov	r8, r4
3418a83c:	2400      	movs	r4, #0
3418a83e:	4631      	mov	r1, r6
3418a840:	4648      	mov	r0, r9
3418a842:	f000 fc91 	bl	3418b168 <_Bfree>
3418a846:	f1b8 0f00 	cmp.w	r8, #0
3418a84a:	f000 80a0 	beq.w	3418a98e <_dtoa_r+0x536>
3418a84e:	b12c      	cbz	r4, 3418a85c <_dtoa_r+0x404>
3418a850:	4544      	cmp	r4, r8
3418a852:	d003      	beq.n	3418a85c <_dtoa_r+0x404>
3418a854:	4621      	mov	r1, r4
3418a856:	4648      	mov	r0, r9
3418a858:	f000 fc86 	bl	3418b168 <_Bfree>
3418a85c:	4641      	mov	r1, r8
3418a85e:	4648      	mov	r0, r9
3418a860:	f000 fc82 	bl	3418b168 <_Bfree>
3418a864:	e093      	b.n	3418a98e <_dtoa_r+0x536>
3418a866:	eeb0 5b48 	vmov.f64	d5, d8
3418a86a:	2202      	movs	r2, #2
3418a86c:	e779      	b.n	3418a762 <_dtoa_r+0x30a>
3418a86e:	07ce      	lsls	r6, r1, #31
3418a870:	d504      	bpl.n	3418a87c <_dtoa_r+0x424>
3418a872:	3201      	adds	r2, #1
3418a874:	ed90 7b00 	vldr	d7, [r0]
3418a878:	ee26 6b07 	vmul.f64	d6, d6, d7
3418a87c:	1049      	asrs	r1, r1, #1
3418a87e:	3008      	adds	r0, #8
3418a880:	e770      	b.n	3418a764 <_dtoa_r+0x30c>
3418a882:	d020      	beq.n	3418a8c6 <_dtoa_r+0x46e>
3418a884:	f1c8 0100 	rsb	r1, r8, #0
3418a888:	4a6a      	ldr	r2, [pc, #424]	@ (3418aa34 <_dtoa_r+0x5dc>)
3418a88a:	2400      	movs	r4, #0
3418a88c:	f001 000f 	and.w	r0, r1, #15
3418a890:	1109      	asrs	r1, r1, #4
3418a892:	eb02 02c0 	add.w	r2, r2, r0, lsl #3
3418a896:	4868      	ldr	r0, [pc, #416]	@ (3418aa38 <_dtoa_r+0x5e0>)
3418a898:	ed92 7b00 	vldr	d7, [r2]
3418a89c:	2202      	movs	r2, #2
3418a89e:	ee28 7b07 	vmul.f64	d7, d8, d7
3418a8a2:	eeb0 6b47 	vmov.f64	d6, d7
3418a8a6:	b919      	cbnz	r1, 3418a8b0 <_dtoa_r+0x458>
3418a8a8:	2c00      	cmp	r4, #0
3418a8aa:	fe07 7b06 	vseleq.f64	d7, d7, d6
3418a8ae:	e75e      	b.n	3418a76e <_dtoa_r+0x316>
3418a8b0:	07cd      	lsls	r5, r1, #31
3418a8b2:	d505      	bpl.n	3418a8c0 <_dtoa_r+0x468>
3418a8b4:	3201      	adds	r2, #1
3418a8b6:	2401      	movs	r4, #1
3418a8b8:	ed90 5b00 	vldr	d5, [r0]
3418a8bc:	ee26 6b05 	vmul.f64	d6, d6, d5
3418a8c0:	1049      	asrs	r1, r1, #1
3418a8c2:	3008      	adds	r0, #8
3418a8c4:	e7ef      	b.n	3418a8a6 <_dtoa_r+0x44e>
3418a8c6:	eeb0 7b48 	vmov.f64	d7, d8
3418a8ca:	2202      	movs	r2, #2
3418a8cc:	e74f      	b.n	3418a76e <_dtoa_r+0x316>
3418a8ce:	4656      	mov	r6, sl
3418a8d0:	f8cd 800c 	str.w	r8, [sp, #12]
3418a8d4:	e767      	b.n	3418a7a6 <_dtoa_r+0x34e>
3418a8d6:	4a57      	ldr	r2, [pc, #348]	@ (3418aa34 <_dtoa_r+0x5dc>)
3418a8d8:	19b9      	adds	r1, r7, r6
3418a8da:	eb02 02c6 	add.w	r2, r2, r6, lsl #3
3418a8de:	ed12 4b02 	vldr	d4, [r2, #-8]
3418a8e2:	9a06      	ldr	r2, [sp, #24]
3418a8e4:	b34a      	cbz	r2, 3418a93a <_dtoa_r+0x4e2>
3418a8e6:	eeb6 3b00 	vmov.f64	d3, #96	@ 0x3f000000  0.5
3418a8ea:	463d      	mov	r5, r7
3418a8ec:	eeb7 2b00 	vmov.f64	d2, #112	@ 0x3f800000  1.0
3418a8f0:	ee83 5b04 	vdiv.f64	d5, d3, d4
3418a8f4:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a8f8:	ee35 6b46 	vsub.f64	d6, d5, d6
3418a8fc:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a900:	eeb8 5be4 	vcvt.f64.s32	d5, s9
3418a904:	ee14 2a90 	vmov	r2, s9
3418a908:	3230      	adds	r2, #48	@ 0x30
3418a90a:	ee37 7b45 	vsub.f64	d7, d7, d5
3418a90e:	f805 2b01 	strb.w	r2, [r5], #1
3418a912:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a916:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a91a:	d438      	bmi.n	3418a98e <_dtoa_r+0x536>
3418a91c:	ee32 5b47 	vsub.f64	d5, d2, d7
3418a920:	eeb4 5bc6 	vcmpe.f64	d5, d6
3418a924:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a928:	d46c      	bmi.n	3418aa04 <_dtoa_r+0x5ac>
3418a92a:	428d      	cmp	r5, r1
3418a92c:	f43f af5f 	beq.w	3418a7ee <_dtoa_r+0x396>
3418a930:	ee26 6b03 	vmul.f64	d6, d6, d3
3418a934:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a938:	e7e0      	b.n	3418a8fc <_dtoa_r+0x4a4>
3418a93a:	ee24 5b06 	vmul.f64	d5, d4, d6
3418a93e:	4638      	mov	r0, r7
3418a940:	eeb2 3b04 	vmov.f64	d3, #36	@ 0x41200000  10.0
3418a944:	eefd 4bc7 	vcvt.s32.f64	s9, d7
3418a948:	ee14 2a90 	vmov	r2, s9
3418a94c:	eeb8 6be4 	vcvt.f64.s32	d6, s9
3418a950:	3230      	adds	r2, #48	@ 0x30
3418a952:	ee37 7b46 	vsub.f64	d7, d7, d6
3418a956:	f800 2b01 	strb.w	r2, [r0], #1
3418a95a:	4288      	cmp	r0, r1
3418a95c:	d11a      	bne.n	3418a994 <_dtoa_r+0x53c>
3418a95e:	eeb6 6b00 	vmov.f64	d6, #96	@ 0x3f000000  0.5
3418a962:	19bd      	adds	r5, r7, r6
3418a964:	ee35 4b06 	vadd.f64	d4, d5, d6
3418a968:	eeb4 7bc4 	vcmpe.f64	d7, d4
3418a96c:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a970:	dc48      	bgt.n	3418aa04 <_dtoa_r+0x5ac>
3418a972:	ee36 6b45 	vsub.f64	d6, d6, d5
3418a976:	eeb4 7bc6 	vcmpe.f64	d7, d6
3418a97a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a97e:	f57f af36 	bpl.w	3418a7ee <_dtoa_r+0x396>
3418a982:	462b      	mov	r3, r5
3418a984:	f815 2d01 	ldrb.w	r2, [r5, #-1]!
3418a988:	2a30      	cmp	r2, #48	@ 0x30
3418a98a:	d0fa      	beq.n	3418a982 <_dtoa_r+0x52a>
3418a98c:	461d      	mov	r5, r3
3418a98e:	f8dd 800c 	ldr.w	r8, [sp, #12]
3418a992:	e025      	b.n	3418a9e0 <_dtoa_r+0x588>
3418a994:	ee27 7b03 	vmul.f64	d7, d7, d3
3418a998:	e7d4      	b.n	3418a944 <_dtoa_r+0x4ec>
3418a99a:	eeb2 5b04 	vmov.f64	d5, #36	@ 0x41200000  10.0
3418a99e:	463d      	mov	r5, r7
3418a9a0:	ee88 6b07 	vdiv.f64	d6, d8, d7
3418a9a4:	eebd 6bc6 	vcvt.s32.f64	s12, d6
3418a9a8:	ee16 3a10 	vmov	r3, s12
3418a9ac:	eeb8 4bc6 	vcvt.f64.s32	d4, s12
3418a9b0:	3330      	adds	r3, #48	@ 0x30
3418a9b2:	eea4 8b47 	vfms.f64	d8, d4, d7
3418a9b6:	f805 3b01 	strb.w	r3, [r5], #1
3418a9ba:	1beb      	subs	r3, r5, r7
3418a9bc:	459a      	cmp	sl, r3
3418a9be:	d130      	bne.n	3418aa22 <_dtoa_r+0x5ca>
3418a9c0:	ee38 8b08 	vadd.f64	d8, d8, d8
3418a9c4:	eeb4 8bc7 	vcmpe.f64	d8, d7
3418a9c8:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a9cc:	dc18      	bgt.n	3418aa00 <_dtoa_r+0x5a8>
3418a9ce:	eeb4 8b47 	vcmp.f64	d8, d7
3418a9d2:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418a9d6:	d103      	bne.n	3418a9e0 <_dtoa_r+0x588>
3418a9d8:	ee16 3a10 	vmov	r3, s12
3418a9dc:	07db      	lsls	r3, r3, #31
3418a9de:	d40f      	bmi.n	3418aa00 <_dtoa_r+0x5a8>
3418a9e0:	9901      	ldr	r1, [sp, #4]
3418a9e2:	4648      	mov	r0, r9
3418a9e4:	f000 fbc0 	bl	3418b168 <_Bfree>
3418a9e8:	2300      	movs	r3, #0
3418a9ea:	9a0d      	ldr	r2, [sp, #52]	@ 0x34
3418a9ec:	702b      	strb	r3, [r5, #0]
3418a9ee:	f108 0301 	add.w	r3, r8, #1
3418a9f2:	6013      	str	r3, [r2, #0]
3418a9f4:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418a9f6:	2b00      	cmp	r3, #0
3418a9f8:	f000 824e 	beq.w	3418ae98 <_dtoa_r+0xa40>
3418a9fc:	601d      	str	r5, [r3, #0]
3418a9fe:	e24b      	b.n	3418ae98 <_dtoa_r+0xa40>
3418aa00:	f8cd 800c 	str.w	r8, [sp, #12]
3418aa04:	462b      	mov	r3, r5
3418aa06:	461d      	mov	r5, r3
3418aa08:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418aa0c:	2a39      	cmp	r2, #57	@ 0x39
3418aa0e:	d105      	bne.n	3418aa1c <_dtoa_r+0x5c4>
3418aa10:	429f      	cmp	r7, r3
3418aa12:	d1f8      	bne.n	3418aa06 <_dtoa_r+0x5ae>
3418aa14:	9a03      	ldr	r2, [sp, #12]
3418aa16:	3201      	adds	r2, #1
3418aa18:	9203      	str	r2, [sp, #12]
3418aa1a:	2230      	movs	r2, #48	@ 0x30
3418aa1c:	3201      	adds	r2, #1
3418aa1e:	701a      	strb	r2, [r3, #0]
3418aa20:	e7b5      	b.n	3418a98e <_dtoa_r+0x536>
3418aa22:	ee28 8b05 	vmul.f64	d8, d8, d5
3418aa26:	eeb5 8b40 	vcmp.f64	d8, #0.0
3418aa2a:	eef1 fa10 	vmrs	APSR_nzcv, fpscr
3418aa2e:	d1b7      	bne.n	3418a9a0 <_dtoa_r+0x548>
3418aa30:	e7d6      	b.n	3418a9e0 <_dtoa_r+0x588>
3418aa32:	bf00      	nop
3418aa34:	3418c228 	.word	0x3418c228
3418aa38:	3418c200 	.word	0x3418c200
3418aa3c:	9906      	ldr	r1, [sp, #24]
3418aa3e:	2900      	cmp	r1, #0
3418aa40:	f000 80ea 	beq.w	3418ac18 <_dtoa_r+0x7c0>
3418aa44:	9905      	ldr	r1, [sp, #20]
3418aa46:	2901      	cmp	r1, #1
3418aa48:	f300 80cc 	bgt.w	3418abe4 <_dtoa_r+0x78c>
3418aa4c:	990b      	ldr	r1, [sp, #44]	@ 0x2c
3418aa4e:	2900      	cmp	r1, #0
3418aa50:	f000 80c4 	beq.w	3418abdc <_dtoa_r+0x784>
3418aa54:	f202 4233 	addw	r2, r2, #1075	@ 0x433
3418aa58:	461e      	mov	r6, r3
3418aa5a:	9d02      	ldr	r5, [sp, #8]
3418aa5c:	9303      	str	r3, [sp, #12]
3418aa5e:	2101      	movs	r1, #1
3418aa60:	9b02      	ldr	r3, [sp, #8]
3418aa62:	4648      	mov	r0, r9
3418aa64:	4413      	add	r3, r2
3418aa66:	9302      	str	r3, [sp, #8]
3418aa68:	9b04      	ldr	r3, [sp, #16]
3418aa6a:	4413      	add	r3, r2
3418aa6c:	9304      	str	r3, [sp, #16]
3418aa6e:	f000 fc31 	bl	3418b2d4 <__i2b>
3418aa72:	9b03      	ldr	r3, [sp, #12]
3418aa74:	4604      	mov	r4, r0
3418aa76:	b165      	cbz	r5, 3418aa92 <_dtoa_r+0x63a>
3418aa78:	9a04      	ldr	r2, [sp, #16]
3418aa7a:	2a00      	cmp	r2, #0
3418aa7c:	dd09      	ble.n	3418aa92 <_dtoa_r+0x63a>
3418aa7e:	42aa      	cmp	r2, r5
3418aa80:	9902      	ldr	r1, [sp, #8]
3418aa82:	bfa8      	it	ge
3418aa84:	462a      	movge	r2, r5
3418aa86:	1a89      	subs	r1, r1, r2
3418aa88:	1aad      	subs	r5, r5, r2
3418aa8a:	9102      	str	r1, [sp, #8]
3418aa8c:	9904      	ldr	r1, [sp, #16]
3418aa8e:	1a8a      	subs	r2, r1, r2
3418aa90:	9204      	str	r2, [sp, #16]
3418aa92:	b30b      	cbz	r3, 3418aad8 <_dtoa_r+0x680>
3418aa94:	9a06      	ldr	r2, [sp, #24]
3418aa96:	2a00      	cmp	r2, #0
3418aa98:	f000 80c5 	beq.w	3418ac26 <_dtoa_r+0x7ce>
3418aa9c:	2e00      	cmp	r6, #0
3418aa9e:	f000 80bf 	beq.w	3418ac20 <_dtoa_r+0x7c8>
3418aaa2:	4621      	mov	r1, r4
3418aaa4:	4632      	mov	r2, r6
3418aaa6:	4648      	mov	r0, r9
3418aaa8:	930b      	str	r3, [sp, #44]	@ 0x2c
3418aaaa:	f000 fcd3 	bl	3418b454 <__pow5mult>
3418aaae:	9a01      	ldr	r2, [sp, #4]
3418aab0:	4601      	mov	r1, r0
3418aab2:	4604      	mov	r4, r0
3418aab4:	4648      	mov	r0, r9
3418aab6:	f000 fc23 	bl	3418b300 <__multiply>
3418aaba:	9901      	ldr	r1, [sp, #4]
3418aabc:	9003      	str	r0, [sp, #12]
3418aabe:	4648      	mov	r0, r9
3418aac0:	f000 fb52 	bl	3418b168 <_Bfree>
3418aac4:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418aac6:	1b9b      	subs	r3, r3, r6
3418aac8:	f000 80b0 	beq.w	3418ac2c <_dtoa_r+0x7d4>
3418aacc:	461a      	mov	r2, r3
3418aace:	9903      	ldr	r1, [sp, #12]
3418aad0:	4648      	mov	r0, r9
3418aad2:	f000 fcbf 	bl	3418b454 <__pow5mult>
3418aad6:	9001      	str	r0, [sp, #4]
3418aad8:	2101      	movs	r1, #1
3418aada:	4648      	mov	r0, r9
3418aadc:	f000 fbfa 	bl	3418b2d4 <__i2b>
3418aae0:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418aae2:	4606      	mov	r6, r0
3418aae4:	2b00      	cmp	r3, #0
3418aae6:	f000 81dd 	beq.w	3418aea4 <_dtoa_r+0xa4c>
3418aaea:	461a      	mov	r2, r3
3418aaec:	4601      	mov	r1, r0
3418aaee:	4648      	mov	r0, r9
3418aaf0:	f000 fcb0 	bl	3418b454 <__pow5mult>
3418aaf4:	9b05      	ldr	r3, [sp, #20]
3418aaf6:	4606      	mov	r6, r0
3418aaf8:	2b01      	cmp	r3, #1
3418aafa:	f300 80a0 	bgt.w	3418ac3e <_dtoa_r+0x7e6>
3418aafe:	9b08      	ldr	r3, [sp, #32]
3418ab00:	2b00      	cmp	r3, #0
3418ab02:	f040 8096 	bne.w	3418ac32 <_dtoa_r+0x7da>
3418ab06:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418ab08:	f3c3 0213 	ubfx	r2, r3, #0, #20
3418ab0c:	2a00      	cmp	r2, #0
3418ab0e:	f040 8092 	bne.w	3418ac36 <_dtoa_r+0x7de>
3418ab12:	f023 4200 	bic.w	r2, r3, #2147483648	@ 0x80000000
3418ab16:	0d12      	lsrs	r2, r2, #20
3418ab18:	0512      	lsls	r2, r2, #20
3418ab1a:	2a00      	cmp	r2, #0
3418ab1c:	f000 808d 	beq.w	3418ac3a <_dtoa_r+0x7e2>
3418ab20:	9b02      	ldr	r3, [sp, #8]
3418ab22:	3301      	adds	r3, #1
3418ab24:	9302      	str	r3, [sp, #8]
3418ab26:	9b04      	ldr	r3, [sp, #16]
3418ab28:	3301      	adds	r3, #1
3418ab2a:	9304      	str	r3, [sp, #16]
3418ab2c:	2301      	movs	r3, #1
3418ab2e:	930b      	str	r3, [sp, #44]	@ 0x2c
3418ab30:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418ab32:	2b00      	cmp	r3, #0
3418ab34:	f000 81bc 	beq.w	3418aeb0 <_dtoa_r+0xa58>
3418ab38:	6932      	ldr	r2, [r6, #16]
3418ab3a:	eb06 0282 	add.w	r2, r6, r2, lsl #2
3418ab3e:	6910      	ldr	r0, [r2, #16]
3418ab40:	f000 fb7c 	bl	3418b23c <__hi0bits>
3418ab44:	f1c0 0020 	rsb	r0, r0, #32
3418ab48:	9b04      	ldr	r3, [sp, #16]
3418ab4a:	4418      	add	r0, r3
3418ab4c:	f010 001f 	ands.w	r0, r0, #31
3418ab50:	f000 8081 	beq.w	3418ac56 <_dtoa_r+0x7fe>
3418ab54:	f1c0 0220 	rsb	r2, r0, #32
3418ab58:	2a04      	cmp	r2, #4
3418ab5a:	dd73      	ble.n	3418ac44 <_dtoa_r+0x7ec>
3418ab5c:	f1c0 001c 	rsb	r0, r0, #28
3418ab60:	9b02      	ldr	r3, [sp, #8]
3418ab62:	4403      	add	r3, r0
3418ab64:	4405      	add	r5, r0
3418ab66:	9302      	str	r3, [sp, #8]
3418ab68:	9b04      	ldr	r3, [sp, #16]
3418ab6a:	4403      	add	r3, r0
3418ab6c:	9304      	str	r3, [sp, #16]
3418ab6e:	9b02      	ldr	r3, [sp, #8]
3418ab70:	2b00      	cmp	r3, #0
3418ab72:	dd05      	ble.n	3418ab80 <_dtoa_r+0x728>
3418ab74:	461a      	mov	r2, r3
3418ab76:	9901      	ldr	r1, [sp, #4]
3418ab78:	4648      	mov	r0, r9
3418ab7a:	f000 fcc7 	bl	3418b50c <__lshift>
3418ab7e:	9001      	str	r0, [sp, #4]
3418ab80:	9b04      	ldr	r3, [sp, #16]
3418ab82:	2b00      	cmp	r3, #0
3418ab84:	dd05      	ble.n	3418ab92 <_dtoa_r+0x73a>
3418ab86:	4631      	mov	r1, r6
3418ab88:	461a      	mov	r2, r3
3418ab8a:	4648      	mov	r0, r9
3418ab8c:	f000 fcbe 	bl	3418b50c <__lshift>
3418ab90:	4606      	mov	r6, r0
3418ab92:	9b0c      	ldr	r3, [sp, #48]	@ 0x30
3418ab94:	2b00      	cmp	r3, #0
3418ab96:	d060      	beq.n	3418ac5a <_dtoa_r+0x802>
3418ab98:	4631      	mov	r1, r6
3418ab9a:	9801      	ldr	r0, [sp, #4]
3418ab9c:	f000 fd22 	bl	3418b5e4 <__mcmp>
3418aba0:	2800      	cmp	r0, #0
3418aba2:	da5a      	bge.n	3418ac5a <_dtoa_r+0x802>
3418aba4:	f108 33ff 	add.w	r3, r8, #4294967295	@ 0xffffffff
3418aba8:	220a      	movs	r2, #10
3418abaa:	9901      	ldr	r1, [sp, #4]
3418abac:	4648      	mov	r0, r9
3418abae:	9303      	str	r3, [sp, #12]
3418abb0:	2300      	movs	r3, #0
3418abb2:	f000 fafb 	bl	3418b1ac <__multadd>
3418abb6:	9b06      	ldr	r3, [sp, #24]
3418abb8:	9001      	str	r0, [sp, #4]
3418abba:	2b00      	cmp	r3, #0
3418abbc:	f000 817a 	beq.w	3418aeb4 <_dtoa_r+0xa5c>
3418abc0:	4621      	mov	r1, r4
3418abc2:	2300      	movs	r3, #0
3418abc4:	220a      	movs	r2, #10
3418abc6:	4648      	mov	r0, r9
3418abc8:	f000 faf0 	bl	3418b1ac <__multadd>
3418abcc:	f1bb 0f00 	cmp.w	fp, #0
3418abd0:	4604      	mov	r4, r0
3418abd2:	dc6e      	bgt.n	3418acb2 <_dtoa_r+0x85a>
3418abd4:	9b05      	ldr	r3, [sp, #20]
3418abd6:	2b02      	cmp	r3, #2
3418abd8:	dc48      	bgt.n	3418ac6c <_dtoa_r+0x814>
3418abda:	e06a      	b.n	3418acb2 <_dtoa_r+0x85a>
3418abdc:	9a0e      	ldr	r2, [sp, #56]	@ 0x38
3418abde:	f1c2 0236 	rsb	r2, r2, #54	@ 0x36
3418abe2:	e739      	b.n	3418aa58 <_dtoa_r+0x600>
3418abe4:	f10a 36ff 	add.w	r6, sl, #4294967295	@ 0xffffffff
3418abe8:	42b3      	cmp	r3, r6
3418abea:	db07      	blt.n	3418abfc <_dtoa_r+0x7a4>
3418abec:	f1ba 0f00 	cmp.w	sl, #0
3418abf0:	eba3 0606 	sub.w	r6, r3, r6
3418abf4:	db0b      	blt.n	3418ac0e <_dtoa_r+0x7b6>
3418abf6:	9d02      	ldr	r5, [sp, #8]
3418abf8:	4652      	mov	r2, sl
3418abfa:	e72f      	b.n	3418aa5c <_dtoa_r+0x604>
3418abfc:	1af2      	subs	r2, r6, r3
3418abfe:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418ac00:	9d02      	ldr	r5, [sp, #8]
3418ac02:	4413      	add	r3, r2
3418ac04:	4652      	mov	r2, sl
3418ac06:	930a      	str	r3, [sp, #40]	@ 0x28
3418ac08:	4633      	mov	r3, r6
3418ac0a:	2600      	movs	r6, #0
3418ac0c:	e726      	b.n	3418aa5c <_dtoa_r+0x604>
3418ac0e:	9a02      	ldr	r2, [sp, #8]
3418ac10:	eba2 050a 	sub.w	r5, r2, sl
3418ac14:	2200      	movs	r2, #0
3418ac16:	e721      	b.n	3418aa5c <_dtoa_r+0x604>
3418ac18:	461e      	mov	r6, r3
3418ac1a:	9d02      	ldr	r5, [sp, #8]
3418ac1c:	9c06      	ldr	r4, [sp, #24]
3418ac1e:	e72a      	b.n	3418aa76 <_dtoa_r+0x61e>
3418ac20:	9a01      	ldr	r2, [sp, #4]
3418ac22:	9203      	str	r2, [sp, #12]
3418ac24:	e752      	b.n	3418aacc <_dtoa_r+0x674>
3418ac26:	461a      	mov	r2, r3
3418ac28:	9901      	ldr	r1, [sp, #4]
3418ac2a:	e751      	b.n	3418aad0 <_dtoa_r+0x678>
3418ac2c:	9b03      	ldr	r3, [sp, #12]
3418ac2e:	9301      	str	r3, [sp, #4]
3418ac30:	e752      	b.n	3418aad8 <_dtoa_r+0x680>
3418ac32:	2300      	movs	r3, #0
3418ac34:	e77b      	b.n	3418ab2e <_dtoa_r+0x6d6>
3418ac36:	9b08      	ldr	r3, [sp, #32]
3418ac38:	e779      	b.n	3418ab2e <_dtoa_r+0x6d6>
3418ac3a:	920b      	str	r2, [sp, #44]	@ 0x2c
3418ac3c:	e778      	b.n	3418ab30 <_dtoa_r+0x6d8>
3418ac3e:	2300      	movs	r3, #0
3418ac40:	930b      	str	r3, [sp, #44]	@ 0x2c
3418ac42:	e779      	b.n	3418ab38 <_dtoa_r+0x6e0>
3418ac44:	d093      	beq.n	3418ab6e <_dtoa_r+0x716>
3418ac46:	321c      	adds	r2, #28
3418ac48:	9b02      	ldr	r3, [sp, #8]
3418ac4a:	4413      	add	r3, r2
3418ac4c:	4415      	add	r5, r2
3418ac4e:	9302      	str	r3, [sp, #8]
3418ac50:	9b04      	ldr	r3, [sp, #16]
3418ac52:	4413      	add	r3, r2
3418ac54:	e78a      	b.n	3418ab6c <_dtoa_r+0x714>
3418ac56:	4602      	mov	r2, r0
3418ac58:	e7f5      	b.n	3418ac46 <_dtoa_r+0x7ee>
3418ac5a:	f1ba 0f00 	cmp.w	sl, #0
3418ac5e:	46d3      	mov	fp, sl
3418ac60:	f8cd 800c 	str.w	r8, [sp, #12]
3418ac64:	dc21      	bgt.n	3418acaa <_dtoa_r+0x852>
3418ac66:	9b05      	ldr	r3, [sp, #20]
3418ac68:	2b02      	cmp	r3, #2
3418ac6a:	dd1e      	ble.n	3418acaa <_dtoa_r+0x852>
3418ac6c:	f1bb 0f00 	cmp.w	fp, #0
3418ac70:	f47f addf 	bne.w	3418a832 <_dtoa_r+0x3da>
3418ac74:	4631      	mov	r1, r6
3418ac76:	465b      	mov	r3, fp
3418ac78:	2205      	movs	r2, #5
3418ac7a:	4648      	mov	r0, r9
3418ac7c:	f000 fa96 	bl	3418b1ac <__multadd>
3418ac80:	4601      	mov	r1, r0
3418ac82:	4606      	mov	r6, r0
3418ac84:	9801      	ldr	r0, [sp, #4]
3418ac86:	f000 fcad 	bl	3418b5e4 <__mcmp>
3418ac8a:	2800      	cmp	r0, #0
3418ac8c:	f77f add1 	ble.w	3418a832 <_dtoa_r+0x3da>
3418ac90:	2331      	movs	r3, #49	@ 0x31
3418ac92:	463d      	mov	r5, r7
3418ac94:	f805 3b01 	strb.w	r3, [r5], #1
3418ac98:	9b03      	ldr	r3, [sp, #12]
3418ac9a:	3301      	adds	r3, #1
3418ac9c:	9303      	str	r3, [sp, #12]
3418ac9e:	e5cc      	b.n	3418a83a <_dtoa_r+0x3e2>
3418aca0:	4656      	mov	r6, sl
3418aca2:	f8cd 800c 	str.w	r8, [sp, #12]
3418aca6:	4634      	mov	r4, r6
3418aca8:	e7f2      	b.n	3418ac90 <_dtoa_r+0x838>
3418acaa:	9b06      	ldr	r3, [sp, #24]
3418acac:	2b00      	cmp	r3, #0
3418acae:	f000 8105 	beq.w	3418aebc <_dtoa_r+0xa64>
3418acb2:	2d00      	cmp	r5, #0
3418acb4:	dd05      	ble.n	3418acc2 <_dtoa_r+0x86a>
3418acb6:	4621      	mov	r1, r4
3418acb8:	462a      	mov	r2, r5
3418acba:	4648      	mov	r0, r9
3418acbc:	f000 fc26 	bl	3418b50c <__lshift>
3418acc0:	4604      	mov	r4, r0
3418acc2:	9b0b      	ldr	r3, [sp, #44]	@ 0x2c
3418acc4:	2b00      	cmp	r3, #0
3418acc6:	d057      	beq.n	3418ad78 <_dtoa_r+0x920>
3418acc8:	6861      	ldr	r1, [r4, #4]
3418acca:	4648      	mov	r0, r9
3418accc:	f000 fa0e 	bl	3418b0ec <_Balloc>
3418acd0:	4605      	mov	r5, r0
3418acd2:	b928      	cbnz	r0, 3418ace0 <_dtoa_r+0x888>
3418acd4:	4b83      	ldr	r3, [pc, #524]	@ (3418aee4 <_dtoa_r+0xa8c>)
3418acd6:	4602      	mov	r2, r0
3418acd8:	f240 21ef 	movw	r1, #751	@ 0x2ef
3418acdc:	f7ff bbd5 	b.w	3418a48a <_dtoa_r+0x32>
3418ace0:	6922      	ldr	r2, [r4, #16]
3418ace2:	f104 010c 	add.w	r1, r4, #12
3418ace6:	300c      	adds	r0, #12
3418ace8:	3202      	adds	r2, #2
3418acea:	0092      	lsls	r2, r2, #2
3418acec:	f7ff fb19 	bl	3418a322 <memcpy>
3418acf0:	2201      	movs	r2, #1
3418acf2:	4629      	mov	r1, r5
3418acf4:	4648      	mov	r0, r9
3418acf6:	f000 fc09 	bl	3418b50c <__lshift>
3418acfa:	4680      	mov	r8, r0
3418acfc:	1c7b      	adds	r3, r7, #1
3418acfe:	9302      	str	r3, [sp, #8]
3418ad00:	eb07 030b 	add.w	r3, r7, fp
3418ad04:	930a      	str	r3, [sp, #40]	@ 0x28
3418ad06:	9b08      	ldr	r3, [sp, #32]
3418ad08:	f003 0301 	and.w	r3, r3, #1
3418ad0c:	9307      	str	r3, [sp, #28]
3418ad0e:	9b02      	ldr	r3, [sp, #8]
3418ad10:	4631      	mov	r1, r6
3418ad12:	9801      	ldr	r0, [sp, #4]
3418ad14:	f103 3bff 	add.w	fp, r3, #4294967295	@ 0xffffffff
3418ad18:	f7ff fb10 	bl	3418a33c <quorem>
3418ad1c:	4621      	mov	r1, r4
3418ad1e:	9004      	str	r0, [sp, #16]
3418ad20:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418ad24:	9801      	ldr	r0, [sp, #4]
3418ad26:	f000 fc5d 	bl	3418b5e4 <__mcmp>
3418ad2a:	4642      	mov	r2, r8
3418ad2c:	9006      	str	r0, [sp, #24]
3418ad2e:	4631      	mov	r1, r6
3418ad30:	4648      	mov	r0, r9
3418ad32:	f000 fc73 	bl	3418b61c <__mdiff>
3418ad36:	68c2      	ldr	r2, [r0, #12]
3418ad38:	4605      	mov	r5, r0
3418ad3a:	b9fa      	cbnz	r2, 3418ad7c <_dtoa_r+0x924>
3418ad3c:	4601      	mov	r1, r0
3418ad3e:	9801      	ldr	r0, [sp, #4]
3418ad40:	f000 fc50 	bl	3418b5e4 <__mcmp>
3418ad44:	4602      	mov	r2, r0
3418ad46:	4629      	mov	r1, r5
3418ad48:	4648      	mov	r0, r9
3418ad4a:	9208      	str	r2, [sp, #32]
3418ad4c:	f000 fa0c 	bl	3418b168 <_Bfree>
3418ad50:	9b05      	ldr	r3, [sp, #20]
3418ad52:	9a08      	ldr	r2, [sp, #32]
3418ad54:	9d02      	ldr	r5, [sp, #8]
3418ad56:	ea42 0103 	orr.w	r1, r2, r3
3418ad5a:	9b07      	ldr	r3, [sp, #28]
3418ad5c:	4319      	orrs	r1, r3
3418ad5e:	d10f      	bne.n	3418ad80 <_dtoa_r+0x928>
3418ad60:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418ad64:	d028      	beq.n	3418adb8 <_dtoa_r+0x960>
3418ad66:	9b06      	ldr	r3, [sp, #24]
3418ad68:	2b00      	cmp	r3, #0
3418ad6a:	dd02      	ble.n	3418ad72 <_dtoa_r+0x91a>
3418ad6c:	9b04      	ldr	r3, [sp, #16]
3418ad6e:	f103 0a31 	add.w	sl, r3, #49	@ 0x31
3418ad72:	f88b a000 	strb.w	sl, [fp]
3418ad76:	e562      	b.n	3418a83e <_dtoa_r+0x3e6>
3418ad78:	46a0      	mov	r8, r4
3418ad7a:	e7bf      	b.n	3418acfc <_dtoa_r+0x8a4>
3418ad7c:	2201      	movs	r2, #1
3418ad7e:	e7e2      	b.n	3418ad46 <_dtoa_r+0x8ee>
3418ad80:	9b06      	ldr	r3, [sp, #24]
3418ad82:	2b00      	cmp	r3, #0
3418ad84:	db04      	blt.n	3418ad90 <_dtoa_r+0x938>
3418ad86:	9905      	ldr	r1, [sp, #20]
3418ad88:	430b      	orrs	r3, r1
3418ad8a:	9907      	ldr	r1, [sp, #28]
3418ad8c:	430b      	orrs	r3, r1
3418ad8e:	d120      	bne.n	3418add2 <_dtoa_r+0x97a>
3418ad90:	2a00      	cmp	r2, #0
3418ad92:	ddee      	ble.n	3418ad72 <_dtoa_r+0x91a>
3418ad94:	2201      	movs	r2, #1
3418ad96:	9901      	ldr	r1, [sp, #4]
3418ad98:	4648      	mov	r0, r9
3418ad9a:	f000 fbb7 	bl	3418b50c <__lshift>
3418ad9e:	4631      	mov	r1, r6
3418ada0:	9001      	str	r0, [sp, #4]
3418ada2:	f000 fc1f 	bl	3418b5e4 <__mcmp>
3418ada6:	2800      	cmp	r0, #0
3418ada8:	dc03      	bgt.n	3418adb2 <_dtoa_r+0x95a>
3418adaa:	d1e2      	bne.n	3418ad72 <_dtoa_r+0x91a>
3418adac:	f01a 0f01 	tst.w	sl, #1
3418adb0:	d0df      	beq.n	3418ad72 <_dtoa_r+0x91a>
3418adb2:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418adb6:	d1d9      	bne.n	3418ad6c <_dtoa_r+0x914>
3418adb8:	2339      	movs	r3, #57	@ 0x39
3418adba:	f88b 3000 	strb.w	r3, [fp]
3418adbe:	462b      	mov	r3, r5
3418adc0:	461d      	mov	r5, r3
3418adc2:	3b01      	subs	r3, #1
3418adc4:	f815 2c01 	ldrb.w	r2, [r5, #-1]
3418adc8:	2a39      	cmp	r2, #57	@ 0x39
3418adca:	d056      	beq.n	3418ae7a <_dtoa_r+0xa22>
3418adcc:	3201      	adds	r2, #1
3418adce:	701a      	strb	r2, [r3, #0]
3418add0:	e535      	b.n	3418a83e <_dtoa_r+0x3e6>
3418add2:	2a00      	cmp	r2, #0
3418add4:	dd07      	ble.n	3418ade6 <_dtoa_r+0x98e>
3418add6:	f1ba 0f39 	cmp.w	sl, #57	@ 0x39
3418adda:	d0ed      	beq.n	3418adb8 <_dtoa_r+0x960>
3418addc:	f10a 0301 	add.w	r3, sl, #1
3418ade0:	f88b 3000 	strb.w	r3, [fp]
3418ade4:	e52b      	b.n	3418a83e <_dtoa_r+0x3e6>
3418ade6:	9b02      	ldr	r3, [sp, #8]
3418ade8:	9a02      	ldr	r2, [sp, #8]
3418adea:	f803 ac01 	strb.w	sl, [r3, #-1]
3418adee:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418adf0:	4293      	cmp	r3, r2
3418adf2:	d02c      	beq.n	3418ae4e <_dtoa_r+0x9f6>
3418adf4:	2300      	movs	r3, #0
3418adf6:	220a      	movs	r2, #10
3418adf8:	9901      	ldr	r1, [sp, #4]
3418adfa:	4648      	mov	r0, r9
3418adfc:	f000 f9d6 	bl	3418b1ac <__multadd>
3418ae00:	4544      	cmp	r4, r8
3418ae02:	9001      	str	r0, [sp, #4]
3418ae04:	f04f 0300 	mov.w	r3, #0
3418ae08:	f04f 020a 	mov.w	r2, #10
3418ae0c:	4621      	mov	r1, r4
3418ae0e:	4648      	mov	r0, r9
3418ae10:	d107      	bne.n	3418ae22 <_dtoa_r+0x9ca>
3418ae12:	f000 f9cb 	bl	3418b1ac <__multadd>
3418ae16:	4604      	mov	r4, r0
3418ae18:	4680      	mov	r8, r0
3418ae1a:	9b02      	ldr	r3, [sp, #8]
3418ae1c:	3301      	adds	r3, #1
3418ae1e:	9302      	str	r3, [sp, #8]
3418ae20:	e775      	b.n	3418ad0e <_dtoa_r+0x8b6>
3418ae22:	f000 f9c3 	bl	3418b1ac <__multadd>
3418ae26:	4641      	mov	r1, r8
3418ae28:	4604      	mov	r4, r0
3418ae2a:	2300      	movs	r3, #0
3418ae2c:	220a      	movs	r2, #10
3418ae2e:	4648      	mov	r0, r9
3418ae30:	f000 f9bc 	bl	3418b1ac <__multadd>
3418ae34:	4680      	mov	r8, r0
3418ae36:	e7f0      	b.n	3418ae1a <_dtoa_r+0x9c2>
3418ae38:	f1bb 0f00 	cmp.w	fp, #0
3418ae3c:	f10b 35ff 	add.w	r5, fp, #4294967295	@ 0xffffffff
3418ae40:	f107 0201 	add.w	r2, r7, #1
3418ae44:	46a0      	mov	r8, r4
3418ae46:	bfd8      	it	le
3418ae48:	2500      	movle	r5, #0
3418ae4a:	2400      	movs	r4, #0
3418ae4c:	4415      	add	r5, r2
3418ae4e:	2201      	movs	r2, #1
3418ae50:	9901      	ldr	r1, [sp, #4]
3418ae52:	4648      	mov	r0, r9
3418ae54:	f000 fb5a 	bl	3418b50c <__lshift>
3418ae58:	4631      	mov	r1, r6
3418ae5a:	9001      	str	r0, [sp, #4]
3418ae5c:	f000 fbc2 	bl	3418b5e4 <__mcmp>
3418ae60:	2800      	cmp	r0, #0
3418ae62:	dcac      	bgt.n	3418adbe <_dtoa_r+0x966>
3418ae64:	d102      	bne.n	3418ae6c <_dtoa_r+0xa14>
3418ae66:	f01a 0f01 	tst.w	sl, #1
3418ae6a:	d1a8      	bne.n	3418adbe <_dtoa_r+0x966>
3418ae6c:	462b      	mov	r3, r5
3418ae6e:	461d      	mov	r5, r3
3418ae70:	f813 2d01 	ldrb.w	r2, [r3, #-1]!
3418ae74:	2a30      	cmp	r2, #48	@ 0x30
3418ae76:	d0fa      	beq.n	3418ae6e <_dtoa_r+0xa16>
3418ae78:	e4e1      	b.n	3418a83e <_dtoa_r+0x3e6>
3418ae7a:	429f      	cmp	r7, r3
3418ae7c:	d1a0      	bne.n	3418adc0 <_dtoa_r+0x968>
3418ae7e:	9b03      	ldr	r3, [sp, #12]
3418ae80:	3301      	adds	r3, #1
3418ae82:	9303      	str	r3, [sp, #12]
3418ae84:	2331      	movs	r3, #49	@ 0x31
3418ae86:	703b      	strb	r3, [r7, #0]
3418ae88:	e4d9      	b.n	3418a83e <_dtoa_r+0x3e6>
3418ae8a:	9b1d      	ldr	r3, [sp, #116]	@ 0x74
3418ae8c:	4f16      	ldr	r7, [pc, #88]	@ (3418aee8 <_dtoa_r+0xa90>)
3418ae8e:	b11b      	cbz	r3, 3418ae98 <_dtoa_r+0xa40>
3418ae90:	f107 0308 	add.w	r3, r7, #8
3418ae94:	9a1d      	ldr	r2, [sp, #116]	@ 0x74
3418ae96:	6013      	str	r3, [r2, #0]
3418ae98:	4638      	mov	r0, r7
3418ae9a:	b011      	add	sp, #68	@ 0x44
3418ae9c:	ecbd 8b02 	vpop	{d8}
3418aea0:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418aea4:	9b05      	ldr	r3, [sp, #20]
3418aea6:	2b01      	cmp	r3, #1
3418aea8:	f77f ae29 	ble.w	3418aafe <_dtoa_r+0x6a6>
3418aeac:	9b0a      	ldr	r3, [sp, #40]	@ 0x28
3418aeae:	930b      	str	r3, [sp, #44]	@ 0x2c
3418aeb0:	2001      	movs	r0, #1
3418aeb2:	e649      	b.n	3418ab48 <_dtoa_r+0x6f0>
3418aeb4:	f1bb 0f00 	cmp.w	fp, #0
3418aeb8:	f77f aed5 	ble.w	3418ac66 <_dtoa_r+0x80e>
3418aebc:	463d      	mov	r5, r7
3418aebe:	4631      	mov	r1, r6
3418aec0:	9801      	ldr	r0, [sp, #4]
3418aec2:	f7ff fa3b 	bl	3418a33c <quorem>
3418aec6:	f100 0a30 	add.w	sl, r0, #48	@ 0x30
3418aeca:	f805 ab01 	strb.w	sl, [r5], #1
3418aece:	1bea      	subs	r2, r5, r7
3418aed0:	4593      	cmp	fp, r2
3418aed2:	ddb1      	ble.n	3418ae38 <_dtoa_r+0x9e0>
3418aed4:	2300      	movs	r3, #0
3418aed6:	220a      	movs	r2, #10
3418aed8:	9901      	ldr	r1, [sp, #4]
3418aeda:	4648      	mov	r0, r9
3418aedc:	f000 f966 	bl	3418b1ac <__multadd>
3418aee0:	9001      	str	r0, [sp, #4]
3418aee2:	e7ec      	b.n	3418aebe <_dtoa_r+0xa66>
3418aee4:	3418c130 	.word	0x3418c130
3418aee8:	3418c0b4 	.word	0x3418c0b4

3418aeec <_free_r>:
3418aeec:	b538      	push	{r3, r4, r5, lr}
3418aeee:	4605      	mov	r5, r0
3418aef0:	2900      	cmp	r1, #0
3418aef2:	d041      	beq.n	3418af78 <_free_r+0x8c>
3418aef4:	f851 3c04 	ldr.w	r3, [r1, #-4]
3418aef8:	1f0c      	subs	r4, r1, #4
3418aefa:	2b00      	cmp	r3, #0
3418aefc:	bfb8      	it	lt
3418aefe:	18e4      	addlt	r4, r4, r3
3418af00:	f000 f8e8 	bl	3418b0d4 <__malloc_lock>
3418af04:	4a1d      	ldr	r2, [pc, #116]	@ (3418af7c <_free_r+0x90>)
3418af06:	6813      	ldr	r3, [r2, #0]
3418af08:	b933      	cbnz	r3, 3418af18 <_free_r+0x2c>
3418af0a:	6063      	str	r3, [r4, #4]
3418af0c:	6014      	str	r4, [r2, #0]
3418af0e:	4628      	mov	r0, r5
3418af10:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418af14:	f000 b8e4 	b.w	3418b0e0 <__malloc_unlock>
3418af18:	42a3      	cmp	r3, r4
3418af1a:	d908      	bls.n	3418af2e <_free_r+0x42>
3418af1c:	6820      	ldr	r0, [r4, #0]
3418af1e:	1821      	adds	r1, r4, r0
3418af20:	428b      	cmp	r3, r1
3418af22:	bf01      	itttt	eq
3418af24:	6819      	ldreq	r1, [r3, #0]
3418af26:	685b      	ldreq	r3, [r3, #4]
3418af28:	1809      	addeq	r1, r1, r0
3418af2a:	6021      	streq	r1, [r4, #0]
3418af2c:	e7ed      	b.n	3418af0a <_free_r+0x1e>
3418af2e:	461a      	mov	r2, r3
3418af30:	685b      	ldr	r3, [r3, #4]
3418af32:	b10b      	cbz	r3, 3418af38 <_free_r+0x4c>
3418af34:	42a3      	cmp	r3, r4
3418af36:	d9fa      	bls.n	3418af2e <_free_r+0x42>
3418af38:	6811      	ldr	r1, [r2, #0]
3418af3a:	1850      	adds	r0, r2, r1
3418af3c:	42a0      	cmp	r0, r4
3418af3e:	d10b      	bne.n	3418af58 <_free_r+0x6c>
3418af40:	6820      	ldr	r0, [r4, #0]
3418af42:	4401      	add	r1, r0
3418af44:	1850      	adds	r0, r2, r1
3418af46:	6011      	str	r1, [r2, #0]
3418af48:	4283      	cmp	r3, r0
3418af4a:	d1e0      	bne.n	3418af0e <_free_r+0x22>
3418af4c:	6818      	ldr	r0, [r3, #0]
3418af4e:	685b      	ldr	r3, [r3, #4]
3418af50:	4408      	add	r0, r1
3418af52:	6053      	str	r3, [r2, #4]
3418af54:	6010      	str	r0, [r2, #0]
3418af56:	e7da      	b.n	3418af0e <_free_r+0x22>
3418af58:	d902      	bls.n	3418af60 <_free_r+0x74>
3418af5a:	230c      	movs	r3, #12
3418af5c:	602b      	str	r3, [r5, #0]
3418af5e:	e7d6      	b.n	3418af0e <_free_r+0x22>
3418af60:	6820      	ldr	r0, [r4, #0]
3418af62:	1821      	adds	r1, r4, r0
3418af64:	428b      	cmp	r3, r1
3418af66:	bf02      	ittt	eq
3418af68:	6819      	ldreq	r1, [r3, #0]
3418af6a:	685b      	ldreq	r3, [r3, #4]
3418af6c:	1809      	addeq	r1, r1, r0
3418af6e:	6063      	str	r3, [r4, #4]
3418af70:	bf08      	it	eq
3418af72:	6021      	streq	r1, [r4, #0]
3418af74:	6054      	str	r4, [r2, #4]
3418af76:	e7ca      	b.n	3418af0e <_free_r+0x22>
3418af78:	bd38      	pop	{r3, r4, r5, pc}
3418af7a:	bf00      	nop
3418af7c:	341d882c 	.word	0x341d882c

3418af80 <malloc>:
3418af80:	4b02      	ldr	r3, [pc, #8]	@ (3418af8c <malloc+0xc>)
3418af82:	4601      	mov	r1, r0
3418af84:	6818      	ldr	r0, [r3, #0]
3418af86:	f000 b825 	b.w	3418afd4 <_malloc_r>
3418af8a:	bf00      	nop
3418af8c:	341d4228 	.word	0x341d4228

3418af90 <sbrk_aligned>:
3418af90:	b570      	push	{r4, r5, r6, lr}
3418af92:	4e0f      	ldr	r6, [pc, #60]	@ (3418afd0 <sbrk_aligned+0x40>)
3418af94:	460c      	mov	r4, r1
3418af96:	4605      	mov	r5, r0
3418af98:	6831      	ldr	r1, [r6, #0]
3418af9a:	b911      	cbnz	r1, 3418afa2 <sbrk_aligned+0x12>
3418af9c:	f000 fe98 	bl	3418bcd0 <_sbrk_r>
3418afa0:	6030      	str	r0, [r6, #0]
3418afa2:	4621      	mov	r1, r4
3418afa4:	4628      	mov	r0, r5
3418afa6:	f000 fe93 	bl	3418bcd0 <_sbrk_r>
3418afaa:	1c43      	adds	r3, r0, #1
3418afac:	d103      	bne.n	3418afb6 <sbrk_aligned+0x26>
3418afae:	f04f 34ff 	mov.w	r4, #4294967295	@ 0xffffffff
3418afb2:	4620      	mov	r0, r4
3418afb4:	bd70      	pop	{r4, r5, r6, pc}
3418afb6:	1cc4      	adds	r4, r0, #3
3418afb8:	f024 0403 	bic.w	r4, r4, #3
3418afbc:	42a0      	cmp	r0, r4
3418afbe:	d0f8      	beq.n	3418afb2 <sbrk_aligned+0x22>
3418afc0:	1a21      	subs	r1, r4, r0
3418afc2:	4628      	mov	r0, r5
3418afc4:	f000 fe84 	bl	3418bcd0 <_sbrk_r>
3418afc8:	3001      	adds	r0, #1
3418afca:	d1f2      	bne.n	3418afb2 <sbrk_aligned+0x22>
3418afcc:	e7ef      	b.n	3418afae <sbrk_aligned+0x1e>
3418afce:	bf00      	nop
3418afd0:	341d8828 	.word	0x341d8828

3418afd4 <_malloc_r>:
3418afd4:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418afd8:	1ccd      	adds	r5, r1, #3
3418afda:	4606      	mov	r6, r0
3418afdc:	f025 0503 	bic.w	r5, r5, #3
3418afe0:	3508      	adds	r5, #8
3418afe2:	2d0c      	cmp	r5, #12
3418afe4:	bf38      	it	cc
3418afe6:	250c      	movcc	r5, #12
3418afe8:	2d00      	cmp	r5, #0
3418afea:	db01      	blt.n	3418aff0 <_malloc_r+0x1c>
3418afec:	42a9      	cmp	r1, r5
3418afee:	d904      	bls.n	3418affa <_malloc_r+0x26>
3418aff0:	230c      	movs	r3, #12
3418aff2:	6033      	str	r3, [r6, #0]
3418aff4:	2000      	movs	r0, #0
3418aff6:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418affa:	f8df 80d4 	ldr.w	r8, [pc, #212]	@ 3418b0d0 <_malloc_r+0xfc>
3418affe:	f000 f869 	bl	3418b0d4 <__malloc_lock>
3418b002:	f8d8 3000 	ldr.w	r3, [r8]
3418b006:	461c      	mov	r4, r3
3418b008:	bb44      	cbnz	r4, 3418b05c <_malloc_r+0x88>
3418b00a:	4629      	mov	r1, r5
3418b00c:	4630      	mov	r0, r6
3418b00e:	f7ff ffbf 	bl	3418af90 <sbrk_aligned>
3418b012:	1c43      	adds	r3, r0, #1
3418b014:	4604      	mov	r4, r0
3418b016:	d158      	bne.n	3418b0ca <_malloc_r+0xf6>
3418b018:	f8d8 4000 	ldr.w	r4, [r8]
3418b01c:	4627      	mov	r7, r4
3418b01e:	2f00      	cmp	r7, #0
3418b020:	d143      	bne.n	3418b0aa <_malloc_r+0xd6>
3418b022:	2c00      	cmp	r4, #0
3418b024:	d04b      	beq.n	3418b0be <_malloc_r+0xea>
3418b026:	6823      	ldr	r3, [r4, #0]
3418b028:	4639      	mov	r1, r7
3418b02a:	4630      	mov	r0, r6
3418b02c:	eb04 0903 	add.w	r9, r4, r3
3418b030:	f000 fe4e 	bl	3418bcd0 <_sbrk_r>
3418b034:	4581      	cmp	r9, r0
3418b036:	d142      	bne.n	3418b0be <_malloc_r+0xea>
3418b038:	6821      	ldr	r1, [r4, #0]
3418b03a:	4630      	mov	r0, r6
3418b03c:	1a6d      	subs	r5, r5, r1
3418b03e:	4629      	mov	r1, r5
3418b040:	f7ff ffa6 	bl	3418af90 <sbrk_aligned>
3418b044:	3001      	adds	r0, #1
3418b046:	d03a      	beq.n	3418b0be <_malloc_r+0xea>
3418b048:	6823      	ldr	r3, [r4, #0]
3418b04a:	442b      	add	r3, r5
3418b04c:	6023      	str	r3, [r4, #0]
3418b04e:	f8d8 3000 	ldr.w	r3, [r8]
3418b052:	685a      	ldr	r2, [r3, #4]
3418b054:	bb62      	cbnz	r2, 3418b0b0 <_malloc_r+0xdc>
3418b056:	f8c8 7000 	str.w	r7, [r8]
3418b05a:	e00f      	b.n	3418b07c <_malloc_r+0xa8>
3418b05c:	6822      	ldr	r2, [r4, #0]
3418b05e:	1b52      	subs	r2, r2, r5
3418b060:	d420      	bmi.n	3418b0a4 <_malloc_r+0xd0>
3418b062:	2a0b      	cmp	r2, #11
3418b064:	d917      	bls.n	3418b096 <_malloc_r+0xc2>
3418b066:	1961      	adds	r1, r4, r5
3418b068:	42a3      	cmp	r3, r4
3418b06a:	6025      	str	r5, [r4, #0]
3418b06c:	bf18      	it	ne
3418b06e:	6059      	strne	r1, [r3, #4]
3418b070:	6863      	ldr	r3, [r4, #4]
3418b072:	bf08      	it	eq
3418b074:	f8c8 1000 	streq.w	r1, [r8]
3418b078:	5162      	str	r2, [r4, r5]
3418b07a:	604b      	str	r3, [r1, #4]
3418b07c:	4630      	mov	r0, r6
3418b07e:	f000 f82f 	bl	3418b0e0 <__malloc_unlock>
3418b082:	f104 000b 	add.w	r0, r4, #11
3418b086:	1d23      	adds	r3, r4, #4
3418b088:	f020 0007 	bic.w	r0, r0, #7
3418b08c:	1ac2      	subs	r2, r0, r3
3418b08e:	bf1c      	itt	ne
3418b090:	1a1b      	subne	r3, r3, r0
3418b092:	50a3      	strne	r3, [r4, r2]
3418b094:	e7af      	b.n	3418aff6 <_malloc_r+0x22>
3418b096:	6862      	ldr	r2, [r4, #4]
3418b098:	42a3      	cmp	r3, r4
3418b09a:	bf0c      	ite	eq
3418b09c:	f8c8 2000 	streq.w	r2, [r8]
3418b0a0:	605a      	strne	r2, [r3, #4]
3418b0a2:	e7eb      	b.n	3418b07c <_malloc_r+0xa8>
3418b0a4:	4623      	mov	r3, r4
3418b0a6:	6864      	ldr	r4, [r4, #4]
3418b0a8:	e7ae      	b.n	3418b008 <_malloc_r+0x34>
3418b0aa:	463c      	mov	r4, r7
3418b0ac:	687f      	ldr	r7, [r7, #4]
3418b0ae:	e7b6      	b.n	3418b01e <_malloc_r+0x4a>
3418b0b0:	461a      	mov	r2, r3
3418b0b2:	685b      	ldr	r3, [r3, #4]
3418b0b4:	42a3      	cmp	r3, r4
3418b0b6:	d1fb      	bne.n	3418b0b0 <_malloc_r+0xdc>
3418b0b8:	2300      	movs	r3, #0
3418b0ba:	6053      	str	r3, [r2, #4]
3418b0bc:	e7de      	b.n	3418b07c <_malloc_r+0xa8>
3418b0be:	230c      	movs	r3, #12
3418b0c0:	4630      	mov	r0, r6
3418b0c2:	6033      	str	r3, [r6, #0]
3418b0c4:	f000 f80c 	bl	3418b0e0 <__malloc_unlock>
3418b0c8:	e794      	b.n	3418aff4 <_malloc_r+0x20>
3418b0ca:	6005      	str	r5, [r0, #0]
3418b0cc:	e7d6      	b.n	3418b07c <_malloc_r+0xa8>
3418b0ce:	bf00      	nop
3418b0d0:	341d882c 	.word	0x341d882c

3418b0d4 <__malloc_lock>:
3418b0d4:	4801      	ldr	r0, [pc, #4]	@ (3418b0dc <__malloc_lock+0x8>)
3418b0d6:	f7ff b914 	b.w	3418a302 <__retarget_lock_acquire_recursive>
3418b0da:	bf00      	nop
3418b0dc:	341d8824 	.word	0x341d8824

3418b0e0 <__malloc_unlock>:
3418b0e0:	4801      	ldr	r0, [pc, #4]	@ (3418b0e8 <__malloc_unlock+0x8>)
3418b0e2:	f7ff b90f 	b.w	3418a304 <__retarget_lock_release_recursive>
3418b0e6:	bf00      	nop
3418b0e8:	341d8824 	.word	0x341d8824

3418b0ec <_Balloc>:
3418b0ec:	b570      	push	{r4, r5, r6, lr}
3418b0ee:	69c4      	ldr	r4, [r0, #28]
3418b0f0:	4605      	mov	r5, r0
3418b0f2:	460e      	mov	r6, r1
3418b0f4:	b984      	cbnz	r4, 3418b118 <_Balloc+0x2c>
3418b0f6:	2010      	movs	r0, #16
3418b0f8:	f7ff ff42 	bl	3418af80 <malloc>
3418b0fc:	4604      	mov	r4, r0
3418b0fe:	61e8      	str	r0, [r5, #28]
3418b100:	b928      	cbnz	r0, 3418b10e <_Balloc+0x22>
3418b102:	4602      	mov	r2, r0
3418b104:	4b16      	ldr	r3, [pc, #88]	@ (3418b160 <_Balloc+0x74>)
3418b106:	216b      	movs	r1, #107	@ 0x6b
3418b108:	4816      	ldr	r0, [pc, #88]	@ (3418b164 <_Balloc+0x78>)
3418b10a:	f000 fdf1 	bl	3418bcf0 <__assert_func>
3418b10e:	2300      	movs	r3, #0
3418b110:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b114:	6003      	str	r3, [r0, #0]
3418b116:	60c3      	str	r3, [r0, #12]
3418b118:	68e3      	ldr	r3, [r4, #12]
3418b11a:	b953      	cbnz	r3, 3418b132 <_Balloc+0x46>
3418b11c:	2221      	movs	r2, #33	@ 0x21
3418b11e:	2104      	movs	r1, #4
3418b120:	4628      	mov	r0, r5
3418b122:	f000 fe03 	bl	3418bd2c <_calloc_r>
3418b126:	69eb      	ldr	r3, [r5, #28]
3418b128:	60e0      	str	r0, [r4, #12]
3418b12a:	68db      	ldr	r3, [r3, #12]
3418b12c:	b90b      	cbnz	r3, 3418b132 <_Balloc+0x46>
3418b12e:	2000      	movs	r0, #0
3418b130:	bd70      	pop	{r4, r5, r6, pc}
3418b132:	f853 0026 	ldr.w	r0, [r3, r6, lsl #2]
3418b136:	b130      	cbz	r0, 3418b146 <_Balloc+0x5a>
3418b138:	6802      	ldr	r2, [r0, #0]
3418b13a:	f843 2026 	str.w	r2, [r3, r6, lsl #2]
3418b13e:	2300      	movs	r3, #0
3418b140:	e9c0 3303 	strd	r3, r3, [r0, #12]
3418b144:	e7f4      	b.n	3418b130 <_Balloc+0x44>
3418b146:	2101      	movs	r1, #1
3418b148:	4628      	mov	r0, r5
3418b14a:	fa01 f406 	lsl.w	r4, r1, r6
3418b14e:	1d62      	adds	r2, r4, #5
3418b150:	0092      	lsls	r2, r2, #2
3418b152:	f000 fdeb 	bl	3418bd2c <_calloc_r>
3418b156:	2800      	cmp	r0, #0
3418b158:	d0e9      	beq.n	3418b12e <_Balloc+0x42>
3418b15a:	e9c0 6401 	strd	r6, r4, [r0, #4]
3418b15e:	e7ee      	b.n	3418b13e <_Balloc+0x52>
3418b160:	3418c0c1 	.word	0x3418c0c1
3418b164:	3418c141 	.word	0x3418c141

3418b168 <_Bfree>:
3418b168:	b570      	push	{r4, r5, r6, lr}
3418b16a:	69c6      	ldr	r6, [r0, #28]
3418b16c:	4605      	mov	r5, r0
3418b16e:	460c      	mov	r4, r1
3418b170:	b976      	cbnz	r6, 3418b190 <_Bfree+0x28>
3418b172:	2010      	movs	r0, #16
3418b174:	f7ff ff04 	bl	3418af80 <malloc>
3418b178:	4602      	mov	r2, r0
3418b17a:	61e8      	str	r0, [r5, #28]
3418b17c:	b920      	cbnz	r0, 3418b188 <_Bfree+0x20>
3418b17e:	4b09      	ldr	r3, [pc, #36]	@ (3418b1a4 <_Bfree+0x3c>)
3418b180:	218f      	movs	r1, #143	@ 0x8f
3418b182:	4809      	ldr	r0, [pc, #36]	@ (3418b1a8 <_Bfree+0x40>)
3418b184:	f000 fdb4 	bl	3418bcf0 <__assert_func>
3418b188:	e9c0 6601 	strd	r6, r6, [r0, #4]
3418b18c:	6006      	str	r6, [r0, #0]
3418b18e:	60c6      	str	r6, [r0, #12]
3418b190:	b13c      	cbz	r4, 3418b1a2 <_Bfree+0x3a>
3418b192:	69eb      	ldr	r3, [r5, #28]
3418b194:	6862      	ldr	r2, [r4, #4]
3418b196:	68db      	ldr	r3, [r3, #12]
3418b198:	f853 1022 	ldr.w	r1, [r3, r2, lsl #2]
3418b19c:	6021      	str	r1, [r4, #0]
3418b19e:	f843 4022 	str.w	r4, [r3, r2, lsl #2]
3418b1a2:	bd70      	pop	{r4, r5, r6, pc}
3418b1a4:	3418c0c1 	.word	0x3418c0c1
3418b1a8:	3418c141 	.word	0x3418c141

3418b1ac <__multadd>:
3418b1ac:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418b1b0:	f101 0c14 	add.w	ip, r1, #20
3418b1b4:	4607      	mov	r7, r0
3418b1b6:	460c      	mov	r4, r1
3418b1b8:	461e      	mov	r6, r3
3418b1ba:	690d      	ldr	r5, [r1, #16]
3418b1bc:	2000      	movs	r0, #0
3418b1be:	f8dc 3000 	ldr.w	r3, [ip]
3418b1c2:	3001      	adds	r0, #1
3418b1c4:	b299      	uxth	r1, r3
3418b1c6:	4285      	cmp	r5, r0
3418b1c8:	fb02 6101 	mla	r1, r2, r1, r6
3418b1cc:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b1d0:	ea4f 4311 	mov.w	r3, r1, lsr #16
3418b1d4:	b289      	uxth	r1, r1
3418b1d6:	fb02 3306 	mla	r3, r2, r6, r3
3418b1da:	eb01 4103 	add.w	r1, r1, r3, lsl #16
3418b1de:	ea4f 4613 	mov.w	r6, r3, lsr #16
3418b1e2:	f84c 1b04 	str.w	r1, [ip], #4
3418b1e6:	dcea      	bgt.n	3418b1be <__multadd+0x12>
3418b1e8:	b30e      	cbz	r6, 3418b22e <__multadd+0x82>
3418b1ea:	68a3      	ldr	r3, [r4, #8]
3418b1ec:	42ab      	cmp	r3, r5
3418b1ee:	dc19      	bgt.n	3418b224 <__multadd+0x78>
3418b1f0:	6861      	ldr	r1, [r4, #4]
3418b1f2:	4638      	mov	r0, r7
3418b1f4:	3101      	adds	r1, #1
3418b1f6:	f7ff ff79 	bl	3418b0ec <_Balloc>
3418b1fa:	4680      	mov	r8, r0
3418b1fc:	b928      	cbnz	r0, 3418b20a <__multadd+0x5e>
3418b1fe:	4602      	mov	r2, r0
3418b200:	4b0c      	ldr	r3, [pc, #48]	@ (3418b234 <__multadd+0x88>)
3418b202:	21ba      	movs	r1, #186	@ 0xba
3418b204:	480c      	ldr	r0, [pc, #48]	@ (3418b238 <__multadd+0x8c>)
3418b206:	f000 fd73 	bl	3418bcf0 <__assert_func>
3418b20a:	6922      	ldr	r2, [r4, #16]
3418b20c:	f104 010c 	add.w	r1, r4, #12
3418b210:	300c      	adds	r0, #12
3418b212:	3202      	adds	r2, #2
3418b214:	0092      	lsls	r2, r2, #2
3418b216:	f7ff f884 	bl	3418a322 <memcpy>
3418b21a:	4621      	mov	r1, r4
3418b21c:	4644      	mov	r4, r8
3418b21e:	4638      	mov	r0, r7
3418b220:	f7ff ffa2 	bl	3418b168 <_Bfree>
3418b224:	eb04 0385 	add.w	r3, r4, r5, lsl #2
3418b228:	3501      	adds	r5, #1
3418b22a:	615e      	str	r6, [r3, #20]
3418b22c:	6125      	str	r5, [r4, #16]
3418b22e:	4620      	mov	r0, r4
3418b230:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418b234:	3418c130 	.word	0x3418c130
3418b238:	3418c141 	.word	0x3418c141

3418b23c <__hi0bits>:
3418b23c:	f5b0 3f80 	cmp.w	r0, #65536	@ 0x10000
3418b240:	4603      	mov	r3, r0
3418b242:	bf36      	itet	cc
3418b244:	0403      	lslcc	r3, r0, #16
3418b246:	2000      	movcs	r0, #0
3418b248:	2010      	movcc	r0, #16
3418b24a:	f1b3 7f80 	cmp.w	r3, #16777216	@ 0x1000000
3418b24e:	bf3c      	itt	cc
3418b250:	021b      	lslcc	r3, r3, #8
3418b252:	3008      	addcc	r0, #8
3418b254:	f1b3 5f80 	cmp.w	r3, #268435456	@ 0x10000000
3418b258:	bf3c      	itt	cc
3418b25a:	011b      	lslcc	r3, r3, #4
3418b25c:	3004      	addcc	r0, #4
3418b25e:	f1b3 4f80 	cmp.w	r3, #1073741824	@ 0x40000000
3418b262:	bf3c      	itt	cc
3418b264:	009b      	lslcc	r3, r3, #2
3418b266:	3002      	addcc	r0, #2
3418b268:	2b00      	cmp	r3, #0
3418b26a:	db05      	blt.n	3418b278 <__hi0bits+0x3c>
3418b26c:	f013 4f80 	tst.w	r3, #1073741824	@ 0x40000000
3418b270:	f100 0001 	add.w	r0, r0, #1
3418b274:	bf08      	it	eq
3418b276:	2020      	moveq	r0, #32
3418b278:	4770      	bx	lr

3418b27a <__lo0bits>:
3418b27a:	6803      	ldr	r3, [r0, #0]
3418b27c:	4602      	mov	r2, r0
3418b27e:	f013 0007 	ands.w	r0, r3, #7
3418b282:	d00b      	beq.n	3418b29c <__lo0bits+0x22>
3418b284:	07d9      	lsls	r1, r3, #31
3418b286:	d421      	bmi.n	3418b2cc <__lo0bits+0x52>
3418b288:	0798      	lsls	r0, r3, #30
3418b28a:	bf47      	ittee	mi
3418b28c:	085b      	lsrmi	r3, r3, #1
3418b28e:	2001      	movmi	r0, #1
3418b290:	089b      	lsrpl	r3, r3, #2
3418b292:	2002      	movpl	r0, #2
3418b294:	bf4c      	ite	mi
3418b296:	6013      	strmi	r3, [r2, #0]
3418b298:	6013      	strpl	r3, [r2, #0]
3418b29a:	4770      	bx	lr
3418b29c:	b299      	uxth	r1, r3
3418b29e:	b909      	cbnz	r1, 3418b2a4 <__lo0bits+0x2a>
3418b2a0:	0c1b      	lsrs	r3, r3, #16
3418b2a2:	2010      	movs	r0, #16
3418b2a4:	b2d9      	uxtb	r1, r3
3418b2a6:	b909      	cbnz	r1, 3418b2ac <__lo0bits+0x32>
3418b2a8:	3008      	adds	r0, #8
3418b2aa:	0a1b      	lsrs	r3, r3, #8
3418b2ac:	0719      	lsls	r1, r3, #28
3418b2ae:	bf04      	itt	eq
3418b2b0:	091b      	lsreq	r3, r3, #4
3418b2b2:	3004      	addeq	r0, #4
3418b2b4:	0799      	lsls	r1, r3, #30
3418b2b6:	bf04      	itt	eq
3418b2b8:	089b      	lsreq	r3, r3, #2
3418b2ba:	3002      	addeq	r0, #2
3418b2bc:	07d9      	lsls	r1, r3, #31
3418b2be:	d403      	bmi.n	3418b2c8 <__lo0bits+0x4e>
3418b2c0:	085b      	lsrs	r3, r3, #1
3418b2c2:	f100 0001 	add.w	r0, r0, #1
3418b2c6:	d003      	beq.n	3418b2d0 <__lo0bits+0x56>
3418b2c8:	6013      	str	r3, [r2, #0]
3418b2ca:	4770      	bx	lr
3418b2cc:	2000      	movs	r0, #0
3418b2ce:	4770      	bx	lr
3418b2d0:	2020      	movs	r0, #32
3418b2d2:	4770      	bx	lr

3418b2d4 <__i2b>:
3418b2d4:	b510      	push	{r4, lr}
3418b2d6:	460c      	mov	r4, r1
3418b2d8:	2101      	movs	r1, #1
3418b2da:	f7ff ff07 	bl	3418b0ec <_Balloc>
3418b2de:	4602      	mov	r2, r0
3418b2e0:	b928      	cbnz	r0, 3418b2ee <__i2b+0x1a>
3418b2e2:	4b05      	ldr	r3, [pc, #20]	@ (3418b2f8 <__i2b+0x24>)
3418b2e4:	f240 1145 	movw	r1, #325	@ 0x145
3418b2e8:	4804      	ldr	r0, [pc, #16]	@ (3418b2fc <__i2b+0x28>)
3418b2ea:	f000 fd01 	bl	3418bcf0 <__assert_func>
3418b2ee:	2301      	movs	r3, #1
3418b2f0:	6144      	str	r4, [r0, #20]
3418b2f2:	6103      	str	r3, [r0, #16]
3418b2f4:	bd10      	pop	{r4, pc}
3418b2f6:	bf00      	nop
3418b2f8:	3418c130 	.word	0x3418c130
3418b2fc:	3418c141 	.word	0x3418c141

3418b300 <__multiply>:
3418b300:	e92d 4ff0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b304:	f8d1 9010 	ldr.w	r9, [r1, #16]
3418b308:	b085      	sub	sp, #20
3418b30a:	f8d2 a010 	ldr.w	sl, [r2, #16]
3418b30e:	4688      	mov	r8, r1
3418b310:	4614      	mov	r4, r2
3418b312:	45d1      	cmp	r9, sl
3418b314:	db04      	blt.n	3418b320 <__multiply+0x20>
3418b316:	4653      	mov	r3, sl
3418b318:	460c      	mov	r4, r1
3418b31a:	46ca      	mov	sl, r9
3418b31c:	4690      	mov	r8, r2
3418b31e:	4699      	mov	r9, r3
3418b320:	eb0a 0609 	add.w	r6, sl, r9
3418b324:	68a3      	ldr	r3, [r4, #8]
3418b326:	6861      	ldr	r1, [r4, #4]
3418b328:	42b3      	cmp	r3, r6
3418b32a:	bfb8      	it	lt
3418b32c:	3101      	addlt	r1, #1
3418b32e:	f7ff fedd 	bl	3418b0ec <_Balloc>
3418b332:	b930      	cbnz	r0, 3418b342 <__multiply+0x42>
3418b334:	4602      	mov	r2, r0
3418b336:	4b45      	ldr	r3, [pc, #276]	@ (3418b44c <__multiply+0x14c>)
3418b338:	f44f 71b1 	mov.w	r1, #354	@ 0x162
3418b33c:	4844      	ldr	r0, [pc, #272]	@ (3418b450 <__multiply+0x150>)
3418b33e:	f000 fcd7 	bl	3418bcf0 <__assert_func>
3418b342:	f100 0514 	add.w	r5, r0, #20
3418b346:	2200      	movs	r2, #0
3418b348:	eb05 0786 	add.w	r7, r5, r6, lsl #2
3418b34c:	462b      	mov	r3, r5
3418b34e:	42bb      	cmp	r3, r7
3418b350:	d31f      	bcc.n	3418b392 <__multiply+0x92>
3418b352:	f104 0c14 	add.w	ip, r4, #20
3418b356:	f108 0114 	add.w	r1, r8, #20
3418b35a:	eb0c 038a 	add.w	r3, ip, sl, lsl #2
3418b35e:	eb01 0289 	add.w	r2, r1, r9, lsl #2
3418b362:	9202      	str	r2, [sp, #8]
3418b364:	1b1a      	subs	r2, r3, r4
3418b366:	3415      	adds	r4, #21
3418b368:	3a15      	subs	r2, #21
3418b36a:	f022 0203 	bic.w	r2, r2, #3
3418b36e:	429c      	cmp	r4, r3
3418b370:	bf88      	it	hi
3418b372:	2200      	movhi	r2, #0
3418b374:	9201      	str	r2, [sp, #4]
3418b376:	9a02      	ldr	r2, [sp, #8]
3418b378:	9103      	str	r1, [sp, #12]
3418b37a:	428a      	cmp	r2, r1
3418b37c:	d80c      	bhi.n	3418b398 <__multiply+0x98>
3418b37e:	2e00      	cmp	r6, #0
3418b380:	dd03      	ble.n	3418b38a <__multiply+0x8a>
3418b382:	f857 3d04 	ldr.w	r3, [r7, #-4]!
3418b386:	2b00      	cmp	r3, #0
3418b388:	d05d      	beq.n	3418b446 <__multiply+0x146>
3418b38a:	6106      	str	r6, [r0, #16]
3418b38c:	b005      	add	sp, #20
3418b38e:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b392:	f843 2b04 	str.w	r2, [r3], #4
3418b396:	e7da      	b.n	3418b34e <__multiply+0x4e>
3418b398:	f8b1 a000 	ldrh.w	sl, [r1]
3418b39c:	f1ba 0f00 	cmp.w	sl, #0
3418b3a0:	d024      	beq.n	3418b3ec <__multiply+0xec>
3418b3a2:	46e0      	mov	r8, ip
3418b3a4:	46a9      	mov	r9, r5
3418b3a6:	f04f 0e00 	mov.w	lr, #0
3418b3aa:	f858 2b04 	ldr.w	r2, [r8], #4
3418b3ae:	f8d9 4000 	ldr.w	r4, [r9]
3418b3b2:	fa1f fb82 	uxth.w	fp, r2
3418b3b6:	4543      	cmp	r3, r8
3418b3b8:	b2a4      	uxth	r4, r4
3418b3ba:	fb0a 440b 	mla	r4, sl, fp, r4
3418b3be:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b3c2:	f8d9 2000 	ldr.w	r2, [r9]
3418b3c6:	4474      	add	r4, lr
3418b3c8:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418b3cc:	fb0a e20b 	mla	r2, sl, fp, lr
3418b3d0:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418b3d4:	b2a4      	uxth	r4, r4
3418b3d6:	ea4f 4e12 	mov.w	lr, r2, lsr #16
3418b3da:	ea44 4402 	orr.w	r4, r4, r2, lsl #16
3418b3de:	f849 4b04 	str.w	r4, [r9], #4
3418b3e2:	d8e2      	bhi.n	3418b3aa <__multiply+0xaa>
3418b3e4:	9a01      	ldr	r2, [sp, #4]
3418b3e6:	18aa      	adds	r2, r5, r2
3418b3e8:	f8c2 e004 	str.w	lr, [r2, #4]
3418b3ec:	9a03      	ldr	r2, [sp, #12]
3418b3ee:	3104      	adds	r1, #4
3418b3f0:	f8b2 8002 	ldrh.w	r8, [r2, #2]
3418b3f4:	f1b8 0f00 	cmp.w	r8, #0
3418b3f8:	d023      	beq.n	3418b442 <__multiply+0x142>
3418b3fa:	682a      	ldr	r2, [r5, #0]
3418b3fc:	46e6      	mov	lr, ip
3418b3fe:	46aa      	mov	sl, r5
3418b400:	f04f 0b00 	mov.w	fp, #0
3418b404:	4691      	mov	r9, r2
3418b406:	f8be 4000 	ldrh.w	r4, [lr]
3418b40a:	b292      	uxth	r2, r2
3418b40c:	fb08 b404 	mla	r4, r8, r4, fp
3418b410:	eb04 4419 	add.w	r4, r4, r9, lsr #16
3418b414:	ea42 4204 	orr.w	r2, r2, r4, lsl #16
3418b418:	f84a 2b04 	str.w	r2, [sl], #4
3418b41c:	f85e 2b04 	ldr.w	r2, [lr], #4
3418b420:	f8da 9000 	ldr.w	r9, [sl]
3418b424:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b428:	4573      	cmp	r3, lr
3418b42a:	fa1f f289 	uxth.w	r2, r9
3418b42e:	fb08 220b 	mla	r2, r8, fp, r2
3418b432:	eb02 4214 	add.w	r2, r2, r4, lsr #16
3418b436:	ea4f 4b12 	mov.w	fp, r2, lsr #16
3418b43a:	d8e4      	bhi.n	3418b406 <__multiply+0x106>
3418b43c:	9c01      	ldr	r4, [sp, #4]
3418b43e:	192c      	adds	r4, r5, r4
3418b440:	6062      	str	r2, [r4, #4]
3418b442:	3504      	adds	r5, #4
3418b444:	e797      	b.n	3418b376 <__multiply+0x76>
3418b446:	3e01      	subs	r6, #1
3418b448:	e799      	b.n	3418b37e <__multiply+0x7e>
3418b44a:	bf00      	nop
3418b44c:	3418c130 	.word	0x3418c130
3418b450:	3418c141 	.word	0x3418c141

3418b454 <__pow5mult>:
3418b454:	e92d 43f8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, lr}
3418b458:	4617      	mov	r7, r2
3418b45a:	f012 0203 	ands.w	r2, r2, #3
3418b45e:	4680      	mov	r8, r0
3418b460:	460d      	mov	r5, r1
3418b462:	d007      	beq.n	3418b474 <__pow5mult+0x20>
3418b464:	3a01      	subs	r2, #1
3418b466:	4c26      	ldr	r4, [pc, #152]	@ (3418b500 <__pow5mult+0xac>)
3418b468:	2300      	movs	r3, #0
3418b46a:	f854 2022 	ldr.w	r2, [r4, r2, lsl #2]
3418b46e:	f7ff fe9d 	bl	3418b1ac <__multadd>
3418b472:	4605      	mov	r5, r0
3418b474:	10bf      	asrs	r7, r7, #2
3418b476:	d03f      	beq.n	3418b4f8 <__pow5mult+0xa4>
3418b478:	f8d8 401c 	ldr.w	r4, [r8, #28]
3418b47c:	b994      	cbnz	r4, 3418b4a4 <__pow5mult+0x50>
3418b47e:	2010      	movs	r0, #16
3418b480:	f7ff fd7e 	bl	3418af80 <malloc>
3418b484:	4604      	mov	r4, r0
3418b486:	f8c8 001c 	str.w	r0, [r8, #28]
3418b48a:	b930      	cbnz	r0, 3418b49a <__pow5mult+0x46>
3418b48c:	4602      	mov	r2, r0
3418b48e:	4b1d      	ldr	r3, [pc, #116]	@ (3418b504 <__pow5mult+0xb0>)
3418b490:	f240 11b3 	movw	r1, #435	@ 0x1b3
3418b494:	481c      	ldr	r0, [pc, #112]	@ (3418b508 <__pow5mult+0xb4>)
3418b496:	f000 fc2b 	bl	3418bcf0 <__assert_func>
3418b49a:	2300      	movs	r3, #0
3418b49c:	e9c0 3301 	strd	r3, r3, [r0, #4]
3418b4a0:	6003      	str	r3, [r0, #0]
3418b4a2:	60c3      	str	r3, [r0, #12]
3418b4a4:	68a6      	ldr	r6, [r4, #8]
3418b4a6:	b946      	cbnz	r6, 3418b4ba <__pow5mult+0x66>
3418b4a8:	f240 2171 	movw	r1, #625	@ 0x271
3418b4ac:	4640      	mov	r0, r8
3418b4ae:	f7ff ff11 	bl	3418b2d4 <__i2b>
3418b4b2:	2300      	movs	r3, #0
3418b4b4:	4606      	mov	r6, r0
3418b4b6:	60a0      	str	r0, [r4, #8]
3418b4b8:	6003      	str	r3, [r0, #0]
3418b4ba:	462c      	mov	r4, r5
3418b4bc:	f04f 0900 	mov.w	r9, #0
3418b4c0:	f007 0301 	and.w	r3, r7, #1
3418b4c4:	107f      	asrs	r7, r7, #1
3418b4c6:	b153      	cbz	r3, 3418b4de <__pow5mult+0x8a>
3418b4c8:	4629      	mov	r1, r5
3418b4ca:	4632      	mov	r2, r6
3418b4cc:	4640      	mov	r0, r8
3418b4ce:	f7ff ff17 	bl	3418b300 <__multiply>
3418b4d2:	4621      	mov	r1, r4
3418b4d4:	4605      	mov	r5, r0
3418b4d6:	4640      	mov	r0, r8
3418b4d8:	f7ff fe46 	bl	3418b168 <_Bfree>
3418b4dc:	b167      	cbz	r7, 3418b4f8 <__pow5mult+0xa4>
3418b4de:	6830      	ldr	r0, [r6, #0]
3418b4e0:	b938      	cbnz	r0, 3418b4f2 <__pow5mult+0x9e>
3418b4e2:	4632      	mov	r2, r6
3418b4e4:	4631      	mov	r1, r6
3418b4e6:	4640      	mov	r0, r8
3418b4e8:	f7ff ff0a 	bl	3418b300 <__multiply>
3418b4ec:	6030      	str	r0, [r6, #0]
3418b4ee:	f8c0 9000 	str.w	r9, [r0]
3418b4f2:	4606      	mov	r6, r0
3418b4f4:	462c      	mov	r4, r5
3418b4f6:	e7e3      	b.n	3418b4c0 <__pow5mult+0x6c>
3418b4f8:	4628      	mov	r0, r5
3418b4fa:	e8bd 83f8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, pc}
3418b4fe:	bf00      	nop
3418b500:	3418c1f4 	.word	0x3418c1f4
3418b504:	3418c0c1 	.word	0x3418c0c1
3418b508:	3418c141 	.word	0x3418c141

3418b50c <__lshift>:
3418b50c:	e92d 4ff8 	stmdb	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b510:	460c      	mov	r4, r1
3418b512:	4607      	mov	r7, r0
3418b514:	4615      	mov	r5, r2
3418b516:	ea4f 1a62 	mov.w	sl, r2, asr #5
3418b51a:	6923      	ldr	r3, [r4, #16]
3418b51c:	6849      	ldr	r1, [r1, #4]
3418b51e:	eb03 1862 	add.w	r8, r3, r2, asr #5
3418b522:	68a3      	ldr	r3, [r4, #8]
3418b524:	f108 0901 	add.w	r9, r8, #1
3418b528:	454b      	cmp	r3, r9
3418b52a:	db0b      	blt.n	3418b544 <__lshift+0x38>
3418b52c:	4638      	mov	r0, r7
3418b52e:	f7ff fddd 	bl	3418b0ec <_Balloc>
3418b532:	4606      	mov	r6, r0
3418b534:	b948      	cbnz	r0, 3418b54a <__lshift+0x3e>
3418b536:	4602      	mov	r2, r0
3418b538:	4b28      	ldr	r3, [pc, #160]	@ (3418b5dc <__lshift+0xd0>)
3418b53a:	f44f 71ef 	mov.w	r1, #478	@ 0x1de
3418b53e:	4828      	ldr	r0, [pc, #160]	@ (3418b5e0 <__lshift+0xd4>)
3418b540:	f000 fbd6 	bl	3418bcf0 <__assert_func>
3418b544:	3101      	adds	r1, #1
3418b546:	005b      	lsls	r3, r3, #1
3418b548:	e7ee      	b.n	3418b528 <__lshift+0x1c>
3418b54a:	2300      	movs	r3, #0
3418b54c:	f100 0c14 	add.w	ip, r0, #20
3418b550:	f100 0210 	add.w	r2, r0, #16
3418b554:	4619      	mov	r1, r3
3418b556:	4553      	cmp	r3, sl
3418b558:	db34      	blt.n	3418b5c4 <__lshift+0xb8>
3418b55a:	ea2a 7aea 	bic.w	sl, sl, sl, asr #31
3418b55e:	f104 0314 	add.w	r3, r4, #20
3418b562:	6922      	ldr	r2, [r4, #16]
3418b564:	f015 0e1f 	ands.w	lr, r5, #31
3418b568:	eb0c 0c8a 	add.w	ip, ip, sl, lsl #2
3418b56c:	eb03 0282 	add.w	r2, r3, r2, lsl #2
3418b570:	4661      	mov	r1, ip
3418b572:	d02b      	beq.n	3418b5cc <__lshift+0xc0>
3418b574:	f1ce 0a20 	rsb	sl, lr, #32
3418b578:	2500      	movs	r5, #0
3418b57a:	6818      	ldr	r0, [r3, #0]
3418b57c:	468b      	mov	fp, r1
3418b57e:	3104      	adds	r1, #4
3418b580:	fa00 f00e 	lsl.w	r0, r0, lr
3418b584:	4328      	orrs	r0, r5
3418b586:	f8cb 0000 	str.w	r0, [fp]
3418b58a:	f853 5b04 	ldr.w	r5, [r3], #4
3418b58e:	429a      	cmp	r2, r3
3418b590:	fa25 f50a 	lsr.w	r5, r5, sl
3418b594:	d8f1      	bhi.n	3418b57a <__lshift+0x6e>
3418b596:	1b13      	subs	r3, r2, r4
3418b598:	f104 0115 	add.w	r1, r4, #21
3418b59c:	3b15      	subs	r3, #21
3418b59e:	f023 0303 	bic.w	r3, r3, #3
3418b5a2:	428a      	cmp	r2, r1
3418b5a4:	bf38      	it	cc
3418b5a6:	2300      	movcc	r3, #0
3418b5a8:	449c      	add	ip, r3
3418b5aa:	f8cc 5004 	str.w	r5, [ip, #4]
3418b5ae:	b905      	cbnz	r5, 3418b5b2 <__lshift+0xa6>
3418b5b0:	46c1      	mov	r9, r8
3418b5b2:	4638      	mov	r0, r7
3418b5b4:	4621      	mov	r1, r4
3418b5b6:	f8c6 9010 	str.w	r9, [r6, #16]
3418b5ba:	f7ff fdd5 	bl	3418b168 <_Bfree>
3418b5be:	4630      	mov	r0, r6
3418b5c0:	e8bd 8ff8 	ldmia.w	sp!, {r3, r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b5c4:	3301      	adds	r3, #1
3418b5c6:	f842 1f04 	str.w	r1, [r2, #4]!
3418b5ca:	e7c4      	b.n	3418b556 <__lshift+0x4a>
3418b5cc:	f853 5b04 	ldr.w	r5, [r3], #4
3418b5d0:	3104      	adds	r1, #4
3418b5d2:	429a      	cmp	r2, r3
3418b5d4:	f841 5c04 	str.w	r5, [r1, #-4]
3418b5d8:	d8f8      	bhi.n	3418b5cc <__lshift+0xc0>
3418b5da:	e7e9      	b.n	3418b5b0 <__lshift+0xa4>
3418b5dc:	3418c130 	.word	0x3418c130
3418b5e0:	3418c141 	.word	0x3418c141

3418b5e4 <__mcmp>:
3418b5e4:	4603      	mov	r3, r0
3418b5e6:	690a      	ldr	r2, [r1, #16]
3418b5e8:	6900      	ldr	r0, [r0, #16]
3418b5ea:	1a80      	subs	r0, r0, r2
3418b5ec:	b530      	push	{r4, r5, lr}
3418b5ee:	d10e      	bne.n	3418b60e <__mcmp+0x2a>
3418b5f0:	3314      	adds	r3, #20
3418b5f2:	3114      	adds	r1, #20
3418b5f4:	eb03 0482 	add.w	r4, r3, r2, lsl #2
3418b5f8:	eb01 0182 	add.w	r1, r1, r2, lsl #2
3418b5fc:	f854 5d04 	ldr.w	r5, [r4, #-4]!
3418b600:	f851 2d04 	ldr.w	r2, [r1, #-4]!
3418b604:	4295      	cmp	r5, r2
3418b606:	d003      	beq.n	3418b610 <__mcmp+0x2c>
3418b608:	d205      	bcs.n	3418b616 <__mcmp+0x32>
3418b60a:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b60e:	bd30      	pop	{r4, r5, pc}
3418b610:	42a3      	cmp	r3, r4
3418b612:	d3f3      	bcc.n	3418b5fc <__mcmp+0x18>
3418b614:	e7fb      	b.n	3418b60e <__mcmp+0x2a>
3418b616:	2001      	movs	r0, #1
3418b618:	e7f9      	b.n	3418b60e <__mcmp+0x2a>
	...

3418b61c <__mdiff>:
3418b61c:	e92d 4ff7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, sl, fp, lr}
3418b620:	468a      	mov	sl, r1
3418b622:	4606      	mov	r6, r0
3418b624:	4611      	mov	r1, r2
3418b626:	4614      	mov	r4, r2
3418b628:	4650      	mov	r0, sl
3418b62a:	f7ff ffdb 	bl	3418b5e4 <__mcmp>
3418b62e:	1e05      	subs	r5, r0, #0
3418b630:	d112      	bne.n	3418b658 <__mdiff+0x3c>
3418b632:	4629      	mov	r1, r5
3418b634:	4630      	mov	r0, r6
3418b636:	f7ff fd59 	bl	3418b0ec <_Balloc>
3418b63a:	4602      	mov	r2, r0
3418b63c:	b928      	cbnz	r0, 3418b64a <__mdiff+0x2e>
3418b63e:	4b43      	ldr	r3, [pc, #268]	@ (3418b74c <__mdiff+0x130>)
3418b640:	f240 2137 	movw	r1, #567	@ 0x237
3418b644:	4842      	ldr	r0, [pc, #264]	@ (3418b750 <__mdiff+0x134>)
3418b646:	f000 fb53 	bl	3418bcf0 <__assert_func>
3418b64a:	2301      	movs	r3, #1
3418b64c:	e9c0 3504 	strd	r3, r5, [r0, #16]
3418b650:	4610      	mov	r0, r2
3418b652:	b003      	add	sp, #12
3418b654:	e8bd 8ff0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, fp, pc}
3418b658:	bfbc      	itt	lt
3418b65a:	4653      	movlt	r3, sl
3418b65c:	46a2      	movlt	sl, r4
3418b65e:	4630      	mov	r0, r6
3418b660:	bfb8      	it	lt
3418b662:	2501      	movlt	r5, #1
3418b664:	f8da 1004 	ldr.w	r1, [sl, #4]
3418b668:	bfb4      	ite	lt
3418b66a:	461c      	movlt	r4, r3
3418b66c:	2500      	movge	r5, #0
3418b66e:	f7ff fd3d 	bl	3418b0ec <_Balloc>
3418b672:	4602      	mov	r2, r0
3418b674:	b918      	cbnz	r0, 3418b67e <__mdiff+0x62>
3418b676:	4b35      	ldr	r3, [pc, #212]	@ (3418b74c <__mdiff+0x130>)
3418b678:	f240 2145 	movw	r1, #581	@ 0x245
3418b67c:	e7e2      	b.n	3418b644 <__mdiff+0x28>
3418b67e:	f8da 7010 	ldr.w	r7, [sl, #16]
3418b682:	f10a 0914 	add.w	r9, sl, #20
3418b686:	f104 0e14 	add.w	lr, r4, #20
3418b68a:	6926      	ldr	r6, [r4, #16]
3418b68c:	60c5      	str	r5, [r0, #12]
3418b68e:	f100 0514 	add.w	r5, r0, #20
3418b692:	f10a 0310 	add.w	r3, sl, #16
3418b696:	eb09 0887 	add.w	r8, r9, r7, lsl #2
3418b69a:	eb0e 0686 	add.w	r6, lr, r6, lsl #2
3418b69e:	46ab      	mov	fp, r5
3418b6a0:	f04f 0c00 	mov.w	ip, #0
3418b6a4:	9301      	str	r3, [sp, #4]
3418b6a6:	9b01      	ldr	r3, [sp, #4]
3418b6a8:	f85e 0b04 	ldr.w	r0, [lr], #4
3418b6ac:	f853 af04 	ldr.w	sl, [r3, #4]!
3418b6b0:	4576      	cmp	r6, lr
3418b6b2:	9301      	str	r3, [sp, #4]
3418b6b4:	fa1f f38a 	uxth.w	r3, sl
3418b6b8:	4619      	mov	r1, r3
3418b6ba:	b283      	uxth	r3, r0
3418b6bc:	ea4f 4010 	mov.w	r0, r0, lsr #16
3418b6c0:	eba1 0303 	sub.w	r3, r1, r3
3418b6c4:	ebc0 401a 	rsb	r0, r0, sl, lsr #16
3418b6c8:	4463      	add	r3, ip
3418b6ca:	eb00 4023 	add.w	r0, r0, r3, asr #16
3418b6ce:	b29b      	uxth	r3, r3
3418b6d0:	ea4f 4c20 	mov.w	ip, r0, asr #16
3418b6d4:	ea43 4300 	orr.w	r3, r3, r0, lsl #16
3418b6d8:	f84b 3b04 	str.w	r3, [fp], #4
3418b6dc:	d8e3      	bhi.n	3418b6a6 <__mdiff+0x8a>
3418b6de:	1b33      	subs	r3, r6, r4
3418b6e0:	3415      	adds	r4, #21
3418b6e2:	3b15      	subs	r3, #21
3418b6e4:	f023 0303 	bic.w	r3, r3, #3
3418b6e8:	42a6      	cmp	r6, r4
3418b6ea:	bf38      	it	cc
3418b6ec:	2300      	movcc	r3, #0
3418b6ee:	18e8      	adds	r0, r5, r3
3418b6f0:	444b      	add	r3, r9
3418b6f2:	eba5 0509 	sub.w	r5, r5, r9
3418b6f6:	1d1c      	adds	r4, r3, #4
3418b6f8:	3004      	adds	r0, #4
3418b6fa:	4626      	mov	r6, r4
3418b6fc:	4546      	cmp	r6, r8
3418b6fe:	eb06 0e05 	add.w	lr, r6, r5
3418b702:	d30e      	bcc.n	3418b722 <__mdiff+0x106>
3418b704:	f108 0103 	add.w	r1, r8, #3
3418b708:	3301      	adds	r3, #1
3418b70a:	1b09      	subs	r1, r1, r4
3418b70c:	f021 0103 	bic.w	r1, r1, #3
3418b710:	4598      	cmp	r8, r3
3418b712:	bf38      	it	cc
3418b714:	2100      	movcc	r1, #0
3418b716:	4401      	add	r1, r0
3418b718:	f851 3d04 	ldr.w	r3, [r1, #-4]!
3418b71c:	b1a3      	cbz	r3, 3418b748 <__mdiff+0x12c>
3418b71e:	6117      	str	r7, [r2, #16]
3418b720:	e796      	b.n	3418b650 <__mdiff+0x34>
3418b722:	f856 1b04 	ldr.w	r1, [r6], #4
3418b726:	46e2      	mov	sl, ip
3418b728:	fa1f fc81 	uxth.w	ip, r1
3418b72c:	ea4f 4911 	mov.w	r9, r1, lsr #16
3418b730:	4451      	add	r1, sl
3418b732:	44d4      	add	ip, sl
3418b734:	b289      	uxth	r1, r1
3418b736:	eb09 492c 	add.w	r9, r9, ip, asr #16
3418b73a:	ea41 4109 	orr.w	r1, r1, r9, lsl #16
3418b73e:	ea4f 4c29 	mov.w	ip, r9, asr #16
3418b742:	f8ce 1000 	str.w	r1, [lr]
3418b746:	e7d9      	b.n	3418b6fc <__mdiff+0xe0>
3418b748:	3f01      	subs	r7, #1
3418b74a:	e7e5      	b.n	3418b718 <__mdiff+0xfc>
3418b74c:	3418c130 	.word	0x3418c130
3418b750:	3418c141 	.word	0x3418c141

3418b754 <__d2b>:
3418b754:	e92d 43f7 	stmdb	sp!, {r0, r1, r2, r4, r5, r6, r7, r8, r9, lr}
3418b758:	460f      	mov	r7, r1
3418b75a:	2101      	movs	r1, #1
3418b75c:	4616      	mov	r6, r2
3418b75e:	ec59 8b10 	vmov	r8, r9, d0
3418b762:	f7ff fcc3 	bl	3418b0ec <_Balloc>
3418b766:	4604      	mov	r4, r0
3418b768:	b930      	cbnz	r0, 3418b778 <__d2b+0x24>
3418b76a:	4602      	mov	r2, r0
3418b76c:	4b23      	ldr	r3, [pc, #140]	@ (3418b7fc <__d2b+0xa8>)
3418b76e:	f240 310f 	movw	r1, #783	@ 0x30f
3418b772:	4823      	ldr	r0, [pc, #140]	@ (3418b800 <__d2b+0xac>)
3418b774:	f000 fabc 	bl	3418bcf0 <__assert_func>
3418b778:	f3c9 550a 	ubfx	r5, r9, #20, #11
3418b77c:	f3c9 0313 	ubfx	r3, r9, #0, #20
3418b780:	b10d      	cbz	r5, 3418b786 <__d2b+0x32>
3418b782:	f443 1380 	orr.w	r3, r3, #1048576	@ 0x100000
3418b786:	9301      	str	r3, [sp, #4]
3418b788:	f1b8 0300 	subs.w	r3, r8, #0
3418b78c:	d023      	beq.n	3418b7d6 <__d2b+0x82>
3418b78e:	4668      	mov	r0, sp
3418b790:	9300      	str	r3, [sp, #0]
3418b792:	f7ff fd72 	bl	3418b27a <__lo0bits>
3418b796:	9900      	ldr	r1, [sp, #0]
3418b798:	b1d8      	cbz	r0, 3418b7d2 <__d2b+0x7e>
3418b79a:	9a01      	ldr	r2, [sp, #4]
3418b79c:	f1c0 0320 	rsb	r3, r0, #32
3418b7a0:	fa02 f303 	lsl.w	r3, r2, r3
3418b7a4:	40c2      	lsrs	r2, r0
3418b7a6:	430b      	orrs	r3, r1
3418b7a8:	9201      	str	r2, [sp, #4]
3418b7aa:	6163      	str	r3, [r4, #20]
3418b7ac:	9b01      	ldr	r3, [sp, #4]
3418b7ae:	2b00      	cmp	r3, #0
3418b7b0:	61a3      	str	r3, [r4, #24]
3418b7b2:	bf0c      	ite	eq
3418b7b4:	2201      	moveq	r2, #1
3418b7b6:	2202      	movne	r2, #2
3418b7b8:	6122      	str	r2, [r4, #16]
3418b7ba:	b1a5      	cbz	r5, 3418b7e6 <__d2b+0x92>
3418b7bc:	f2a5 4533 	subw	r5, r5, #1075	@ 0x433
3418b7c0:	4405      	add	r5, r0
3418b7c2:	f1c0 0035 	rsb	r0, r0, #53	@ 0x35
3418b7c6:	603d      	str	r5, [r7, #0]
3418b7c8:	6030      	str	r0, [r6, #0]
3418b7ca:	4620      	mov	r0, r4
3418b7cc:	b003      	add	sp, #12
3418b7ce:	e8bd 83f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, pc}
3418b7d2:	6161      	str	r1, [r4, #20]
3418b7d4:	e7ea      	b.n	3418b7ac <__d2b+0x58>
3418b7d6:	a801      	add	r0, sp, #4
3418b7d8:	f7ff fd4f 	bl	3418b27a <__lo0bits>
3418b7dc:	9b01      	ldr	r3, [sp, #4]
3418b7de:	3020      	adds	r0, #32
3418b7e0:	2201      	movs	r2, #1
3418b7e2:	6163      	str	r3, [r4, #20]
3418b7e4:	e7e8      	b.n	3418b7b8 <__d2b+0x64>
3418b7e6:	f2a0 4032 	subw	r0, r0, #1074	@ 0x432
3418b7ea:	eb04 0382 	add.w	r3, r4, r2, lsl #2
3418b7ee:	6038      	str	r0, [r7, #0]
3418b7f0:	6918      	ldr	r0, [r3, #16]
3418b7f2:	f7ff fd23 	bl	3418b23c <__hi0bits>
3418b7f6:	ebc0 1042 	rsb	r0, r0, r2, lsl #5
3418b7fa:	e7e5      	b.n	3418b7c8 <__d2b+0x74>
3418b7fc:	3418c130 	.word	0x3418c130
3418b800:	3418c141 	.word	0x3418c141

3418b804 <__sfputc_r>:
3418b804:	6893      	ldr	r3, [r2, #8]
3418b806:	3b01      	subs	r3, #1
3418b808:	2b00      	cmp	r3, #0
3418b80a:	b410      	push	{r4}
3418b80c:	6093      	str	r3, [r2, #8]
3418b80e:	da08      	bge.n	3418b822 <__sfputc_r+0x1e>
3418b810:	6994      	ldr	r4, [r2, #24]
3418b812:	42a3      	cmp	r3, r4
3418b814:	db01      	blt.n	3418b81a <__sfputc_r+0x16>
3418b816:	290a      	cmp	r1, #10
3418b818:	d103      	bne.n	3418b822 <__sfputc_r+0x1e>
3418b81a:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b81e:	f7fe bc61 	b.w	3418a0e4 <__swbuf_r>
3418b822:	6813      	ldr	r3, [r2, #0]
3418b824:	1c58      	adds	r0, r3, #1
3418b826:	6010      	str	r0, [r2, #0]
3418b828:	4608      	mov	r0, r1
3418b82a:	7019      	strb	r1, [r3, #0]
3418b82c:	f85d 4b04 	ldr.w	r4, [sp], #4
3418b830:	4770      	bx	lr

3418b832 <__sfputs_r>:
3418b832:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418b834:	4606      	mov	r6, r0
3418b836:	460f      	mov	r7, r1
3418b838:	4614      	mov	r4, r2
3418b83a:	18d5      	adds	r5, r2, r3
3418b83c:	42ac      	cmp	r4, r5
3418b83e:	d101      	bne.n	3418b844 <__sfputs_r+0x12>
3418b840:	2000      	movs	r0, #0
3418b842:	e007      	b.n	3418b854 <__sfputs_r+0x22>
3418b844:	463a      	mov	r2, r7
3418b846:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b84a:	4630      	mov	r0, r6
3418b84c:	f7ff ffda 	bl	3418b804 <__sfputc_r>
3418b850:	1c43      	adds	r3, r0, #1
3418b852:	d1f3      	bne.n	3418b83c <__sfputs_r+0xa>
3418b854:	bdf8      	pop	{r3, r4, r5, r6, r7, pc}
	...

3418b858 <_vfiprintf_r>:
3418b858:	e92d 47f0 	stmdb	sp!, {r4, r5, r6, r7, r8, r9, sl, lr}
3418b85c:	460d      	mov	r5, r1
3418b85e:	b09c      	sub	sp, #112	@ 0x70
3418b860:	4614      	mov	r4, r2
3418b862:	461f      	mov	r7, r3
3418b864:	4606      	mov	r6, r0
3418b866:	b118      	cbz	r0, 3418b870 <_vfiprintf_r+0x18>
3418b868:	6a03      	ldr	r3, [r0, #32]
3418b86a:	b90b      	cbnz	r3, 3418b870 <_vfiprintf_r+0x18>
3418b86c:	f7fe fb50 	bl	34189f10 <__sinit>
3418b870:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b872:	07d9      	lsls	r1, r3, #31
3418b874:	d405      	bmi.n	3418b882 <_vfiprintf_r+0x2a>
3418b876:	89ab      	ldrh	r3, [r5, #12]
3418b878:	059a      	lsls	r2, r3, #22
3418b87a:	d402      	bmi.n	3418b882 <_vfiprintf_r+0x2a>
3418b87c:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b87e:	f7fe fd40 	bl	3418a302 <__retarget_lock_acquire_recursive>
3418b882:	89ab      	ldrh	r3, [r5, #12]
3418b884:	071b      	lsls	r3, r3, #28
3418b886:	d501      	bpl.n	3418b88c <_vfiprintf_r+0x34>
3418b888:	692b      	ldr	r3, [r5, #16]
3418b88a:	b99b      	cbnz	r3, 3418b8b4 <_vfiprintf_r+0x5c>
3418b88c:	4629      	mov	r1, r5
3418b88e:	4630      	mov	r0, r6
3418b890:	f7fe fc66 	bl	3418a160 <__swsetup_r>
3418b894:	b170      	cbz	r0, 3418b8b4 <_vfiprintf_r+0x5c>
3418b896:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418b898:	07dc      	lsls	r4, r3, #31
3418b89a:	d504      	bpl.n	3418b8a6 <_vfiprintf_r+0x4e>
3418b89c:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418b8a0:	b01c      	add	sp, #112	@ 0x70
3418b8a2:	e8bd 87f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, r9, sl, pc}
3418b8a6:	89ab      	ldrh	r3, [r5, #12]
3418b8a8:	0598      	lsls	r0, r3, #22
3418b8aa:	d4f7      	bmi.n	3418b89c <_vfiprintf_r+0x44>
3418b8ac:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418b8ae:	f7fe fd29 	bl	3418a304 <__retarget_lock_release_recursive>
3418b8b2:	e7f3      	b.n	3418b89c <_vfiprintf_r+0x44>
3418b8b4:	2300      	movs	r3, #0
3418b8b6:	9703      	str	r7, [sp, #12]
3418b8b8:	f04f 0801 	mov.w	r8, #1
3418b8bc:	4f6b      	ldr	r7, [pc, #428]	@ (3418ba6c <_vfiprintf_r+0x214>)
3418b8be:	9309      	str	r3, [sp, #36]	@ 0x24
3418b8c0:	2320      	movs	r3, #32
3418b8c2:	f88d 3029 	strb.w	r3, [sp, #41]	@ 0x29
3418b8c6:	2330      	movs	r3, #48	@ 0x30
3418b8c8:	f88d 302a 	strb.w	r3, [sp, #42]	@ 0x2a
3418b8cc:	4623      	mov	r3, r4
3418b8ce:	4699      	mov	r9, r3
3418b8d0:	f813 2b01 	ldrb.w	r2, [r3], #1
3418b8d4:	b10a      	cbz	r2, 3418b8da <_vfiprintf_r+0x82>
3418b8d6:	2a25      	cmp	r2, #37	@ 0x25
3418b8d8:	d1f9      	bne.n	3418b8ce <_vfiprintf_r+0x76>
3418b8da:	ebb9 0a04 	subs.w	sl, r9, r4
3418b8de:	d00b      	beq.n	3418b8f8 <_vfiprintf_r+0xa0>
3418b8e0:	4653      	mov	r3, sl
3418b8e2:	4622      	mov	r2, r4
3418b8e4:	4629      	mov	r1, r5
3418b8e6:	4630      	mov	r0, r6
3418b8e8:	f7ff ffa3 	bl	3418b832 <__sfputs_r>
3418b8ec:	3001      	adds	r0, #1
3418b8ee:	f000 80a4 	beq.w	3418ba3a <_vfiprintf_r+0x1e2>
3418b8f2:	9a09      	ldr	r2, [sp, #36]	@ 0x24
3418b8f4:	4452      	add	r2, sl
3418b8f6:	9209      	str	r2, [sp, #36]	@ 0x24
3418b8f8:	f899 3000 	ldrb.w	r3, [r9]
3418b8fc:	2b00      	cmp	r3, #0
3418b8fe:	f000 809c 	beq.w	3418ba3a <_vfiprintf_r+0x1e2>
3418b902:	2300      	movs	r3, #0
3418b904:	f04f 32ff 	mov.w	r2, #4294967295	@ 0xffffffff
3418b908:	f109 0901 	add.w	r9, r9, #1
3418b90c:	9304      	str	r3, [sp, #16]
3418b90e:	9307      	str	r3, [sp, #28]
3418b910:	f88d 3053 	strb.w	r3, [sp, #83]	@ 0x53
3418b914:	931a      	str	r3, [sp, #104]	@ 0x68
3418b916:	e9cd 2305 	strd	r2, r3, [sp, #20]
3418b91a:	464c      	mov	r4, r9
3418b91c:	2205      	movs	r2, #5
3418b91e:	4853      	ldr	r0, [pc, #332]	@ (3418ba6c <_vfiprintf_r+0x214>)
3418b920:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b924:	f7fe fcef 	bl	3418a306 <memchr>
3418b928:	9b04      	ldr	r3, [sp, #16]
3418b92a:	b9d0      	cbnz	r0, 3418b962 <_vfiprintf_r+0x10a>
3418b92c:	06d9      	lsls	r1, r3, #27
3418b92e:	bf44      	itt	mi
3418b930:	2220      	movmi	r2, #32
3418b932:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b936:	071a      	lsls	r2, r3, #28
3418b938:	bf44      	itt	mi
3418b93a:	222b      	movmi	r2, #43	@ 0x2b
3418b93c:	f88d 2053 	strbmi.w	r2, [sp, #83]	@ 0x53
3418b940:	f899 2000 	ldrb.w	r2, [r9]
3418b944:	2a2a      	cmp	r2, #42	@ 0x2a
3418b946:	d013      	beq.n	3418b970 <_vfiprintf_r+0x118>
3418b948:	9a07      	ldr	r2, [sp, #28]
3418b94a:	464c      	mov	r4, r9
3418b94c:	2000      	movs	r0, #0
3418b94e:	f04f 0c0a 	mov.w	ip, #10
3418b952:	4621      	mov	r1, r4
3418b954:	f811 3b01 	ldrb.w	r3, [r1], #1
3418b958:	3b30      	subs	r3, #48	@ 0x30
3418b95a:	2b09      	cmp	r3, #9
3418b95c:	d949      	bls.n	3418b9f2 <_vfiprintf_r+0x19a>
3418b95e:	b968      	cbnz	r0, 3418b97c <_vfiprintf_r+0x124>
3418b960:	e013      	b.n	3418b98a <_vfiprintf_r+0x132>
3418b962:	1bc0      	subs	r0, r0, r7
3418b964:	46a1      	mov	r9, r4
3418b966:	fa08 f000 	lsl.w	r0, r8, r0
3418b96a:	4318      	orrs	r0, r3
3418b96c:	9004      	str	r0, [sp, #16]
3418b96e:	e7d4      	b.n	3418b91a <_vfiprintf_r+0xc2>
3418b970:	9a03      	ldr	r2, [sp, #12]
3418b972:	1d11      	adds	r1, r2, #4
3418b974:	6812      	ldr	r2, [r2, #0]
3418b976:	2a00      	cmp	r2, #0
3418b978:	9103      	str	r1, [sp, #12]
3418b97a:	db01      	blt.n	3418b980 <_vfiprintf_r+0x128>
3418b97c:	9207      	str	r2, [sp, #28]
3418b97e:	e004      	b.n	3418b98a <_vfiprintf_r+0x132>
3418b980:	4252      	negs	r2, r2
3418b982:	f043 0302 	orr.w	r3, r3, #2
3418b986:	9207      	str	r2, [sp, #28]
3418b988:	9304      	str	r3, [sp, #16]
3418b98a:	7823      	ldrb	r3, [r4, #0]
3418b98c:	2b2e      	cmp	r3, #46	@ 0x2e
3418b98e:	d10a      	bne.n	3418b9a6 <_vfiprintf_r+0x14e>
3418b990:	7863      	ldrb	r3, [r4, #1]
3418b992:	2b2a      	cmp	r3, #42	@ 0x2a
3418b994:	d132      	bne.n	3418b9fc <_vfiprintf_r+0x1a4>
3418b996:	9b03      	ldr	r3, [sp, #12]
3418b998:	3402      	adds	r4, #2
3418b99a:	1d1a      	adds	r2, r3, #4
3418b99c:	681b      	ldr	r3, [r3, #0]
3418b99e:	ea43 73e3 	orr.w	r3, r3, r3, asr #31
3418b9a2:	9203      	str	r2, [sp, #12]
3418b9a4:	9305      	str	r3, [sp, #20]
3418b9a6:	f8df 90d4 	ldr.w	r9, [pc, #212]	@ 3418ba7c <_vfiprintf_r+0x224>
3418b9aa:	2203      	movs	r2, #3
3418b9ac:	7821      	ldrb	r1, [r4, #0]
3418b9ae:	4648      	mov	r0, r9
3418b9b0:	f7fe fca9 	bl	3418a306 <memchr>
3418b9b4:	b138      	cbz	r0, 3418b9c6 <_vfiprintf_r+0x16e>
3418b9b6:	eba0 0009 	sub.w	r0, r0, r9
3418b9ba:	2240      	movs	r2, #64	@ 0x40
3418b9bc:	9b04      	ldr	r3, [sp, #16]
3418b9be:	3401      	adds	r4, #1
3418b9c0:	4082      	lsls	r2, r0
3418b9c2:	4313      	orrs	r3, r2
3418b9c4:	9304      	str	r3, [sp, #16]
3418b9c6:	f814 1b01 	ldrb.w	r1, [r4], #1
3418b9ca:	2206      	movs	r2, #6
3418b9cc:	4828      	ldr	r0, [pc, #160]	@ (3418ba70 <_vfiprintf_r+0x218>)
3418b9ce:	f88d 1028 	strb.w	r1, [sp, #40]	@ 0x28
3418b9d2:	f7fe fc98 	bl	3418a306 <memchr>
3418b9d6:	2800      	cmp	r0, #0
3418b9d8:	d03e      	beq.n	3418ba58 <_vfiprintf_r+0x200>
3418b9da:	4826      	ldr	r0, [pc, #152]	@ (3418ba74 <_vfiprintf_r+0x21c>)
3418b9dc:	bb18      	cbnz	r0, 3418ba26 <_vfiprintf_r+0x1ce>
3418b9de:	9b03      	ldr	r3, [sp, #12]
3418b9e0:	3307      	adds	r3, #7
3418b9e2:	f023 0307 	bic.w	r3, r3, #7
3418b9e6:	3308      	adds	r3, #8
3418b9e8:	9303      	str	r3, [sp, #12]
3418b9ea:	9b09      	ldr	r3, [sp, #36]	@ 0x24
3418b9ec:	4403      	add	r3, r0
3418b9ee:	9309      	str	r3, [sp, #36]	@ 0x24
3418b9f0:	e76c      	b.n	3418b8cc <_vfiprintf_r+0x74>
3418b9f2:	fb0c 3202 	mla	r2, ip, r2, r3
3418b9f6:	460c      	mov	r4, r1
3418b9f8:	2001      	movs	r0, #1
3418b9fa:	e7aa      	b.n	3418b952 <_vfiprintf_r+0xfa>
3418b9fc:	2300      	movs	r3, #0
3418b9fe:	3401      	adds	r4, #1
3418ba00:	f04f 0c0a 	mov.w	ip, #10
3418ba04:	4619      	mov	r1, r3
3418ba06:	9305      	str	r3, [sp, #20]
3418ba08:	4620      	mov	r0, r4
3418ba0a:	f810 2b01 	ldrb.w	r2, [r0], #1
3418ba0e:	3a30      	subs	r2, #48	@ 0x30
3418ba10:	2a09      	cmp	r2, #9
3418ba12:	d903      	bls.n	3418ba1c <_vfiprintf_r+0x1c4>
3418ba14:	2b00      	cmp	r3, #0
3418ba16:	d0c6      	beq.n	3418b9a6 <_vfiprintf_r+0x14e>
3418ba18:	9105      	str	r1, [sp, #20]
3418ba1a:	e7c4      	b.n	3418b9a6 <_vfiprintf_r+0x14e>
3418ba1c:	fb0c 2101 	mla	r1, ip, r1, r2
3418ba20:	4604      	mov	r4, r0
3418ba22:	2301      	movs	r3, #1
3418ba24:	e7f0      	b.n	3418ba08 <_vfiprintf_r+0x1b0>
3418ba26:	ab03      	add	r3, sp, #12
3418ba28:	462a      	mov	r2, r5
3418ba2a:	a904      	add	r1, sp, #16
3418ba2c:	4630      	mov	r0, r6
3418ba2e:	9300      	str	r3, [sp, #0]
3418ba30:	4b11      	ldr	r3, [pc, #68]	@ (3418ba78 <_vfiprintf_r+0x220>)
3418ba32:	f7fd fe2d 	bl	34189690 <_printf_float>
3418ba36:	1c43      	adds	r3, r0, #1
3418ba38:	d1d7      	bne.n	3418b9ea <_vfiprintf_r+0x192>
3418ba3a:	6e6b      	ldr	r3, [r5, #100]	@ 0x64
3418ba3c:	07d9      	lsls	r1, r3, #31
3418ba3e:	d405      	bmi.n	3418ba4c <_vfiprintf_r+0x1f4>
3418ba40:	89ab      	ldrh	r3, [r5, #12]
3418ba42:	059a      	lsls	r2, r3, #22
3418ba44:	d402      	bmi.n	3418ba4c <_vfiprintf_r+0x1f4>
3418ba46:	6da8      	ldr	r0, [r5, #88]	@ 0x58
3418ba48:	f7fe fc5c 	bl	3418a304 <__retarget_lock_release_recursive>
3418ba4c:	89ab      	ldrh	r3, [r5, #12]
3418ba4e:	065b      	lsls	r3, r3, #25
3418ba50:	f53f af24 	bmi.w	3418b89c <_vfiprintf_r+0x44>
3418ba54:	9809      	ldr	r0, [sp, #36]	@ 0x24
3418ba56:	e723      	b.n	3418b8a0 <_vfiprintf_r+0x48>
3418ba58:	ab03      	add	r3, sp, #12
3418ba5a:	462a      	mov	r2, r5
3418ba5c:	a904      	add	r1, sp, #16
3418ba5e:	4630      	mov	r0, r6
3418ba60:	9300      	str	r3, [sp, #0]
3418ba62:	4b05      	ldr	r3, [pc, #20]	@ (3418ba78 <_vfiprintf_r+0x220>)
3418ba64:	f7fe f8a0 	bl	34189ba8 <_printf_i>
3418ba68:	e7e5      	b.n	3418ba36 <_vfiprintf_r+0x1de>
3418ba6a:	bf00      	nop
3418ba6c:	3418c19a 	.word	0x3418c19a
3418ba70:	3418c1a4 	.word	0x3418c1a4
3418ba74:	34189691 	.word	0x34189691
3418ba78:	3418b833 	.word	0x3418b833
3418ba7c:	3418c1a0 	.word	0x3418c1a0

3418ba80 <__sflush_r>:
3418ba80:	f9b1 200c 	ldrsh.w	r2, [r1, #12]
3418ba84:	e92d 41f0 	stmdb	sp!, {r4, r5, r6, r7, r8, lr}
3418ba88:	0716      	lsls	r6, r2, #28
3418ba8a:	4605      	mov	r5, r0
3418ba8c:	460c      	mov	r4, r1
3418ba8e:	d451      	bmi.n	3418bb34 <__sflush_r+0xb4>
3418ba90:	684b      	ldr	r3, [r1, #4]
3418ba92:	2b00      	cmp	r3, #0
3418ba94:	dc02      	bgt.n	3418ba9c <__sflush_r+0x1c>
3418ba96:	6c0b      	ldr	r3, [r1, #64]	@ 0x40
3418ba98:	2b00      	cmp	r3, #0
3418ba9a:	dd49      	ble.n	3418bb30 <__sflush_r+0xb0>
3418ba9c:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418ba9e:	2e00      	cmp	r6, #0
3418baa0:	d046      	beq.n	3418bb30 <__sflush_r+0xb0>
3418baa2:	2300      	movs	r3, #0
3418baa4:	f412 5280 	ands.w	r2, r2, #4096	@ 0x1000
3418baa8:	682f      	ldr	r7, [r5, #0]
3418baaa:	602b      	str	r3, [r5, #0]
3418baac:	d031      	beq.n	3418bb12 <__sflush_r+0x92>
3418baae:	6d62      	ldr	r2, [r4, #84]	@ 0x54
3418bab0:	89a3      	ldrh	r3, [r4, #12]
3418bab2:	0759      	lsls	r1, r3, #29
3418bab4:	d505      	bpl.n	3418bac2 <__sflush_r+0x42>
3418bab6:	6863      	ldr	r3, [r4, #4]
3418bab8:	1ad2      	subs	r2, r2, r3
3418baba:	6b63      	ldr	r3, [r4, #52]	@ 0x34
3418babc:	b10b      	cbz	r3, 3418bac2 <__sflush_r+0x42>
3418babe:	6c23      	ldr	r3, [r4, #64]	@ 0x40
3418bac0:	1ad2      	subs	r2, r2, r3
3418bac2:	2300      	movs	r3, #0
3418bac4:	6ae6      	ldr	r6, [r4, #44]	@ 0x2c
3418bac6:	6a21      	ldr	r1, [r4, #32]
3418bac8:	4628      	mov	r0, r5
3418baca:	47b0      	blx	r6
3418bacc:	1c42      	adds	r2, r0, #1
3418bace:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418bad2:	d106      	bne.n	3418bae2 <__sflush_r+0x62>
3418bad4:	6829      	ldr	r1, [r5, #0]
3418bad6:	291d      	cmp	r1, #29
3418bad8:	d845      	bhi.n	3418bb66 <__sflush_r+0xe6>
3418bada:	4a28      	ldr	r2, [pc, #160]	@ (3418bb7c <__sflush_r+0xfc>)
3418badc:	40ca      	lsrs	r2, r1
3418bade:	07d6      	lsls	r6, r2, #31
3418bae0:	d541      	bpl.n	3418bb66 <__sflush_r+0xe6>
3418bae2:	2200      	movs	r2, #0
3418bae4:	04d9      	lsls	r1, r3, #19
3418bae6:	6062      	str	r2, [r4, #4]
3418bae8:	6922      	ldr	r2, [r4, #16]
3418baea:	6022      	str	r2, [r4, #0]
3418baec:	d504      	bpl.n	3418baf8 <__sflush_r+0x78>
3418baee:	1c42      	adds	r2, r0, #1
3418baf0:	d101      	bne.n	3418baf6 <__sflush_r+0x76>
3418baf2:	682b      	ldr	r3, [r5, #0]
3418baf4:	b903      	cbnz	r3, 3418baf8 <__sflush_r+0x78>
3418baf6:	6560      	str	r0, [r4, #84]	@ 0x54
3418baf8:	6b61      	ldr	r1, [r4, #52]	@ 0x34
3418bafa:	602f      	str	r7, [r5, #0]
3418bafc:	b1c1      	cbz	r1, 3418bb30 <__sflush_r+0xb0>
3418bafe:	f104 0344 	add.w	r3, r4, #68	@ 0x44
3418bb02:	4299      	cmp	r1, r3
3418bb04:	d002      	beq.n	3418bb0c <__sflush_r+0x8c>
3418bb06:	4628      	mov	r0, r5
3418bb08:	f7ff f9f0 	bl	3418aeec <_free_r>
3418bb0c:	2300      	movs	r3, #0
3418bb0e:	6363      	str	r3, [r4, #52]	@ 0x34
3418bb10:	e00e      	b.n	3418bb30 <__sflush_r+0xb0>
3418bb12:	2301      	movs	r3, #1
3418bb14:	6a21      	ldr	r1, [r4, #32]
3418bb16:	4628      	mov	r0, r5
3418bb18:	47b0      	blx	r6
3418bb1a:	4602      	mov	r2, r0
3418bb1c:	1c50      	adds	r0, r2, #1
3418bb1e:	d1c7      	bne.n	3418bab0 <__sflush_r+0x30>
3418bb20:	682b      	ldr	r3, [r5, #0]
3418bb22:	2b00      	cmp	r3, #0
3418bb24:	d0c4      	beq.n	3418bab0 <__sflush_r+0x30>
3418bb26:	2b1d      	cmp	r3, #29
3418bb28:	d001      	beq.n	3418bb2e <__sflush_r+0xae>
3418bb2a:	2b16      	cmp	r3, #22
3418bb2c:	d119      	bne.n	3418bb62 <__sflush_r+0xe2>
3418bb2e:	602f      	str	r7, [r5, #0]
3418bb30:	2000      	movs	r0, #0
3418bb32:	e01d      	b.n	3418bb70 <__sflush_r+0xf0>
3418bb34:	690f      	ldr	r7, [r1, #16]
3418bb36:	2f00      	cmp	r7, #0
3418bb38:	d0fa      	beq.n	3418bb30 <__sflush_r+0xb0>
3418bb3a:	0793      	lsls	r3, r2, #30
3418bb3c:	680e      	ldr	r6, [r1, #0]
3418bb3e:	600f      	str	r7, [r1, #0]
3418bb40:	bf0c      	ite	eq
3418bb42:	694b      	ldreq	r3, [r1, #20]
3418bb44:	2300      	movne	r3, #0
3418bb46:	eba6 0807 	sub.w	r8, r6, r7
3418bb4a:	608b      	str	r3, [r1, #8]
3418bb4c:	f1b8 0f00 	cmp.w	r8, #0
3418bb50:	ddee      	ble.n	3418bb30 <__sflush_r+0xb0>
3418bb52:	4643      	mov	r3, r8
3418bb54:	463a      	mov	r2, r7
3418bb56:	6a21      	ldr	r1, [r4, #32]
3418bb58:	4628      	mov	r0, r5
3418bb5a:	6aa6      	ldr	r6, [r4, #40]	@ 0x28
3418bb5c:	47b0      	blx	r6
3418bb5e:	2800      	cmp	r0, #0
3418bb60:	dc08      	bgt.n	3418bb74 <__sflush_r+0xf4>
3418bb62:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418bb66:	f043 0340 	orr.w	r3, r3, #64	@ 0x40
3418bb6a:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bb6e:	81a3      	strh	r3, [r4, #12]
3418bb70:	e8bd 81f0 	ldmia.w	sp!, {r4, r5, r6, r7, r8, pc}
3418bb74:	4407      	add	r7, r0
3418bb76:	eba8 0800 	sub.w	r8, r8, r0
3418bb7a:	e7e7      	b.n	3418bb4c <__sflush_r+0xcc>
3418bb7c:	20400001 	.word	0x20400001

3418bb80 <_fflush_r>:
3418bb80:	b538      	push	{r3, r4, r5, lr}
3418bb82:	690b      	ldr	r3, [r1, #16]
3418bb84:	4605      	mov	r5, r0
3418bb86:	460c      	mov	r4, r1
3418bb88:	b913      	cbnz	r3, 3418bb90 <_fflush_r+0x10>
3418bb8a:	2500      	movs	r5, #0
3418bb8c:	4628      	mov	r0, r5
3418bb8e:	bd38      	pop	{r3, r4, r5, pc}
3418bb90:	b118      	cbz	r0, 3418bb9a <_fflush_r+0x1a>
3418bb92:	6a03      	ldr	r3, [r0, #32]
3418bb94:	b90b      	cbnz	r3, 3418bb9a <_fflush_r+0x1a>
3418bb96:	f7fe f9bb 	bl	34189f10 <__sinit>
3418bb9a:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418bb9e:	2b00      	cmp	r3, #0
3418bba0:	d0f3      	beq.n	3418bb8a <_fflush_r+0xa>
3418bba2:	6e62      	ldr	r2, [r4, #100]	@ 0x64
3418bba4:	07d0      	lsls	r0, r2, #31
3418bba6:	d404      	bmi.n	3418bbb2 <_fflush_r+0x32>
3418bba8:	0599      	lsls	r1, r3, #22
3418bbaa:	d402      	bmi.n	3418bbb2 <_fflush_r+0x32>
3418bbac:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418bbae:	f7fe fba8 	bl	3418a302 <__retarget_lock_acquire_recursive>
3418bbb2:	4628      	mov	r0, r5
3418bbb4:	4621      	mov	r1, r4
3418bbb6:	f7ff ff63 	bl	3418ba80 <__sflush_r>
3418bbba:	6e63      	ldr	r3, [r4, #100]	@ 0x64
3418bbbc:	4605      	mov	r5, r0
3418bbbe:	07da      	lsls	r2, r3, #31
3418bbc0:	d4e4      	bmi.n	3418bb8c <_fflush_r+0xc>
3418bbc2:	89a3      	ldrh	r3, [r4, #12]
3418bbc4:	059b      	lsls	r3, r3, #22
3418bbc6:	d4e1      	bmi.n	3418bb8c <_fflush_r+0xc>
3418bbc8:	6da0      	ldr	r0, [r4, #88]	@ 0x58
3418bbca:	f7fe fb9b 	bl	3418a304 <__retarget_lock_release_recursive>
3418bbce:	e7dd      	b.n	3418bb8c <_fflush_r+0xc>

3418bbd0 <__swhatbuf_r>:
3418bbd0:	b570      	push	{r4, r5, r6, lr}
3418bbd2:	460c      	mov	r4, r1
3418bbd4:	f9b1 100e 	ldrsh.w	r1, [r1, #14]
3418bbd8:	b096      	sub	sp, #88	@ 0x58
3418bbda:	4615      	mov	r5, r2
3418bbdc:	2900      	cmp	r1, #0
3418bbde:	461e      	mov	r6, r3
3418bbe0:	da0a      	bge.n	3418bbf8 <__swhatbuf_r+0x28>
3418bbe2:	89a1      	ldrh	r1, [r4, #12]
3418bbe4:	f011 0180 	ands.w	r1, r1, #128	@ 0x80
3418bbe8:	d113      	bne.n	3418bc12 <__swhatbuf_r+0x42>
3418bbea:	f44f 6280 	mov.w	r2, #1024	@ 0x400
3418bbee:	2000      	movs	r0, #0
3418bbf0:	6031      	str	r1, [r6, #0]
3418bbf2:	602a      	str	r2, [r5, #0]
3418bbf4:	b016      	add	sp, #88	@ 0x58
3418bbf6:	bd70      	pop	{r4, r5, r6, pc}
3418bbf8:	466a      	mov	r2, sp
3418bbfa:	f000 f847 	bl	3418bc8c <_fstat_r>
3418bbfe:	2800      	cmp	r0, #0
3418bc00:	dbef      	blt.n	3418bbe2 <__swhatbuf_r+0x12>
3418bc02:	9901      	ldr	r1, [sp, #4]
3418bc04:	f401 4170 	and.w	r1, r1, #61440	@ 0xf000
3418bc08:	f5a1 5300 	sub.w	r3, r1, #8192	@ 0x2000
3418bc0c:	4259      	negs	r1, r3
3418bc0e:	4159      	adcs	r1, r3
3418bc10:	e7eb      	b.n	3418bbea <__swhatbuf_r+0x1a>
3418bc12:	2100      	movs	r1, #0
3418bc14:	2240      	movs	r2, #64	@ 0x40
3418bc16:	e7ea      	b.n	3418bbee <__swhatbuf_r+0x1e>

3418bc18 <__smakebuf_r>:
3418bc18:	898b      	ldrh	r3, [r1, #12]
3418bc1a:	b573      	push	{r0, r1, r4, r5, r6, lr}
3418bc1c:	079e      	lsls	r6, r3, #30
3418bc1e:	4605      	mov	r5, r0
3418bc20:	460c      	mov	r4, r1
3418bc22:	d507      	bpl.n	3418bc34 <__smakebuf_r+0x1c>
3418bc24:	f104 0347 	add.w	r3, r4, #71	@ 0x47
3418bc28:	6023      	str	r3, [r4, #0]
3418bc2a:	6123      	str	r3, [r4, #16]
3418bc2c:	2301      	movs	r3, #1
3418bc2e:	6163      	str	r3, [r4, #20]
3418bc30:	b002      	add	sp, #8
3418bc32:	bd70      	pop	{r4, r5, r6, pc}
3418bc34:	ab01      	add	r3, sp, #4
3418bc36:	466a      	mov	r2, sp
3418bc38:	f7ff ffca 	bl	3418bbd0 <__swhatbuf_r>
3418bc3c:	9e00      	ldr	r6, [sp, #0]
3418bc3e:	4628      	mov	r0, r5
3418bc40:	4631      	mov	r1, r6
3418bc42:	f7ff f9c7 	bl	3418afd4 <_malloc_r>
3418bc46:	f9b4 300c 	ldrsh.w	r3, [r4, #12]
3418bc4a:	b938      	cbnz	r0, 3418bc5c <__smakebuf_r+0x44>
3418bc4c:	059a      	lsls	r2, r3, #22
3418bc4e:	d4ef      	bmi.n	3418bc30 <__smakebuf_r+0x18>
3418bc50:	f023 0303 	bic.w	r3, r3, #3
3418bc54:	f043 0302 	orr.w	r3, r3, #2
3418bc58:	81a3      	strh	r3, [r4, #12]
3418bc5a:	e7e3      	b.n	3418bc24 <__smakebuf_r+0xc>
3418bc5c:	f043 0380 	orr.w	r3, r3, #128	@ 0x80
3418bc60:	6020      	str	r0, [r4, #0]
3418bc62:	81a3      	strh	r3, [r4, #12]
3418bc64:	9b01      	ldr	r3, [sp, #4]
3418bc66:	e9c4 0604 	strd	r0, r6, [r4, #16]
3418bc6a:	2b00      	cmp	r3, #0
3418bc6c:	d0e0      	beq.n	3418bc30 <__smakebuf_r+0x18>
3418bc6e:	f9b4 100e 	ldrsh.w	r1, [r4, #14]
3418bc72:	4628      	mov	r0, r5
3418bc74:	f000 f81c 	bl	3418bcb0 <_isatty_r>
3418bc78:	2800      	cmp	r0, #0
3418bc7a:	d0d9      	beq.n	3418bc30 <__smakebuf_r+0x18>
3418bc7c:	89a3      	ldrh	r3, [r4, #12]
3418bc7e:	f023 0303 	bic.w	r3, r3, #3
3418bc82:	f043 0301 	orr.w	r3, r3, #1
3418bc86:	81a3      	strh	r3, [r4, #12]
3418bc88:	e7d2      	b.n	3418bc30 <__smakebuf_r+0x18>
	...

3418bc8c <_fstat_r>:
3418bc8c:	b538      	push	{r3, r4, r5, lr}
3418bc8e:	2300      	movs	r3, #0
3418bc90:	4d06      	ldr	r5, [pc, #24]	@ (3418bcac <_fstat_r+0x20>)
3418bc92:	4604      	mov	r4, r0
3418bc94:	4608      	mov	r0, r1
3418bc96:	4611      	mov	r1, r2
3418bc98:	602b      	str	r3, [r5, #0]
3418bc9a:	f7fc fa1f 	bl	341880dc <_fstat>
3418bc9e:	1c43      	adds	r3, r0, #1
3418bca0:	d102      	bne.n	3418bca8 <_fstat_r+0x1c>
3418bca2:	682b      	ldr	r3, [r5, #0]
3418bca4:	b103      	cbz	r3, 3418bca8 <_fstat_r+0x1c>
3418bca6:	6023      	str	r3, [r4, #0]
3418bca8:	bd38      	pop	{r3, r4, r5, pc}
3418bcaa:	bf00      	nop
3418bcac:	341d8820 	.word	0x341d8820

3418bcb0 <_isatty_r>:
3418bcb0:	b538      	push	{r3, r4, r5, lr}
3418bcb2:	2300      	movs	r3, #0
3418bcb4:	4d05      	ldr	r5, [pc, #20]	@ (3418bccc <_isatty_r+0x1c>)
3418bcb6:	4604      	mov	r4, r0
3418bcb8:	4608      	mov	r0, r1
3418bcba:	602b      	str	r3, [r5, #0]
3418bcbc:	f7fc fa14 	bl	341880e8 <_isatty>
3418bcc0:	1c43      	adds	r3, r0, #1
3418bcc2:	d102      	bne.n	3418bcca <_isatty_r+0x1a>
3418bcc4:	682b      	ldr	r3, [r5, #0]
3418bcc6:	b103      	cbz	r3, 3418bcca <_isatty_r+0x1a>
3418bcc8:	6023      	str	r3, [r4, #0]
3418bcca:	bd38      	pop	{r3, r4, r5, pc}
3418bccc:	341d8820 	.word	0x341d8820

3418bcd0 <_sbrk_r>:
3418bcd0:	b538      	push	{r3, r4, r5, lr}
3418bcd2:	2300      	movs	r3, #0
3418bcd4:	4d05      	ldr	r5, [pc, #20]	@ (3418bcec <_sbrk_r+0x1c>)
3418bcd6:	4604      	mov	r4, r0
3418bcd8:	4608      	mov	r0, r1
3418bcda:	602b      	str	r3, [r5, #0]
3418bcdc:	f7fc fa08 	bl	341880f0 <_sbrk>
3418bce0:	1c43      	adds	r3, r0, #1
3418bce2:	d102      	bne.n	3418bcea <_sbrk_r+0x1a>
3418bce4:	682b      	ldr	r3, [r5, #0]
3418bce6:	b103      	cbz	r3, 3418bcea <_sbrk_r+0x1a>
3418bce8:	6023      	str	r3, [r4, #0]
3418bcea:	bd38      	pop	{r3, r4, r5, pc}
3418bcec:	341d8820 	.word	0x341d8820

3418bcf0 <__assert_func>:
3418bcf0:	b51f      	push	{r0, r1, r2, r3, r4, lr}
3418bcf2:	4614      	mov	r4, r2
3418bcf4:	461a      	mov	r2, r3
3418bcf6:	4b09      	ldr	r3, [pc, #36]	@ (3418bd1c <__assert_func+0x2c>)
3418bcf8:	4605      	mov	r5, r0
3418bcfa:	681b      	ldr	r3, [r3, #0]
3418bcfc:	68d8      	ldr	r0, [r3, #12]
3418bcfe:	b14c      	cbz	r4, 3418bd14 <__assert_func+0x24>
3418bd00:	4b07      	ldr	r3, [pc, #28]	@ (3418bd20 <__assert_func+0x30>)
3418bd02:	9100      	str	r1, [sp, #0]
3418bd04:	4907      	ldr	r1, [pc, #28]	@ (3418bd24 <__assert_func+0x34>)
3418bd06:	e9cd 3401 	strd	r3, r4, [sp, #4]
3418bd0a:	462b      	mov	r3, r5
3418bd0c:	f000 f842 	bl	3418bd94 <fiprintf>
3418bd10:	f000 f852 	bl	3418bdb8 <abort>
3418bd14:	4b04      	ldr	r3, [pc, #16]	@ (3418bd28 <__assert_func+0x38>)
3418bd16:	461c      	mov	r4, r3
3418bd18:	e7f3      	b.n	3418bd02 <__assert_func+0x12>
3418bd1a:	bf00      	nop
3418bd1c:	341d4228 	.word	0x341d4228
3418bd20:	3418c1b5 	.word	0x3418c1b5
3418bd24:	3418c1c2 	.word	0x3418c1c2
3418bd28:	3418c1f0 	.word	0x3418c1f0

3418bd2c <_calloc_r>:
3418bd2c:	b570      	push	{r4, r5, r6, lr}
3418bd2e:	fba1 5402 	umull	r5, r4, r1, r2
3418bd32:	b934      	cbnz	r4, 3418bd42 <_calloc_r+0x16>
3418bd34:	4629      	mov	r1, r5
3418bd36:	f7ff f94d 	bl	3418afd4 <_malloc_r>
3418bd3a:	4606      	mov	r6, r0
3418bd3c:	b928      	cbnz	r0, 3418bd4a <_calloc_r+0x1e>
3418bd3e:	4630      	mov	r0, r6
3418bd40:	bd70      	pop	{r4, r5, r6, pc}
3418bd42:	220c      	movs	r2, #12
3418bd44:	2600      	movs	r6, #0
3418bd46:	6002      	str	r2, [r0, #0]
3418bd48:	e7f9      	b.n	3418bd3e <_calloc_r+0x12>
3418bd4a:	462a      	mov	r2, r5
3418bd4c:	4621      	mov	r1, r4
3418bd4e:	f7fe fa5b 	bl	3418a208 <memset>
3418bd52:	e7f4      	b.n	3418bd3e <_calloc_r+0x12>

3418bd54 <__ascii_mbtowc>:
3418bd54:	b082      	sub	sp, #8
3418bd56:	b901      	cbnz	r1, 3418bd5a <__ascii_mbtowc+0x6>
3418bd58:	a901      	add	r1, sp, #4
3418bd5a:	b142      	cbz	r2, 3418bd6e <__ascii_mbtowc+0x1a>
3418bd5c:	b14b      	cbz	r3, 3418bd72 <__ascii_mbtowc+0x1e>
3418bd5e:	7813      	ldrb	r3, [r2, #0]
3418bd60:	600b      	str	r3, [r1, #0]
3418bd62:	7812      	ldrb	r2, [r2, #0]
3418bd64:	1e10      	subs	r0, r2, #0
3418bd66:	bf18      	it	ne
3418bd68:	2001      	movne	r0, #1
3418bd6a:	b002      	add	sp, #8
3418bd6c:	4770      	bx	lr
3418bd6e:	4610      	mov	r0, r2
3418bd70:	e7fb      	b.n	3418bd6a <__ascii_mbtowc+0x16>
3418bd72:	f06f 0001 	mvn.w	r0, #1
3418bd76:	e7f8      	b.n	3418bd6a <__ascii_mbtowc+0x16>

3418bd78 <__ascii_wctomb>:
3418bd78:	4603      	mov	r3, r0
3418bd7a:	4608      	mov	r0, r1
3418bd7c:	b141      	cbz	r1, 3418bd90 <__ascii_wctomb+0x18>
3418bd7e:	2aff      	cmp	r2, #255	@ 0xff
3418bd80:	d904      	bls.n	3418bd8c <__ascii_wctomb+0x14>
3418bd82:	228a      	movs	r2, #138	@ 0x8a
3418bd84:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bd88:	601a      	str	r2, [r3, #0]
3418bd8a:	4770      	bx	lr
3418bd8c:	2001      	movs	r0, #1
3418bd8e:	700a      	strb	r2, [r1, #0]
3418bd90:	4770      	bx	lr
	...

3418bd94 <fiprintf>:
3418bd94:	b40e      	push	{r1, r2, r3}
3418bd96:	b503      	push	{r0, r1, lr}
3418bd98:	ab03      	add	r3, sp, #12
3418bd9a:	4601      	mov	r1, r0
3418bd9c:	4805      	ldr	r0, [pc, #20]	@ (3418bdb4 <fiprintf+0x20>)
3418bd9e:	f853 2b04 	ldr.w	r2, [r3], #4
3418bda2:	6800      	ldr	r0, [r0, #0]
3418bda4:	9301      	str	r3, [sp, #4]
3418bda6:	f7ff fd57 	bl	3418b858 <_vfiprintf_r>
3418bdaa:	b002      	add	sp, #8
3418bdac:	f85d eb04 	ldr.w	lr, [sp], #4
3418bdb0:	b003      	add	sp, #12
3418bdb2:	4770      	bx	lr
3418bdb4:	341d4228 	.word	0x341d4228

3418bdb8 <abort>:
3418bdb8:	2006      	movs	r0, #6
3418bdba:	b508      	push	{r3, lr}
3418bdbc:	f000 f82c 	bl	3418be18 <raise>
3418bdc0:	2001      	movs	r0, #1
3418bdc2:	f7fc f965 	bl	34188090 <_exit>

3418bdc6 <_raise_r>:
3418bdc6:	291f      	cmp	r1, #31
3418bdc8:	b538      	push	{r3, r4, r5, lr}
3418bdca:	4605      	mov	r5, r0
3418bdcc:	460c      	mov	r4, r1
3418bdce:	d904      	bls.n	3418bdda <_raise_r+0x14>
3418bdd0:	2316      	movs	r3, #22
3418bdd2:	6003      	str	r3, [r0, #0]
3418bdd4:	f04f 30ff 	mov.w	r0, #4294967295	@ 0xffffffff
3418bdd8:	bd38      	pop	{r3, r4, r5, pc}
3418bdda:	6bc2      	ldr	r2, [r0, #60]	@ 0x3c
3418bddc:	b112      	cbz	r2, 3418bde4 <_raise_r+0x1e>
3418bdde:	f852 3021 	ldr.w	r3, [r2, r1, lsl #2]
3418bde2:	b94b      	cbnz	r3, 3418bdf8 <_raise_r+0x32>
3418bde4:	4628      	mov	r0, r5
3418bde6:	f000 f831 	bl	3418be4c <_getpid_r>
3418bdea:	4622      	mov	r2, r4
3418bdec:	4601      	mov	r1, r0
3418bdee:	4628      	mov	r0, r5
3418bdf0:	e8bd 4038 	ldmia.w	sp!, {r3, r4, r5, lr}
3418bdf4:	f000 b818 	b.w	3418be28 <_kill_r>
3418bdf8:	2b01      	cmp	r3, #1
3418bdfa:	d00a      	beq.n	3418be12 <_raise_r+0x4c>
3418bdfc:	1c59      	adds	r1, r3, #1
3418bdfe:	d103      	bne.n	3418be08 <_raise_r+0x42>
3418be00:	2316      	movs	r3, #22
3418be02:	6003      	str	r3, [r0, #0]
3418be04:	2001      	movs	r0, #1
3418be06:	e7e7      	b.n	3418bdd8 <_raise_r+0x12>
3418be08:	2100      	movs	r1, #0
3418be0a:	4620      	mov	r0, r4
3418be0c:	f842 1024 	str.w	r1, [r2, r4, lsl #2]
3418be10:	4798      	blx	r3
3418be12:	2000      	movs	r0, #0
3418be14:	e7e0      	b.n	3418bdd8 <_raise_r+0x12>
	...

3418be18 <raise>:
3418be18:	4b02      	ldr	r3, [pc, #8]	@ (3418be24 <raise+0xc>)
3418be1a:	4601      	mov	r1, r0
3418be1c:	6818      	ldr	r0, [r3, #0]
3418be1e:	f7ff bfd2 	b.w	3418bdc6 <_raise_r>
3418be22:	bf00      	nop
3418be24:	341d4228 	.word	0x341d4228

3418be28 <_kill_r>:
3418be28:	b538      	push	{r3, r4, r5, lr}
3418be2a:	2300      	movs	r3, #0
3418be2c:	4d06      	ldr	r5, [pc, #24]	@ (3418be48 <_kill_r+0x20>)
3418be2e:	4604      	mov	r4, r0
3418be30:	4608      	mov	r0, r1
3418be32:	4611      	mov	r1, r2
3418be34:	602b      	str	r3, [r5, #0]
3418be36:	f7fc f921 	bl	3418807c <_kill>
3418be3a:	1c43      	adds	r3, r0, #1
3418be3c:	d102      	bne.n	3418be44 <_kill_r+0x1c>
3418be3e:	682b      	ldr	r3, [r5, #0]
3418be40:	b103      	cbz	r3, 3418be44 <_kill_r+0x1c>
3418be42:	6023      	str	r3, [r4, #0]
3418be44:	bd38      	pop	{r3, r4, r5, pc}
3418be46:	bf00      	nop
3418be48:	341d8820 	.word	0x341d8820

3418be4c <_getpid_r>:
3418be4c:	f7fc b914 	b.w	34188078 <_getpid>

3418be50 <_init>:
3418be50:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418be52:	bf00      	nop
3418be54:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418be56:	bc08      	pop	{r3}
3418be58:	469e      	mov	lr, r3
3418be5a:	4770      	bx	lr

3418be5c <_fini>:
3418be5c:	b5f8      	push	{r3, r4, r5, r6, r7, lr}
3418be5e:	bf00      	nop
3418be60:	bcf8      	pop	{r3, r4, r5, r6, r7}
3418be62:	bc08      	pop	{r3}
3418be64:	469e      	mov	lr, r3
3418be66:	4770      	bx	lr

Disassembly of section .gnu.sgstubs:

341a0800 <SECURE_SystemCoreClockUpdate>:
341a0800:	e97f e97f 	sg
341a0804:	f7e7 be44 	b.w	34188490 <__acle_se_SECURE_SystemCoreClockUpdate>
	...
