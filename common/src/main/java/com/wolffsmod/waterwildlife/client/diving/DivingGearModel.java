package com.wolffsmod.waterwildlife.client.diving;

import net.minecraft.client.model.geom.ModelPart;
import net.minecraft.client.model.geom.PartPose;
import net.minecraft.client.model.geom.builders.CubeDeformation;
import net.minecraft.client.model.geom.builders.CubeListBuilder;
import net.minecraft.client.model.geom.builders.LayerDefinition;
import net.minecraft.client.model.geom.builders.MeshDefinition;
import net.minecraft.client.model.geom.builders.PartDefinition;

/** The worn gear, in parts that each follow a limb of the player's model. tools/diving.py paints them and must know the same boxes. */
final class DivingGearModel
{
    private static final int TEXTURE = 64;
    /** From pointing forward to pointing down along the leg, nearly. */
    private static final float STRETCHED = 1.35F;

    /** On the body. */
    final ModelPart tank;
    /** Hangs on the chest while nobody breathes through it. */
    final ModelPart regulatorAtRest;
    /** On the head. */
    final ModelPart regulatorInMouth;
    final ModelPart mask;
    /** On the legs. */
    final ModelPart rightFin;
    final ModelPart leftFin;

    DivingGearModel()
    {
        ModelPart root = create().bakeRoot();
        this.tank = root.getChild("tank");
        this.regulatorAtRest = root.getChild("regulator_at_rest");
        this.regulatorInMouth = root.getChild("regulator_in_mouth");
        this.mask = root.getChild("mask");
        this.rightFin = root.getChild("right_fin");
        this.leftFin = root.getChild("left_fin");
    }

    /** Swimmers stretch their feet, so that the blades trail behind them. */
    static void stretch(ModelPart fin, float amount)
    {
        fin.getChild("blade").xRot = STRETCHED * amount;
    }

    private static LayerDefinition create()
    {
        MeshDefinition mesh = new MeshDefinition();
        PartDefinition root = mesh.getRoot();
        root.addOrReplaceChild("tank", CubeListBuilder.create()
            // The harness lies over a jacket, which vanilla draws 0.25 above the skin.
            .texOffs(0, 0).addBox(-4.0F, 0.0F, -2.0F, 8.0F, 12.0F, 4.0F, new CubeDeformation(0.35F))
            // Two boxes that cross make the bottle look round.
            .texOffs(24, 0).addBox(-2.5F, 1.5F, 3.5F, 5.0F, 9.0F, 3.0F).texOffs(40, 0).addBox(-1.5F, 1.5F, 2.5F, 3.0F, 9.0F, 5.0F).texOffs(24, 12).addBox(-1.5F, 0.5F, 3.5F, 3.0F, 1.0F, 3.0F)
            .texOffs(36, 14).addBox(-1.5F, -0.5F, 4.5F, 3.0F, 1.0F, 1.0F), PartPose.ZERO);
        root.addOrReplaceChild("regulator_at_rest", CubeListBuilder.create().texOffs(0, 16).addBox(-3.5F, -1.0F, -2.0F, 1.0F, 1.0F, 7.0F, new CubeDeformation(-0.15F)).texOffs(16, 16)
            .addBox(-3.5F, -1.0F, -3.0F, 1.0F, 3.0F, 1.0F, new CubeDeformation(-0.15F)).texOffs(20, 16).addBox(-4.0F, 2.0F, -3.5F, 2.0F, 2.0F, 1.0F, new CubeDeformation(0.1F)), PartPose.ZERO);
        root.addOrReplaceChild("regulator_in_mouth", CubeListBuilder.create().texOffs(20, 16).addBox(-1.0F, -2.5F, -5.5F, 2.0F, 2.0F, 1.0F, new CubeDeformation(0.2F)).texOffs(26, 16)
            .addBox(-5.0F, -2.0F, -5.0F, 1.0F, 1.0F, 5.0F, new CubeDeformation(-0.1F)).texOffs(26, 22).addBox(-4.5F, -2.0F, -5.5F, 4.0F, 1.0F, 1.0F, new CubeDeformation(-0.1F)), PartPose.ZERO);
        root.addOrReplaceChild("mask", CubeListBuilder.create()
            // Above the second layer of the skin, which is 0.5 thick.
            .texOffs(0, 24).addBox(-4.0F, -8.0F, -4.0F, 8.0F, 8.0F, 8.0F, new CubeDeformation(0.6F)).texOffs(32, 24).addBox(-3.5F, -6.0F, -5.5F, 7.0F, 4.0F, 1.0F, new CubeDeformation(0.1F))
            .texOffs(48, 24).addBox(-1.0F, -4.0F, -6.0F, 2.0F, 2.0F, 1.0F), PartPose.ZERO);
        addFin(root, "right_fin");
        addFin(root, "left_fin");
        return LayerDefinition.create(mesh, TEXTURE, TEXTURE);
    }

    private static void addFin(PartDefinition root, String name)
    {
        PartDefinition fin = root.addOrReplaceChild(name, CubeListBuilder.create().texOffs(32, 32).addBox(-2.0F, 9.0F, -2.0F, 4.0F, 3.0F, 4.0F, new CubeDeformation(0.35F)), PartPose.ZERO);
        fin.addOrReplaceChild("blade", CubeListBuilder.create().texOffs(0, 40).addBox(-2.5F, -0.5F, -8.0F, 5.0F, 1.0F, 8.0F, new CubeDeformation(0.0F, -0.2F, 0.0F)).texOffs(28, 40).addBox(-3.0F,
            -0.5F, -12.0F, 6.0F, 1.0F, 4.0F, new CubeDeformation(0.0F, -0.3F, 0.0F)), PartPose.offset(0.0F, 11.7F, -1.5F));
    }
}
