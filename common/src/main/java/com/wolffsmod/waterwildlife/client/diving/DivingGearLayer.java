package com.wolffsmod.waterwildlife.client.diving;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.diving.DivingFinsItem;
import com.wolffsmod.waterwildlife.diving.DivingMaskItem;
import com.wolffsmod.waterwildlife.diving.DivingTankItem;

import net.minecraft.client.model.HumanoidModel;
import net.minecraft.client.model.geom.ModelPart;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.RenderType;
import net.minecraft.client.renderer.entity.LivingEntityRenderer;
import net.minecraft.client.renderer.entity.RenderLayerParent;
import net.minecraft.client.renderer.entity.layers.RenderLayer;
import net.minecraft.client.renderer.texture.OverlayTexture;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.ItemStack;

/** Draws the diving gear that someone wears. Vanilla draws only armour, which has no room for a tank or for fins. */
public final class DivingGearLayer<T extends LivingEntity, M extends HumanoidModel<T>> extends RenderLayer<T, M>
{
    private static final ResourceLocation TEXTURE = WaterWildlife.id("textures/entity/diving_gear.png");
    /** Of one who floats upright, compared with one who swims. */
    private static final float STRETCHED_WHEN_FLOATING = 0.7F;

    private final DivingGearModel gear = new DivingGearModel();

    private DivingGearLayer(RenderLayerParent<T, M> parent)
    {
        super(parent);
    }

    public static <T extends LivingEntity, M extends HumanoidModel<T>> void addTo(LivingEntityRenderer<T, M> renderer)
    {
        renderer.addLayer(new DivingGearLayer<>(renderer));
    }

    @Override
    public void render(PoseStack pose, MultiBufferSource buffers, int light, T wearer, float limbSwing, float limbSwingAmount, float partialTick, float age, float headYaw, float headPitch)
    {
        ItemStack tank = DivingTankItem.wornBy(wearer);
        boolean mask = wearer.getItemBySlot(EquipmentSlot.HEAD).getItem() instanceof DivingMaskItem;
        boolean fins = wearer.getItemBySlot(EquipmentSlot.FEET).getItem() instanceof DivingFinsItem;
        if (wearer.isInvisible() || tank.isEmpty() && !mask && !fins)
            return;
        // Translucent because of the glass.
        VertexConsumer buffer = buffers.getBuffer(RenderType.entityTranslucent(TEXTURE));
        M body = getParentModel();
        if (!tank.isEmpty())
        {
            draw(this.gear.tank, body.body, pose, buffer, light);
            if (DivingTankItem.air(tank) > 0 && wearer.isEyeInFluid(FluidTags.WATER))
                draw(this.gear.regulatorInMouth, body.head, pose, buffer, light);
            else
                draw(this.gear.regulatorAtRest, body.body, pose, buffer, light);
        }
        if (fins)
        {
            float stretched = Math.max(wearer.getSwimAmount(partialTick), wearer.isInWater() && !wearer.onGround() ? STRETCHED_WHEN_FLOATING : 0.0F);
            DivingGearModel.stretch(this.gear.rightFin, stretched);
            DivingGearModel.stretch(this.gear.leftFin, stretched);
            draw(this.gear.rightFin, body.rightLeg, pose, buffer, light);
            draw(this.gear.leftFin, body.leftLeg, pose, buffer, light);
        }
        // Last, so that whatever is behind the glass is there already.
        if (mask)
            draw(this.gear.mask, body.head, pose, buffer, light);
    }

    private static void draw(ModelPart part, ModelPart limb, PoseStack pose, VertexConsumer buffer, int light)
    {
        part.copyFrom(limb);
        part.render(pose, buffer, light, OverlayTexture.NO_OVERLAY);
    }
}
