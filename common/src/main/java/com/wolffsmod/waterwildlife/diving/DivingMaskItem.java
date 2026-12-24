package com.wolffsmod.waterwildlife.diving;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.platform.WornItem;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;

/** Air in front of the eyes: they see clearly under water, and everything looks a quarter nearer. */
public class DivingMaskItem extends WornItem
{
    public DivingMaskItem()
    {
        super(new Properties().stacksTo(1), EquipmentSlot.HEAD, 0.0, 0.0,
            (stack, lines) -> lines.add(Component.translatable("tooltip." + WaterWildlife.MOD_ID + ".diving_mask").withStyle(ChatFormatting.GRAY)));
    }

    /** Whether this one looks at the water through a mask now. */
    public static boolean helps(LivingEntity diver)
    {
        return diver.getItemBySlot(EquipmentSlot.HEAD).getItem() instanceof DivingMaskItem && diver.isEyeInFluid(FluidTags.WATER);
    }
}
