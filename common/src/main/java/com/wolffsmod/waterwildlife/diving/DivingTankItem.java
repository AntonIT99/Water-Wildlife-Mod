package com.wolffsmod.waterwildlife.diving;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.platform.WornItem;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.ItemStack;

import java.util.List;

/** Compressed air on the back. A new one is empty. */
public class DivingTankItem extends WornItem
{
    private static final int BAR = 0x6FC3E8;
    private static final int RESERVE_BAR = 0xE0402F;

    public DivingTankItem()
    {
        super(new Properties().stacksTo(1), EquipmentSlot.CHEST, 0.0, 0.0, DivingTankItem::describe);
    }

    /** The tank on this back, or an empty stack. */
    public static ItemStack wornBy(LivingEntity diver)
    {
        ItemStack stack = diver.getItemBySlot(EquipmentSlot.CHEST);
        return stack.getItem() instanceof DivingTankItem ? stack : ItemStack.EMPTY;
    }

    /** In the unit of {@link DivingRules#FULL}. */
    public static int air(ItemStack tank)
    {
        return Mth.clamp(StackData.air(tank), 0, DivingRules.FULL);
    }

    public static void setAir(ItemStack tank, int air)
    {
        StackData.setAir(tank, Mth.clamp(air, 0, DivingRules.FULL));
    }

    public static ItemStack filled(ItemStack tank)
    {
        setAir(tank, DivingRules.FULL);
        return tank;
    }

    private static void describe(ItemStack tank, List<Component> lines)
    {
        int air = air(tank);
        // Rounded up, so that only an empty one says 0.
        lines.add(Component.translatable("tooltip." + WaterWildlife.MOD_ID + ".diving_tank", Mth.positiveCeilDiv(100 * air, DivingRules.FULL)).withStyle(ChatFormatting.GRAY));
        if (air == 0)
            lines.add(Component.translatable("tooltip." + WaterWildlife.MOD_ID + ".diving_tank.empty").withStyle(ChatFormatting.GRAY));
    }

    @Override
    public boolean isBarVisible(ItemStack stack)
    {
        return air(stack) < DivingRules.FULL;
    }

    @Override
    public int getBarWidth(ItemStack stack)
    {
        return Mth.positiveCeilDiv(13 * air(stack), DivingRules.FULL);
    }

    @Override
    public int getBarColor(ItemStack stack)
    {
        return air(stack) <= DivingRules.RESERVE ? RESERVE_BAR : BAR;
    }
}
