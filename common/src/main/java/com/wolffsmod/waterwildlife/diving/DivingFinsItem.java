package com.wolffsmod.waterwildlife.diving;

import com.wolffsmod.waterwildlife.platform.WornItem;

import net.minecraft.world.entity.EquipmentSlot;

/** Faster in the water, clumsy on land. The game itself lists both below the name. */
public class DivingFinsItem extends WornItem
{
    /** Swimmers with fins reached 0.9 instead of 0.5 m/s with the same effort (Zamparo et al. 2002). For the game that would be too much. */
    private static final double SWIMMING = 0.25;
    private static final double WALKING = -0.15;

    public DivingFinsItem()
    {
        super(new Properties().stacksTo(1), EquipmentSlot.FEET, SWIMMING, WALKING, (stack, lines) ->
        {
        });
    }
}
