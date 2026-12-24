package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** West Indian manatee, Karibik-Manati, lamantin des Caraïbes. Grazes on water plants in warm rivers and on coasts, and lifts its snout into the air to breathe. */
public class WestIndianManatee extends WildFish
{
    public WestIndianManatee(EntityType<? extends WestIndianManatee> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WEST_INDIAN_MANATEE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.west_indian_manatee.";
    }
}
