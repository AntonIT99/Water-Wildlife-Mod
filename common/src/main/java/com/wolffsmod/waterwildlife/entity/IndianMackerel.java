package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Indian mackerel, Indische Makrele, maquereau des Indes. Swims through plankton with its mouth agape. */
public class IndianMackerel extends WildFish
{
    public IndianMackerel(EntityType<? extends IndianMackerel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.INDIAN_MACKEREL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.indian_mackerel.";
    }
}
