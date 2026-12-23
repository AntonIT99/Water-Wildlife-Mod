package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bloodfin tetra, Rotflossensalmler, tétra à nageoires rouges. A silver shoal with red fins. */
public class BloodfinTetra extends WildFish
{
    public BloodfinTetra(EntityType<? extends BloodfinTetra> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLOODFIN_TETRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bloodfin_tetra.";
    }
}
