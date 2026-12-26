package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Banded Tetra, Gebänderter Salmler, Tétra rayé. */
public class BandedTetra extends WildFish
{
    public BandedTetra(EntityType<? extends BandedTetra> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BANDED_TETRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.banded_tetra.";
    }
}
