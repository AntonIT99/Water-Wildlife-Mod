package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Banded coral shrimp, Gebänderte Scherengarnele, grande crevette nettoyeuse. Waves its white feelers to call fish. */
public class BandedCoralShrimp extends WildFish
{
    public BandedCoralShrimp(EntityType<? extends BandedCoralShrimp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BANDED_CORAL_SHRIMP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.banded_coral_shrimp.";
    }
}
