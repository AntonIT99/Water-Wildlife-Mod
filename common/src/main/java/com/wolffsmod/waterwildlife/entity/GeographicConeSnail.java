package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Geographic cone snail, Landkartenkegel, cône géographe. Hunts sleeping fish after dark, and its sting has killed people. */
public class GeographicConeSnail extends WildWalker
{
    public GeographicConeSnail(EntityType<? extends GeographicConeSnail> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GEOGRAPHIC_CONE_SNAIL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.geographic_cone_snail.";
    }
}
