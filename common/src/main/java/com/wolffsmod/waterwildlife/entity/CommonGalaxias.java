package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common galaxias or inanga, Gefleckter Galaxias, puyen. Shoals on both sides of the southern Pacific. */
public class CommonGalaxias extends WildFish
{
    public CommonGalaxias(EntityType<? extends CommonGalaxias> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_GALAXIAS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_galaxias.";
    }
}
