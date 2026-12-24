package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common barbel, Barbe, barbeau fluviatile. Gives its name to the barbel zone of rivers. */
public class CommonBarbel extends WildFish
{
    public CommonBarbel(EntityType<? extends CommonBarbel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_BARBEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_barbel.";
    }
}
