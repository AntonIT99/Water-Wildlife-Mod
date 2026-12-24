package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common sole, Seezunge, sole commune. Lies buried by day and hunts worms at night. */
public class CommonSole extends WildFish
{
    public CommonSole(EntityType<? extends CommonSole> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_SOLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_sole.";
    }
}
