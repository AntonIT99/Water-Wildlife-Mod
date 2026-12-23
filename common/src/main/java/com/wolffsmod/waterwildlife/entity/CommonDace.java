package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common dace, Hasel, vandoise. Quick silver shoals of clear rivers. */
public class CommonDace extends WildFish
{
    public CommonDace(EntityType<? extends CommonDace> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_DACE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_dace.";
    }
}
