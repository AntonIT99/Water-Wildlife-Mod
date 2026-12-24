package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common dentex, Zahnbrasse, denti. The hunter among the seabreams. */
public class CommonDentex extends WildFish
{
    public CommonDentex(EntityType<? extends CommonDentex> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_DENTEX;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_dentex.";
    }
}
