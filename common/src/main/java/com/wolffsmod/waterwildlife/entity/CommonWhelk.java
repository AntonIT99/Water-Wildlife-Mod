package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common whelk, Wellhornschnecke, bulot. Smells carrion from afar on the cold sea floor of the North Atlantic. */
public class CommonWhelk extends WildWalker
{
    public CommonWhelk(EntityType<? extends CommonWhelk> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_WHELK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_whelk.";
    }
}
