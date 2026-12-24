package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common dragonet, Gestreifter Leierfisch, dragonnet lyre. The male courts with a tall sail and blue stripes. */
public class CommonDragonet extends WildFish
{
    public CommonDragonet(EntityType<? extends CommonDragonet> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_DRAGONET;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_dragonet.";
    }
}
