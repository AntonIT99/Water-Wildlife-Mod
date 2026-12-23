package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue shark, Blauhai, requin bleu. Glides through the open ocean on long fins. */
public class BlueShark extends WildFish
{
    public BlueShark(EntityType<? extends BlueShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_shark.";
    }
}
