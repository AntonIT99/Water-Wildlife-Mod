package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic hagfish, Atlantischer Schleimaal, myxine du Nord. Scavenger in the mud, without jaws or eyes to speak of. */
public class AtlanticHagfish extends WildFish
{
    public AtlanticHagfish(EntityType<? extends AtlanticHagfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_HAGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_hagfish.";
    }
}
